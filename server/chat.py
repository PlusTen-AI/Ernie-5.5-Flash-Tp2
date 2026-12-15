"""Chat side of the server (common frame; the model's part is server/chat_model.py, docs/iface.md §2): the checkpoint's
chat template rendered as Hugging Face renders it (server/proto/render.py), the rendered spans turned into ids
(proto/tokens.py), plus what the HTTP front needs around it: the request's thinking decision, message / tool
normalisation as vLLM hands them to the template, incremental detokenising (proto/stream.py) and a streaming parser.
Pure Python on the head node; the engine never sees text.

Client text can never become a control token (server.plain_specials, default on): every client string is marked
before rendering, and only the template's own text may hold added tokens; the text between two of them is one BPE run
as in Hugging Face, so a prompt without special-looking text gets the plain tokenizer's ids.

Efforts (the common mapping): none / no_think / enable_thinking false → thinking off; a named effort → the level of
chat_model.EFFORT_LEVEL (minimal / low → low; xhigh / max → the template's top level), none named →
chat_model.EFFORT_DEFAULT (the template's default); anything else → 400. Each level has its [thinking] budget_<level>
(0 = none). chat_model.template_vars turns the decision into the template's own variables; a template without an off
switch (chat_model.OFF_CLOSES_THINK) gets the server's off: the generation prompt's open think block closed at once,
as the template writes a turn without reasoning, so the reply starts in content.

Parser: chat_model.Parser when the model has its own flow (its official reasoning / tool parsers ported token for
token), else BlockParser below with the model's call grammar (chat_model.parse_call). Either turns a reply's token ids
into events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk), ("tool", call). Added tokens
marked special never show in text; the end tokens (generation_config eos) end the reply — the scheduler stops there.

A protocol that is not a Jinja template (MODEL: chat_model.Chat, e.g. the checkpoint's own Python encoder) replaces
the Jinja Chat with its own, with its request normalisation (end of this file).

Media (MODEL: server/media.py, a model with image / video inputs): user messages' image / video parts are kept in
order (Messages.media), the template writes their placeholders and encode_chat expands them (Prompt.media: the feature
rows and the patch bytes, fed by the scheduler, which lets go of an item's bytes once its rows are fed). A request's
media rows are capped by server.max_media_tokens (media_items; app.py). A model without media.py refuses media parts."""
import functools
import inspect
import json
import os
from dataclasses import dataclass

import chat_model as M  # MODEL: the template's markers, efforts and parser (server/chat_model.py)
from proto import render as hr
from proto.stream import Detok, add_call, qlog  # noqa: F401  (Detok: app.py's)
from proto.tokens import SpanTokenizer

try:  # MODEL: server/media.py, a model with image / video inputs
    import media
except ModuleNotFoundError as e:
    if e.name != "media":
        raise
    media = None

TemplateError = hr.TemplateError
EFFORTS = ("none", "no_think", "minimal", "low", "medium", "high", "xhigh", "max")
EFFORT_LEVEL = M.EFFORT_LEVEL  # a named effort → the [thinking] budget_* level (and the template's, chat_model)
TEXT_PARTS = ("text", "input_text", "output_text")
MEDIA_PARTS = ("image_url", "image", "video_url", "video")  # (server/media.py; user messages)
BILLING_HEADER = "x-anthropic-billing-header"  # vLLM drops this line of system text (it changes every request)


def thinking_mode(body):
    """Thinking on/off and budget level from any of the request forms clients use, read in one place so the template
    and the parser see the same decision: reasoning_effort (OpenAI; as vLLM it overrides chat_template_kwargs'),
    chat_template_kwargs {enable_thinking (wins for on/off), reasoning_effort}, reasoning {enabled, effort}
    (OpenRouter style), think (Ollama style: bool or a level).
    Effort none / no_think turns thinking off wherever it comes from. Levels (chat_model.EFFORT_LEVEL; the [thinking]
    budget_* key), unset → chat_model.EFFORT_DEFAULT. Returns (enabled, level or None)."""
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    r = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
    think = body.get("think")
    eff = next((v for v in (body.get("reasoning_effort"), kw.get("reasoning_effort"), r.get("effort"),
                            think if isinstance(think, str) else None) if v is not None), None)
    if eff is not None and (not isinstance(eff, str) or eff.lower() not in EFFORTS):
        raise ValueError(f"reasoning effort must be one of {', '.join(EFFORTS)}, got {eff!r}")
    eff = eff.lower() if eff is not None else None
    if "enable_thinking" in kw:
        en = kw["enable_thinking"] not in (False, 0, "false")
    elif r.get("enabled") is not None:
        en = bool(r["enabled"])
    elif isinstance(think, bool):
        en = think
    else:
        en = True
    if eff in ("none", "no_think"):
        en = False
    return en, (EFFORT_LEVEL.get(eff, M.EFFORT_DEFAULT) if en else None)


def normalize_tools(tools):
    """Tools as vLLM's request model dumps them: {"type": "function", "function": {name, description, parameters,
    strict / defer_loading when set}} (description / parameters null when absent, other keys dropped; a tool-level
    defer_loading moves into the function, where the template reads it)."""
    if tools is None:
        return None
    if not isinstance(tools, list) or not tools:
        raise ValueError("`tools` must not be an empty array. Either provide at least one tool or omit the field "
                         "entirely.")
    out = []
    for t in tools:
        f = (t or {}).get("function") if isinstance(t, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise ValueError("each tool needs function.name")
        if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
            raise ValueError("function.parameters must be an object")
        g = {"name": f["name"], "description": f.get("description"), "parameters": f.get("parameters")}
        for k in ("strict", "defer_loading"):
            v = f.get(k) if f.get(k) is not None else (t.get(k) if k == "defer_loading" else None)
            if v is not None:
                g[k] = v
        out.append({"type": "function", "function": g})
    return out


@functools.cache
def content_format():
    """The template's content format as vLLM resolves it (proto/render.content_format; MODEL: chat_model.CONTENT_FORMAT,
    vLLM's --chat-template-content-format, default "auto" = detected from the template), once."""
    return hr.content_format(hr.TEMPLATE, getattr(M, "CONTENT_FORMAT", "auto"))


def text_part(i, role, p, media=False):
    """One content part of messages[i] that is not an image / video part → its text, or None (left out): a string as
    it is; a text / input_text / output_text part's text, a refusal part's refusal (a null one left out); in a system
    message the x-anthropic-billing-header line dropped (vLLM's: it changes every request — nothing left: left out).
    Any other part is a 400 (media: the model reads images / video — the message names the part's type). Also a model's
    own normalisation (e.g. Qwen's qwen_chat) takes its text parts here."""
    if isinstance(p, str):
        t = p
    elif isinstance(p, dict) and p.get("type", "text") in TEXT_PARTS + ("refusal",):
        t = p.get("refusal" if p.get("type") == "refusal" else "text")
        if t is None:
            return None
        if not isinstance(t, str):
            raise ValueError(f"messages[{i}]: text parts need a string")
    elif not media:
        raise ValueError(f"messages[{i}]: only text content parts are supported (this model reads text only)")
    else:
        kind = p.get("type") if isinstance(p, dict) else type(p).__name__
        raise ValueError(f"messages[{i}]: unsupported content part type {kind!r}")
    if role == "system" and t.startswith(BILLING_HEADER):
        t = t.partition("\n")[2]
        if not t:
            return None
    return t


def _text(i, role, c, media_parts=None):
    """A message's content as vLLM gives it to the template (vllm/renderers/chat_utils/chat_message.py
    parse_chat_message_content): a string as sent; a list of parts — content format "string": the text parts joined
    by "\\n"; "openai": the list of {"type": "text", "text": …} parts (a refusal part's text too), the template joins
    them itself (a tool message's text parts are joined by "\\n" in both). With image / video parts (a model with
    media: user messages; collected in media_parts in authored order) the content stays a list of parts in order (the
    template writes the placeholders). media_parts None: text only."""
    if c is None:
        return ""
    if isinstance(c, str):  # kept (vLLM "openai" makes it one text part: our templates render that as the string)
        c, listed = [c], False
    else:
        listed = content_format() == "openai" and role != "tool"
    if not isinstance(c, list):
        raise ValueError(f"messages[{i}].content must be a string or an array of content parts")
    texts, parts = [], []
    for p in c:
        if isinstance(p, dict) and p.get("type") in MEDIA_PARTS and media_parts is not None:
            if role != "user":
                raise ValueError(f"messages[{i}]: image / video parts are read in user messages only")
            media_parts.append(p)
            parts.append({"type": p["type"]})
            continue
        t = text_part(i, role, p, media_parts is not None)
        if t is None:
            continue
        texts.append(t)
        parts.append({"type": "text", "text": t})
    if len(parts) != len(texts) or listed:
        return parts
    return "\n".join(texts)


def media_items(m, parts, cap):
    """m.items(parts) (MODEL: server/media.py Media) for a request's media parts in authored order — with cap, the
    request's image / video tokens at most (server.max_media_tokens; 0 = none), when the model's Media.items takes a
    max_tokens argument: it then counts them from the media's headers and refuses (MediaError, a 400) before decoding.
    The HTTP front checks the expanded plan's rows against the same cap in any case (app.py encode)."""
    if cap and "max_tokens" in inspect.signature(m.items).parameters:
        return m.items(parts, max_tokens=cap)
    return m.items(parts)


class Messages(list):
    """normalize_messages' result: the conversation, and its image / video parts in authored order (.media)"""
    media = ()


class Prompt(list):
    """Prompt token ids with their media (media.Plan: the feature rows and the patch bytes) — the scheduler reads
    .media; slices are plain lists, `+` keeps it (a forced tool-call prefix)."""
    media = None

    def __add__(self, other):
        p = Prompt(list.__add__(self, other))
        p.media = self.media
        return p


def _tool_calls(i, calls):
    """Assistant tool_calls as vLLM gives them to the template: arguments parsed from their JSON string into an object
    (empty, invalid or not an object → {})."""
    out = []
    for tc in calls:
        if not isinstance(tc, dict):
            raise ValueError("assistant tool_calls entries must be objects.")
        f = tc.get("function")
        if tc.get("type", "function") != "function" or not isinstance(f, dict):
            raise ValueError("chat completions only support assistant tool_calls of type 'function'.")
        if not isinstance(f.get("name"), str):
            raise ValueError(f"messages[{i}].tool_calls: each call needs function.name")
        a = f.get("arguments")
        if not a:
            a = {}
        elif isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                a = {}
        if not isinstance(a, dict):
            a = {}
        out.append(dict(tc, function=dict(f, arguments=a)))
    return out


def normalize_messages(messages):
    """OpenAI chat messages → the conversation vLLM renders: content as _text gives it (a string, or a list of parts
    for a template of content format "openai" — content_format()), reasoning_content folded into reasoning (both set),
    tool-call arguments as objects; "developer" messages become system ones and, when any is sent, all system messages
    are merged into one string at the front ("\\n\\n" between them, a list's parts by "\\n") — vLLM's rule for a
    template that does not name the developer role. Image / video parts of user messages → .media (the content keeps
    them; a model without media refuses them)."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out, dev, mp = Messages(), False, ([] if media else None)
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ValueError(f"messages[{i}] must be an object with a role")
        role = m["role"]
        c = m.get("content")
        if role == "assistant" and isinstance(m.get("refusal"), str) and m["refusal"] and not c:
            c = [{"type": "refusal", "refusal": m["refusal"]}]
        n = {"role": role, "content": _text(i, role, c, mp)}
        if role == "assistant":
            rs = m.get("reasoning") if m.get("reasoning") is not None else m.get("reasoning_content")
            if rs is not None:
                if not isinstance(rs, str):
                    raise ValueError(f"messages[{i}].reasoning must be a string")
                n["reasoning"] = n["reasoning_content"] = rs
            if m.get("tool_calls"):
                if not isinstance(m["tool_calls"], list):
                    raise ValueError(f"messages[{i}].tool_calls must be an array")
                n["tool_calls"] = _tool_calls(i, m["tool_calls"])
        elif role == "tool" and m.get("tool_call_id") is not None:
            n["tool_call_id"] = m["tool_call_id"]
        if isinstance(m.get("name"), str):
            n["name"] = m["name"]
        if role == "developer":
            n["role"], dev = "system", True
        out.append(n)
    if dev and any(m["role"] == "system" for m in out[1:]):
        sysc = [c if isinstance(c, str) else "\n".join(p["text"] for p in c)  # (a list: its parts joined by "\n")
                for c in (m["content"] for m in out if m["role"] == "system")]
        sysc = [c for c in sysc if c]
        out = Messages([{"role": "system", "content": "\n\n".join(sysc)}] + [m for m in out if m["role"] != "system"])
    out.media = tuple(mp or ())
    return out


@dataclass(frozen=True)
class MRendered(hr.Rendered):
    """A render with image / video parts: encode_chat expands their placeholders (server/media.py)."""
    media: tuple = ()


class Chat:
    media_tokens = 0  # a request's image / video tokens at most (server.max_media_tokens, set by main.py; 0 = no cap)

    def __init__(self, model_dir, plain_specials=True):
        self.seg = SpanTokenizer(model_dir)
        self.model_dir, self._media = model_dir, None
        self.tok = self.seg.full  # all added tokens (ids ↔ text)
        self.plain = plain_specials
        if not (hr.THINK and hr.THINK_END and hr.CALL and hr.CALL_END):
            raise NotImplementedError("MODEL: server/chat_model.py — the template's think / tool-call markers")
        if not os.path.exists(hr.TEMPLATE):
            raise NotImplementedError(f"MODEL: the checkpoint's chat template at {hr.TEMPLATE}")
        self.template = hr.load_template()
        own = os.path.join(model_dir, "chat_template.jinja")
        if qlog and os.path.exists(own):  # the served template is the repo's copy; say so if the checkpoint differs
            with open(own, encoding="utf-8") as f, open(hr.TEMPLATE, encoding="utf-8") as g:
                if f.read() != g.read().split("\n", 1)[1]:  # (the repo copy's first line names its license)
                    qlog.warn("chat", f"{own} differs from server/proto/chat_template.jinja (serving the latter)")
        a = self.seg.added
        names = [hr.THINK, hr.THINK_END, hr.CALLS, hr.CALLS_END, hr.CALL, hr.CALL_END, *hr.GRAMMAR]
        self.ids = {s: a[s] for s in names if s}
        self.think, self.think_end = a[hr.THINK], a[hr.THINK_END]
        self.calls = a[hr.CALLS] if hr.CALLS else None
        self.calls_end = a[hr.CALLS_END] if hr.CALLS_END else None
        self.call, self.call_end = a[hr.CALL], a[hr.CALL_END]
        self.markers = set(self.ids.values())
        self.msg_start = {a[s] for s in hr.MSG_STARTS}  # tokens that open a message (P146's last-message checkpoint)
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            gc = json.load(f)
        eos = gc.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])
        # server defaults = generation_config (vLLM: request → these → OpenAI defaults)
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}

    def template_vars(self, thinking, level):
        """The thinking decision as the template's variables (MODEL: chat_model.template_vars)."""
        return M.template_vars(thinking, level)

    def template_kwargs(self, body):
        """The client's chat_template_kwargs (render.KWARGS pass through) with the template options the model reads
        from other request fields (MODEL: chat_model.tool_kwargs, e.g. a parallel_tool_calls switch)."""
        return M.tool_kwargs(body, dict(body.get("chat_template_kwargs") or {}))

    def render(self, messages, tools=None, thinking=True, level=M.EFFORT_DEFAULT, kwargs=None,
               add_generation_prompt=True):
        """→ proto.render.Rendered (.spans, .text, .reasoning: the reply starts inside the thinking — the parser's and
        the scheduler's thinking state). kwargs: the client's chat_template_kwargs (render.KWARGS pass through;
        enable_thinking / reasoning_effort are already decided in thinking; level: thinking_mode's, None when off).
        Thinking off with chat_model.OFF_CLOSES_THINK (a template without an off switch): the generation prompt's open
        think block is closed at once (template text), as the template writes a turn without reasoning, so the reply
        starts in content."""
        mp = getattr(messages, "media", ())
        rd = hr.render(self.template, messages, tools, self.template_vars(thinking, level), kwargs,
                       add_generation_prompt, self.plain)
        if M.OFF_CLOSES_THINK and not thinking and add_generation_prompt and rd.reasoning:
            sp = rd.spans
            if sp and not sp[-1][0]:
                sp = sp[:-1] + ((False, sp[-1][1] + hr.THINK_END),)
            else:
                sp = sp + ((False, hr.THINK_END),)
            rd = hr.Rendered(sp, False)
        return MRendered(rd.spans, rd.reasoning, tuple(mp)) if mp else rd

    def encode_chat(self, rendered):
        ids = self.seg.encode_spans(rendered.spans)
        mp = getattr(rendered, "media", ())
        if not mp:
            return ids
        # images / video: fetched, decoded and preprocessed (server/media.py), the placeholders expanded; the scheduler
        # feeds the tower's embeddings into those rows (media.feed)
        if self._media is None:
            self._media = media.Media(self.model_dir)
        items = media_items(self._media, list(mp), self.media_tokens)
        ex, spans = self._media.expand(ids, items, self.encode)
        p = Prompt(ex)
        p.media = media.Plan(items, spans)
        return p

    def force_ids(self, named=None):
        """tool_choice forcing: required — the tool block's opening markers (the block marker when the template has one,
        then the call marker); named — and the name's own BPE run (MODEL: when the template puts a name between two
        added tokens, its ids are what the model would write)."""
        ids = [x for x in (self.calls, self.call) if x is not None]
        return ids + (self.seg.encode_text(named) if named else [])

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens, as vLLM."""
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


class BlockParser:
    """The common reply flow (a model without its own chat_model.Parser): token ids of a reply → events. thinking: the
    reply starts in reasoning (Rendered.reasoning; a leading think marker is dropped), the think-end marker switches to
    content; with tools offered, the tool-block marker (or a bare call marker) starts the tool block; each call is
    emitted at its call-end marker (the one-call stop token ends the reply there), its body parsed by
    chat_model.parse_call (MODEL: the template's call grammar and the official parser's argument typing); text between
    and after the calls is dropped (vLLM). A call that breaks the grammar is returned as content text. tools: the
    request's tool list (None: tool blocks stay text); suppress: tool_choice "none" (a tool block the model writes
    anyway is dropped); max_calls: parallel_tool_calls false / named → the first call only (vLLM keeps the first)."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.schemas = [t["function"] for t in self.tools] if self.tools else None
        self.state = "reasoning" if thinking else "content"
        self.first = True
        self.det = Detok(chat)
        self.body, self.ncall, self.max_calls = [], 0, max_calls

    def _text(self, ev, txt, kind=None):
        if txt:
            kind = kind or ("reasoning" if self.state == "reasoning" else "content")
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _parse(self, body):
        """One call's ids (between the call marker and the call-end marker) → (name, arguments dict), or None when it
        breaks the grammar (the call is then returned as text): chat_model.parse_call."""
        return M.parse_call(self, body)

    def _call(self, ev, broken=False):
        body, self.body = self.body, []
        if self.suppress:
            return
        p = None if broken else self._parse(body)
        if p is None:
            if qlog:
                qlog.warn("parse", "malformed tool call kept as text")
            self._text(ev, self.c.decode([self.c.call] + body), "content")
            return
        if self.max_calls is not None and self.ncall >= self.max_calls:
            return
        add_call(ev, self.ncall, p[0], p[1])
        self.ncall += 1

    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            first, self.first = self.first, False
            st = self.state
            if st == "reasoning":
                if t == c.think_end:
                    self._text(ev, self.det.flush())
                    self.state = "content"
                elif not (first and t == c.think):
                    self._text(ev, self.det.add([t]))
            elif st == "content":
                if self.tools is not None and t in (c.calls, c.call):
                    self._text(ev, self.det.flush())
                    self.state = "call" if t == c.call else "block"
                else:
                    self._text(ev, self.det.add([t]))
            elif st == "call":
                if t == c.call_end:
                    self._call(ev)
                    self.state = "block"
                elif t in (c.call, c.calls, c.calls_end, c.think, c.think_end):  # a call left open: not a call
                    self._call(ev, broken=True)
                    self.state = "call" if t == c.call else "block"
                else:
                    self.body.append(t)
            elif t == c.call:  # "block": between / after the calls only another call counts (vLLM drops the rest)
                self.state = "call"
        if final:
            if self.state == "call":  # cut off inside a call (length): the client gets the text
                self._call(ev, broken=True)
            self._text(ev, self.det.flush())
        return ev


Parser = getattr(M, "Parser", None) or BlockParser  # the model's own flow, else the common one
# MODEL: a chat protocol that is not a Jinja template (e.g. the checkpoint's own Python encoder): chat_model.Chat
# replaces the Jinja Chat above (render → an object with .reasoning; encode_chat, force_ids, encode / decode,
# template_kwargs, tok, eos, think_end, call / call_end, msg_start, defaults — as this one), with its own request
# normalisation (normalize_messages / normalize_tools: what its renderer reads) and the TemplateError it raises; the
# rest of the frame (thinking_mode with EFFORT_LEVEL / EFFORT_DEFAULT, Detok, Parser) stays common
Chat = getattr(M, "Chat", None) or Chat
normalize_messages = getattr(M, "normalize_messages", None) or normalize_messages
normalize_tools = getattr(M, "normalize_tools", None) or normalize_tools
TemplateError = getattr(M, "TemplateError", None) or TemplateError
