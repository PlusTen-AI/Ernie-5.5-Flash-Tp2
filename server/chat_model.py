"""The model's part of the chat side (server/chat.py is the common frame, docs/iface.md §2): ERNIE's protocol as the
checkpoint ships it — not a Jinja template, so this file gives the frame its own Chat (chat.py: chat_model.Chat):
server/ernie_proto's encoding_ernie.py renders a conversation into segments, tokens.py turns segments into ids,
decoding_ernie.py parses a completion. The frame's thinking decision (thinking_mode, EFFORT_LEVEL below) and its
incremental detokeniser (proto/stream.py Detok) are used as they are; the request normalisation is ERNIE's own (the
renderer reads OpenAI messages, not vLLM's string content).

Client text never becomes a control token: the renderer marks only its own literals as control segments, and
everything else is BPE-encoded without the added tokens (tokens.py) — the checkpoint's own rule, so
server.plain_specials (true, the default) needs no quoting here. server.plain_specials = false: every segment's
added-token text becomes the token, as a plain tokenizer over the rendered text would do (a client's written
"<|ernie:im_end|>" too).

Efforts: ERNIE's template has low / medium / high (minimal → low, xhigh / max → high, none named → high); none /
no_think / enable_thinking false → thinking off.

Parser (1.4.27: Baidu's serving parser, vLLM-ERNIE's ernie5, on token ids so a written marker stays text — Parser
below; decoding_ernie.py stays the checkpoint's file, unused by the server): the output starts in reasoning when
thinking is on (the generation prompt ends with <ernie:think>), </ernie:think> switches to content, <ernie:tool_call>
starts a tool block of <invoke name="…"><parameter name="…">value</parameter>…</invoke> that ends at
</ernie:tool_call>; each value typed by its property's schema as vLLM-ERNIE types it. <|ernie:im_end|> /
<|ERNIE_MASK|> end the reply (generation_config eos 8 and 2; the scheduler stops there)."""
import dataclasses
import json
import os
import re
import uuid

from ernie_proto.encoding_ernie import (CALL, CALL_END, END, MASK, START, THINK, THINK_END, EncodeSegment,
                                        RenderedChat, render_chat)
from ernie_proto.tokens import SegmentTokenizer
from proto.glm47 import coerce, schema_types  # vLLM's coerce_to_schema_type / extract_types_from_schema (one port)
from proto.stream import Detok, qlog

# ---- the frame's names (chat.py, proto/render.py) -------------------------------------------------------------------
# a named effort → the [thinking] budget_<level> level and the template's reasoning_effort; none named → high
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
EFFORT_DEFAULT = "high"
# the protocol's markers (proto/render.py reads these names; its Jinja path is not used here)
CALLS = CALLS_END = ""
GRAMMAR = ()
KNOWN_ROLES = ("system", "user", "assistant", "tool")
KWARGS = ("system_settings", "agent_storage", "examples", "options")  # chat_template_kwargs passed to the renderer
MSG_STARTS = (START,)


class TemplateError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class Rendered(RenderedChat):
    """encoding_ernie's render + whether the reply starts inside the thinking (the common app's and scheduler's
    thinking state: the request's thinking decision, as 0.7.0's app passed it)"""
    reasoning: bool = False


def normalize_tools(tools):
    """Tools as vLLM's request model dumps them: {"type": "function", "function": {name, description, parameters}}
    (description / parameters null when absent; strict only when set; other keys dropped)."""
    if tools is None:
        return None
    if not isinstance(tools, list) or not tools:
        raise ValueError("`tools` must not be an empty array. Either provide at least one tool or omit the field "
                         "entirely.")
    out = []
    for t in tools:
        f = (t or {}).get("function") or {}
        if not isinstance(f.get("name"), str):
            raise ValueError("each tool needs function.name")
        g = {"name": f["name"], "description": f.get("description"), "parameters": f.get("parameters")}
        if f.get("strict") is not None:
            g["strict"] = f["strict"]
        out.append({"type": "function", "function": g})
    return out


def normalize_messages(messages):
    """OpenAI chat messages → the renderer's: "developer" is a system message; text parts stay; media parts are
    refused (this checkpoint reads text only); a null content is empty."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"messages[{i}] must be an object")
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if not isinstance(p, dict) or p.get("type") not in ("text", "input_text"):
                    raise ValueError(f"messages[{i}]: only text content parts are supported (this model reads text "
                                     "only)")
            m["content"] = [{"type": "text", "text": p.get("text", "")} for p in c]
        elif c is None:
            m["content"] = ""
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
            m["tool_calls"] = [_history_call(tc) for tc in m["tool_calls"]]
        out.append(m)
    return out


def _history_call(tc):
    """An assistant tool call sent back: its arguments as the encoder needs them, an object — a JSON object string
    parsed; "", null, a string that is not JSON or JSON that is not an object → {} with a warning (vLLM's chat
    messages, vllm/renderers/chat_utils/chat_message.py, the path Baidu's vLLM-ERNIE serves; the common chat frame's
    chat._tool_calls). Before, the encoder's json.loads refused the request (400): a session holding one such call
    (another model's reply, a client's edit) was stuck."""
    if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
        return tc
    a = tc["function"].get("arguments")
    if isinstance(a, dict):
        return tc
    try:
        a = json.loads(a) if isinstance(a, str) and a.strip() else None
    except (ValueError, RecursionError):
        a = None
    if not isinstance(a, dict):
        if qlog:
            qlog.warn("chat", "a history tool call's arguments are not a JSON object: rendered as {}")
        a = {}
    return dict(tc, function=dict(tc["function"], arguments=a))


class Chat:
    def __init__(self, model_dir, plain_specials=True):
        self.plain = plain_specials  # server.plain_specials (false: client text may hold control tokens)
        self.seg = SegmentTokenizer(model_dir)
        self.tok = self.seg.full  # all added tokens (ids ↔ text)
        sp = self.seg.special
        self.ids = {s: sp[s] for s in (MASK, START, END, THINK, THINK_END, CALL, CALL_END)}
        self.think_end, self.call, self.call_end = sp[THINK_END], sp[CALL], sp[CALL_END]
        self.markers = set(self.ids.values())
        self.msg_start = {sp[START]}  # opens every message (P146: a checkpoint at the start of a prompt's last message)
        gc = json.load(open(os.path.join(model_dir, "generation_config.json")))
        eos = gc.get("eos_token_id", [])
        self.eos = set(eos if isinstance(eos, list) else [eos])
        # server defaults = generation_config (vLLM: request → these → OpenAI defaults)
        self.defaults = {"temperature": gc.get("temperature", 1.0), "top_k": gc.get("top_k", -1),
                         "top_p": gc.get("top_p", 1.0)}

    def render(self, messages, tools=None, thinking=True, level="high", kwargs=None, add_generation_prompt=True):
        """→ encoding_ernie.RenderedChat. kwargs: the client's chat_template_kwargs (system_settings, agent_storage,
        examples, options pass through; enable_thinking / reasoning_effort are already decided in thinking / level)."""
        kw = {k: v for k, v in (kwargs or {}).items() if k in KWARGS}
        try:
            r = render_chat(messages, tools, add_generation_prompt=add_generation_prompt, enable_thinking=thinking,
                            reasoning_effort=level if thinking else "high", **kw)
        except (TypeError, KeyError, json.JSONDecodeError) as e:
            raise TemplateError(str(e)) from e
        return Rendered(**{f.name: getattr(r, f.name) for f in dataclasses.fields(r)}, reasoning=bool(thinking))

    def template_kwargs(self, body):
        """The client's chat_template_kwargs with the template's own options from other request fields:
        parallel_tool_calls false → options.parallel_tool_calls false (the template then writes no
        "parallel_tool_calls=True" line)."""
        kw = dict(body.get("chat_template_kwargs") or {})
        if body.get("parallel_tool_calls") is False:
            kw["options"] = dict(kw.get("options") or {}, parallel_tool_calls=False)
        return kw

    def encode_chat(self, rendered):
        segs = rendered.segments
        if not self.plain:  # every segment matches the added tokens, as a plain tokenizer over the whole text
            segs = [s if s.allow_special else dataclasses.replace(s, allow_special=True) for s in segs]
        return self.seg.encode_segments(segs)

    def force_ids(self, named=None):
        """tool_choice forcing: required — the <ernie:tool_call> token alone (what follows it is one BPE run in the
        template's text, so any longer cut would split it where the model never sees a split); named — the template's
        own tokens of a call to `named` (a dummy parameter after it), cut to the longest token prefix whose text stays
        within '<ernie:tool_call>\n<invoke name="NAME' — a cut the model has seen, which leaves the name's end and the
        arguments to it."""
        if named is None:
            return [self.call]
        segs = [EncodeSegment(CALL + "\n", True), EncodeSegment('<invoke name="', True), EncodeSegment(named),
                EncodeSegment('">', True), EncodeSegment('<parameter name="', True), EncodeSegment("x"),
                EncodeSegment('">', True)]
        ids = self.seg.encode_segments(segs)
        want, k = CALL + '\n<invoke name="' + named, 1
        while k < len(ids) and want.startswith(self.decode(ids[:k + 1], False)):
            k += 1
        return ids[:k]

    def encode(self, text):
        """A raw prompt (/v1/completions, /tokenize): the tokenizer with its added tokens, as vLLM. encode_batch of one:
        the same ids, and the image's tokenizers (0.23) lets go of the GIL only there — on a 13.5M-character text encode
        held every other thread 6.2 s, encode_batch 0.18 s (the prep thread runs it beside the HTTP loop)."""
        return self.tok.encode_batch([text], add_special_tokens=False)[0].ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)


# ---- the reply's tool calls: vLLM-ERNIE's ernie5 parser (the official serving parser), on token ids ------------------
# Baidu's vLLM-ERNIE (src/vllm_ernie/models/ernie5_5/parser.py, the `--tool-call-parser ernie5` of vLLM's ERNIE-5.5-Flash
# recipe) runs vLLM's parser engine with MiniMax-M2's grammar (vllm/parser/minimax_m2.py): the four markers are token
# terminals, <invoke name="…">, the name's end and </invoke> text terminals; parameters are read from the invoke's text
# by _PARAM_RE and typed by coerce_param. Ported here (state for state, whole reply), with the engine's two rules on top.
_NULL_WORDS = ("null", "none", "nil")
_BOOL_WORDS = {"yes": True, "on": True, "no": False, "off": False}
_COMBINATORS = ("anyOf", "oneOf", "allOf")
_INVOKE = re.compile(r"<invoke name=(\"|')?")  # INVOKE_PREFIX_DQ / _SQ / _UNQUOTED (the longest at a place)
_NAME_END = re.compile(r"[\"']?>")              # NAME_END_DQ / _SQ / _UNQUOTED (the first place, the longest there)
_PARAM_RE = re.compile(r"<\s*parameter\s+name\s*=\s*"
                       r"(?:\"(?P<dq_name>[^\"]*)\"|'(?P<sq_name>[^']*)'|(?P<bare_name>[^>\s]+))"
                       r"\s*>(?P<value>.*?)(?:<\s*/\s*parameter\s*>|(?=<\s*parameter\s+name\s*=))", re.DOTALL)
_LOST = re.compile(r"<\s*/?\s*parameter\b")  # left over after the parameters: a value cut or a parameter lost
_LOST_OUT = re.compile(r"<\s*/?\s*(?:parameter|invoke)\b")  # in the ignored text: a value's cut tail, a call lost


def _warn(msg):
    if qlog:
        qlog.warn("parse", msg)


def _lookup_pointer(root, ref):
    node = root
    for part in ref[1:].split("/")[1:]:
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def _resolve_refs(schema, root, seen=()):
    """vLLM-ERNIE _resolve_refs: local $ref inlined on the node and its anyOf / oneOf / allOf branches"""
    if not isinstance(schema, dict):
        return schema
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in seen:
        target = _lookup_pointer(root, ref)
        if isinstance(target, dict):
            siblings = {k: v for k, v in schema.items() if k != "$ref"}
            return _resolve_refs({**target, **siblings}, root, (*seen, ref))
    resolved = dict(schema)
    for k in _COMBINATORS:
        if isinstance(schema.get(k), list):
            resolved[k] = [_resolve_refs(b, root, seen) for b in schema[k]]
    return resolved


def _schema_properties(schema):
    """vLLM-ERNIE _schema_properties: the top-level properties, merged from anyOf / oneOf / allOf when absent"""
    if not isinstance(schema, dict):
        return {}
    props = schema.get("properties")
    if isinstance(props, dict):
        return props
    merged = {}
    for k in _COMBINATORS:
        if isinstance(schema.get(k), list):
            for b in schema[k]:
                for key, v in _schema_properties(b).items():
                    merged.setdefault(key, v)
    return merged


def _coerce_param(value, schema):
    """vLLM-ERNIE coerce_param: null / none / nil → null; vLLM's coerce_to_schema_type by the schema's types (loose
    names such as int / bool included, no schema validation); yes / on / no / off for a boolean"""
    if value.lower() in _NULL_WORDS:
        return None
    types = schema_types(schema)
    v = coerce(value, types)
    if v is value and {"boolean", "bool"} & {t.lower() for t in types if isinstance(t, str)}:
        return _BOOL_WORDS.get(value.strip().lower(), value)
    return v


def _scan(text):
    """A block's text from <ernie:tool_call> on → ([(name, invoke args text)], state, outside): the grammar's states —
    preamble (text ignored), name, args (to </invoke>: the call's end), between (text ignored); outside: the ignored
    text (preamble and between)."""
    calls, pos, state, outside = [], 0, "preamble", []
    while True:
        m = _INVOKE.search(text, pos)
        if m is None:
            outside.append(text[pos:])
            return calls, state, "".join(outside)
        outside.append(text[pos:m.start()])
        n = _NAME_END.search(text, m.end())
        if n is None:
            return calls, "name", "".join(outside)
        e = text.find("</invoke>", n.end())
        if e < 0:
            return calls, "args", "".join(outside)
        calls.append((text[m.end():n.start()].strip(), text[n.end():e]))
        pos, state = e + len("</invoke>"), "between"


class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). tools: the request's tool list (None: tool blocks stay text); suppress: tool_choice "none" (a
    block the model writes anyway is dropped, neither a call nor text); max_calls: parallel_tool_calls false / named
    → the first call only (vLLM keeps the first).

    As vLLM-ERNIE's ernie5 parser reads a reply: <ernie:tool_call> (from the content, or straight from the thinking,
    which it ends) opens a block; text before and between the invokes is ignored; an invoke runs from
    <invoke name="…"> to </invoke>, and a marker token inside it is text (</ernie:tool_call> too); </ernie:tool_call>
    between invokes ends the block; text after the block is content. A parameter is read up to its </parameter> or
    the next <parameter, a repeated one keeps its last value, and each value is typed by its property's schema
    (_coerce_param); a call naming a tool the request did not offer is dropped (validate_tool_names). A marker token
    the grammar has no move for is text where it stands (</ernie:tool_call> in the thinking, <ernie:think> in the
    content). Where this engine differs (1.4.27; the order, boss 12-23: vLLM-ERNIE's behaviour where it has one, ours
    only where following it runs a call with a broken argument or a cut call):
    - a reply that ends inside an invoke — max_tokens (finish "length") or the end token — gives no calls (the reply's
      closed ones too) and only the text before, the finish staying (muse-inference serving/tool_parsers/atem.py, the
      rule of every engine; vLLM-ERNIE gives the open call its closed parameters). Calls are held until the reply ends
      and given there (the content after the first block too). A reply that ends between invokes (every one closed,
      no </ernie:tool_call>) keeps the closed calls, as vLLM-ERNIE.
    - a block vLLM-ERNIE would run with a parameter lost or a value cut — a value holding "</parameter>" or
      "</invoke>" (XML, tool docs), a parameter never closed before </invoke>, a parameter or invoke tag in the text
      the reading ignores — gives no calls: the reply as written (each block's text in place) is the content, finish
      "stop" (as vLLM's JSON parsers give a reply they cannot read; the checkpoint's decoding_ernie refuses it too).
    - a plain-text <invoke name="…"> in the content (no <ernie:tool_call> token: the answer explaining the format)
      stays text; vLLM-ERNIE's grammar starts a call there.
    A call naming a tool the request did not offer is dropped as vLLM-ERNIE drops it, here with a warning naming it."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.state = "reasoning" if thinking else "content"
        self.det = Detok(chat, skip=False)
        self.block, self.ncall, self.max_calls = [], 0, max_calls
        self.calls = []  # the parsed calls, given when the reply ends
        self.skip = self.tools is None  # (no tools: the markers are text, as vLLM skips tool parsing)
        # from the first block on, the content waits for the reply's end: after = [text, or (block's text as written,)]
        # — a broken block gives the reply as written (its blocks' text in place), else the text only
        self.started = self.broken = False
        self.after = []

    def _text(self, ev, txt):
        if txt:
            kind = "reasoning" if self.state == "reasoning" else "content"
            if kind == "content" and self.started:
                self.after.append(txt)
                return
            self._emit(ev, kind, txt)

    def _emit(self, ev, kind, txt):
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _schema(self, name):
        for t in self.tools or ():
            f = t.get("function", t)
            if f.get("name") == name:
                return f.get("parameters") or {}
        return None

    def _block(self, ev, text, raw):
        """a block's closed invokes → held calls; one the reading would run with a parameter lost or cut → the
        reply as written (raw: the block's text as written)"""
        if self.suppress:
            return
        self.after.append((raw,))
        calls, _, outside = _scan(text)
        parsed = []
        for name, args in calls:
            raw_args = {}
            for m in _PARAM_RE.finditer(args):
                k = (m.group("dq_name") or m.group("sq_name") or m.group("bare_name") or "").strip()
                if k:
                    raw_args[k] = m.group("value")
            if _LOST.search(_PARAM_RE.sub("", args)):
                break
            parsed.append((name, raw_args))
        else:
            if not _LOST_OUT.search(outside):
                for name, raw_args in parsed:
                    root = self._schema(name)
                    if root is None:  # (vLLM-ERNIE validates the names)
                        _warn(f"tool call to {name!r} dropped: the request declares no such tool")
                        continue
                    props = _schema_properties(root)
                    vals = {k: _coerce_param(v, _resolve_refs(props.get(k), root)) for k, v in raw_args.items()}
                    self.calls.append({"id": "call_" + uuid.uuid4().hex, "type": "function",
                                       "function": {"name": name, "arguments": json.dumps(vals, ensure_ascii=False)}})
                return
        if not self.broken:
            _warn("a tool block vLLM-ERNIE would run with a parameter lost or cut (a value holding </parameter> or "
                  "</invoke>, a parameter never closed): the reply's calls not run, its text given as content")
        self.broken = True

    def feed(self, ids, final=False):
        ev, c = [], self.c
        for t in ids:
            if self.state == "tool":
                if t == c.call_end and _scan(c.decode(self.block, False))[1] in ("preamble", "between"):
                    block, self.block, self.state = self.block, [], "content"
                    text = c.decode(block, False)
                    self._block(ev, text, CALL + text + CALL_END)
                else:  # (inside an invoke a marker token is its text)
                    self.block.append(t)
                continue
            if t in c.markers:
                self._text(ev, self.det.flush())
                if t == c.think_end:
                    if self.state == "reasoning":
                        self.state = "content"
                elif t == c.call:
                    if self.skip:  # (from the thinking it still ends it)
                        self.state = "content"
                        self._text(ev, CALL)
                    else:
                        self.state, self.block = "tool", []
                        self.started = not self.suppress
                elif t == c.call_end:
                    if self.skip or self.state == "reasoning":
                        self._text(ev, CALL_END)
                elif t == self.c.ids[THINK]:
                    if self.state == "content":
                        self._text(ev, THINK)
                continue  # the turn markers (the end, a role start) are not text
            self._text(ev, self.det.add([t]))
        if final:
            cut = False
            if self.state == "tool":
                block, self.block, self.state = self.block, [], "content"
                text = c.decode(block, False)
                if _scan(text)[1] in ("preamble", "between"):
                    self._block(ev, text, CALL + text)  # every invoke closed (no </ernie:tool_call>): the calls
                else:
                    if not self.suppress:
                        _warn(f"the reply ended inside a tool call ({final}): it and {len(self.calls)} closed "
                              "call(s) dropped")
                    self.calls, cut = [], True
            self._text(ev, self.det.flush())
            if self.broken and not cut:
                self.calls = []
                self._emit(ev, "content", "".join(p if isinstance(p, str) else p[0] for p in self.after))
            else:
                self._emit(ev, "content", "".join(p for p in self.after if isinstance(p, str)))
            self.after = []
            for call in self.calls:
                if self.max_calls is not None and self.ncall >= self.max_calls:
                    break
                d = {"index": self.ncall, "id": call["id"], "type": "function", "function": dict(call["function"])}
                ev.append(("tool_delta", d))
                ev.append(("tool", call))
                self.ncall += 1
            self.calls = []
        return ev
