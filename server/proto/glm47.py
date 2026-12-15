"""The glm47 chat protocol — the template markers, efforts and reply parser of the GLM chat templates that vLLM serves
with its glm47 reasoning and tool parsers — for the models whose server/chat_model.py takes it (docs/iface.md §2: the
model imports these names; MODEL: GLM-5.3-Flash and GLM-5.3, whose chat_template.jinja files have the same markers,
variables and reply grammar and differ only in media items and the tool results' order logic). One module, so a parser
fix reaches every such model. Stdlib only (proto/stream.py's common pieces).

Efforts (the common mapping onto the template's three levels, Reasoning Effort: Low / High / Max): none / no_think /
enable_thinking false → thinking off; minimal, low → low; medium, high → high; xhigh, max or none named → max (the
template's default); anything else → 400. Each level has its [thinking] budget_<level> (0 = none). The template has no
off switch (vLLM leaves thinking on): off is the template's empty think block, <think></think>, closed right after the
generation prompt's open <think> — the form the template itself writes for a turn without reasoning — so the reply
starts in content (OFF_CLOSES_THINK).

Parser (vLLM's glm47 reasoning and tool parsers, vllm/parser/glm47_moe.py on its parser engine, on token ids so
text the model spells in pieces stays text; the call body is read as text, as vLLM reads it): the reply starts in
reasoning when the prompt ends with an open think marker; inside the thinking <think> is dropped, </think> switches to
content, and <tool_call> ends the thinking too (with tools offered it starts a call; without, it is content text);
in content </think> is dropped and <think> opens a new thinking block. The reasoning's trailing whitespace is dropped
where it ends. With tools offered, <tool_call> starts a call, emitted at </tool_call> (or where the reply is cut off,
with its closed arguments, as vLLM ends an open call): the name is the text before the first <arg_key> (stripped), the
arguments the closed <arg_key>k</arg_key><arg_value>v</arg_value> pairs (Parser._parse), typed by the tool's schema
(vLLM's coerce_to_schema_type) and dumped as JSON (ensure_ascii False); a call whose name is no offered tool is dropped
(vLLM validates the names). Content's whitespace before a call is dropped; text after a call is dropped once a call is
returned (else given at the end). Added tokens marked special never show in text; the end tokens (generation_config
eos) end the reply — the scheduler stops there."""
import json
import math
import re

from proto.stream import Detok, add_call, qlog

# ---- the template (server/proto/chat_template.jinja; server/proto/render.py reads these) ------------------------------
# The template's marker texts (its added tokens, none of them special) the server uses — the thinking block and the
# tool-call block (chat.py's streaming parser and tool_choice forcing). GLM writes each call as
# <tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>, with no block marker around the calls.
THINK = "<think>"
THINK_END = "</think>"
CALLS = ""        # opens a block of tool calls (none here: CALL only)
CALLS_END = ""
CALL = "<tool_call>"     # opens one call
CALL_END = "</tool_call>"  # closes one call (the one-call stop token)
GRAMMAR = ("<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")  # a call's body (Parser._parse reads its text)
KNOWN_ROLES = ("system", "user", "assistant", "tool")  # roles the template compares against (it prints no other role)
KWARGS = ("clear_thinking",)  # client chat_template_kwargs passed through (the template's default: false — every
                              # turn keeps its reasoning, so a next turn continues the slot's history)
MSG_STARTS = ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>")  # the role markers that open a message: the
# scheduler keeps a prefix checkpoint at the start of a prompt's last message (P146)


def prepare_message(m):
    """The template's own steps on an assistant message's content (its {% if m.reasoning_content is string %} /
    {% elif '</think>' in content %} split and content.strip()), done before marking (proto/render.py): a marked string
    would hide its whitespace from strip() and its </think> split would cut through the marks. A list of text parts
    (the template's content format "openai") is first joined as its visible_text joins it: nothing between."""
    c = m.get("content")
    if m["role"] == "assistant" and isinstance(c, list):
        c = "".join(p if isinstance(p, str) else p.get("text") or "" for p in c
                    if isinstance(p, str) or isinstance(p, dict) and p.get("type") == "text")
    if m["role"] != "assistant" or not isinstance(c, str):
        return m
    m = dict(m)
    if not isinstance(m.get("reasoning_content"), str) and THINK_END in c:
        m["reasoning_content"] = c.split(THINK_END)[0].split(THINK)[-1]
        c = c.split(THINK_END)[-1]
    m["content"] = c.strip()
    return m


# ---- efforts ----------------------------------------------------------------------------------------------------------
EFFORT_LEVEL = {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
EFFORT_DEFAULT = "max"  # none named: the template's default
LEVELS = ("low", "high", "max")  # the template's reasoning_effort values (anything else renders as max)
OFF_CLOSES_THINK = True  # no off switch in the template: the server's off closes the open <think> (chat.Chat.render)


def template_vars(thinking, level):
    """The thinking decision as the template's variables: reasoning_effort = the level (low / high / max). Off has
    no variable (the template has no off switch; render closes the think block) and renders the template's
    default header, Max, so turning thinking off and on keeps the prompt's start (prefix reuse)."""
    return {"reasoning_effort": level} if thinking and level in LEVELS else {}


def tool_kwargs(body, kw):
    """Template options from other request fields: none (the template has no parallel_tool_calls switch — one call is
    enforced by the stop at </tool_call>)."""
    return kw


# ---- tool calls: vLLM's glm47 grammar and argument typing (vllm/parser/glm47_moe.py, vllm/tool_parsers/utils.py) ----
ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END = GRAMMAR
# upstream matches r"\s*<arg_value>" with the `regex` module, whose \s is Unicode White_Space (stdlib re's \s also
# takes U+001C–U+001F): the same set spelled out
_VALUE_START = re.compile("[\t\n\x0b\x0c\r \x85\xa0  -     　]*" +
                          re.escape(ARG_VALUE))
_TYPE_ALIASES = {"str": "string", "text": "string", "varchar": "string", "char": "string", "enum": "string",
                 "int": "integer", "int32": "integer", "int64": "integer", "uint": "integer", "uint32": "integer",
                 "uint64": "integer", "long": "integer", "short": "integer", "unsigned": "integer", "float": "number",
                 "float32": "number", "float64": "number", "double": "number", "bool": "boolean", "dict": "object",
                 "arr": "array", "list": "array", "sequence": "array"}


def call_args(text):
    """A call's argument text → {key: raw value} from its closed pairs, in order (a repeated key: the last value, at
    the first one's place). A key runs from <arg_key> to the first </arg_key> followed by (whitespace and)
    <arg_value>, its value to the next </arg_value>; text between pairs is ignored; an open last pair is left out.
    (glm47 _find_arg / _closed_args / _glm47_parse_args with partial false.)"""
    out, pos = {}, 0
    while True:
        s = text.find(ARG_KEY, pos)
        if s < 0:
            return out
        ks = s + len(ARG_KEY)
        ke, vs = text.find(ARG_KEY_END, ks), -1
        while ke >= 0:
            m = _VALUE_START.match(text, ke + len(ARG_KEY_END))
            if m:
                vs = m.end()
                break
            ke = text.find(ARG_KEY_END, ke + 1)
        if vs < 0:  # the first <arg_key> from pos has no end: no later one has either
            return out
        ve = text.find(ARG_VALUE_END, vs)
        if ve < 0:
            return out
        out[text[ks:ke].strip()] = text[vs:ve]
        pos = ve + len(ARG_VALUE_END)


def _finite(x):
    try:
        json.dumps(x, allow_nan=False)
        return True
    except (ValueError, TypeError):
        return False


def schema_types(schema):
    """extract_types_from_schema: the JSON types a schema allows (type, enum values' types, anyOf / oneOf / allOf);
    ["string"] when it names none."""
    if not isinstance(schema, dict):
        return ["string"]
    types = set()
    t = schema.get("type") if "type" in schema else None
    if isinstance(t, str):
        types.add(t)
    elif isinstance(t, list):
        types.update(x for x in t if isinstance(x, str))
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        for v in schema["enum"]:
            types.add("null" if v is None else "boolean" if isinstance(v, bool) else "integer" if isinstance(v, int)
                      else "number" if isinstance(v, float) else "string" if isinstance(v, str) else "array"
                      if isinstance(v, list) else "object" if isinstance(v, dict) else None)
        types.discard(None)
    for k in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(k), list):
            for c in schema[k]:
                types.update(schema_types(c))
    return list(types) if types else ["string"]


def coerce(value, types):
    """coerce_to_schema_type: a raw value as the first type that takes it (null > integer > number > boolean > object
    > array > string), else as JSON, else the string."""
    norm = {_TYPE_ALIASES.get(k, k) for t in types for k in [t.strip().lower()]}
    for c in ("null", "integer", "number", "boolean", "object", "array", "string"):
        if c not in norm:
            continue
        if c == "null":
            if value.lower() == "null":
                return None
        elif c == "string":
            return value
        elif c == "integer":
            try:
                return int(value)
            except (ValueError, TypeError):
                pass
        elif c == "number":
            try:
                return int(value)
            except (ValueError, TypeError):
                pass
            try:
                v = float(value)
            except (ValueError, TypeError):
                continue
            if math.isfinite(v):
                return v if v != int(v) else int(v)
        elif c == "boolean":
            low = value.lower().strip()
            if low in ("true", "1"):
                return True
            if low in ("false", "0"):
                return False
        else:  # object, array
            try:
                v = json.loads(value)
            except ValueError:
                continue
            if _finite(v):
                return v
    try:
        v = json.loads(value)
    except ValueError:
        return value
    return v if _finite(v) else value


def typed_args(args, parameters):
    """The raw values typed by the tool's parameter schema (properties without a schema, or no schema: strings)."""
    props = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    if not props or not isinstance(props, dict):
        return args
    for k, v in args.items():
        if isinstance(props.get(k), dict):
            args[k] = coerce(v, schema_types(props[k]))
    return args



class Parser:
    """Token ids of a reply → events (kind, value): ("reasoning", text), ("content", text), ("tool_delta", chunk),
    ("tool", call). thinking: the reply starts in reasoning (Rendered.reasoning); tools: the request's tool list
    (None: tool calls stay text); suppress: tool_choice "none" (a call the model writes anyway is dropped, the text
    around it kept); max_calls: parallel_tool_calls false / named → the first call only (vLLM keeps the first)."""

    def __init__(self, chat, thinking, tools=None, suppress=False, max_calls=None):
        self.c, self.tools, self.suppress = chat, (tools or None), bool(tools) and suppress
        self.schemas = {}  # name → function (the first tool of a name, as vLLM looks them up)
        for t in self.tools or ():
            self.schemas.setdefault(t["function"]["name"], t["function"])
        self.state = "reasoning" if thinking else "content"
        self.det = Detok(chat)
        self.body, self.ncall, self.max_calls = [], 0, max_calls
        # content's whitespace waits while a call may follow (vLLM strips content when calls are returned): cws =
        # the held whitespace (trailing, or all of it while there was nothing else), after = content after a call
        # started (dropped once a call is returned, else given at the end); rws = reasoning's trailing whitespace
        self.hold = self.tools is not None and not self.suppress
        self.cws = self.after = self.rws = ""
        self.nonws = self.started = False

    def _emit(self, ev, kind, txt):
        if txt:
            if ev and ev[-1][0] == kind:
                ev[-1] = (kind, ev[-1][1] + txt)
            else:
                ev.append((kind, txt))

    def _text(self, ev, txt):
        if not txt:
            return
        if self.state == "reasoning":
            buf = self.rws + txt
            keep = buf.rstrip()
            self.rws = buf[len(keep):]
            self._emit(ev, "reasoning", keep)
        elif not self.hold:
            self._emit(ev, "content", txt)
        elif self.started:
            self.after += txt
        else:
            buf = self.cws + txt
            if not self.nonws and not buf.strip():
                self.cws = buf
                return
            self.nonws = True
            keep = buf.rstrip()
            self.cws = buf[len(keep):]
            self._emit(ev, "content", keep)

    def _switch(self, ev, state):
        """the detokeniser's rest to the current kind, then the new state (the reasoning's held whitespace goes)"""
        self._text(ev, self.det.flush())
        if self.state == "reasoning" or state == "reasoning":
            self.rws = ""
        self.state = state

    def _parse(self, body):
        """One call's ids (between <tool_call> and </tool_call>) → (name, arguments dict), or None when its name is
        no offered tool (vLLM drops such a call). The body is read as text (special tokens dropped), as vLLM reads it."""
        text = self.c.decode(body)
        i = text.find(ARG_KEY)
        name = (text if i < 0 else text[:i]).strip()
        f = self.schemas.get(name) if name else None
        if f is None:
            return None
        return name, typed_args(call_args(text[i:]) if i >= 0 else {}, f.get("parameters"))

    def _call(self, ev):
        body, self.body = self.body, []
        self.state = "content"
        if self.suppress:
            return
        p = self._parse(body)
        if p is None:
            if qlog:
                qlog.warn("parse", "tool call dropped (its name is no offered tool)")
            return
        if self.max_calls is not None and self.ncall >= self.max_calls:
            return
        add_call(ev, self.ncall, p[0], p[1])
        self.ncall += 1

    def feed(self, ids, final=False):
        c, ev = self.c, []
        for t in ids:
            st = self.state
            if st == "call":
                if t == c.call_end:
                    self._call(ev)
                else:
                    self.body.append(t)
            elif t == c.think:  # opens a thinking block (again); inside one, dropped
                if st == "content":
                    self._switch(ev, "reasoning")
            elif t == c.think_end:  # closes the thinking; in content, dropped
                if st == "reasoning":
                    self._switch(ev, "content")
            elif t == c.call and (self.tools is not None or st == "reasoning"):
                if self.tools is None:  # ends the thinking, stays text
                    self._switch(ev, "content")
                    self._text(ev, self.det.add([t]))
                    continue
                self._switch(ev, "content")
                if self.hold and not self.started:
                    self.after, self.cws, self.started = self.cws, "", True
                self.state = "call"
            else:
                self._text(ev, self.det.add([t]))
        if final:
            if self.state == "call":  # cut off inside a call: vLLM ends it there (its closed arguments)
                self._call(ev)
            self._text(ev, self.det.flush())
            if self.hold and not self.ncall:
                self._emit(ev, "content", self.cws + self.after)
                self.cws = self.after = ""
        return ev
