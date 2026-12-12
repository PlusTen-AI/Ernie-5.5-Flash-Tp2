"""The checkpoint's chat_template.jinja (beside this file, the model's copy) run as Hugging Face runs it (transformers'
chat-template environment: sandboxed jinja2, trim_blocks / lstrip_blocks, loopcontrols, its own tojson without HTML
escaping, raise_exception), with every client string marked so the tokenizer can tell the template's own text from the
client's. The template's markers and its own steps on a message are the model's (server/chat_model.py: THINK …
MSG_STARTS, prepare_message); the rest is common.

Marking: before rendering, each non-empty string the template can print that came from the client (message content
or a content list's text parts, reasoning, roles the template does not know, tool-call names / argument keys and values,
tool names / descriptions / parameter schemas, keys included) is wrapped as O + text + C, where O / C are two Unicode noncharacters that occur in
no client string of the request (chosen per request, so any text is allowed). The template compares, tests for
emptiness and concatenates client strings (json.dumps keeps the marks inside the quotes); whatever more it does to a
client string (MODEL: e.g. splitting an assistant content at its think-end marker, strip()) chat_model.prepare_message
does first, on the plain string, exactly as the template does it (so the template's own steps then find nothing left
to do). So the rendered text is the plain one with each client string marked in place. Splitting at the marks gives the
spans: template text, where the added tokens are the template's markers, and client text, which is never matched
against the added tokens."""
from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

import chat_model as M  # MODEL: the template's markers and message steps (server/chat_model.py)

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_template.jinja")

# the template's marker texts (its added tokens) the server uses — the thinking block and the tool-call block (chat.py's
# streaming parser and tool_choice forcing), the call body's grammar, the roles it knows, the chat_template_kwargs it
# takes, the role markers that open a message (P146's last-message checkpoint): chat_model.py
THINK, THINK_END, CALLS, CALLS_END, CALL, CALL_END = M.THINK, M.THINK_END, M.CALLS, M.CALLS_END, M.CALL, M.CALL_END
GRAMMAR, KNOWN_ROLES, KWARGS, MSG_STARTS = M.GRAMMAR, M.KNOWN_ROLES, M.KWARGS, M.MSG_STARTS

# noncharacters: never assigned, so text that has them is rare — the pair is still checked per request
_MARKS = [chr(c) for c in range(0xFDD0, 0xFDF0)] + [chr((p << 16) | 0xFFFE) for p in range(1, 17)] + \
         [chr((p << 16) | 0xFFFF) for p in range(1, 17)]


class TemplateError(ValueError):
    """The template refused the conversation (its raise_exception, or a shape it cannot render)."""


def _environment():
    """transformers' _compile_jinja_template environment."""
    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt):
        return datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env


def load_template(path=TEMPLATE):
    with open(path, encoding="utf-8") as f:
        return _environment().from_string(f.read())


# ---- the template's content format (vLLM's detector, vllm-project/vllm @ 1b9e16f vllm/renderers/hf.py:390-622) -------
# "openai": the template loops over a message's content (or a macro parameter it is passed to, or a variable named
# content), so vLLM hands it a message's content as the list of parts; "string": vLLM joins the text parts with "\n".
# The same AST walk on the same parse (transformers' environment); a template that does not parse → "string".
def _var(node, name):
    if isinstance(node, jinja2.nodes.Name):
        return node.ctx == "load" and node.name == name
    if isinstance(node, jinja2.nodes.Getattr) and "." in name:  # `ns.rest` matches the dotted alias "ns.rest"
        base, _, attr = name.rpartition(".")
        return node.attr == attr and _var(node.node, base)
    return False


def _attr(node, name, key):
    if isinstance(node, jinja2.nodes.Getitem):
        return _var(node.node, name) and isinstance(node.arg, jinja2.nodes.Const) and node.arg.value == key
    if isinstance(node, jinja2.nodes.Getattr):
        return _var(node.node, name) and node.attr == key
    return False


def _var_or_elems(node, name, key=None):
    if isinstance(node, jinja2.nodes.Filter):
        return node.node is not None and _var_or_elems(node.node, name, key)
    if isinstance(node, jinja2.nodes.Test):
        return _var_or_elems(node.node, name, key)
    if isinstance(node, jinja2.nodes.Getitem) and isinstance(node.arg, jinja2.nodes.Slice):
        return _var_or_elems(node.node, name, key)
    return _attr(node, name, key) if key else _var(node, name)


def _dotted(node):
    if isinstance(node, jinja2.nodes.NSRef):
        return f"{node.name}.{node.attr}"
    parts = []
    while isinstance(node, jinja2.nodes.Getattr):
        parts.append(node.attr)
        node = node.node
    if isinstance(node, jinja2.nodes.Name):
        parts.append(node.name)
        return ".".join(reversed(parts))
    return None


def _aliases(root, name):
    """name and every variable assigned from it (or its elements), namespace attributes included (BFS)."""
    yield name
    seen, todo = {name}, deque([name])
    while todo:
        rel = todo.popleft()
        for a in root.find_all(jinja2.nodes.Assign):
            lhs, rhs = a.target, a.node
            new = []
            if isinstance(lhs, jinja2.nodes.Name) and _var_or_elems(rhs, rel):
                new.append(lhs.name)
            if isinstance(lhs, jinja2.nodes.Name) and isinstance(rhs, jinja2.nodes.Call) and \
                    isinstance(rhs.node, jinja2.nodes.Name) and rhs.node.name == "namespace":
                new += [f"{lhs.name}.{k.key}" for k in rhs.kwargs if _var_or_elems(k.value, rel)]
            elif isinstance(lhs, (jinja2.nodes.Getattr, jinja2.nodes.NSRef)) and _var_or_elems(rhs, rel):
                d = _dotted(lhs)
                new += [d] if d is not None else []
            for n in new:
                yield n
                if n != rel and n not in seen:
                    seen.add(n)
                    todo.append(n)


def _loops_over_content(root):
    """Whether a loop iterates a message's content: `for x in message.content` (message a loop variable over
    messages or an alias of it), a loop in a macro over the parameter a message's content is passed to, or a loop
    outside macros over a variable named content (vLLM's _iter_nodes_assign_content_item)."""
    msgs = list(_aliases(root, "messages"))
    message = []
    for f in root.find_all(jinja2.nodes.For):
        if any(_var_or_elems(f.iter, v) for v in msgs):
            if not isinstance(f.target, jinja2.nodes.Name):
                raise ValueError("a messages loop with a tuple target")
            message.append(f.target.name)
    params_by_loop, in_macros = {}, set()
    for mac in root.find_all(jinja2.nodes.Macro):
        names, params = {a.name for a in mac.args}, set()
        for call in root.find_all(jinja2.nodes.Call):
            if isinstance(call.node, jinja2.nodes.Name) and call.node.name == mac.name:
                for i, arg in enumerate(call.args):
                    if i < len(mac.args) and any(_var_or_elems(arg, v, "content") for v in message):
                        params.add(mac.args[i].name)
                for kw in call.kwargs:
                    if isinstance(kw, jinja2.nodes.Keyword) and kw.key in names and \
                            any(_var_or_elems(kw.value, v, "content") for v in message):
                        params.add(kw.key)
        for loop in mac.find_all(jinja2.nodes.For):
            in_macros.add(id(loop))
            if params:
                params_by_loop[id(loop)] = params
    for loop in root.find_all(jinja2.nodes.For):
        it = loop.iter
        if any(_var_or_elems(it, v, "content") for v in message) or isinstance(it, jinja2.nodes.Name) and (
                it.name in params_by_loop.get(id(loop), ()) or (id(loop) not in in_macros and it.name == "content")):
            if not isinstance(loop.target, jinja2.nodes.Name):  # (vLLM asserts it; its detector then says "string")
                raise ValueError("a content loop with a tuple target")
            return True
    return False


def content_format(path=TEMPLATE, given="auto"):
    """"openai" or "string" (vLLM's resolve_chat_template_content_format, hf.py:701-777): given (MODEL:
    chat_model.CONTENT_FORMAT, vLLM's --chat-template-content-format; "auto" = detected from the template)."""
    if given != "auto":
        if given not in ("openai", "string"):
            raise ValueError(f"chat_model.CONTENT_FORMAT must be auto, openai or string, not {given!r}")
        return given
    try:
        with open(path, encoding="utf-8") as f:
            return "openai" if _loops_over_content(_environment().parse(f.read())) else "string"
    except Exception:  # no template, one that does not parse, a shape the walk refuses: vLLM's default
        return "string"


@dataclass(frozen=True)
class Rendered:
    """spans: (client, text) pieces in order; reasoning: the reply starts inside a thinking block (the prompt's last
    template think tag is an open <think>)."""
    spans: tuple
    reasoning: bool

    @property
    def text(self):
        return "".join(s for _, s in self.spans)


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _strings(v)


def _pick_marks(*trees):
    """The first two marks no client string contains (usually the first two: two scans of the text)."""
    strings, free = [s for t in trees for s in _strings(t)], []
    for m in _MARKS:
        if not any(m in s for s in strings):
            free.append(m)
            if len(free) == 2:
                return free[0], free[1]
    raise TemplateError("the request uses every reserved marker character")


class _Marker:
    def __init__(self, o, c):
        self.o, self.c = o, c

    def s(self, x):
        return self.o + x + self.c if isinstance(x, str) and x else x

    def tree(self, x):
        if isinstance(x, str):
            return self.s(x)
        if isinstance(x, dict):
            return {self.s(k): self.tree(v) for k, v in x.items()}
        if isinstance(x, list):
            return [self.tree(v) for v in x]
        return x

    def message(self, m):
        m = M.prepare_message(m)
        out = dict(m)
        if m["role"] not in KNOWN_ROLES:
            out["role"] = self.s(m["role"])
        c = m.get("content")  # a list (content format "openai", or media): its text parts marked, the rest as sent
        out["content"] = [dict(p, text=self.s(p["text"])) if isinstance(p, dict) and p.get("type") == "text" else
                          self.s(p) for p in c] if isinstance(c, list) else self.s(c)
        for k in ("reasoning", "reasoning_content"):
            if k in m:
                out[k] = self.s(m[k])
        if m.get("tool_calls"):
            out["tool_calls"] = [dict(tc, function=dict(tc["function"], name=self.s(tc["function"]["name"]),
                                                        arguments=self.tree(tc["function"]["arguments"])))
                                 for tc in m["tool_calls"]]
        return out

    def tool(self, t):
        f = dict(t["function"])
        for k in ("name", "description"):
            f[k] = self.s(f.get(k))
        f["parameters"] = self.tree(f.get("parameters"))
        return dict(t, function=f)


def _split(text, o, c):
    """O…C-marked text → ((client, piece), …), adjacent pieces of the same kind joined."""
    parts = text.split(o)
    spans = [(False, parts[0])] if parts[0] else []
    for p in parts[1:]:
        inner, sep, rest = p.partition(c)
        if not sep or c in rest:
            raise TemplateError("template output is not marked consistently")
        spans.append((True, inner))
        if rest:
            spans.append((False, rest))
    out = []
    for k, s in spans:
        if out and out[-1][0] == k:
            out[-1] = (k, out[-1][1] + s)
        else:
            out.append((k, s))
    return tuple(out)


def _opens_thinking(spans):
    """Whether the last think tag the template wrote opens a thinking block."""
    for client, s in reversed(spans):
        if client:
            continue
        a, b = (s.rfind(THINK) if THINK else -1), (s.rfind(THINK_END) if THINK_END else -1)
        if a >= 0 or b >= 0:
            return a > b
    return False


def render(template, messages, tools=None, tvars=None, kwargs=None, add_generation_prompt=True, plain=True):
    """messages / tools: already normalised as vLLM hands them to the template (chat.normalize_*). tvars: the template
    variables of the thinking decision (chat_model.template_vars, MODEL:). plain: mark client text (False: one template
    span — a plain tokenizer's view)."""
    kw = {k: v for k, v in (kwargs or {}).items() if k in KWARGS}
    if plain:
        o, c = _pick_marks(messages, tools)
        mk = _Marker(o, c)
        msgs = [mk.message(m) for m in messages]
        tl = [mk.tool(t) for t in tools] if tools else tools
    else:
        msgs, tl = messages, tools
    try:
        text = template.render(messages=msgs, tools=tl, add_generation_prompt=add_generation_prompt,
                               **(tvars or {}), **kw)
    except jinja2.exceptions.TemplateError as e:
        raise TemplateError(str(e)) from e
    except (TypeError, KeyError, AttributeError, ValueError) as e:
        raise TemplateError(f"the chat template cannot render this conversation: {e}") from e
    spans = _split(text, o, c) if plain else ((False, text),)
    return Rendered(spans, _opens_thinking(spans))
