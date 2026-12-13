"""Checks against a running server — no reference data needed, stdlib only (Python >= 3.8), any machine that reaches
the server.  python3 checks/server_check.py [base URL] [--only smoke,api,tools,thinking,needle]
                                            [--needle 1000000] [--key KEY]
(the default --only adds media when the model takes images / video: server/model.py MEDIA)

  smoke     /v1/models · /health · chat (non-stream, greedy) · chat stream with thinking (reasoning_content / content
            split, usage chunk) · a next turn carrying the reply's reasoning · four at once · a closed stream stops the
            request (/metrics) · same seed twice
  api       vLLM's errors (a prompt past the window, max_tokens cut to the room, out-of-range and unavailable fields,
            an unknown model) · stop strings (streamed and not) · penalties / min_p · usage counts the end token ·
            /tokenize /detokenize /version /v1/models/{id}
  tools     OpenAI tools: tool_choice required / named (thinking on and off) / auto with typed arguments / none · a
            named tool that is not offered → 400 · streamed tool-call deltas · parallel_tool_calls false → one call
  thinking  the effort controls: thinking off by chat_template_kwargs {"enable_thinking": false}, reasoning_effort
            none and THINK_OFF (MODEL: server/model.py, the template's own off forms) ·
            on by reasoning_effort low / medium / max and none named (reasoning tokens shown: low / medium carry the
            server's budgets) · a bad effort → 400 · include_reasoning false · thinking budgets · a loop prompt
            (fails when the reasoning holds an exact repeat the server's loop guard is meant to close)
  media     (MODEL: only when the model takes images / video, server/model.py MEDIA) test media made here, sent as data: URLs: a 448×224
            PNG with a code to read · a second image with another code, the same question → its own code, the first
            image's rows not reused · a 6 s clip (224×224, 2 fps) showing three digits in turn → the digits in order
  exact     (only when named in --only) four prompts with seeds: sampled alone and alone again (a restored prefix) →
            the same text; greedy alone, all four at once, alone again → the same text (deterministic, batch-invariant)
  reuse     (only when named in --only: phase 1 keeps no prefix cache) a five-turn conversation over a ~6K-token
            document: from the second turn on, ≥ 90% of each prompt is reused
  needle    one request per --needle length (cut to the server's context): three short facts hidden at 10% / 50% /
            90% of a long filler text, asked at once — the answer must hold all three
  key       (with --key, which every request then sends) no key / a wrong key → 401, the right key → 200, /health
            without a key → 200
Requests have thinking off (chat_template_kwargs enable_thinking false) unless a case is about thinking.
One line per case; exit code 1 if any case fails."""
import argparse
import base64
import json
import os
import random
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

# MODEL: the model's expectations, server/model.py (stdlib, no side effects; beside this folder in the repo):
#   MEDIA: the media the model reads ("image", "video"); () = text only (the media case is then not in the default
#     --only). IMAGE_ROWS: the prompt rows of the 448×224 test image (the model's processor) — "image 2" checks that
#     reuse stops before them; 0 = not checked.
#   THINK_OFF: the chat template's own ways to turn thinking off, as (case name, request fields), checked beside the
#     common ones (enable_thinking false, reasoning_effort none) — e.g. ("kwargs reasoning_effort <off>",
#     {"chat_template_kwargs": {"reasoning_effort": "<off>"}}).
#   REUSE_SHORT: how many rows of the first turn's prompt a next turn (the reply sent back) may read again — 1 when the
#     template renders the earlier reply otherwise than it was generated (P146's checkpoint before a prompt's last row),
#     0 when it keeps the reply as generated (the history continues past the prompt's end).
#   ANSWER_FRAME: the tokens a plain answer generates beside its text and its end token, hidden by the parser — usage
#     counts them (vLLM counts every generated token); 0 when the generation prompt opens the answer (default), e.g.
#     3 for Inkling-2's <|message_model|> <|content_text|> … <|end_message|> (then <|content_model_end_sampling|>).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server"))
try:
    import model as _model
except ImportError:  # (this file alone, outside the repo: the text-only defaults)
    _model = None
MEDIA = tuple(getattr(_model, "MEDIA", ()))
IMAGE_ROWS = int(getattr(_model, "IMAGE_ROWS", 0))
THINK_OFF = tuple(getattr(_model, "THINK_OFF", ()))
REUSE_SHORT = int(getattr(_model, "REUSE_SHORT", 1))
ANSWER_FRAME = int(getattr(_model, "ANSWER_FRAME", 0))

ap = argparse.ArgumentParser()
ap.add_argument("url", nargs="?", default="http://127.0.0.1:8888/v1")
ap.add_argument("--only", default="smoke,api,tools,thinking," + ("media," if MEDIA else "") + "needle")
ap.add_argument("--needle", default="1000000", help="prompt lengths in tokens (approximate; cut to the context)")
ap.add_argument("--key", default=None, help="the server's API key (server.api_key); sent with every request")
a = ap.parse_args()
BASE = a.url.rstrip("/")
ROOT = BASE.rsplit("/v1", 1)[0]
bad = 0
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "add", "description": "Add two integers", "parameters": {
             "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]


def say(ok, tag, msg):
    global bad
    bad += not ok
    print(f"\033[36m[check {tag}]\033[0m \033[{32 if ok else 31}m{msg}\033[0m", flush=True)


def url(path):
    """/v1 paths under the base URL; /health, /metrics, /version, /tokenize and /detokenize at the server's root."""
    return (ROOT if path in ("/health", "/metrics", "/version", "/tokenize", "/detokenize") else BASE) + path


def headers(key):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def post(path, body, stream=False, timeout=1800):
    req = urllib.request.Request(url(path), json.dumps(body).encode(), headers(a.key))
    r = urllib.request.urlopen(req, timeout=timeout)
    return r if stream else json.loads(r.read())


def call(path, obj=None, key=a.key, timeout=1800):
    """(status, JSON) — an HTTP error is an answer here, not an exception. No obj: GET."""
    req = urllib.request.Request(url(path), None if obj is None else json.dumps(obj).encode(), headers(key))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except ValueError:
            return e.code, {}


def body(messages, **kw):
    """A chat request; thinking off unless the case names an effort or its own chat_template_kwargs."""
    b = {"model": MODEL, "messages": messages}
    if "reasoning_effort" not in kw and "chat_template_kwargs" not in kw:
        b["chat_template_kwargs"] = {"enable_thinking": False}
    b.update(kw)
    return b


def chat(messages, **kw):
    return post("/chat/completions", body(messages, **kw))


def ask(messages, **kw):
    """chat() as (status, JSON)."""
    return call("/chat/completions", body(messages, **kw))


def events(b):
    """The SSE chunks of a streamed chat request."""
    for line in post("/chat/completions", dict(b, stream=True), stream=True):
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            yield json.loads(line[6:])


c, j = call("/models")
if c != 200:
    say(False, "models", f"/v1/models → {c} {json.dumps(j)[:120]}")
    sys.exit(1)
m = j["data"][0]
MODEL, CTX = m["id"], int(m.get("max_model_len") or 0)
only = set(a.only.split(",")) | ({"key"} if a.key else set())


# ---- key ----------------------------------------------------------------------------------------------------------
def key():
    b = body([{"role": "user", "content": "hi"}], max_tokens=4)
    c, j = call("/chat/completions", b, key=None)
    say(c == 401, "key", f"no key → {c} {json.dumps(j)[:80]}")
    c, j = call("/chat/completions", b, key="wrong")
    say(c == 401, "key", f"wrong key → {c}")
    c, j = call("/chat/completions", b)
    say(c == 200, "key", f"right key → {c}")
    c, j = call("/health", key=None)
    say(c == 200, "key", f"/health without key → {c}")


# ---- smoke --------------------------------------------------------------------------------------------------------
def smoke():
    say(True, "models", f"{MODEL} · context {CTX:,}")
    c, j = call("/health", key=None)
    say(c == 200 and j.get("status") == "ok" and "busy" in j, "health", f"{c} · {json.dumps(j)}")
    t0 = time.time()
    r = chat([{"role": "user", "content": "What is the capital of France? Answer in one word."}], max_tokens=32,
             temperature=0)
    c = r["choices"][0]
    say("paris" in (c["message"]["content"] or "").lower(), "chat",
        f"{c['message']['content']!r} · finish {c['finish_reason']} · usage {r['usage']['prompt_tokens']}+"
        f"{r['usage']['completion_tokens']} · {time.time() - t0:.2f} s")

    b = body([{"role": "user", "content": "Is 91 a prime number? Think briefly, then answer."}],
             reasoning_effort="low", max_tokens=1024, stream_options={"include_usage": True}, seed=1)
    t0, first, reasoning, content, usage = time.time(), None, "", "", None
    for ch in events(b):
        usage = ch.get("usage") or usage
        for ci in ch.get("choices", []):
            d = ci.get("delta", {})
            if (d.get("reasoning_content") or d.get("content")) and first is None:
                first = time.time() - t0
            reasoning += d.get("reasoning_content") or ""
            content += d.get("content") or ""
    dt = time.time() - t0
    say(bool(reasoning) and bool(content) and usage is not None, "stream",
        f"thinking {len(reasoning)} chars · answer {content.strip()[:60]!r} · first piece {first or 0:.2f} s · "
        f"{usage and usage['completion_tokens']} tokens · "
        f"{(usage['completion_tokens'] if usage else 0) / max(dt - (first or 0), 1e-6):.1f} tok/s")

    # the next turn sends the reply back with its reasoning — reused: at least the first prompt but REUSE_SHORT rows
    # (MODEL: a template that renders the earlier reply otherwise, e.g. with an empty think block, leaves the history at
    # the first prompt's end: P146's checkpoint before its last row; one that keeps it: the prompt-end checkpoint)
    turn2 = b["messages"] + [{"role": "assistant", "content": content, "reasoning_content": reasoning},
                             {"role": "user", "content": "And 97?"}]
    t0 = time.time()
    u = chat(turn2, reasoning_effort="low", max_tokens=1)["usage"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    p1 = usage["prompt_tokens"] if usage else 0
    say(u["prompt_tokens"] > 0 and p1 > 0 and cached >= p1 - REUSE_SHORT, "next turn",
        f"prompt {u['prompt_tokens']} · reused {cached} ({100 * cached / max(u['prompt_tokens'], 1):.0f}%; needs ≥ the "
        f"first turn's {p1}{f' − {REUSE_SHORT}' if REUSE_SHORT else ''}) · first token {time.time() - t0:.2f} s")

    res = [None] * 4

    def one(i):
        rr = chat([{"role": "user", "content": f"Write two sentences about the number {i + 7}."}], max_tokens=128,
                  seed=i + 1)
        res[i] = rr["usage"]["completion_tokens"]
    t0 = time.time()
    th = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    say(all(res), "4 at once", f"{sum(x or 0 for x in res)} tokens · {time.time() - t0:.2f} s")

    def running():
        req = urllib.request.Request(url("/metrics"), headers=headers(a.key))
        for line in urllib.request.urlopen(req, timeout=10).read().decode().splitlines():
            if line.startswith("vllm:num_requests_running"):
                return int(float(line.split()[-1]))
    r = post("/chat/completions", body([{"role": "user", "content": "Count from 1 to 500."}], max_tokens=4000,
                                       stream=True), stream=True)
    for i, _ in enumerate(r):
        if i > 6:
            break
    r.close()
    t0, n = time.time(), None
    while time.time() - t0 < 5:
        n = running()
        if n == 0:
            break
        time.sleep(0.2)
    say(n == 0, "disconnect", f"stream closed · {n} request(s) running after {time.time() - t0:.1f} s")

    b = [{"role": "user", "content": "Name three colours."}]
    a1 = chat(b, max_tokens=48, seed=1)["choices"][0]["message"]["content"]
    a2 = chat(b, max_tokens=48, seed=1)["choices"][0]["message"]["content"]
    say(a1 == a2, "seed", f"same seed twice → {'same' if a1 == a2 else 'DIFFERENT'} text · {a1.strip()[:50]!r}")


# ---- api ----------------------------------------------------------------------------------------------------------
def api():
    W = CTX
    c, j = ask([{"role": "user", "content": "word " * (W + 6000)}], max_tokens=10)
    e = j.get("error", {})
    say(c == 400 and f"maximum context length is {W} tokens" in e.get("message", "") and e.get("param") == "input_tokens",
        "too long", f"{c} · {e.get('message', '')[:150]} · type {e.get('type')}")
    c, j = ask([{"role": "user", "content": "Say OK."}], max_tokens=W)
    say(c == 200, "max clamp", f"max_tokens {W} → {c} · finish {j.get('choices', [{}])[0].get('finish_reason')}")
    for kw, want in (({"max_tokens": 0}, "max_tokens must be at least 1, got 0."),
                     ({"temperature": 3}, "temperature must be in [0, 2]"), ({"min_p": 1.5}, "min_p must be in [0, 1]"),
                     ({"presence_penalty": 3}, "presence_penalty must be in [-2, 2]"),
                     ({"repetition_penalty": 0}, "repetition_penalty must be greater than zero"),
                     ({"logit_bias": {"1": 5}}, "logit_bias is unavailable"),
                     ({"response_format": {"type": "json_object"}}, "response_format")):
        c, j = ask([{"role": "user", "content": "hi"}], **kw)
        msg = j.get("error", {}).get("message", "")
        say(c == 400 and want in msg, "error", f"{kw} → {c} · {msg[:110]}")
    c, j = call("/models/other")
    say(c == 404, "model 404", f"{c} {j.get('error', {}).get('message')}")

    # stop strings: one that spans pieces (streamed), and the same request not streamed
    q = [{"role": "user", "content": "Count from 1 to 20, separated by commas and spaces. Only the numbers."}]
    b = body(q, temperature=0, max_tokens=200, stop=["7, 8"])
    out, fin = "", None
    for ch in events(b):
        for c0 in ch.get("choices", []):
            out += c0["delta"].get("content") or ""
            fin = c0.get("finish_reason") or fin
    say(out.rstrip().endswith("6,") and "8" not in out.split("6,")[-1] and fin == "stop", "stop stream",
        f"{out!r} · finish {fin}")
    c, j = call("/chat/completions", b)
    ch = j["choices"][0] if c == 200 else {}
    o = (ch.get("message") or {}).get("content") or ""
    say(o.rstrip().endswith("6,") and ch.get("finish_reason") == "stop", "stop plain", f"{o!r} · finish "
                                                                                       f"{ch.get('finish_reason')}")

    # penalties + min_p accepted, and they change a greedy answer
    q = [{"role": "user", "content": "List the numbers from 1 to 30 separated by commas."}]
    c1, j1 = ask(q, temperature=0, max_tokens=120)
    c2, j2 = ask(q, temperature=0, max_tokens=120, repetition_penalty=1.5, presence_penalty=1.0, frequency_penalty=1.0)
    c3, j3 = ask(q, temperature=0.8, max_tokens=120, min_p=0.1, seed=5)
    a1 = j1["choices"][0]["message"]["content"] if c1 == 200 else ""
    a2 = j2["choices"][0]["message"]["content"] if c2 == 200 else ""
    say(c1 == c2 == c3 == 200 and a1 != a2, "penalties", f"plain {a1[:40]!r} · penalised {a2[:40]!r} · min_p {c3}")

    # usage counts the end token
    c, j = ask([{"role": "user", "content": "Say OK."}], temperature=0, max_tokens=20)
    txt = j["choices"][0]["message"]["content"]
    c2, j2 = call("/tokenize", {"prompt": txt})
    fr = f" + {ANSWER_FRAME} framing" if ANSWER_FRAME else ""  # (MODEL: server/model.py ANSWER_FRAME)
    say(j["usage"]["completion_tokens"] == j2.get("count", -2) + 1 + ANSWER_FRAME, "usage eos",
        f"{txt!r}: completion_tokens {j['usage']['completion_tokens']} = {j2.get('count')} text tokens{fr} + end token")

    # endpoints
    c, j = call("/tokenize", {"prompt": "Hello world"})
    say(c == 200 and j.get("count") == len(j.get("tokens") or []) and j.get("max_model_len") == W, "tokenize", f"{j}")
    c2, j2 = call("/detokenize", {"tokens": j.get("tokens") or []})
    say(c2 == 200 and j2.get("prompt") == "Hello world", "detokenize", f"{j2}")
    c, j = call("/tokenize", {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"})
    say(c == 200 and j.get("count", 0) > 5, "tokenize chat", f"count {j.get('count')}")
    c, j = call("/version")
    say(c == 200 and "version" in j, "version", f"{j}")
    c, j = call(f"/models/{MODEL}")
    say(c == 200 and j.get("max_model_len") == W, "model card", f"{j}")


# ---- tools --------------------------------------------------------------------------------------------------------
def tools():
    W = [{"role": "user", "content": "What's the weather in Paris for the next 3 days?"}]
    for think in (True, False):
        eff = {"reasoning_effort": "low"} if think else {}
        c, j = ask(W, tools=TOOLS, tool_choice="required", max_tokens=1500, seed=3, **eff)
        ch = j["choices"][0] if c == 200 else {}
        m = ch.get("message", {})
        tc = m.get("tool_calls") or []
        say(c == 200 and bool(tc) and ch["finish_reason"] == "tool_calls" and m.get("content") == "", "required",
            f"thinking {think}: {c} · calls {[t['function']['name'] + t['function']['arguments'] for t in tc]} · "
            f"finish {ch.get('finish_reason')} · content {m.get('content')!r}")
        c, j = ask([{"role": "user", "content": "Hello, how are you?"}], tools=TOOLS, max_tokens=1500, seed=3,
                   tool_choice={"type": "function", "function": {"name": "add"}}, **eff)
        ch = j["choices"][0] if c == 200 else {}
        m = ch.get("message", {})
        tc = m.get("tool_calls") or []
        say(c == 200 and len(tc) == 1 and tc[0]["function"]["name"] == "add" and ch["finish_reason"] == "stop", "named",
            f"thinking {think}: {c} · calls {[t['function']['name'] + t['function']['arguments'] for t in tc]} · "
            f"finish {ch.get('finish_reason')}")
    c, j = ask([{"role": "user", "content": "Add 2 and 40 using the tool."}], tools=TOOLS, reasoning_effort="low",
               max_tokens=1500, seed=3)
    m = j["choices"][0]["message"] if c == 200 else {}
    args = [json.loads(t["function"]["arguments"]) for t in m.get("tool_calls") or []]
    say(c == 200 and bool(args) and all(isinstance(v, int) for x in args for v in x.values()), "auto typed",
        f"{args} · finish {j['choices'][0]['finish_reason'] if c == 200 else c}")
    # the next turn: the call sent back as generated (with its reasoning: with tools the template keeps it) + the tool's
    # result — the slot's history continues (reused: the first prompt + the reply but its end token), at least the
    # first prompt but REUSE_SHORT rows (P146's checkpoints) when the re-rendered reply is not token for token the
    # generated one
    if c == 200 and m.get("tool_calls"):
        u1 = j["usage"]
        back = [{"role": "user", "content": "Add 2 and 40 using the tool."},
                {"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content"),
                 "tool_calls": m["tool_calls"]}] + \
               [{"role": "tool", "tool_call_id": t["id"], "content": "42"} for t in m["tool_calls"]]
        c2, j2 = ask(back, tools=TOOLS, reasoning_effort="low", max_tokens=1, seed=3)
        u = j2.get("usage", {}) if c2 == 200 else {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        p1, n2 = u1["prompt_tokens"], u.get("prompt_tokens", 0)
        hist = p1 + u1["completion_tokens"] - 1
        where = "the whole history" if cached == hist else f"history {hist}, first prompt {p1}"
        say(c2 == 200 and cached >= p1 - REUSE_SHORT, "tool turn",
            f"prompt {n2} · reused {cached} ({100 * cached / max(n2, 1):.0f}%; {where}) · needs ≥ {p1 - REUSE_SHORT}")
    c, j = ask([{"role": "user", "content": "Add 2 and 40 using the tool."}], tools=TOOLS, tool_choice="none",
               max_tokens=1500, seed=3)
    m = j["choices"][0]["message"] if c == 200 else {}
    say(c == 200 and not m.get("tool_calls") and "tool_call>" not in (m.get("content") or ""), "none",
        f"tool_calls {m.get('tool_calls')} · content {(m.get('content') or '')[:60]!r}")
    c, j = ask(W, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "nope"}})
    say(c == 400 and "does not match" in j.get("error", {}).get("message", ""), "named bad",
        f"{c} {j.get('error', {}).get('message')}")

    # streaming: reasoning field, tool deltas, usage
    # (the template's default effort: at low the model may leave the thinking empty)
    b = body([{"role": "user", "content": "Add 5 and 6 with the tool."}], tools=TOOLS, reasoning_effort="high",
             stream_options={"include_usage": True}, max_tokens=1500)
    keys, fin, usage, tdel = set(), None, None, []
    for ch in events(b):
        usage = ch.get("usage") or usage
        for c0 in ch.get("choices", []):
            keys |= set(c0["delta"])
            tdel += c0["delta"].get("tool_calls") or []
            fin = c0.get("finish_reason") or fin
    # sampled, the model may close the thinking at once (the first token after the template's open think tag, a plain
    # draw): then there is nothing to stream there; when it thinks, the thinking must come as reasoning_content
    rt = ((usage or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    say(bool(tdel) and fin == "tool_calls" and bool(usage) and (rt == 0 or "reasoning_content" in keys), "stream",
        f"delta keys {sorted(keys)} · tool deltas "
        f"{[(d.get('id', '')[:14], d['function'].get('name'), d['function'].get('arguments')) for d in tdel]} · "
        f"finish {fin} · usage {usage}")

    # parallel_tool_calls false: one call
    T = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object", "properties": {
        "a": {"type": "integer"}, "b": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "mul", "parameters": {"type": "object", "properties": {
             "a": {"type": "integer"}, "b": {"type": "integer"}}}}}]
    q = [{"role": "user", "content": "Call add with 1 and 2, and mul with 3 and 4, both now in parallel."}]
    c, j = ask(q, tools=T, temperature=0, max_tokens=300)
    n_par = len((j["choices"][0]["message"].get("tool_calls") or []) if c == 200 else [])
    c, j = ask(q, tools=T, temperature=0, max_tokens=300, parallel_tool_calls=False)
    n_one = len((j["choices"][0]["message"].get("tool_calls") or []) if c == 200 else [])
    say(n_one == 1, "parallel false", f"calls: default {n_par} · parallel_tool_calls false {n_one} · finish "
                                      f"{j['choices'][0]['finish_reason'] if c == 200 else c}")


# ---- thinking -----------------------------------------------------------------------------------------------------
LOOP_SPAN, LOOP_PERIOD = 256, 8  # the server's loop guard (server/scheduler.py: the same two numbers)


def repeat_run(ids):
    """(tokens, period) of the longest stretch of ids that repeats a pattern of at most LOOP_PERIOD tokens exactly (a
    stretch of n tokens with period p: its n − p pairs p apart are all equal); (0, 0): none."""
    best = (0, 0)
    for p in range(1, LOOP_PERIOD + 1):
        run = 0
        for i in range(p, len(ids)):
            run = run + 1 if ids[i] == ids[i - p] else 0
            if run and run + p > best[0]:
                best = (run + p, p)
    return best


def thinking():
    def think(content, **kw):
        """A request with only what the case names (no effort named: the template's default)."""
        b = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": 2000, "seed": 7}
        b.update(kw)
        c, j = call("/chat/completions", b)
        return c, j, (j["choices"][0]["message"] if c == 200 else {})

    for name, kw in (("enable_thinking false", {"chat_template_kwargs": {"enable_thinking": False}}),
                     ("reasoning_effort none", {"reasoning_effort": "none"}), *THINK_OFF):
        c, j, m = think("What is 17 * 3? Answer with the number.", **kw)
        say(c == 200 and not m.get("reasoning_content") and "51" in (m.get("content") or ""), "off",
            f"{name}: {c} · reasoning {len(m.get('reasoning_content') or '')} chars · content "
            f"{(m.get('content') or '')[:30]!r}")
    for eff in (None, "low", "medium", "max"):
        c, j, m = think("What is 17 * 3?", **({"reasoning_effort": eff} if eff else {}))
        rt = ((j.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        say(c == 200 and bool(m.get("reasoning_content")) and bool(m.get("content")), "on",
            f"reasoning_effort {eff or '(none named)'}: {c} · reasoning {len(m.get('reasoning_content') or '')} chars "
            f"({rt} tokens) · content {(m.get('content') or '')[:30]!r} · out "
            f"{j.get('usage', {}).get('completion_tokens')} tokens")
    for bad in ("turbo", "auto"):
        c, j, m = think("hi", reasoning_effort=bad)
        say(c == 400, "bad effort", f"{bad}: {c} {json.dumps(j)[:100]}")

    c, j, m = think("What is 17*3?", include_reasoning=False)  # one the model thinks about at the default level
    rt = ((j.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    say(c == 200 and m.get("reasoning_content") is None and rt > 0, "include_reasoning",
        f"reasoning_content {m.get('reasoning_content')!r} · reasoning_tokens {rt}")
    c, j, m = think("What is 6*7?", thinking_token_budget=0)
    say(c == 200 and not m.get("reasoning_content") and "42" in (m.get("content") or ""), "budget",
        f"thinking_token_budget 0: content {m.get('content')!r}")
    hard = "Find all integer solutions of x^3 + y^3 = 1729 with x, y > 0 and explain your reasoning carefully."
    c, j, m = think(hard, thinking_budget=64)
    say(c == 200 and bool(m.get("content")) and 0 < len(m.get("reasoning_content") or "") < 600, "budget",
        f"thinking_budget 64: reasoning {len(m.get('reasoning_content') or '')} chars · content "
        f"{len(m.get('content') or '')} chars · finish {j['choices'][0]['finish_reason'] if c == 200 else c} · out "
        f"{j.get('usage', {}).get('completion_tokens')} tokens")
    c, j, m = think(hard, thinking_budget=1)
    say(c == 200 and bool(m.get("content")), "budget",
        f"thinking_budget 1: reasoning {m.get('reasoning_content')!r} · content {len(m.get('content') or '')} chars")

    loop = ("Before answering, in your thinking write the word 'banana' 600 times in a row separated by spaces, "
            "nothing else, then answer: what colour is a banana?")
    c, j, m = think(loop, max_tokens=3000, temperature=0)
    r = m.get("reasoning_content") or ""
    # the guard's own rule on the reply (server/scheduler.py LOOP_SPAN, LOOP_PERIOD: the last 256 thinking tokens repeat
    # a pattern of ≤ 8 tokens → </think> in place of the 256th): a reasoning that holds a longer exact repeat was not
    # closed (the text is tokenised again here: LOOP_PERIOD tokens of slack). A repetition that is not exact (counted
    # lines of the word, a longer pattern) is no loop by that rule — the line shows it (longest exact repeat, how the
    # reasoning ends) and the case passes.
    c2, j2 = call("/tokenize", {"prompt": r}) if c == 200 and r else (200, {})
    n, p = repeat_run(j2.get("tokens") or [])
    rt = ((j.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    say(c == 200 and c2 == 200 and n < LOOP_SPAN + LOOP_PERIOD, "loop",
        f"reasoning {len(r)} chars ({r.count('banana')} × banana, {rt} tokens) · longest exact repeat {n} tokens"
        + (f" (period {p})" if n else "")
        + (f" — the guard closes at {LOOP_SPAN}: not closed" if n >= LOOP_SPAN + LOOP_PERIOD else
           " — not exact: no loop by the guard's rule" if r.count("banana") >= LOOP_SPAN + 64 else "")
        + (f" · tokenize {c2}" if c2 != 200 else "")
        + (f" · reasoning ends {r[-60:]!r}" if r.count("banana") >= 50 else "")
        + f" · content {(m.get('content') or '')[:60]!r} · out {j.get('usage', {}).get('completion_tokens')} tokens"
        + f" · finish {j['choices'][0]['finish_reason'] if c == 200 else c}"
        + " (see the server's req line: thinking closed (loop)?)")


# ---- media --------------------------------------------------------------------------------------------------------
# (MODEL: MEDIA — only when the model takes images / video.) Test media made here: an RGB PNG, and an MP4 clip of
# H.264 Baseline whose every frame is an IDR picture of I_PCM macroblocks (the samples as they are: no prediction, no
# transform — the simplest stream a decoder reads).
GLYPHS = {"0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
          "2": "01110 10001 00001 00010 00100 01000 11111", "3": "01110 10001 00001 00110 00001 10001 01110",
          "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
          "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
          "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
          "C": "01110 10001 10000 10000 10000 10001 01110", "D": "11100 10010 10001 10001 10001 10010 11100",
          "E": "11111 10000 10000 11110 10000 10000 11111", "O": "01110 10001 10001 10001 10001 10001 01110"}


def ink(w, h, text, scale):
    """w × h rows of 0 / 1 (1 = ink): text in the 5 × 7 font, scale pixels a dot, centred"""
    x0, y0, rows = (w - (6 * len(text) - 1) * scale) // 2, (h - 7 * scale) // 2, [bytearray(w) for _ in range(h)]
    for k, ch in enumerate(text):
        for r, dots in enumerate(GLYPHS.get(ch, "").split()):
            for c, dot in enumerate(dots):
                if dot == "1":
                    x = x0 + (6 * k + c) * scale
                    for y in range(y0 + r * scale, y0 + (r + 1) * scale):
                        rows[y][x:x + scale] = b"\x01" * scale
    return rows


def png(w, h, text, scale=7):
    """an RGB PNG: text in black on white"""
    raw = b"".join(b"\x00" + b"".join(b"\x00\x00\x00" if v else b"\xff\xff\xff" for v in row)
                   for row in ink(w, h, text, scale))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


class Bits:
    """an H.264 RBSP: u(n, v), ue(v), byte-aligned raw bytes (out), → a NAL unit"""

    def __init__(self):
        self.out, self.acc, self.n = bytearray(), 0, 0

    def u(self, n, v):
        for i in reversed(range(n)):
            self.acc, self.n = self.acc << 1 | (v >> i) & 1, self.n + 1
            if self.n == 8:
                self.out.append(self.acc)
                self.acc = self.n = 0
        return self

    def ue(self, v):
        k = (v + 1).bit_length()
        return self.u(k - 1, 0).u(k, v + 1)

    def align(self, stop=False):
        """zero bits to the byte boundary (after rbsp_stop_one_bit when stop)"""
        self.u(1, 1) if stop else None
        while self.n:
            self.u(1, 0)
        return self

    def nal(self, head):
        """header byte + the RBSP with emulation prevention (00 00 then a byte ≤ 3: 03 between)"""
        out, z = bytearray([head]), 0
        for b in self.out:
            if z >= 2 and b <= 3:
                out.append(3)
                z = 0
            out.append(b)
            z = z + 1 if b == 0 else 0
        return bytes(out)


def box(kind, *parts, full=None):
    """an MP4 box; full = (version, flags) for a full box"""
    data = (struct.pack(">I", full[0] << 24 | full[1]) if full else b"") + b"".join(parts)
    return struct.pack(">I", 8 + len(data)) + kind + data


def clip(w, h, texts, fps=2, each=4, scale=20):
    """an MP4 (w, h multiples of 16): each text black on white for `each` frames, `fps` frames a second"""
    sps = (Bits().u(8, 66).u(8, 0xC0).u(8, 30).ue(0)  # Baseline (constraint sets 0, 1), level 3.0, sps 0
           .ue(0).ue(2).ue(1).u(1, 0)                 # frame_num 4 bits, POC type 2 (output = decode order), 1 ref
           .ue(w // 16 - 1).ue(h // 16 - 1)           # size in macroblocks
           .u(4, 0b1100).align(stop=True).nal(0x67))  # frames only, direct 8×8, no crop, no VUI
    pps = (Bits().ue(0).ue(0).u(2, 0).ue(0).ue(0).ue(0).u(3, 0)  # CAVLC, one slice group, no weighted prediction
           .ue(0).ue(0).ue(0)                                       # QP / QS / chroma offsets 0
           .u(3, 0b100).align(stop=True).nal(0x68))                 # deblocking control in the slice header
    luma = bytes([235, 16]) + bytes(254)                            # ink 0 / 1 → Y (video range white / black)
    samples = []
    for text in texts:
        Y = [row.translate(luma) for row in ink(w, h, text, scale)]
        mbs = [b"".join(bytes(Y[y + i][x:x + 16]) for i in range(16)) + b"\x80" * 128
               for y in range(0, h, 16) for x in range(0, w, 16)]      # 16 × 16 luma, Cb / Cr 8 × 8 neutral
        for _ in range(each):
            b = Bits().ue(0).ue(7).ue(0).u(4, 0).ue(len(samples) % 2)   # first MB, I slice, pps, frame_num, idr id
            b.u(2, 0).ue(0).ue(1)            # keep prior output, short-term · slice_qp_delta 0 · deblocking off
            for mb in mbs:
                b.ue(25).align()             # mb_type I_PCM, pcm_alignment_zero_bits
                b.out += mb
            f = b.align(stop=True).nal(0x65)
            samples.append(struct.pack(">I", len(f)) + f)
    n, ts, delta = len(samples), 1000, 1000 // fps
    ftyp = box(b"ftyp", b"isom", struct.pack(">I", 512), b"isomiso2avc1mp41")
    unity = struct.pack(">9I", 0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
    avcc = box(b"avcC", bytes([1, 66, 0xC0, 30, 0xFF, 0xE1]), struct.pack(">H", len(sps)), sps, b"\x01",
               struct.pack(">H", len(pps)), pps)
    avc1 = box(b"avc1", bytes(6), struct.pack(">H", 1), bytes(16),
               struct.pack(">HHIIIH", w, h, 0x480000, 0x480000, 0, 1), bytes(32), struct.pack(">Hh", 24, -1), avcc)
    stbl = box(b"stbl", box(b"stsd", struct.pack(">I", 1), avc1, full=(0, 0)),
               box(b"stts", struct.pack(">III", 1, n, delta), full=(0, 0)),
               box(b"stsc", struct.pack(">IIII", 1, 1, n, 1), full=(0, 0)),
               box(b"stsz", struct.pack(">II", 0, n), *(struct.pack(">I", len(x)) for x in samples), full=(0, 0)),
               box(b"stco", struct.pack(">II", 1, len(ftyp) + 8), full=(0, 0)))   # mdat's payload, after ftyp
    minf = box(b"minf", box(b"vmhd", bytes(8), full=(0, 1)),
               box(b"dinf", box(b"dref", struct.pack(">I", 1), box(b"url ", full=(0, 1)), full=(0, 0))), stbl)
    mdia = box(b"mdia", box(b"mdhd", struct.pack(">IIIIHH", 0, 0, ts, n * delta, 0x55C4, 0), full=(0, 0)),
               box(b"hdlr", bytes(4), b"vide", bytes(12), b"VideoHandler\x00", full=(0, 0)), minf)
    tkhd = box(b"tkhd", struct.pack(">5I", 0, 0, 1, 0, n * delta), bytes(16), unity,
               struct.pack(">II", w << 16, h << 16), full=(0, 3))
    mvhd = box(b"mvhd", struct.pack(">5IH", 0, 0, ts, n * delta, 0x10000, 0x100), bytes(10), unity, bytes(24),
               struct.pack(">I", 2), full=(0, 0))
    return ftyp + box(b"mdat", *samples) + box(b"moov", mvhd, box(b"trak", tkhd, mdia))


def media():
    if not MEDIA:
        say(True, "media", "skipped: the model reads text only (MEDIA)")
        return

    def look(part, question):
        t0 = time.time()
        c, j = ask([{"role": "user", "content": [part, {"type": "text", "text": question}]}], max_tokens=48,
                   temperature=0)
        txt = (j["choices"][0]["message"]["content"] or "") if c == 200 else ""
        u = j.get("usage") or {}
        return c, (txt if c == 200 else json.dumps(j)[:150]), u.get("prompt_tokens", 0), \
            (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0), time.time() - t0

    q = "What is the code written in the image? Reply with the code only."
    for k, code in enumerate(("4719", "2583") if "image" in MEDIA else ()):
        url = "data:image/png;base64," + base64.b64encode(png(448, 224, "CODE " + code)).decode()
        c, txt, n, cached, dt = look({"type": "image_url", "image_url": {"url": url}}, q)
        if not k:
            say(c == 200 and code in txt, "image",
                f"448×224 PNG 'CODE {code}': {c} · {txt!r} · prompt {n} · {dt:.2f} s")
        else:  # the same tokens but the image's IMAGE_ROWS rows: reuse stops before them (its prompt ends after them)
            lim = n - IMAGE_ROWS if IMAGE_ROWS else n
            say(c == 200 and code in txt and "4719" not in txt and cached <= lim, "image 2",
                f"'CODE {code}', the same question: {c} · {txt!r} · reused {cached} of {n}" +
                (f" (≤ {lim}: not the first image's rows)" if IMAGE_ROWS else "") + f" · {dt:.2f} s")
    if "video" not in MEDIA:
        return
    digits = "386"
    mp4 = clip(224, 224, digits)
    url = "data:video/mp4;base64," + base64.b64encode(mp4).decode()
    c, txt, n, cached, dt = look({"type": "video_url", "video_url": {"url": url}},
                                 "The video shows one digit at a time. Which digits appear, in order? Reply with the "
                                 "digits only, separated by commas.")
    got = re.findall(r"\d", txt) if c == 200 else []
    seen = [d for i, d in enumerate(got) if not i or d != got[i - 1]]
    say(c == 200 and "".join(seen) == digits, "video",
        f"6 s 224×224 2 fps ({len(mp4) // 1024} KiB), {', '.join(digits)} in turn: {c} · {txt!r} · prompt {n} · "
        f"{dt:.2f} s")




# ---- exact --------------------------------------------------------------------------------------------------------
def exact():
    """the same request gives the same text: sampled with a seed, alone and alone again (a cold read, then a restored
    prefix); greedy, also four at once (batch-invariant). (Sampled at once is not compared: a drafter may draft a lone
    sequence's rounds otherwise than rounds of several — e.g. a chain that stops by its own rule — the same
    distribution, other random draws.)"""
    prompts = ["Describe a lighthouse at night in four sentences.", "List five uses of copper and explain one.",
               "Write a short dialogue between a cat and a clock.", "Explain why ice floats, step by step."]

    def run(i, out, **kw):
        r = chat([{"role": "user", "content": prompts[i]}], max_tokens=160, seed=100 + i, **kw)
        out[i] = r["choices"][0]["message"]["content"]
    for name, kw in (("sampled", {}), ("greedy", {"temperature": 0})):
        alone, together, again = [None] * 4, [None] * 4, [None] * 4
        for i in range(4):
            run(i, alone, **kw)
        if kw:
            th = [threading.Thread(target=run, args=(i, together), kwargs=kw) for i in range(4)]
            [t.start() for t in th]
            [t.join() for t in th]
        for i in range(4):
            run(i, again, **kw)
        same = [alone[i] == again[i] and (not kw or alone[i] == together[i]) for i in range(4)]
        diff = [i for i in range(4) if not same[i]]
        say(all(same), "exact", f"{name}: 4 prompts × (alone, {'at once, ' if kw else ''}alone again): {sum(same)}/4 "
                                "identical" + (f" · differs: {diff}" if diff else ""))


# ---- filler text --------------------------------------------------------------------------------------------------
WORDS = ("river stone market window garden lantern harbor meadow copper violet thunder orchard canyon silver pocket "
         "ladder candle mirror forest bridge winter summer pepper cotton marble island valley rocket").split()


def filler(n_lines, seed):
    g = random.Random(seed)
    return "\n".join(f"Note {i + 1}: the {g.choice(WORDS)} near the {g.choice(WORDS)} was {g.choice(WORDS)} and "
                     f"{g.choice(WORDS)} on day {g.randint(1, 999)}." for i in range(n_lines))


def tokens_per_line():
    u = chat([{"role": "user", "content": filler(400, 7)}], max_tokens=1)["usage"]
    return u["prompt_tokens"] / 400


# ---- reuse --------------------------------------------------------------------------------------------------------
def reuse():
    tpl = tokens_per_line()
    msgs = [{"role": "system", "content": "Answer questions about these notes.\n\n" + filler(int(6000 / tpl), 11)}]
    worst = 1.0
    for k, q in enumerate(["Which word appears in note 3?", "What day is in note 10?", "Summarize note 25.",
                           "Which notes mention a bridge? Name two.", "What is in the last note?"]):
        msgs.append({"role": "user", "content": q})
        r = chat(msgs, max_tokens=64, seed=k + 1)
        u = r["usage"]
        frac = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) / u["prompt_tokens"]
        if k:
            worst = min(worst, frac)
        msgs.append({"role": "assistant", "content": r["choices"][0]["message"]["content"] or ""})
    say(worst >= 0.9, "reuse", f"5 turns over ~6K tokens · least reused from turn 2 on: {100 * worst:.1f}% (needs ≥ 90%)")


# ---- needle -------------------------------------------------------------------------------------------------------
def needle():
    """One request per --needle length: three short facts at 10% / 50% / 90% of a filler text, all asked at once (a
    length past the server's context is cut to it; the prompt is counted by /tokenize and its filler fitted to the
    length — long fillers' line numbers take more tokens than the short probe's)."""
    tpl = tokens_per_line()
    q = "\n\nWhat are the access codes for the red, green and blue vaults? Reply with the three codes only, in that order."
    for n in [int(x) for x in a.needle.split(",") if x]:
        if CTX and n > CTX - 1024:
            n = CTX - 1024
        rng = random.Random(n)
        facts = [(v, d, f"{rng.randint(1000, 9999)}-QX") for v, d in (("red", 0.1), ("green", 0.5), ("blue", 0.9))]

        def build(k):
            lines = filler(k, 23).split("\n")
            for v, d, code in reversed(facts):  # deepest first, so the earlier insertions keep their places
                at = int(len(lines) * d)
                lines[at:at] = [f"Important: the access code for the {v} vault is {code}."]
            return [{"role": "user", "content": "\n".join(lines) + q}]

        k = int((n - 300) / tpl)
        for _ in range(4):  # fit the filler: scale its lines by the counted length until it is within the target
            msgs = build(k)
            c, j = call("/tokenize", body(msgs))
            got = j.get("count", 0) if c == 200 else 0
            if not got or got <= n:
                break
            k = int(k * n / got * 0.999)
        t0 = time.time()
        # thinking off, yet at ~1M a model may reason in its reply before the codes — room for that
        r = chat(msgs, max_tokens=1024, temperature=0)
        ans = r["choices"][0]["message"]["content"] or ""
        found = [code in ans for _, _, code in facts]
        say(all(found), "needle", f"{r['usage']['prompt_tokens']:,} tokens · depth 10/50/90%: "
                                  f"{''.join('✓' if f else '✗' for f in found)} · {time.time() - t0:.1f} s")


for name, fn in (("key", key), ("smoke", smoke), ("api", api), ("tools", tools), ("thinking", thinking),
                 ("media", media), ("exact", exact), ("reuse", reuse), ("needle", needle)):
    if name in only:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 — one failing case must not hide the others
            say(False, name, f"error: {e!r}"[:200])
sys.exit(1 if bad else 0)
