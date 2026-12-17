"""OpenAI-compatible HTTP front (rank 0), shaped like vLLM's: /v1/models, /v1/chat/completions, /v1/completions,
/health. Sampling: request value → generation_config default → OpenAI default (vLLM's priority). Streaming is SSE with
reasoning_content / content / tool_calls deltas, opened by the role chunk when the first token is generated (vLLM's: with
the engine's first output — not before the prefill; a reply whose first tokens the parser hides still marks its first
token); `stream_options.include_usage` adds a usage chunk (completion_tokens = every generated token: hidden ones and
the end token too, as vLLM); usage carries prompt_tokens_details.cached_tokens (prefix reuse: the prompt tokens not read
again — a slot's history continued, or a prefix checkpoint restored). A dropped client cancels its request. Parameters
the engine does not implement (logprobs, n > 1, guided decoding, stop_token_ids, min_tokens, suffix, `echo` without
logprobs, several prompts in one /v1/completions request) are refused with 400 rather than silently ignored.
A prompt is checked before it is queued (vLLM's 400s): an empty prompt (no tokens — `[]`, or text that encodes to none)
and token ids that are not integers in 0 … vocab − 1 (the engine's logit width; /detokenize too) are refused.
/v1/completions `prompt`: a string, token ids, or a list of one of them (vLLM's batch form, one prompt only). `stop`
(a string or a list of them) ends the text there as in the chat endpoint (not returned, finish "stop").
Prompt log-probabilities (/v1/completions, not streamed, an engine with the optional prompt_lp call — docs/iface.md
§1.2; without it the fields stay refused): vLLM's two forms. `echo: true` + `logprobs: N` → choices[0].logprobs
{tokens, token_logprobs, top_logprobs, text_offset} over the prompt's tokens and the reply's first token (the first
prompt token: null; max_tokens must be 1 — log-probabilities of further generated tokens are not served; the reply's
first token is looked up in its row's top max(N, 1): one that is not there, a sampled one, has null) and the text
starts with the prompt; `prompt_logprobs: N` → choices[0].prompt_logprobs, null then per prompt token {token id:
{logprob, rank, decoded_token}} of the token itself and the N most likely (rank: null for a token outside its row's
top max(N, 1)). N ≤ LP_MAX. Such a request reads its prompt from position 0 (cached_tokens 0). `logprobs` without
`echo` and the chat endpoint's fields are refused as before.
`cache_salt` (vLLM's): a non-empty string; prompts under different salts share no prefix cache. `ignore_eos` (vLLM's):
the reply does not end at an end token.
Image / video parts (MODEL: when the model takes them — chat.encode_chat fetches, decodes and preprocesses a render's
media) are encoded in worker threads, off the event loop: the other requests' streams go on meanwhile; a large body
(media as data: URLs) is parsed in a thread too, and a prompt's template render and tokenization run in one prep
thread.
tool_choice required / named (P808 tool_grammar, when the model and its image have it — grammar.py): the call after its
forced opening is decoded under its grammar (the tool's parameters JSON schema), as vLLM decodes it with xgrammar; auto:
each call the model opens itself, from its opening to its end token (grammar.Guide.arm); a grammar that does not
compile is a 400 (vLLM's).
`prediction` (OpenAI's predicted outputs, /v1/chat/completions, with decode.prediction): {"type": "content", "content":
text or [{"type": "text", "text": …}, …]} — its text, tokenized as plain text (parts apart, at most decode.prediction_max
tokens: cut there), is a copy-draft source of the request (copy_draft.Pred): drafts only, the reply is the reply without
it. Another shape, empty text or more than PRED_BYTES is no prediction (never an error); with the setting off the field
is ignored as before. A request with images / video takes it too (the reply's tokens are drawn the same way)."""
import asyncio
import functools
import hmac
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

import copy_draft
import model  # MODEL: the model's hooks (server/model.py; stdlib, no side effects)
import names
import settings
from chat import Detok, Parser, TemplateError, normalize_messages, normalize_tools, thinking_mode
from scheduler import Req

class EngineGone(Exception):
    """The request ended with an error from the server's side (503): the engine stopped under it (the other rank is
    gone), or it was refused (kvguard: memory below the floor longer than server.memory_wait_seconds — retry: seconds
    for the Retry-After header)."""

    def __init__(self, msg, retry=None):
        super().__init__(msg)
        self.retry = retry


class Front:
    """ASGI entry. Before the engine is ready and while stopping it answers by itself: /health → 503 {"status":
    "loading" | "stopping" | "stopped" | "failed"}, any other path → 503. When ready everything goes to the app; requests
    already inside it (running streams) go on while stopping."""

    def __init__(self, api_key=""):
        self.app, self.state = None, "loading"
        self.key = ("Bearer " + api_key).encode() if api_key else None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and self.key and scope["path"].startswith("/v1"):
            auth = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(auth, self.key):
                await self._answer(receive, send, 401, {"error": {"message": "invalid or missing API key", "type":
                                                                  "authentication_error", "code": 401}})
                return
        if scope["type"] == "http" and (self.state != "ready" or self.app is None):
            st = self.state
            await self._answer(receive, send, 503, {"status": st} if scope["path"] == "/health" else
                               {"error": {"message": f"server is {st}", "type": "ServiceUnavailableError", "param": None,
                                          "code": 503}})
            return
        await self.app(scope, receive, send)

    @staticmethod
    async def _answer(receive, send, status, obj):
        while True:  # read the request body first: closing with unread data would reset the connection
            m = await receive()
            if m["type"] != "http.request" or not m.get("more_body"):
                break
        body = json.dumps(obj).encode()
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class BadRequest(ValueError):
    """A 400 with vLLM's wording; param names the field (vLLM appends " (parameter=…, value=…)" for these)."""

    def __init__(self, msg, param=None, value=None):
        super().__init__(msg + (f" (parameter={param}, value={value})" if param is not None else ""))
        self.param = param


# accepted only at their neutral value: (neutral, message) — vLLM 0.32's text where it has one
UNSUPPORTED = {
    "logit_bias": (None, "logit_bias is unavailable on this server"),
    "logprobs": (False, "logprobs are unavailable on this server"),
    "top_logprobs": (None, "top_logprobs are unavailable on this server"),
    "prompt_logprobs": (None, "prompt_logprobs are unavailable on this server"),
    "n": (1, "n > 1 is unavailable on this server"),
    "best_of": (None, "best_of is unavailable on this server"),
    "guided_json": (None, "guided decoding is unavailable on this server"),
    # agent clients drop response_format and retry when the text has "response_format" with "unavailable" /
    # "json_schema"
    "response_format": (None, "response_format json_object / json_schema is unavailable on this server (no guided "
                              "decoding)"),
    "stop_token_ids": (None, "stop_token_ids are unavailable on this server"),  # ([] is neutral too)
    "min_tokens": (0, "min_tokens is unavailable on this server"),
    "suffix": (None, "suffix is not currently supported"),  # (/v1/completions; vLLM's text)
}
INT32 = 1 << 31  # token ids reach the engine as int32 (the binding's std::vector<int>)


def check_ids(ids, vocab=None, what="prompt", empty=False):
    """Token ids a client sent → the list, or BadRequest (vLLM's texts): not a list of integers, an empty one (unless
    empty), or an id outside 0 … vocab − 1 (vocab: the engine's logit width; None: inside int32)."""
    if not isinstance(ids, list) or any(type(x) is not int for x in ids):  # (bool is not a token id)
        raise BadRequest(f"{what} must be a list of integer token ids", what)
    if not ids:
        if empty:
            return ids
        raise BadRequest("The decoder prompt cannot be empty", what)
    hi = vocab if vocab else INT32
    lo, top = min(ids), max(ids)
    if lo < 0 or top >= hi:
        raise BadRequest(f"Token id {lo if lo < 0 else top} is out of vocabulary", what)
    return ids


def stop_list(b):
    """`stop` (vLLM's: a string or a list of strings) → [non-empty strings]."""
    s = b.get("stop")
    if s is None:
        return []
    s = [s] if isinstance(s, str) else s
    if not isinstance(s, list) or any(not isinstance(x, str) for x in s):
        raise BadRequest("stop must be a string or a list of strings", "stop")
    return [x for x in s if x]
# requests whose images / video are encoded at once (MODEL: the media module bounds its own work inside one request,
# e.g. the clips decoding at once over all requests)
MEDIA_THREADS = 2
# MODEL (server/model.py, optional): metrics(sched) → more /metrics lines (the scheduler's counters under the model's
# own names); a model's own chat_model.Parser may take stream= (whether the reply streams: e.g. a parser that emits
# tool-call deltas only for a streamed reply, as its reference server does)
METRICS = getattr(model, "metrics", None)
PARSER_STREAM = "stream" in __import__("inspect").signature(Parser).parameters
BIG_BODY = 8 << 20  # a request body this large (media as data: URLs) is parsed in a thread, off the event loop
ERR_TYPE = {400: "BadRequestError", 401: "AuthenticationError", 404: "NotFoundError", 499: "BadRequestError",
            500: "InternalServerError", 503: "ServiceUnavailableError"}
PRED_BYTES = 4 << 20  # a prediction's text at most (UTF-8 bytes, all parts): a larger one is no prediction
LP_MAX = 20  # prompt log-probabilities: the most top tokens a position (vLLM's max_logprobs default; the engine's bound)


def pred_texts(v):
    """`prediction` (OpenAI's predicted outputs) → its texts in order; [] for none, another shape, empty text or more
    than PRED_BYTES (it only drafts: never an error)"""
    if not isinstance(v, dict) or v.get("type") != "content":
        return []
    c = v.get("content")
    if isinstance(c, str):
        out = [c]
    elif isinstance(c, list):
        out = []
        for part in c:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                return []
            out.append(part["text"])
    else:
        return []
    out = [t for t in out if t]
    return out if sum(len(t.encode("utf-8", "surrogatepass")) for t in out) <= PRED_BYTES else []


def pred_of(encode, texts, most):
    """the texts as one copy-draft source: each part's plain-text tokens, parts apart by −1 (never copied), cut at most
    tokens → copy_draft.Pred or None"""
    ids = []
    try:
        for t in texts:
            if len(ids) >= most:
                break
            if ids:
                ids.append(-1)
            ids += encode(t)
    except (ValueError, TypeError):  # (text the tokenizer refuses, e.g. a lone surrogate: no prediction)
        return None
    ids = ids[:most]
    return copy_draft.Pred(ids) if any(x >= 0 for x in ids) else None


def _lpv(x):
    """a log-probability as JSON: vLLM's floor −9999.0 for −inf; no value (NaN) → null"""
    return None if x != x else max(float(x), -9999.0)


def build(chat, sched, served, ctx, think_cfg=None, default_max=0, guide=None, vocab=None):
    """guide: P808's grammar.Guide (None: tool_choice forcing places the call's opening only); vocab: the engine's
    logit width (init facts) — token ids a client sends must be below it (None: inside int32 only)"""
    think_cfg = think_cfg or {}
    app = FastAPI()
    media_pool = ThreadPoolExecutor(MEDIA_THREADS, thread_name_prefix="media")
    prep = ThreadPoolExecutor(1, thread_name_prefix="prep")  # render + tokenize: first come, first through
    # decode.prediction (the scheduler's, 0 = off): a prediction's tokens at most; its text as plain text (MODEL: the
    # model's span tokenizer's encode_text, else the chat's own, else the raw prompt encoder)
    pred_max = getattr(sched, "pred_max", 0)
    pred_enc = getattr(getattr(chat, "seg", None), "encode_text", None) or getattr(chat, "encode_text", None) or \
        getattr(chat, "encode", None)

    async def off(fn, *a, **kw):
        """fn(*a, **kw) in the prep thread; the event loop serves the other requests meanwhile (the tokenizer lets go
        of the GIL while it runs)"""
        return await asyncio.get_running_loop().run_in_executor(prep, functools.partial(fn, *a, **kw))

    async def parse(raw):
        return json.loads(raw) if len(raw) < BIG_BODY else await asyncio.to_thread(json.loads, raw)

    async def encode(rd):
        """chat.encode_chat(rd); a render with image / video parts (rd.media, MODEL:) is encoded in the media threads —
        the fetch, decode and preprocessing happen there while the event loop keeps serving the other requests. Its
        media rows (the plan's spans) above chat.media_tokens (server.max_media_tokens; 0 = no cap) are a 400 — the
        model's media.py refuses them from the headers first when it can (chat.media_items)."""
        if not getattr(rd, "media", ()):
            return await off(chat.encode_chat, rd)
        p = await asyncio.get_running_loop().run_in_executor(media_pool, chat.encode_chat, rd)
        pl, cap = getattr(p, "media", None), getattr(chat, "media_tokens", 0)
        n = sum(sp.n for sp in pl.spans) if pl else 0
        if cap and n > cap:
            raise BadRequest(f"the request's images / video take {n} prompt rows; this server takes at most {cap} a "
                             f"request (server.max_media_tokens)")
        return p

    def err(code, msg, param=None, retry=None):
        """vLLM's error body: {"error": {message, type, param, code}}; retry: a Retry-After header (seconds)."""
        return JSONResponse({"error": {"message": msg, "type": ERR_TYPE.get(code, "BadRequestError"), "param": param,
                                       "code": code}}, status_code=code,
                            **({"headers": {"Retry-After": str(int(retry))}} if retry else {}))

    lp_ok = bool(getattr(sched, "lp_ok", False))  # the engine has the optional prompt_lp (docs/iface.md §1.2)

    def lp_want(b):
        """/v1/completions prompt log-probabilities → (echo form's top count or None, prompt_logprobs' or None), or
        None: not asked — or not served (an engine without prompt_lp; `logprobs` without `echo`): sampling() refuses
        the fields as before."""
        if not lp_ok:
            return None

        def num(k):
            v = b.get(k)
            if v is None or v is False:
                return None
            v = 1 if v is True else v
            if not isinstance(v, int) or v < 0:
                raise BadRequest(f"{k} must be a non-negative integer, got {v!r}.", k, v)
            if v > LP_MAX:
                raise BadRequest(f"Requested {k} of {v}, which is greater than max allowed: {LP_MAX}", k, v)
            return v
        e, pl = (num("logprobs") if b.get("echo") else None), num("prompt_logprobs")
        if e is None and pl is None:
            return None
        if b.get("stream"):
            raise BadRequest("prompt log-probabilities are unavailable with stream on this server", "stream", True)
        return e, pl

    def tok_strs(ids):
        """{token id: its text, decoded alone} (vLLM's token strings)"""
        u = sorted(ids)
        tk = getattr(chat, "tok", None)
        if hasattr(tk, "decode_batch"):
            return dict(zip(u, tk.decode_batch([[i] for i in u], skip_special_tokens=False)))
        return {i: chat.decode([i], skip_special_tokens=False) for i in u}

    def lp_reply(r, gen, e, pl):
        """The scheduler's rows (Req.lp_out: row i = the distribution after prompt token i) as vLLM's two objects:
        (CompletionLogProbs over the prompt's tokens and the reply's first token — e: its top count, None: not asked —,
        the prompt_logprobs list — pl likewise)."""
        P = list(r.prompt[:r.n_prompt])
        n, K = len(P), r.lp
        lp, rank, tid, tlp = r.lp_out or ([], [], [], [])
        rows = len(lp)
        S = tok_strs(set(P) | set(gen[:1]) | {x for x in tid if x >= 0})

        def top(i, N):  # row i's N most likely: [(id, log-probability)]
            return [(tid[i * K + k], tlp[i * K + k]) for k in range(min(N, K)) if tid[i * K + k] >= 0]
        echo = None
        if e is not None:
            echo = {"text_offset": [], "token_logprobs": [], "tokens": [], "top_logprobs": []}
            at = 0
            for j, t in enumerate(P + list(gen[:1])):
                s, i, v, tops = S[t], j - 1, None, None
                if 0 <= i < rows:
                    # (a prompt token: its row's target; the reply's first token: among the last row's top tokens)
                    v = _lpv(lp[i]) if j < n else next((_lpv(x) for q, x in top(i, K) if q == t), None)
                    tops = {} if v is None else {s: v}
                    for q, x in top(i, e):
                        tops[S[q]] = _lpv(x)
                echo["tokens"].append(s)
                echo["text_offset"].append(at)
                echo["token_logprobs"].append(v)
                echo["top_logprobs"].append(tops)
                at += len(s)
        pls = None
        if pl is not None:
            pls = [None]
            for j in range(1, n):
                i, t = j - 1, P[j]
                if i >= rows:
                    pls.append(None)
                    continue
                d = {str(t): {"logprob": _lpv(lp[i]), "rank": rank[i] or None, "decoded_token": S[t]}}
                for k, (q, x) in enumerate(top(i, pl)):
                    d[str(q)] = {"logprob": _lpv(x), "rank": k + 1, "decoded_token": S[q]}
                pls.append(d)
        return echo, pls

    def sampling(b, served=()):
        for k, (v, msg) in UNSUPPORTED.items():
            if k in served:  # (prompt log-probabilities this request is served: lp_want)
                continue
            if b.get(k) is not None and b[k] != v and not (k == "response_format" and b[k] == {"type": "text"}) \
                    and not (k == "stop_token_ids" and b[k] == []):
                raise BadRequest(msg, k, b[k])
        d = chat.defaults
        temp = float(b["temperature"]) if b.get("temperature") is not None else float(d["temperature"])
        top_p = float(b["top_p"]) if b.get("top_p") is not None else float(d["top_p"])
        top_k = int(b["top_k"]) if b.get("top_k") is not None else int(d["top_k"])
        seed = int(b["seed"]) if b.get("seed") is not None else uuid.uuid4().int & ((1 << 63) - 1)
        if not 0 <= temp <= 2:
            raise BadRequest(f"temperature must be in [0, 2], got {temp}.", "temperature", temp)
        if not 0 < top_p <= 1:
            raise BadRequest(f"top_p must be in (0, 1], got {top_p}.", "top_p", top_p)
        if top_k < -1:
            raise BadRequest(f"top_k must be 0 (disable), or at least 1, got {top_k}.", "top_k", top_k)
        min_p = float(b["min_p"]) if b.get("min_p") is not None else float(d.get("min_p", 0.0))
        rep = float(b["repetition_penalty"]) if b.get("repetition_penalty") is not None else 1.0
        freq = float(b["frequency_penalty"]) if b.get("frequency_penalty") is not None else 0.0
        pres = float(b["presence_penalty"]) if b.get("presence_penalty") is not None else 0.0
        if not 0 <= min_p <= 1:
            raise BadRequest(f"min_p must be in [0, 1], got {min_p}.", "min_p", min_p)
        if not rep > 0:
            raise BadRequest(f"repetition_penalty must be greater than zero, got {rep}.", "repetition_penalty", rep)
        for k, v in (("presence_penalty", pres), ("frequency_penalty", freq)):
            if not -2 <= v <= 2:
                raise BadRequest(f"{k} must be in [-2, 2], got {v}.", k, v)
        if temp < 1e-5:  # greedy (vLLM: below 1e-5; truncation off, penalties still apply)
            temp, min_p = 0.0, 0.0
        elif temp < 0.01:  # vLLM raises tiny temperatures to 0.01
            temp = 0.01
        return temp, (top_k if top_k > 0 else 0), top_p, seed, min_p, (rep, freq, pres)

    def limits(b, n_prompt):
        """vLLM's rules: a prompt with no room left is an error (the window and the token count in the text — agent
        clients read them to adapt); max_tokens beyond the room is cut to it; omitted = server.max_tokens (0: all the
        room), cut to the room."""
        room = ctx - n_prompt
        if room < 1:
            raise BadRequest(f"This model's maximum context length is {ctx} tokens. However, your prompt contains "
                             f"{n_prompt} input tokens, which exceeds this limit even without any output tokens. "
                             "Please reduce the length of the input prompt.", "input_tokens", n_prompt)
        mt = b.get("max_completion_tokens") if b.get("max_completion_tokens") is not None else b.get("max_tokens")
        if mt is None:
            return min(room, default_max) if default_max > 0 else room
        mt = int(mt)
        if mt < 1:
            raise BadRequest(f"max_tokens must be at least 1, got {mt}.", "max_tokens", mt)
        if mt > ctx:
            raise BadRequest(f"max_tokens={mt} cannot be greater than max_model_len={ctx}. Please request fewer "
                             "output tokens.", "max_tokens", mt)
        return min(mt, room)

    def tool_choice(b, tl):
        """→ ("none" | "auto" | "required" | "named", function name or None), with vLLM's defaults and errors."""
        tc = b.get("tool_choice")
        if tc is None:
            return ("auto" if tl else "none"), None
        if isinstance(tc, dict):
            name = (tc.get("function") or {}).get("name")
            if not tl:
                raise BadRequest("When using `tool_choice`, `tools` must be set.", "tool_choice")
            if name not in {t["function"]["name"] for t in tl}:
                raise BadRequest("The tool specified in `tool_choice` does not match any of the specified `tools`",
                                 "tool_choice")
            return "named", name
        if tc not in ("none", "auto", "required"):
            raise BadRequest(f"Invalid value for `tool_choice`: {tc!r}", "tool_choice")
        if tc == "required" and not tl:
            raise BadRequest("When using `tool_choice`, `tools` must be set.", "tool_choice")
        return tc, None

    def submit(prompt, b, label, thinking=False, budget=None, **attrs):
        if not len(prompt):  # (a text that encodes to no token: the engine has no row to read)
            raise BadRequest("The decoder prompt cannot be empty", "prompt")
        temp, top_k, top_p, seed, min_p, pen = sampling(b, attrs.pop("lp_fields", ()))
        mt = limits(b, len(prompt))
        if attrs.get("lp_gen") and mt > 1:
            raise BadRequest("echo with logprobs gives the log-probabilities of the prompt's tokens and of the first "
                             "generated token: max_tokens must be 1 (prompt_logprobs takes any max_tokens).",
                             "max_tokens", mt)
        salt = b.get("cache_salt")
        if salt is not None and (not isinstance(salt, str) or not salt):  # vLLM's check and text
            raise BadRequest("Parameter 'cache_salt' must be a non-empty string if provided.", "cache_salt", salt)
        loop, q = asyncio.get_running_loop(), asyncio.Queue()
        r = Req(prompt, mt, temp, top_k, top_p, seed, lambda t, f: loop.call_soon_threadsafe(q.put_nowait, (t, f)), label)
        r.min_p, r.pen = min_p, pen
        r.salt, r.ignore_eos = salt, b.get("ignore_eos") is True
        r.thinking, r.budget = thinking, budget  # the scheduler's thinking budget / loop guard (it sees token ids)
        for k, v in attrs.items():  # everything the scheduler reads is set before it can see the request
            setattr(r, k, v)
        sched.submit(r)
        return r, q

    async def tokens(r, q, req):
        """(new token ids, finish) until finished. The request is cancelled when the client goes away: checked about
        once a second even while tokens flow, and whenever the response is torn down early (generator closed)."""
        done, last = False, time.time()
        try:
            while True:
                try:
                    t, f = await asyncio.wait_for(q.get(), timeout=1.0)
                except asyncio.TimeoutError:
                    t, f = None, None
                if time.time() - last > 1.0 or t is None:
                    last = time.time()
                    if await req.is_disconnected():
                        return
                if t is None:
                    continue
                if f == "error":
                    raise EngineGone(r.error or sched.error or "the engine stopped", r.retry_after)
                yield t, f
                if f:
                    done = True
                    return
        finally:
            if not done:
                r.cancelled = True

    tlog = open("/work/results/serve/timing.log", "a")

    def timing(r):
        """one line per request at its first streamed text: ms between the marks"""
        th, d = getattr(r, "th", None), lambda a, b: f"{1e3 * (b - a):.0f}" if a and b else "-"
        if not th:
            return
        tlog.write(f"#{r.id} prompt {len(r.prompt):,} (reused {r.cached:,}{' ' + r.reuse if r.cached else ''}) · body {d(th[0], th[1])} · parse {d(th[1], th[2])} · "
                   f"render {d(th[2], th[3])} · tokenize {d(th[3], th[4])} · queued→placed {d(r.t0, r.t_place)} · "
                   f"placed→prefill done {d(r.t_place, r.t_pf)} · prefill done→first token {d(r.t_pf, r.t_first)} · "
                   f"first token→SSE {d(r.t_first, r.t_sse)} · total {d(th[0], r.t_sse)} ms\n")
        tlog.flush()

    def usage(r, n_out):
        np = getattr(r, "n_prompt", len(r.prompt))  # without tokens forced onto the prompt's end (tool_choice)
        n_out = max(n_out, r.n_out)  # the scheduler's count includes the EOS token (as vLLM's)
        return {"prompt_tokens": np, "completion_tokens": n_out, "total_tokens": np + n_out,
                "prompt_tokens_details": {"cached_tokens": r.cached},
                "completion_tokens_details": {"reasoning_tokens": min(r.n_think, n_out)}}

    @app.get("/health")
    async def health():
        out = {"status": "ok", "busy": sched.busy()}
        kv = getattr(sched, "kv", None)  # kvguard: memory and the KV pool (a snapshot)
        if kv is not None:
            out.update(kv.health())
            if not out["memory"]["admitting"]:
                out["status"] = "low memory"
        return out

    @app.get("/metrics")
    async def metrics():
        """Prometheus text with vLLM's names for what the bench reads (requests running / waiting, token counters,
        speculative counters — also per draft position), the drafter rounds per draft position and slot and by verify
        rows (the engine's GPU-timed parts), P168 copy lookups / rounds, decode steps by sequences (count, ms inside
        the step, ms between step starts and its count), the tokens each slot's caches hold and the P146 checkpoints
        (saved, not saved for want of room, given back for room or saved over, chunk-end ones thinned)."""
        run, wait = sched.counts()
        st, lab = sched.stats, f'{{model_name="{served}"}}'
        rows = [("gauge", "vllm:num_requests_running", run), ("gauge", "vllm:num_requests_waiting", wait),
                ("counter", "vllm:prompt_tokens_total", st["prompt"]),
                ("counter", "vllm:prompt_tokens_cached_total", st["cached"]),
                ("counter", "vllm:generation_tokens_total", st["out"]),
                ("counter", "vllm:request_success_total", st["requests"]),
                ("counter", "vllm:spec_decode_num_drafts_total", st.get("drafts", 0)),
                ("counter", "vllm:spec_decode_num_draft_tokens_total", st.get("draft_tokens", 0)),
                ("counter", "vllm:spec_decode_num_accepted_tokens_total", st.get("accepted", 0))]
        txt = "".join(f"# TYPE {n.removesuffix('_total')} {t}\n{n}{lab} {v}\n" for t, n, v in rows)
        ap, vp = list(st.get("acc_pos", ())), list(st.get("ver_pos", ()))  # drafter rounds, per draft position
        if ap:
            txt += "# TYPE vllm:spec_decode_num_accepted_tokens_per_pos counter\n" + "".join(
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{model_name="{served}",position="{i}"}} {v}\n'
                for i, v in enumerate(ap))
            txt += "".join(f'{names.METRIC}spec_verified_per_pos_total{{position="{i}"}} {v}\n'
                           for i, v in enumerate(vp))
            n = len(ap)
            for s, z in sorted(dict(st.get("slot_pos", {})).items()):  # by slot (a stream while it holds the slot)
                z = list(z)
                txt += f'{names.METRIC}spec_slot_rounds_total{{slot="{s}"}} {z[0]}\n' + "".join(
                    f'{names.METRIC}spec_slot_{w}_per_pos_total{{slot="{s}",position="{i}"}} {z[o + i]}\n'
                    for w, o in (("accepted", 1), ("verified", 1 + n)) for i in range(n))
        for R, v in sorted(dict(getattr(sched, "vrows", {})).items()):  # drafter rounds by verify rows (GPU-timed)
            for name, x in zip(("rounds", "seqs", "verified", "accepted", "verify_ms", "draft_ms", "accept_ms"),
                               list(v)):
                txt += f'{names.METRIC}spec_{name}_total{{rows="{R}"}} {x}\n'
        if getattr(sched, "copy", None) is not None:  # P168 copy drafts: lookups with a copy / none, rounds, whole
            txt += "".join(f'{names.METRIC}copy_{k}_total {v}\n' for k, v in dict(sched.copy.c).items())
        for B, v in sorted(dict(sched.rstats).items()):
            for name, x in zip(("steps", "engine_ms", "wall_ms", "wall_steps"), v):
                txt += f'{names.METRIC}decode_{name}_total{{b="{B}"}} {x}\n'
        for i, busy, n in sched.slot_status():
            txt += f'{names.METRIC}slot_tokens{{slot="{i}",busy="{int(busy)}"}} {n}\n'
        if getattr(sched, "kv", None) is not None:  # KV pool chunks, MemAvailable per node
            txt += sched.kv.metrics()
        if getattr(sched, "ck_n", 0):  # P146 checkpoints: saved, not saved (no room), given back / saved over, thinned
            txt += "".join(f"# TYPE {names.METRIC}prefix_ckpt_{k} counter\n{names.METRIC}prefix_ckpt_{k}_total "
                           f"{getattr(sched, 'ck_' + k, 0)}\n" for k in ("saved", "skipped", "evicted", "thinned"))
        if METRICS is not None:  # MODEL: the model's own lines (e.g. names an earlier release of it exported)
            txt += METRICS(sched)
        return PlainTextResponse(txt)

    def card():
        return {"id": served, "object": "model", "created": int(time.time()), "owned_by": f"{names.STEM}-engine",
                "root": served, "parent": None, "max_model_len": ctx}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [card()]}

    @app.get("/v1/models/{name:path}")
    async def model(name: str):
        return card() if name == served else err(404, f"The model `{name}` does not exist.", "model")

    @app.get("/version")
    async def version():
        return {"version": settings.version(), "engine": "plus"}

    @app.post("/tokenize")
    async def tokenize(req: Request):
        """vLLM's /tokenize: {prompt} or {messages, tools, chat_template_kwargs, add_generation_prompt} →
        {count, max_model_len, tokens, token_strs}."""
        try:
            b = await parse(await req.body())
            if "messages" in b:
                thinking, level = thinking_mode(b)
                rd = await off(chat.render, normalize_messages(b["messages"]), normalize_tools(b.get("tools")), thinking,
                               level, b.get("chat_template_kwargs"),
                               add_generation_prompt=b.get("add_generation_prompt", True))
                ids = await encode(rd)
            else:
                ids = await off(chat.encode, str(b["prompt"]))
        except (TemplateError, ValueError, KeyError, TypeError) as e:
            return err(400, str(e), getattr(e, "param", None))
        strs = [chat.tok.id_to_token(i) for i in ids] if b.get("return_token_strs") else None
        return {"count": len(ids), "max_model_len": ctx, "tokens": ids, "token_strs": strs}

    @app.post("/detokenize")
    async def detokenize(req: Request):
        try:
            b = await parse(await req.body())
            ids = check_ids(b["tokens"], vocab, "tokens", empty=True)
            return {"prompt": await off(chat.tok.decode, ids, skip_special_tokens=False)}
        except (ValueError, KeyError, TypeError) as e:
            return err(400, str(e))

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        th = [time.time()]  # timing marks (results/serve/timing.log): handler start, body read, parsed, rendered, encoded
        arr = sched.arrive()  # (server.prefill_gather_ms: prompts on their way join the first read; Req.arr clears it)
        raw = await req.body()
        th.append(time.time())
        try:
            b = await parse(raw)
        except ValueError as e:
            return err(400, f"invalid JSON body: {e}")
        th.append(time.time())
        try:
            if "messages" not in b:
                raise BadRequest("Field required: messages", "messages")
            thinking, level = thinking_mode(b)
            tl = normalize_tools(b.get("tools"))
            tc, named = tool_choice(b, tl)
            kw = chat.template_kwargs(b)  # chat_template_kwargs + the model's options from other fields (chat_model)
            one_call = bool(tl) and tc != "none" and (tc == "named" or b.get("parallel_tool_calls") is False)
            rd = await off(chat.render, normalize_messages(b["messages"]), tl, thinking, level, kw)
            thinking = rd.reasoning  # the reply starts inside <think> (not when continuing a raw last assistant turn)
            th.append(time.time())
            prompt = await encode(rd)
            n_prompt = len(prompt)
            th.append(time.time())
            # tool_choice required / named: the reply starts with a call (vLLM: a grammar from the first token, or right
            # after the thinking) — here the call's opening tokens are forced there: required: <tool_calls><tool_call>;
            # named: and the name, as the template writes it (MODEL: a template without a parallel_tool_calls switch: one
            # call is enforced by the stop at </tool_call>)
            force = chat.force_ids(named) if tc == "named" else chat.force_ids() if tc == "required" else None
            if force and not thinking:
                prompt = prompt + force
            # thinking budget: vLLM's thinking_token_budget (also thinking_budget); 0 = answer at once; else the setting
            budget = next((b[k] for k in ("thinking_token_budget", "thinking_budget") if b.get(k) is not None), None)
            if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 0):
                raise BadRequest(f"thinking_token_budget must be a non-negative integer, got {budget}.",
                                 "thinking_token_budget", budget)
            if budget is None:
                budget = think_cfg.get(f"budget_{level}", 0) or None if thinking else None
            extra = {"th": th, "n_prompt": n_prompt, "arr": arr}
            pt = pred_texts(b.get("prediction")) if pred_max else []
            if pt:  # decode.prediction: a copy source beside the history (never prompt text: no cache key changes)
                pr = await off(pred_of, pred_enc, pt, pred_max)
                if pr is not None:
                    extra["pred"] = pr
            if force:
                extra["force"], extra["prefix_out"] = (None, force) if not thinking else (force, None)
                if guide is not None:  # P808: the rest of the call under its grammar (the matcher took the opening)
                    extra["gm"] = await off(guide.matcher, tl, named, one_call, force)
            elif guide is not None and tc == "auto" and tl:  # P808: each call the model opens, under the call grammar
                extra["gm_arm"] = await off(guide.arm, tl)
            if tl and tc != "none" and (tc == "named" or b.get("parallel_tool_calls") is False):
                extra["stop_tok"] = chat.call_end  # one tool block, then the reply ends
            r, q = submit(prompt, b, "chat", thinking, budget, **extra)
        except (TemplateError, ValueError, KeyError, TypeError) as e:
            return err(400, str(e), getattr(e, "param", None))
        show_reasoning = b.get("include_reasoning", True) is not False  # vLLM: still generated, returned as null
        cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        stops = [b["stop"]] if isinstance(b.get("stop"), str) else list(b.get("stop") or [])

        def chunk(delta, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": served,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        async def run():
            """→ events (kind, value) and the final finish reason / token count. Stop strings end the answer (not
            returned); the last len−1 characters of reasoning / content wait — a stop may span pieces."""
            n, started = 0, False
            par = Parser(chat, thinking, tl, tc == "none", max_calls=1 if one_call else None,
                         **({"stream": bool(b.get("stream"))} if PARSER_STREAM else {}))
            hold = max(len(s) for s in stops) - 1 if stops else 0
            held = {"reasoning": "", "content": ""}
            async for t, f in tokens(r, q, req):
                if not started:  # the engine's first output: ("start", None) — the stream's role chunk goes now
                    started = True
                    yield ("start", None)
                n += len(t)
                evs = par.feed(t, final=f or False)  # (the finish reason: "length" tells a cut-off reply)
                if stops:
                    out = []
                    for kind, v in evs:
                        if kind not in held:
                            out.append((kind, v))
                            continue
                        held[kind] += v
                        hits = [held[kind].find(s) for s in stops if s and s in held[kind]]
                        if hits:
                            out.append((kind, held[kind][:min(hits)]))
                            held[kind], f = "", "stop"
                            r.cancelled = True
                            break
                        cut = max(0, len(held[kind]) - hold)
                        out.append((kind, held[kind][:cut]))
                        held[kind] = held[kind][cut:]
                    if f:
                        out += [(k, v) for k, v in held.items() if v]
                    evs = [(k, v) for k, v in out if v or k not in held]
                for ev in evs:
                    yield ev
                if f:
                    yield ("finish", ("stop" if f == "abort" else f, n))
                    return

        if b.get("stream"):
            inc = (b.get("stream_options") or {}).get("include_usage", False)

            async def sse():
                try:
                    async for x in sse_events():
                        yield x
                except EngineGone as e:
                    yield f"data: {json.dumps({'error': {'message': str(e), 'type': ERR_TYPE[503], 'param': None, 'code': 503}})}\n\n"
                yield "data: [DONE]\n\n"

            async def sse_events():
                ntool = 0
                async for kind, v in run():
                    if kind == "start":  # vLLM: the role chunk with the first generated token (one the parser hides too)
                        yield f"data: {json.dumps(chunk({'role': 'assistant', 'content': ''}))}\n\n"
                    elif kind == "reasoning":
                        if r.t_sse is None:
                            r.t_sse = time.time()
                            timing(r)
                        if show_reasoning:  # vLLM 0.32 names it `reasoning`; older clients read `reasoning_content`
                            yield f"data: {json.dumps(chunk({'reasoning': v, 'reasoning_content': v}), ensure_ascii=False)}\n\n"
                    elif kind == "content":
                        if r.t_sse is None:
                            r.t_sse = time.time()
                            timing(r)
                        yield f"data: {json.dumps(chunk({'content': v}), ensure_ascii=False)}\n\n"
                    elif kind == "tool_delta":  # vLLM's streaming: the name first, then the arguments in pieces
                        ntool += "id" in v
                        yield f"data: {json.dumps(chunk({'tool_calls': [v]}), ensure_ascii=False)}\n\n"
                    elif kind == "tool":
                        pass  # the whole call: already streamed as its deltas
                    else:
                        fin, n = v
                        tcf = 'tool_calls' if ntool and fin == 'stop' and tc != "named" else fin  # vLLM's rule
                        yield f"data: {json.dumps(chunk({}, tcf))}\n\n"
                        if inc:
                            u = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": served,
                                 "choices": [], "usage": usage(r, n)}
                            yield f"data: {json.dumps(u)}\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        reasoning, content, calls, fin, n = "", "", [], "stop", 0
        try:
            async for kind, v in run():
                if kind == "reasoning":
                    reasoning += v
                elif kind == "content":
                    content += v
                elif kind == "tool":
                    calls.append({k: v[k] for k in ("id", "type", "function")})
                elif kind == "finish":
                    fin, n = v
        except EngineGone as e:
            return err(503, str(e), retry=e.retry)
        if r.cancelled and fin != "stop":
            return err(499, "client closed request")
        rs = (reasoning or None) if show_reasoning else None
        msg = {"role": "assistant", "content": content or (None if calls else ""), "reasoning": rs, "reasoning_content": rs}
        if calls:
            msg["tool_calls"], fin = calls, ("tool_calls" if fin == "stop" and tc != "named" else fin)
        if tc in ("required", "named"):
            msg["content"] = content  # vLLM: "" rather than null
        return {"id": cid, "object": "chat.completion", "created": created, "model": served,
                "choices": [{"index": 0, "message": msg, "finish_reason": fin}], "usage": usage(r, n)}

    @app.post("/v1/completions")
    async def completions(req: Request):
        arr = sched.arrive()  # (as the chat endpoint's)
        try:
            b = await parse(await req.body())
        except ValueError as e:
            return err(400, f"invalid JSON body: {e}")
        try:
            p = b["prompt"]
            if isinstance(p, list) and p and all(isinstance(x, (str, list)) for x in p):  # vLLM's batch form
                if len(p) > 1:
                    raise BadRequest(f"a list of {len(p)} prompts is unavailable on this server (one prompt a "
                                     "request)", "prompt")
                p = p[0]
            if not isinstance(p, (str, list)):
                raise BadRequest("prompt must be a string, a list of token ids, or a list of one of them", "prompt")
            given = isinstance(p, list)  # token ids already
            prompt = check_ids(list(p), vocab) if given else await off(chat.encode, p)
            stops = stop_list(b)
            if b.get("echo") and not b.get("logprobs"):  # (with logprobs: lp_want's form, or refused by sampling)
                raise BadRequest("echo without logprobs is unavailable on this server", "echo", b["echo"])
            want, attrs = lp_want(b), {}
            if want is not None:  # (lp: the top tokens a row the engine keeps — ≥ 1 for the reply's first token)
                attrs = {"lp": max(want[0] or 0, want[1] or 0, 1 if want[0] is not None else 0),
                         "lp_gen": want[0] is not None,
                         "lp_fields": tuple(k for k, v in zip(("logprobs", "prompt_logprobs"), want) if v is not None)}
            r, q = submit(prompt, b, "completion", arr=arr, **attrs)
        except (ValueError, KeyError, TypeError) as e:
            return err(400, str(e), getattr(e, "param", None))
        cid, created = f"cmpl-{uuid.uuid4().hex}", int(time.time())

        def chunk(text, finish=None):
            return {"id": cid, "object": "text_completion", "created": created, "model": served,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish, "logprobs": None}]}

        hold = max((len(s) for s in stops), default=1) - 1

        def stop_cut(held, txt, f):
            """`stop`: (text to send now, held back, finish) — the text before the first stop string (the reply ends
            there: finish "stop", the request cancelled), else all but the last len − 1 characters (a stop may span
            pieces; all of it at the reply's end)"""
            held += txt
            hits = [held.find(s) for s in stops if s in held]
            if hits:
                r.cancelled = True
                return held[:min(hits)], "", "stop"
            cut = len(held) if f else max(0, len(held) - hold)
            return held[:cut], held[cut:], f

        if b.get("stream"):
            inc = (b.get("stream_options") or {}).get("include_usage", False)

            async def sse():
                det, n, held = Detok(chat), 0, ""
                try:
                    async for t, f in tokens(r, q, req):
                        n += len(t)
                        txt = (det.add(t) if t else "") + (det.flush() if f else "")
                        f0 = f
                        if stops:
                            txt, held, f = stop_cut(held, txt, f)
                        if txt or f:
                            yield f"data: {json.dumps(chunk(txt, None if not f else ('stop' if f == 'abort' else f)), ensure_ascii=False)}\n\n"
                        if f and inc:  # vLLM: one last chunk with no choices and the usage
                            u = {"id": cid, "object": "text_completion", "created": created, "model": served,
                                 "choices": [], "usage": usage(r, n)}
                            yield f"data: {json.dumps(u)}\n\n"
                        if f and not f0:  # (a stop string: the request is cancelled, its tokens not read further)
                            break
                except EngineGone as e:
                    yield f"data: {json.dumps({'error': {'message': str(e), 'type': ERR_TYPE[503], 'param': None, 'code': 503}})}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")
        ids, fin, det, text, held = [], "stop", Detok(chat) if stops else None, "", ""
        try:
            async for t, f in tokens(r, q, req):
                ids += t
                f0 = f
                if stops:  # (the text as it comes, to end at a stop string and cancel the rest)
                    txt, held, f = stop_cut(held, (det.add(t) if t else "") + (det.flush() if f else ""), f)
                    text += txt
                if f:
                    fin = "stop" if f == "abort" else f
                    if not f0:  # (a stop string: the request is cancelled, its tokens not read further)
                        break
        except EngineGone as e:
            return err(503, str(e), retry=e.retry)
        out = chunk(text if stops else await off(chat.decode, ids), fin)
        if want is not None:
            echo, pls = await off(lp_reply, r, ids, *want)
            c = out["choices"][0]
            if echo is not None:  # vLLM's echo: the text starts with the prompt
                c["logprobs"] = echo
                c["text"] = (await off(chat.decode, prompt, skip_special_tokens=False) if given else str(p)) + c["text"]
            if pls is not None:
                c["prompt_logprobs"] = pls
        out["usage"] = usage(r, len(ids))
        return out

    return app
