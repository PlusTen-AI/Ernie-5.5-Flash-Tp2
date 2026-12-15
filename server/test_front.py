#!/usr/bin/env python3
"""test_front.py — the HTTP front's request checks and the server's small helpers, without a GPU (the fake engine and
test_sched.py's stand-ins for fastapi and the chat module; Python ≥ 3.11, stdlib). python3 server/test_front.py →
exit 0 = every check passed.
  ids      /v1/completions token ids: an empty prompt ([] or text that encodes to none), an id < 0, ≥ vocab or past
           int32 — also with prompt_logprobs / echo + logprobs — are a 400 before anything is queued; /detokenize the
           same; the server keeps serving
  fields   stop_token_ids, min_tokens, suffix, echo without logprobs: 400 (neutral values pass); a list of prompts: one
           is served as that prompt, several are a 400
  stop     /v1/completions `stop`: the text ends before the stop string (not returned), finish "stop" — streamed and not
  patches  settings.patches_env: serve.local.toml's [patches] < XX_PATCHES in the environment < --set
  url      mediaurl.get: data: URLs, server.fetch_urls off, a loopback / private host refused before any connection"""
import asyncio
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_sched as T  # noqa: E402  (its stand-ins: names, media, the fake engine, _app)

FAILS = []


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


class _Detok:
    """the stand-in incremental detokeniser (the stand-in chat's text: each id and a space)"""

    def __init__(self, chat):
        self.chat = chat

    def add(self, ids):
        return self.chat.decode(ids)

    def flush(self):
        return ""


def _post(app, b, path="/v1/completions"):
    return asyncio.run(app.routes[path](T._HttpReq(b)))


def _status(resp):
    return getattr(resp, "status_code", 200)


def _msg(resp):
    body = getattr(resp, "body", None)
    return body.get("error", {}).get("message", "") if isinstance(body, dict) else ""


def _sse(resp):
    """a stand-in StreamingResponse's events → [chunk dict]"""
    async def run():
        return [x async for x in resp.body]
    return [json.loads(x[6:]) for x in asyncio.run(run()) if x.startswith("data: {")]


def scene_ids_fields_stop():
    P = T.text(60, 71)
    with T._app(T._TextParser) as A:
        A.Detok = _Detok
        R = T.Run(slots=2, block=4)
        app = A.build(T._IdChat(), R.s, "fake/model", 8192, vocab=T.fake_engine.VOCAB)
        V = T.fake_engine.VOCAB
        for name, b, text in (
                ("empty ids", {"prompt": [], "max_tokens": 2}, "cannot be empty"),
                ("empty text", {"prompt": "", "max_tokens": 2}, "cannot be empty"),
                ("id = vocab", {"prompt": P + [V], "max_tokens": 2}, f"Token id {V} is out of vocabulary"),
                ("id < 0", {"prompt": [-1] + P, "max_tokens": 2}, "Token id -1 is out of vocabulary"),
                ("id past int32", {"prompt": P + [1 << 31], "max_tokens": 2}, "out of vocabulary"),
                ("a float id", {"prompt": P + [3.0], "max_tokens": 2}, "integer token ids"),
                ("prompt_logprobs", {"prompt": P + [V + 5], "max_tokens": 1, "prompt_logprobs": 1}, "out of vocabulary"),
                ("echo + logprobs", {"prompt": [V] + P, "max_tokens": 1, "echo": True, "logprobs": 1},
                 "out of vocabulary"),
                ("stop_token_ids", {"prompt": P, "max_tokens": 2, "stop_token_ids": [5]}, "stop_token_ids"),
                ("min_tokens", {"prompt": P, "max_tokens": 2, "min_tokens": 3}, "min_tokens"),
                ("suffix", {"prompt": P, "max_tokens": 2, "suffix": "x"}, "suffix"),
                ("echo alone", {"prompt": P, "max_tokens": 2, "echo": True}, "echo without logprobs"),
                ("two prompts", {"prompt": ["1 2", "3 4"], "max_tokens": 2}, "a list of 2 prompts"),
                ("a dict prompt", {"prompt": {"a": 1}, "max_tokens": 2}, "prompt must be"),
                ("stop not str", {"prompt": P, "max_tokens": 2, "stop": [1]}, "stop must be")):
            resp = _post(app, b)
            check(_status(resp) == 400 and text in _msg(resp), f"ids/fields {name}: {_status(resp)} {_msg(resp)!r:.90}")
        resp = _post(app, {"tokens": [0, V]}, "/detokenize")
        check(_status(resp) == 400 and "out of vocabulary" in _msg(resp), f"detokenize id = vocab: {_status(resp)}")
        resp = _post(app, {"tokens": [-3]}, "/detokenize")
        check(_status(resp) == 400, f"detokenize id < 0: {_status(resp)}")
        # still serving; neutral values and the one-prompt list forms answer as the plain prompt
        a = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0})
        ok = isinstance(a, dict) and a["usage"]["completion_tokens"] == 6
        check(ok, f"a plain request after the refusals: {a if not ok else a['choices'][0]['finish_reason']}")
        for name, b in (("neutral fields", {"prompt": P, "stop_token_ids": [], "min_tokens": 0}),
                        ("[ids]", {"prompt": [P]}),
                        ("[text]", {"prompt": [" ".join(map(str, P))]}),
                        ("text", {"prompt": " ".join(map(str, P))})):
            x = _post(app, dict(b, max_tokens=6, temperature=0))
            check(isinstance(x, dict) and x["choices"][0]["text"] == a["choices"][0]["text"],
                  f"{name}: {x['choices'][0]['text'] if isinstance(x, dict) else (_status(x), _msg(x))!r:.80}")
        # stop: the reply's 3rd token's text (each token's text is "<id> ")
        toks = a["choices"][0]["text"].split()
        s = f"{toks[2]} "
        x = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0, "stop": [s, "never"]})
        want = "".join(f"{t} " for t in toks[:2])
        check(isinstance(x, dict) and x["choices"][0]["text"] == want and x["choices"][0]["finish_reason"] == "stop",
              f"stop: {x['choices'][0] if isinstance(x, dict) else _msg(x)!r:.120} (want {want!r}, stop)")
        y = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0, "stop": s, "stream": True})
        ev = _sse(y)
        txt = "".join(c["choices"][0]["text"] for c in ev if c.get("choices"))
        fin = [c["choices"][0]["finish_reason"] for c in ev if c.get("choices") and c["choices"][0]["finish_reason"]]
        check(txt == want and fin == ["stop"], f"stop streamed: {txt!r} {fin} (want {want!r}, ['stop'])")
        z = _post(app, {"prompt": P, "max_tokens": 6, "temperature": 0, "stop": "no such text"})
        check(isinstance(z, dict) and z["choices"][0]["text"] == a["choices"][0]["text"] and
              z["choices"][0]["finish_reason"] == "length", f"a stop that never comes: {z['choices'][0]!r:.120}")
        R.stop()


def scene_patches():
    import settings
    saved = settings.env_prefix
    settings.env_prefix = lambda root=None: "FAKE"
    try:
        s = {"patches": {"kv_pool": True, "copy_draft": False}}  # (as load() gives it: files + the --set ones)
        v = settings.patches_env(s, settings.REPO, ["patches.copy_draft=false"], {"FAKE_PATCHES": "+copy_draft,-kv_pool"})
        check(v == "+kv_pool,+copy_draft,-kv_pool,-copy_draft",
              f"patches_env order (files, environment, --set; the last word wins): {v}")
        last = {}
        for w in v.split(","):
            last[w[1:]] = w[0] == "+"
        check(last == {"kv_pool": False, "copy_draft": False}, f"the engine's reading: {last}")
    finally:
        settings.env_prefix = saved


def scene_url():
    import mediaurl
    saved = mediaurl.URLS
    try:
        check(mediaurl.get("data:image/png;base64,QUJD", 16, 1.0) == b"ABC", "data: base64")
        check(mediaurl.get("data:text/plain,a%20b", 16, 1.0) == b"a b", "data: percent-encoded")
        for name, url, cap, on, text in (("too large", "data:x;base64,QUJDREVGR0g=", 4, True, "larger than"),
                                         ("off", "http://example.com/a.png", 16, False, "server.fetch_urls"),
                                         ("loopback", "http://127.0.0.1/a.png", 16, True, "not a public address"),
                                         ("private", "https://10.1.2.3/a.png", 16, True, "not a public address"),
                                         ("link-local", "http://169.254.169.254/x", 16, True, "not a public address"),
                                         ("scheme", "ftp://example.com/a", 16, True, "http(s) or data:")):
            mediaurl.URLS = on
            try:
                mediaurl.get(url, cap, 1.0)
                check(False, f"url {name}: fetched")
            except ValueError as e:
                check(text in str(e), f"url {name}: {e}")
    finally:
        mediaurl.URLS = saved


if __name__ == "__main__":
    for f in (scene_ids_fields_stop, scene_patches, scene_url):
        f()
    print(f"{'FAIL' if FAILS else 'ok'} · {len(FAILS)} failed")
    sys.exit(1 if FAILS else 0)
