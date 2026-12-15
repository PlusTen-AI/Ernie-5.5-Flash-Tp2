#!/usr/bin/env python3
"""dspark_accept.py — the stored target states engine/tests/test_dspark.py's ref / agree phases read: per content type
the engine's own greedy continuation and the rows the DSpark drafter needs. (Its drafter-only acceptance study, phase
"draft", measured before DSpark was built, is removed — 12-14; the numbers are in the CHANGELOG.)

The engine (TP=2, both ranks; tools/tp2.sh appends --rank / --head-ip; only the scripts are synced):
  E55_GPU_LOCK=1 E55_SYNC_FILES="engine/tests/dspark_accept.py tools/ref/dspark_ref.py" \
    tools/tp2.sh dspark python3 /work/src/engine/tests/dspark_accept.py gen
  per prompt (chat template, thinking on): greedy decode with the engine — thinking up to --think-cap tokens (then
  </ernie:think> is forced), then the answer (--answer + 10 tokens or the end); then ONE step over prompt +
  continuation with taps on the rows the drafter needs: the residual after layers 39–42 (stream mean → the drafter's
  aux features) and every layer's routed expert ids. Rank 1 (node B) saves them to --data; rank 0 prints the text."""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "server"))
sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))

ap = argparse.ArgumentParser()
ap.add_argument("phase", choices=("gen",))
ap.add_argument("--model", default="/models/ERNIE-5.5-Flash-Preview")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--data", default="/work/dev/dspark/data")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default="")
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--think-cap", type=int, default=300)
ap.add_argument("--answer", type=int, default=256)
ap.add_argument("--seg", type=int, default=256, help="anchor positions per segment")
ap.add_argument("--names", default="")
a = ap.parse_args()
R0 = a.rank == 0
MAXN = 8  # verify tokens needed past an anchor: up to 7 drafts + 1


def say(*x):
    if R0:
        print(*x, flush=True)


# ---------------------------------------------------------------------------------------------------- prompts
TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather and a 3-day forecast for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "search_flights", "description": "Search one-way flights.",
        "parameters": {"type": "object", "properties": {
            "origin": {"type": "string", "description": "IATA code"},
            "destination": {"type": "string", "description": "IATA code"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "passengers": {"type": "integer"},
            "cabin": {"type": "string", "enum": ["economy", "premium", "business"]}},
            "required": ["origin", "destination", "date"]}}},
    {"type": "function", "function": {
        "name": "search_hotels", "description": "Search hotels in a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "check_in": {"type": "string", "description": "YYYY-MM-DD"},
            "check_out": {"type": "string", "description": "YYYY-MM-DD"}, "guests": {"type": "integer"},
            "max_price_eur": {"type": "number"}}, "required": ["city", "check_in", "check_out"]}}},
]
PROMPTS = {
    "ko_prose": dict(messages=[{"role": "user", "content":
                                "조선 시대의 과거 제도가 어떻게 운영되었고, 조선 사회에 어떤 영향을 미쳤는지 자세히 설명해 줘."}]),
    "en_prose": dict(messages=[{"role": "user", "content":
                                "Explain in detail how the printing press changed European society in the 15th and "
                                "16th centuries."}]),
    "py_code": dict(messages=[{"role": "user", "content":
                               "Write a Python module that implements a thread-safe LRU cache with a per-entry TTL, "
                               "with type hints and docstrings, followed by pytest unit tests. Output only the code."}]),
    "tool_call": dict(messages=[
        {"role": "system", "content": "You are a travel assistant. Use the tools; call every tool you need at once."},
        {"role": "user", "content": "Plan my trip: fly from Seoul (ICN) to Paris (CDG) on 2026-12-10 for 2 adults in "
                                    "economy, then Paris to Rome (FCO) on 2026-12-14, then Rome back to Seoul on "
                                    "2026-12-18. Check the weather in Paris and Rome in celsius, and find hotels in "
                                    "both cities for 2 guests under 250 EUR a night for those dates."}],
        tools=TOOLS),
}


# ---------------------------------------------------------------------------------------------------- phase 1
def gen():
    import ext
    import iface  # (server/, on the path through ext)
    from chat import Chat, normalize_tools
    why = ext.stale("engine", ext.engine_sources())
    if why:
        say(f"[dspark] engine module would be rebuilt ({why}) — stopping (other agents are editing sources)")
        sys.exit(3)
    t0 = time.time()
    E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    E.init(iface.cfg(a.model, a.table, a.rank, 2, a.head_ip, a.port, 1, 4096, 4096, 1))
    say(f"[dspark] engine up · {time.time() - t0:.0f} s")
    chat = Chat(a.model)
    os.makedirs(a.data, exist_ok=True)
    names = a.names.split(",") if a.names else list(PROMPTS)
    for name in names:
        kw = PROMPTS[name]
        ids = chat.encode_chat(chat.render(kw["messages"], normalize_tools(kw.get("tools")), thinking=True,
                                           level="high"))
        T = len(ids)
        E.reset(0)
        seq = list(ids)
        t = time.time()
        lg = E.step(iface.DECODE, ids, list(range(T)), [0], [0, T], False)
        te, forced = -1, False
        while True:
            nxt = int(lg[0].argmax())
            if te < 0 and len(seq) - T >= a.think_cap and nxt != chat.think_end:
                nxt, forced = chat.think_end, True
            seq.append(nxt)
            if nxt == chat.think_end and te < 0:
                te = len(seq) - 1
            if nxt in chat.eos or (te >= 0 and len(seq) - 1 - te >= a.answer + MAXN + 2) or len(seq) >= 4000:
                break
            lg = E.step(iface.DECODE, [nxt], [len(seq) - 1], [0], [0, 1], False)
        dt = time.time() - t
        M = len(seq)
        # segments: anchors [s0, s1); every token the walk verifies (up to anchor + MAXN) lies below L
        segs = []
        if te > T:
            L = te if forced else te + 1  # a forced </ernie:think> is not the model's
            segs.append(("think", T, min(T + a.seg, L - MAXN), L))
        if te >= 0:
            segs.append(("answer", te, min(te + a.seg, M - MAXN), M))
        segs = [s for s in segs if s[2] > s[1]]
        rows = sorted({p for _, s0, s1, _L in segs for p in range(max(0, s0 - 128), min(M, s1 + MAXN))})
        # one step over the whole sequence, taps on those rows
        E.reset(0)
        E.set_taps(rows)
        n1 = rows[-1] + 1
        E.fill(iface.PROMPT, seq[:n1], list(range(n1)), [0], [0, n1], [])
        n = len(rows)
        res = E.taps(n, [39, 40, 41, 42])
        aux = res[0].mean(2)  # [4, n, H] bf16: vLLM's aux_recon.mean(dim=1) on the bf16 residual
        del res
        route = []
        for L0 in range(0, 43, 11):
            r = E.taps(n, list(range(L0, min(43, L0 + 11))))
            route.append(r[3].to(torch.int16).cpu())
            del r
        route = torch.cat(route)  # [43, n, 10]
        E.set_taps([])
        torch.cuda.empty_cache()
        h = hashlib.sha1(json.dumps(seq).encode()).hexdigest()[:12]
        print(f"[dspark] rank{a.rank} {name}: prompt {T} · thinking {(te if te >= 0 else M) - T}"
              f"{' (forced end)' if forced else ''} · answer {M - te - 1 if te >= 0 else 0} · seq sha1 {h}", flush=True)
        say(f"  decode {M - T} tokens in {dt:.1f} s · segments " +
            " · ".join(f"{k} anchors [{s0},{s1})" for k, s0, s1, _ in segs) + f" · {n} tapped rows")
        if R0:
            think = chat.decode(seq[T:te if te >= 0 else M], False)
            ans = chat.decode(seq[te + 1:], False) if te >= 0 else ""
            say("  thinking: " + think[:300].replace("\n", " ⏎ ") + (" …" if len(think) > 300 else ""))
            say("  answer:   " + ans[:600].replace("\n", " ⏎ ") + (" …" if len(ans) > 600 else ""))
        if a.rank == 1:  # node B, where phase 2 runs
            torch.save({"name": name, "seq": seq, "T": T, "te": te, "forced": forced, "segs": segs, "rows": rows,
                        "aux": aux.cpu(), "aux_layers": [39, 40, 41, 42], "route": route},
                       os.path.join(a.data, f"{name}.pt"))
        del aux
    E.close()
    say(f"[dspark] gen done · {time.time() - t0:.0f} s")


if __name__ == "__main__":
    gen()
