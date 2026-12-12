#!/usr/bin/env python3
"""pf_trim.py — P4102 last_trim (the last layer of a prompt chunk in full only for the rows read after it), TP2, one load
with the drafter (its context rows are what the trim keeps), through tools/tp2.sh (it appends --rank and --head-ip):
  XX_TREE=<t> tools/tp2.sh trim python3 engine/tests/pf_trim.py --prompts <prompts.json> [--at 0,131072] [--rounds 3]
  [--patch last_trim]   (the arms: these patches all off / all on — any same-bit prefill patch)
1. bits, last_trim off vs on (slot 0 reset each time): a --chunk chunk at 0 and the next chunk, each with the kept rows'
   logits (the draft's context rows: the chunk's last 128); then prompt_lp over the second chunk's rows below, across
   a lane bound and around the first kept row (trimmed rows: the engine finishes the layer first) — every logit row
   bitwise, every log-probability / rank / top id equal. The second chunk's rows read the first chunk's last-layer
   KV (MLA rows, indexer keys), so a trimmed chunk's KV is checked by them.
2. ms: one --chunk chunk at each --at position (the slot filled once, rewound before each chunk: timing only), each
   arm warmed once, then --rounds rounds alternating off / on — wall ms of each, median, min.
Rank 0 prints."""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402
import iface  # noqa: E402  # (server/, on the path through ext)
import model as M  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--model", default="/models/ERNIE-5.5-Flash-Preview")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", required=True)
ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--at", default="0,131072")
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--patch", default="last_trim", help="comma list of patches switched together (the arms off / on)")
a = ap.parse_args()
R0 = a.rank == 0
CH = a.chunk
AT = [int(x) for x in a.at.split(",") if x]
KEEP = 128  # the draft's context rows (kernels/dspark: kDspCtx)
PATCHES = a.patch.split(",")
PATCH = "+".join(PATCHES)


def say(*x):
    if R0:
        print(*x, flush=True)


need = max(AT + [CH]) + 2 * CH + 64
d = json.load(open(a.prompts))["doc_long"]
ids = (d * (need // len(d) + 2))[:need]
t0 = time.time()
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-trim{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, need + 256, CH, KEEP, True, False))
ext.after_init(E, M, draft=True)
DFLT = {p: E.patch_on(p) for p in PATCHES}
dflt = all(DFLT.values())


def arm(on):
    for p in PATCHES:
        E.patch(p, on)


def restore():
    for p, v in DFLT.items():
        E.patch(p, v)


say(f"[trim] loaded with the drafter · {PATCH} default {'on' if dflt else 'off'} · {time.time() - t0:.0f} s")


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int32), y.view(torch.int32))


# ---- 1. bits
kept = list(range(CH - KEEP, CH))
LP = [(0, 64), (2040, 16), (CH - KEEP - 8, 16)]  # (row0, rows) of the second chunk
res = {}
for on in (False, True):
    arm(on)
    E.reset(0)
    l1 = E.step(iface.LAST, ids[:CH], list(range(CH)), [0], [0, CH], False, kept).cpu()
    l2 = E.step(iface.LAST, ids[CH:2 * CH], list(range(CH, 2 * CH)), [0], [0, CH], False, kept).cpu()
    lps = [E.prompt_lp(r0, ids[CH + r0 + 1:CH + r0 + 1 + n], 4) for r0, n in LP]
    res[on] = (l1, l2, lps)
restore()
ok = True
for i, nm in enumerate(("chunk @0", f"chunk @{CH}")):
    s = same(res[False][i], res[True][i])
    ok &= s
    say(f"[chk] {nm}, {PATCH} off vs on: {KEEP} kept rows' logits {'bitwise identical' if s else 'DIFFERENT'}")
for (r0, n), x, y in zip(LP, res[False][2], res[True][2]):
    s = all(list(p) == list(q) for p, q in zip(x, y))
    ok &= s
    say(f"[chk] prompt_lp rows {r0}…{r0 + n - 1} of the chunk @{CH}, off vs on: {'equal' if s else 'DIFFERENT'}")
say(f"[chk] {PATCH}: {'all bitwise' if ok else 'FAILED'}")

# ---- 2. ms
for p0 in AT:
    E.reset(0)
    for c0 in range(0, p0, CH):
        E.fill(iface.PROMPT, ids[c0:c0 + CH], list(range(c0, c0 + CH)), [0], [0, CH], [])

    def chunk(p0=p0):
        E.set_history(0, p0)
        torch.cuda.synchronize()
        t = time.time()
        E.fill(iface.PROMPT, ids[p0:p0 + CH], list(range(p0, p0 + CH)), [0], [0, CH], [])
        torch.cuda.synchronize()
        return 1e3 * (time.time() - t)

    w = {False: [], True: []}
    for on in (False, True):  # warm-up (plans, lazy buffers)
        arm(on)
        chunk()
    for _ in range(a.rounds):
        for on in (False, True):
            arm(on)
            w[on].append(chunk())
    restore()
    say(f"[ab] prefill {CH} @ {p0}: " + " · ".join(
        f"{PATCH} {'on' if on else 'off'} median {statistics.median(v):.1f} min {min(v):.1f} "
        f"({'/'.join(f'{x:.1f}' for x in v)}) ms = {CH / statistics.median(v) * 1e3:,.0f} tok/s" for on, v in w.items())
        + f" · Δ {statistics.median(w[True]) - statistics.median(w[False]):+.1f} ms")
E.close()
sys.exit(0 if ok else 1)
