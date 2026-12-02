#!/usr/bin/env python3
"""step_prof.py — where a decode step's time goes (TP=2, both ranks; through tools/tp2.sh, which appends --rank and
--head-ip):  tools/tp2.sh prof python3 /work/src/engine/tests/step_prof.py [--ctx 64,9400] [--steps 32]
For each context length: one sequence prefilled to that length (doc_long's tokens repeated), then
  wall   --steps greedy decode steps as the server runs them (step + sampling), nothing synchronized in between
  stages the same number of steps with every stage synchronized and timed (model.cc chk, sync mode 2): ms per step of
         each stage, grouped (attention, FP8 / bf16 GEMMs, MoE, collectives, mHC and the rest), then the top lines.
Synchronizing every stage adds its own latency (~tens of µs a stage), so the staged total is above the wall time;
the shares show where the time goes. Rank 0 prints.
--nsys: instead, one window with NVTX ranges "decode" (--steps steps at the first --ctx) and "prefill" (one 4096-row
chunk, then the same chunk staged), synchronized at each end (nsys on GB10 recorded no kernels — hardware trace).
--prefill-at P,…: one 4096-row chunk at each position, wall and staged.
--verify N,…: at each --ctx, also an N-row step on the sequence (all logits, rewound to the same position each time:
a DSpark verify's target step without the draft's context rows), wall and staged.
--ab "+p,-q;+r": the --verify steps also with each patch set (switched in the process; restored after), timed the
same way (timing only: a repeated verify-shaped step is not rewound exactly — no DSpark rollback — so its logits are
not compared here; bits: patch_check.py --wide --w32).
--vseqs B,…: the --verify steps over B sequences of N rows each (B·N rows, as a B-sequence verify; slots 0…B-1 each
prefilled to --ctx from its own rotation of doc_long, so the rows' tokens and the expert union differ by sequence); several
counts: each in turn (e.g. 1,4: c = 1 and c = 4 verify steps in one run).
--lanes L,…: the --prefill-at chunks also with E55_LANES=L (P075 lanes per part; 1 = one lane, no overlap).
--ab-pf "-p;-q,-r": instead of the --prefill-at timings above, at each position the first --rows chunk with the
defaults and each patch set, wall only, --ab-rounds rounds alternating (the slot filled once, rewound to the position
before each chunk: timing only, the rewound HCA window / compressor state is not the position's)."""
import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", default="64,9400")
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--model", default="/models/ERNIE-5.5-Flash-Preview")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="/work/results/ref/v3/prompts.json")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--nsys", action="store_true")
ap.add_argument("--prefill-at", default="", help="also time one 4096-row prefill chunk starting at these positions")
ap.add_argument("--full", action="store_true", help="every stage line (name:line ms calls), not only the top ones")
ap.add_argument("--rows", default="4096", help="--prefill-at chunk sizes (rows), e.g. 4096,8192,16384")
ap.add_argument("--verify", default="", help="also N-row verify-shaped steps at each --ctx, e.g. 4,8")
ap.add_argument("--vseqs", default="1", help="--verify steps over this many sequences of N rows each (several: 1,4)")
ap.add_argument("--experts", action="store_true", help="after the --verify timings: dspark_init, then the verify step's "
                "distinct routed experts a layer (the MoE union, for its byte floor)")
ap.add_argument("--ab", default="", help="--verify also with these patch sets, ';'-separated (e.g. '+f8_mid32;-dsa_select_pf'), "
                "timed the same way")
ap.add_argument("--lanes", default="", help="--prefill-at chunks also with E55_LANES=L, e.g. 1,2")
ap.add_argument("--lanes-env", default="E55_LANES", help="the variable --lanes sets (e.g. E55_A2A_AHEAD)")
ap.add_argument("--ab-pf", default="", help="prefill chunks with the defaults and these patch sets, ';'-separated, wall "
                "only (replaces the --prefill-at timings)")
ap.add_argument("--ab-rounds", type=int, default=3)
a = ap.parse_args()
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


ctxs = [int(x) for x in a.ctx.split(",")]
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
import iface  # noqa: E402  (server/, on the path through ext)


def fill(ids, pos, slot, ss):  # iface 1: a prompt chunk (prefill kernels), no logits
    E.fill(iface.PROMPT, ids, pos, slot, ss, [])


PF = [int(x) for x in a.prefill_at.split(",") if x]
ROWS = [int(x) for x in a.rows.split(",")]
VR = [int(x) for x in a.verify.split(",") if x]
LANES = [int(x) for x in a.lanes.split(",") if x]
AB = [x for x in a.ab.split(";") if x]
VBS = [max(1, int(x)) for x in a.vseqs.split(",") if x]
VB = max(VBS)
E.init(iface.cfg(a.model, a.table, a.rank, 2, a.head_ip, a.port, VB,
                 max(ctxs + [x + max(ROWS) for x in PF]) + 2 * a.steps + 8 + max(VR + [0]) + (8192 if a.nsys else 0),
                 max(ROWS + [4096]), max(VR + [1]) * VB))
base = json.load(open(a.prompts))["doc_long"]

GROUPS = [("attention", ("hca_", "dsa_", "vha_", "mul_bf16", "sigmoid")), ("FP8 GEMM", ("f8_forward", "act")),
          ("bf16 GEMM", ("lin_forward",)), ("MoE", ("moe_",)), ("collectives", ("comm_",)),
          ("mHC", ("mhc_",)), ("norms / FFN act", ("rmsnorm", "situ", "add_bf16")),
          ("head / logits", ("hc_head", "lm_head", "logits"))]


def group(name):
    return next((g for g, pre in GROUPS if name.startswith(pre)), "other")


if a.nsys:
    import torch
    ctx = ctxs[0]
    ids = (base * ((ctx + 12288) // len(base) + 1))[:ctx + 12288]
    E.reset(0)
    for c0 in range(0, ctx - 1, 4096):
        c1 = min(ctx - 1, c0 + 4096)
        fill(ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0])
    p, tok = ctx - 1, ids[ctx - 1]
    for _ in range(4):  # warm-up
        tok = E.run(iface.DECODE, [tok], [p], [0], [0, 1], [0.0], [0], [1.0], [0.0], [1], [p + 1], [1.0], [0.0],
                    [0.0])[0]
        p += 1
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push("decode")
    t = time.time()
    for _ in range(a.steps):
        tok = E.run(iface.DECODE, [tok], [p], [0], [0, 1], [0.0], [0], [1.0], [0.0], [1], [p + 1], [1.0], [0.0],
                    [0.0])[0]
        p += 1
    torch.cuda.synchronize()
    dt = time.time() - t
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_push("prefill")
    t = time.time()
    fill(ids[p:p + 4096], list(range(p, p + 4096)), [0], [0, 4096])
    torch.cuda.synchronize()
    dp = time.time() - t
    torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    say(f"[prof] nsys window: decode {1e3 * dt / a.steps:.1f} ms/step at {ctx:,} · prefill 4096 rows {1e3 * dp:.0f} ms "
        f"({4096 / dp:,.0f} tok/s)")
    # the same prefill chunk again, every stage synchronized and timed
    E.sync_mode(2)
    E.prof()
    p += 4096
    fill(ids[p:p + 4096], list(range(p, p + 4096)), [0], [0, 4096])
    rows = E.prof()
    E.sync_mode(0)
    g = collections.Counter()
    for name, line, ms, n in rows:
        g[group(name)] += ms
    tot = sum(g.values())
    say(f"[prof] prefill 4096 rows staged {tot:.0f} ms: " + " · ".join(f"{k} {v:.0f} ms ({100 * v / tot:.0f}%)"
                                                                    for k, v in g.most_common()))
    top = sorted(rows, key=lambda x: -x[2])[:16]
    say("  top: " + " · ".join(f"{n}:{ln} {ms:.0f}" for n, ln, ms, _ in top))
    E.close()
    sys.exit(0)

for ctx in ctxs:
    ids = (base * (ctx // len(base) + 1))[:ctx]
    E.reset(0)
    for c0 in range(0, ctx - 1, 4096):
        c1 = min(ctx - 1, c0 + 4096)
        fill(ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0])
    p = ctx - 1
    tok = ids[p]

    def decode(n):
        global p, tok
        for _ in range(n):
            tok = E.run(iface.DECODE, [tok], [p], [0], [0, 1], [0.0], [0], [1.0], [0.0], [1], [p + 1], [1.0],
                        [0.0], [0.0])[0]
            p += 1

    decode(2)  # warm-up
    t = time.time()
    decode(a.steps)
    wall = 1e3 * (time.time() - t) / a.steps
    E.sync_mode(2)
    E.prof()
    t = time.time()
    decode(a.steps)
    staged = 1e3 * (time.time() - t) / a.steps
    rows = E.prof()
    E.sync_mode(0)
    say(f"[prof] context {ctx:,}: wall {wall:.1f} ms/step ({1e3 / wall:.1f} tok/s) · staged {staged:.1f} ms/step")
    g = collections.Counter()
    for name, line, ms, n in rows:
        g[group(name)] += ms / a.steps
    tot = sum(g.values())
    say("  " + " · ".join(f"{k} {v:.1f} ms ({100 * v / tot:.0f}%)" for k, v in g.most_common()))
    top = sorted(rows, key=lambda x: -x[2])[:None if a.full else 14]
    say("  top: " + " · ".join(f"{n}:{ln} {ms / a.steps:.3f}" + (f"×{c // a.steps}" if a.full else "") for n, ln, ms, c in top))
    vids = (base * ((p + max(VR + [0])) // len(base) + 1))[p:p + max(VR + [0])]
    VS = [vids]
    for b in range(1, VB if VR else 1):  # slots 1…B-1: their own rotation of doc_long, prefilled to the same length
        rb = base[(997 * b) % len(base):] + base[:(997 * b) % len(base)]
        ib = (rb * ((p + max(VR)) // len(rb) + 1))[:p + max(VR)]
        E.reset(b)
        for c0 in range(0, p, 4096):
            c1 = min(p, c0 + 4096)
            fill(ib[c0:c1], list(range(c0, c1)), [b], [0, c1 - c0])
        VS.append(ib[p:])
    for nb, nv in [(nb, nv) for nb in VBS for nv in VR]:
        def vstep(k):
            for _ in range(k):
                for b in range(nb):
                    E.set_history(b, p)
                E.step(iface.VERIFY, [t for v in VS[:nb] for t in v[:nv]],
                       [q for _ in range(nb) for q in range(p, p + nv)], list(range(nb)),
                       [b * nv for b in range(nb + 1)], True)
        for var in [""] + AB:  # the defaults, then each --ab variant (patches switched in this process)
            for x in [x for x in var.split(",") if x]:
                E.patch(x[1:], x[0] == "+")
            vstep(2)
            t = time.time()
            vstep(a.steps)
            wall = 1e3 * (time.time() - t) / a.steps
            E.sync_mode(2)
            E.prof()
            t = time.time()
            vstep(a.steps)
            staged = 1e3 * (time.time() - t) / a.steps
            rows = E.prof()
            E.sync_mode(0)
            say(f"[prof] verify {nb}×{nv} rows at {p:,}{' [' + var + ']' if var else ''}: wall {wall:.1f} ms/step · "
                f"staged {staged:.1f} ms/step")
            g = collections.Counter()
            for name, line, ms, n in rows:
                g[group(name)] += ms / a.steps
            tot = sum(g.values())
            say("  " + " · ".join(f"{k} {v:.1f} ms ({100 * v / tot:.0f}%)" for k, v in g.most_common()))
            top = sorted(rows, key=lambda x: -x[2])[:None if a.full else 14]
            say("  top: " + " · ".join(f"{n}:{ln} {ms / a.steps:.3f}" + (f"×{c // a.steps}" if a.full else "")
                                       for n, ln, ms, c in top))
            for x in [x for x in var.split(",") if x]:  # back to the defaults
                E.patch(x[1:], x[0] != "+")
    if a.experts and VR:  # (last: dspark_init adds the draft's context rows to every later step)
        E.draft_init("dspark", {"block": 15})
        for nv in VR:
            E.expert_count(True)
            vstep(2)
            ex, n = E.expert_take()
            u = ex[1:]
            say(f"[prof] verify {nb}×{nv} rows: routed experts a layer (distinct, of 512) mean {sum(u) / len(u):.1f} · "
                f"min {min(u):.0f} · max {max(u):.0f} · sum over 42 layers {sum(u):.0f}")
    E.set_history(0, p)

ABP = [x for x in a.ab_pf.split(";") if x]
for start in PF if ABP else []:
    import torch
    nr = ROWS[0]
    ids = (base * ((start + nr) // len(base) + 1))[:start + nr]
    E.reset(0)
    for c0 in range(0, start, 4096):
        c1 = min(start, c0 + 4096)
        fill(ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0])
    res = collections.defaultdict(list)
    for rnd in range(a.ab_rounds):
        for var in [""] + ABP:
            for x in [x for x in var.split(",") if x]:
                E.patch(x[1:], x[0] == "+")
            E.set_history(0, start)
            torch.cuda.synchronize()
            t = time.time()
            fill(ids[start:start + nr], list(range(start, start + nr)), [0], [0, nr])
            torch.cuda.synchronize()
            res[var].append(1e3 * (time.time() - t))
            for x in [x for x in var.split(",") if x]:  # back to the defaults
                E.patch(x[1:], x[0] != "+")
    for var in [""] + ABP:
        v = res[var]
        say(f"[prof] prefill {nr} rows at {start:,} [{var or 'defaults'}]: wall " + " / ".join(f"{x:.0f}" for x in v) +
            f" ms (mean {sum(v) / len(v):.1f}, min {min(v):.0f})")
for start, nr, lanes in [(p, r, L) for L in [0] + LANES for p in (PF if not L else PF[:1]) for r in ROWS] if not ABP else []:
    import torch
    if lanes:
        os.environ[a.lanes_env] = str(lanes)
    else:
        os.environ.pop(a.lanes_env, None)
    lt = f" · {a.lanes_env} {lanes}" if lanes else ""
    ids = (base * ((start + nr) // len(base) + 1))[:start + nr]
    for staged in (False, True):
        E.reset(0)
        for c0 in range(0, start, 4096):
            c1 = min(start, c0 + 4096)
            fill(ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0])
        torch.cuda.synchronize()
        if staged:
            E.sync_mode(2)
            E.prof()
        t = time.time()
        fill(ids[start:start + nr], list(range(start, start + nr)), [0], [0, nr])
        torch.cuda.synchronize()
        dt = 1e3 * (time.time() - t)
        if not staged:
            wall = dt
            continue
        rows = E.prof()
        E.sync_mode(0)
        g = collections.Counter()
        for name, line, ms, n in rows:
            g[group(name)] += ms
        say(f"[prof] prefill {nr} rows at {start:,}{lt}: wall {wall:.0f} ms ({nr * 1e3 / wall:,.0f} tok/s) · staged {dt:.0f} ms")
        say("  " + " · ".join(f"{k} {v:.0f} ms ({100 * v / dt:.0f}%)" for k, v in g.most_common()))
        top = sorted(rows, key=lambda x: -x[2])[:None if a.full else 16]
        say("  top: " + " · ".join(f"{n}:{ln} {ms:.1f}" + (f"×{c}" if a.full else "") for n, ln, ms, c in top))
E.close()
