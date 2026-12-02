"""group_prof.py — step_prof.py's group profile (--steps / --verify / --prefill-at / --nsys): where a plain decode step's,
a B-sequence verify step's and a prefill chunk's time goes, by stage group. Called from step_prof.py (its arguments):
  XX_TREE=<t> tools/tp2.sh prof python3 engine/tests/step_prof.py --ctx 64,9400 [--steps 32] [--verify 8 --vseqs 1,4]
For each --ctx (several: each in turn): one sequence prefilled to that length (doc_long's tokens repeated, --chunk rows
a step), then
  wall    --steps greedy decode steps as the server's plain decoding runs them (run(DECODE): step + sampling), nothing
          synchronized in between
  staged  the same number of steps with every stage synchronized and timed (the chk points, sync mode 2): ms per step of
          each stage group (MODEL: server/model.py PROF_GROUPS — (group, stage name prefixes) in order; without it a
          stage's group is its name up to the first '.'), then the top lines (--full: every line, name:line ms ×calls).
Synchronizing every stage adds its own latency (~tens of µs a stage), so the staged total is above the wall time; the
shares show where the time goes. Rank 0 prints.
--verify N,…      at each --ctx also an N-row verify step (kind VERIFY, all logits, rewound to the same position each
                  time: a draft round's target step without the drafter's own rows), --steps times, wall and staged.
--vseqs B,…       the --verify steps over B sequences of N rows each (B·N rows; slots 0…B−1 each prefilled to --ctx from
                  its own rotation of doc_long, so the rows' tokens and the expert union differ by sequence); several
                  counts: each in turn (1,4: c = 1 and c = 4 verify steps in one run).
--ab-verify S     the --verify steps also with each patch set ('+p,-q;+r': sets split by ';', each switched in this
                  process and restored after), timed the same way (timing only: a repeated verify-shaped step is not
                  rewound exactly — no drafter rollback — so its logits are not compared here; bits: patch_check).
--experts         after the --verify timings: the drafter (draft_init(DRAFTER, draft_args), when the model drafts), then
                  the verify step's distinct routed experts a layer (the binding's expert_count / expert_take: the MoE
                  union, for its byte floor; a layer that routes nothing — dense — is left out).
--prefill-at P,…  one prefill chunk of each --pf-rows size at each position (the slot filled from 0 before each), wall
                  and staged, by group.
--pf-rows R,…     the --prefill-at chunk sizes (default --chunk).
--lanes L,…       the --prefill-at chunks (the first position) also with the prefill lanes variable = L (MODEL:
                  server/model.py LANES_ENV, its key after XX_ — default PF_LANES; --lanes-env names another variable).
--ab-pf S         instead of the --prefill-at timings: at each position the first --pf-rows chunk with the defaults and
                  each patch set (as --ab-verify), wall only, --ab-rounds rounds alternating (the slot filled once,
                  rewound to the position before each chunk: timing only — a state set_history does not rewind, e.g. a
                  compressor's or a window's, is not the position's).
--nsys            instead: one window with NVTX ranges "decode" (--steps steps at the first --ctx) and "prefill" (one
                  --chunk chunk, then the same chunk staged), synchronized at each end.
Engine calls: iface 1 (docs/iface.md) — fill(PROMPT), run(DECODE), step(VERIFY); init without the drafter (cfg.draft
None), then the model's INIT_CALLS."""
import collections
import os
import time

import ext
import iface  # (server/iface.py)
import model as M  # (server/model.py: step_prof.py puts server/ on the path)
import names
import torch


def grouper():
    """stage name → its group: MODEL: server/model.py PROF_GROUPS ((group, (prefix, …)), … — the first match; "other"
    when none), else the name up to its first '.'"""
    pg = getattr(M, "PROF_GROUPS", None)
    if pg:
        return lambda name: next((g for g, pre in pg if name.startswith(tuple(pre))), "other")
    return lambda name: name.split(".", 1)[0]


def sets(spec):
    """'+p,-q;+r' → [[('p', True), ('q', False)], [('r', True)]] (a name without a sign: on)"""
    out = []
    for s in [x for x in spec.split(";") if x.strip()]:
        out.append([(t.lstrip("+-"), not t.startswith("-")) for t in (x.strip() for x in s.split(",")) if t])
    return out


def label(s):
    return ",".join(("+" if on else "-") + n for n, on in s)


def main(a, say):
    group = grouper()
    ctxs = a.ctxs
    STEPS = 32 if a.steps is None else a.steps
    CH = a.chunk
    PF = [int(x) for x in a.prefill_at.split(",") if x]
    ROWS = [int(x) for x in (a.pf_rows or str(CH)).split(",") if x]
    VR = [int(x) for x in a.verify.split(",") if x]
    LANES = [int(x) for x in a.lanes.split(",") if x]
    LV = a.lanes_env or names.env(getattr(M, "LANES_ENV", "PF_LANES"))  # MODEL: server/model.py LANES_ENV
    AB = sets(a.ab_verify)
    ABP = sets(a.ab_pf)
    VBS = [max(1, int(x)) for x in a.vseqs.split(",") if x]
    VB = max(VBS)
    E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, VB,
                        max(ctxs + [x + max(ROWS) for x in PF]) + 2 * STEPS + 8 + max(VR + [0]) +
                        (2 * CH if a.nsys else 0), max(ROWS + [CH]), max(VR + [1]) * VB, draft=False))
    ext.after_init(E, M, draft=False)  # MODEL: server/model.py INIT_CALLS (the drafter only for --experts)
    base, = ext.prompts(a.prompts, ("doc_long",))

    def fill(ids, pos, slot, ss):  # iface 1: a prompt chunk (prefill kernels), no logits
        E.fill(iface.PROMPT, ids, pos, slot, ss, [])

    def switch(s):  # a patch set on; → what to restore
        was = [(n, E.patch_on(n)) for n, _ in s]
        for n, on in s:
            E.patch(n, on)
        return was

    def restore(was):
        for n, on in was:
            E.patch(n, on)

    def stages(rows, div):
        g = collections.Counter()
        for name, line, ms, n in rows:
            g[group(name)] += ms / div
        return g

    if a.nsys:
        ctx = ctxs[0]
        ids = (base * ((ctx + 3 * CH) // len(base) + 1))[:ctx + 3 * CH]
        E.reset(0)
        for c0 in range(0, ctx - 1, CH):
            c1 = min(ctx - 1, c0 + CH)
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
        for _ in range(STEPS):
            tok = E.run(iface.DECODE, [tok], [p], [0], [0, 1], [0.0], [0], [1.0], [0.0], [1], [p + 1], [1.0], [0.0],
                        [0.0])[0]
            p += 1
        torch.cuda.synchronize()
        dt = time.time() - t
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("prefill")
        t = time.time()
        fill(ids[p:p + CH], list(range(p, p + CH)), [0], [0, CH])
        torch.cuda.synchronize()
        dp = time.time() - t
        torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()
        say(f"[prof] nsys window: decode {1e3 * dt / STEPS:.1f} ms/step at {ctx:,} · prefill {CH} rows {1e3 * dp:.0f} "
            f"ms ({CH / dp:,.0f} tok/s)")
        # the same prefill chunk again, every stage synchronized and timed
        E.sync_mode(2)
        E.prof()
        p += CH
        fill(ids[p:p + CH], list(range(p, p + CH)), [0], [0, CH])
        rows = E.prof()
        E.sync_mode(0)
        g = stages(rows, 1)
        tot = sum(g.values())
        say(f"[prof] prefill {CH} rows staged {tot:.0f} ms: " + " · ".join(f"{k} {v:.0f} ms ({100 * v / tot:.0f}%)"
                                                                         for k, v in g.most_common()))
        top = sorted(rows, key=lambda x: -x[2])[:16]
        say("  top: " + " · ".join(f"{n}:{ln} {ms:.0f}" for n, ln, ms, _ in top))
        E.close()
        return

    def show(rows, div, top_n):  # the groups line and the top line of a staged measurement (ms / div)
        g = stages(rows, div)
        tot = sum(g.values())
        say("  " + " · ".join(f"{k} {v:.1f} ms ({100 * v / tot:.0f}%)" for k, v in g.most_common()))
        top = sorted(rows, key=lambda x: -x[2])[:None if a.full else top_n]
        say("  top: " + " · ".join(f"{n}:{ln} {ms / div:.3f}" + (f"×{c // div}" if a.full else "")
                                   for n, ln, ms, c in top))

    drafted = False
    p = 0
    for ctx in ctxs:
        ids = (base * (ctx // len(base) + 1))[:ctx]
        E.reset(0)
        for c0 in range(0, ctx - 1, CH):
            c1 = min(ctx - 1, c0 + CH)
            fill(ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0])
        st = {"p": ctx - 1, "tok": ids[ctx - 1]}

        def decode(n):
            for _ in range(n):
                q = st["p"]
                st["tok"] = E.run(iface.DECODE, [st["tok"]], [q], [0], [0, 1], [0.0], [0], [1.0], [0.0], [1], [q + 1],
                                  [1.0], [0.0], [0.0])[0]
                st["p"] = q + 1

        decode(2)  # warm-up
        t = time.time()
        decode(STEPS)
        wall = 1e3 * (time.time() - t) / STEPS
        E.sync_mode(2)
        E.prof()
        t = time.time()
        decode(STEPS)
        staged = 1e3 * (time.time() - t) / STEPS
        rows = E.prof()
        E.sync_mode(0)
        say(f"[prof] context {ctx:,}: wall {wall:.1f} ms/step ({1e3 / wall:.1f} tok/s) · staged {staged:.1f} ms/step")
        show(rows, STEPS, 14)
        p = st["p"]
        vids = (base * ((p + max(VR + [0])) // len(base) + 1))[p:p + max(VR + [0])]
        VS = [vids]
        for b in range(1, VB if VR else 1):  # slots 1…B-1: their own rotation of doc_long, prefilled to the same length
            rb = base[(997 * b) % len(base):] + base[:(997 * b) % len(base)]
            ib = (rb * ((p + max(VR)) // len(rb) + 1))[:p + max(VR)]
            E.reset(b)
            for c0 in range(0, p, CH):
                c1 = min(p, c0 + CH)
                fill(ib[c0:c1], list(range(c0, c1)), [b], [0, c1 - c0])
            VS.append(ib[p:])

        def vstep(nb, nv, k):
            for _ in range(k):
                for b in range(nb):
                    E.set_history(b, p)
                E.step(iface.VERIFY, [t for v in VS[:nb] for t in v[:nv]],
                       [q for _ in range(nb) for q in range(p, p + nv)], list(range(nb)),
                       [b * nv for b in range(nb + 1)], True, [])

        nb = VB
        for nb, nv in [(nb, nv) for nb in VBS for nv in VR]:
            for s in [[]] + AB:  # the defaults, then each --ab-verify set (patches switched in this process)
                was = switch(s)
                vstep(nb, nv, 2)
                t = time.time()
                vstep(nb, nv, STEPS)
                wall = 1e3 * (time.time() - t) / STEPS
                E.sync_mode(2)
                E.prof()
                t = time.time()
                vstep(nb, nv, STEPS)
                staged = 1e3 * (time.time() - t) / STEPS
                rows = E.prof()
                E.sync_mode(0)
                say(f"[prof] verify {nb}×{nv} rows at {p:,}{' [' + label(s) + ']' if s else ''}: wall {wall:.1f} "
                    f"ms/step · staged {staged:.1f} ms/step")
                show(rows, STEPS, 14)
                restore(was)  # back to the defaults
        if a.experts and VR:  # (last: a drafter may add its own rows to every later step)
            if not (hasattr(E, "expert_count") and hasattr(E, "expert_take")):
                raise SystemExit("--experts: this engine's binding has no expert_count / expert_take")
            if M.DRAFTS and not drafted:
                E.draft_init(M.DRAFTER, M.draft_args(None))
                drafted = True
            for nv in VR:
                E.expert_count(True)
                vstep(nb, nv, 2)
                ex, n = E.expert_take()
                u = [x for x in ex if x > 0]  # the MoE layers (a dense layer routes nothing)
                say(f"[prof] verify {nb}×{nv} rows: routed experts a layer (distinct) mean {sum(u) / len(u):.1f} · "
                    f"min {min(u):.0f} · max {max(u):.0f} · sum over {len(u)} layers {sum(u):.0f}")
        E.set_history(0, p)

    for start in PF if ABP else []:
        nr = ROWS[0]
        ids = (base * ((start + nr) // len(base) + 1))[:start + nr]
        E.reset(0)
        for c0 in range(0, start, CH):
            c1 = min(start, c0 + CH)
            fill(ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0])
        res = collections.defaultdict(list)
        for rnd in range(a.ab_rounds):
            for i, s in enumerate([[]] + ABP):
                was = switch(s)
                E.set_history(0, start)
                torch.cuda.synchronize()
                t = time.time()
                fill(ids[start:start + nr], list(range(start, start + nr)), [0], [0, nr])
                torch.cuda.synchronize()
                res[i].append(1e3 * (time.time() - t))
                restore(was)  # back to the defaults
        for i, s in enumerate([[]] + ABP):
            v = res[i]
            say(f"[prof] prefill {nr} rows at {start:,} [{label(s) or 'defaults'}]: wall " +
                " / ".join(f"{x:.0f}" for x in v) + f" ms (mean {sum(v) / len(v):.1f}, min {min(v):.0f})")
    lv0 = os.environ.get(LV)
    for start, nr, lanes in [(q, r, L) for L in [0] + LANES for q in (PF if not L else PF[:1]) for r in ROWS] \
            if not ABP else []:
        if lanes:
            os.environ[LV] = str(lanes)
        elif lv0 is None:
            os.environ.pop(LV, None)
        else:
            os.environ[LV] = lv0
        lt = f" · {LV} {lanes}" if lanes else ""
        ids = (base * ((start + nr) // len(base) + 1))[:start + nr]
        for stg in (False, True):
            E.reset(0)
            for c0 in range(0, start, CH):
                c1 = min(start, c0 + CH)
                fill(ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0])
            torch.cuda.synchronize()
            if stg:
                E.sync_mode(2)
                E.prof()
            t = time.time()
            fill(ids[start:start + nr], list(range(start, start + nr)), [0], [0, nr])
            torch.cuda.synchronize()
            dt = 1e3 * (time.time() - t)
            if not stg:
                wall = dt
                continue
            rows = E.prof()
            E.sync_mode(0)
            g = stages(rows, 1)
            say(f"[prof] prefill {nr} rows at {start:,}{lt}: wall {wall:.0f} ms ({nr * 1e3 / wall:,.0f} tok/s) · "
                f"staged {dt:.0f} ms")
            say("  " + " · ".join(f"{k} {v:.0f} ms ({100 * v / dt:.0f}%)" for k, v in g.most_common()))
            top = sorted(rows, key=lambda x: -x[2])[:None if a.full else 16]
            say("  top: " + " · ".join(f"{n}:{ln} {ms:.1f}" + (f"×{c}" if a.full else "") for n, ln, ms, c in top))
    if lv0 is None:
        os.environ.pop(LV, None)
    else:
        os.environ[LV] = lv0
    E.close()
