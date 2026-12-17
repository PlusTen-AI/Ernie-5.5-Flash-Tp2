#!/usr/bin/env python3
"""step_prof.py — where a verify step's / a prefill chunk's time goes (TP=2; through tools/tp2.sh, which appends --rank
and --head-ip):
  XX_TREE=<t> tools/tp2.sh prof python3 engine/tests/step_prof.py [--ctx 8192] [--rows 1,2,4,6] [--reps 8]
      [--pf 0,131072] [--ab 'a,b;c;+d,e'] [--pf-ab 'a;b'] [--slots 4 --ctx-max 1048576 --pool 12]
One sequence prefilled to --ctx (doc_long's tokens repeated, --chunk rows a step), then for each verify width n in
--rows: an n-row step (all logits, rewound to the same position each time — a draft round's verify step), and one
drafting (draft_at, when the model drafts: server/model.py DRAFTS > 0, and the binding has it) at the end of the prompt:
  wall    median ms of --reps calls (synchronized at each end, nothing in between)
  parts   the same with every stage synchronized and timed (the step assembly's chk points, sync mode 2): ms per call
          of each stage. Synchronizing every stage adds ~tens of µs a stage, so the parts sum above the wall time
          (small stages read high: judge decode items by wall ms).
Also each node's MemFree after load and after each of the model's init calls (memory). Rank 0 prints.

--pf P1,P2,…  prefill points, before the verify widths: the slot filled to each position, then one --chunk-row chunk
              there (fill, as the server's prompt chunks): wall with the defaults (P260 pf_lanes + P261 pf_sp when on)
              and eager (pf_lanes off), the eager parts by op. Positions are ms only: set_history rewinds the
              positional caches, not a state that is not rewound (MODEL: recurrent / tail state).
--pf-ab G     at the --pf points: each patch group off / on (walls, two alternating rounds), and a bitwise check of a
              fresh chunk at position 0 (slot reset: 64 logit rows spread over the chunk).
--ab G        before the plain lines: each group off / on, wall ms of each --rows width in two alternating rounds
              (A B A B), and the verify logits off vs on bitwise — next to a control (off vs off again): a pair that
              is not repeatable (a state set_history does not restore) says so instead of a false DIFFERENT.
              G = 'a,b;c;+d,e': groups split by ';', a group's names switched together, '+name' on in both arms.
--slots / --ctx-max / --pool  the serving shape (e.g. 4 slots, 1M positions) and its KV pool right after init (P125
              kv_pool_init with --pool GiB kept free and the served cap — server.kv_pool_gib, --pool-cap —, warm: the
              server's call) — the measurements then run in it.
--no-draft    (or --no-mtp) no drafter (init cfg.draft None, no draft_init: the target alone, no drafting line).
Engine calls: iface 1 (docs/iface.md) — prompt chunks fill(PROMPT), the bitwise chunk step(LAST), the verify widths and
the source rows step(DECODE) (the binding's kind table picks the kernels: e.g. GLM's decode kernels for ≤ 16 rows).

--seqs 1,4,8,16 (concurrency, engine/tests/conc_prof.py): max(seqs) slots, each prefilled to --ctx, then draft rounds
over the first B slots for each B (rounds, phases, parts, verify widths); --content: several
contents in one run (e.g. prose + code), --variants with fixed=N and a B / content scope, --turns: conc_prof.py.
--replies N: instead of those rounds, each variant on fresh replies of N tokens, one sequence at a time (conc_prof.py).

The group profile (engine/tests/group_prof.py: --steps / --verify / --prefill-at / --nsys; the modes above skipped):
  XX_TREE=<t> tools/tp2.sh prof python3 engine/tests/step_prof.py --ctx 64,9400 [--steps 32] [--verify 8 --vseqs 1,4]
      [--ab-verify '+p,-q;+r'] [--experts] [--prefill-at 0,131072 [--pf-rows 4096,8192] [--lanes 1,2] [--ab-pf S]]
      [--nsys] [--full]
at each --ctx (several: each in turn): plain decode steps through run() and B-sequence verify steps (kind VERIFY), wall
and staged by stage group (MODEL: server/model.py PROF_GROUPS) + the top lines; prefill chunks at positions (fills from
0, wall and staged; or patch sets, wall only); an nsys window. Its --verify / --pf-rows / --ab-verify are what --rows
and --ab are here (verify widths of one sequence; patch groups off / on with a bitwise check).
MODEL: the per-token cache bytes of the pool line come from server/model.py TOKEN_BYTES."""
import argparse
import collections
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]  # tools/: qlog, as server/main.py
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import settings  # noqa: E402
import ext  # noqa: E402
import torch  # noqa: E402

SV = settings.defaults(ROOT)[0]["server"]  # (serve.toml < serve.model.toml: this model's serving defaults)
ap = argparse.ArgumentParser()
ap.add_argument("--ctx", default="8192", help="prefill length (the group profile: several, e.g. 64,9400)")
ap.add_argument("--rows", default=None, help="verify widths (default 1,2,4,6; the group profile: --verify)")
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--reps-at", default="", help="conc_prof (--seqs): the timed rounds of these B values, 'B=N,…' (others "
                "--reps; default none)")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="", help="prompts.json, or a json with prompt_ids (default: the first of "
                "/work/results/ref/prompts.json, /work/ref/prompts.json that exists)")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--chunk", type=int, default=SV["chunk"], help="prefill rows a step (default serve.toml server.chunk)")
ap.add_argument("--reserve", type=float, default=None,
                help="GiB kept free for the closing pool line (default: the serving server.memory_free_gib)")
ap.add_argument("--pool-cap", type=float, default=None, help="the KV pool's GiB at most, --pool and the closing line "
                "(default: the serving server.kv_pool_gib — settings.pool_args; 0 = no cap)")
ap.add_argument("--ab", default="", help="patch groups 'a,b;c;+d,e': per group, verify walls off / on and the logits "
                "bitwise (docstring)")
ap.add_argument("--ab-env", default="", help="VAR=v1/v2/…: the 'on' runs once per value of VAR")
ap.add_argument("--pf", default="", help="prefill points: positions of one --chunk chunk each (e.g. 0,131072)")
ap.add_argument("--pf-ab", default="", help="--pf: patch groups (as --ab) off / on at each point, and a fresh "
                "chunk's logits at position 0 bitwise")
ap.add_argument("--slots", type=int, default=1)
ap.add_argument("--ctx-max", type=int, default=0, help="positions a slot holds (default: what the points need)")
ap.add_argument("--pool", type=float, default=-1.0, help="right after init: the KV pool with this many GiB kept free")
ap.add_argument("--no-draft", "--no-mtp", dest="no_draft", action="store_true",
                help="no drafter (init without cfg.draft, no draft_init, no drafting line)")
ap.add_argument("--seqs", default="", help="concurrency profile: B values (e.g. 1,4,8,16); the other modes are skipped")
ap.add_argument("--variants", default="base=", help="--seqs: 'name[@B,…,content,…]=+patch,-patch,fixed=N;…' (each on "
                "top of the defaults; conc_prof.py)")
ap.add_argument("--staged-variant", default="", help="--seqs: also the staged parts under this variant at the largest B")
ap.add_argument("--content", default="", help="--seqs: the contents in turn, 'code' or name=FILE.json (request, filler), "
                "e.g. prose=engine/tests/prose_prompt.json,code (default: the code request on doc_long; conc_prof.py)")
ap.add_argument("--turns", type=int, default=0, help="--seqs: a B's variants in turns of this many rounds, round robin "
                "(default 0: one variant after the other; conc_prof.py)")
ap.add_argument("--reply-dump", default="", help="--replies: a folder — rank 0 writes each counted reply's tokens and "
                "rounds there as <content>_<variant>_<i>.json (default: none; conc_prof.py)")
ap.add_argument("--replies", type=int, default=0, help="--seqs: instead of the continued rounds, each variant on fresh "
                "replies of this many tokens — one per request of each content, one sequence at a time (default 0: "
                "off; conc_prof.py)")
# the group profile (engine/tests/group_prof.py; its docstring)
ap.add_argument("--steps", type=int, default=None, help="group profile: plain decode steps (run) a measurement, also the "
                "--verify and --nsys repeats (default 32)")
ap.add_argument("--verify", default="", help="group profile: N-row verify steps at each --ctx, e.g. 8")
ap.add_argument("--vseqs", default="1", help="--verify steps over this many sequences of N rows each (several: 1,4)")
ap.add_argument("--ab-verify", default="", help="--verify also with these patch sets, ';'-separated (e.g. "
                "'+f8_mid32;-dsa_select_pf'), timed the same way")
ap.add_argument("--experts", action="store_true", help="after the --verify timings: the drafter, then the verify step's "
                "distinct routed experts a layer (the binding's expert_count / expert_take)")
ap.add_argument("--prefill-at", default="", help="group profile: one prefill chunk of each --pf-rows size at these "
                "positions, wall and staged")
ap.add_argument("--pf-rows", default="", help="--prefill-at chunk sizes (rows; default --chunk), e.g. 4096,8192")
ap.add_argument("--lanes", default="", help="--prefill-at chunks also with the lanes variable = L, e.g. 1,2")
ap.add_argument("--lanes-env", default="", help="the variable --lanes sets (default XX_ + server/model.py LANES_ENV, "
                "else XX_PF_LANES)")
ap.add_argument("--ab-pf", default="", help="prefill chunks with the defaults and these patch sets, ';'-separated, wall "
                "only (replaces the --prefill-at timings)")
ap.add_argument("--ab-rounds", type=int, default=3, help="--ab-pf rounds")
ap.add_argument("--nsys", action="store_true", help="group profile: one nsys window instead (NVTX decode / prefill)")
ap.add_argument("--full", action="store_true", help="group profile: every stage line (name:line ms calls)")
a = ap.parse_args()
R0 = a.rank == 0
ALL = os.environ.get(names.env("PROF_ALL")) == "1"  # XX_PROF_ALL=1: every rank prints its own lines (per-rank stage ms)


def say(*x):
    if R0 or ALL:
        print(*x, flush=True)


a.ctxs = [int(x) for x in a.ctx.split(",") if x]
if (a.content or a.turns or a.replies) and not a.seqs:
    raise SystemExit("--content / --turns / --replies: the concurrency profile's (with --seqs)")
if a.steps is not None or a.verify or a.prefill_at or a.nsys:  # the group profile
    if a.rows is not None or a.ab or a.ab_env or a.pf or a.pf_ab or a.seqs:
        raise SystemExit("the group profile (--steps / --verify / --prefill-at / --nsys) takes --verify N, --pf-rows R, "
                         "--ab-verify S — not --rows / --ab / --ab-env / --pf / --pf-ab / --seqs")
    import group_prof  # noqa: E402
    group_prof.main(a, say)
    sys.exit(0)
if a.vseqs != "1" or a.ab_verify or a.experts or a.pf_rows or a.lanes or a.ab_pf or a.full:
    raise SystemExit("--vseqs / --ab-verify / --experts / --pf-rows / --lanes / --ab-pf / --full: the group profile's "
                     "(with --steps / --verify / --prefill-at / --nsys)")
if len(a.ctxs) != 1:
    raise SystemExit("--ctx: one length here (several: the group profile — --steps / --verify / --prefill-at)")
a.ctx = a.ctxs[0]
ROWS = [int(x) for x in (a.rows or "1,2,4,6").split(",")]
if a.seqs:
    import conc_prof  # noqa: E402
    conc_prof.main(a, say)
    sys.exit(0)
PF = sorted(int(x) for x in a.pf.split(",")) if a.pf else []
if PF and "pf_lanes" not in settings.patch_names(ROOT):  # (the binding stops on a patch name it does not have)
    raise SystemExit("--pf: this engine has no pf_lanes (P260, patches.def) — its prefill chunks: --prefill-at")
CH = a.chunk
DRAFTS = 0 if a.no_draft else M.DRAFTS
CTX = max([a.ctx_max, a.ctx] + [p + CH for p in PF]) + 64
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, a.slots, CTX, CH, 64, not a.no_draft, a.pool >= 0))
mf = [("load", E.mem_free())]
for f in M.INIT_CALLS:  # MODEL: server/model.py (then draft_init, as ext.after_init and the server)
    getattr(E, f)()
    mf.append((f, E.mem_free()))
if DRAFTS:
    E.draft_init(M.DRAFTER, M.draft_args(None))
    mf.append(("draft_init", E.mem_free()))
say("[mem] MemFree GiB rank0/rank1 · " + " · ".join(f"after {k} {v[0]:.1f}/{v[1]:.1f}" for k, v in mf))
if a.pool >= 0:  # the server's pool (P125): warm-up of the serving paths, then min MemFree of both nodes − the reserve
    tot = E.kv_pool_init(*settings.pool_args(ROOT, a.pool, a.pool_cap), True)  # (the served cap)
    say(f"[mem] {a.slots} slots × {CTX} positions, KV pool with {a.pool:g} GiB kept free: {tot} chunks = "
        f"{tot * 2 / 1024:.2f} GiB a rank ≈ {tot * 2 ** 21 / (M.TOKEN_BYTES or 1.0) / 1e6:.2f}M tokens")
d, = ext.prompts(a.prompts, ("doc_long",))
ids = (d * (CTX // len(d) + 2))[:CTX]


def timed(f, n):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        E.sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def staged(f, n):
    E.sync_mode(2)
    E.prof()
    for _ in range(n):
        f()
    E.sync()
    pr = E.prof()
    E.sync_mode(0)
    g = collections.OrderedDict()
    for what, line, ms, cnt in sorted(pr, key=lambda x: x[1]):
        g[what] = g.get(what, 0.0) + ms / n
    return g


def groups(spec):  # 'a,b;+c,d' → [(label, switched names, names on in both arms)]
    out = []
    for g in [x for x in spec.split(";") if x]:
        nm = [x for x in g.split(",") if x]
        out.append((g, [x for x in nm if not x.startswith("+")], [x[1:] for x in nm if x.startswith("+")]))
    return out


def arm(grp, on):
    _, sw, both = grp
    for p in both:
        E.patch(p, True)
    for p in sw:
        E.patch(p, on)


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int32), y.view(torch.int32))


def fill_to(p1, p0=0):
    for c0 in range(p0, p1, CH):
        n = min(CH, p1 - c0)
        E.fill(iface.PROMPT, ids[c0:c0 + n], list(range(c0, c0 + n)), [0], [0, n], [])


if PF:  # the prefill points
    pfgs = groups(a.pf_ab)
    dflt = {p: E.patch_on(p) for g in pfgs for p in g[1] + g[2]}
    sel = list(range(0, CH, max(1, CH // 64)))[:64]
    for pfg in pfgs:  # a fresh chunk at position 0, the group off vs on
        lg = {}
        for on in (False, True):
            arm(pfg, on)
            E.reset(0)
            lg[on] = E.step(iface.LAST, ids[:CH], list(range(CH)), [0], [0, CH], False, sel).cpu()
        for p, v in dflt.items():
            E.patch(p, v)
        say(f"[chk] prefill {CH} @ 0, {pfg[0]} off vs on: {len(sel)} logit rows "
            f"{'bitwise identical' if same(lg[False], lg[True]) else 'DIFFERENT'}")
    lanes = E.patch_on("pf_lanes")
    E.reset(0)
    at = 0
    for p0 in PF:
        E.set_history(0, at)
        fill_to(p0, at)

        def chunk(p0=p0):
            E.set_history(0, p0)
            E.fill(iface.PROMPT, ids[p0:p0 + CH], list(range(p0, p0 + CH)), [0], [0, CH], [])
        chunk()  # warm
        for pfg in pfgs:
            res = collections.OrderedDict()
            for _ in range(2):
                for on in (False, True):
                    arm(pfg, on)
                    res.setdefault("on" if on else "off", []).append(timed(chunk, 1))
            for p, v in dflt.items():
                E.patch(p, v)
            say(f"[ab] prefill {CH} @ {p0}, {pfg[0]} " + " · ".join(
                f"{k} {statistics.median(x):.1f} ({'/'.join(f'{y:.1f}' for y in x)})" for k, x in res.items()) + " ms")
        w_d = timed(chunk, 2)
        if hasattr(E, "info"):  # MODEL: the binding's plan / switch summary, when it has one
            say(f"[info] {E.info(False)}")
        E.patch("pf_lanes", False)
        w_e = timed(chunk, 1)
        g = staged(chunk, 1)
        E.patch("pf_lanes", lanes)
        kind = ("lanes + SP" if E.patch_on("pf_sp") else "lanes") if lanes else "eager"
        say(f"[prof] prefill {CH} rows @ {p0}: wall defaults ({kind}) {w_d:.1f} ms "
            f"({CH / w_d * 1e3:.0f} tok/s) · eager {w_e:.1f} ms · parts (synchronized, sum {sum(g.values()):.1f}): " +
            " · ".join(f"{k} {v:.3f}" for k, v in g.items()))
        at = p0 + CH
    E.set_history(0, min(a.ctx, at))  # (ms only below: the rows under a.ctx are the prompt's)
    if at < a.ctx:
        fill_to(a.ctx, at)
else:
    E.reset(0)
    fill_to(a.ctx)
m3 = E.mem_free()
say(f"[mem] after a {a.ctx}-token prefill {m3[0]:.1f}/{m3[1]:.1f} GiB")
P = a.ctx
lg = E.step(iface.DECODE, [ids[P]], [P], [0], [0, 1], False, [])  # the source row for the drafting (position P)
bonus = int(lg[0].argmax())
P += 1


def verify(n):
    def f():
        E.set_history(0, P)
        E.step(iface.DECODE, ids[P:P + n], list(range(P, P + n)), [0], [0, n], True, [])
    return f


def verify_lg(n):
    E.set_history(0, P)
    return E.step(iface.DECODE, ids[P:P + n], list(range(P, P + n)), [0], [0, n], True, []).cpu()


def draft():
    E.set_history(0, P)  # (the source: the step at P − 1 above; draft_at only writes rows ≥ P)
    E.draft_at(0, bonus, P)


E.set_history(0, P)
E.step(iface.DECODE, ids[P:P + 1], [P], [0], [0, 1], True, [])  # warm
var, vals = a.ab_env.split("=", 1) if a.ab_env else ("", "")
vals = vals.split("/") if var else [""]
for grp in groups(a.ab):  # --ab: each group off vs on (each value of --ab-env): walls, logits bitwise + a control
    was = {p: E.patch_on(p) for p in grp[1] + grp[2]}
    for n in ROWS:
        res, lgs = collections.OrderedDict(), collections.defaultdict(list)
        for _ in range(2):
            arm(grp, False)
            res.setdefault("off", []).append(timed(verify(n), a.reps))
            lgs["off"].append(verify_lg(n))
            for v in vals:
                if var:
                    os.environ[var] = v
                arm(grp, True)
                k = f"on {v}".strip()
                res.setdefault(k, []).append(timed(verify(n), a.reps))
                lgs[k].append(verify_lg(n))
        ref = lgs["off"][0]
        if not same(ref, lgs["off"][1]):
            bits = "not repeatable (off ≠ off again: a state set_history does not restore — patch_check decides)"
        else:
            bits = "bitwise identical" if all(same(ref, x) for x in sum(lgs.values(), [])) else "DIFFERENT"
        say(f"[ab] verify {n} row{'s' if n > 1 else ''} @ {P}, {grp[0]} " +
            " · ".join(f"{k} {statistics.median(x):.2f} ({'/'.join(f'{y:.2f}' for y in x)})" for k, x in res.items()) +
            f" ms · logits off vs on {bits}")
    for p, w in was.items():
        E.patch(p, w)
for n in ROWS:
    w = timed(verify(n), a.reps)
    g = staged(verify(n), max(2, a.reps // 2))
    say(f"[prof] verify {n} row{'s' if n > 1 else ''} @ {P}: wall {w:.2f} ms · parts (synchronized, sum "
        f"{sum(g.values()):.2f}): " + " · ".join(f"{k} {v:.2f}" for k, v in g.items()))
# the source row at P − 1 again (the verifies above replaced it)
E.set_history(0, P - 1)
E.step(iface.DECODE, [ids[P - 1]], [P - 1], [0], [0, 1], False, [])
if DRAFTS and hasattr(E, "draft_at"):  # MODEL: a drafter that drafts only inside rounds: its ms from conc_prof
    w = timed(draft, a.reps)
    g = staged(draft, max(2, a.reps // 2))
    say(f"[prof] drafting ({DRAFTS} drafts) @ {P}: wall {w:.2f} ms · parts (synchronized, sum {sum(g.values()):.2f}): "
        + " · ".join(f"{k} {v:.2f}" for k, v in g.items()))
if a.pool < 0:  # the KV pool the server would take (P125: its memory_free_gib and kv_pool_gib, or --reserve / --pool-cap)
    a.reserve, cap = settings.pool_args(ROOT, a.reserve, a.pool_cap)
    tot = E.kv_pool_init(a.reserve, cap, False)
    per = M.TOKEN_BYTES or 1.0  # MODEL: growing cache bytes a token on one rank (server/model.py)
    say(f"[mem] KV pool with {a.reserve:g} GiB kept free: {tot} chunks = {tot * 2 / 1024:.1f} GiB a rank ≈ "
        f"{tot * 2 ** 21 / per / 1e6:.2f}M tokens ({per:.0f} B a token a rank)")
E.close()
