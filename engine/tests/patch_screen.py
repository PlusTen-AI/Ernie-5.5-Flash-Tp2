#!/usr/bin/env python3
"""patch_screen.py — a model's runtime patches screened in ONE TP2 process (one load): each patch switchable in-process
flipped from its current state, the workloads it rides timed off / on and their outputs compared bitwise with the
current state's in the same run. It reports and writes no default: a person decides. Through tools/tp2.sh (it appends
--rank, --head-ip):
  XX_TREE=<t> XX_GPU_LOCK=1 tools/tp2.sh screen python3 engine/tests/patch_screen.py [--ctx 8192] [--reps 0]
      [--budget 30] [--only a,b] [--label screen]
Patches: patches.def in file order, its current state (defaults, XX_PATCHES applied). Listed, not measured:
  fixed      server/model.py PATCH_FIXED {name: why} — read at init / load, by the server, or a slot's state (MODEL)
  elsewhere  a description head (before its first ':' / ' — ') that names the server or checkpoints, or every workload
             it rides off (below)
Workloads (serve.toml < serve.model.toml: server.chunk; server/model.py DRAFTS), text = this tree's docs and sources
tokenized, each slot its own stretch:
  W1    a verify step of 1 sequence × (1 + d1) rows at position --ctx (VERIFY kind: the decode kernels)
  W2    4 sequences × (1 + d4) rows in one verify step (each at --ctx)
        d1, d4: --drafts, default server/model.py SCREEN_DRAFTS (the drafts a round at c 1 / c 4 under the engine's
        own rule, MODEL), else DRAFTS for both
  W3    one prefill chunk of server.chunk rows at position 0 (LAST kind, 64 logit rows)
  W4.1  W1 at position LONG (131072, past the models' long-context bounds): one prefill to LONG,
  W4.4  W2 at LONG  — the other three sequences and W5's take that history over (P146 ckpt_share)
  W5    one prefill chunk at LONG, the slot's state restored (P146 ckpt_restore) before each
  W6.1  a draft round of 1 sequence at --ctx (spec_round: verify, accept, commit, the next round's drafts) — before it,
        not timed: the slot restored to --ctx (P146), its first token + drafts (step LAST + spec_begin) and one round;
        serving sampling (generation_config.json), a seed a slot; the value: ms a token emitted. Needs a drafter
  W6.4  the same for 4 sequences (the round after the untimed one drafts as rounds of 4 do)
  W4 – W6 need P146 checkpoints (ckpt_on): off, their patches are listed as not exercised.
Rides — a patch is measured only on the workloads it rides, from its name and description head:
  drafter   a name with a drafter prefix (server/model.py DRAFT_PREFIXES) or a head naming the drafter, draft() or
            the accept → W6.1 · W6.4
  long      a description naming a context bound (long context, position N, ≥ N pools / groups / positions /
            candidates / tokens) → W4.1 · W4.4 (+ W5 when it also says prefill; only W5 when prefill without decode)
  prefill   name pf / prefill, head prefill / lanes → W3, + W5 when its head names a selection (select, idxsel)
  decode    a head with decode / verify, or neither marker → W1 · W2
Per patch: A / B / A (current, flipped, current) over its workloads; a measurement is the median of --reps calls
(W1 / W2 / W4 / W6: 0 = ~1 s of calls from the baseline's ms, 10 … 50; a new state's graphs captured first; W3 / W5:
--pf-reps chunks). Δ = the patch's effect, on − off (B − (A1 + A2) / 2 for a patch now off, its negative for one now
on): < 0 the patch is faster.
Noise per workload: thr = 2 × spread, spread = 1.4826 · MAD of A2 − A1 over the run's patches (a workload with fewer
than 8 patches: A / A pairs up to 8). Every Δ with |Δ| ≥ thr is measured once more (one more A/B/A of that workload):
beyond thr only when both Δ are, with the same sign (a lone outlier — GLM 12-02: two decode Δ of ~2 % from switches
only prefill reads — stays neutral); the Δ shown is their mean.
Bits: B's output of one call vs the current state's — logits (W1 – W5); W6: the round's tokens, the next drafts and the
verify logits (spec_logits when the binding has it). A patch whose description says "same distribution" (e.g. P016,
P684) changes W6's tokens by design: not compared there, and its W6 Δ (these seeds' rounds) is shown but not classed.
Classes (a report, not a decision):
  bug            outputs differ (a runtime patch must be bitwise its base) — listed, not dropped
  fix candidate  on is slower beyond thr in some workload ("mixed" when faster in another): look at its shape-bound
                 constants (M ranges, tiles, splits, waves) for this model's shapes — not a drop
  gain           on is faster beyond thr, slower nowhere
  neutral        within thr; whether its branch ran is not instrumented (the description says where it acts)
  not exercised  'elsewhere' above (not measured)
Budget: after the setup the plan (patches × their workloads × A/B/A × reps × the baseline's ms with the work before
each call, + 25 % for the re-measures, + the A / A pairs) is printed in minutes; over --budget it stops before
measuring. After the first pass the re-measures' own minutes are printed; those past --budget (from the start) are
skipped (their Δ then counts within thr: neutral, "unconfirmed (budget)"). Rank 0 decides (re-measures, the stop) and
sends it to the other ranks (TCP, port + 2) so every rank makes the same engine calls. Output: rank 0's lines and
<out>/<label>.tsv.
Slots: 0–3 W1 / W2 · 4 W3 · 5–8 W4 (5 prefilled to --long, 6–8 share it) · 9 W5 (shares it) · 10–13 W6 (share 0–3).
Engine calls: iface 1 (docs/iface.md) + patch / patch_on (+ spec_logits when there)."""
import argparse
import json
import os
import re
import socket
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server")]
import iface  # noqa: E402
import names  # noqa: E402

CLASSES = ("bug", "fix candidate", "gain", "neutral", "not exercised")
WORK = ("W1", "W2", "W3", "W4.1", "W4.4", "W5", "W6.1", "W6.4")
GROUPS = {"W4": ("W4.1", "W4.4"), "W6": ("W6.1", "W6.4")}
CHUNKW = ("W3", "W5")      # one prefill chunk a call (--pf-reps calls a measurement)
ROUNDW = ("W6.1", "W6.4")  # draft rounds (the value: ms a token emitted)
NMIN = 8                   # A2 − A1 samples a workload's noise is taken from at least (the rest: A / A pairs)
LONG = 131072              # W4 / W5 position: past the long-context bounds (≥ 96K)
LONG_RE = re.compile(r"long[ -]context|position [\d,]{5,}|(?:≥|>=) ?[\d,]{4,} (?:local )?"
                     r"(?:pools|groups|positions|candidates|tokens)", re.I)


def defs(path=os.path.join(HERE, "..", "src", "model", "patches.def")):
    """patches.def in file order: [(num, name, default, description)]"""
    pat = rf'^{names.ENV}_PATCH\(\s*(\d+),\s*(\w+),\s*(true|false),\s*"(.*)"\)\s*$'
    with open(path) as f:
        return [(int(n), nm, d == "true", ds) for n, nm, d, ds in re.findall(pat, f.read(), re.M)]


def head(desc):
    """what a patch acts on: its description before the first ':' or ' — '"""
    return re.split(r":| — ", desc, maxsplit=1)[0]


def touches_prefill(name, desc):
    return bool(re.search(r"(^|_)(pf|prefill)(\d|_|$)", name) or re.search(r"\bprefill\b|\blanes?\b", head(desc), re.I))


def rides(name, desc, draft_prefixes):
    """the workloads a patch rides here (module docstring), or () and why: its path is the server's / checkpoints'"""
    h = head(desc)
    if any(p.rstrip("._") and name.startswith(p.rstrip("._")) for p in draft_prefixes):
        return GROUPS["W6"], ""
    m = re.search(r"server|checkpoint", h, re.I)
    if m:
        return (), m.group(0).lower()
    if re.search(r"drafter|draft\(\)|accept", h, re.I):
        return GROUPS["W6"], ""
    pf, dec = touches_prefill(name, desc), bool(re.search(r"decode|verify", h, re.I))
    if LONG_RE.search(desc):
        return (("W5",) if pf and not dec else GROUPS["W4"] + (("W5",) if pf else ())), ""
    ws = ("W1", "W2") if dec or not pf else ()
    if pf:
        ws += ("W3",) + (("W5",) if re.search(r"select|idxsel", h, re.I) else ())
    return ws, ""


def spread(d):
    """1.4826 · MAD (≈ σ of the A2 − A1 differences)"""
    d = [x for x in d if x == x]
    if len(d) < 2:
        return float("nan")
    m = statistics.median(d)
    return 1.4826 * statistics.median([abs(x - m) for x in d])


def classify(ds, thr, bits):
    """ds {w: [Δ ms, its re-measure]}, thr {w: ms}, bits {w: True | False | None (not compared)} → (class, note); a
    workload is beyond thr only when it was re-measured and both Δ are, with one sign"""
    bad = [w for w, b in bits.items() if b is False]
    if bad:
        return "bug", "outputs differ in " + ",".join(bad)
    up = [w for w, d in ds.items() if len(d) > 1 and all(x > thr[w] for x in d)]
    dn = [w for w, d in ds.items() if len(d) > 1 and all(x < -thr[w] for x in d)]
    if up:
        return "fix candidate", ("mixed: faster in " + ",".join(dn) + ", " if dn else "") + "slower in " + ",".join(up)
    if dn:
        return "gain", "faster in " + ",".join(dn)
    return "neutral", ""


class Ctl:
    """rank 0's decisions to the other ranks (every rank must make the same engine calls): one JSON line over TCP"""

    def __init__(self, rank, world, head_ip, port):
        self.r0, self.fs = rank == 0, []
        if world < 2:
            return
        if self.r0:
            srv = socket.socket()
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("", port))
            srv.listen(world)
            srv.settimeout(900)
            for _ in range(world - 1):
                self.fs.append(srv.accept()[0].makefile("rw"))
            srv.close()
            return
        t0 = time.time()
        while True:
            try:
                self.fs.append(socket.create_connection((head_ip, port), timeout=30).makefile("rw"))
                return
            except OSError:
                if time.time() - t0 > 900:
                    raise
                time.sleep(1)

    def share(self, obj=None):
        if self.r0:
            for f in self.fs:
                f.write(json.dumps(obj) + "\n")
                f.flush()
            return obj
        line = self.fs[0].readline()
        if not line:
            raise SystemExit("[screen] rank 0 gone")
        return json.loads(line)


def main(argv=None):
    t_start = time.time()
    import settings
    import model as M
    SV = settings.defaults(ROOT)[0]["server"]  # serve.toml < serve.model.toml
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--head-ip", required=True)
    ap.add_argument("--port", type=int, default=29721)
    ap.add_argument("--model", default=f"/models/{names.CKPT}")
    ap.add_argument("--table", default="/work/cache/table.tsv")
    ap.add_argument("--ctx", type=int, default=8192, help="W1 / W2 / W6 position (history of each slot)")
    ap.add_argument("--chunk", type=int, default=SV["chunk"], help="W3 / W5 rows (default serve.toml server.chunk)")
    ap.add_argument("--drafts", default=",".join(str(x) for x in getattr(M, "SCREEN_DRAFTS", (M.DRAFTS, M.DRAFTS))),
                    help="drafts a sequence in W1 / W4.1, W2 / W4.4 (d1,d4)")
    ap.add_argument("--reps", type=int, default=0, help="W1 / W2 / W4 / W6 calls a measurement (median; 0: ~1 s, 10 … 50)")
    ap.add_argument("--pf-reps", type=int, default=1, help="W3 / W5 chunks a measurement (median)")
    ap.add_argument("--budget", type=float, default=30.0, help="minutes: a longer plan stops before measuring")
    ap.add_argument("--only", default="", help="names to screen (default: every runtime patch)")
    ap.add_argument("--label", default="screen")
    ap.add_argument("--out", default="/work/results/patch-screen")
    a = ap.parse_args(argv)
    R0 = a.rank == 0

    def say(*x):
        if R0:
            print(*x, flush=True)

    import ext
    import torch
    N1, N4 = (1 + int(x) for x in a.drafts.split(","))  # rows a sequence in W1 / W4.1, W2 / W4.4
    NR = max(N1, N4)
    CH, CTX, DR = a.chunk, a.ctx, int(M.DRAFTS)
    long_on = LONG + CH + NR + 64 <= M.MAX_CONTEXT
    fixed = dict(getattr(M, "PATCH_FIXED", {}))
    dp = tuple(getattr(M, "DRAFT_PREFIXES", ("draft.",)))
    only = {x for x in a.only.split(",") if x}
    D = defs()
    for n in sorted(set(fixed) - {x[1] for x in D}):
        say(f"[screen] server/model.py PATCH_FIXED names {n}: not in patches.def")

    # slots: 0–3 W1 / W2 · 4 W3 · 5–8 W4 (5 prefilled to LONG, 6–8 share it) · 9 W5 (shares it) · 10–13 W6 (share 0–3)
    S4, S5, S6 = [5, 6, 7, 8], 9, [10, 11, 12, 13]
    NS = 14 if long_on or DR else 5
    ctx = max(CTX + NR + 2 * (1 + DR), CH, (LONG + CH + NR) if long_on else 0) + 64
    E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-screen{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    facts = E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, NS, ctx, CH, 64, pool=True))
    ext.after_init(E, M)
    ctl = Ctl(a.rank, int(facts.get("world", 2)), a.head_ip, a.port + 2)
    t_load = time.time() - t_start

    # the KV pool as the server makes it (P125: memory_free_gib kept free), at most what these slots hold unshared
    pool = ""
    if E.kv_on():
        need = (8 * E.kv_need(CTX + NR + 2 * (1 + DR) + 64) + E.kv_need(CH + 64)
                + (5 * E.kv_need(LONG + CH + NR + 64) if long_on else 0) + 6 * E.ckpt_need(max(LONG, CTX)))
        got = E.kv_pool_init(float(SV["memory_free_gib"]), need * 2 / 1024 + 0.5, True)
        pool = f" · KV pool {got} chunks (≤ {need} asked)"
    ck = bool(E.ckpt_on())
    off = {}
    for w in ("W4.1", "W4.4", "W5", "W6.1", "W6.4"):
        if w.startswith(("W4", "W5")) and not long_on:
            off[w] = f"{LONG} past MAX_CONTEXT"
        elif w in ROUNDW and not DR:
            off[w] = "no drafter"
        elif not ck:
            off[w] = "no P146 checkpoints"
    act = [w for w in WORK if w not in off]
    if ck:
        E.ckpt_init(6)  # 0–3: slots 0–3 (shared to 10–13), then 10–13's own · 4: slot 5 at LONG · 5: slot 9's own

    # the text: this tree's docs and sources, tokenized (added tokens dropped), a stretch per slot
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    files = sorted(os.path.join(dp_, f) for d in ("docs", "server", "engine/tests", "tools")
                   for dp_, _, fs in os.walk(os.path.join(ROOT, d)) for f in fs if f.endswith((".md", ".py")))
    text = "\n\n".join(open(f, encoding="utf-8", errors="replace").read() for f in files)
    try:
        added = set(tok.get_added_tokens_decoder())
    except AttributeError:
        added = set()
    ids = [x for x in tok.encode(text, add_special_tokens=False).ids if x not in added]
    L1 = CTX + NR
    need = 4 * L1 + CH + ((LONG + CH + 4 * NR) if long_on else 0)
    ids = (ids * (need // max(1, len(ids)) + 1))[:need]
    seq = [ids[b * L1:(b + 1) * L1] for b in range(4)] + [ids[4 * L1:4 * L1 + CH]]
    lng = ids[4 * L1 + CH:]

    def prefill(b, t, n):  # slot b to n positions (prompt chunks, the token after each along — the server's calls)
        E.reset(b)
        for c0 in range(0, n, CH):
            k = min(CH, n - c0)
            E.fill(iface.PROMPT, t[c0:c0 + k], list(range(c0, c0 + k)), [b], [0, k], [t[c0 + k]])

    def chk(ok, what):
        if not ok:
            raise SystemExit(f"[screen] {what} failed (KV pool {E.kv_free()} of {E.kv_total()} chunks free)")

    t0 = time.time()
    for b in range(4):
        prefill(b, seq[b], CTX)
    if "W4.1" in act:
        prefill(S4[0], lng, LONG)
        chk(E.ckpt_save(S4[0], 4), f"ckpt_save of slot {S4[0]} at {LONG}")
        for b in S4[1:] + [S5]:
            E.reset(b)
            chk(E.ckpt_share(b, 4) == LONG, f"ckpt_share to slot {b}")
        chk(E.ckpt_save(S5, 5), f"ckpt_save of slot {S5}")
    if "W6.1" in act:
        for b in range(4):  # (buffer b: slot b's history, then slot 10 + b's own)
            chk(E.ckpt_save(b, b), f"ckpt_save of slot {b}")
            E.reset(S6[b])
            chk(E.ckpt_share(S6[b], b) == CTX, f"ckpt_share to slot {S6[b]}")
            chk(E.ckpt_save(S6[b], b), f"ckpt_save of slot {S6[b]}")
    E.sync()
    t_fill = time.time() - t0

    gc = {}
    if any(w in act for w in ROUNDW):
        with open(os.path.join(a.model, "generation_config.json")) as f:
            gc = json.load(f)
    T, TK, TP = float(gc.get("temperature", 1.0)), int(gc.get("top_k", -1) or 0), float(gc.get("top_p", 1.0))
    TK = max(0, TK)
    V1, V4 = seq[0][CTX:CTX + N1], [seq[b][CTX:CTX + N4] for b in range(4)]
    VL1 = lng[LONG:LONG + N1]
    VL4 = [lng[LONG + CH + i * NR:LONG + CH + i * NR + N4] for i in range(4)]
    SEL = list(range(0, CH, max(1, CH // 64)))[:64]

    def slots6(w):
        return S6[:1 if w == "W6.1" else 4]

    def prep(w):  # (outside the timed call: its GPU work done before it)
        if w == "W3":
            E.reset(4)
        elif w in ("W1", "W2"):
            for b in range(1 if w == "W1" else 4):
                E.set_history(b, CTX)
        elif w in GROUPS["W4"]:
            for b in S4[:1 if w == "W4.1" else 4]:
                E.set_history(b, LONG)
        elif w == "W5":
            chk(E.ckpt_restore(S5, 5) == LONG, f"ckpt_restore of slot {S5}")
        else:  # a round's start as the server makes it, then one round (the next drafts as the round loop draws them)
            sl = slots6(w)
            for b in sl:
                chk(E.ckpt_restore(b, b - S6[0]) == CTX, f"ckpt_restore of slot {b}")
            for b in sl:
                E.step(iface.LAST, [seq[b - S6[0]][CTX]], [CTX], [b], [0, 1], False, [])
                E.spec_begin(b, T, 1000 + b, 0, TK, TP, 0.0, 1.0, 0.0, 0.0, True)
            E.spec_round(sl, True, [])
        E.sync()

    def verify(sl, vs, at, n):
        return E.step(iface.VERIFY, sum(vs, []), list(range(at, at + n)) * len(sl), sl, [n * i for i in range(len(sl) + 1)],
                      True, [])

    def call(w):
        if w == "W1":
            return verify([0], [V1], CTX, N1)
        if w == "W2":
            return verify([0, 1, 2, 3], V4, CTX, N4)
        if w == "W3":
            return E.step(iface.LAST, seq[4], list(range(CH)), [4], [0, CH], False, SEL)
        if w == "W4.1":
            return verify(S4[:1], [VL1], LONG, N1)
        if w == "W4.4":
            return verify(S4, VL4, LONG, N4)
        if w == "W5":
            return E.step(iface.LAST, lng[LONG:LONG + CH], list(range(LONG, LONG + CH)), [S5], [0, CH], False, SEL)
        return E.spec_round(slots6(w), True, [])

    has_lg = hasattr(E, "spec_logits")
    CALL, PREP, TOK = {}, {}, {}  # per workload: the latest measurement's median call / prep ms, tokens a round

    def meas(w, n):
        ts, cs, ps, out = [], [], [], None
        for _ in range(n):
            t = time.perf_counter()
            prep(w)
            t1 = time.perf_counter()
            out = call(w)
            t2 = time.perf_counter()
            cs.append((t2 - t1) * 1e3)
            ps.append((t1 - t) * 1e3)
            if w in ROUNDW:  # (after the timed call: the round's tokens, the next drafts, its verify logits)
                TOK[w] = sum(len(x) for x in out)
                out = (out, [E.spec_drafts(b) for b in slots6(w)], E.spec_logits() if has_lg else None)
                ts.append(cs[-1] / max(1, TOK[w]))
            else:
                ts.append(cs[-1])
        CALL[w], PREP[w] = statistics.median(cs), statistics.median(ps)
        return statistics.median(ts), out

    def same(x, y):
        if isinstance(x, (tuple, list)):
            return isinstance(y, (tuple, list)) and len(x) == len(y) and all(same(p, q) for p, q in zip(x, y))
        if x is None or y is None or isinstance(x, (int, float)):
            return x == y
        return x.shape == y.shape and torch.equal(x.view(torch.int32), y.view(torch.int32))

    REPS = {w: a.pf_reps if w in CHUNKW else a.reps or 50 for w in act}
    WARM = {w: 1 if w in CHUNKW else 2 for w in act}  # (a new graph key: eager, then captured; chunks' first-call setups)

    # the current state's baseline and reference outputs (and whether a workload repeats bitwise)
    cur = {d[1]: bool(E.patch_on(d[1])) for d in D}
    base, ref, rep_ok = {}, {}, {}
    for w in act:
        meas(w, WARM[w])
        base[w], ref[w] = meas(w, REPS[w] if a.reps or w in CHUNKW else 10)
    if not a.reps:  # (rank 0's counts: every rank the same calls)
        REPS.update(ctl.share({w: min(50, max(10, round(1000 / CALL[w]))) for w in act if w not in CHUNKW}
                              if R0 else None))
    for w in act:
        rep_ok[w] = same(ref[w], meas(w, 1)[1])
    rows = {"W1": f"1 × {N1} rows @ {CTX}", "W2": f"4 × {N4} rows @ {CTX}", "W3": f"{CH} rows @ 0",
            "W4.1": f"1 × {N1} rows @ {LONG}", "W4.4": f"4 × {N4} rows @ {LONG}", "W5": f"{CH} rows @ {LONG}",
            "W6.1": f"a round of 1 @ {CTX}", "W6.4": f"a round of 4 @ {CTX}"}

    def unit(w):
        return (f" a token ({TOK[w]} tokens, round {CALL[w]:.2f} ms)" if w in ROUNDW else "") + (
            f", {PREP[w]:.0f} ms before it" if PREP[w] >= 5 else "")
    say("[base] " + " · ".join(f"{w} {rows[w]} {base[w]:.2f} ms{unit(w)} × {REPS[w]}"
                               + ("" if rep_ok[w] else " (NOT bitwise repeatable)") for w in act)
        + f" · load + init {t_load:.0f} s · fills {t_fill:.0f} s{pool}"
        + (f" · off: {', '.join(f'{w} ({v})' for w, v in off.items())}" if off else "")
        + (f" · W6 sampling T {T:g} top_k {TK} top_p {TP:g}" if "W6.1" in act else ""))

    todo, listed = [], []
    for num, name, dflt, desc in D:
        if only and name not in only:
            continue
        why = fixed.get(name) or ""
        if why:
            listed.append((num, name, cur[name], "fixed: " + why, desc))
            continue
        ws, where = rides(name, desc, dp)
        if where:
            listed.append((num, name, cur[name], f"not exercised: outside the workloads ({where})", desc))
            continue
        on = tuple(w for w in ws if w in act)
        if not on:
            listed.append((num, name, cur[name], "not exercised: " + ", ".join(
                sorted({f"{w} off ({off[w]})" for w in ws})), desc))
            continue
        todo.append((num, name, desc, on))
    nw = {w: sum(w in t[3] for t in todo) for w in act}
    nulls = {w: NMIN - n for w, n in nw.items() if 0 < n < NMIN}

    def cost(ws, k=3):  # seconds of k measurements over workloads ws (A/B/A: 3 and the flipped state's warm-up)
        return sum((k * REPS[w] + (WARM[w] if k == 3 else 0)) * (CALL[w] + PREP[w]) for w in ws) / 1e3 + 0.5

    sec = sum(cost(t[3]) for t in todo) * 1.25 + sum(n * cost((w,), 2) for w, n in nulls.items())
    plan = (f"[plan] {len(todo)} patches measured (" + " · ".join(f"{w} {n}" for w, n in nw.items() if n)
            + f") · {len(listed)} listed · A/B/A (calls a measurement as [base])"
            + (f" + A / A pairs {' · '.join(f'{w} {n}' for w, n in nulls.items())}" if nulls else "")
            + f" → ~{sec / 60:.1f} min (+25 % for the re-measures) · budget {a.budget:g} min · setup "
            f"{(time.time() - t_start) / 60:.1f} min")
    go = ctl.share({"go": sec / 60 <= a.budget} if R0 else None)["go"]
    say(plan)
    if not go:
        say("[plan] over the budget — stopped before measuring (--reps, --pf-reps, --only)")
        E.close()
        return 2

    dA = {w: [] for w in act}  # A2 − A1: the patches' and the A / A pairs'
    for w, n in nulls.items():
        for _ in range(n):
            a1 = meas(w, REPS[w])[0]
            dA[w].append(meas(w, REPS[w])[0] - a1)
    res = {}  # name → {w: {"d": [Δ on − off], "dA": A2 − A1, "bits": bool or None, "a_ok": bool, "tok": (A, B)}}

    def triplet(name, desc, ws):
        c = cur[name]
        dist = bool(re.search(r"same distribution", desc, re.I))
        a1, ta = {}, {}
        for w in ws:
            a1[w] = meas(w, REPS[w])[0]
            ta[w] = TOK.get(w)
        E.patch(name, not c)
        bm, bo, tb = {}, {}, {}
        for w in ws:
            meas(w, WARM[w])
            bm[w], bo[w] = meas(w, REPS[w])
            tb[w] = TOK.get(w)
        E.patch(name, c)
        r = res.setdefault(name, {})
        for w in ws:
            a2, ao = meas(w, REPS[w])
            x = r.setdefault(w, {"d": [], "dA": a2 - a1[w], "a_ok": True})
            x["d"].append((bm[w] - (a1[w] + a2) / 2) * (-1 if c else 1))  # (Δ = on − off)
            x["bits"] = same(bo[w], ref[w]) if rep_ok[w] and not (dist and w in ROUNDW) else None
            x["a_ok"] = x["a_ok"] and (same(ao, ref[w]) if rep_ok[w] else True)
            x["tok"] = (tb[w], ta[w]) if c else (ta[w], tb[w])  # (tokens a round off, on)
        return r

    for i, (num, name, desc, ws) in enumerate(todo):
        r = triplet(name, desc, ws)
        say(f"[screen] {i + 1}/{len(todo)} P{num:03d} {name} {'on→off' if cur[name] else 'off→on'} · " + " · ".join(
            f"{w} Δ {r[w]['d'][0]:+.3f} ms ({100 * r[w]['d'][0] / base[w]:+.2f} %)"
            + ("" if r[w]["bits"] is not False else " OUTPUTS DIFFER")
            + (f" (tokens a round off {r[w]['tok'][0]} → on {r[w]['tok'][1]})"
               if w in ROUNDW and r[w]["tok"][0] != r[w]["tok"][1] else "") for w in ws))
    thr = {w: 2 * spread([res[t[1]][w]["dA"] for t in todo if w in t[3]] + dA[w]) for w in act}
    thr = {w: (v if v == v else 0.0) for w, v in thr.items()}
    again = [(t[1], [w for w in t[3] if abs(res[t[1]][w]["d"][0]) >= thr[w]]) for t in todo]
    again, left, skip = [x for x in again if x[1]], a.budget * 60 - (time.time() - t_start), []
    while again and sum(cost(ws) for _, ws in again) > left:  # (past the budget: the last ones skipped)
        skip.append(again.pop())
    again, skip = ctl.share([again, skip] if R0 else None)
    say("[noise] thr = 2 × spread of A2 − A1: " + " · ".join(f"{w} {thr[w]:.3f} ms ({100 * thr[w] / base[w]:.2f} %)"
                                                              for w in act if nw[w])
        + f" · {sum(len(ws) for _, ws in again)} re-measures (|Δ| ≥ thr) → ~{sum(cost(ws) for _, ws in again) / 60:.1f} "
        + "min" + (f" · {len(skip)} patches past the budget, unconfirmed" if skip else ""))
    descs = {t[1]: t[2] for t in todo}
    for name, ws in again:
        triplet(name, descs[name], ws)
    unconf = {n for n, _ in skip}
    end = {w: same(meas(w, 1)[1], ref[w]) for w in act}
    say("[chk] the current state again at the end: " + " · ".join(f"{w} {'bitwise the same' if v else 'DIFFERENT'}"
                                                                   for w, v in end.items()))

    out, cnt = [], {k: 0 for k in CLASSES}
    for num, name, desc, ws in todo:
        r = res[name]
        delta = {w: statistics.mean(r[w]["d"]) for w in ws}
        rw = [w for w in ws if w in ROUNDW and r[w]["bits"] is None and rep_ok[w]]  # (same distribution: W6 by design)
        cls, note = classify({w: r[w]["d"] for w in ws if w not in rw}, thr, {w: r[w]["bits"] for w in ws})
        if name in unconf:
            note = (note + "; " if note else "") + "unconfirmed (budget)"
        elif cls == "neutral" and any(len(r[w]["d"]) > 1 for w in ws):
            note = "not confirmed by its re-measure"
        if not all(r[w]["a_ok"] for w in ws):
            note = (note + "; " if note else "") + "the current state's output changed after flipping back"
        if rw:
            note = (note + "; " if note else "") + "same distribution: W6 tokens not compared, its Δ not classed (these " \
                "seeds' rounds, tokens a round off → on " + ", ".join(f"{w} {r[w]['tok'][0]} → {r[w]['tok'][1]}"
                                                                     for w in rw) + "; conc_prof decides)"
        cnt[cls] += 1
        out.append((num, name, cur[name], cls, {w: delta.get(w) for w in WORK},
                    "/".join("same" if r[w]["bits"] else "n/a" if r[w]["bits"] is None else "DIFF" for w in ws), note, desc))
    for num, name, c, why, desc in listed:
        if why.startswith("not"):
            cnt["not exercised"] += 1
    say(f"[table] P · name · now · class · Δ ms on − off {' / '.join(act)} (% of base; W6: ms a token) · bits · note — "
        f"thr " + " ".join(f"{w} {thr[w]:.3f}" for w in act if nw[w]) + " ms")
    order = {k: i for i, k in enumerate(CLASSES)}
    for num, name, c, cls, dl, bits, note, desc in sorted(out, key=lambda x: (order[x[3]], x[0])):
        say(f"[table] P{num:03d} {name} · {'on' if c else 'off'} · {cls} · " + " / ".join(
            "—" if dl[w] is None else f"{dl[w]:+.3f} ({100 * dl[w] / base[w]:+.2f} %)" for w in act)
            + f" · {bits}" + (f" · {note}" if note else "") + (f" · {head(desc)[:90]}" if cls != "gain" else ""))
    for num, name, c, why, desc in listed:
        say(f"[listed] P{num:03d} {name} · {'on' if c else 'off'} · {why}")
    say("[count] " + " · ".join(f"{k} {v}" for k, v in cnt.items()) + f" · fixed {sum(1 for x in listed if x[3].startswith('fixed'))}")
    say(f"[done] wall {(time.time() - t_start) / 60:.1f} min (load + init {t_load / 60:.1f}, fills {t_fill / 60:.1f}) · "
        "no default written")
    if R0:
        os.makedirs(a.out, exist_ok=True)
        p = os.path.join(a.out, f"{a.label}.tsv")
        with open(p, "w") as f:
            f.write("num\tname\tnow\tclass\t" + "\t".join(f"d{w}_ms" for w in WORK) + "\t"
                    + "\t".join(f"base_{w}_ms" for w in WORK) + "\tbits\tnote\tdescription\n")
            for num, name, c, cls, dl, bits, note, desc in out:
                f.write(f"{num}\t{name}\t{int(c)}\t{cls}\t" + "\t".join("" if dl[w] is None else f"{dl[w]:.4f}"
                        for w in WORK) + "\t" + "\t".join(f"{base[w]:.4f}" if w in base else "" for w in WORK)
                        + f"\t{bits}\t{note}\t{desc}\n")
            for num, name, c, why, desc in listed:
                f.write(f"{num}\t{name}\t{int(c)}\t{why.split(':')[0]}\t" + "\t" * (2 * len(WORK)) + f"\t{why}\t{desc}\n")
        say(f"[done] {p}")
    E.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
