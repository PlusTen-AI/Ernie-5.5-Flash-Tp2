#!/usr/bin/env python3
"""test_strict.py — core/spec's rounds (Spec::first / round with a stand-in target), P807 strict_think and P019
sparse_logits at world 4 on one GPU, synthetic logits (no weights; the vocabulary, the world and the special ids — 8 / 9
as Ergo's <ctrl1> / <ctrl2> — are the test's own, so any engine's export builds and runs it; tools/common_check.sh runs
it when core/spec.*, core/strict.h or kernels/sample change; the host half of P807 is tests/test_strict.cpp):
  python3 engine/tests/test_strict.py [--build] [--no-time]
  1. strict_rows: masked rows == a torch reference (−inf at Ergo's special ids, close too in mode 2), rows of mode 0
     bitwise untouched; the four vocabulary quarters (off, Vb) one by one == the full rows
  2. strict_chain (the drafter's chain, each rank's quarter of the base rows): per step == the reference (a sequence
     open until its input — the anchor, then each draft — is close)
  3. core/spec with a stand-in target: a round of 4 sequences × 9 rows (open / a draft close inside the step / a prompt
     not ending with <ctrl1> / last = close) — the verified rows after the round == the reference mask of vLLM's rule,
     the emitted tokens (greedy, T 1, T 1 top_p 0.99) == the same round with the hook off on the reference-masked
     logits, the states after == the kept rows' modes; hook off: rows untouched, greedy tokens == argmax matching;
     Spec::first: the first token after <ctrl1> never <ctrl2> (mode 2), an open block later may close (mode 1)
  3b. P811 spec_gumbel: coupled rounds (Spec::gumbel) emit the rows' direct Gumbel draws whatever the drafts; first()
     == the direct draw
  4. P019 at world 4 (and 2): sample_cands per quarter (ninf_ok: masked rows stay sparse) → sample_rows_sparse /
     spec_accept_sparse == sample_rows / spec_accept on the full rows, bitwise (tokens, probabilities, n_acc, next;
     P016 on and off); without ninf_ok a masked row is flagged dense
  5. µs (graphs of 20 calls, best of 9): sample_cands of one rank's quarter [R, 65536], the sparse draw / accept on 4
     records vs the dense ones on [R, 262144], strict_rows — R 1 / 8 / 32
--build: compile only."""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--no-time", action="store_true")
a = ap.parse_args()
SRC = ["src/core/spec.cc", "src/core/step.cc", "src/core/stage.cc", "src/kernels/sample/sample.cu",
       "src/kernels/sample/penalty.cu", "src/kernels/misc/misc.cu", "src/model/patches.cc"]
LM = ext.load("strict", SRC, log="/tmp/build-strict.log", ldflags=["-lcuda"])
if a.build:
    print("[strict] built")
    sys.exit(0)

dev = torch.device("cuda")
V, W4 = 262144, 4
OPEN, CLOSE = 8, 9
SPECIAL = [0, 1, 2, 3] + list(range(7, 106)) + [247, 248]  # SentencePiece CONTROL + UNKNOWN (docs/model.md)
IDS = torch.tensor([i for i in SPECIAL if i != CLOSE], dtype=torch.int32, device=dev)
I32 = dict(dtype=torch.int32, device=dev)
bad = 0


def say(ok, what):
    global bad
    bad += not ok
    print(f"[strict] {'ok  ' if ok else 'FAIL'} {what}")


def same(x, y):  # bitwise
    return x.shape == y.shape and bool((x.contiguous().view(torch.int32) == y.contiguous().view(torch.int32)).all())


def mask_ref(x, mode):
    y = x.clone()
    for r, m in enumerate(mode.tolist()):
        if m:
            y[r, IDS.long()] = float("-inf")
        if m == 2:
            y[r, CLOSE] = float("-inf")
    return y


def gen(seed):
    return torch.Generator(device=dev).manual_seed(seed)


def logits(R, seed, scale=2.5):
    return torch.randn(R, V, generator=gen(seed), device=dev) * scale


# ---- 1. strict_rows ------------------------------------------------------------------------------------------------
x = logits(37, 1)
x[:, 248] += 40.0  # eos on top everywhere: the mask decides
mode = torch.randint(0, 3, (37,), generator=gen(2), device=dev, dtype=torch.int32)
ref = mask_ref(x, mode)
y = x.clone()
LM.strict_rows(y, 0, mode, IDS, CLOSE)
say(same(y, ref), f"strict_rows: 37 rows (modes {mode.bincount(minlength=3).tolist()}) == reference; mode-0 rows "
    f"untouched: {same(y[mode == 0], x[mode == 0])}")
z = x.clone()
Q = V // W4
for r in range(W4):
    part = z[:, r * Q:(r + 1) * Q].contiguous()
    LM.strict_rows(part, r * Q, mode, IDS, CLOSE)
    z[:, r * Q:(r + 1) * Q] = part
say(same(z, ref), "strict_rows on the four vocabulary quarters == full rows")

# ---- 2. strict_chain -----------------------------------------------------------------------------------------------
B, BLK = 4, 8
last = [100, 201, 300, CLOSE]
drafts = [[101, 102, 103, 104, 105, 106, 107, 108], [202, CLOSE, 3, 248, 1, 205, 206, 207],
          [301, 302, 303, 304, 305, 306, 307, 308], [401, 402, 403, 404, 405, 406, 407, 408]]
flag0 = [1, 1, 0, 1]  # the block open before the anchor (seq 2: the prompt did not end with <ctrl1>)
okc = True
for r in range(W4):
    off = r * Q
    base = torch.randn(B * BLK, Q, generator=gen(10 + r), device=dev)
    want = base.clone()
    flag = torch.tensor(flag0, **I32)
    f = list(flag0)
    for i in range(BLK):
        prev = [last[b] if i == 0 else drafts[b][i - 1] for b in range(B)]
        LM.strict_chain(base, BLK, i, off, torch.tensor(prev, **I32), flag, IDS, CLOSE)
        for b in range(B):
            f[b] = int(f[b] and prev[b] != CLOSE)
            if f[b]:
                loc = IDS.long()[(IDS >= off) & (IDS < off + Q)] - off
                want[b * BLK + i, loc] = float("-inf")
    okc &= same(base, want) and flag.tolist() == f
say(okc, "strict_chain: 4 ranks' quarters × 8 steps == reference (seq 1 closed by its draft 2, seq 3 by its anchor)")


# ---- 3. core/spec ---------------------------------------------------------------------------------------------------
def vllm_modes(pend, pre, last_t, dr):
    """vLLM's mask_strict_thinking for a verify step: closed by the prompt's end or a committed close; a draft close at
    local positions 1 … j closes row j"""
    closed = pend != OPEN or CLOSE in pre + [last_t]
    m, seen = [], False
    for j in range(len(dr) + 1):
        seen |= j > 0 and dr[j - 1] == CLOSE
        m.append(0 if closed or seen else 1)
    return m


slots, pend, pre = [0, 1, 2, 3], [OPEN, OPEN, 50, OPEN], [[], [200], [], [300]]
M = sum(len(d) + 1 for d in drafts)
lg = logits(M, 20, 2.0)
row0 = [0]
for d in drafts:
    row0.append(row0[-1] + len(d) + 1)
for b in range(B):  # greedy drafts the target likes; specials on top in some rows (the mask decides acceptance)
    for j, d in enumerate(drafts[b]):
        lg[row0[b] + j, d] += 20.0
    lg[row0[b] + 2, 248] += 40.0
    lg[row0[b] + 5, 1] += 40.0
modes = sum((vllm_modes(pend[b], pre[b], last[b], drafts[b]) for b in range(B)), [])
mref = mask_ref(lg, torch.tensor(modes, **I32))
oks = True
for temp, tk, tp in ((0.0, 0, 1.0), (1.0, 0, 1.0), (1.0, 0, 0.99)):
    on = LM.spec_round(True, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), slots, pend, pre, last, drafts, lg, temp, tk,
                       tp, 7)
    off = LM.spec_round(False, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), slots, pend, pre, last, drafts, mref, temp,
                        tk, tp, 7)
    raw = LM.spec_round(False, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), slots, pend, pre, last, drafts, lg, temp,
                        tk, tp, 7)
    cnt = on[1].tolist()
    keep_modes = [modes[row0[b] + cnt[b] - 1] for b in range(B)]
    r = (same(on[2], mref), torch.equal(on[0], off[0]) and torch.equal(on[1], off[1]), on[3].tolist() == keep_modes,
         same(raw[2], lg))
    if temp == 0.0:  # hook off, greedy: accept while d_i == argmax of row i (raw rows)
        am, toks, k = lg.argmax(1).tolist(), [], 0
        for b in range(B):
            i = 0
            while i < len(drafts[b]) and drafts[b][i] == am[row0[b] + i]:
                i += 1
            toks += drafts[b][:i] + [am[row0[b] + i]]
        r += (raw[0].tolist() == toks,)
    oks &= all(r)
    print(f"[strict]      T {temp} top_p {tp}: masked rows {r[0]}, tokens on == off-on-masked {r[1]}, states "
          f"{r[2]} ({on[3].tolist()}), off untouched {r[3]}{', off greedy == argmax rule ' + str(r[4]) if temp == 0 else ''}"
          f" · emitted on {cnt} / off-raw {raw[1].tolist()}")
say(oks, "core/spec round: verify rows masked by their own prefix (vLLM's rule), hook off unchanged")
row = torch.randn(V, generator=gen(30), device=dev)
row[CLOSE] += 50.0
row[248] += 45.0
t2 = LM.spec_first(True, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), OPEN, [], row, 0.0, 3)
t1 = LM.spec_first(True, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), OPEN, [100], row, 0.0, 3)
t0 = LM.spec_first(False, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), OPEN, [], row, 0.0, 3)
m2 = mask_ref(row[None], torch.tensor([2], **I32))[0]
s2 = LM.spec_first(True, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), OPEN, [], row, 1.0, 3)
s2r = LM.spec_first(False, OPEN, CLOSE, torch.tensor(SPECIAL, **I32), OPEN, [], m2, 1.0, 3)
okf = (int(t2[0]) == int(m2.argmax()) and int(t2[0]) not in SPECIAL and same(t2[1], m2) and int(t1[0]) == CLOSE and
       int(t0[0]) == CLOSE and same(t0[1], row) and int(s2[0]) == int(s2r[0]))
say(okf, f"Spec::first: after <ctrl1> {int(t2[0])} (close masked), open later {int(t1[0])} (close allowed), hook off "
    f"{int(t0[0])}; T 1 {int(s2[0])} == hook off on the masked row {int(s2r[0])}")


# ---- 3b. P811 spec_gumbel: coupled rounds ---------------------------------------------------------------------------
# Spec::gumbel on: each sequence's verify rows drawn at their positions (ctr pos + 1 + j, seed q.seed) by
# sample_rows_gumbel, kept while the draw equals the draft — the emitted tokens == the direct draws (plain decoding)
# whatever the drafts; Spec::first == the direct draw at q.pos
okg = True
for cfg in (((1.0, 0, 1.0),) * 3, ((0.8, 0, 0.9),) * 3, ((1.0, 0, 1.0), (0.0, 0, 1.0), (1.3, 20, 1.0))):
    ks = [5, 3, 0]
    M3 = sum(k + 1 for k in ks)
    lg3 = logits(M3, 40, 1.5)
    temp_r, tk_r, tp_r, sd_r, ct_r, r0 = [], [], [], [], [], [0]
    for b, k in enumerate(ks):
        for j in range(k + 1):
            temp_r.append(cfg[b][0]), tk_r.append(cfg[b][1]), tp_r.append(cfg[b][2])
            sd_r.append(7 + b), ct_r.append(100 + 20 * b + 1 + j)
        r0.append(r0[-1] + k + 1)
    trunc = any(c[1] > 0 or c[2] < 1.0 for c in cfg)
    D = LM.gumbel_draw(lg3, torch.tensor(temp_r, device=dev), torch.tensor(tk_r, **I32), torch.tensor(tp_r, device=dev),
                       torch.tensor(sd_r, dtype=torch.int64, device=dev), torch.tensor(ct_r, dtype=torch.int64, device=dev),
                       trunc).tolist()
    dr3 = [[D[r0[0] + j] for j in range(3)] + [(D[r0[0] + 3] + 1) % V, D[r0[0] + 4]],
           [D[r0[1] + j] for j in range(3)], []]
    want = D[r0[0]:r0[0] + 3] + [D[r0[0] + 3]] + D[r0[1]:r0[1] + 3] + [D[r0[1] + 3]] + [D[r0[2]]]
    got = LM.spec_round_gumbel([11, 12, 13], dr3, lg3, [c[0] for c in cfg], [c[1] for c in cfg], [c[2] for c in cfg], 7)
    r = got[0].tolist() == want and got[1].tolist() == [4, 4, 1]
    okg &= r
    print(f"[strict]      P811 {cfg}: emitted {got[1].tolist()} == direct draws {r}")
row = torch.randn(V, generator=gen(31), device=dev)
f1 = LM.spec_first_gumbel(row, 1.0, 5, 77)
f0 = LM.gumbel_draw(row[None].contiguous(), torch.tensor([1.0], device=dev), torch.zeros(1, **I32),
                    torch.ones(1, device=dev), torch.tensor([5], dtype=torch.int64, device=dev),
                    torch.tensor([77], dtype=torch.int64, device=dev), False).tolist()[0]
okg &= f1 == f0
say(okg, f"P811 coupled rounds: emitted == the rows' direct Gumbel draws (T 1 / T 0.8 top_p 0.9 / mixed greedy + top_k); "
    f"Spec::first == the direct draw ({f1} / {f0})")


# ---- 4. P019 at world 4 / 2 ------------------------------------------------------------------------------------------
def recs(x, W, ninf_ok=True):
    Qw = V // W
    return torch.stack([LM.cands(x[:, q * Qw:(q + 1) * Qw].contiguous(), q * Qw, ninf_ok) for q in range(W)])


def params(R, temp, tk, tp, mp, seed):
    f = dict(dtype=torch.float32, device=dev)
    return (torch.full((R,), temp, **f), torch.full((R,), tk, **I32), torch.full((R,), tp, **f),
            torch.full((R,), mp, **f) if mp else None,
            torch.arange(R, dtype=torch.int64, device=dev) * 7919 + seed, torch.arange(R, dtype=torch.int64, device=dev) + 1000)


CONF = [(0.0, 0, 1.0, 0.0), (1.0, 20, 1.0, 0.0), (0.7, 64, 1.0, 0.05), (1.0, 0, 0.0, 0.0), (1.0, 50, 0.9, 0.0),
        (1.3, 8, 0.95, 0.1)]
oks, nrow = True, 0
for R in (1, 8, 32):
    x = logits(R, 40 + R)
    md = torch.zeros(R, **I32)
    md[::2] = 1  # every other row: a strict-masked row (−inf at the specials)
    x[:, 248] += 8.0
    x = mask_ref(x, md)
    for W in (4, 2):
        rc = recs(x, W)
        for c in CONF:
            for sd in (1, 2):
                temp, tk, tp, mp, seed, ctr = params(R, *c, sd)
                d = LM.sample(x, temp, tk, tp, mp, seed, ctr)
                s = LM.sample_sparse(rc, V, temp, tk, tp, mp, seed, ctr)
                ok = torch.equal(d[0], s[0]) and same(d[1], s[1])
                oks &= ok
                nrow += R
                if not ok:
                    print(f"[strict]      mismatch R {R} W {W} conf {c} seed {sd}: {d[0].tolist()} vs {s[0].tolist()}")
    if R == 8:  # without ninf_ok every masked row is flagged dense
        temp, tk, tp, mp, seed, ctr = params(R, 1.0, 20, 1.0, 0.0, 1)
        s = LM.sample_sparse(recs(x, 4, False), V, temp, tk, tp, mp, seed, ctr)
        d = LM.sample(x, temp, tk, tp, mp, seed, ctr)
        fl = s[0].tolist()
        oks &= all((fl[r] == -2) if md[r] else (fl[r] == int(d[0][r])) for r in range(R))
say(oks, f"P019 sample_rows_sparse world 4 and 2 == sample_rows on full rows: {nrow} draws (greedy, top_k 8 … 64, "
    f"top_p, min_p; half the rows strict-masked, ninf_ok), tokens and probabilities bitwise; masked rows without "
    f"ninf_ok flagged dense")

oka, ntr = True, 0
for Bq, K in ((1, 7), (4, 7), (4, 3)):
    P = Bq * (K + 1)
    for trial in range(4):
        p = logits(P, 100 + trial + 10 * Bq + K)
        q = p + torch.randn(P, V, generator=gen(200 + trial), device=dev) * 0.6
        md = torch.zeros(P, **I32)
        md[trial % 2::2] = 1
        p, q = mask_ref(p, md), mask_ref(q, md)
        ps = torch.arange(0, P + 1, K + 1, **I32)
        qs = torch.arange(0, Bq * K + 1, K, **I32)
        qrows = torch.cat([q[b * (K + 1):b * (K + 1) + K] for b in range(Bq)])
        for temp_v, tk_v, tp_v in ((0.0, 0, 1.0), (1.0, 32, 1.0), (0.8, 64, 0.95)):
            temp, tk, tp, mp, seed, ctr = params(qrows.shape[0], temp_v, tk_v, tp_v, 0.0, 5 + trial)
            dr = (LM.sample(qrows, temp, tk, tp, None, seed + 1, ctr)[0] if temp_v > 0 else qrows.argmax(1).int())
            if trial == 3:
                dr[::3] = p[ps[:-1].long()].argmax(1).int()[0]  # some drafts the target likes
            tB, kB, pB, _, sB, cB = params(Bq, temp_v, tk_v, tp_v, 0.0, 9 + trial)
            for bv in (True, False):
                LM.patch("block_verify", bv)
                d = LM.accept(p, ps, qrows, qs, dr, tB, kB, pB, None, None, sB, cB)
                s = LM.accept_sparse(recs(p, 4), ps, recs(qrows, 4), qs, dr, V, tB, kB, pB, None, None, sB, cB)
                s2 = LM.accept_sparse(recs(p, 2), ps, recs(qrows, 2), qs, dr, V, tB, kB, pB, None, None, sB, cB)
                ok = torch.equal(d[0], s[0]) and torch.equal(d[1], s[1]) and torch.equal(d[0], s2[0]) and \
                    torch.equal(d[1], s2[1])
                oka &= ok
                ntr += Bq
                if not ok:
                    print(f"[strict]      accept mismatch B {Bq} K {K} T {temp_v} bv {bv}: {d[0].tolist()} "
                          f"{d[1].tolist()} vs {s[0].tolist()} {s[1].tolist()} / {s2[0].tolist()} {s2[1].tolist()}")
LM.patch("block_verify", True)
say(oka, f"P019 spec_accept_sparse world 4 and 2 == spec_accept on full rows: {ntr} sequence-rounds (greedy, T 1 top_k "
    f"32, T 0.8 top_k 64 top_p 0.95; P016 on / off; strict-masked rows), n_acc and next bitwise")

# ---- 5. µs -----------------------------------------------------------------------------------------------------------
if not a.no_time:
    print("[strict] µs a call (graph of 20, best of 9) — one rank's work at TP4; the records' gather: 520 B a row a rank")
    for R in (1, 8, 32):
        x = logits(R, 300 + R)
        rc = recs(x, 4)
        tc = LM.t_cands(x[:, :Q].contiguous(), 0, True)
        g = params(R, 0.0, 0, 1.0, 0.0, 1)
        t = params(R, 1.0, 20, 1.0, 0.0, 1)
        ts_g = LM.t_sample_sparse(rc, V, g[0], g[1], g[2], g[4], g[5])
        ts_t = LM.t_sample_sparse(rc, V, t[0], t[1], t[2], t[4], t[5])
        td_g = LM.t_sample(x, g[0], g[1], g[2], g[4], g[5])
        td_t = LM.t_sample(x, t[0], t[1], t[2], t[4], t[5])
        tsr = LM.t_strict_rows(x.clone(), torch.ones(R, **I32), IDS, CLOSE)
        print(f"[strict]   R {R:2d}: sample_cands [R, 65536] {tc:7.1f} · draw greedy sparse(4) {ts_g:6.1f} / dense "
              f"{td_g:7.1f} · T 1 top_k 20 sparse(4) {ts_t:6.1f} / dense {td_t:7.1f} · strict_rows {tsr:5.1f}")
    for Bq, K in ((1, 7), (4, 7)):
        P = Bq * (K + 1)
        p = logits(P, 400 + Bq)
        q = p + torch.randn(P, V, generator=gen(401), device=dev) * 0.6
        ps = torch.arange(0, P + 1, K + 1, **I32)
        qs = torch.arange(0, Bq * K + 1, K, **I32)
        qrows = torch.cat([q[b * (K + 1):b * (K + 1) + K] for b in range(Bq)])
        dr = qrows.argmax(1).int()
        tB, kB, pB, _, sB, cB = params(Bq, 1.0, 20, 1.0, 0.0, 3)
        tdn = LM.t_accept(p, ps, qrows, qs, dr, tB, kB, pB, sB, cB)
        tsp = LM.t_accept_sparse(recs(p, 4), ps, recs(qrows, 4), qs, dr, V, tB, kB, pB, sB, cB)
        tcp = LM.t_cands(p[:, :Q].contiguous(), 0, True)
        print(f"[strict]   verify {Bq} × {K + 1} rows (T 1 top_k 20, P016): spec_accept dense {tdn:7.1f} · sparse(4) "
              f"{tsp:6.1f} + sample_cands of the target rows {tcp:6.1f}")

print(f"[strict] {'all passed' if not bad else f'FAILED: {bad}'}")
sys.exit(1 if bad else 0)
