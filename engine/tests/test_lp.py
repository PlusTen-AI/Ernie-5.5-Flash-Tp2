#!/usr/bin/env python3
"""test_lp.py — prompt log-probabilities (src/kernels/lp, lp.h; the optional iface call prompt_lp, docs/iface.md §1.2).
  python3 engine/tests/test_lp.py     (one GPU, no weights, any engine's tree: tests/bind/lp.cpp + src/kernels/lp/lp.cu)
The pass a rank runs (lp_tiles: the head in tiles of 128 rows, each reduced to records) and the host merge, on random
logits fp32 [300, V] with ties, a −inf column and peaked rows; the head a stand-in that hands out one part's columns —
the vocabulary cut in 1, 2 and 4 parts (what one engine, a pair's ranks and a ring's ranks hold), each part's records
placed as the engine's row gather places them; targets in every part and none (−1), top 0 / 1 / 5 / 20; against
torch.log_softmax in double of the same rows:
  the target's log-probability and each top token's within 4e-6 (fp32 x − max and expf a term, summed in double); the
  top ids = torch's stable descending sort (ties to the lower id); rank = the target's place when it is in the top
  list, else 0; the same call twice bitwise; the splits against one part: ids and ranks equal, values within the same
  4e-6 (a part's terms are expf(x − the part's own maximum) in fp32, so another split's terms differ at fp32 level —
  not only in the order they are added: measured 1.7e-8, the size of each split's own distance from torch).
Not covered here: a model's own head call (its hook) and the row gather — a served check of the engine.
Exit 0 = all passed."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

BAD = []


def check(ok, msg):
    print(f"[lp] {'ok  ' if ok else 'FAIL'} · {msg}", flush=True)
    if not ok:
        BAD.append(msg)


def ref_rows(lg, tgt, top):
    """torch: (the targets' log-probabilities, the top ids, their log-probabilities, the targets' ranks) of fp32 rows"""
    lp = torch.log_softmax(lg.double(), -1)
    order = torch.sort(lg, dim=-1, descending=True, stable=True).indices
    t = torch.tensor(tgt, device=lg.device)
    tl = lp.gather(1, t.clamp(min=0)[:, None])[:, 0]
    rank = (order == t[:, None]).float().argmax(-1) + 1
    ids = order[:, :max(top, 1)]
    return tl.tolist(), ids.tolist(), lp.gather(1, ids).tolist(), rank.tolist()


def compare(name, got, lg, tgt, top, tol):
    lp, rank, ids, lps = got
    n = len(tgt)
    rl, rids, rlps, rrank = ref_rows(lg, tgt, top)
    e_t = max((abs(lp[i] - rl[i]) for i in range(n) if tgt[i] >= 0), default=0.0)
    nan_ok = all(lp[i] != lp[i] for i in range(n) if tgt[i] < 0)
    K = max(top, 1)
    ids_ok = all(ids[i * top:(i + 1) * top] == rids[i][:top] for i in range(n))
    e_k = max((abs(lps[i * top + k] - rlps[i][k]) for i in range(n) for k in range(top)), default=0.0)
    rk_ok = all(rank[i] == (rrank[i] if tgt[i] >= 0 and rrank[i] <= K else 0) for i in range(n))
    check(e_t <= tol and e_k <= tol and ids_ok and rk_ok and nan_ok,
          f"{name}: {n} rows · top {top} · target |Δ| {e_t:.2e} · top |Δ| {e_k:.2e} (≤ {tol:.0e}) · ids "
          f"{'equal' if ids_ok else 'DIFFER'} · ranks {'equal' if rk_ok else 'DIFFER'}"
          + ("" if nan_ok else " · a row without a target has a value"))


def unit():
    m = ext.load("lp", ["src/kernels/lp/lp.cu"])
    g = torch.Generator(device="cuda").manual_seed(20261212)
    n, V = 300, 154880  # (GLM's vocabulary: divisible by 4; 300 rows: more than two head tiles)
    lg = torch.randn(n, V, device="cuda", generator=g) * 4.0
    lg[:, 77440] = lg[:, 5]                      # a tie across the parts' cut (every row)
    lg[7, :64] = lg[7, 100]                      # a run of ties inside a part
    lg[9, 1000] = float("-inf")                  # a masked token
    lg[11, 40000] = 60.0                         # a peaked row
    lg[12, V - 1] = 55.0                         # the top token in the last part's last column
    tgt = torch.randint(0, V, (n,), device="cuda", generator=g).tolist()
    tgt[3], tgt[7], tgt[9], tgt[11], tgt[12], tgt[20] = -1, 100, 1000, 40000, V - 1, 77440
    for i in range(30, 60):                      # targets that are the row's top tokens (ranks 1 … 3)
        tgt[i] = int(torch.topk(lg[i], 3).indices[i % 3])
    base = {}
    for top in (0, 1, 5, m.TOP):
        for world in (1, 2, 4):
            got = m.lp_parts(lg, world, tgt, top)
            # (row 9's target is −inf: the reference's value is −inf too — compared apart)
            lp = list(got[0])
            check(lp[9] == float("-inf"), f"split {world} top {top}: a −inf target gives −inf ({lp[9]})")
            t2 = list(tgt)
            t2[9] = -1
            g2 = (lp[:9] + [float("nan")] + lp[10:], list(got[1]), got[2], got[3])
            g2[1][9] = 0
            compare(f"split {world}", g2, lg, t2, top, 4e-6)
            again = m.lp_parts(lg, world, tgt, top)
            same = all(x == y or (x != x and y != y) for u, v in zip(got, again) for x, y in zip(u, v))
            check(same, f"split {world} top {top}: the same call twice is bitwise the same")
            if world == 1:
                base[top] = got
            else:
                b = base[top]
                d = max(abs(x - y) for u, v in ((got[0], b[0]), (got[3], b[3])) for x, y in zip(u, v) if x == x and y == y
                        and abs(x) != float("inf"))
                check(got[1] == b[1] and got[2] == b[2] and d <= 4e-6,
                      f"split {world} top {top} against one part: ids and ranks "
                      f"{'equal' if got[1] == b[1] and got[2] == b[2] else 'DIFFER'}, values |Δ| {d:.1e} (≤ 4e-06)")


unit()
print(f"[lp] {'OK' if not BAD else 'FAILED: ' + '; '.join(BAD[:3])}", flush=True)
sys.exit(1 if BAD else 0)
