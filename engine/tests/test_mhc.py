#!/usr/bin/env python3
"""test_mhc.py — the mHC library (engine/src/kernels/mhc/mhc_lib.cuh) under this engine's policy (kernels/mhc/mhc.h
MhcPolicy) on synthetic mixers (fn in the policy's type) and random inputs — no checkpoint.
  python3 engine/tests/test_mhc.py [--time]
1. the official op in torch (fp32, no TF32; the policy's factor, ε and fn type) vs the base at M = 5: pre on a stored
   R (mode 0), post + pre on the unrounded r (1), layer-0 pre (2: hc_expand + the full fn), post + pre on bf16 R' (3);
   R' ≤ 1 ulp, post / comb rel 1e-4, inp ≤ 2 ulp where |Δ| > 2^-8 (inp has unit RMS: a dim whose collapse cancels
   carries torch's other summation order in more ulps), < 2 % of the elements differing
2. every schedule vs the base, bitwise (R', post, comb, inp; workspace poisoned with NaN first), modes 0–3:
   chunk_rows rb 128 at M = 1 / 6 / 40 / 130 (R 1 / 2 / 4, passes, 2 row blocks), with k_chunk's early launch, rows a
   warp chain forced to 8, rb 16 (rows not early) at M = 40; pf NB 1 / 2 and pf2 NB 2 / NB 4 + discard at M = 300;
   row ranges of the same buffers (absolute workspace rows / tickets): chunk_rows 37 + 54 rows, pf2 100 + 200 rows
--time: µs per call (mixers in turn, more fn than L2, back to back, median of 9): post + pre chunk_rows rb 128 at
   M = 1 / 6 / 24 / 64, pf NB 2 and pf2 NB 4 + discard at M = 4096"""
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--time", action="store_true")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
m = ext.load("mhclib", ["tests/bind/mhclib_k.cu"], log="/tmp/mhclib-build.log")
m.reserve(4096)
fn_f32, factor, f_eps, hc_eps, norm_eps, post_mult, iters, col, from_r = m.policy()
fn_f32, from_r, iters = bool(fn_f32), bool(from_r), int(iters)
print(f"[policy] fn {'fp32' if fn_f32 else 'bf16'} · factor {('rsqrt(y/D + ε)', '1/(√(y/D) + ε)')[int(factor)]} ε {f_eps:g} · "
      f"hc ε {hc_eps:g} · norm ε {norm_eps:g} · post ×{post_mult:g} · sinkhorn {iters} · col {('mul0', 'fma01')[int(col)]} · "
      f"layer-0 e {'from R' if from_r else 'from in'}")
H, S, D = 4096, 4, 16384
dev = "cuda"
fails = []


def check(ok, what):
    print(f"[mhc] {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def mixer(seed, broadcast=False):
    g = torch.Generator().manual_seed(seed)
    fn = torch.randn(24, D, generator=g) / 64
    if not fn_f32:
        fn = fn.bfloat16().float()
    base = torch.randn(24, generator=g) / 5
    scale = torch.randn(3, generator=g) / 3
    nw = (1.0 + 0.2 * torch.randn(H, generator=g)).bfloat16()
    h = m.upload(fn, base, scale, nw, broadcast)
    return h, dict(fn=fn.to(dev), base=base.to(dev), scale=scale.to(dev), nw=nw.to(dev))


def inputs(M, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    col_ = torch.exp(torch.randn(H, device=dev, generator=g) * 0.5)
    R = (torch.randn(M, S, H, device=dev, generator=g) * col_ / 3).bfloat16().reshape(M, D)
    out = (torch.randn(M, H, device=dev, generator=g) / 4).bfloat16()
    post = torch.sigmoid(torch.randn(M, S, device=dev, generator=g)) * 2
    c = torch.softmax(torch.randn(M, S, S, device=dev, generator=g), -1) + hc_eps
    for _ in range(iters):
        c = c / (c.sum(-2, keepdim=True) + hc_eps)
        c = c / (c.sum(-1, keepdim=True) + hc_eps)
    return out, R, post.float().contiguous(), c.reshape(M, 16).float().contiguous()


def args_for(mode, out, R):
    """(in, R) as the mode reads them: layer 0 with the policy's e source (R = [e, e, e, e] given, or e in `in`)"""
    if mode == 2 and from_r:
        return out, out[:, None, :].expand(-1, S, -1).reshape(-1, D).contiguous()
    return out, R


# ---- the official op in torch (fp32) ---------------------------------------------------------------------------------
def ref_factor(x):
    ss = x.square().sum(-1, keepdim=True) / x.shape[-1]
    return torch.rsqrt(ss + f_eps) if int(factor) == 0 else 1.0 / (torch.sqrt(ss) + f_eps)


def ref_coeffs(mixes, P):
    sc, b = P["scale"], P["base"]
    pre = torch.sigmoid(mixes[:, :4] * sc[0] + b[:4]) + hc_eps
    post = torch.sigmoid(mixes[:, 4:8] * sc[1] + b[4:8]) * post_mult
    comb = torch.softmax(mixes[:, 8:].view(-1, 4, 4) * sc[2] + b[8:].view(1, 4, 4), dim=-1) + hc_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, comb.reshape(-1, 16)


def ref(mode, P, out, R, post, comb):  # → R', post, comb, inp
    M = R.shape[0]
    if mode in (1, 3):
        r = torch.einsum("tij,tih->tjh", comb.view(M, 4, 4), R.view(M, 4, H).float()) + post[:, :, None] * out.float()[:, None, :]
        Rs = r.bfloat16()
        x = (Rs.float() if mode == 3 else r).reshape(M, D)
    elif mode == 2:  # hc_expand (R = [e, e, e, e]), then the ordinary pre with the full fn
        Rs = out[:, None, :].expand(M, 4, H)
        x = Rs.float().reshape(M, D)
    else:
        Rs = R.view(M, 4, H)
        x = Rs.float().reshape(M, D)
    mixes = (x @ P["fn"].t()) * ref_factor(x)
    pre, po, co = ref_coeffs(mixes, P)
    ol = (pre[:, :, None] * Rs.float()).sum(1)
    rs = torch.rsqrt(ol.square().sum(-1, keepdim=True) / H + norm_eps)
    return Rs.reshape(M, D), po, co, (ol.bfloat16().float() * rs * P["nw"].float()).bfloat16()


def ulp_diff(x, y, tiny=0.0):  # bf16 → max |Δ| in bf16 ulps (same-sign ordering) over elements whose |Δ| > tiny,
    xi, yi = x.view(torch.int16).int(), y.view(torch.int16).int()  # fraction of differing elements
    xi = torch.where(xi < 0, -32768 - xi, xi)
    yi = torch.where(yi < 0, -32768 - yi, yi)
    d = (xi - yi).abs()
    big = (x.float() - y.float()).abs() > tiny
    return int((d * big).max()), float((d > 0).float().mean())


def rel(x, y):
    return float(((x - y).abs() / y.abs().clamp_min(1e-30)).max())


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32),
                                              y.view(torch.int16 if y.dtype == torch.bfloat16 else torch.int32))


def run(s, mode, arg, flags, h, out, R, post, comb, ranges=None):
    i, r = args_for(mode, out, R)
    return m.run(s, mode, arg, flags, h, i, r, post, comb, ranges or [0, R.shape[0]])


mixers = [mixer(s) for s in range(2)]
h0, P0 = mixer(100, broadcast=True)
HM = {0: mixers[1], 1: mixers[0], 2: (h0, P0), 3: mixers[0]}
NAME = {0: "pre on a stored R", 1: "post + pre (x = r)", 2: "layer-0 pre", 3: "post + pre (x = bf16 R')"}

# ---- 1. official op vs the base (M = 5) ------------------------------------------------------------------------------
out, R, post, comb = inputs(5, 1)
for mode in (1, 3, 2, 0):
    h, P = HM[mode]
    got = run(0, mode, 0, 0, h, out, R, post, comb)
    exp = ref(mode, P, out, R, post, comb)
    du_r, fr_r = ulp_diff(got[0], exp[0])
    du_i, fr_i = ulp_diff(got[3], exp[3], 2**-8)  # inp: unit RMS; a cancelling dim (|ol| ≪ its terms) may differ by more ulps
    rp, rc = rel(got[1], exp[1]), rel(got[2], exp[2])
    print(f"[mhc] {NAME[mode]}: R' ≤{du_r} ulp ({fr_r:.1e} differ) · post rel {rp:.1e} · comb rel {rc:.1e} · "
          f"inp ≤{du_i} ulp where |Δ| > 2^-8 ({fr_i:.1e} differ)")
    check(du_r <= 1 and fr_r < 1e-3 and rp < 1e-4 and rc < 1e-4 and du_i <= 2 and fr_i < 2e-2, f"torch op: {NAME[mode]}")

# ---- 2. every schedule vs the base, bitwise --------------------------------------------------------------------------
CASES = [  # (name, sched, arg, flags, M, rows force, ranges)
    ("chunk_rows rb 128", 1, 128, 1, 1, 0, None),
    ("chunk_rows rb 128", 1, 128, 1, 6, 0, None),
    ("chunk_rows rb 128", 1, 128, 1, 40, 0, None),
    ("chunk_rows rb 128", 1, 128, 1, 130, 0, None),
    ("chunk_rows rb 128 + early chunk", 1, 128, 3, 6, 0, None),
    ("chunk_rows rb 128, R 8", 1, 128, 1, 24, 8, None),
    ("chunk_rows rb 16, rows not early", 1, 16, 0, 40, 0, None),
    ("chunk_rows rb 128, rows 0+37, 37+54", 1, 128, 1, 91, 0, [0, 37, 37, 54]),
    ("pf NB 1", 2, 1, 0, 300, 0, None),
    ("pf NB 2", 2, 2, 0, 300, 0, None),
    ("pf2 NB 2", 3, 2, 0, 300, 0, None),
    ("pf2 NB 4 + discard", 3, 4, 1, 300, 0, None),
    ("pf2 NB 4 + discard, rows 0+100, 100+200", 3, 4, 1, 300, 0, [0, 100, 100, 200]),
]
data = {M: inputs(M, 2 + M) for M in sorted({c[4] for c in CASES})}
for mode in (0, 1, 2, 3):
    h, _ = HM[mode]
    bases = {M: run(0, mode, 0, 0, h, *data[M]) for M in data}
    for name, s, arg, flags, M, rf, ranges in CASES:
        m.rows_force(rf)
        m.poison()
        got = run(s, mode, arg, flags, h, *data[M], ranges=ranges)
        m.rows_force(0)
        ok = all(same(x, y) for x, y in zip(got, bases[M])) and all(bool(torch.isfinite(t.float()).all()) for t in got)
        check(ok, f"mode {mode} {name} M {M} == base")

# ---- µs per call ---------------------------------------------------------------------------------------------------------
if a.time:
    _, l2 = m.device()
    FN = 24 * D * (4 if fn_f32 else 2)
    nmix = max(4, -(-2 * l2 // FN))  # fn of the rotation ≥ 2 × L2 (cold), as one layer after another in a step
    hs = [mixer(1000 + i)[0] for i in range(nmix)]
    print(f"[time] post + pre, {nmix} mixers in turn (fn {nmix * FN / 2**20:.1f} MB), back to back, median of 9")
    for M in (1, 6, 24, 64):
        us = statistics.median(m.bench(1, 1, 128, 1, hs, *inputs(M, 4), 9))
        print(f"[time] chunk_rows rb 128 M {M:3d}: {us:7.2f} µs")
    M = 4096
    for name, s, arg, flags, mode in (("pf NB 2", 2, 2, 0, 1), ("pf2 NB 4 + discard", 3, 4, 1, 3)):
        us = statistics.median(m.bench(s, mode, arg, flags, hs[:4], *inputs(M, 4), 9))
        print(f"[time] {name} mode {mode} M {M}: {us:9.2f} µs")

print(f"[mhc] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
