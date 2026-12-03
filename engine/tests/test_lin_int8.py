#!/usr/bin/env python3
"""test_lin_int8.py — the linear library's INT8 weight-only copy (kInt8Both / kInt8Only, kernels/linear/int8_copy.cuh) on
random weights, in any engine's tree (no checkpoint; built through tests/bind/tune.cpp like tools/tune.py).
  python3 engine/tests/test_lin_int8.py [--build] [--no-time]
  1. vs an fp64 product of the dequantized weights (quantized here by the format's rule: scale = fp16(amax / 127),
     q = clamp(rint(w / scale), ±127)) at M 64, fp32 out: |y − ref| ≤ 2^-20 · Σ|x·w|; bf16 out == bf16(fp32 out), bitwise
  2. rows alone (M 1) == the same rows of M 32 and M 64 calls, bitwise; an INT8-only Lin == the INT8 copy of a two-copy
     Lin (M 1 … 64) and its M 100 rows (64-row passes) == the same rows alone; a two-copy Lin at M 128 == a bf16 Lin;
     lin_forward_q8 (INT8 forced) at M 128 == the same rows alone
  3. ms per call (weights cold: copies rotated past L2) at M 1, 8, 32 vs the byte floor (weights + scales at 230 GB/s)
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
LM = ext.load("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
              log="/tmp/build-tune.log")
if a.build:
    print("[int8] built")
    sys.exit(0)

torch.manual_seed(0)
BF16, NONE, BOTH, ONLY = 0, 0, 3, 4
GBS = 230e9
# (name, n, k, fp32 out) — per rank under TP2
SHAPES = [("wq_du K4608→N3072", 3072, 4608, False), ("wo_ud K3072→N4608", 4608, 3072, False),
          ("unembed K4608→N100512", 100512, 4608, True)]


def weights(n, k):
    """bf16 [n, k] cpu: rows of different scale, a few groups all zero (scale 0) and a few with one outlier"""
    w = torch.randn(n, k) * torch.exp(torch.randn(n, 1) * 0.5) * 0.02
    w.view(n, k // 32, 32)[::97, ::5] = 0
    w.view(n, k // 32, 32)[1::89, 3::7, 5] *= 40
    return w.bfloat16()


def dequant(w):
    """the format's quantization (fp32 on the GPU) → fp64 [n, k] of q · scale"""
    n, k = w.shape
    wf = w.cuda().float().view(n, k // 32, 32)
    s = (wf.abs().amax(-1) / 127).half().float().unsqueeze(-1)
    q = torch.where(s > 0, torch.clamp(torch.round(wf / s), -127, 127), torch.zeros_like(wf))
    return (q.double() * s.double()).view(n, k)


def make(w, mode):
    return LM.make(BF16, w.view(torch.uint8), torch.empty(0, dtype=torch.uint8), w.shape[1], 0, mode)


def same(a, b):
    return torch.equal(a.view(torch.int16) if a.dtype == torch.bfloat16 else a.view(torch.int32),
                       b.view(torch.int16) if b.dtype == torch.bfloat16 else b.view(torch.int32))


ok = True
for name, n, k, f32 in SHAPES:
    w = weights(n, k)
    h = make(w, BOTH)
    x = (torch.randn(128, k, device="cuda")).bfloat16()
    # 1. accuracy
    wd = dequant(w)
    ref = x[:64].double() @ wd.T
    bound = x[:64].double().abs() @ wd.abs().T
    y32 = LM.run([h], x, 64, True)[0]
    rel = ((y32.double() - ref).abs() / bound.clamp_min(1e-300)).max().item()
    yb = LM.run([h], x, 64, False)[0]
    bf_ok = same(yb, y32.bfloat16())
    del wd, ref, bound
    # 2. batch invariance and routing
    yo = y32 if f32 else yb
    inv = all(same(LM.run([h], x[i:i + 1].contiguous(), 1, f32)[0][0], yo[i]) and
              same(LM.run([h], x, 32, f32)[0][i], yo[i]) for i in (0, 7, 31))
    extra = ""
    if not f32:  # INT8-only == the two-copy Lin's INT8 copy; M 100 in 64-row passes; M 128 of a two-copy Lin = bf16 copy
        ho, hb = make(w, ONLY), make(w, NONE)
        y100 = LM.run([ho], x, 100, False)[0]
        only_ok = same(LM.run([ho], x, 64, False)[0], yb) and \
            all(same(LM.run([ho], x[i:i + 1].contiguous(), 1, False)[0][0], y100[i]) for i in (0, 70, 99))
        pf_ok = same(LM.run([h], x, 128, False)[0], LM.run([hb], x, 128, False)[0])
        yq = LM.run_q8(h, x, 128, False)  # INT8 forced at M 128 (verify step) == rows alone
        q8_ok = all(same(LM.run([h], x[i:i + 1].contiguous(), 1, False)[0][0], yq[i]) for i in (0, 70, 127))
        extra = f" · int8-only {'ok' if only_ok else 'FAIL'} · M128=bf16 {'ok' if pf_ok else 'FAIL'}" \
                f" · q8 M128==M1 {'ok' if q8_ok else 'FAIL'}"
        ok &= only_ok and pf_ok and q8_ok
    good = rel <= 2 ** -20 and bf_ok and inv
    ok &= good
    print(f"[int8] {name}: max |y−ref|/Σ|xw| {rel:.2e} · bf16 out {'ok' if bf_ok else 'FAIL'} · "
          f"M1==M32==M64 {'ok' if inv else 'FAIL'}{extra}", flush=True)
    # 3. ms vs floor
    if not a.no_time:
        wb = n * k + n * (k // 32) * 2
        copies = max(1, -(-64 * 2 ** 20 // wb))  # > L2
        hs = [h] + [make(w, ONLY) for _ in range(copies - 1)]
        out = []
        for M in (1, 8, 32):
            ms = LM.bench([[c] for c in hs], x, M, f32, 200 if wb < 2 ** 27 else 20)
            fl = (wb + M * k * 2 + M * n * (4 if f32 else 2)) / GBS * 1e3
            out.append(f"M{M} {ms * 1e3:.1f} µs ({ms / fl:.2f}× floor {fl * 1e3:.1f})")
        print(f"[int8]   {' · '.join(out)}", flush=True)
print("[int8] PASS" if ok else "[int8] FAIL")
sys.exit(0 if ok else 1)
