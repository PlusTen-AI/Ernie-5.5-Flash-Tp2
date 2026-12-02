#!/usr/bin/env python3
"""test_gemmlib.py — the format GEMM library (src/kernels/gemm, gemm.h; built for the test by tests/bind/gemmlib_inst.cu
with every format) on random weights, in any engine's tree (no checkpoint).
  python3 engine/tests/test_gemmlib.py [--fmt fp8b,a8,e8] [--no-time] [--only name,…]
Formats: fp8b (FP8 block, fp32 scales), a8 (MXFP8 W8A8), e8 (FP8 block, power-of-two scales: kGemmFp8e8). Per shape:
  1. vs torch (fp32, TF32 off) of the dequantized operands — the call's own quantized activation (gemm_act_quant's
     bytes; the dec kind at M ≤ 8 quantizes in the CTA, the same bytes by contract): |y − ref| ≤ ulp_bf16(ref) + 2^-20 ·
     Σ|x·w| at M 1 (decode), 100 (mid), 1024 (prefill)
  2. dec kind: rows alone (M 1) == the same rows of M 16 / M 100 calls; prefill kind: M 1024 == rows [0, 300) +
     [300, 1024) as two calls; dec == prefill where the format's rule is one for both kinds (e8) or the split is 1 —
     all bitwise
  3. kEpiGluQ == gemm_act_quant(kEpiGlu's rows), bitwise: dec M 6 / 100 (the quantization in the kernel and after it),
     prefill M 1024 (fp8b, a8; e8 runs gate_up without the glu epilogue)
  4. ms per call (--no-time: none) at decode M 1, mid M 64 (weights cold), prefill M 4096"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fmt", default="fp8b,a8,e8")
ap.add_argument("--only", default="", help="comma list of shape names")
ap.add_argument("--no-time", action="store_true")
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
FB, A8, E8 = 2, 3, 4
FMTS = {"fp8b": FB, "a8": A8, "e8": E8}
DEC, PF = 0, 1
BF16, F32, ADD, GLU, GLUQ = 0, 1, 2, 3, 4
E4 = torch.float8_e4m3fn

m = ext.load("gemmlib", ["tests/bind/gemmlib_inst.cu", "src/core/weights.cc"])
m.set_model(10.0, True, True, True, True)

# (name, weights of one call as [rows a part …], k, epilogue)
SHAPES = [
    ("q_a+kv_a", [[1536, 512]], 4096, BF16),
    ("o", [[4096]], 8192, BF16),
    ("q_b", [[8192]], 1536, F32),
    ("q+k+v", [[1024], [1024], [1024]], 2048, BF16),
    ("gate_up", [[4096]], 4096, GLUQ),
]


def exp2i(e):
    return torch.exp2(e.float() - 127)


def make_w(fmt, parts, k, glu):
    """random weights quantized the format's way → (handle, glu-less twin handle or None, dequantized fp32 [n, k])"""
    n = sum(parts)
    w = torch.randn(n, k, device="cuda") * 0.02
    if fmt == A8:
        g = w.view(n, k // 32, 32)
        sb = (torch.ceil(torch.log2(g.abs().amax(-1).clamp(min=2.0 ** -100) / 448)) + 127).clamp(0, 254)
        q = (g / exp2i(sb)[..., None]).clamp(-448, 448).to(E4)
        wd = (q.float() * exp2i(sb)[..., None]).view(n, k)
        qb, sc = q.view(n, k).view(torch.uint8).cpu(), [sb.to(torch.uint8).cpu()]
    else:
        qs, sc, wds = [], [], []
        r0 = 0
        for p in parts:
            g = w[r0:r0 + p].view(p // 128, 128, k // 128, 128)
            amax = g.abs().amax((1, 3)).clamp(min=2.0 ** -100)
            s = amax / 448 if fmt == FB else torch.exp2(torch.ceil(torch.log2(amax / 448)))
            q = (g / s[:, None, :, None]).clamp(-448, 448).to(E4)
            wds.append((q.float() * s[:, None, :, None]).view(p, k))
            qs.append(q.view(p, k))
            sc.append(s.float().cpu())
            r0 += p
        qb, wd = torch.cat(qs).view(torch.uint8).cpu(), torch.cat(wds)
    h = m.make(fmt, qb, sc, parts, glu, 0)
    hp = m.make(fmt, qb, sc, parts, 0, 0) if glu else None
    return h, hp, wd


def x_dq(fmt, q, qs):
    xd = q.view(E4).float()
    if fmt == FB:
        return xd * qs.repeat_interleave(128, 1)
    if fmt == A8:
        return xd * exp2i(qs).repeat_interleave(32, 1)
    return xd * exp2i(qs & 0xFF).repeat_interleave(128, 1)


def err(y, ref, A, f32):
    """max |y − ref| / (ulp_bf16(ref) + 2^-20 · Σ|x·w|) (fp32 outputs: / 2^-20 · Σ|x·w|) — pass ≤ 1"""
    tol = A * 2.0 ** -20
    if not f32:
        tol = tol + 2.0 ** (torch.floor(torch.log2(ref.abs().clamp(min=2.0 ** -126))) - 7)
    return ((y.float() - ref).abs() / tol).max().item()


def eq(u, v):
    return all(torch.equal(p.view(torch.uint8) if p.dtype != torch.uint8 else p,
                           r.view(torch.uint8) if r.dtype != torch.uint8 else r) for p, r in zip(u, v))


fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


only = set(a.only.split(",")) - {""}
for fname in a.fmt.split(","):
    fmt = FMTS[fname]
    for name, wparts, k, epi in SHAPES:
        if only and name not in only:
            continue
        if fmt == E8 and epi in (GLU, GLUQ):  # (e8b: no SwiGLU epilogue — its gated ops are GemmPro / kEpiActQ)
            epi = BF16
        glu = 1 if epi in (GLU, GLUQ) else 0
        Ws = [make_w(fmt, p, k, glu) for p in wparts]
        hs, hp = [w[0] for w in Ws], [w[1] for w in Ws]
        epis = [epi] * len(hs)
        plain = [BF16 if epi in (GLU, GLUQ) else epi] * len(hs)
        hplain = hp if glu else hs
        print(f"{fname} {name}: k {k}, split {[m.info(h)[4] for h in hs]}")
        x = (torch.randn(4096, k, device="cuda")).bfloat16()
        # 1. vs torch
        worst = 0.0
        for kind, M in ((DEC, 1), (DEC, 100), (PF, 1024)):
            q, qs = m.act_quant(x[:M].contiguous(), fmt)
            xd = x_dq(fmt, q, qs)
            ys = m.run(kind, hplain, plain, x[:M].contiguous(), M)
            for y, (_, _, wd) in zip(ys, Ws):
                worst = max(worst, err(y, xd @ wd.T, xd.abs() @ wd.abs().T, epi == F32))
        check(worst <= 1, f"vs torch at M 1 / 100 / 1024: {worst:.3f} of the bound")
        # 2. bits
        y1 = m.run(DEC, hplain, plain, x[:1].contiguous(), 1)
        y16 = m.run(DEC, hplain, plain, x[:16].contiguous(), 16)
        y100 = m.run(DEC, hplain, plain, x[:100].contiguous(), 100)
        check(eq([u[:1] for u in y100], y1) and eq([u[:16] for u in y100], y16), "dec: rows alone == M 16 == M 100")
        yp = m.run(PF, hplain, plain, x[:1024].contiguous(), 1024)
        ya = m.run(PF, hplain, plain, x[:300].contiguous(), 300)
        yb = m.run(PF, hplain, plain, x[300:1024].contiguous(), 724)
        check(eq(yp, [torch.cat([u, v]) for u, v in zip(ya, yb)]), "prefill: M 1024 == [0, 300) + [300, 1024)")
        if fmt == E8 or all(m.info(h)[4] == 1 for h in hs):
            check(eq([u[:100] for u in yp], y100), "dec M 100 == prefill rows [0, 100)")
        # 3. kEpiGluQ
        if epi == GLUQ:
            for kind, M, gq in ((DEC, 6, True), (DEC, 100, True), (DEC, 100, False), (PF, 1024, True)):
                m.set_model(10.0, gq, True, True, True)
                g = m.run(kind, hs, [GLU], x[:M].contiguous(), M)[0]
                qq = m.run(kind, hs, [GLUQ], x[:M].contiguous(), M)
                check(eq(qq, m.act_quant(g.contiguous(), fmt)), f"{'dec' if kind == DEC else 'prefill'} M {M}"
                      f"{'' if gq else ' (gluq_dec off)'}: kEpiGluQ == act_quant(kEpiGlu)")
            m.set_model(10.0, True, True, True, True)
        # 4. ms
        if not a.no_time:
            t = [f"{lab} {m.bench(kind, hs, epis, x[:M].contiguous(), M, it, cold):.4f}"
                 for lab, kind, M, it, cold in (("dec M 1", DEC, 1, 50, True), ("mid M 64", DEC, 64, 50, True),
                                                ("prefill M 4096", PF, 4096, 10, False))]
            print(f"  ms: {' · '.join(t)} ({m.path(DEC, hs[0], 1, epi)}; {m.path(PF, hs[0], 4096, epi)})")
        for h in hs + [p for p in hp if p is not None]:
            m.release(h)
print("all passed" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails))
sys.exit(1 if fails else 0)
