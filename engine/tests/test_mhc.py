#!/usr/bin/env python3
"""test_mhc.py — the mHC library (engine/src/kernels/mhc/mhc_lib.cuh) under this engine's policy (kernels/mhc/mhc.h
MhcPolicy; binding tests/bind/mhclib) or, with --fam, under the fixed policies of each engine shape (tests/bind/mhcfam:
e55, g53, dsv41 — no model folder needed) — synthetic mixers (fn in the policy's type) and random inputs, no checkpoint.
  python3 engine/tests/test_mhc.py [--fam all|e55|g53|dsv41] [--time | --cpa]
H = the policy's hidden (4096; dsv41 5120). kPrePrev policies (dsv41): the collapse takes pre_in (the previous mixer's
pre; mode 2: the identity) and the mixer's pre goes to pre_out (DeepSeek-V4.1 model.py Block.forward 983–996).
1. the official op in torch (fp32, no TF32; the policy's factor, ε and fn type) vs the base at M = 5: pre on a stored
   R (mode 0), post + pre on the unrounded r (1), layer-0 pre (2: hc_expand + the full fn), post + pre on bf16 R' (3);
   R' ≤ 1 ulp where |Δ| > 2^-20 · Σ|terms| (modes 1 / 3: hc_post's r is a 5-term fp32 sum — the kernel's FMA chain
   and torch's products + sum round ≤ 16 times at 2^-24 · Σ|terms| each; where r cancels to ~1e-6 its bf16 ulp is far
   smaller, so the two fp32 orders show as many ulps: 64 of 400 CPU draws at M 5, all at |r| < 1e-5), post / comb
   (/ pre_out) rel 1e-4, inp ≤ 2 ulp where |Δ| > 2^-8 (inp has unit RMS: a dim whose collapse cancels carries torch's other
   summation order in more ulps), < 2 % of the elements differing
2. every schedule vs the base, bitwise (R', post, comb, inp, pre_out; workspace poisoned with NaN first), modes 0–3:
   chunk_rows rb 128 at M = 1 / 6 / 40 / 130 (R 1 / 2 / 4, passes, 2 row blocks), with k_chunk's early launch, rows a
   warp chain forced to 8, rb 16 (rows not early) at M = 40; pf NB 1 / 2 and pf2 NB 4 + discard at M = 300; row ranges
   of the same buffers (absolute workspace rows / tickets): chunk_rows 37 + 54 rows, pf2 100 + 200 rows; kPrePrev: also
   pre_in and pre_out as one buffer (chunk_rows M 6, pf2 M 300 — the in-place form a model may use)
3. kPrePrev policies (a library with tail / stream_mean): the tail vs torch — post + collapse + norm (+ ol: the collapse
   before the norm; R' as in 1.), post alone, collapse alone — and vs the base's mode 3 bitwise (R', inp); stream_mean
   vs torch's bf16 mean over the streams (≤ 1 ulp) at a column offset of a wider row
--time: µs per call (mixers in turn, more fn than L2, back to back, median of 9): post + pre chunk_rows rb 128 at
   M = 1 / 6 / 24 / 64, pf NB 2 and pf2 NB 4 + discard at M = 4096 (with --fam: the first policy named)
--cpa (P2417 mhc_fn_cpa; instead of check 1): the schedules' cpa forms (the chunk's fn by warp 0's cp.async pieces
   instead of the bulk copy) — check 2 as it is, then again with them (every schedule == the base, bitwise), and
   the calls' µs off / on in alternating blocks: decode chunk_rows at 1 / 6 / 12 / 24 / 64 rows (with k_chunk's
   early launch, GLM's decode form, and without), the prefill pre, pf NB 2, pf2 NB 4 + discard and the layer-0 pre at
   M = 4096.
   --build: compile the binding only (no GPU work); --no-time: accepted (no timing runs without --time / --cpa)"""
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

FAM = ("e55", "g53", "dsv41")  # tests/bind/mhcfam_k.cu's policies, in order
ap = argparse.ArgumentParser()
ap.add_argument("--fam", default="", help="the fixed policies (tests/bind/mhcfam): all or one of " + ", ".join(FAM))
ap.add_argument("--time", action="store_true")
ap.add_argument("--cpa", action="store_true", help="check 2 also with the cpa forms (== the base) and their µs off → on")
ap.add_argument("--build", action="store_true", help="compile the binding only (no GPU work)")
ap.add_argument("--no-time", action="store_true", help=argparse.SUPPRESS)
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = False
if a.fam:
    if a.fam != "all" and a.fam not in FAM:
        raise SystemExit(f"--fam: all or one of {', '.join(FAM)}")
    m = ext.load("mhcfam", ["tests/bind/mhcfam_k.cu"], log="/tmp/mhcfam-build.log")
    PS = [p for p in range(m.policies()) if a.fam == "all" or FAM[p] == a.fam]
    if not PS:
        raise SystemExit(f"[mhc] policy {a.fam} not in this library")
    NAMES = FAM
else:
    m = ext.load("mhclib", ["tests/bind/mhclib_k.cu"], log="/tmp/mhclib-build.log")
    PS, NAMES = [0], ("engine",)
if a.build:
    print(f"[mhc] built {m.__name__}")
    sys.exit(0)
m.reserve(4096)
dev = "cuda"
S = 4
fails = []


def check(ok, what):
    print(f"[mhc] {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        fails.append(what)


def ulp_diff_map(x, y):  # bf16 → |Δ| in bf16 ulps per element (same-sign ordering)
    xi, yi = x.view(torch.int16).int(), y.view(torch.int16).int()
    xi = torch.where(xi < 0, -32768 - xi, xi)
    yi = torch.where(yi < 0, -32768 - yi, yi)
    return (xi - yi).abs()


def ulp_diff(x, y, tiny=0.0):  # max |Δ| in bf16 ulps over elements whose |Δ| > tiny (a number or per element),
    d = ulp_diff_map(x, y)      # fraction of differing elements
    big = (x.float() - y.float()).abs() > tiny
    return int((d * big).max()), float((d > 0).float().mean())


def rel(x, y):
    return float(((x - y).abs() / y.abs().clamp_min(1e-30)).max())


def same(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32),
                                              y.view(torch.int16 if y.dtype == torch.bfloat16 else torch.int32))


def policy_test(p):
    fn_f32, factor, f_eps, hc_eps, norm_eps, post_mult, iters, col, from_r, H, pprev, nround = m.policy(p)
    fn_f32, from_r, iters, H, pprev, nround = bool(fn_f32), bool(from_r), int(iters), int(H), bool(pprev), bool(nround)
    D = S * H
    tag = f"[{NAMES[p]}] " if a.fam else ""
    print(f"[policy] {tag}H {H} · fn {'fp32' if fn_f32 else 'bf16'} · factor "
          f"{('rsqrt(y/D + ε)', '1/(√(y/D) + ε)')[int(factor)]} ε {f_eps:g} · hc ε {hc_eps:g} · norm ε {norm_eps:g} · "
          f"post ×{post_mult:g} · sinkhorn {iters} · col {('mul0', 'fma01')[int(col)]} · "
          f"layer-0 e {'from R' if from_r else 'from in'} · pre {'from the previous mixer' if pprev else 'this mixer'} · "
          f"norm statistic of {'bf16(ol)' if nround else 'ol'}")

    def mixer(seed, broadcast=False):
        g = torch.Generator().manual_seed(seed)
        fn = torch.randn(24, D, generator=g) / (D ** 0.5 / 2)  # mixes ~ 2 (H 4096: / 64)
        if not fn_f32:
            fn = fn.bfloat16().float()
        base = torch.randn(24, generator=g) / 5
        scale = torch.randn(3, generator=g) / 3
        nw = (1.0 + 0.2 * torch.randn(H, generator=g)).bfloat16()
        h = m.upload(p, fn, base, scale, nw, broadcast)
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
        pre = (torch.sigmoid(torch.randn(M, S, device=dev, generator=g)) + hc_eps).float().contiguous()
        return out, R, post.float().contiguous(), c.reshape(M, 16).float().contiguous(), pre

    def args_for(mode, out, R):
        """(in, R) as the mode reads them: layer 0 with the policy's e source (R = [e, e, e, e] given, or e in `in`)"""
        if mode == 2 and from_r:
            return out, out[:, None, :].expand(-1, S, -1).reshape(-1, D).contiguous()
        return out, R

    # ---- the official op in torch (fp32) -----------------------------------------------------------------------------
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

    def ref_post(out, R, post, comb):  # hc_post: bf16(post · out + Σ_i comb[i][j] R_i), and the unrounded r
        M = R.shape[0]
        r = torch.einsum("tij,tih->tjh", comb.view(M, 4, 4), R.view(M, 4, H).float()) + post[:, :, None] * out.float()[:, None, :]
        return r.bfloat16(), r

    def post_tiny(out, R, post, comb):  # 2^-20 · Σ|terms| of r (as R' rows): two fp32 orders of hc_post's sum may differ
        M = R.shape[0]                   # by that much (16 roundings of 2^-24 · Σ|terms|) — a cancelling r's bf16 ulps
        t = torch.einsum("tij,tih->tjh", comb.view(M, 4, 4).abs(), R.view(M, 4, H).float().abs())
        return ((t + post.abs()[:, :, None] * out.float().abs()[:, None, :]) * 2.0 ** -20).reshape(M, D)

    def ref_norm(ol, P):  # hc_pre's bf16 output, then RMSNorm(w): bf16((x · rsqrt(mean q² + ε)) · w), q = x (the
        x = ol.bfloat16().float()  # rounded: kNormRounded, DeepSeek-V4.1's RMSNorm(hc_pre(·))) or ol (vLLM's fused op)
        q = x if nround else ol
        rs = torch.rsqrt(q.square().sum(-1, keepdim=True) / H + norm_eps)
        return (x * rs * P["nw"].float()).bfloat16()

    def ref(mode, P, out, R, post, comb, pre_in):  # → R', post, comb, inp, pre_out
        M = R.shape[0]
        if mode in (1, 3):
            Rs, r = ref_post(out, R, post, comb)
            x = (Rs.float() if mode == 3 else r).reshape(M, D)
        elif mode == 2:  # hc_expand (R = [e, e, e, e]), then the ordinary pre with the full fn
            Rs = out[:, None, :].expand(M, 4, H)
            x = Rs.float().reshape(M, D)
        else:
            Rs = R.view(M, 4, H)
            x = Rs.float().reshape(M, D)
        mixes = (x @ P["fn"].t()) * ref_factor(x)
        pre, po, co = ref_coeffs(mixes, P)
        cp = pre
        if pprev:  # the collapse takes the previous mixer's pre (layer 0: the identity one-hot)
            cp = torch.zeros_like(pre) if mode == 2 else pre_in
            if mode == 2:
                cp[:, 0] = 1.0
        ol = (cp[:, :, None] * Rs.float()).sum(1)
        return Rs.reshape(M, D), po, co, ref_norm(ol, P), pre

    def run(s, mode, arg, flags, h, out, R, post, comb, pre, ranges=None):
        i, r = args_for(mode, out, R)
        return m.run(s, mode, arg, flags, h, i, r, post, comb, pre if pprev else pre.new_empty(0), ranges or [0, R.shape[0]])

    mixers = [mixer(s) for s in range(2)]
    h0, P0 = mixer(100, broadcast=True)
    HM = {0: mixers[1], 1: mixers[0], 2: (h0, P0), 3: mixers[0]}
    NAME = {0: "pre on a stored R", 1: "post + pre (x = r)", 2: "layer-0 pre", 3: "post + pre (x = bf16 R')"}

    # ---- 1. official op vs the base (M = 5) --------------------------------------------------------------------------
    out, R, post, comb, pre = inputs(5, 1)
    for mode in (() if a.cpa else (1, 3, 2, 0)):
        h, P = HM[mode]
        got = run(0, mode, 0, 0, h, out, R, post, comb, pre)
        exp = ref(mode, P, out, R, post, comb, pre)
        du_r, fr_r = ulp_diff(got[0], exp[0], post_tiny(out, R, post, comb) if mode in (1, 3) else 0.0)
        du_i, fr_i = ulp_diff(got[3], exp[3], 2**-8)  # inp: unit RMS; a cancelling dim may differ by more ulps
        rp, rc = rel(got[1], exp[1]), rel(got[2], exp[2])
        rq = rel(got[4], exp[4]) if pprev else 0.0
        print(f"[mhc] {tag}{NAME[mode]}: R' ≤{du_r} ulp{' where |Δ| > 2^-20 Σ|terms|' if mode in (1, 3) else ''} "
              f"({fr_r:.1e} differ) · post rel {rp:.1e} · comb rel {rc:.1e} · "
              f"{f'pre_out rel {rq:.1e} · ' if pprev else ''}inp ≤{du_i} ulp where |Δ| > 2^-8 ({fr_i:.1e} differ)")
        check(du_r <= 1 and fr_r < 1e-3 and rp < 1e-4 and rc < 1e-4 and rq < 1e-4 and du_i <= 2 and fr_i < 2e-2,
              f"{tag}torch op: {NAME[mode]}")

    # ---- 2. every schedule vs the base, bitwise ----------------------------------------------------------------------
    CASES = [  # (name, sched, arg, flags, M, rows force, ranges, pre in place)
        ("chunk_rows rb 128", 1, 128, 1, 1, 0, None, False),
        ("chunk_rows rb 128", 1, 128, 1, 6, 0, None, False),
        ("chunk_rows rb 128", 1, 128, 1, 40, 0, None, False),
        ("chunk_rows rb 128", 1, 128, 1, 130, 0, None, False),
        ("chunk_rows rb 128 + early chunk", 1, 128, 3, 6, 0, None, False),
        ("chunk_rows rb 128, R 8", 1, 128, 1, 24, 8, None, False),
        ("chunk_rows rb 16, rows not early", 1, 16, 0, 40, 0, None, False),
        ("chunk_rows rb 128, rows 0+37, 37+54", 1, 128, 1, 91, 0, [0, 37, 37, 54], False),
        ("pf NB 1", 2, 1, 0, 300, 0, None, False),
        ("pf NB 2", 2, 2, 0, 300, 0, None, False),
        ("pf2 NB 2", 3, 2, 0, 300, 0, None, False),
        ("pf2 NB 4 + discard", 3, 4, 1, 300, 0, None, False),
        ("pf2 NB 4 + discard, rows 0+100, 100+200", 3, 4, 1, 300, 0, [0, 100, 100, 200], False),
    ]
    if pprev:
        CASES += [("chunk_rows rb 128, pre in place", 1, 128, 3, 6, 0, None, True),
                  ("pf2 NB 4 + discard, pre in place", 3, 4, 1, 300, 0, None, True)]
    data = {M: inputs(M, 2 + M) for M in sorted({c[4] for c in CASES})}
    for cpa in ((False, True) if a.cpa else (False,)):  # (--cpa: every schedule also in its cpa form)
        m.cpa(cpa)
        for mode in (0, 1, 2, 3):
            h, _ = HM[mode]
            bases = {M: run(0, mode, 0, 0, h, *data[M]) for M in data}
            for name, s, arg, flags, M, rf, ranges, inplace in CASES:
                m.rows_force(rf)
                m.poison()
                if inplace:  # pre_in and pre_out one buffer (the binding's run_inplace: a copy of pre_in, overwritten)
                    out_, R_, post_, comb_, pre_ = data[M]
                    i_, r_ = args_for(mode, out_, R_)
                    got = m.run_inplace(s, mode, arg, flags, h, i_, r_, post_, comb_, pre_)
                else:
                    got = run(s, mode, arg, flags, h, *data[M], ranges=ranges)
                m.rows_force(0)
                ok = all(same(x, y) for x, y in zip(got, bases[M])) and all(bool(torch.isfinite(t.float()).all()) for t in got)
                check(ok, f"{tag}mode {mode} {name}{' (cpa)' if cpa else ''} M {M} == base")
    m.cpa(False)

    # ---- 3. the tail and the stream mean (kPrePrev policies) ---------------------------------------------------------
    if pprev and m.has_tail():
        h, P = mixers[0]
        out, R, post, comb, pre = inputs(5, 7)
        Rs, _ = ref_post(out, R, post, comb)
        ol = (pre[:, :, None] * Rs.float()).sum(1)
        e_inp, e_ol = ref_norm(ol, P), ol.bfloat16()
        Ro, inp, olo = m.tail(h, out, R, post, comb, pre, True)
        tiny = post_tiny(out, R, post, comb)
        du_r, fr_r = ulp_diff(Ro, Rs.reshape(-1, D), tiny)
        du_a, _ = ulp_diff(Ro, Rs.reshape(-1, D))  # all elements (the cancelling ones: their count and largest |r|)
        cx = (ulp_diff_map(Ro, Rs.reshape(-1, D)) > 1) & ((Ro.float() - Rs.reshape(-1, D).float()).abs() <= tiny)
        rx = float(Rs.reshape(-1, D).float().abs()[cx].max()) if bool(cx.any()) else 0.0
        du_i, fr_i = ulp_diff(inp, e_inp, 2**-8)
        du_o, fr_o = ulp_diff(olo, e_ol, 2**-8)
        print(f"[mhc] {tag}tail post + collapse + norm: R' ≤{du_r} ulp where |Δ| > 2^-20 Σ|terms| ({fr_r:.1e} differ; "
              f"all ≤{du_a}: {int(cx.sum())} > 1 ulp inside the bound, |r| ≤ {rx:.1e}) · inp ≤{du_i} ulp "
              f"({fr_i:.1e} differ) · ol ≤{du_o} ulp ({fr_o:.1e} differ)")
        check(du_r <= 1 and fr_r < 1e-3 and du_i <= 2 and fr_i < 2e-2 and du_o <= 2 and fr_o < 2e-2,
              f"{tag}torch op: tail")
        b3 = run(0, 3, 0, 0, h, out, R, post, comb, pre)
        check(same(Ro, b3[0]) and same(inp, b3[3]), f"{tag}tail (post + collapse) == base mode 3 (R', inp)")
        Rp, inp_p, _ = m.tail(h, out, R, post, comb, pre.new_empty(0), False)
        check(same(Rp, Ro) and bool((inp_p == -1).all()), f"{tag}tail post alone: R' == the tail's, inp untouched")
        Rc, inp_c, _ = m.tail(h, out.new_empty(0), Ro, post, comb, pre, False)
        check(same(Rc, Ro) and same(inp_c, inp), f"{tag}tail collapse alone (stored R') == the tail's inp")
        Mx, ldo, off = 7, 3 * H, H
        Rm = inputs(Mx, 8)[1]
        got = m.smean(p, Rm, ldo, off)
        exp = Rm.view(Mx, 4, H).mean(1)
        du, fr = ulp_diff(got[:, off:off + H].contiguous(), exp)
        outside = bool((got[:, :off] == -1).all() and (got[:, off + H:] == -1).all())
        print(f"[mhc] {tag}stream_mean vs torch bf16 mean: ≤{du} ulp ({fr:.1e} differ) · outside the window untouched {outside}")
        check(du <= 1 and fr < 1e-3 and outside, f"{tag}torch op: stream_mean")
    elif pprev:
        print(f"[mhc] {tag}tail / stream_mean: not in this library")
    return mixer, inputs, args_for, pprev, fn_f32, D, h0


for p in PS:
    mixer, inputs, args_for, pprev, fn_f32, D, h0 = policy_test(p)

# ---- µs per call (the last policy tested) -------------------------------------------------------------------------------
def pre_of(x):
    return x[4] if pprev else x[4].new_empty(0)


if a.cpa:  # the --time calls with the cpa forms off → on (the same mixers and inputs)
    _, l2 = m.device()
    FN = 24 * D * (4 if fn_f32 else 2)
    nmix = max(4, -(-2 * l2 // FN))
    hs = [mixer(1000 + i)[0] for i in range(nmix)]
    print(f"[time] cpa off → on, µs a call: {nmix} mixers in turn (fn {nmix * FN / 2**20:.1f} MB), back to back; 5 alternating "
          "blocks a state, a block = the median of 9 rounds; median block [lowest … highest block] — the off range is "
          "the base's spread in this run")
    for name, s, mode, arg, flags, M, nh in (("chunk_rows rb 128 + early chunk", 1, 1, 128, 3, 1, nmix),
                                             ("chunk_rows rb 128 + early chunk", 1, 1, 128, 3, 6, nmix),
                                             ("chunk_rows rb 128 + early chunk", 1, 1, 128, 3, 12, nmix),
                                             ("chunk_rows rb 128 + early chunk", 1, 1, 128, 3, 24, nmix),
                                             ("chunk_rows rb 128 + early chunk", 1, 1, 128, 3, 64, nmix),
                                             ("chunk_rows rb 128", 1, 1, 128, 1, 1, nmix), ("chunk_rows rb 128", 1, 1, 128, 1, 24, nmix),
                                             ("chunk_rows rb 16 (pre)", 1, 0, 16, 1, 4096, 4), ("pf NB 2", 2, 1, 2, 0, 4096, 4),
                                             ("pf2 NB 4 + discard", 3, 3, 4, 1, 4096, 4), ("pf2 NB 4 + discard (layer 0)", 3, 2, 4, 1, 4096, 1)):
        x = inputs(M, 4)
        x = (*args_for(mode, x[0], x[1]), x[2], x[3], pre_of(x))
        hh = [h0] if mode == 2 else hs[:nh]
        us = ([], [])
        for _ in range(5):
            for on in (False, True):
                m.cpa(on)
                us[on].append(statistics.median(m.bench(s, mode, arg, flags, hh, *x, 9)))
        md = [statistics.median(u) for u in us]
        print(f"[time] {name} mode {mode} M {M:4d}: {md[0]:9.2f} [{min(us[0]):.2f} … {max(us[0]):.2f}] → {md[1]:9.2f} "
              f"[{min(us[1]):.2f} … {max(us[1]):.2f}] µs ({(md[1] / md[0] - 1) * 100:+.2f} %; "
              f"{'inside' if md[1] <= max(us[0]) else 'above'} the base's blocks)")
    m.cpa(False)
elif a.time:
    _, l2 = m.device()
    FN = 24 * D * (4 if fn_f32 else 2)
    nmix = max(4, -(-2 * l2 // FN))  # fn of the rotation ≥ 2 × L2 (cold), as one layer after another in a step
    hs = [mixer(1000 + i)[0] for i in range(nmix)]
    print(f"[time] post + pre, {nmix} mixers in turn (fn {nmix * FN / 2**20:.1f} MB), back to back, median of 9")
    for M in (1, 6, 24, 64):
        x = inputs(M, 4)
        us = statistics.median(m.bench(1, 1, 128, 1, hs, *x[:4], pre_of(x), 9))
        print(f"[time] chunk_rows rb 128 M {M:3d}: {us:7.2f} µs")
    M = 4096
    for name, s, arg, flags, mode in (("pf NB 2", 2, 2, 0, 1), ("pf2 NB 4 + discard", 3, 4, 1, 3)):
        x = inputs(M, 4)
        us = statistics.median(m.bench(s, mode, arg, flags, hs[:4], *x[:4], pre_of(x), 9))
        print(f"[time] {name} mode {mode} M {M}: {us:9.2f} µs")

print(f"[mhc] {'all ok' if not fails else 'FAILED: ' + '; '.join(fails)}")
sys.exit(1 if fails else 0)
