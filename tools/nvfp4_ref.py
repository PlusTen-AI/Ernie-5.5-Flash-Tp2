"""nvfp4_ref.py — the drafters' 4-bit weights in Python (torch), as the engine's linear library makes them: kernels/linear
lin_make_nvfp4 (fp32 arithmetic, its rounding thresholds, a subnormal scale raised to 2^-6, a zero group's scale 1 and
codes 0). One copy for every engine's drafter tool (12-12 rule: drafters are 4-bit), e.g. a model's tools/draft_q4.py:
  from nvfp4_ref import E2M1, global_scale, nvfp4, dequant
global_scale(ws) → g; nvfp4(w, g) → (codes u8 [n, k/2], scales e4m3 [n, k/16]) — the device bytes; dequant(codes,
scales, g) → the fp32 weights a reference uses. A change of lin_make_nvfp4's rule is made here and nowhere else."""
import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def global_scale(ws):
    """lin_make_nvfp4: g = amax / (448·6) in fp32 (1 for an all-zero matrix)"""
    amax = max(float(w.float().abs().max()) for w in ws)
    a = torch.tensor(amax, dtype=torch.float32)
    return a / torch.tensor(448.0 * 6.0, dtype=torch.float32) if amax > 0 else torch.tensor(1.0, dtype=torch.float32)


def nvfp4(w, g):
    """bf16 [n, k] → (codes u8 [n, k/2], scales e4m3 [n, k/16]) as lin_make_nvfp4 (fp32 arithmetic, its thresholds)"""
    n, k = w.shape
    g = g.to(w.device)
    x = w.float().view(n, k // 16, 16)
    a = x.abs().amax(-1)                                                       # [n, k/16]
    s = (a / (6.0 * g)).clamp(max=448.0).to(torch.float8_e4m3fn)             # satfinite RNE
    sf = s.float()
    sub = (sf > 0) & (sf < 2.0 ** -6)                                         # subnormal: raised to 2^-6
    nsub = int(sub.sum())
    if nsub:
        sf = torch.where(sub, torch.full_like(sf, 2.0 ** -6), sf)
        s = sf.to(torch.float8_e4m3fn)
    zero = sf == 0
    one = torch.ones_like(sf).to(torch.float8_e4m3fn)
    s = torch.where(zero, one.view(torch.uint8), s.view(torch.uint8)).view(torch.float8_e4m3fn)  # zero group: scale 1
    v = x / (sf * g).unsqueeze(-1)
    av = v.abs()
    m = torch.zeros_like(av, dtype=torch.uint8)
    for th, gt, code in ((0.25, True, 1), (0.75, False, 2), (1.25, True, 3), (1.75, False, 4), (2.5, True, 5),
                         (3.5, False, 6), (5.0, True, 7)):
        m = torch.where((av > th) if gt else (av >= th), code, m).to(torch.uint8)
    m = m | ((v < 0).to(torch.uint8) << 3)
    m = torch.where(zero.unsqueeze(-1), 0, m).to(torch.uint8).view(n, k)
    codes = (m[:, 0::2] | (m[:, 1::2] << 4)).contiguous()
    nvfp4.subnormal = getattr(nvfp4, "subnormal", 0) + nsub
    return codes, s.contiguous()


def dequant(codes, scales, g):
    """(codes, scales, g) → fp32 [n, k]: e2m1 · e4m3 · g (the reference's weights)"""
    n = codes.shape[0]
    lo, hi = (codes & 15).long(), (codes >> 4).long()
    c = torch.stack([lo, hi], -1).view(n, -1)
    v = E2M1.to(codes.device)[c & 7] * torch.where(c >= 8, -1.0, 1.0)
    return (v.view(n, -1, 16) * scales.float().unsqueeze(-1)).view(n, -1) * g
