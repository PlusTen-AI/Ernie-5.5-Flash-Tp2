#!/usr/bin/env python3
"""test_moe_common.py — kernels/moe_common (sync, route, plan, chain) as each engine runs it: the engine's MoE family
(engine/tests/bind/moe.cpp + kernels/moe) built twice in one process — from a repo of the engine before it took the
library (--old, e.g. an export of the tree before) and from one with it (--new) — on the same random inputs: every
output bitwise equal, and ms per call (median, L2 flushed between calls; one measurement a side, old and new
interleaved) for the regime each library part sits in. No golden, no sweep.
  python3 common/engine/tests/test_moe_common.py --engine glm|ernie|hy4 --old <engine repo> --new <engine repo>
      [--model <checkpoint> --table <tensor table>]   (ERNIE: its binding uploads a real layer's experts; inputs random)
Cases — the paths the library replaced:
  glm    W4A4 kDec M 1 / 8 / 128 (routing tail: topk_strided, ticket; the queue: take / leave), kPrefill M 300 / 4096
         with a shared partial (k_pf_topk: topk_strided; the down tiles' combine: chain16); W4A16 kDec 8, kPrefill 300
         (routing). ms: kDec 8, kPrefill 4096 (W4A4)
  ernie  route M 1 / 37 / 4096, route_fast on (P2600: topk_blocked) and off; moe_fused M 8 / 48 (P2703 / P2705 route_row:
         topk_blocked); experts M 4096 bf16 and fp32 with P2704 (plan_count / plan_place, chain16) and with P2702 alone
         (the plan). ms: route M 32, the decode MoE M 8 (fused), experts M 4096, the plan M 4096
  hy4    route T 1 / 6 / 1000 (k_topk, P2603: topk_shfl64); experts T 8 (P2711: ticket), T 8 on quads (P2713), T 1000 /
         4096 plain and T 4096 on quads (P > 512: plan_count / plan_place) on synthetic K 3.5 EXL3 experts. ms: route T 6,
         experts T 8 and T 4096 on quads (the default layout)
Exit 1 when anything differs; the ms lines are for the report (a regression is the reader's call)."""
import argparse
import contextlib
import io
import os
import re
import statistics
import sys

import torch
from torch.utils import cpp_extension

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True, choices=["glm", "ernie", "hy4"])
ap.add_argument("--old", required=True, help="engine repo without the library (its engine/, plus.toml)")
ap.add_argument("--new", required=True, help="engine repo with it")
ap.add_argument("--model", default="", help="ERNIE: checkpoint dir")
ap.add_argument("--table", default="", help="ERNIE: tensor table (tools/tensor_table.py)")
ap.add_argument("--cache", default="/work/cache/moe_common", help="extension build folders")
ap.add_argument("--iters", type=int, default=15)
a = ap.parse_args()
dev = torch.device("cuda")
FLAGS = ["-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_121a,code=sm_121a", "-lineinfo", "-std=c++17"]
# two builds of one family in one process: without this, gcc binds the static locals of inline / template host functions
# (e.g. a launcher's `static bool attr` that sets a kernel's shared-memory limit once) STB_GNU_UNIQUE — one copy for
# both modules despite RTLD_LOCAL, so the second module would skip its own setup. Host code only; the kernels are the same.
UNIQ = ["-fno-gnu-unique"]


def names(root):
    t = open(os.path.join(root, "plus.toml")).read()
    short = re.search(r'^short\s*=\s*"([^"]+)"', t, re.M).group(1)
    env = re.search(r'^env\s*=\s*"([^"]+)"', t, re.M).group(1)
    return short, [f"-DPLUS_NS={short}", f"-DPLUS_ENVP={env}", f"-D{env}_PATCH=PLUS_PATCH"]


def load(root, tag, sources):
    """root's engine/tests/bind/moe.cpp + sources (engine-relative), built as module <short>_moe_<tag> (ext.load's flags)"""
    short, nm = names(root)
    eng = os.path.join(root, "engine")
    bd = os.path.join(a.cache, tag)
    os.makedirs(bd, exist_ok=True)
    srcs = [os.path.join(eng, "tests", "bind", "moe.cpp")] + [os.path.join(eng, s) for s in sources]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            m = cpp_extension.load(name=f"{short}_moe_{tag}", sources=srcs, extra_include_paths=[os.path.join(eng, "src")],
                                   extra_cflags=["-O3", "-std=c++17"] + UNIQ + nm,
                                   extra_cuda_cflags=FLAGS + ["-Xcompiler", UNIQ[0]] + nm,
                                   build_directory=bd, with_cuda=True, verbose=True)
    finally:
        with open(os.path.join(bd, "build.log"), "w") as f:
            f.write(buf.getvalue())
    return m


bad = []


def same(what, x, y):
    xs = x if isinstance(x, (list, tuple)) else [x]
    ys = y if isinstance(y, (list, tuple)) else [y]
    ok = len(xs) == len(ys)
    for p, q in zip(xs, ys):
        p, q = p.detach().cpu().contiguous(), q.detach().cpu().contiguous()
        ok = ok and p.shape == q.shape and p.dtype == q.dtype and torch.equal(p.view(torch.uint8), q.view(torch.uint8))
    print(f"  {'same' if ok else 'DIFFERS':7s} {what}", flush=True)
    if not ok:
        bad.append(what)


def ms_pair(what, f_old, f_new):
    """one measurement a side, interleaved halves: median of 2 · ceil(iters / 2) calls each"""
    t_old, t_new = [], []
    for _ in range(2):
        t_old.append(f_old())
        t_new.append(f_new())
    o, n = statistics.median(t_old), statistics.median(t_new)
    print(f"  ms      {what}: old {o:.4f} · new {n:.4f} ({(n / o - 1) * 100:+.1f} %)", flush=True)


FLUSH = None


def cold_ms(f, iters):
    """median ms of iters calls of f, each between two events, 256 MB written before each (L2 flushed)"""
    global FLUSH
    if FLUSH is None:
        FLUSH = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    f()
    ts = []
    for i in range(iters):
        FLUSH.fill_(float(i))
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        f()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


H_IT = (a.iters + 1) // 2

# ======================================================================================================================
if a.engine == "glm":
    SRC = ["src/kernels/moe/moe.cu", "src/model/patches.cc"]
    mo, mn = load(a.old, "old", SRC), load(a.new, "new", SRC)
    E, H, I = 288, 4096, 1024
    g = torch.Generator(device="cuda").manual_seed(1)

    def codes(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev, generator=g)

    def scales(*shape):  # e4m3 bytes like the checkpoint's (engine/tests/test_moe.py synth): a row centre ± a few codes
        cen = torch.randint(0x30, 0x41, shape[:-1] + (1,), device=dev, generator=g).float()
        v = (cen + torch.round(torch.randn(shape, device=dev, generator=g) * 2.2)).clamp(0, 0x7E)
        u = torch.rand(shape, device=dev, generator=g)
        v = torch.where(u < 0.003, torch.randint(0, 8, shape, device=dev, generator=g).float(), v)
        v = torch.where((u >= 0.003) & (u < 0.005), (cen + torch.randint(18, 31, shape, device=dev, generator=g)).clamp(max=0x7E), v)
        return v.to(torch.uint8)

    W = dict(gate=codes(E, I, H // 2), up=codes(E, I, H // 2), down=codes(E, H, I // 2),
             gate_s=scales(E, I, H // 16), up_s=scales(E, I, H // 16), down_s=scales(E, H, I // 16))
    glob = torch.empty(E, 3).uniform_(0.002, 0.004)
    glob[::9, 0] *= 12
    glob[::7, 1] *= 6
    router = (torch.randn(E, H, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, device=dev, generator=g) * 0.01
    a1e = torch.empty(E).uniform_(0.0012, 0.002)
    in13, in2 = torch.stack([a1e, a1e], 1), torch.empty(E).uniform_(0.01, 0.037)

    def make(m, fmt):
        h = m.alloc(fmt)
        m.pack(h, W["gate"], W["gate_s"], W["up"], W["up_s"], W["down"], W["down_s"], glob, router, bias)
        if fmt == 1:
            m.set_input_scales(h, in13, in2)
        return h

    xs = {M: (torch.randn(M, H, device=dev, generator=g) * 1.0).to(torch.bfloat16) for M in (1, 8, 128, 300, 4096)}
    shs = {M: (torch.randn(M, H, device=dev, generator=g) * 0.1).to(torch.bfloat16) for M in (300, 4096)}
    res = {}
    for tag, m in (("old", mo), ("new", mn)):
        r = res[tag] = {}
        h4, h16, sh = make(m, 1), make(m, 0), m.scratch(4096)
        for M in (1, 8, 128):
            r["a4 kDec", M, ""] = m.forward(h4, sh, 0, xs[M], None, True)
        for M in (300, 4096):
            r["a4 kPrefill", M, "shared"] = m.forward(h4, sh, 1, xs[M], shs[M], True)
        r["a16 kDec", 8, ""] = m.forward(h16, sh, 0, xs[8], None, True)
        r["a16 kPrefill", 300, ""] = m.forward(h16, sh, 1, xs[300], None, True)
        torch.cuda.synchronize()
        r["h"] = (h4, sh)
    for k in res["old"]:
        if k != "h":
            same(f"{k[0]} M {k[1]} {k[2]}: out, ids, w", res["old"][k], res["new"][k])
    (ho, so), (hn, sn) = res["old"]["h"], res["new"]["h"]
    for kind, M in ((0, 8), (1, 4096)):
        ms_pair(f"W4A4 {'kDec' if kind == 0 else 'kPrefill'} M {M}", lambda: mo.time_ms(ho, so, kind, xs[M], H_IT),
                lambda: mn.time_ms(hn, sn, kind, xs[M], H_IT))

# ======================================================================================================================
elif a.engine == "ernie":
    SRC = ["src/kernels/moe/moe.cu", "tests/bind/moe_aq.cu", "src/core/weights.cc", "src/model/patches.cc"]
    mo, mn = load(a.old, "old", SRC), load(a.new, "new", SRC)
    g = torch.Generator(device="cuda").manual_seed(2)
    lg = {M: torch.randn(M, 1024, device=dev, generator=g) * 2.0 for M in (1, 8, 32, 37, 48, 4096)}
    bias = torch.randn(512, device=dev, generator=g) * 0.05
    scale = torch.rand(512, device=dev, generator=g) * 0.5 + 0.75
    lat = {M: torch.randn(M, 2048, device=dev, generator=g).to(torch.bfloat16) for M in (8, 48, 4096)}
    lg8 = torch.randn(8, 8, 1024, device=dev, generator=g) * 2.0  # bench_dec: a different routing each call
    res = {}
    for tag, m in (("old", mo), ("new", mn)):
        r = res[tag] = {}
        m.open(a.model, a.table)
        h = m.upload(0, 5)
        for fast in (True, False):
            m.set_patch("route_fast", fast)
            for M in (1, 37, 4096):
                r["route", M, fast] = m.route(lg[M], bias, scale)
        m.set_patch("route_fast", True)
        for M in (8, 48):
            r["fused", M, "bf16"] = m.fused(h, lg[M], bias, scale, lat[M], True, False)
        ids, w = m.route(lg[4096], bias, scale)
        q, s = m.act_q32(lat[4096])
        for bf in (True, False):
            r["experts P2704", 4096, "bf16" if bf else "fp32"] = m.experts(h, q, s, ids, w, bf)
        m.set_patch("moe_pf_dn", False)
        r["experts P2702", 4096, "bf16"] = m.experts(h, q, s, ids, w, True)
        m.set_patch("moe_pf_dn", True)
        torch.cuda.synchronize()
        r["io"] = (h, q, s, ids, w)
    for k in res["old"]:
        if k != "io":
            same(f"{k[0]} M {k[1]} {k[2]}", res["old"][k], res["new"][k])
    (ho, q, s, ids, w), hn = res["old"]["io"], res["new"]["io"][0]
    ms_pair("route M 32 (P2600)", lambda: mo.bench_route(lg[32], bias, scale, H_IT),
            lambda: mn.bench_route(lg[32], bias, scale, H_IT))
    ms_pair("decode MoE M 8 (P2703, cold)", lambda: mo.bench_dec(ho, lg8, bias, scale, lat[8], H_IT, False),
            lambda: mn.bench_dec(hn, lg8, bias, scale, lat[8], H_IT, False))
    ms_pair("experts M 4096 (P2704)", lambda: mo.bench(ho, q, s, ids, w, H_IT), lambda: mn.bench(hn, q, s, ids, w, H_IT))
    ms_pair("plan M 4096 (cold)", lambda: mo.bench_plan(ids, True, H_IT), lambda: mn.bench_plan(ids, True, H_IT))

# ======================================================================================================================
else:  # hy4
    SRC = ["src/kernels/moe/moe.cu", "src/model/patches.cc"]
    mo, mn = load(a.old, "old", SRC), load(a.new, "new", SRC)
    E, HID, LAT, IR, K2 = 512, 3072, 1536, 768, 7  # K 3.5 (the experts' rate; quads are K 3.5 / K 3 only)
    torch.manual_seed(3)
    tr = [torch.randint(-32768, 32768, (E, 96, 96, 8 * K2), dtype=torch.int16) for _ in range(3)]
    tgu, td = mn.pack(0, *tr)  # the packing is not the library's: one copy for both
    del tr
    tgu_il, td_il = mn.interleave(tgu, K2), mn.interleave(td, K2)
    QW = (mn.quad(tgu_il, K2, 96).to(dev), mn.quad(td_il, K2, 48).to(dev))
    del tgu_il, td_il
    g = torch.Generator(device="cuda").manual_seed(3)

    def sgn(*shape, scale=1.0):
        return ((torch.randint(0, 2, shape, device=dev, generator=g) * 2 - 1).float() * scale).to(torch.float16)

    LW = [(torch.randn(E, HID, device=dev, generator=g) * 0.02).to(torch.float16),
          torch.randn(E, device=dev, generator=g) * 0.01, tgu.to(dev), td.to(dev),
          sgn(E, 2, LAT), sgn(E, 2, IR, scale=0.01), sgn(E, IR), sgn(E, LAT, scale=0.01)]
    x = {T: torch.randn(T, HID, device=dev, generator=g).to(torch.bfloat16) for T in (1, 6, 8, 1000, 4096)}
    xl = {T: (torch.randn(T, LAT, device=dev, generator=g) * 0.5).to(torch.bfloat16) for T in (8, 1000, 4096)}
    res = {}
    for tag, m in (("old", mo), ("new", mn)):
        r = res[tag] = {}
        m.set_layer(*LW)
        m.scratch(4096)
        for T in (1, 6, 1000):
            r["route", T, ""] = m.route(x[T])
        rt = {T: m.route(x[T]) for T in (8, 1000, 4096)}
        for T in (8, 1000, 4096):
            r["experts plain", T, ""] = m.experts(xl[T], *rt[T])
        m.set_w(QW[0], QW[1], True, True)
        for T in (8, 4096):
            r["experts quads", T, ""] = m.experts(xl[T], *rt[T])
        m.set_w(LW[2], LW[3], False, False)
        torch.cuda.synchronize()
        r["rt"] = rt
    for k in res["old"]:
        if k != "rt":
            same(f"{k[0]} T {k[1]}", res["old"][k], res["new"][k])
    rt = res["new"]["rt"]

    def experts_q(m, T):
        m.set_w(QW[0], QW[1], True, True)
        return cold_ms(lambda: m.experts(xl[T], *rt[T]), H_IT)

    ms_pair("route T 6 (P2603)", lambda: (mo.set_layer(*LW), cold_ms(lambda: mo.route(x[6]), H_IT))[1],
            lambda: (mn.set_layer(*LW), cold_ms(lambda: mn.route(x[6]), H_IT))[1])
    for T in (8, 4096):
        ms_pair(f"experts T {T} on quads", lambda: experts_q(mo, T), lambda: experts_q(mn, T))

print(f"[moe_common] {a.engine}: {'ALL SAME' if not bad else 'DIFFERS: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
