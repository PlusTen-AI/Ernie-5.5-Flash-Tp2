"""test_latent.py — kernels/latent (the latent-attention library): one engine's attention cores before and after a
change to the library or to the engine's policies, bit for bit, with their ms. One GPU, random inputs (no weights).

  python3 engine/tests/test_latent.py --old <tree> [--new <tree>]     (in the dev container; trees: tools/export.sh)

Builds tests/bind/latent.cpp (this tree's) twice, against each tree's engine sources (host code with -fno-gnu-unique:
gcc gives the static locals of inline / template functions STB_GNU_UNIQUE binding, which the loader unifies across
modules even under RTLD_LOCAL — the second module would reuse the first's once-only setup flags and state), loads both
modules and runs every path the library serves for that engine — its own shapes, patches switched so the path runs —
on the same inputs:
one line a path, `same` or `DIFF` and the two modules' ms (median of 20 calls after 3). Exit 1 on any DIFF.
  GLM    mla_attn kDec (k_dec + fold: G > 1 and G = 1, bf16 / FP8 cache, final / partial + lse), kPrefill bf16 Q / P
         (bf16 / FP8 cache), the defaults on FP8 (P2017 + fold, P2028), mla_merge (bf16 / fp32 partials), mla_merge_v
  ERNIE  hca_attn and dsa_attn base paths (the flat skeleton: final with the sink, f32 partial, o + lse partial)
  HY4    attn_core P2026 / P2025 (DSA partial, SWA final + exact_p; P2022 as well: the library's fold / final), merge2
  GLM-5.3 (full)  mla_attn kPrefill with bf16 Q / P (pf.cuh k_pf: prompt rows at positions < 2048) at the engine's call
         shapes — the gathered form (16 heads, every key) in 1024-row lanes of a 4096-row chunk, a 64-row prompt and a
         run that ends at 2048; the split form (64 heads, this rank's pages: ranks 0 and 1 of 4, records)

  python3 engine/tests/test_latent.py --patch <name> [--build]        one build of this tree; every path with the
patch off, then on, in the same module (`same` = the patch is bitwise its base; ms off / on) — a library form an engine
switches by a patch (P2034 lat_pf_cpa: k_pf's key rows by cp.async pieces instead of bulk copies). --build: compile
only (no GPU work).
"""
import argparse
import contextlib
import io
import math
import os
import re
import statistics
import sys

import torch
from torch.utils import cpp_extension

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402  (this tree's build flags and names)

ap = argparse.ArgumentParser()
ap.add_argument("--old", help="the engine's tree before (an export)")
ap.add_argument("--new", default=os.path.dirname(os.path.dirname(HERE)), help="the tree after (default: this one)")
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--patch", help="instead of --old: this tree once, every path with this patch off, then on")
ap.add_argument("--build", action="store_true", help="compile only (no GPU work)")
a = ap.parse_args()
if bool(a.old) == bool(a.patch):
    raise SystemExit("one of --old <tree> / --patch <name>")

SOURCES = {
    "glm": ["src/kernels/mla/mla.cu", "src/model/patches.cc"],
    "ernie": ["src/kernels/attn/hca.cu", "src/kernels/attn/dsa.cu", "src/model/patches.cc"],
    "hy4": ["src/kernels/attn/attn.cu", "src/model/patches.cc"],
    "glm53": ["src/kernels/mla/mla.cu", "src/model/patches.cc"],
}


def engine_of(tree):
    s = os.path.join(tree, "engine", "src", "kernels")
    if os.path.exists(os.path.join(s, "mla", "q8g16.cuh")):
        return "glm53"
    if os.path.exists(os.path.join(s, "mla", "mla.h")):
        return "glm"
    if os.path.exists(os.path.join(s, "attn", "dsa.h")):
        return "ernie"
    if os.path.exists(os.path.join(s, "attn", "attn.h")):
        return "hy4"
    raise SystemExit(f"{tree}: no latent-attention core")


NOUNIQ = ["-fno-gnu-unique"]  # each module keeps its own inline / template statics (docstring)


def build(tree, tag, eng):
    name = f"{ext.nm.SHORT}_lat_{tag}"
    bd = os.path.join(ext.CACHE, name)
    os.makedirs(bd, exist_ok=True)
    srcs = [os.path.join(HERE, "bind", "latent.cpp")] + [os.path.join(tree, "engine", s) for s in SOURCES[eng]]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            return cpp_extension.load(name=name, sources=srcs, extra_include_paths=[os.path.join(tree, "engine", "src")],
                                      extra_cflags=["-O3", "-std=c++17"] + ext.NAMES + NOUNIQ,
                                      extra_cuda_cflags=ext.FLAGS + ["-Xcompiler"] + NOUNIQ,
                                      build_directory=bd, with_cuda=True, verbose=True)
    except Exception:
        print(buf.getvalue()[-6000:])
        raise


eng = engine_of(a.new)
if a.patch:  # one module: the "old" side is the patch off, the "new" side the patch on
    OLD = NEW = build(a.new, "new", eng)
    SIDES, TAGS = ((NEW, False), (NEW, True)), ("off", "on")
    print(f"[latent] {eng}: built {NEW.__name__} ({a.new}); patch {a.patch} off / on")
else:
    if engine_of(a.old) != eng:
        raise SystemExit("--old and --new are different engines")
    OLD, NEW = build(a.old, "old", eng), build(a.new, "new", eng)
    SIDES, TAGS = ((OLD, None), (NEW, None)), ("old", "new")
    print(f"[latent] {eng}: built {OLD.__name__} ({a.old}) and {NEW.__name__} ({a.new})")
if a.build:
    sys.exit(0)
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(20261202)
torch.manual_seed(20261202)
bad = []


def P(t):
    return t.data_ptr() if t is not None else 0


def randn(*shape, dtype=torch.bfloat16, s=1.0):
    return (torch.randn(*shape, device=dev, generator=g) * s).to(dtype)


def e4m3(n):  # random e4m3 codes, no NaN (S.1111.111)
    c = torch.randint(0, 256, (n,), device=dev, generator=g, dtype=torch.int32)
    c = torch.where((c & 0x7F) == 0x7F, c - 1, c)
    return c.to(torch.uint8)


def ms(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(a.reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def case(name, outs, call):
    """outs: the output tensors (filled with a sentinel before each module's call); call(mod) runs the path."""
    res, ts = [], []
    for mod, on in SIDES:
        if on is not None:
            mod.patch(a.patch, on)
        for t in outs:
            t.view(torch.uint8).fill_(0xA5)
        call(mod)
        torch.cuda.synchronize()
        res.append([t.clone() for t in outs])
        if on is not None:  # (one module: its ms while the patch is in this state)
            ts.append(ms(lambda: call(mod)))
    same = all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(*res))
    nan = any(torch.isnan(x.float()).any().item() for x in res[1] if x.is_floating_point())
    t_old, t_new = ts if ts else (ms(lambda: call(OLD)), ms(lambda: call(NEW)))
    print(f"[latent] {name:<44} {'same' if same else 'DIFF'}{' (NaN in output)' if nan else ''}  "
          f"{TAGS[0]} {t_old:.4f} ms  {TAGS[1]} {t_new:.4f} ms ({(t_new / t_old - 1) * 100:+.1f} %)")
    if not same:
        bad.append(name)


def patch(name, on):
    OLD.patch(name, on), NEW.patch(name, on)


def names_of(tree):
    """the patch names of a tree's patches.def (a side may predate a retired patch, e.g. ERNIE P2005 12-14)"""
    with open(os.path.join(tree, "engine", "src", "model", "patches.def")) as f:
        return set(re.findall(r"^\w+_PATCH\(\d+,\s*(\w+),", f.read(), re.M))


KNOWN = {NEW: names_of(a.new)} if a.patch else {OLD: names_of(a.old), NEW: names_of(a.new)}


def patch_known(name, on):
    """patch() on the sides whose build has the name (patch::set stops on an unknown one)"""
    for side, have in KNOWN.items():
        if name in have:
            side.patch(name, on)


# ---------------------------------------------------------------------------------------------------------------------
if eng == "glm":
    LD, LAT = 2056, 512
    SLOTS, TOK = 2, 16384  # positions a slot (split 2: 8192 local rows each)

    def caches(split):
        rows = TOK if split == 1 else TOK // 2
        bf = randn(SLOTS * rows, LAT)
        f8 = torch.empty(SLOTS * rows, 528, dtype=torch.uint8, device=dev)
        f8[:, :512] = e4m3(SLOTS * rows * 512).view(SLOTS * rows, 512)
        sc = torch.pow(2.0, torch.randint(-9, -3, (SLOTS * rows, 4), device=dev, generator=g).float())
        f8[:, 512:] = sc.view(torch.uint8).view(SLOTS * rows, 16)
        return rows, bf, f8

    def lists(M):  # per row: 2048 ascending positions < its own, then −1; cnt 2051 (the indexer's row shape)
        lst = torch.full((M, LD), -1, dtype=torch.int32, device=dev)
        for r in range(M):
            pos = TOK - 1 - (M - 1 - r)
            k = torch.randperm(pos, device=dev, generator=g)[:2048].sort().values
            lst[r, :2048] = k.int()
            lst[r, 2048:2051] = torch.tensor([pos - 2, pos - 1, pos], dtype=torch.int32)
        return lst, torch.full((M,), 2051, dtype=torch.int32, device=dev)

    ws = torch.zeros(NEW.ws_bytes() // 4, dtype=torch.float32, device=dev)
    # (split, H, M, kind, fp8, part: None final / True bf16 / False f32, base: the library's kernels — P2017 / P2016 off,
    # bf16 Q / P — P2036 in the new tree, the env in the old; else the defaults: P2017 + the library's fold, P2028 FP8 Q / P —
    # the mla_dev helpers)
    for split, H, M, kind, fp8, part_bf16, base in [(1, 32, 4, 0, False, None, True), (2, 64, 4, 0, True, True, True),
                                                     (2, 64, 32, 0, False, False, True), (1, 32, 32, 0, True, None, True),
                                                     (2, 64, 128, 1, False, True, True), (1, 32, 128, 1, True, None, True),
                                                     (2, 64, 4, 0, True, True, False), (2, 64, 128, 1, True, True, False)]:
        rows, bf, f8 = caches(split)
        lst, cnt = lists(M)
        slot = (torch.arange(M, device=dev, dtype=torch.int32) % SLOTS).contiguous()
        q = randn(M, H, LAT)
        if part_bf16 is None:
            o, o32 = torch.empty(M, H, LAT, dtype=torch.bfloat16, device=dev), torch.empty(M, H, LAT, device=dev)
            part, lse, outs = None, None, [o, o32]
        else:
            o = o32 = None
            part = torch.empty(M, H, LAT, dtype=torch.bfloat16 if part_bf16 else torch.float32, device=dev)
            lse = torch.empty(M, H, device=dev)
            outs = [part, lse]
        if base:
            patch("mla_dec_ws", False), patch("mla_pf_ws", False)  # P2017 / P2016: their own schedules of these bits
            if kind == 1 and fp8:  # bf16 Q / P in prefill too (the default there: FP8, P2028) — the old tree by its env,
                os.environ["G53_MLA_QP_FP8"] = "0"  # every side that has P2036 mla_pf_qp16 by the patch (common-1.6.20
                patch_known("mla_pf_qp16", True)    # and later have it: their env is gone — the env alone left them FP8)
        kv = f8 if fp8 else bf
        name = f"mla_attn {'kDec' if kind == 0 else 'kPrefill'} {'fp8' if fp8 else 'bf16'} split{split} H{H} M{M} " + \
            ("final" if part_bf16 is None else "part " + ("bf16" if part_bf16 else "f32")) + ("" if base else " (default)")
        case(name, outs, lambda m: m.attn(P(q), H, P(lst), LD, P(cnt), P(slot), M, P(kv), rows, split, 0 if M == 4 else 1,
                                          fp8, P(o), P(o32), P(part), bool(part_bf16), P(lse), P(ws), kind))
        os.environ.pop("G53_MLA_QP_FP8", None)
        if base and kind == 1 and fp8:
            patch_known("mla_pf_qp16", False)
        patch("mla_dec_ws", True), patch("mla_pf_ws", True)
    M = 64
    for bf in (True, False):
        dt = torch.bfloat16 if bf else torch.float32
        p0, p1 = randn(M, 32 * LAT, dtype=dt), randn(M, 32 * LAT, dtype=dt)
        l0, l1 = randn(M, 32, dtype=torch.float32, s=4), randn(M, 32, dtype=torch.float32, s=4)
        l0[::7, ::3] = -math.inf
        l1[::5, ::3] = -math.inf
        o, o32 = torch.empty(M, 32, LAT, dtype=torch.bfloat16, device=dev), torch.empty(M, 32, LAT, device=dev)
        case(f"mla_merge {'bf16' if bf else 'f32'} M{M}", [o, o32],
             lambda m: m.merge(P(p0), P(l0), P(p1), P(l1), 32 * LAT, 32, bf, M, P(o), P(o32)))
    p0, p1 = randn(M, 32 * 256), randn(M, 32 * 256)
    o = torch.empty(M, 32 * 256, dtype=torch.bfloat16, device=dev)
    case(f"mla_merge_v M{M}", [o], lambda m: m.merge_v(P(p0), P(l0), P(p1), P(l1), 32 * 256, 32, M, P(o), 32 * 256))

# ---------------------------------------------------------------------------------------------------------------------
elif eng == "ernie":
    def rows584(n):  # [448 e4m3][64 bf16][7 UE8M0][pad]
        r = torch.zeros(n, 584, dtype=torch.uint8, device=dev)
        r[:, :448] = e4m3(n * 448).view(n, 448)
        r[:, 448:576] = randn(n, 64).view(torch.uint8).view(n, 128)
        r[:, 576:583] = torch.randint(118, 128, (n, 7), device=dev, generator=g, dtype=torch.int32).to(torch.uint8)
        return r

    def rows656(n):  # [512 e4m3][4 fp32 pow2][64 bf16]
        r = torch.zeros(n, 656, dtype=torch.uint8, device=dev)
        r[:, :512] = e4m3(n * 512).view(n, 512)
        sc = torch.pow(2.0, torch.randint(-9, -3, (n, 4), device=dev, generator=g).float())
        r[:, 512:528] = sc.view(torch.uint8).view(n, 16)
        r[:, 528:] = randn(n, 64).view(torch.uint8).view(n, 128)
        return r

    ws = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    for p in ("hca_attn_dec", "hca_attn_tc", "hca_attn_ws", "dsa_attn_ep", "dsa_attn_pf", "dsa_attn_ws", "dsa_attn_fast"):
        patch_known(p, False)  # the base paths (P2001 / P2000 / P2004, P2010 / P2008 / P2005 (retired 12-14) / P2002)
    # HCA: one sequence, 64 rows at 40000 …: 312–313 compressed entries + the 128-row window (2 chunks)
    M, p0, MC = 64, 40000, 400
    meta = torch.tensor([[p0 + i, 0, 0, p0, p0 + M - 1] for i in range(M)], dtype=torch.int32, device=dev)
    ring, comp, rows = rows584(128), rows584(MC), rows584(M)
    q, sink = randn(M, 32, 512), randn(32, dtype=torch.float32)
    o = torch.empty(M, 32, 512, dtype=torch.bfloat16, device=dev)
    mk = (p0 + M) // 128 + 128
    case(f"hca_attn base M{M} @{p0}", [o], lambda m: m.hca(P(q), P(rows), P(meta), P(ring), P(comp), MC, P(sink), M, mk,
                                                           P(o), P(ws), ws.numel() * 4))
    # DSA: 16 rows, lists of local cache rows (≤ 2176, position order), split cache (rank 0's rows)
    M, CTX = 16, 8192
    mla = rows656(CTX)
    lst = torch.zeros(M, 2176, dtype=torch.int32, device=dev)
    cnt = torch.zeros(M, dtype=torch.int32, device=dev)
    for r in range(M):
        n = 2176 if r % 3 else 1500 + 37 * r
        lst[r, :n] = torch.randperm(CTX, device=dev, generator=g)[:n].sort().values.int()
        cnt[r] = n
    meta = torch.tensor([[16000 + i, 0, 0, 16000, 16000 + M - 1] for i in range(M)], dtype=torch.int32, device=dev)
    q, sink = randn(M, 32, 576), randn(32, dtype=torch.float32)
    olat = torch.empty(M, 32, 512, dtype=torch.bfloat16, device=dev)
    case(f"dsa_attn base M{M} final", [olat], lambda m: m.dsa(P(q), P(lst), P(cnt), P(meta), P(mla), CTX, 1, 0, P(sink), M,
                                                              2176, P(olat), P(ws), ws.numel() * 4, 0, 0, 0, 0, 0))
    f32 = torch.empty(M, 2 * 32 + 32 * 512, device=dev)
    case(f"dsa_attn base M{M} part f32", [f32], lambda m: m.dsa(P(q), P(lst), P(cnt), P(meta), P(mla), CTX, 1, 0, P(sink),
                                                                M, 2176, P(olat), P(ws), ws.numel() * 4, P(f32), 0, 0, 0, 0))
    po, lse = torch.empty(M, 32 * 512, dtype=torch.bfloat16, device=dev), torch.empty(M, 32, device=dev)
    case(f"dsa_attn base M{M} part o + lse", [po, lse],
         lambda m: m.dsa(P(q), P(lst), P(cnt), P(meta), P(mla), CTX, 1, 0, P(sink), M, 2176, P(olat), P(ws),
                         ws.numel() * 4, 0, P(po), P(lse), 32 * 512, 32))

# ---------------------------------------------------------------------------------------------------------------------
elif eng == "hy4":
    KR, LD, SLAB = 576, 2048, 16 * 512 + 32
    for M in (4, 12, 128):
        dec = M <= 64
        OLD.dec_step(dec), NEW.dec_step(dec)
        kind = {4: "P2022", 12: "P2026", 128: "P2025"}[M]
        # DSA (32 heads, position split rank M % 2): one sequence at 16000 …, lists of 2048 global positions
        CR = 8192  # local rows a slot
        kv = randn(CR, KR)
        pos0 = 16000
        rows = torch.tensor([[pos0 + i, 0, 0, pos0, pos0 + M - 1] for i in range(M)], dtype=torch.int32, device=dev)
        lst = torch.full((M, LD), -1, dtype=torch.int32, device=dev)
        for r in range(M):
            lst[r, :2040] = torch.randperm(pos0 + r + 1, device=dev, generator=g)[:2040].sort().values.int()
        q, sink = randn(M, 32, KR), randn(32, dtype=torch.float32)
        part = torch.empty(2, M, SLAB, device=dev)
        ws = torch.zeros(NEW.ws_bytes(M, 32, 2304) // 4 + 1, device=dev)  # kAttnMaxList: P2026's area too
        rk = M % 2
        case(f"attn_core {kind} DSA part M{M} rank {rk}", [part],
             lambda m: m.core(P(q), 32, 0, 32, P(sink), P(lst), LD, 0, P(rows), M, P(kv), CR, 0, 2, rk, 0, 0, P(part),
                              P(ws), False))
        # SWA (64 heads, ring 520): final with the sink, exact_p
        R = 520
        ring = randn(R, KR)
        krow = randn(M, KR)
        q, sink = randn(M, 64, KR), randn(64, dtype=torch.float32)
        o, o32 = torch.empty(M, 64, 512, dtype=torch.bfloat16, device=dev), torch.empty(M, 64, 512, device=dev)
        ws = torch.zeros(NEW.ws_bytes(M, 64, 2304) // 4 + 1, device=dev)
        case(f"attn_core {kind} SWA final exact_p M{M}", [o, o32],
             lambda m: m.core(P(q), 64, 0, 64, P(sink), 0, 0, P(krow), P(rows), M, P(ring), R, R, 1, 0, P(o), P(o32), 0,
                              P(ws), True))
    OLD.dec_step(False), NEW.dec_step(False)
    M = 64
    pa, pb = torch.randn(M, SLAB, device=dev, generator=g), torch.randn(M, SLAB, device=dev, generator=g)
    for p in (pa, pb):
        p[:, 16 * 512:16 * 512 + 16] *= 4  # m
        p[:, 16 * 512 + 16:] = p[:, 16 * 512 + 16:].abs() * 50 + 1  # l
    pa[::5, 16 * 512:16 * 512 + 16:3] = -math.inf
    sink = randn(16, dtype=torch.float32)
    o, o32 = torch.empty(M, 16, 512, dtype=torch.bfloat16, device=dev), torch.empty(M, 16, 512, device=dev)
    case(f"attn_merge2 M{M}", [o, o32], lambda m: m.merge2(P(pa), P(pb), P(sink), M, P(o), P(o32)))

# ---------------------------------------------------------------------------------------------------------------------
elif eng == "glm53":
    ROW, PAGE, LD, LAT, QK, REC = 656, 256, 2048, 512, 576, 16448
    SLOTS, CTX, PF, QBF = 2, 4096, 1, 0
    PAGES = CTX // PAGE
    rows = torch.zeros(SLOTS * PAGES, PAGE, ROW, dtype=torch.uint8, device=dev)  # [512 e4m3][4 fp32 pow2][64 bf16]
    n = SLOTS * CTX
    rows.view(n, ROW)[:, :512] = e4m3(n * 512).view(n, 512)
    sc = torch.pow(2.0, torch.randint(-9, -3, (n, 4), device=dev, generator=g).float())
    rows.view(n, ROW)[:, 512:528] = sc.view(torch.uint8).view(n, 16)
    rows.view(n, ROW)[:, 528:] = randn(n, 64).view(torch.uint8).view(n, 128)
    perm = torch.randperm(SLOTS * PAGES, device=dev, generator=g).view(SLOTS, PAGES)  # pages in a random order
    full = (rows.data_ptr() + perm.long() * PAGE * ROW).contiguous()

    def table(split, rank):  # the table a rank sees: its own pages (page % split == rank), 0 elsewhere
        own = (torch.arange(PAGES, device=dev) % split == rank)[None]
        return torch.where(own, full, torch.zeros_like(full)).contiguous()

    ws = torch.zeros(NEW.ws_bytes(), dtype=torch.uint8, device=dev)
    # (form, slot, first position, rows): prompt rows at positions < 2048 list every earlier token and themselves
    for form, slot, p0, M in (("gathered", 0, 0, 1024), ("gathered", 0, 1024, 1024), ("gathered", 1, 0, 64),
                              ("gathered", 1, 1947, 101), ("split r0", 0, 0, 1024), ("split r1", 0, 0, 1024),
                              ("split r0", 1, 1024, 1024)):
        pos = torch.arange(p0, p0 + M, device=dev, dtype=torch.int32)
        lst = torch.arange(LD, device=dev, dtype=torch.int32)[None].repeat(M, 1)
        lst[lst > pos[:, None]] = -1
        cnt = (pos + 1).contiguous()
        rw = torch.stack([torch.full_like(pos, slot), pos], 1).contiguous()
        if form == "gathered":  # 16 heads over every key → o
            H, split, rank = 16, 1, 0
            q = randn(M, H, QK, s=0.6)
            o = torch.empty(M, H * LAT, dtype=torch.bfloat16, device=dev)
            tab, outs = table(1, 0), [o]
            args = (P(q), H, H * QK, 0, P(lst), LD, P(cnt), P(rw), M, P(tab), PAGES, 1, 0, 0, 0, 0, P(o), H * LAT)
        else:  # 64 heads over this rank's pages → the four owners' records
            H, split, rank = 64, 4, int(form[-1])
            q = randn(M, H, QK, s=0.6)
            x = torch.empty(M, 4 * REC, dtype=torch.uint8, device=dev)
            tab, outs = table(4, rank), [x]
            args = (P(q), H, H * QK, 16 * QK, P(lst), LD, P(cnt), P(rw), M, P(tab), PAGES, 4, rank, P(x), 4 * REC, REC,
                    0, 0)
        case(f"mla_attn kPrefill bf16 Q/P {form} H{H} M{M} @{p0}", outs, lambda m: m.attn(*args, P(ws), PF, QBF))

print(f"[latent] {eng}: {'all same' if not bad else 'DIFF: ' + ', '.join(bad)}")
sys.exit(1 if bad else 0)
