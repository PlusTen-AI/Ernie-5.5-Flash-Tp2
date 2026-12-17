#!/usr/bin/env python3
"""lib_check.py — the common kernel libraries against a pinned common revision, bit for bit, without weights: every
library path that has a test binding runs on synthetic inputs (fixed seeds) in two builds — this tree, and the same
engine on the base revision's common layer (--base, default the newest common-* tag) — one process each, and every case's outputs
are compared by sha256: with the common patches at their defaults, and once with all of them off (P001–P999 on by
default switched off through XX_PATCHES; the format GEMM's prefill / glu switches off too). Both builds use this
tree's bindings (tests/bind) and ext.py — only the library sources (engine/src) are each tree's — so a call the base
has is run there whatever binding was added since. A common change is checked here before an engine pinned to the
base moves its pin (no weights, one GPU; the two builds ~2.5 min on a GB10).
  Mac, in a dev export of any engine:   python3 engine/tests/lib_check.py --agent <name> [--base <rev>]
      = --prep (scratch/lib_check/<rev>: tools/export.sh <this model> --common <rev>, this tree's tests/bind and ext.py
        laid over it), then tools/agent.sh <name> --gpu python3 engine/tests/lib_check.py --base <rev>
  node (dev container, after --prep):  python3 engine/tests/lib_check.py [--base <rev>] [--only linear,gemm,idxsel,exl3,exl3d,ihc,mhc]
      [--build: compile both builds only]
Cases (each in both patch states):
  linear  kernels/linear (tests/bind/tune.cpp): bf16, MXFP8 W8A16, bf16 + the P013 12-bit copy, the 12-bit copy only
          (P098) on four shapes (split 1, K splits incl. 5 and 8) at M 1 / 8 / 32 / 64 / 128 / 4096, bf16 and fp32 out;
          NVFP4 copies (lin_make_nvfp4, fmt_nvfp4.cuh's dequant) at M 1 – 64; P114 pairs (bf16, MXFP8) at M ≤ 64;
          parts (P671 / P670) at M 1 – 4096; the INT8 copy where the tree has it
  gemm    kernels/gemm (tests/bind/gemmlib.cpp): FP8 block (fp32 / power-of-two scales) and MXFP8 W8A8, five shapes
          (multi-part, three weights a call), epilogues bf16 / fp32 / add / glu / gluq, dec kind M 1 / 8 / 32 / 64 / 128,
          prefill M 128 / 4096, a pre-quantized activation, gemm_act_quant
  idxsel  kernels/idxsel (tests/bind/idxsel.cpp): both rules, two ranks — dense + merge tree, prefix (cap 3072 / 16,
          first level given), sampled k_t0 / k_t0s (app 0 / 1), k_csel / k_csels, the final merges
  exl3    kernels/expert fmt_exl3.cuh, mul1 codebook (tests/bind/exl3lib.cpp): K 3 / 3.5 / 4 tile pairs plain and
          P2712-interleaved — decode fragments, rot128, the MMA chain, finish_store fp32 / bf16; state / dq4 / dq2x2
          at K 3 / 4
  exl3d   kernels/exl3 (exl3_dense.h, tests/bind/exl3d.cpp + exl3d_k.cu): the dense EXL3 linear (mul1) at K 5 / 6 / 8 —
          dec kind M 1 / 8 / 32 / 128, prefill M 1 / 200 / 4096, fp32 / bf16 / acc, no workspace, xh and W', the pair
          / epilogue entries (K 8 M 8, K 5 M 32), an output row stride (ldy 2·out); "off" = every Exl3Model switch off
          (the base paths). A tree without the library (bases before it) builds and runs nothing for it: its cases
          are "new, no base"
  ihc     kernels/mhc ihc_lib.cuh (tests/bind/ihclib.cpp + ihclib_k.cu): the iHC boundary under Hy4's policy shape (D 3072,
          ε 1e-5) — sublayer pre <8> with / without the post step, the head <4>: base k_stats + k_finish at T 1 / 6 / 64 /
          65 / 300 / 4096, onepass (P2410) at T 65 / 300 / 4096, dec (P2411) at T 1 / 6 / 24 / 64, dec + norm (P2412) at
          T 1 / 6 / 64; the post step alone (k_post, dec::post). The schedules are called directly (no patch switch),
          so both patch states run the same calls
  mhc     kernels/mhc mhc_lib.cuh (tests/bind/mhcfam.cpp + mhcfam_k.cu): the mHC boundary under fixed policies of each
          engine shape — e55 (H 4096, fp32 fn, ERNIE's factor and collapse), g53 (H 4096, bf16 fn, GLM's), dsv41 (H 5120,
          pre from the previous mixer: "new, no base" against a common from before the shape was a policy member) — modes 0–3 × base (M 1 / 6 / 40 / 130
          / 300), chunk_rows (rb 128 at M 1 / 6 / 24 / 40 / 130, early chunk, R 8, rb 16, row ranges), pf NB 1 / 2,
          pf2 NB 2 / 4 (+ discard, row ranges) at M 37 / 300, each schedule also in its cpa form (P2417's argument);
          dsv41 also pre in place, the tail (post + collapse + ol, post alone, collapse alone) and stream_mean. Called
          directly (no patch switch)
Exit 1 when a case differs (or is missing in this tree, or a build fails); paths new since the base are listed."""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.dirname(HERE)          # engine/
TREE = os.path.dirname(ENG)          # the export (repo root)
FAMS = ("linear", "gemm", "idxsel", "exl3", "exl3d", "ihc", "mhc")
BUILD = {  # family → (binding, engine-relative sources): the same lists as the family's own test / tools/tune.py
    "linear": ("tune", ["src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"]),
    "gemm": ("gemmlib", ["tests/bind/gemmlib_inst.cu", "src/core/weights.cc"]),
    "idxsel": ("idxsel", ["tests/bind/idxsel_k.cu"]),
    "exl3": ("exl3lib", ["tests/bind/exl3lib_k.cu"]),
    "exl3d": ("exl3d", ["tests/bind/exl3d_k.cu"]),
    "ihc": ("ihclib", ["tests/bind/ihclib_k.cu"]),
    "mhc": ("mhcfam", ["tests/bind/mhcfam_k.cu"]),
}
LIB = {"exl3d": "kernels/exl3/exl3_dense.h", "ihc": "kernels/mhc/ihc_lib.cuh"}  # a family whose library a base may not have yet (then: skipped there)
# library paths this tool does not run, and where they are checked (printed with every run)
ELSEWHERE = [
    ("kernels/expert fmt_nvfp4_a4 (W4A4) + pair_chain, kernels/moe_common (route / top-k / plan / chain / sync)",
     "the engines' MoE bindings: test_moe_common.py --engine glm|ernie|hy4 --old <export on the base> --new ."),
    ("kernels/latent", "the engine's attention cores: test_latent.py --old scratch/lib_check/<rev> (GLM, ERNIE, HY4)"),
    ("kernels/mhc hc_lib (gated HC; mhc_lib, ihc_lib: the mhc / ihc families here)",
     "no common case (the gated-HC engine's own checks); test_mhc.py --fam all: mhc_lib against the official op"),
    ("kernels/delta", "the engine's gdn / kda family: test_delta.py --old <base engine/src> (GLM, Qwen)"),
    ("kernels/sample", "test_sample.py + test_penalty.py + test_strict.py (against references, not vs the base; "
     "tools/common_check.sh unit)"),
    ("kernels/comm + core/comm (all-reduce, gathers)", "TP2 only: test_comm.py --parts bits (tools/common_check.sh tp2), "
     "test_comm.cu, test_ring.cu"),
    ("core frame (program, cache, lanes, misc)", "test_frame.py, the fake engine (eager == derived, not vs the base)"),
]
# tree features new since the base (file under engine/src, token): reported as "new, no base" when only this tree has them
FEATURES = [
    ("INT8 copy (kInt8Both / kInt8Only, lin_forward_q8): test_lin_int8.py", "kernels/linear/linear.h", "kInt8Both"),
    ("EXL3 mcg codebook: Inkling's test_moe.py", "kernels/expert/fmt_exl3.cuh", "kMcg"),
    ("EXL3 K 2 tiles (Tile<4>): Inkling's test_moe.py", "kernels/expert/fmt_exl3.cuh", "struct Tile<4, CB>"),
    ("EXL3 expert groups (Grp): Inkling's test_moe.py", "kernels/expert/fmt_exl3.cuh", "struct Grp"),
]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--base", default="", help="the plus revision (tag / commit) whose common layer is the base (default: "
                "the newest common-* tag of the plus tree; on a node, the one base tree --prep wrote)")
ap.add_argument("--only", default="", help="comma list of " + ", ".join(FAMS))
ap.add_argument("--build", action="store_true", help="compile both builds only")
ap.add_argument("--prep", action="store_true", help="Mac: write the base tree (scratch/lib_check/<rev>)")
ap.add_argument("--agent", default="", help="Mac: --prep, then this run through tools/agent.sh <name> --gpu")
ap.add_argument("--plus", default="", help="Mac: the plus tree (default: the git tree this export is under)")
ap.add_argument("--side", choices=["base", "new"], help=argparse.SUPPRESS)
ap.add_argument("--off", action="store_true", help=argparse.SUPPRESS)
ap.add_argument("--out", default="", help=argparse.SUPPRESS)
a = ap.parse_args()


def default_base():
    """the newest common-* tag of the plus tree this export is under (Mac); else (a node: no git tree) the one base tree
    --prep wrote under scratch/lib_check"""
    plus = a.plus or subprocess.run(["git", "-C", TREE, "rev-parse", "--show-toplevel"], capture_output=True,
                                    text=True).stdout.strip()
    if plus:
        tags = subprocess.run(["git", "-C", plus, "tag", "-l", "common-*", "--sort=-v:refname"], capture_output=True,
                              text=True).stdout.split()
        if tags:
            return tags[0]
    d = os.path.join(TREE, "scratch", "lib_check")
    have = sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))) if os.path.isdir(d) else []
    if len(have) == 1:
        return have[0]
    raise SystemExit(f"[lib_check] no --base: no plus git tree here and {len(have)} base trees in {d} — pass --base <rev>")


if not a.base and not a.side:
    a.base = default_base()
ONLY = [f for f in (a.only.split(",") if a.only else FAMS) if f]
bad = sorted(set(ONLY) - set(FAMS))
if bad:
    raise SystemExit(f"--only: {', '.join(bad)} (families: {', '.join(FAMS)})")


def base_dir(rev):
    return os.path.join(TREE, "scratch", "lib_check", re.sub(r"[^A-Za-z0-9._-]", "_", rev))


def toml_str(path, key):
    m = re.search(rf'^{key}\s*=\s*"([^"]*)"', open(path).read(), re.M)
    return m.group(1) if m else ""


# ---- Mac: the base tree ---------------------------------------------------------------------------------------------
def prep(rev):
    plus = a.plus or subprocess.run(["git", "-C", TREE, "rev-parse", "--show-toplevel"], capture_output=True,
                                    text=True).stdout.strip()
    if not plus or not os.path.isfile(os.path.join(plus, "tools", "export.sh")):
        raise SystemExit("[lib_check] not inside the plus tree (an export under plus/out/): pass --plus <plus tree>")
    short = toml_str(os.path.join(TREE, "plus.toml"), "short")
    md = os.path.join(plus, "models")
    model = next((d for d in sorted(os.listdir(md)) if d != "_template" and os.path.isfile(os.path.join(md, d, "plus.toml"))
                  and toml_str(os.path.join(md, d, "plus.toml"), "short") == short), "")
    if not model:
        raise SystemExit(f"[lib_check] no models/*/plus.toml with short = {short} in {plus}")
    dst = base_dir(rev)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    r = subprocess.run([os.path.join(plus, "tools", "export.sh"), model, dst, "--common", rev], capture_output=True,
                       text=True)
    if r.returncode:
        raise SystemExit(f"[lib_check] export of {model} on {rev} failed:\n{r.stderr.strip()}")
    for f in os.listdir(os.path.join(HERE, "bind")):  # this tree's harness over the base's library sources
        shutil.copy2(os.path.join(HERE, "bind", f), os.path.join(dst, "engine", "tests", "bind", f))
    shutil.copy2(os.path.join(HERE, "ext.py"), os.path.join(dst, "engine", "tests", "ext.py"))
    commit = subprocess.run(["git", "-C", plus, "rev-parse", "--short", f"{rev}^{{commit}}"], capture_output=True,
                            text=True).stdout.strip()
    with open(os.path.join(dst, "lib_check.json"), "w") as f:
        json.dump({"rev": rev, "commit": commit, "model": model}, f)
    print(f"[lib_check] base tree: {os.path.relpath(dst, TREE)} — models/{model} on {rev} ({commit}), "
          f"this tree's tests/bind + ext.py")


# ---- one build's cases (--side) -------------------------------------------------------------------------------------
def side():
    root = base_dir(a.base) if a.side == "base" else TREE
    sys.path.insert(0, os.path.join(root, "engine", "tests"))
    import ext  # noqa: E402  (that tree's: its ROOT, this tree's code)
    import torch  # noqa: E402
    dev = "cuda"
    res = {}

    def has(path, token=None):
        p = os.path.join(root, "engine", "src", path)
        return os.path.exists(p) and (token is None or token in open(p).read())

    def blog(fam):
        return os.path.join(ext.CACHE, f"lib_check-{fam}.log")

    def load(fam):
        b, srcs = BUILD[fam]
        return ext.load(b, srcs, log=blog(b))

    absent = [f for f in ONLY if f in LIB and not has(LIB[f])]
    if a.build:
        for fam in ONLY:
            if fam in absent:
                print(f"[lib_check] {a.side}: {fam} not in this tree (new, no base) — not built")
                continue
            t = time.time()
            try:
                load(fam)
            except Exception as e:  # noqa: BLE001
                print(f"[lib_check] {a.side}: {fam} build FAILED: {str(e).splitlines()[-1] if str(e) else e} · log "
                      f"{blog(BUILD[fam][0])}")
                sys.exit(1)
            print(f"[lib_check] {a.side}: {fam} built · {time.time() - t:.0f} s")
        return

    def put(name, out):
        if name in res:
            raise SystemExit(f"case name twice: {name}")
        h = hashlib.sha256()
        for t in (out if isinstance(out, (list, tuple)) else [out]):
            t = t.detach().contiguous()
            h.update(f"{tuple(t.shape)} {t.dtype}".encode())
            h.update(t.view(torch.uint8).cpu().numpy().tobytes())
        res[name] = h.hexdigest()

    def seed(tag):
        s = zlib.crc32(tag.encode())
        torch.manual_seed(s)
        return torch.Generator().manual_seed(s)

    # ---- linear ----
    def linear():
        LM = load("linear")
        BF, MX = 0, 1
        NONE, P12, P12ONLY, I8, I8ONLY = 0, 1, 2, 3, 4
        int8 = has("kernels/linear/linear.h", "kInt8Both")
        MS = (1, 8, 32, 64, 128, 4096)
        e = torch.empty(0, dtype=torch.uint8)

        def mx(g, n, k):
            w = torch.randint(0, 256, (n, k), dtype=torch.uint8, generator=g)
            w[(w & 0x7F) == 0x7F] -= 1  # no e4m3 NaN
            return w, torch.randint(115, 123, (n, k // 32), dtype=torch.uint8, generator=g)

        for n, k in ((4096, 4096), (512, 8192), (256, 16384), (48, 2560)):
            sh = f"n{n} k{k}"
            g = seed(f"linear {sh}")
            ws = [(torch.randn(n, k, generator=g) * 0.02).bfloat16() for _ in range(3)]
            wm, sm = mx(g, n, k)
            wm2, sm2 = mx(g, n, k)
            x = torch.randn(4096, k, device=dev).bfloat16()
            lins = {"bf16": LM.make(BF, ws[0].view(torch.uint8), e, k, 0, NONE),
                    "mxfp8": LM.make(MX, wm, sm, k, 0, NONE),
                    "bf16+p013": LM.make(BF, ws[0].view(torch.uint8), e, k, 0, P12),
                    "p013-only": LM.make(BF, ws[0].view(torch.uint8), e, k, 0, P12ONLY)}
            if int8:
                lins["int8+bf16"] = LM.make(BF, ws[0].view(torch.uint8), e, k, 0, I8)
                lins["int8-only"] = LM.make(BF, ws[0].view(torch.uint8), e, k, 0, I8ONLY)
            for lab, h in lins.items():
                for M in MS:
                    for f32 in (False, True):
                        put(f"linear {lab} {sh} split {LM.info(h)[2]} M {M} {'fp32' if f32 else 'bf16'}",
                            LM.run([h], x, M, f32))
                if lab == "int8+bf16":
                    for M in (128, 4096):
                        put(f"linear int8 q8-forced {sh} M {M}", LM.run_q8(h, x, M, False))
            hn = LM.make_nvfp4(ws[0])
            for M in (1, 8, 32, 64):
                for f32 in (False, True):
                    put(f"linear nvfp4 {sh} M {M} {'fp32' if f32 else 'bf16'}", LM.run([hn], x, M, f32))
            if n == 512:  # P114 pairs (fp32), parts (bf16)
                pb = [lins["bf16"], LM.make(BF, ws[1].view(torch.uint8), e, k, 0, NONE)]
                pm = [lins["mxfp8"], LM.make(MX, wm2, sm2, k, 0, NONE)]
                for M in (1, 8, 32, 64):
                    put(f"linear pair bf16 {sh} M {M}", LM.run(pb, x, M, True))
                    put(f"linear pair mxfp8 {sh} M {M}", LM.run(pm, x, M, True))
            if n in (512, 256):
                pp = [lins["bf16"]] + [LM.make(BF, w.view(torch.uint8), e, k, 0, NONE) for w in ws[1:]]
                for M in (1, 8, 32, 128, 4096):
                    put(f"linear parts x3 {sh} split {LM.info(pp[0])[2]} M {M}", LM.run(pp, x, M, False))

    # ---- gemm ----
    def gemm():
        GM = load("gemm")
        on = not a.off
        GM.set_model(10.0, on, on, on, on)
        FB, A8, E8 = 2, 3, 4
        DEC, PF = 0, 1
        BF16, F32, ADD, GLU, GLUQ = 0, 1, 2, 3, 4
        E4 = torch.float8_e4m3fn
        RUNS = ((DEC, 1), (DEC, 8), (DEC, 32), (DEC, 64), (DEC, 128), (PF, 128), (PF, 4096))
        SHAPES = [("q_a+kv_a", [[1536, 512]], 4096, [BF16]), ("o", [[4096]], 8192, [BF16, ADD]),
                  ("q_b", [[8192]], 1536, [F32]), ("q+k+v", [[1024], [1024], [1024]], 2048, [BF16]),
                  ("gate_up", [[4096]], 4096, [GLU, GLUQ])]

        def make_w(fmt, parts, k, glu):  # random weights quantized the format's way (as test_gemmlib.py)
            n = sum(parts)
            w = torch.randn(n, k, device=dev) * 0.02
            if fmt == A8:
                gr = w.view(n, k // 32, 32)
                sb = (torch.ceil(torch.log2(gr.abs().amax(-1).clamp(min=2.0 ** -100) / 448)) + 127).clamp(0, 254)
                q = (gr / torch.exp2(sb - 127)[..., None]).clamp(-448, 448).to(E4)
                qb, sc = q.view(n, k).view(torch.uint8).cpu(), [sb.to(torch.uint8).cpu()]
            else:
                qs, sc, r0 = [], [], 0
                for p in parts:
                    gr = w[r0:r0 + p].view(p // 128, 128, k // 128, 128)
                    amax = gr.abs().amax((1, 3)).clamp(min=2.0 ** -100)
                    s = amax / 448 if fmt == FB else torch.exp2(torch.ceil(torch.log2(amax / 448)))
                    qs.append((gr / s[:, None, :, None]).clamp(-448, 448).to(E4).view(p, k))
                    sc.append(s.float().cpu())
                    r0 += p
                qb = torch.cat(qs).view(torch.uint8).cpu()
            return GM.make(fmt, qb, sc, parts, glu, 0)

        for fname, fmt in (("fp8b", FB), ("mxfp8-a8", A8), ("fp8-e8", E8)):
            for name, wparts, k, epis in SHAPES:
                epis = [BF16] if fmt == E8 and GLU in epis else epis  # (e8b: no SwiGLU epilogue)
                seed(f"gemm {fname} {name}")
                glu = 1 if GLU in epis else 0
                hs = [make_w(fmt, p, k, glu) for p in wparts]
                x = torch.randn(4096, k, device=dev).bfloat16()
                n0 = sum(wparts[0])
                ee = torch.randn(4096, n0, device=dev).bfloat16()
                for epi in epis:
                    for kind, M in RUNS:
                        put(f"gemm {fname} {name} epi {epi} {('dec', 'prefill')[kind]} M {M}",
                            GM.run(kind, hs, [epi] * len(hs), x[:M].contiguous(), M,
                                   e=ee[:M].contiguous() if epi == ADD else None))
                if name == "o":
                    for kind, M in ((DEC, 8), (PF, 4096)):
                        q, qs = GM.act_quant(x[:M].contiguous(), fmt)
                        put(f"gemm {fname} {name} quantized act {('dec', 'prefill')[kind]} M {M}",
                            GM.run(kind, hs, [BF16], x[:M].contiguous(), M, q=q, qs=qs))
                    put(f"gemm {fname} act_quant M 4096 k {k}", GM.act_quant(x, fmt))
                for h in hs:
                    GM.release(h)

    # ---- idxsel ----
    def idxsel():
        m = load("idxsel")
        NR, M = 2, 7
        RULES = {0: dict(top=512, own=False, dense=True), 1: dict(top=511, own=True, dense=False)}
        SEQS = [(0, 70000, 0, 3), (1, 5000, 3, 2), (2, 1500, 5, 1)]  # slot, pos0, row0, n; row 6: padding

        def pos(row):
            return next((p0 + row - r0 for _, p0, r0, n in SEQS if r0 <= row < r0 + n), -1)

        def pools(R, p):
            return 0 if p < 0 else (p if R["own"] else p + 1) // 4

        def lcount(U, r):
            P, rem = U >> 6, U & 63
            return 64 * ((P - r + NR - 1) // NR if P > r else 0) + (rem if P % NR == r else 0)

        def ul(R, p, r):
            U = pools(R, p)
            return 0 if R["dense"] and U <= R["top"] else lcount(U, r)

        def glob(i, r):
            return (((i >> 6) * NR + r) << 6) | (i & 63)

        def okey_to_float(k):
            return (k ^ 0x80000000) if k & 0x80000000 else (~k & 0xFFFFFFFF)

        def tens(rows, ld):
            t = torch.zeros(len(rows), ld, dtype=torch.int64)
            for i, ks in enumerate(rows):
                if ks:
                    t[i, :len(ks)] = torch.tensor([v - (1 << 32) if v >= 1 << 31 else v for v in ks], dtype=torch.int64)
            return t.to(torch.int32).to(dev)

        rnd = random.Random(zlib.crc32(b"idxsel"))
        UMAX = max(pools(RULES[0], pos(r)) for r in range(M)) + 1
        KEYS = []
        for row in range(M):
            if row % 3 == 0:
                ks = [0xC0000000] * UMAX
            elif row % 3 == 1:
                ks = [0x80000000 + rnd.randrange(40) for _ in range(UMAX)]
            else:
                ks = []
                while len(ks) < UMAX:
                    v = rnd.randrange(1 << 32)
                    if v != 0x7FFFFFFF and (okey_to_float(v) >> 23) & 0xFF != 0xFF:
                        ks.append(v)
            KEYS.append(ks)
        seqs = torch.tensor([list(s) for s in SEQS], dtype=torch.int32, device=dev)
        for rule, R in RULES.items():
            cands = []
            for r in range(NR):
                tag = f"idxsel rule {rule} rank {r}"
                lg = [[glob(i, r) for i in range(ul(R, pos(row), r))] for row in range(M)]
                lk = [[KEYS[row][g] for g in gs] for row, gs in enumerate(lg)]
                nmax = max(len(v) for v in lk)
                ld = max(4, (nmax + 255) // 256 * 256)
                out = m.dense(rule, tens([[okey_to_float(v) for v in x] for x in lk], ld).view(torch.float32), seqs, r,
                              NR, max(1, (nmax + 8191) // 8192))
                put(f"{tag} dense", out)
                cands.append(out)
                Lk = tens(lk, ld)
                for cap, hist in ((3072, False), (16, False), (3072, True)):
                    gh = torch.empty(0, dtype=torch.int32, device=dev)
                    if hist:
                        gh = torch.zeros(M, 2048, dtype=torch.int32)
                        for row, x in enumerate(lk):
                            for v in x:
                                gh[row, v >> 21] += 1
                        gh = gh.to(dev)
                    put(f"{tag} prefix cap {cap}{' hist' if hist else ''}", m.dsel(rule, Lk, seqs, r, NR, cap, gh))
                st = 4
                sk = [[x[i] for i in range(len(x)) if (i >> 6) % st == 0] for x in lk]
                Ls = tens(sk, max(4, (max(len(x) for x in sk) + 3) // 4 * 4))
                ldc = (nmax + 3) // 4 * 4
                T0 = None
                for prefix in (False, True):
                    for app in (0, 1):
                        ck = torch.zeros(M, ldc, dtype=torch.int32, device=dev)
                        cg = torch.zeros(M, ldc, dtype=torch.int32, device=dev)
                        t0, cnt = m.t0(rule, prefix, Ls, seqs, r, NR, st, ck, cg, app)
                        c = cnt.cpu().tolist()  # appended candidates in any order (atomics): sorted per row
                        app_rows = [sorted(zip(ck[i, :c[i]].cpu().tolist(), cg[i, :c[i]].cpu().tolist())) for i in range(M)]
                        put(f"{tag} {'k_t0s' if prefix else 'k_t0'} app {app}",
                            [t0, cnt, torch.tensor([v for row in app_rows for p in row for v in p], dtype=torch.int64)])
                        if T0 is None:
                            T0 = [v & 0xFFFFFFFFFFFFFFFF for v in t0.cpu().tolist()]
                # candidates: every item ≥ the row's T0 (k64 = key << 32 | ~g), in index order
                cs = [[(k, g) for k, g in zip(lk[i], lg[i]) if ((k << 32) | (~g & 0xFFFFFFFF)) >= T0[i]] for i in range(M)]
                ck2, cg2 = tens([[k for k, _ in x] for x in cs], ldc), tens([[g for _, g in x] for x in cs], ldc)
                cn2 = torch.tensor([len(x) for x in cs], dtype=torch.int32, device=dev)
                for pc in (False, True):
                    put(f"{tag} {'k_csels' if pc else 'k_csel'}", m.csel(rule, pc, ck2, cg2, cn2, seqs, r, NR))
            cand = torch.stack(cands)
            for two in (False, True):
                put(f"idxsel rule {rule} merge {'k_merge2' if two else 'k_merge final'}", m.merge(rule, two, cand, seqs))

    # ---- exl3 ----
    def exl3():
        X = load("exl3")
        K, N = 1024, 256
        g = seed("exl3")

        def words(n):
            return torch.randint(0, 1 << 32, (n,), dtype=torch.int64, generator=g).to(torch.int32).to(dev)

        x = torch.randn(16, K, generator=g).bfloat16().to(dev)
        suh, svh = torch.randn(K, generator=g).half().to(dev), torch.randn(N, generator=g).half().to(dev)
        for k2, lab in ((6, "K 3"), (7, "K 3.5"), (8, "K 4")):
            w = words(K // 16 * N // 32 * 2 * X.words(k2))
            for il in (False, True):
                for f32 in (False, True):
                    put(f"exl3 mul1 {lab} {'interleaved' if il else 'plain'} pairs {'fp32' if f32 else 'bf16'}",
                        X.gemm(k2, il, f32, w, x, suh, svh))
        for k in (3, 4):
            t = words(64 * 8 * k).view(64, 8 * k)
            for form, lab in ((0, "state+mul1"), (1, "dq4"), (2, "dq2x2")):
                put(f"exl3 mul1 K {k} {lab}", X.ref(k, t, form))

    # ---- exl3d (the dense EXL3 linear) ----
    def exl3d():
        X = load("exl3d")
        X.set_model([not a.off] * 13)  # Exl3Model: all on (the defaults) / all off (the base paths)
        X.init()
        DEC, PF = 0, 1

        def mat(tag, k, n, bits):
            g = seed(f"exl3d {tag}")
            tr = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int32, generator=g)
            return (tr.to(torch.int16).to(dev), (torch.randn(k, generator=g) * 0.5).half().to(dev),
                    (torch.randn(n, generator=g) * 0.05).half().to(dev))

        for name, k, n, bits in (("wqkv", 8192, 2560, 5), ("wo", 2048, 8192, 6), ("k8", 8192, 2048, 8)):
            W = mat(name, k, n, bits)
            g = seed(f"exl3d {name} x")
            x = torch.randn(4096, k, generator=g).bfloat16().to(dev)
            y0 = torch.randn(32, n, generator=g).to(dev)
            lab = f"exl3d {name} K {bits} {k}→{n}"
            for kind, ms in ((DEC, (1, 8, 32, 128)), (PF, (1, 200, 4096))):
                for M in ms:
                    for mode in (0, 1):
                        put(f"{lab} {('dec', 'prefill')[kind]} M {M} {('fp32', 'bf16')[mode]}",
                            X.linear(*W, x[:M], kind, mode))
            put(f"{lab} dec M 32 acc", X.linear(*W, x[:32], DEC, 2, y0=y0))
            put(f"{lab} dec M 8 no workspace", X.linear(*W, x[:8], DEC, 0, False))
            put(f"{lab} xh, W'", [X.rotate(*W, x[:16]), X.reconstruct(*W, 0)])
            for kind, M in ((DEC, 8), (DEC, 32), (PF, 200)):  # output row stride 2n, the window at n
                put(f"{lab} {('dec', 'prefill')[kind]} M {M} ldy", X.linear(*W, x[:M], kind, 1, ldy=2 * n, off=n))
        for bits, M, k, n in ((8, 8, 8192, 2048), (5, 32, 8192, 2560)):
            A, B = mat(f"pair a {bits}", k, n, bits), mat(f"pair b {bits}", k, n, bits)
            g = seed(f"exl3d pair {bits} x")
            x = torch.randn(M, k, generator=g).bfloat16().to(dev)
            y0 = torch.randn(M, n, generator=g).to(dev)
            for op, nm in ((0, "linear2"), (1, "silu"), (2, "round"), (3, "acc_bf16")):
                put(f"exl3d pair K {bits} M {M} {nm}", X.pair(op, list(A), list(B), x, DEC, y0=y0))

    # ---- ihc ----
    def ihc():
        m = load("ihc")
        D = m.hidden()
        Q = 4 * D
        g = seed("ihc")

        def bf(*shape, s=1.0):
            return (torch.randn(*shape, generator=g) * s).bfloat16().to(dev)

        def mixer(nm):  # fn ~ hc_fn's spread (mix · rstd ≈ O(1)), base / scales so the sigmoids stay off their ends
            fn = (torch.randn(nm, Q, generator=g) * 0.01).to(dev)
            sb = torch.cat([torch.randn(nm, generator=g) * 0.5, torch.rand(2, generator=g) + 0.5]).to(dev)
            return fn, sb, bf(D, s=0.1) + 1

        e = torch.empty(0, device=dev)
        eb = e.bfloat16()
        Tmax = 4096
        R0, Y0, Z0 = bf(Tmax, 4, D), bf(Tmax, D), bf(Tmax, D, s=3.0)
        P0 = (torch.rand(Tmax, 4, generator=g) * 2).to(dev)
        zw = bf(D, s=0.1) + 1
        SCHED = {0: ("base", (1, 6, 64, 65, 300, 4096)), 1: ("onepass", (65, 300, 4096)), 2: ("dec", (1, 6, 24, 64)),
                 3: ("dec+norm", (1, 6, 64))}
        for nm, lab in ((8, "pre"), (4, "head")):
            fn, sb, nw = mixer(nm)
            for sc, (sname, Ts) in SCHED.items():
                if sc == 3 and nm == 4:
                    continue
                for T in Ts:
                    R = R0[:T].contiguous()
                    for withy in ((True,) if sc == 3 else (False, True)):
                        y = (Z0 if sc == 3 else Y0)[:T].contiguous() if withy else eb
                        p = P0[:T].contiguous() if withy else e
                        put(f"ihc {lab} {sname} T {T} {'post' if withy else 'no post'}",
                            m.run(sc, nm, fn, sb, nw, R, y, zw if sc == 3 else eb, p))
        for sc, sname, Ts in ((0, "k_post", (1, 300, 4096)), (2, "dec::post", (1, 6, 64))):
            for T in Ts:
                put(f"ihc post {sname} T {T}", m.post(sc, R0[:T].contiguous(), Y0[:T].contiguous(), P0[:T].contiguous()))

    # ---- mhc ----
    def mhc():
        m = load("mhc")
        names = ("e55", "g53", "dsv41")  # tests/bind/mhcfam_k.cu's order
        m.reserve(4096)
        e = torch.empty(0, device=dev)
        SCHED = [  # (label, sched, arg, flags, rows force, Ms, ranges)
            ("base", 0, 0, 0, 0, (1, 6, 40, 130, 300), None),
            ("chunk_rows rb 128", 1, 128, 1, 0, (1, 6, 24, 40, 130), None),
            ("chunk_rows rb 128 early chunk", 1, 128, 3, 0, (6,), None),
            ("chunk_rows rb 128 R 8", 1, 128, 1, 8, (24,), None),
            ("chunk_rows rb 16", 1, 16, 0, 0, (40, 300), None),
            ("chunk_rows rb 128 rows 0+37 37+54", 1, 128, 1, 0, (91,), [0, 37, 37, 54]),
            ("pf NB 1", 2, 1, 0, 0, (37, 300), None),
            ("pf NB 2", 2, 2, 0, 0, (37, 300), None),
            ("pf2 NB 2", 3, 2, 0, 0, (37, 300), None),
            ("pf2 NB 4", 3, 4, 0, 0, (300,), None),
            ("pf2 NB 4 discard", 3, 4, 1, 0, (37, 300), None),
            ("pf2 NB 4 discard rows 0+100 100+200", 3, 4, 1, 0, (300,), [0, 100, 100, 200]),
        ]
        for p in range(m.policies()):
            pol = m.policy(p)
            fn_f32, from_r, H, pprev = bool(pol[0]), bool(pol[8]), int(pol[9]), bool(pol[10])
            D, nm = 4 * H, names[p]
            g = seed(f"mhc {nm}")

            def mk(broadcast):
                fn = torch.randn(24, D, generator=g) / (D ** 0.5 / 2)
                if not fn_f32:
                    fn = fn.bfloat16().float()
                return m.upload(p, fn, torch.randn(24, generator=g) / 5, torch.randn(3, generator=g) / 3,
                                (1.0 + 0.2 * torch.randn(H, generator=g)).bfloat16(), broadcast)

            hm, hb = mk(False), mk(True)
            Mx = 300
            R0 = (torch.randn(Mx, D, generator=g) / 3).bfloat16().to(dev)
            O0 = (torch.randn(Mx, H, generator=g) / 4).bfloat16().to(dev)
            P0 = (torch.sigmoid(torch.randn(Mx, 4, generator=g)) * 2).to(dev)
            C0 = torch.softmax(torch.randn(Mx, 4, 4, generator=g), -1).reshape(Mx, 16).contiguous().to(dev)
            Q0 = (torch.sigmoid(torch.randn(Mx, 4, generator=g)) + 1e-6).to(dev)
            for mode in (0, 1, 2, 3):
                for lab, sc, arg, flags, rf, Ms, ranges in SCHED:
                    for cpa in ((False,) if sc == 0 else (False, True)):
                        for M in Ms:
                            x = O0[:M].contiguous()
                            R = x[:, None, :].expand(-1, 4, -1).reshape(M, D).contiguous() if mode == 2 and from_r else R0[:M].contiguous()
                            m.cpa(cpa)
                            m.rows_force(rf)
                            m.poison()
                            put(f"mhc {nm} mode {mode} {lab}{' cpa' if cpa else ''} M {M}",
                                m.run(sc, mode, arg, flags, hm if mode != 2 else hb, x, R, P0[:M].contiguous(),
                                      C0[:M].contiguous(), Q0[:M].contiguous() if pprev else e, ranges or [0, M]))
                            m.rows_force(0)
                            m.cpa(False)
                if pprev:  # pre_in and pre_out one buffer
                    for lab, sc, arg, flags, M in (("chunk_rows rb 128", 1, 128, 3, 6), ("pf2 NB 4 discard", 3, 4, 1, 300)):
                        x = O0[:M].contiguous()
                        R = R0[:M].contiguous()
                        m.poison()
                        put(f"mhc {nm} mode {mode} {lab} pre in place M {M}",
                            m.run_inplace(sc, mode, arg, flags, hm if mode != 2 else hb, x, R, P0[:M].contiguous(),
                                          C0[:M].contiguous(), Q0[:M].contiguous()))
            if pprev and m.has_tail():
                for M in (1, 6, 300):
                    x, R, po, co, q = (t[:M].contiguous() for t in (O0, R0, P0, C0, Q0))
                    put(f"mhc {nm} tail post+collapse+ol M {M}", m.tail(hm, x, R, po, co, q, True))
                    put(f"mhc {nm} tail post M {M}", m.tail(hm, x, R, po, co, e, False))
                    put(f"mhc {nm} tail collapse M {M}", m.tail(hm, x[:0], R, po, co, q, False))
                    put(f"mhc {nm} stream_mean M {M}", m.smean(p, R, 3 * H, H))

    t = time.time()
    for fam in ONLY:
        if fam in absent:
            continue
        {"linear": linear, "gemm": gemm, "idxsel": idxsel, "exl3": exl3, "exl3d": exl3d, "ihc": ihc, "mhc": mhc}[fam]()
    torch.cuda.synchronize()
    res["_s"] = round(time.time() - t, 1)
    with open(a.out, "w") as f:
        json.dump(res, f)


# ---- the run: both builds, both patch states, compared --------------------------------------------------------------
def main():
    base = base_dir(a.base)
    if not os.path.isfile(os.path.join(base, "lib_check.json")):
        raise SystemExit(f"[lib_check] {os.path.relpath(base, TREE)} missing: on the Mac, python3 engine/tests/lib_check.py "
                         f"--prep --base {a.base} in this export (or --agent <name>)")
    info = json.load(open(os.path.join(base, "lib_check.json")))
    sys.path.insert(0, HERE)
    import ext  # noqa: E402
    envk, cache = ext.nm.env("PATCHES"), ext.CACHE
    pdef = open(os.path.join(ENG, "src", "model", "patches.def")).read()
    off = [(int(n), nm) for n, nm, d in re.findall(r"^\s*\w+_PATCH\(\s*(\d+)\s*,\s*(\w+)\s*,\s*(true|false)", pdef, re.M)
           if int(n) < 1000 and d == "true"]
    print(f"[lib_check] base: common {info['rev']} ({info['commit']}) + models/{info['model']} · new: this tree · "
          f"families {', '.join(ONLY)}")
    print(f"[lib_check] patches off: {len(off)} common ({', '.join(f'P{n:03d} {nm}' for n, nm in off)}) + the format "
          f"GEMM's pf_mx2 / pf_fb / pf_fb2 / gluq_dec + the dense EXL3 switches (P1300–P1312)")
    T = time.time()

    def env(sd, is_off):
        e = dict(os.environ)
        if sd == "base":
            e[ext.nm.env("EXT_CACHE")] = os.path.join(cache, "lib_check-" + os.path.basename(base))
        e.pop(envk, None)
        if is_off:
            e[envk] = ",".join("-" + nm for _, nm in off)
        return e

    def cmd(sd, *extra):
        return [sys.executable, os.path.abspath(__file__), "--side", sd, "--base", a.base, "--only", ",".join(ONLY),
                *extra]

    # builds: both at once (no GPU work)
    t = time.time()
    procs = {sd: subprocess.Popen(cmd(sd, "--build"), env=env(sd, False), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) for sd in ("base", "new")}
    failed = False
    for sd, p in procs.items():  # (the compiler's lines are the logs'; a failed side shows its tail)
        out = p.communicate()[0].rstrip().splitlines()
        print("\n".join(ln for ln in out if ln.startswith("[lib_check]")) if p.returncode == 0 else "\n".join(out[-30:]))
        failed |= p.returncode != 0
    print(f"[lib_check] builds {'FAILED' if failed else 'done'} · {time.time() - t:.0f} s")
    if failed or a.build:
        sys.exit(1 if failed else 0)

    res = {}
    tmp = tempfile.mkdtemp(prefix="lib_check-")
    try:
        for st in ("default", "off"):
            for sd in ("base", "new"):
                out = os.path.join(tmp, f"{st}-{sd}.json")
                p = subprocess.run(cmd(sd, "--out", out, *(["--off"] if st == "off" else [])), env=env(sd, st == "off"),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if p.returncode or not os.path.exists(out):
                    print(f"[lib_check] {sd} ({st} patches) FAILED (exit {p.returncode}):\n" +
                          "\n".join(p.stdout.strip().splitlines()[-30:]))
                    sys.exit(1)
                res[st, sd] = json.load(open(out))
                print(f"[lib_check] {sd} · {st} patches: {len(res[st, sd]) - 1} cases · {res[st, sd]['_s']:.0f} s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    bad, new = [], set()
    for st in ("default", "off"):
        b, n = res[st, "base"], res[st, "new"]
        b.pop("_s"), n.pop("_s")
        for fam in ONLY:
            names = sorted(c for c in set(b) | set(n) if c.split(" ")[0] == fam)
            same = [c for c in names if c in b and c in n and b[c] == n[c]]
            diff = [c for c in names if c in b and c in n and b[c] != n[c]]
            gone = [c for c in names if c in b and c not in n]
            nw = [c for c in names if c in n and c not in b]
            new.update(nw)
            print(f"[lib_check] {st:7s} {fam:6s} {len(same):4d} same · {len(diff)} differ · {len(gone)} missing here · "
                  f"{len(nw)} new (no base)")
            bad += [f"DIFF {st}: {c}" for c in diff] + [f"MISSING {st}: {c} (the base has it)" for c in gone]
    for ln in bad:
        print(f"[lib_check]   {ln}")
    groups = sorted({" ".join(c.split(" ")[:2]) for c in new})
    for lab, path, tok in FEATURES:
        p_new, p_base = (os.path.join(r, "engine", "src", path) for r in (TREE, base))
        if os.path.exists(p_new) and tok in open(p_new).read() and not (os.path.exists(p_base) and tok in open(p_base).read()):
            groups.append(lab)
    if groups:
        print(f"[lib_check] new, no base: {'; '.join(groups)}")
    for what, where in ELSEWHERE:
        print(f"[lib_check] not run here: {what} — {where}")
    print(f"[lib_check] {'FAIL' if bad else 'OK'}: {len(bad)} of the base's cases differ or are missing vs common "
          f"{info['rev']} · {time.time() - T:.0f} s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if a.prep or a.agent:
        prep(a.base)
        if a.agent:
            agent = os.path.join(TREE, "tools", "agent.sh")
            os.execv(agent, [agent, a.agent] + ([] if a.build else ["--gpu"]) +  # a compile needs no GPU lock
                     ["python3", "engine/tests/lib_check.py", "--base", a.base] + (["--only", a.only] if a.only else []) +
                     (["--build"] if a.build else []))
    elif a.side:
        side()
    else:
        main()
