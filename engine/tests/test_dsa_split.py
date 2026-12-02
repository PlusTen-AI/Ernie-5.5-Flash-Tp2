#!/usr/bin/env python3
"""test_dsa_split.py — the DSA KV position split (kernels/attn/dsa.h) on one GPU, both ranks emulated, against the
whole cache (one real DSA layer's W_UK / W_UV / sink / norms, rank 0's heads; random rows at the real shapes):
  python3 engine/tests/test_dsa_split.py --model /models/ERNIE-5.5-Flash-Preview
  1. caches: each rank's local MLA / indexer rows (dsa_mla_rows / dsa_idx_prep, split) = the whole cache's rows of its
     positions, bitwise
  2. selection: each rank's select on its local rows + dsa_cand → records → dsa_sel_merge: the union of both ranks'
     lists (as positions) = dsa_select's list on the whole cache, each rank's in position order, counts consistent
  3. attention: decode — both ranks' f32 partials merged (dsa_merge_lat) vs the whole cache's attention (bf16 ulps);
     prefill — bf16 partials + lse through W_UV, dsa_merge_v vs W_UV of the whole cache's attention
  4. every attention kernel's partials (patches off / on) and every select's records bitwise equal
  5. P2107 dsa_sel_rec: the records the prefill selects write themselves (+ dsa_cand's small-rows pass after P2105) =
     the local select + dsa_cand's, bitwise, and the same lists; P1018 dsa_vha_q: the FP8 bytes / scales = act_quant's
     (group 128, its arithmetic in torch) on dsa_vha_gate's bf16 output
--prof: ms per call of the prefill selection stages at 2048-row lanes (@128K, and @0's mixed lane 4096 … 6143): local
select + dsa_cand vs the select writing the records (P2107), dsa_sel_merge, dsa_vha_gate vs P1018 (warm, mean of 5)
Rows: decode-sized and prefill-sized calls, rows with ≤ 2048 candidates mixed with selecting rows, several slots, and
a long history (≥ 131072 local candidates: the long-context select)."""
import argparse
import json
import os
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--layer", type=int, default=7)
ap.add_argument("--only", default="")
ap.add_argument("--prof", action="store_true")
a = ap.parse_args()
m = ext.load("dsa", ["src/kernels/attn/dsa.cu", "src/model/patches.cc", "tests/bind/dsa_peak.cu"],
             log=os.environ.get("E55_BUILD_LOG"))
dev = "cuda"
wm = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def get(name):
    with safe_open(os.path.join(a.model, wm[name]), framework="pt", device="cpu") as f:
        return f.get_tensor(name).cuda()


pre = f"model.layers.{a.layer}.self_attn."
ix = pre + "core_attention.indexer."
kvb = get(pre + "kv_b_proj.weight").view(torch.uint8)[:32 * 448].contiguous().view(torch.float8_e4m3fn).float()
kvs = get(pre + "kv_b_proj.weight_scale_inv").float()
kvd = (kvb * kvs.repeat_interleave(128, 0)[:kvb.shape[0]].repeat_interleave(128, 1)[:, :kvb.shape[1]]).view(32, 448, 512)
W = dict(wuk=kvd[:, :192, :].transpose(1, 2).contiguous().bfloat16(), wuv=kvd[:, 192:, :].contiguous().bfloat16(),
         sink=get(pre + "core_attention.softmax_offset").float()[:32].contiguous(),
         kvan=get(pre + "kv_a_layernorm.weight").float(),
         knw=get(ix + "k_norm.weight").bfloat16().contiguous(), knb=get(ix + "k_norm.bias").bfloat16().contiguous())
INV = m.inv8()
WS = torch.empty(1 << 28, dtype=torch.float32, device=dev)
DSA_PATCHES = ["dsa_attn_fast", "dsa_select_fast", "dsa_attn_ws", "dsa_select_pf", "dsa_attn_pf", "dsa_attn_ep",
               "dsa_select_long", "dsa_select_wide", "dsa_sel_v32", "dsa_bmm_dec", "dsa_bmm_pf", "dsa_bmm_f8",
               "dsa_sel_rec", "dsa_vha_q"]


def nloc(n, r):
    n = max(int(n), 0)
    return (n >> 9) * 256 + min(max((n & 511) - 256 * r, 0), 256)


def owner(t):
    return (t >> 8) & 1


def loc(t):
    return ((t >> 9) << 8) | (t & 255)


def meta_of(seqs):
    rows, r0 = [], 0
    for s, p0, n in seqs:
        rows += [(p0 + i, s, r0, p0, p0 + n - 1) for i in range(n)]
        r0 += n
    return torch.tensor(rows, dtype=torch.int32, device=dev)


def rand_rows(M, g):
    return dict(kvn=(torch.randn(M, 512, generator=g, device=dev) * W["kvan"]).bfloat16(),
                kpe=(torch.randn(M, 64, generator=g, device=dev) * 0.8).bfloat16(),
                q=torch.randn(M, 32 * 256, generator=g, device=dev).bfloat16(),
                kw=torch.cat([torch.randn(M, 128, generator=g, device=dev) * 1.5 + 0.3,
                              torch.randn(M, 64, generator=g, device=dev) * 2.0], 1).bfloat16(),
                qi=torch.randn(M, 64 * 128, generator=g, device=dev).bfloat16())


def u8(*s):
    return torch.zeros(*s, dtype=torch.uint8, device=dev)


def write_rows(rr, meta, full, loc_c, qf4=None, qs=None, wts=None):
    M = meta.shape[0]
    qf4 = qf4 if qf4 is not None else u8(M, 4096)
    qs = qs if qs is not None else u8(M, 256)
    wts = wts if wts is not None else torch.zeros(M, 64, device=dev)
    m.mla_rows(rr["kvn"], rr["kpe"], meta, INV, *full)
    m.idx_prep(rr["kw"], rr["qi"], W["knw"], W["knb"], meta, INV, *full, qf4, qs, wts)
    for r in (0, 1):
        m.mla_rows_s(rr["kvn"], rr["kpe"], meta, INV, *loc_c[r], r)
        m.idx_prep_s(rr["kw"], rr["qi"], W["knw"], W["knb"], meta, INV, *loc_c[r], qf4, qs, wts, r)
    return qf4, qs, wts


def set_all(on):
    for p in DSA_PATCHES:
        m.patch(p, on)


fails = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        fails.append(what)


def run_case(name, seqs, seed=0, prefill=False):
    print(f"[split] {name}: {seqs}{' (prefill kind)' if prefill else ''}", flush=True)
    g = torch.Generator(device=dev).manual_seed(seed)
    S = max(s for s, _, _ in seqs) + 1
    ctx = max(p0 + n for _, p0, n in seqs)
    lctx = nloc(ctx, 0) + 256
    full = (u8(S, ctx, 656), u8(S, ctx, 68))
    loc_c = [(u8(S, lctx, 656), u8(S, lctx, 68)) for _ in range(2)]
    for s, p0, _ in seqs:
        for h0 in range(0, p0, 8192):
            hn = min(8192, p0 - h0)
            write_rows(rand_rows(hn, g), meta_of([(s, h0, hn)]), full, loc_c)
    meta = meta_of(seqs)
    M = meta.shape[0]
    rr = rand_rows(M, g)
    qf4, qs, wts = write_rows(rr, meta, full, loc_c)
    # 1. local rows = the whole cache's rows of the rank's positions
    ok = True
    for s, p0, n in seqs:
        t = torch.arange(p0 + n, device=dev)
        for r in (0, 1):
            tt = t[owner(t) == r]
            ok &= torch.equal(loc_c[r][0][s, loc(tt)], full[0][s, tt]) and torch.equal(loc_c[r][1][s, loc(tt)], full[1][s, tt])
    check(ok, "local cache rows = the whole cache's, bitwise")
    pos = meta[:, 0].tolist()
    max_pos = max(pos)
    max_keys = max(min(p + 1, 2176) for p in pos)
    q576 = torch.zeros(M, 32 * 576, dtype=torch.bfloat16, device=dev)
    m.q_pe(rr["q"], meta, INV, q576)
    m.bmm(rr["q"], 0, 8192, 256, W["wuk"], 32, 512, 192, M, q576, 0, 32 * 576, 576)
    res = {}
    rec_q = []
    for on in (False, True):
        set_all(on)
        lf = torch.full((M, 2176), -1, dtype=torch.int32, device=dev)
        cf = torch.zeros(M, dtype=torch.int32, device=dev)
        m.select(qf4, qs, wts, meta, *full, max_pos, lf, cf, WS)
        cd = torch.zeros(M, 2, 2048, 2, dtype=torch.int32, device=dev)
        for r in (0, 1):
            sm = meta.clone()
            sm[:, 0] = torch.tensor([nloc(p - 127, r) + 127 for p in pos], dtype=torch.int32, device=dev)
            lr = torch.full((M, 2176), -1, dtype=torch.int32, device=dev)
            cr = torch.zeros(M, dtype=torch.int32, device=dev)
            m.select(qf4, qs, wts, sm, *loc_c[r], int(sm[:, 0].max()), lr, cr, WS)
            m.cand(qf4, qs, wts, meta, *loc_c[r], lr, cd, r, False)
            if on:  # 5. P2107: the select writing the records (+ the small rows' dsa_cand after P2105)
                lq = torch.full((M, 2176), -1, dtype=torch.int32, device=dev)
                cq = torch.zeros(M, dtype=torch.int32, device=dev)
                cdq = torch.zeros(M, 2, 2048, 2, dtype=torch.int32, device=dev)
                code = m.select_rec(qf4, qs, wts, sm, meta, *loc_c[r], r, int(sm[:, 0].max()), lq, cq, WS, cdq)
                if code != 1:
                    m.cand(qf4, qs, wts, meta, *loc_c[r], lq, cdq, r, code == 2)
                rec_q.append((r, code, lq, cq, cdq, lr, cr))
        own, oc, c2 = [], [], []
        for r in (0, 1):
            lr = torch.full((M, 2176), -1, dtype=torch.int32, device=dev)
            cr = torch.zeros(M, dtype=torch.int32, device=dev)
            c2r = torch.zeros(M, 2, dtype=torch.int32, device=dev)
            m.sel_merge(cd, meta, r, lr, cr, c2r)
            own.append(lr), oc.append(cr), c2.append(c2r)
        # partials: decode f32 and prefill bf16 + lse
        p32, pbf, lse = [], [], []
        for r in (0, 1):
            x = torch.zeros(M, 64 + 32 * 512, device=dev)
            m.attn_part(q576, own[r], oc[r], meta, *loc_c[r], max_keys, WS, r, x, torch.empty(0), torch.empty(0))
            p32.append(x)
            o = torch.zeros(M, 32 * 512, dtype=torch.bfloat16, device=dev)
            ls = torch.zeros(M, 32, device=dev)
            m.attn_part(q576, own[r], oc[r], meta, *loc_c[r], max_keys, WS, r, torch.empty(0), o, ls)
            pbf.append(o), lse.append(ls)
        torch.cuda.synchronize()
        res[on] = dict(lf=lf, cf=cf, cd=cd, own=own, oc=oc, c2=c2, p32=p32, pbf=pbf, lse=lse)
    set_all(True)
    R = res[True]
    # 2. selection
    cf, lf = R["cf"].tolist(), R["lf"].cpu()
    ok_set = ok_ord = ok_cnt = True
    own = [x.cpu() for x in R["own"]]
    oc = [x.tolist() for x in R["oc"]]
    c2 = [x.tolist() for x in R["c2"]]
    for i in range(M):
        want = sorted(lf[i, :cf[i]].tolist())
        got = []
        for r in (0, 1):
            us = own[r][i, :oc[r][i]].tolist()
            ok_ord &= us == sorted(us) and len(set(us)) == len(us)
            got += [((u >> 8) << 9) | (r << 8) | (u & 255) for u in us]
            ok_cnt &= c2[0][i][r] == oc[r][i] and c2[1][i][r] == oc[r][i]
        ok_set &= sorted(got) == want
    nsel = sum(1 for p in pos if p - 127 > 2048)
    check(ok_set, f"merged selection = dsa_select on the whole cache ({nsel} of {M} rows select)")
    check(ok_ord, "each rank's list in position order")
    check(ok_cnt, "counts: cnt = cnt2[rank], both ranks' cnt2 alike")
    # 4. patches off = on, bitwise
    A, Bq = res[False], res[True]
    check(torch.equal(A["lf"], Bq["lf"]) and torch.equal(A["cf"], Bq["cf"]), "whole-cache select: patches off = on")
    rows_rec = [i for i, p in enumerate(pos) if p - 127 > 2048]
    okc = True
    for r in (0, 1):
        K = [min(nloc(pos[i] - 127, r), 2048) for i in rows_rec]
        for j, i in enumerate(rows_rec):
            okc &= torch.equal(A["cd"][i, r, :K[j]], Bq["cd"][i, r, :K[j]])
    check(okc, "records (local select + dsa_cand): patches off = on")
    if rec_q:  # 5. P2107
        okr = okl = True
        for r, code, lq, cq, cdq, lr, cr in rec_q:
            okl &= torch.equal(lq, lr) and torch.equal(cq, cr)
            for i in rows_rec:
                K = min(nloc(pos[i] - 127, r), 2048)
                okr &= torch.equal(cdq[i, r, :K], Bq["cd"][i, r, :K])
        codes = sorted(set(x[1] for x in rec_q))
        check(okl and okr, f"P2107 records written by the select (codes {codes}) = local select + dsa_cand, bitwise; "
                           f"the same lists")
    okp = True
    for r in (0, 1):
        for i in range(M):
            if Bq["oc"][r][i] == 0:
                continue
            okp &= torch.equal(A["p32"][r][i], Bq["p32"][r][i]) and torch.equal(A["pbf"][r][i], Bq["pbf"][r][i])
            okp &= torch.equal(A["lse"][r][i], Bq["lse"][r][i])
    check(okp, "attention partials (f32, bf16 + lse): patches off = on")
    # 3. against the whole cache's attention
    oref = torch.zeros(M, 32 * 512, dtype=torch.bfloat16, device=dev)
    m.attn(q576, R["lf"], R["cf"], meta, *full, W["sink"], max_keys, oref, WS)
    olat = torch.zeros_like(oref)
    m.merge_lat(R["p32"][0], R["p32"][1], R["c2"][0], W["sink"], olat)
    d = (olat.float() - oref.float()).abs()
    rel = (d.max() / oref.float().abs().max()).item()
    neq = (olat != oref).float().mean().item()
    # (the chunks hold other keys than the whole cache's: P = bf16(e^(s − m)) against other running maxima — a bf16
    # ulp here and there, as any other key order)
    check(rel < 1e-2, f"decode merge vs whole-cache attention: max |Δ| / max |o| {rel:.2e}, {100 * neq:.1f} % of "
                      f"elements differ (bf16)")
    vref = torch.zeros(M, 32 * 256, dtype=torch.bfloat16, device=dev)
    m.bmm(oref, 0, 32 * 512, 512, W["wuv"], 32, 256, 512, M, vref, 0, 8192, 256)
    V = []
    for r in (0, 1):
        v = torch.zeros(M, 32 * 256, dtype=torch.bfloat16, device=dev)
        m.bmm(R["pbf"][r], 0, 32 * 512, 512, W["wuv"], 32, 256, 512, M, v, 0, 8192, 256)
        V.append(v)
    vs = torch.zeros_like(vref)
    m.merge_v(V[0], R["lse"][0], V[1], R["lse"][1], R["c2"][0], W["sink"], 32, vs)
    d = (vs.float() - vref.float()).abs()
    rel = (d.max() / vref.float().abs().max()).item()
    neq = (vs != vref).float().mean().item()
    check(rel < 1e-2, f"prefill V-space merge vs W_UV of whole-cache attention: max |Δ| / max |v| "
                                    f"{rel:.2e}, {100 * neq:.1f} % of elements differ (bf16)")
    torch.cuda.synchronize()


def act_quant_ref(y):  # the e8b act quant (common kernels/gemm, group 128) in torch: e4m3 bytes, UE8M0 scales
    M, K = y.shape
    v = y.float().view(M, K // 128, 128)
    am = torch.clamp(v.abs().amax(-1), min=1e-10)
    b = (am / torch.full_like(am, 448.0)).view(torch.int32)  # (a tensor divisor: IEEE division, as the kernel's)
    e = ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0).int()
    sc = ((254 - e) << 23).view(torch.float32)
    q = (v * sc[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.view(M, K), e.to(torch.uint8)


def vha_q_case():
    print("[split] P1018 dsa_vha_q: FP8 bytes vs act_quant of dsa_vha_gate", flush=True)
    g = torch.Generator(device=dev).manual_seed(11)
    V = torch.randn(32, 16, generator=g, device=dev) * 0.3
    ok = True
    for M in (17, 64, 2048):
        o = (torch.randn(M, 8192, generator=g, device=dev) * 2).bfloat16()
        z = torch.randn(M, 16, 256, generator=g, device=dev) * 0.5
        gate = torch.rand(M, 8192, generator=g, device=dev).bfloat16()
        gate[0, :128] = 0  # a group of zeros (amax at the eps)
        y = torch.zeros(M, 8192, dtype=torch.bfloat16, device=dev)
        m.patch("dsa_vha_fast", True)
        m.vha_gate(o, z, V, gate, y)
        q, qs = u8(M, 8192), u8(M, 64)
        m.patch("dsa_vha_q", True)
        ran = m.vha_gate_q(o, z, V, gate, q, qs)
        qr, sr = act_quant_ref(y)
        ok &= ran and torch.equal(q, qr) and torch.equal(qs, sr)
    m.patch("dsa_vha_q", False)
    ok &= not m.vha_gate_q(o, z, V, gate, q, qs)
    check(ok, "P1018: bytes and scales = act_quant(dsa_vha_gate) at M 17 / 64 / 2048 (patch off: not run)")


def prof_case():
    import time
    set_all(True)
    g = torch.Generator(device=dev).manual_seed(21)

    def tm(f, n=5):
        f()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return 1e3 * (time.time() - t) / n

    for nm, p0 in (("@128K lane", 131072), ("@0 lane 4096…6143", 4096)):
        n = 2048
        lctx = nloc(p0 + n, 0) + 256
        loc_c = [(u8(1, lctx, 656), u8(1, lctx, 68)) for _ in range(2)]
        for h0 in range(0, p0, 8192):
            hn = min(8192, p0 - h0)
            rr, mt = rand_rows(hn, g), meta_of([(0, h0, hn)])
            for r in (0, 1):
                m.idx_prep_s(rr["kw"], rr["qi"], W["knw"], W["knb"], mt, INV, *loc_c[r], u8(hn, 4096), u8(hn, 256),
                             torch.zeros(hn, 64, device=dev), r)
        meta = meta_of([(0, p0, n)])
        rr = rand_rows(n, g)
        qf4, qs, wts = u8(n, 4096), u8(n, 256), torch.zeros(n, 64, device=dev)
        for r in (0, 1):
            m.idx_prep_s(rr["kw"], rr["qi"], W["knw"], W["knb"], meta, INV, *loc_c[r], qf4, qs, wts, r)
        pos = meta[:, 0].tolist()
        cd = torch.zeros(n, 2, 2048, 2, dtype=torch.int32, device=dev)
        res = {}
        for r in (0, 1):
            sm = meta.clone()
            sm[:, 0] = torch.tensor([nloc(p - 127, r) + 127 for p in pos], dtype=torch.int32, device=dev)
            smax = int(sm[:, 0].max())
            lr = torch.full((n, 2176), -1, dtype=torch.int32, device=dev)
            cr = torch.zeros(n, dtype=torch.int32, device=dev)
            m.patch("dsa_sel_rec", False)
            t_sel = tm(lambda: m.select(qf4, qs, wts, sm, *loc_c[r], smax, lr, cr, WS))
            t_cand = tm(lambda: m.cand(qf4, qs, wts, meta, *loc_c[r], lr, cd, r, False))
            m.patch("dsa_sel_rec", True)
            t_rec = tm(lambda: m.select_rec(qf4, qs, wts, sm, meta, *loc_c[r], r, smax, lr, cr, WS, cd))
            res[r] = (t_sel, t_cand, t_rec)
        lo, co, c2 = (torch.full((n, 2176), -1, dtype=torch.int32, device=dev), torch.zeros(n, dtype=torch.int32, device=dev),
                      torch.zeros(n, 2, dtype=torch.int32, device=dev))
        t_mg = tm(lambda: m.sel_merge(cd, meta, 0, lo, co, c2))
        t_sel, t_cand, t_rec = res[0]
        print(f"[prof] {nm} ({n} rows, rank 0): select {t_sel:.3f} + dsa_cand {t_cand:.3f} = {t_sel + t_cand:.3f} ms · "
              f"P2107 select with records {t_rec:.3f} ms · dsa_sel_merge {t_mg:.3f} ms", flush=True)
    n = 2048
    o = torch.randn(n, 8192, device=dev).bfloat16()
    z = torch.randn(n, 16, 256, device=dev)
    V = torch.randn(32, 16, device=dev)
    gate = torch.rand(n, 8192, device=dev).bfloat16()
    y = torch.zeros(n, 8192, dtype=torch.bfloat16, device=dev)
    q, qs = u8(n, 8192), u8(n, 64)
    t_v = tm(lambda: m.vha_gate(o, z, V, gate, y))
    t_q = tm(lambda: m.vha_gate_q(o, z, V, gate, q, qs))
    print(f"[prof] {n} rows: dsa_vha_gate (P2203) {t_v:.3f} ms (+ act_quant launch) · P1018 dsa_vha_q {t_q:.3f} ms", flush=True)


if a.prof:
    prof_case()
    sys.exit(0)

CASES = [
    ("dec1 short", [(0, 700, 1)], 1),
    ("dec8 9.4K", [(0, 9465, 8)], 2),
    ("verify 4x8 9.6K", [(0, 9465, 8), (1, 9601, 8), (2, 9100, 8), (3, 300, 8)], 3),
    ("pf 1024 mixed", [(0, 1500, 1024)], 4),
    ("pf 512 @16K", [(0, 16384, 512)], 5),
    ("dec4 270K", [(0, 270000, 4)], 6),
    ("pf 64 270K", [(0, 270100, 64)], 7),
    ("pf 270K + 2.5K mixed", [(0, 270100, 40), (1, 2300, 64)], 8),
]
for nm, sq, sd in CASES:
    if a.only and not any(x in nm for x in a.only.split(",")):
        continue
    run_case(nm, sq, sd)
if not a.only or "vha_q" in a.only:
    vha_q_case()
print(f"[split] {'ALL OK' if not fails else 'FAILED: ' + '; '.join(fails)}", flush=True)
sys.exit(1 if fails else 0)
