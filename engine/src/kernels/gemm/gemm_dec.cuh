// gemm_dec.cuh — the dec-kind kernel of the GEMM skeleton (gemm.h): decode (≤ 16 rows) and mid (17–128 rows) are one
// kernel with different token tiles MT (8 / 16 | 32 / 64), any format policy P (gemm_fmt.cuh). Included by
// gemm_impl.cuh.
// Ported from ERNIE f8 P1000 / P1002 / P1003 / P1004 / P1006 / P1012 / P1013 (the weight stream to registers, the cluster
// fold, the programmatic launch, one grid for several weights, the L2 prefetch after the wait, mid token tiles with the
// weights read from DRAM once) and HY4 P1309's mid idea (adjacent CTAs on one weight block), generalized by the policy.
//
// Arithmetic (gemm.h, dec kind): warp = one 16-row weight tile, CTA = 4 tiles = a 64-row block × K split z × MT tokens.
// The split's 128-k groups in ascending k, each 4 k32 blocks in ascending k: mxfp8_a8 chains them straight into acc
// (from 0), fp8b into a stage accumulator from 0 a group, then P::promote into acc; the S splits of a block are a thread-block cluster (with the other weights' units of the launch: smax ranks)
// and their partial tiles are summed in shared memory v = p0, v += p1 … (rank order = split order); the epilogue on v.
// Nothing depends on MT, H, the launch's other weights or rows: a row's bits are fixed by (format, n, k).
//
// Schedule:
//   · weights: 8 k32 blocks a warp in flight in registers from the first instruction (ld.global.nc, L1 bypassed), the
//     CTA's weight scales by cp.async — all before griddepcontrol.wait (they do not depend on the previous kernel);
//   · after the wait: launch_dependents, the next 8 blocks a warp prefetched into L2 (bulk), then the activation;
//   · activation: a cp.async ring of 128-k stages (one group: the stage's 4 scale bytes a token beside it), or (WHOLE,
//     at M ≤ 8 from bf16) quantized by the CTA itself into shared memory for its whole k range (gemm_act_quant's
//     arithmetic, P::Act: the same bytes) — no separate quantization launch;
//   · mid: H = ⌈M / MT⌉ token tiles of a weight block are adjacent CTAs (blockIdx.y), so the weights come from DRAM
//     about once and the other tiles read them from L2;
//   · LATE (chain): the activation's producer is ≥ 2 launches back — no wait before the loads, the wait before the store.
#pragma once
#include <cooperative_groups.h>

namespace PLUS_NS {
namespace gdec {
namespace cg = cooperative_groups;
using namespace gk;

constexpr int kD = 8;     // k32 weight blocks in flight a warp
constexpr int kKS = 128;  // k a ring stage (one group)
constexpr int kPS = 68;   // partial tile row stride (fp32): [MT tokens][64 rows + 4]

struct Part {
  const uint4* w;
  const uint8_t* ws;
  int n, split, blocks, ubeg, glu;  // blocks = npad / 64; ubeg: first cluster unit of this weight
  int epi;                          // kEpiBf16 / F32 / Add / Glu (kEpiGluQ: Glu into the caller's rows, then quant)
  void* y;
  int ldy;
  const bf16* e;
  int lde;
  uint8_t* q;  // gluq_dec (epi kEpiGluQ in the kernel): the group's last CTA quantizes y's rows into q / qs
  void* qs;
  int ldq;
};
struct Args {
  Part p[kGemmMaxParts];
  int np, k, smax, units, H, M;
  const uint8_t* x;  // ring source: e4m3 rows, row stride ldx bytes
  long ldx;
  const float* xs;  // activation scales, 4 bytes a token a 128-k group: [M][ldxs]
  int ldxs;
  const bf16* xb;  // WHOLE: the bf16 activation the CTA quantizes (row stride ldxb elements)
  int ldxb;
  int ringb;  // bytes of the ring / whole-range area (≥ the partial tile)
  int pfn;    // k32 blocks a warp prefetched into L2 after the wait
  float lim;
  int* cnt;   // gluq_dec: GluQ group tickets [H][cntld] (zero between calls)
  int cntld;
};

// ring stages a launch (WHOLE: every group resident)
template <int MT>
constexpr int ring_stages() {
  return MT >= 64 ? 2 : 3;
}
template <class P, int MT>
constexpr int stage_bytes() {
  return MT * P::xrow(kKS) + (P::kActQ ? MT * 4 : 0);
}

template <class P, int MT, bool WHOLE, bool LATE>
__global__ void __launch_bounds__(128) k_dec(Args a) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr int NT = MT / 8, RB = P::xrow(kKS), XB = MT * RB, STB = stage_bytes<P, MT>(), NS = ring_stages<MT>();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int u = blockIdx.y / a.H, h = blockIdx.y - u * a.H;  // weight unit, token tile (adjacent for one unit)
  const int t0 = h * MT, Mv = min(MT, a.M - t0);
  Part P_ = a.p[0];
#pragma unroll
  for (int i = 1; i < kGemmMaxParts; i++)
    if (i < a.np && u >= a.p[i].ubeg) P_ = a.p[i];
  const int S = P_.split, z = blockIdx.x, zl = z % S, b = z / S;  // split of this CTA, block within the unit
  const int blk = (u - P_.ubeg) * (a.smax / S) + b;              // 64-row block
  const bool clu = a.smax > 1;
  if (blk >= P_.blocks) {  // past the weight's last block: idle, but in its cluster's barriers
    if (clu) cg::this_cluster().sync(), cg::this_cluster().sync();
    return;
  }
  const int T = blk * 4 + warp;
  const int klen = a.k / S, kbeg = zl * klen, nkb = klen >> 5, ng = klen >> 7;
  const int KB = a.k >> 5, KG = a.k >> 7;
  uint8_t* ring = sm;
  uint8_t* wsm = sm + a.ringb;  // weight scales: mxfp8_a8 [4][nkb][16 B], fp8b [4][ng] 4-byte words
  const int wst = P::WSB ? nkb * P::WSB : ng * 4;

  // 1. the weight stream and the weight scales, before the wait
  const uint4* wt = P_.w + ((size_t)T * KB + (kbeg >> 5)) * 32 + lane;
  uint4 wr[kD];
#pragma unroll
  for (int i = 0; i < kD; i++)
    if (i < nkb) wr[i] = ldg_stream(wt + i * 32);
  if constexpr (P::WSB > 0) {
    for (int c = tid; c < 4 * nkb; c += 128) {
      const int tl = c / nkb, kb = c - tl * nkb;
      cp16(wsm + c * 16, P_.ws + (((size_t)(blk * 4 + tl) * KB) + (kbeg >> 5) + kb) * 16, true);
    }
  } else {
    for (int c = tid; c < 4 * ng; c += 128) {
      const int tl = c / ng, j = c - tl * ng;
      cp4(wsm + c * 4, reinterpret_cast<const float*>(P_.ws) + (size_t)(blk * 4 + tl) * KG + (kbeg >> 7) + j, true);
    }
  }
  cp_commit();
  if constexpr (!LATE) pdl_wait();
  pdl_launch();
  if (a.pfn && lane == 0 && nkb > kD) l2_prefetch(wt - lane + kD * 32, uint32_t(min(nkb - kD, a.pfn)) * 512u);

  // 2. the activation
  auto load = [&](int gi, int buf) {  // ring: group gi of the split → buffer
    uint8_t* d = ring + buf * STB;
    constexpr int CH = kKS * P::XE / 16;
    for (int c = tid; c < MT * CH; c += 128) {
      const int r = c / CH, ch = c - r * CH;
      const bool ok = r < Mv;
      const uint8_t* src = a.x + (size_t)(t0 + (ok ? r : 0)) * a.ldx + (size_t)(kbeg + gi * kKS) * P::XE + ch * 16;
      cp16(d + r * RB + P::xchunk(r, ch, RB) * 16, src, ok);
    }
    if constexpr (P::kActQ) {
      for (int r = tid; r < MT; r += 128) {
        const bool ok = r < Mv;
        cp4(d + XB + r * 4, a.xs + (size_t)(t0 + (ok ? r : 0)) * a.ldxs + (kbeg >> 7) + gi, ok);
      }
    }
  };
  if constexpr (WHOLE) {
    static_assert(P::kActQ, "WHOLE: a quantized activation");
    // (row, 128-k group) pairs a half-warp each, 8 elements a lane, 4 pairs in flight a half-warp — P::Act's rule
    // (gemm_act.cuh) a G-group (G / 8 lanes: fp8b 16, mxfp8_a8 4)
    using A = typename P::Act;
    const int hw = tid >> 4, hl = tid & 15, npair = Mv * ng;
    const unsigned hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    for (int p0 = hw; p0 < npair; p0 += 32) {
      uint4 v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int p = p0 + 8 * j;
        if (p < npair) {
          const int r = p / ng, gi = p - r * ng;
          v[j] = *reinterpret_cast<const uint4*>(a.xb + (size_t)(t0 + r) * a.ldxb + kbeg + gi * kKS + hl * 8);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int p = p0 + 8 * j;
        if (p >= npair) break;  // uniform in the half-warp
        const int r = p / ng, gi = p - r * ng;
        const uint32_t w4[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
        float f[8];
        float m = A::kM0;
#pragma unroll
        for (int e = 0; e < 4; e++) {
          f[2 * e] = __uint_as_float(w4[e] << 16), f[2 * e + 1] = __uint_as_float(w4[e] & 0xffff0000u);
          m = fmaxf(m, fmaxf(fabsf(f[2 * e]), fabsf(f[2 * e + 1])));
        }
        uint32_t q0 = 0, q1 = 0;
        uint8_t* d = ring + gi * STB;
#pragma unroll
        for (int o = A::G / 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(hmask, m, o));
        const typename A::S sc = A::scale(m);
#pragma unroll
        for (int e = 0; e < 4; e++) q0 |= A::q(f[e], sc) << (8 * e), q1 |= A::q(f[4 + e], sc) << (8 * e);
        if ((hl & (A::G / 8 - 1)) == 0) A::stage(d + XB + r * 4, hl * 8, sc);
        *reinterpret_cast<uint2*>(d + r * RB + P::xchunk(r, hl >> 1, RB) * 16 + (hl & 1) * 8) = make_uint2(q0, q1);
      }
    }
    // rows past M: zero bytes and scales
    const int pad = MT - Mv;
    for (int c = tid; c < ng * pad * (kKS / 16); c += 128) {
      const int gi = c / (pad * (kKS / 16)), rem = c - gi * pad * (kKS / 16), r = Mv + rem / (kKS / 16);
      *reinterpret_cast<uint4*>(ring + gi * STB + r * RB + (rem % (kKS / 16)) * 16) = make_uint4(0, 0, 0, 0);
    }
    for (int c = tid; c < ng * pad; c += 128)
      *reinterpret_cast<float*>(ring + (c / pad) * STB + XB + (Mv + c % pad) * 4) = 0.f;
    cp_wait<0>();
    __syncthreads();
  } else {
#pragma unroll
    for (int i = 0; i < NS - 1; i++) {
      if (i < ng) load(i, i);
      cp_commit();
    }
  }

  // 3. the chain: groups in ascending k, 8 weight blocks in flight (two groups)
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  const uint8_t* wsc = wsm + warp * wst;  // this tile's scales
  for (int g0 = 0; g0 < ng; g0 += 2) {
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int gi = g0 + hh;
      if (gi >= ng) break;
      const uint8_t* st;
      if constexpr (WHOLE) {
        st = ring + gi * STB;
      } else {
        cp_wait<NS - 2>();
        __syncthreads();  // stage gi landed; buffer (gi − 1) % NS free
        if (gi + NS - 1 < ng) load(gi + NS - 1, (gi + NS - 1) % NS);
        cp_commit();
        st = ring + (gi % NS) * STB;
      }
      float sa[NT][4];
#pragma unroll
      for (int i = 0; i < NT; i++) sa[i][0] = sa[i][1] = sa[i][2] = sa[i][3] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int kb = gi * 4 + i;  // k32 block of the split; in wr[kb % 8] = wr[hh · 4 + i]
        const uint4 wa = wr[hh * 4 + i];
        if (kb + kD < nkb) wr[hh * 4 + i] = ldg_stream(wt + (size_t)(kb + kD) * 32);
        uint32_t sc = 0;
        if constexpr (P::kWsc) sc = P::wsc(wsc, kb);
        const typename P::AF A = P::a_frag(wa, sc);
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
          P::mma(P::kStage ? sa[nt] : acc[nt], A, P::b_frag(st, nt * 8 + g, RB, i, t, st + XB, i));
      }
      if constexpr (!P::kStage) continue;
      float sw = 0.f;
      if constexpr (P::kActQ && P::WSB == 0) sw = reinterpret_cast<const float*>(wsc)[gi];  // (WSB > 0: in the MMA)
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        float s0 = 1.f, s1 = 1.f;
        if constexpr (P::kActQ) {
          const float* as = reinterpret_cast<const float*>(st + XB);
          s0 = P::pscale(sw, as[nt * 8 + 2 * t]), s1 = P::pscale(sw, as[nt * 8 + 2 * t + 1]);
        }
        P::promote(acc[nt][0], sa[nt][0], s0);
        P::promote(acc[nt][1], sa[nt][1], s1);
        P::promote(acc[nt][2], sa[nt][2], s0);
        P::promote(acc[nt][3], sa[nt][3], s1);
      }
    }
  }

  // 4. partial tile Pt[token][row of the 64] (aliases the ring), fold in split order, epilogue
  if constexpr (!WHOLE) cp_wait<0>();
  __syncthreads();
  float* Pt = reinterpret_cast<float*>(sm);
  {
    const int ra = warp * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int m = nt * 8 + 2 * t;
      Pt[m * kPS + ra] = acc[nt][0];
      Pt[(m + 1) * kPS + ra] = acc[nt][1];
      Pt[m * kPS + ra + 8] = acc[nt][2];
      Pt[(m + 1) * kPS + ra + 8] = acc[nt][3];
    }
  }
  if (clu) cg::this_cluster().sync();
  else __syncthreads();
  if constexpr (LATE) pdl_wait();
  const int r0k = b * S;  // the block's ranks r0k … r0k + S − 1 (= its splits in order)
  auto fold = [&](int o) {
    if (S == 1) return Pt[o];
    cg::cluster_group cl = cg::this_cluster();
    float v = cl.map_shared_rank(Pt, r0k)[o];
    for (int s = 1; s < S; s++) v += cl.map_shared_rank(Pt, r0k + s)[o];
    return v;
  };
  const int nf = P_.glu ? 32 : 64;  // output features of the block
  for (int e = zl * 128 + tid; e < Mv * nf; e += S * 128) {
    const int m = e / nf, j = e - m * nf, tok = t0 + m;
    if (P_.glu) {
      const float hg = bf16r(fold(m * kPS + j)), hu = bf16r(fold(m * kPS + 32 + j));
      reinterpret_cast<bf16*>(P_.y)[(size_t)tok * P_.ldy + blk * 32 + j] = __float2bfloat16_rn(swiglu(hg, hu, a.lim));
      continue;
    }
    const int r = blk * 64 + j;
    if (r >= P_.n) continue;
    const float v = fold(m * kPS + j);
    if (P_.epi == kEpiF32) {
      reinterpret_cast<float*>(P_.y)[(size_t)tok * P_.ldy + r] = v;
    } else {
      float o = v;
      if (P_.epi == kEpiAdd) o = __fadd_rn(bf16r(v), __bfloat162float(P_.e[(size_t)tok * P_.lde + r]));
      reinterpret_cast<bf16*>(P_.y)[(size_t)tok * P_.ldy + r] = __float2bfloat16_rn(o);
    }
  }
  if (clu) cg::this_cluster().sync();  // every rank's partial tile stays until all have read it
  if constexpr (P::kActQ) {
    if (P_.epi == kEpiGluQ) {  // gluq_dec: the group's bf16 SwiGLU rows are in y; its last CTA (ticket) quantizes them
      using A = typename P::Act;
      constexpr int G = A::G, BPG = G / 32, CL = G / 8;  // features, blocks, lanes a group
      int& last = *reinterpret_cast<int*>(sm);  // (the partial tile is dead: every rank has read it)
      const int grp = blk / BPG;
      int* cp = a.cnt + h * a.cntld + grp;
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        last = atomicAdd(cp, 1) == BPG * S - 1;
        if (last) *cp = 0;  // no other CTA of this launch takes this ticket again
      }
      __syncthreads();
      if (!last) return;
      __threadfence();
      const bf16* yb = reinterpret_cast<const bf16*>(P_.y);
      for (int i0 = 0; i0 < Mv * CL; i0 += 128) {  // a lane: 8 features of a row, CL lanes a row (whole warps)
        const int i = i0 + tid, m = i / CL, c = i - m * CL, tok = t0 + m;
        const bool ok = m < Mv;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (ok) v = __ldcg(reinterpret_cast<const uint4*>(yb + (size_t)tok * P_.ldy + grp * G + c * 8));
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
        float f[8], mx = A::kM0;
#pragma unroll
        for (int e = 0; e < 4; e++) {
          f[2 * e] = __uint_as_float(w4[e] << 16), f[2 * e + 1] = __uint_as_float(w4[e] & 0xffff0000u);
          mx = fmaxf(mx, fmaxf(fabsf(f[2 * e]), fabsf(f[2 * e + 1])));
        }
#pragma unroll
        for (int o = CL / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        uint32_t q0 = 0, q1 = 0;
        const typename A::S sc = A::scale(mx);
#pragma unroll
        for (int e = 0; e < 4; e++) q0 |= A::q(f[e], sc) << (8 * e), q1 |= A::q(f[4 + e], sc) << (8 * e);
        if (ok && c == 0) A::store(P_.qs, (size_t)tok, P_.ldq, grp * G, sc);
        if (ok) *reinterpret_cast<uint2*>(P_.q + (size_t)tok * P_.ldq + grp * G + c * 8) = make_uint2(q0, q1);
      }
    }
  }
}

}  // namespace gdec
}  // namespace PLUS_NS
