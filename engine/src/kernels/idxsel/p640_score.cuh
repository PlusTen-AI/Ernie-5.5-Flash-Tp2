// p640_score.cuh — P2108 idx_score_sq: k_score for decode-kind steps at long context (the model gates it: GLM-5.3-Flash
// and GLM-5.3 from 12288 local entries) — a tile of ≤ 16 rows of one sequence with its e4m3 query fragments and head
// weights staged in shared memory once (cp.async), the CTA's entries in rounds of 256 (8 warps × 32) with about one wave
// of CTAs, the next round's keys bulk-prefetched into L2 — instead of 64-row tiles of one 256-entry round each.
// Included by score.cuh (k_score's helpers in scope). From GLM-5.3-Flash's P2108 ("pools" there, single tokens in
// GLM-5.3: one entry of the local index either way, 64-entry blocks of 8448 B).
//
// Same operands, same chains, same bits as k_score: per (row, entry) the 4-step e4m3 MMA chain over the b12x dim blocks
// from 0, the same w·relu terms, the same transposed head-sum tree and (T0 + T1) · s — only where the query fragments
// come from (shared memory, 16-byte chunk c of head h at (c ^ (h & 1)) · 16: conflict-free fragment loads) and how
// the entries are spread over CTAs change. Measured 11-30 (GLM-5.3-Flash tests/test_indexer.py --time, one GPU): mid
// 64 rows (4 × 16) @1M score 0.559 ms (base ~0.67, 2× its MMA floor); M 1 @1M 0.144 (base 0.136: both bound by plain
// loads at ~120 GB/s); 64-row prefill tiles of this form were ~10 % slower than k_score (not kept).
#pragma once

namespace PLUS_NS {
namespace idxsel {
namespace {
namespace p640 {

constexpr int kW = 8, kNT = 32 * kW, kRound = 32 * kW;          // 256 entries a round (warp w: 32 of them)
constexpr int kQRow = kKeyHeads * kKeyDim;                      // 4096 B of e4m3 query a row
constexpr int kStage = kQRow + kKeyHeads * 4;                   // + 128 B of head weights: 4224 B a staged row
constexpr int kTR = 16;                                         // tile rows (all staged)
constexpr size_t kSmem = size_t(kTR) * kStage;                  // 67584

__device__ __forceinline__ void cp16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(uint32_t(__cvta_generic_to_shared(s))), "l"(g)
               : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// rows [row0, row0 + n) → buf: per row 32 heads × 128 B (chunk swizzle above), then 32 fp32 head weights
__device__ __forceinline__ void stage(uint8_t* buf, const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                      int row0, int n) {
  for (int i = threadIdx.x; i < n * 264; i += kNT) {
    const int rr = i / 264, ch = i - rr * 264;
    uint8_t* dst = buf + rr * kStage;
    if (ch < 256) {
      const int h = ch >> 3, k = ch & 7;
      cp16(dst + h * 128 + ((k ^ (h & 1)) << 4), q8 + (size_t(row0 + rr) * kKeyHeads + h) * kKeyDim + (k << 4));
    } else {
      const int k = ch - 256;
      cp16(dst + kQRow + (k << 4), wq + size_t(row0 + rr) * kKeyHeads + (k << 2));
    }
  }
}

template <class R, int kMode, bool PDL = false>
__global__ void __launch_bounds__(kNT, 2) k_sq(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                               const Seq* __restrict__ seqs, int B, int r0, int nrows, Keys c, int st,
                                               int ppc, float* __restrict__ L, uint32_t* __restrict__ Lk, int ldl,
                                               const uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                               uint32_t* __restrict__ ck, int* __restrict__ cg, long cand_ld) {
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ int sul[kTR];
  enter<PDL>();
  int t = blockIdx.y, si = -1, tr0 = 0, tn = 0;
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kTR - 1) / kTR : 0;
    if (t < nt) {
      si = i, tr0 = a + kTR * t, tn = min(kTR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;  // CTA-uniform
  const Seq q = seqs[si];
  auto bound = [&](int ul) { return kMode == 1 ? sample_count(ul, st) : ul; };
  auto map = [&](int i) { return kMode == 1 ? sample_lg(i, st) : i; };
  const int imax = bound(row_local<R>(q.pos0 + tr0 + tn - 1 - q.row0, c.rank, c.nrank));
  const int ib = blockIdx.x * ppc, ie = min(imax, ib + ppc);
  if (ib >= imax) return;  // CTA-uniform
  const int tid = threadIdx.x;
  if (tid < tn) sul[tid] = bound(row_local<R>(q.pos0 + tr0 + tid - q.row0, c.rank, c.nrank));
  stage(sm, q8, wq, tr0, tn);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int odd = t4 & 1, hi = t4 >> 1, sw = g & 1;
  const uint8_t* base = c.keys + (size_t)q.slot * c.slot_blocks * kKeyBlock;
  const unsigned lt = (1u << lane) - 1;

  for (int rb = ib; rb < ie; rb += kRound) {
    const int i0 = rb + 32 * w;
    const bool live = i0 < imax;  // warp-uniform
    uint32_t ka[2][8], kb[2][8];
    float sown = 0.f;
    int gown = 0;
    const int iown = i0 + 16 * hi + g + 8 * odd;
    if (live) {
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int ia = i0 + 16 * u + g, ibb = ia + 8;
        const int la = map(ia), lb = map(ibb);
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
        float sa = 0.f, sb = 0.f;
        if (ia < imax) {
          const uint8_t* pg = base + (size_t)(la >> 6) * kKeyBlock;
          const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * kKeyBytes + 32 * t4);
          v0 = __ldg(p), v1 = __ldg(p + 1);
          sa = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes)[la & 63];
        }
        if (ibb < imax) {
          const uint8_t* pg = base + (size_t)(lb >> 6) * kKeyBlock;
          const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * kKeyBytes + 32 * t4);
          v2 = __ldg(p), v3 = __ldg(p + 1);
          sb = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes)[lb & 63];
        }
        ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
        ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
        kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
        kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
        if (u == hi) {
          sown = odd ? sb : sa;
          gown = global<R>(odd ? lb : la, c.rank, c.nrank);
        }
      }
      // the warp's slice of the next round into L2 (its keys are one 4 KiB run of a block, its scales 128 B)
      const int nx = i0 + kRound;
      if (lane == 0 && nx < ie) {
        const int ln = map(nx);
        const uint8_t* pg = base + (size_t)(ln >> 6) * kKeyBlock;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(pg + (ln & 63) * kKeyBytes), "r"(4096)
                     : "memory");
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(pg + kBlkEnt * kKeyBytes + (ln & 63) * 4),
                     "r"(128)
                     : "memory");
      }
    }
    int rs = 0;  // rows ascend in bound: skip those that see none of the warp's entries
    if (live)
      while (rs < tn && sul[rs] <= i0) rs++;

    auto ldx = [&](int rr, int j, uint4 (&x)[4]) {
      const uint8_t* ha = sm + rr * kStage + (16 * j + g) * 128;
      const uint8_t* hb = ha + 8 * 128;
      x[0] = *reinterpret_cast<const uint4*>(ha + (((2 * t4) ^ sw) << 4));
      x[1] = *reinterpret_cast<const uint4*>(ha + (((2 * t4 + 1) ^ sw) << 4));
      x[2] = *reinterpret_cast<const uint4*>(hb + (((2 * t4) ^ sw) << 4));
      x[3] = *reinterpret_cast<const uint4*>(hb + (((2 * t4 + 1) ^ sw) << 4));
    };
    auto ldw = [&](int rr, int j, float2 (&wv)[2]) {
      const float* wr = reinterpret_cast<const float*>(sm + rr * kStage + kQRow) + 16 * j;
      wv[0] = *reinterpret_cast<const float2*>(wr + 2 * t4);
      wv[1] = *reinterpret_cast<const float2*>(wr + 8 + 2 * t4);
    };
    auto mma = [&](const uint4 (&x)[4], float (&d)[2][2][4]) {
      const uint32_t b0[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
      const uint32_t b1[8] = {x[2].x, x[2].y, x[2].z, x[2].w, x[3].x, x[3].y, x[3].z, x[3].w};
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int k = 0; k < 4; k++) d[u][h][k] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++)
#pragma unroll
        for (int u = 0; u < 2; u++) {
          mma_e4m3(d[u][0], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b0[2 * kk],
                   b0[2 * kk + 1]);
          mma_e4m3(d[u][1], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b1[2 * kk],
                   b1[2 * kk + 1]);
        }
    };
    auto half_sum = [&](const float (&d)[2][2][4], const float2 (&wv)[2]) {
      float P[4];
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const float e0 = __fadd_rn(__fmul_rn(wv[0].x, fmaxf(d[u][0][2 * h], 0.f)),
                                     __fmul_rn(wv[1].x, fmaxf(d[u][1][2 * h], 0.f)));
          const float e1 = __fadd_rn(__fmul_rn(wv[0].y, fmaxf(d[u][0][2 * h + 1], 0.f)),
                                     __fmul_rn(wv[1].y, fmaxf(d[u][1][2 * h + 1], 0.f)));
          P[2 * u + h] = __fadd_rn(e0, e1);
        }
      const float r0v = __shfl_xor_sync(kFull, odd ? P[0] : P[1], 1);
      const float r1v = __shfl_xor_sync(kFull, odd ? P[2] : P[3], 1);
      const float q0 = __fadd_rn(odd ? P[1] : P[0], r0v), q1 = __fadd_rn(odd ? P[3] : P[2], r1v);
      const float rv = __shfl_xor_sync(kFull, hi ? q0 : q1, 2);
      return __fadd_rn(hi ? q1 : q0, rv);
    };
    unsigned pm = 0;  // mode 2: the previous row's appends (its slot's atomic issued a row earlier)
    int pat = 0;
    uint32_t pk = 0;
    size_t prow = 0;
    auto finish = [&](int rr, float T0v, float T1v) {
      const int r = tr0 + rr;
      const float v = __fmul_rn(__fadd_rn(T0v, T1v), sown);
      const bool ok = iown < sul[rr];
      if (kMode == 0) {
        if (ok) L[(size_t)(r - r0) * ldl + iown] = v;
      } else if (kMode == 1) {
        if (ok) Lk[(size_t)(r - r0) * ldl + iown] = okey(v);
      } else {
        const uint32_t kv = okey(v);
        const bool keep = ok && key64(kv, gown) >= __ldg(T0 + (r - r0));
        if (pm) {
          const int at = __shfl_sync(kFull, pat, 0);
          if (pm >> lane & 1) {
            const size_t o = prow + at + __popc(pm & lt);
            ck[o] = pk, cg[o] = gown;
          }
        }
        pm = __ballot_sync(kFull, keep);
        pk = kv, prow = (size_t)(r - r0) * cand_ld;
        if (lane == 0 && pm) pat = atomicAdd(cnt + (r - r0), __popc(pm));
      }
    };

    if (live && rs < tn) {
      uint4 x[4];
      float2 w0[2], w1[2];
      float d0[2][2][4], d1[2][2][4];
      ldx(rs, 0, x), ldw(rs, 0, w0);
      mma(x, d0);
      for (int rr = rs; rr < tn; rr++) {
        ldx(rr, 1, x), ldw(rr, 1, w1);
        mma(x, d1);  // half 1 of row rr
        const float T0v = half_sum(d0, w0);
        if (rr + 1 < tn) {  // half 0 of row rr + 1 (warp-uniform)
          ldx(rr + 1, 0, x), ldw(rr + 1, 0, w0);
          mma(x, d0);
        }
        finish(rr, T0v, half_sum(d1, w1));
      }
    }
    if (kMode == 2 && pm) {  // the round's last appends (gown is the round's)
      const int at = __shfl_sync(kFull, pat, 0);
      if (pm >> lane & 1) {
        const size_t o = prow + at + __popc(pm & lt);
        ck[o] = pk, cg[o] = gown;
      }
    }
  }
}

}  // namespace p640
}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
