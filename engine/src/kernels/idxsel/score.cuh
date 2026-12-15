// score.cuh — the indexer's e4m3 score kernels and their launches, shared by the GLM indexers (GLM-5.3-Flash: 4-token
// pools, top 512, 2 ranks; GLM-5.3: single tokens, top 2048, 4 ranks, 256-token pages). Header only: the model's
// indexer .cu includes it after idxsel.cuh (file scope, once a module) and instantiates it with its rule R (idxsel.h);
// everything here has internal linkage. Moved unchanged in arithmetic from the two models' kernels/indexer (which had
// the same code under two names for the key cache): the base k_score, P2108's staged tiles (p640_score.cuh), P2112's
// pass with the prefix counts and P2122's form of it (p645_dec.cuh), the head-weight GEMV (k_hw, k_hw_dec) and the
// workspace plan of a select pass.
//
// What the model gives (the shapes that differ between the indexers):
//   R          the selection rule (idxsel.h): its top / pool / list / page — which local entries a row scores
//              (row_local<R>) and an entry's global index (global<R>)
//   HID, NH    k_hw / k_hw_dec: hidden size (the x of the head weights, a multiple of 128) and index heads
//   Epi        k_hw / k_hw_dec: the head weight's epilogue, out = epi(Σ, at) (the model's scaling, or Σ as it is)
// The key cache layout is the one both models keep (Keys below; kernels assume 32 heads of 128 dims: two 16-head halves
// a row, 4 k-steps of e4m3 m16n8k32): a slot's local index in blocks of 64 entries, an entry's 128 e4m3 bytes in MMA
// order at 128·(entry) of its block, the fp32 scales after the 64 keys (8448 B a block). The model's IdxCache is passed
// as Keys (its key bytes, blocks a slot, rank, ranks).
//
// Kernels (each row's score is the same chain whatever the kernel: the 4-step e4m3 MMA chain over the dim blocks from
// 0, the w·relu terms, the transposed head-sum tree and (T0 + T1) · s — idxsel.h's rule then makes the lists exact):
//   k_score<R, kMode, kSkip>  CTA = 256 local entries (warp w: tiles of 16 at 32w, 32w + 16, keys as the MMA A operand
//                             in registers) × ≤ 64 rows of one sequence. kMode 0: fp32 scores at the local index;
//                             1: okeys at the sample index (entries of local blocks ≡ 0 mod st); 2: (okey, g) with key64
//                             ≥ T0[row] appended to the row's candidates (kSkip, P2110: only entries outside the sample)
//   p640::k_sq<R, kMode>      P2108 idx_score_sq (decode kind at long context): ≤ 16-row tiles staged once, rounds of 256
//                             entries, about one wave of CTAs (modes 0 / 1)
//   p645::k_sqb<R, PDL, F>    P2112 idx_dec_hist: the okeys pass that also counts each row's 11-bit prefixes (k_dsel's
//                             first level); F: the bulk base, P2122 idx_hist_cpa's forms without a bulk copy (consumer
//                             refill; producer pieces; one of them by tile with R's rule — p645_dec.cuh's head comment)
//   k_hw<HID, NH, …> / k_hw_dec<HID, NH, …>  head weights w [M][NH] = x [M][HID] · wpᵀ (bf16 operands, fp32): per output
//                             HID / 128 FMA chains of 128 k from 0, added in order (the decode form: one thread a K segment)
// Launches: score<R, kMode, kSkip>(…), score_hist<R>(…, cpa) / score_hist_f<R, F>(…), sq_init<R>() / sqh_init<R, F>()
// (the dynamic shared memory opt-ins, once), plan_of<R>(…) (a select pass's workspace layout: the dense path's scores
// and merge-tree lists, or the sampled path's sample okeys and candidates).
#pragma once
#include <algorithm>
#include <climits>

#include "kernels/idxsel/idxsel.cuh"

namespace PLUS_NS {
namespace idxsel {

// ---- the key cache the score kernels read --------------------------------------------------------------------------
constexpr int kKeyHeads = 32;                          // index heads (two 16-head halves a row)
constexpr int kKeyDim = 128;                           // index head dim
constexpr int kKeyBytes = kKeyDim;                     // e4m3 key bytes an entry
constexpr int kBlkEnt = 64;                            // entries a block of the local index
constexpr int kKeyBlock = kBlkEnt * (kKeyBytes + 4);   // 8448: 64 × 128 B keys, then 64 fp32 scales
// a rank's key cache: slot s's local block j at keys + (s · slot_blocks + j) · kKeyBlock
struct Keys {
  const uint8_t* keys;
  long slot_blocks;
  int rank, nrank;
};

namespace {

// D += A · B, m16n8k32 e4m3 × e4m3 → fp32
__device__ __forceinline__ void mma_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- head weights ----------------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf_hw(bf16 x) { return __bfloat162float(x); }
// the plain epilogue: w as summed
struct HwPlain {
  __device__ __forceinline__ float operator()(float t, size_t) const { return t; }
};
// block = 16·RT rows × HB heads (thread = RT rows × 1 head); per output HID / 128 FMA chains of 128 k from 0, added in
// order; out [M][NH] = epi(Σ, index)
template <int HID, int NH, int RT, int HB, class Epi, bool PDL = false>
__global__ void __launch_bounds__(16 * HB) k_hw(const bf16* __restrict__ x, int M, const bf16* __restrict__ wp, Epi epi,
                                                float* __restrict__ out) {
  static_assert(HID % 128 == 0 && NH % HB == 0, "K segments of 128, whole head blocks");
  constexpr int kNSeg = HID / 128;
  enter<PDL>();
  constexpr int R = 16 * RT, NT = 16 * HB;
  __shared__ float xs[R][129];
  __shared__ float ws[HB][129];
  const int r0 = blockIdx.x * R, h0 = blockIdx.y * HB, tid = threadIdx.x;
  const int th = tid % HB, tr = tid / HB;  // head h0 + th, rows RT·tr … RT·tr + RT − 1 of the block
  float tot[RT];
#pragma unroll
  for (int i = 0; i < RT; i++) tot[i] = 0.f;
  for (int s = 0; s < kNSeg; s++) {
    for (int i = tid; i < R * 16; i += NT) {
      const int r = i >> 4, q = i & 15;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (r0 + r < M) v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * HID + 128 * s) + q);
      const bf16* e = reinterpret_cast<const bf16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; j++) xs[r][8 * q + j] = bf_hw(e[j]);
    }
    for (int i = tid; i < HB * 16; i += NT) {
      const int h = i >> 4, q = i & 15;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(wp + (size_t)(h0 + h) * HID + 128 * s) + q);
      const bf16* e = reinterpret_cast<const bf16*>(&v);
#pragma unroll
      for (int j = 0; j < 8; j++) ws[h][8 * q + j] = bf_hw(e[j]);
    }
    __syncthreads();
    float p[RT];
#pragma unroll
    for (int i = 0; i < RT; i++) p[i] = 0.f;
#pragma unroll 8
    for (int k = 0; k < 128; k++) {
      const float wv = ws[th][k];
#pragma unroll
      for (int i = 0; i < RT; i++) p[i] = __fmaf_rn(xs[RT * tr + i][k], wv, p[i]);
    }
#pragma unroll
    for (int i = 0; i < RT; i++) tot[i] = __fadd_rn(tot[i], p[i]);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < RT; i++)
    if (r0 + RT * tr + i < M) {
      const size_t at = (size_t)(r0 + RT * tr + i) * NH + h0 + th;
      out[at] = epi(tot[i], at);
    }
}

// decode / mid (M ≤ 64): block = one head × ≤ 4 rows, thread = one K segment (its 128 weights in registers, loaded
// first); the HID / 128 segment chains to smem, folded in order by one thread a row — k_hw's chains and sums: same bits
constexpr int kHwRows = 4;
template <int HID, int NH, class Epi, bool PDL = false>
__global__ void __launch_bounds__(HID / 128) k_hw_dec(const bf16* __restrict__ x, int M, const bf16* __restrict__ wp,
                                                      Epi epi, float* __restrict__ out) {
  constexpr int kNSeg = HID / 128;
  __shared__ float part[kNSeg][kHwRows];
  const int s = threadIdx.x, h = blockIdx.x, r0 = blockIdx.y * kHwRows, nr = min(kHwRows, M - r0);
  uint4 wr[16];
  const uint4* wsrc = reinterpret_cast<const uint4*>(wp + (size_t)h * HID + 128 * s);
#pragma unroll
  for (int q = 0; q < 16; q++) wr[q] = __ldg(wsrc + q);
  enter<PDL>();
#pragma unroll
  for (int r = 0; r < kHwRows; r++) {
    if (r < nr) {
      const uint4* xs = reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * HID + 128 * s);
      uint4 xv[16];
#pragma unroll
      for (int q = 0; q < 16; q++) xv[q] = __ldg(xs + q);
      float p = 0.f;
#pragma unroll
      for (int q = 0; q < 16; q++) {
        const bf16* xe = reinterpret_cast<const bf16*>(&xv[q]);
        const bf16* we = reinterpret_cast<const bf16*>(&wr[q]);
#pragma unroll
        for (int j = 0; j < 8; j++) p = __fmaf_rn(bf_hw(xe[j]), bf_hw(we[j]), p);
      }
      part[s][r] = p;
    }
  }
  __syncthreads();
  if (s < nr) {
    float t = 0.f;
#pragma unroll 8
    for (int j = 0; j < kNSeg; j++) t = __fadd_rn(t, part[j][s]);
    const size_t at = (size_t)(r0 + s) * NH + h;
    out[at] = epi(t, at);
  }
}
// w [M][NH] fp32 = epi(x · wpᵀ): the decode form at M ≤ 64 (PDL instance: pdl), the tiles above
template <int HID, int NH, class Epi>
void head_weights(const bf16* x, int M, const bf16* wp, Epi epi, float* out, bool pdl, cudaStream_t s) {
  if (M <= 0) return;
  if (M <= 64)
    launch(pdl, k_hw_dec<HID, NH, Epi, false>, k_hw_dec<HID, NH, Epi, true>, dim3(NH, cdiv(M, kHwRows)),
           dim3(HID / 128), 0, s, x, M, wp, epi, out);
  else k_hw<HID, NH, 4, 16, Epi><<<dim3(cdiv(M, 64), NH / 16), 256, 0, s>>>(x, M, wp, epi, out);
}

// ---- scores ----------------------------------------------------------------------------------------------------------
constexpr int kCG = 256;  // local entries a CTA: 8 warps × 2 tiles of 16
constexpr int kCR = 64;   // rows a CTA (one sequence)

// kMode 0: fp32 scores at local index; 1: okeys at sample index (entries of local blocks ≡ 0 mod st); 2: (okey, g)
// with key64 ≥ T0[row] appended to the row's candidates (kSkip, P2110: only the entries outside the sample, in
// order). Block = 256 entries (warp w: tiles of 16 at 32w, 32w + 16, keys as the MMA A operand in registers) × ≤ 64
// rows of one sequence; per row two 16-head halves (B = the query heads), the next half's 16 MMAs issued before this
// half's epilogue. Per lane at the end: its own entry G (tile hi = t4 >> 1, group g + 8·(t4 & 1)) — the transposed
// head sum (HY4 P2117): 3 shuffles a half.
template <class R, int kMode, bool kSkip = false, bool PDL = false>
__global__ void __launch_bounds__(256, 2) k_score(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                  const Seq* __restrict__ seqs, int B, int r0, int nrows, Keys c,
                                                  int st, float* __restrict__ L, uint32_t* __restrict__ Lk, int ldl,
                                                  const uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                                  uint32_t* __restrict__ ck, int* __restrict__ cg, long cand_ld) {
  enter<PDL>();
  __shared__ int sul[kCR];
  int t = blockIdx.y, si = -1, tr0 = 0, tn = 0;
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kCR - 1) / kCR : 0;
    if (t < nt) {
      si = i, tr0 = a + kCR * t, tn = min(kCR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;
  const Seq q = seqs[si];
  const int ulmax = row_local<R>(q.pos0 + tr0 + tn - 1 - q.row0, c.rank, c.nrank);
  auto bound = [&](int ul) {
    return kMode == 1 ? sample_count(ul, st) : (kMode == 2 && kSkip) ? ns_count(ul, st) : ul;
  };
  auto map = [&](int i) { return kMode == 1 ? sample_lg(i, st) : (kMode == 2 && kSkip) ? ns_lg(i, st) : i; };
  const int imax = bound(ulmax);
  if (blockIdx.x * kCG >= imax) return;
  if (threadIdx.x < tn) {
    const int ul = row_local<R>(q.pos0 + tr0 + int(threadIdx.x) - q.row0, c.rank, c.nrank);
    sul[threadIdx.x] = bound(ul);
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int odd = t4 & 1, hi = t4 >> 1;
  const int i0 = blockIdx.x * kCG + 32 * w;
  if (i0 >= imax) return;
  const uint8_t* base = c.keys + (size_t)q.slot * c.slot_blocks * kKeyBlock;
  uint32_t ka[2][8], kb[2][8];
  float sown = 0.f;
  int gown = 0;
  const int iown = i0 + 16 * hi + g + 8 * odd;
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int ia = i0 + 16 * u + g, ib = ia + 8;
    const int la = map(ia), lb = map(ib);
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
    float sa = 0.f, sb = 0.f;
    if (ia < imax) {
      const uint8_t* pg = base + (size_t)(la >> 6) * kKeyBlock;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * kKeyBytes + 32 * t4);
      v0 = __ldg(p), v1 = __ldg(p + 1);
      sa = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes)[la & 63];
    }
    if (ib < imax) {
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
  int rs = 0;  // rows ascend in bound: skip those that see none of the warp's entries
  while (rs < tn && sul[rs] <= i0) rs++;
  if (rs >= tn) return;

  // half j of row rr: B fragments of heads 16j + g (n-tile 0) and 16j + 8 + g (n-tile 1); weights of the lane's heads
  auto ldx = [&](int rr, int j, uint4 (&x)[4]) {
    const int r = tr0 + rr;
    const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kKeyHeads + 16 * j + g) * kKeyDim + 32 * t4);
    const uint4* qb = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kKeyHeads + 16 * j + 8 + g) * kKeyDim + 32 * t4);
    x[0] = __ldg(qa), x[1] = __ldg(qa + 1), x[2] = __ldg(qb), x[3] = __ldg(qb + 1);
  };
  auto ldw = [&](int rr, int j, float2 (&wv)[2]) {
    const float* wr = wq + (size_t)(tr0 + rr) * kKeyHeads + 16 * j;
    wv[0] = __ldg(reinterpret_cast<const float2*>(wr + 2 * t4));
    wv[1] = __ldg(reinterpret_cast<const float2*>(wr + 8 + 2 * t4));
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
        mma_e4m3(d[u][0], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b0[2 * kk], b0[2 * kk + 1]);
        mma_e4m3(d[u][1], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b1[2 * kk], b1[2 * kk + 1]);
      }
  };
  // the half's sum T for the lane's own entry: e(h) = w_h·relu(d_h) + w_{h+8}·relu(d_{h+8}), P_t4 = e(2t4) + e(2t4+1)
  // for each of the lane row's 4 entries, then (P0 + P1) + (P2 + P3) across the quad (adds commute)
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
  // mode 2: the previous row's appends (its slot's atomic issued a row earlier)
  unsigned pm = 0;
  int pat = 0;
  uint32_t pk = 0;
  size_t prow = 0;
  const unsigned lt = (1u << lane) - 1;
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
  static_assert(kKeyHeads == 32, "two 16-head halves a row");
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
  if (kMode == 2 && pm) {
    const int at = __shfl_sync(kFull, pat, 0);
    if (pm >> lane & 1) {
      const size_t o = prow + at + __popc(pm & lt);
      ck[o] = pk, cg[o] = gown;
    }
  }
}

}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS

#include "kernels/idxsel/p640_score.cuh"
#include "kernels/idxsel/p645_dec.cuh"

namespace PLUS_NS {
namespace idxsel {
namespace {

int sm_count() {
  static const int n = [] {
    int d = 0, v = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return std::max(1, v);
  }();
  return n;
}
// P2108's tiles stage up to 16 rows (66 KiB): the dynamic shared memory limit raised once
template <class R>
void sq_init() {
  static const bool done = [] {
    const int b = int(p640::kSmem);
    CUDA_CHECK(cudaFuncSetAttribute(p640::k_sq<R, 0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    CUDA_CHECK(cudaFuncSetAttribute(p640::k_sq<R, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    CUDA_CHECK(cudaFuncSetAttribute(p640::k_sq<R, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    CUDA_CHECK(cudaFuncSetAttribute(p640::k_sq<R, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    return true;
  }();
  (void)done;
}
// P2112's ring + staged rows + counts: up to 98 KiB. F: the form — only the form that runs is touched (the bulk form's
// first use raises the context's stack limit: p645_dec.cuh)
template <class R, int F>
void sqh_init() {
  static const bool done = [] {
    const int b = int(p645::kSmemMax);
    CUDA_CHECK(cudaFuncSetAttribute(p645::k_sqb<R, false, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    CUDA_CHECK(cudaFuncSetAttribute(p645::k_sqb<R, true, F>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    return true;
  }();
  (void)done;
}
// P2112: one decode-kind score pass (okeys) counting the rows' prefixes into gh — about one wave of CTAs (one an SM),
// tiles of ≤ 8 rows side by side per entry range, in form F (p645::kBulk … kByTile; the same bits)
template <class R, int F>
void score_hist_f(int imax, bool pdl, cudaStream_t s, const uint8_t* q8, const float* wq, const Seq* seqs, int B,
                  int r0, int rows, Keys c, uint32_t* Lk, int ldl, int* gh) {
  if (imax <= 0 || rows <= 0) return;
  sqh_init<R, F>();
  const int tnm = std::min(rows, p645::kTR);
  const size_t fixed = size_t(tnm) * (p640::kStage + p645::kHRow);
  // ring blocks: a multiple of 4, so buffer k % np always serves the warp pair (k % 4) that consumed its previous block
  // (a waiter is never two phases ahead of its mbarrier)
  const int np = std::min<int>(p645::kNPMax, int((p645::kSmemMax - fixed) / kKeyBlock)) & ~3;
  const int tiles = std::max(B, cdiv(rows, p645::kTR)), rounds = cdiv(imax, p645::kRound);
  const int Rn = std::min(255, std::max(1, cdiv(rounds * tiles, sm_count())));  // ≤ 65280 entries a CTA (16-bit counts)
  const int ppc = p645::kRound * std::min(Rn, rounds);
  launch(pdl, p645::k_sqb<R, false, F>, p645::k_sqb<R, true, F>, dim3(cdiv(rows, p645::kTR) + B, cdiv(imax, ppc)),
         dim3(p645::kNT), fixed + size_t(np) * kKeyBlock, s, q8, wq, seqs, B, r0, rows, c, ppc, np, Lk, ldl, gh);
}
// cpa: P2122 idx_hist_cpa (the model's patch) — its consumer refill, else the bulk base
template <class R>
void score_hist(int imax, bool pdl, cudaStream_t s, const uint8_t* q8, const float* wq, const Seq* seqs, int B,
                int r0, int rows, Keys c, uint32_t* Lk, int ldl, int* gh, bool cpa) {
  cpa ? score_hist_f<R, p645::kRefill>(imax, pdl, s, q8, wq, seqs, B, r0, rows, c, Lk, ldl, gh)
      : score_hist_f<R, p645::kBulk>(imax, pdl, s, q8, wq, seqs, B, r0, rows, c, Lk, ldl, gh);
}

// one score pass over local (or sample / outside-sample) indices [0, imax): the base k_score, or (sq: decode-kind
// steps at long context) P2108's k_sq — ≤ 16-row tiles staged once, rounds of 256 entries, about one wave of CTAs
template <class R, int kMode, bool kSkip = false>
void score(int imax, bool sq, bool pdl, cudaStream_t s, const uint8_t* q8, const float* wq, const Seq* seqs, int B,
           int r0, int rows, Keys c, int st, float* L, uint32_t* Lk, int ldl, const uint64_t* T0, int* cnt,
           uint32_t* ck, int* cg, long cand_ld) {
  if (imax <= 0 || rows <= 0) return;
  if (!sq || kSkip) {
    launch(pdl, k_score<R, kMode, kSkip, false>, k_score<R, kMode, kSkip, true>,
           dim3(cdiv(imax, kCG), cdiv(rows, kCR) + B), dim3(256), 0, s, q8, wq, seqs, B, r0, rows, c, st, L, Lk, ldl,
           T0, cnt, ck, cg, cand_ld);
    return;
  }
  const size_t smem = size_t(std::min(rows, p640::kTR)) * p640::kStage;
  const int per_sm = smem <= size_t(48) << 10 ? 2 : 1;  // CTAs an SM (shared memory; ≤ 128 registers a thread)
  const int rounds = cdiv(imax, p640::kRound), tiles = cdiv(rows, p640::kTR);
  const int Rn = std::max(1, cdiv(rounds * tiles, per_sm * sm_count()));
  const int ppc = p640::kRound * std::min(Rn, rounds);
  launch(pdl, p640::k_sq<R, kMode, false>, p640::k_sq<R, kMode, true>, dim3(cdiv(imax, ppc), cdiv(rows, p640::kTR) + B),
         dim3(p640::kNT), smem, s, q8, wq, seqs, B, r0, rows, c, st, ppc, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
}

// ---- a select pass's workspace (the base paths) --------------------------------------------------------------------
// dense: fp32 scores [rows][ldl] + the merge tree's lists (nch chunks of kC0, then nch1 = ⌈nch / fan⌉); sampled: the
// sample's okeys [rows][ldk] + candidates [rows][ldc] (16-byte rows: P2113 reads them as uint4) + T0 / count
struct Plan {
  bool sampled;
  int nmax, ldl, nch, nch1;  // dense
  int st, ldk, ldc;          // sampled
  size_t per_row;
};
// nmax: the most local entries a row scores (≥ 1); sampled: the path (the model's gates); st: its sample stride
template <class R>
Plan plan_of(int nmax, bool sampled, int st) {
  auto up = [](int a, int b) { return (a + b - 1) / b * b; };
  Plan p{};
  p.nmax = nmax;
  p.sampled = sampled;
  if (p.sampled) {
    p.st = st;
    p.ldk = up(sample_count(p.nmax, p.st), 4);
    p.ldc = up(p.nmax, 4);
    p.per_row = size_t(p.ldk) * 4 + size_t(p.ldc) * sizeof(Cand) + 16;
  } else {
    p.ldl = up(p.nmax, kCG);
    p.nch = cdiv(p.nmax, kC0);
    p.nch1 = p.nch > 1 ? cdiv(p.nch, fan_of<R>()) : 0;
    p.per_row = size_t(p.ldl) * 4 + size_t(p.nch + p.nch1) * list_len<R>() * sizeof(Cand);
  }
  return p;
}

}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
