// dfl2.cu — DFlash2's kernels of the common drafter library (contract: dfl2.h). From GLM-5.3-Flash's DFlash2 kernels
// (models/glm-5.3-flash kernels/dflash: conv2, candidates, edges, walk), every size an argument, any world (the
// candidates' merge takes W lists), the maker's bf16 rounding points. Fixed orders throughout: deterministic,
// batch-invariant. No local arrays indexed at run time (registers only).
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>

#include "core/log.h"
#include "kernels/dsk/dfl2.h"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace dsk {
namespace {

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float nn(float v) { return v == v ? v : -INFINITY; }  // NaN ranks as −inf
// candidate order: the larger value first, ties to the lower id (a total order over distinct ids)
__device__ __forceinline__ bool above(float ax, int ai, float bx, int bi) { return ax > bx || (ax == bx && ai < bi); }
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 x = __bfloat1622float2(p[k]);
    f[2 * k] = x.x, f[2 * k + 1] = x.y;
  }
}

// ---- the two-tap grouped dynamic conv: grid (M, ⌈H / 2048⌉), 256 threads, 8 channels a thread --------------------------
template <bool PDL>
__global__ void __launch_bounds__(256) k_conv2(const bf16* __restrict__ x, const bf16* __restrict__ coef, int side,
                                               const bf16* __restrict__ base, int block, int H, int group,
                                               bf16* __restrict__ y) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, c0 = (blockIdx.y * 256 + threadIdx.x) * 8;
  if (c0 >= H) return;
  const int G = H / group, g = c0 / group;
  const bf16* cf = coef + size_t(m) * 4 * G + size_t(side) * 2 * G;
  const float d0 = b2f(cf[g]), d1 = b2f(cf[G + g]);
  float xv[8], pv[8], b0[8], b1[8];
  unpack8(*reinterpret_cast<const uint4*>(x + size_t(m) * H + c0), xv);
  unpack8(*reinterpret_cast<const uint4*>(base + c0), b0);
  unpack8(*reinterpret_cast<const uint4*>(base + H + c0), b1);
  // the previous block row (the sequence's first row: zeros — the maker pads; the same four operations then)
  uint4 pu = make_uint4(0, 0, 0, 0);
  if (m % block) pu = *reinterpret_cast<const uint4*>(x + size_t(m - 1) * H + c0);
  unpack8(pu, pv);
  uint4 u;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    // (the base terms: a bf16 product, then a bf16 sum; the dynamic terms: torch.addcmul — one bf16 rounding of
    // o + d · x computed in fp32, as its CUDA kernel does: unit 12-11)
    float a0 = rbf(__fmul_rn(b0[2 * k], xv[2 * k]));
    a0 = rbf(__fadd_rn(a0, __fmul_rn(d0, xv[2 * k])));
    a0 = rbf(__fadd_rn(a0, rbf(__fmul_rn(b1[2 * k], pv[2 * k]))));
    a0 = rbf(__fadd_rn(a0, __fmul_rn(d1, pv[2 * k])));
    float a1 = rbf(__fmul_rn(b0[2 * k + 1], xv[2 * k + 1]));
    a1 = rbf(__fadd_rn(a1, __fmul_rn(d0, xv[2 * k + 1])));
    a1 = rbf(__fadd_rn(a1, rbf(__fmul_rn(b1[2 * k + 1], pv[2 * k + 1]))));
    a1 = rbf(__fadd_rn(a1, __fmul_rn(d1, pv[2 * k + 1])));
    p[k] = __floats2bfloat162_rn(a0, a1);
  }
  *reinterpret_cast<uint4*>(y + size_t(m) * H + c0) = u;
}

// ---- candidates ------------------------------------------------------------------------------------------------------
template <bool PDL>
__global__ void k_cand_pack(const SparseCand* __restrict__ rec, int n, Cand* __restrict__ out) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const SparseCand c = rec[size_t(i / kSelTop) * kSparseRec + i % kSelTop];
  Cand o;
  o.id = c.id, o.x = c.x;
  out[i] = o;
}
// grid M, n = W · kSelTop threads: each entry's place = the entries above it (distinct ids: distinct places)
template <bool PDL>
__global__ void k_cand_merge(const Cand* __restrict__ all, int n, int* __restrict__ ids, float* __restrict__ x) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, i = threadIdx.x;
  if (i >= n) return;
  const Cand* a = all + size_t(m) * n;
  const float mx = nn(a[i].x);
  const int mi = a[i].id;
  int place = 0;
  for (int j = 0; j < n; j++) place += (j != i && above(nn(a[j].x), a[j].id, mx, mi)) ? 1 : 0;
  if (place < kSelTop) ids[size_t(m) * kSelTop + place] = mi, x[size_t(m) * kSelTop + place] = rbf(mx);
}

// ---- selector --------------------------------------------------------------------------------------------------------
template <bool PDL>
__global__ void k_sel_index(const int* __restrict__ ids, const int* __restrict__ anchor, int block, int row0, int N,
                            int n, int* __restrict__ pidx, int* __restrict__ sidx) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int k = i % kSelTop, bt = i / kSelTop, b = bt / N, t = bt % N;
  const size_t row = size_t(b) * block + row0 + t;
  sidx[i] = ids[row * kSelTop + k];
  pidx[i] = t ? ids[(row - 1) * kSelTop + k] : anchor[b];
}
// grid B · N, 256 threads: thread (p, c); the gated predecessor rows and the successor rows in shared memory first
template <bool PDL>
__global__ void __launch_bounds__(256) k_sel_edges(const bf16* __restrict__ prow, const bf16* __restrict__ srow,
                                                   const float* __restrict__ x, const bf16* __restrict__ hp, int block,
                                                   int row0, int N, int rank, float* __restrict__ S) {
  if constexpr (PDL) p380::enter();
  __shared__ float Wp[kSelTop][kSelRank + 1], Us[kSelTop][kSelRank + 1];
  const int bt = blockIdx.x, b = bt / N, t = bt % N, tid = threadIdx.x;
  const size_t row = size_t(b) * block + row0 + t;
  const bf16* hr = hp + row * rank;
  const bf16* pr = prow + size_t(bt) * kSelTop * rank;
  const bf16* sr = srow + size_t(bt) * kSelTop * rank;
  for (int i = tid; i < kSelTop * rank; i += 256) {
    const int p = i / rank, r = i % rank;
    Wp[p][r] = rbf(__fmul_rn(b2f(pr[i]), b2f(hr[r])));
    Us[p][r] = b2f(sr[i]);
  }
  __syncthreads();
  const int p = tid >> 4, c = tid & 15;
  float acc = 0.f;
  for (int r = 0; r < rank; r++) acc = __fmaf_rn(Wp[p][r], Us[c][r], acc);
  S[(size_t(bt) * kSelTop + p) * kSelTop + c] = rbf(__fadd_rn(x[row * kSelTop + c], rbf(acc)));
}
// the slot of token pv among block row `row`'s candidates (one warp; 0 when absent)
__device__ __forceinline__ int slot_of(const int* __restrict__ ids, size_t row, int pv) {
  const int lane = threadIdx.x;
  const unsigned hit = __ballot_sync(0xffffffffu, lane < kSelTop && ids[row * kSelTop + (lane & (kSelTop - 1))] == pv);
  return hit ? __ffs(hit) - 1 : 0;
}
// grid B, one warp
template <bool PDL>
__global__ void __launch_bounds__(32) k_sel_pick(const float* __restrict__ S, const int* __restrict__ ids, int block,
                                                 int row0, int N, int t, int nd, int* prev, int* drafts, float* qp) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x, lane = threadIdx.x;
  const size_t row = size_t(b) * block + row0 + t, bt = size_t(b) * N + t;
  const int pv = prev[b];
  int p = 0;
  if (t > 0) p = slot_of(ids, row - 1, pv);
  float v = -INFINITY;
  int id = INT_MAX;
  if (lane < kSelTop) v = nn(S[(bt * kSelTop + p) * kSelTop + lane]), id = ids[row * kSelTop + lane];
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, id, o);
    if (above(ov, oi, v, id)) v = ov, id = oi;
  }
  if (lane == 0) prev[b] = id, drafts[b * nd + t] = id, qp[b * nd + t] = 1.f;
}
template <bool PDL>
__global__ void __launch_bounds__(32) k_sel_row(const float* __restrict__ S, const int* __restrict__ ids,
                                                const int* __restrict__ prev, int block, int row0, int N, int t,
                                                float* q, long long ldq, int* old) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x, lane = threadIdx.x;
  float* rq = q + size_t(b) * ldq;
  if (lane < kSelTop) {
    const int o = old[b * kSelTop + lane];
    if (o >= 0) rq[o] = -INFINITY;
  }
  __syncwarp();
  const size_t row = size_t(b) * block + row0 + t, bt = size_t(b) * N + t;
  const int pv = prev[b];
  int p = 0;
  if (t > 0) p = slot_of(ids, row - 1, pv);
  if (lane < kSelTop) {
    const int id = ids[row * kSelTop + lane];
    rq[id] = nn(S[(bt * kSelTop + p) * kSelTop + lane]);
    old[b * kSelTop + lane] = id;
  }
}
__global__ void k_fill_ninf(float* q, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    q[i] = -INFINITY;
}

}  // namespace

// a kernel's base instance (<<<>>>) or, pdl, its programmatic-dependent instance (p380::launch)
#define DFL_GO(KERN, GRID, BLOCK, SMEM, STREAM, PDL_ON, ...)                       \
  do {                                                                             \
    if (PDL_ON) p380::launch(KERN<true>, GRID, BLOCK, SMEM, STREAM, __VA_ARGS__);  \
    else KERN<false><<<GRID, BLOCK, SMEM, STREAM>>>(__VA_ARGS__);                  \
    CUDA_CHECK(cudaGetLastError());                                                \
  } while (0)

void conv2(const bf16* x, const bf16* coef, int side, const bf16* base, int M, int block, int H, int group, bf16* y,
           cudaStream_t s, bool pdl) {
  if (M <= 0) return;
  if (H % 8 || group % 8 || H % group || block < 1 || x == y)
    qlog::fail("dfl2", "conv2: hidden %d, group %d, block %d%s", H, group, block, x == y ? ", in place" : "");
  DFL_GO(k_conv2, dim3(M, (H / 8 + 255) / 256), dim3(256), 0, s, pdl, x, coef, side, base, block, H, group, y);
}
void cand_pack(const SparseCand* rec, int M, Cand* out, cudaStream_t s, bool pdl) {
  if (M <= 0) return;
  const int n = M * kSelTop;
  DFL_GO(k_cand_pack, dim3((n + 127) / 128), dim3(128), 0, s, pdl, rec, n, out);
}
void cand_merge(const Cand* all, int W, int M, int* ids, float* x, cudaStream_t s, bool pdl) {
  if (M <= 0) return;
  if (W < 1 || W * kSelTop > 1024) qlog::fail("dfl2", "cand_merge: world %d", W);
  DFL_GO(k_cand_merge, dim3(M), dim3(W * kSelTop), 0, s, pdl, all, W * kSelTop, ids, x);
}
void sel_index(const int* ids, const int* anchor, int B, int block, int row0, int N, int* pidx, int* sidx,
               cudaStream_t s, bool pdl) {
  if (B <= 0 || N <= 0) return;
  const int n = B * N * kSelTop;
  DFL_GO(k_sel_index, dim3((n + 127) / 128), dim3(128), 0, s, pdl, ids, anchor, block, row0, N, n, pidx, sidx);
}
void sel_edges(const bf16* prow, const bf16* srow, const float* x, const bf16* hp, int B, int block, int row0, int N,
               int rank, float* S, cudaStream_t s, bool pdl) {
  if (B <= 0 || N <= 0) return;
  if (rank < 1 || rank > kSelRank) qlog::fail("dfl2", "sel_edges: rank %d (≤ %d)", rank, kSelRank);
  DFL_GO(k_sel_edges, dim3(B * N), dim3(kSelTop * kSelTop), 0, s, pdl, prow, srow, x, hp, block, row0, N, rank, S);
}
void sel_pick(const float* S, const int* ids, int B, int block, int row0, int N, int t, int nd, int* prev, int* drafts,
              float* qp, cudaStream_t s, bool pdl) {
  if (B <= 0) return;
  DFL_GO(k_sel_pick, dim3(B), dim3(32), 0, s, pdl, S, ids, block, row0, N, t, nd, prev, drafts, qp);
}
void sel_row(const float* S, const int* ids, const int* prev, int B, int block, int row0, int N, int t, float* q,
             long long ldq, int* old, cudaStream_t s, bool pdl) {
  if (B <= 0) return;
  DFL_GO(k_sel_row, dim3(B), dim3(32), 0, s, pdl, S, ids, prev, block, row0, N, t, q, ldq, old);
}
void fill_ninf(float* q, size_t n, cudaStream_t s) {
  if (!n) return;
  k_fill_ninf<<<int(std::min<size_t>((n + 255) / 256, 65535)), 256, 0, s>>>(q, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
}  // namespace PLUS_NS
