// idxsel.cuh — the indexer selection's kernels and launch helpers (contract, rule and paths: idxsel.h). Header only:
// a model's indexer .cu includes it at file scope (once per module) and instantiates the kernels with its rule R;
// everything here has internal linkage. Moved unchanged in arithmetic from GLM-5.3-Flash kernels/indexer (base dense
// path and merge, P2109 / P2112 k_dsel, P2111 k_merge2, the sampled path's k_t0 / k_csel, P2113 k_t0s / k_csels) and Hy4
// kernels/indexpool (the same base, P2114's k_t0g / k_cselg = k_t0 / k_csel) — integer selection only: every list is
// the exact set of the rule, so its bits do not depend on the kernel that produced it. Rules with longer lists
// (kList ≤ 2048), single-token pools or wider pages (GLM-5.3: 2048 / 1 / 256) take the same kernels with L entries a
// list (k_dsel / k_csels L / 512 a thread) and k_mergew for the merges; a rule without those members compiles to the
// kernels as they were (512 entries, 64-pool pages).
#pragma once
#include <algorithm>
#include <climits>

#include "core/log.h"  // CUDA_CHECK (p380::launch)
#include "core/split.h"
#include "kernels/idxsel/idxsel.h"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace idxsel {
namespace {

constexpr unsigned kFull = 0xffffffffu;

// the order key: the high word of core/split.h topk_key (fp32 bits order-preserving, −0 as +0)
__device__ __forceinline__ uint32_t okey(float f) { return uint32_t(topk_key(f, 0) >> 32); }
__device__ __forceinline__ uint64_t key64(uint32_t k, int g) { return (uint64_t(k) << 32) | uint32_t(~uint32_t(g)); }

template <bool PDL>
__device__ __forceinline__ void enter() {
  if constexpr (PDL) p380::enter();  // P380 dec_pdl
}

__device__ __forceinline__ int find_seq(const Seq* s, int B, int r) {
  for (int i = 0; i < B; i++)
    if (r >= s[i].row0 && r < s[i].row0 + s[i].n) return i;
  return -1;
}
// the row's position, or −1 (a padding row: no sequence)
__device__ __forceinline__ int row_pos(const Seq* s, int B, int r) {
  const int si = find_seq(s, B, r);
  return si < 0 ? -1 : s[si].pos0 + r - s[si].row0;
}
template <class R>
__device__ __forceinline__ int row_ul(const Seq* s, int B, int r, int rank, int nrank) {
  const int si = find_seq(s, B, r);
  return si < 0 ? 0 : row_local<R>(s[si].pos0 + r - s[si].row0, rank, nrank);
}

// ---- the radix walk ------------------------------------------------------------------------------------------------
// Exact top-K by the unique key64: radix select, 8-bit digits from the top, stopping once the threshold bin is taken
// whole. Returns T: selected ⇔ key64 ≥ T. kof(i) / gof(i): entry i's okey / pool (gof < 0: no entry). Blocks of ≥ 256
// threads (multiple of 32).
struct RadixSh {
  int hist[256];
  int wsum[8];
  int bsel, need, hb;
};
template <class KF, class GF>
__device__ uint64_t radix_kth(KF kof, int n, GF gof, int K, RadixSh& sh) {
  uint64_t pre = 0, msk = 0;
  int need = K;
  const int tid = threadIdx.x, lane = tid & 31;
  for (int shift = 56; shift >= 0; shift -= 8) {
    if (tid < 256) sh.hist[tid] = 0;
    __syncthreads();
    for (int b0 = 0; b0 < n; b0 += blockDim.x) {
      const int i = b0 + tid;
      int bin = -1;
      if (i < n) {
        const int g = gof(i);
        if (g >= 0) {
          const uint64_t k = key64(kof(i), g);
          if ((k & msk) == pre) bin = int((k >> shift) & 255);
        }
      }
      const unsigned m = __match_any_sync(kFull, bin);
      if (bin >= 0 && lane == __ffs(m) - 1) atomicAdd(&sh.hist[bin], __popc(m));
    }
    __syncthreads();
    int v = 0, h = 0;
    if (tid < 256) {
      h = sh.hist[255 - tid], v = h;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(kFull, v, o);
        if (lane >= o) v += u;
      }
      if (lane == 31) sh.wsum[tid >> 5] = v;
    }
    __syncthreads();
    if (tid < 256) {
      int base = 0;
      for (int j = 0; j < (tid >> 5); j++) base += sh.wsum[j];
      const int incl = base + v, excl = incl - h;
      if (incl >= need && excl < need) sh.bsel = 255 - tid, sh.need = need - excl, sh.hb = h;
    }
    __syncthreads();
    const int b = sh.bsel;
    need = sh.need;
    pre |= uint64_t(b) << shift, msk |= uint64_t(255) << shift;
    const bool done = sh.hb == need;
    __syncthreads();
    if (done) break;
  }
  return pre;
}

// exclusive block scan of one int a thread (512 threads); *total = the sum
__device__ int block_excl(int v, int* wsum, int* total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(kFull, x, o);
    if (lane >= o) x += u;
  }
  if (lane == 31) wsum[w] = x;
  __syncthreads();
  int base = 0, all = 0;
  for (int j = 0; j < 16; j++) {
    if (j < w) base += wsum[j];
    all += wsum[j];
  }
  *total = all;
  __syncthreads();
  return base + x - v;
}

// ---- lists -----------------------------------------------------------------------------------------------------------
// the unused entries [cnt, L) (and the count, kCountLast) — L = list_len<R>() (kList unless the rule sets it)
template <class R>
__device__ __forceinline__ Cand unused(int i, int cnt) {
  return {R::kCountLast && i == list_len<R>() - 1 ? uint32_t(cnt) : 0u, INT_MAX};
}
template <class R>
__device__ __forceinline__ void list_tail(Cand* o, int cnt) {
  for (int i = cnt + threadIdx.x; i < list_len<R>(); i += blockDim.x) o[i] = unused<R>(i, cnt);
}
// entries of a list
template <class R>
__device__ __forceinline__ int list_count(const Cand* a) {
  constexpr int L = list_len<R>();
  if constexpr (R::kCountLast) {
    return int(a[L - 1].key);
  } else {  // before the first unused one (binary search)
    int lo = 0, hi = L;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (a[mid].g != INT_MAX) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
}
template <class R>
__device__ __forceinline__ void check_rule() {
  constexpr int L = list_len<R>(), PG = page_len<R>();
  static_assert(L >= kList && L <= kListMax && (L & (L - 1)) == 0, "kList: a power of two, 512 … 2048");
  static_assert(PG >= 64 && (PG & (PG - 1)) == 0, "kPage: a power of two ≥ 64 (the 64-entry local blocks)");
  static_assert(R::kTop <= L && (!R::kCountLast || R::kTop < L), "kTop: ≤ kList entries (count: one spare)");
  static_assert(R::kPool == 4 || R::kPool == 1, "token lists: int4 rows (4-token pools) or single tokens");
  static_assert(R::kLd >= R::kPool * R::kTop && R::kLd % 4 == 0, "kLd: the selected pools' tokens fit, 16-byte rows");
  static_assert(ratio_of<R>() == 1 || (R::kPool == 1 && !R::kOwnTail), "kRatio: entry lists (kPool 1, no own tail)");
}
// the 512-entry kernels' rules (k_merge, k_merge2: static shared memory for 512-entry lists, int4 token rows)
template <class R>
__device__ __forceinline__ void check_rule512() {
  check_rule<R>();
  static_assert(list_len<R>() == kList && R::kPool == 4, "k_merge / k_merge2: 512-entry lists of 4-token pools");
}
// final list of a row with no scores (kDense, U ≤ kTop): every token 0 … p (none when the row is padding)
template <class R, int NT>
__device__ __forceinline__ bool dense_row(int p, int row, int* idx, int* cntout) {
  if constexpr (R::kDense) {
    if (pools<R>(p) <= R::kTop) {
      int* orow = idx + (size_t)row * R::kLd;
      if constexpr (ratio_of<R>() > 1) {  // entry lists: every entry 0 … U − 1
        const int U = pools<R>(p);
        for (int i = threadIdx.x; i < R::kLd; i += NT) orow[i] = i < U ? i : -1;
        if (R::kCount && threadIdx.x == 0) cntout[row] = U;
      } else {
        for (int i = threadIdx.x; i < R::kLd; i += NT) orow[i] = i <= p ? i : -1;
        if (R::kCount && threadIdx.x == 0) cntout[row] = p + 1;
      }
      return true;
    }
  }
  return false;
}
// final list after its K selected pools' tokens: the tail kPool·U … p, then −1 (and the count)
template <class R, int NT>
__device__ __forceinline__ void final_tail(int* orow, int K, int p, int row, int* cntout) {
  if constexpr (ratio_of<R>() > 1) {  // entry lists: every entry is scored, no tail
    for (int i = K + threadIdx.x; i < R::kLd; i += NT) orow[i] = -1;
    if (R::kCount && threadIdx.x == 0) cntout[row] = K;
    return;
  }
  const int U = pools<R>(p);
  for (int i = R::kPool * K + threadIdx.x; i < R::kLd; i += NT) {
    const int tk = R::kPool * U + i - R::kPool * K;
    orow[i] = tk <= p ? tk : -1;
  }
  if (R::kCount && threadIdx.x == 0) cntout[row] = R::kPool * K + (p + 1 - R::kPool * U);
}

// ---- dense path ------------------------------------------------------------------------------------------------------
// level 0: grid (chunks of kC0 local pools, rows) → lists [row][chunk][L], g ascending
template <class R, bool PDL = false>
__global__ void __launch_bounds__(512) k_sel0(const float* __restrict__ L, int ldl, const Seq* __restrict__ seqs, int B,
                                              int r0, int rank, int nrank, Cand* __restrict__ out, int nch) {
  check_rule<R>();
  enter<PDL>();
  __shared__ uint32_t sk[kC0];
  __shared__ RadixSh sh;
  __shared__ int wsum[16];
  const int r = r0 + blockIdx.y, ch = blockIdx.x, tid = threadIdx.x;
  Cand* o = out + ((size_t)blockIdx.y * nch + ch) * list_len<R>();
  const int ul = row_ul<R>(seqs, B, r, rank, nrank);
  const int lo = ch * kC0, n = max(0, min(kC0, ul - lo)), K = min(R::kTop, n);
  const float* Lr = L + (size_t)blockIdx.y * ldl + lo;
  for (int i = tid; i < n; i += 512) sk[i] = okey(Lr[i]);
  __syncthreads();
  auto gof = [=](int i) { return global<R>(lo + i, rank, nrank); };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = n > K ? radix_kth(kof, n, gof, K, sh) : 0;
  constexpr int kPer = kC0 / 512;
  int cn = 0;
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    cn += i < n && key64(sk[i], gof(i)) >= T;
  }
  int total;
  int pos = block_excl(cn, wsum, &total);
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    if (i < n && key64(sk[i], gof(i)) >= T) o[pos++] = {sk[i], gof(i)};
  }
  list_tail<R>(o, total);
}

// merge ≤ kFan sorted lists (row r: list l at in + r·rs + l·ls) → the top min(kTop, Σ counts), g ascending.
// Final: the token list idx [row][kLd] (+ cnt) instead (positions from seqs).
template <class R, bool kFinal, bool PDL = false>
__global__ void __launch_bounds__(512) k_merge(const Cand* __restrict__ in, long rs, long ls, int nin,
                                               Cand* __restrict__ out, int nout, const Seq* __restrict__ seqs, int B,
                                               int* __restrict__ idx, int* __restrict__ cntout) {
  check_rule512<R>();
  enter<PDL>();
  __shared__ uint32_t sk[kFan * kList];
  __shared__ int sg[kFan * kList];
  __shared__ short pre[kFan][kList + 1];
  __shared__ int cnt[kFan];
  __shared__ RadixSh sh;
  const int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int p = -1;
  if (kFinal) {
    p = row_pos(seqs, B, row);
    if (dense_row<R, 512>(p, row, idx, cntout)) return;
  }
  const int l0 = kFan * blockIdx.x, nl = min(kFan, nin - l0);
  if (tid < kFan) cnt[tid] = tid < nl ? list_count<R>(in + row * rs + (l0 + tid) * ls) : 0;
  __syncthreads();
  for (int i = tid; i < kFan * kList; i += 512) {
    const int li = i / kList, j = i % kList;
    if (li < nl && j < cnt[li]) {
      const Cand e = in[row * rs + (l0 + li) * ls + j];
      sk[i] = e.key, sg[i] = e.g;
    } else {
      sk[i] = 0, sg[i] = INT_MAX;
    }
  }
  __syncthreads();
  int total = 0;
  for (int j = 0; j < kFan; j++) total += cnt[j];
  const int K = min(R::kTop, total);
  auto gof = [&](int i) { return sg[i] == INT_MAX ? -1 : sg[i]; };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = total > K ? radix_kth(kof, nl * kList, gof, K, sh) : 0;
  // per-list exclusive prefix of the selected (warp per list, 16 entries a lane)
  if (w < nl) {
    int cn = 0;
    bool f[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int i = w * kList + 16 * lane + j;
      f[j] = sg[i] != INT_MAX && key64(sk[i], sg[i]) >= T;
      cn += f[j];
    }
    int x = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kFull, x, o);
      if (lane >= o) x += u;
    }
    int e = x - cn;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      pre[w][16 * lane + j] = short(e);
      e += f[j];
    }
    if (lane == 31) pre[w][kList] = short(x);
  }
  __syncthreads();
  int* orow = kFinal ? idx + (size_t)row * R::kLd : nullptr;
  Cand* olist = kFinal ? nullptr : out + ((size_t)row * nout + blockIdx.x) * kList;
  for (int i = tid; i < nl * kList; i += 512) {
    const int li = i / kList, j = i % kList, g = sg[i];
    if (g == INT_MAX || key64(sk[i], g) < T) continue;
    int pos = pre[li][j];
    for (int m = 0; m < nl; m++) {
      if (m == li) continue;
      int lo = 0, hi = cnt[m];  // lower_bound of g in list m
      const int* a = sg + m * kList;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < g) lo = mid + 1;
        else hi = mid;
      }
      pos += pre[m][lo];
    }
    if (kFinal) reinterpret_cast<int4*>(orow)[pos] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
    else olist[pos] = {sk[i], g};
  }
  if (kFinal) final_tail<R, 512>(orow, K, p, row, cntout);
  else list_tail<R>(olist, K);
}

// GLM P2111: the final merge for ≤ 2 ranks — k_merge<final>'s algorithm (the same radix threshold on key64, per-list
// prefixes and lower-bound positions, the same token list) on 256 threads with the two lists' 10 KiB in shared memory
// (k_merge holds room for 8 lists: 41 KiB, 512 threads → ~2 rows an SM) — ~6 rows an SM overlap their loads and the
// token-row stores; whole-row int4 stores for the dense rows. The same bits. Grid: M rows.
constexpr int kM2Threads = 256;
template <class R, bool PDL = false>
__global__ void __launch_bounds__(kM2Threads) k_merge2(const Cand* __restrict__ in, long ls, int nin,
                                                       const Seq* __restrict__ seqs, int B, int* __restrict__ idx,
                                                       int* __restrict__ cntout) {
  check_rule512<R>();
  enter<PDL>();
  constexpr int NT = kM2Threads;
  __shared__ uint32_t sk[2 * kList];
  __shared__ int sg[2 * kList];
  __shared__ short pre[2][kList + 1];
  __shared__ int cnt[2];
  __shared__ RadixSh sh;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int p = row_pos(seqs, B, row);
  int* orow = idx + (size_t)row * R::kLd;
  if constexpr (R::kDense) {
    if (pools<R>(p) <= R::kTop) {  // every token 0 … p (none when the row is padding)
      for (int v = tid; v < R::kLd / 4; v += NT) {
        int4 o;
        const int i = 4 * v;
        o.x = i <= p ? i : -1, o.y = i + 1 <= p ? i + 1 : -1, o.z = i + 2 <= p ? i + 2 : -1, o.w = i + 3 <= p ? i + 3 : -1;
        reinterpret_cast<int4*>(orow)[v] = o;
      }
      if (R::kCount && tid == 0) cntout[row] = p + 1;
      return;
    }
  }
  const int nl = min(2, nin);
  if (tid < 2) cnt[tid] = tid < nl ? list_count<R>(in + row * kList + tid * ls) : 0;
  __syncthreads();
  for (int i = tid; i < 2 * kList; i += NT) {
    const int li = i / kList, j = i % kList;
    if (li < nl && j < cnt[li]) {
      const Cand e = in[row * kList + li * ls + j];
      sk[i] = e.key, sg[i] = e.g;
    } else {
      sk[i] = 0, sg[i] = INT_MAX;
    }
  }
  __syncthreads();
  const int total = cnt[0] + cnt[1];
  const int K = min(R::kTop, total);
  auto gof = [&](int i) { return sg[i] == INT_MAX ? -1 : sg[i]; };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = total > K ? radix_kth(kof, nl * kList, gof, K, sh) : 0;
  if (w < nl) {  // per-list exclusive prefix of the selected (warp per list, 16 entries a lane)
    int cn = 0;
    bool f[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int i = w * kList + 16 * lane + j;
      f[j] = sg[i] != INT_MAX && key64(sk[i], sg[i]) >= T;
      cn += f[j];
    }
    int x = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kFull, x, o);
      if (lane >= o) x += u;
    }
    int e = x - cn;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      pre[w][16 * lane + j] = short(e);
      e += f[j];
    }
    if (lane == 31) pre[w][kList] = short(x);
  }
  __syncthreads();
  for (int i = tid; i < nl * kList; i += NT) {
    const int li = i / kList, j = i % kList, g = sg[i];
    if (g == INT_MAX || key64(sk[i], g) < T) continue;
    int pos = pre[li][j];
    if (nl == 2) {
      const int m = li ^ 1;
      int lo = 0, hi = cnt[m];  // lower_bound of g in the other list
      const int* a = sg + m * kList;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < g) lo = mid + 1;
        else hi = mid;
      }
      pos += pre[m][lo];
    }
    reinterpret_cast<int4*>(orow)[pos] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
  }
  final_tail<R, NT>(orow, K, p, row, cntout);
}

// ---- wide lists (rules with kList > 512, or single-token pools) -------------------------------------------------------
// k_mergew: k_merge's algorithm (the same radix threshold on key64 over the union, per-list prefixes, lower-bound
// positions → the same lists) on ≤ kFanW lists of L entries a block, held in dynamic shared memory: sk / sg [F·L],
// prefixes [F][L + 1] (81,936 B at L 2048, F 4: one block an SM; mergew_init sets the limit). 16 warps: 16 / F warps a
// list, each a segment of L·F / 16 entries (16 a lane at L 2048), the segments' totals added in warp order. Final: the
// token list (single tokens for kPool 1, int4 rows for kPool 4), the tail and the count — GLM-5.3's merge of its 4 rank
// lists of 2048 in one block a row. Grid (cdiv(lists, F), rows).
template <class R>
__host__ __device__ constexpr size_t mergew_smem() {
  return size_t(kFanW) * list_len<R>() * 8 + ((size_t(kFanW) * (list_len<R>() + 1) * 2 + 15) & ~size_t(15));
}
template <class R, bool kFinal, bool PDL = false>
__global__ void __launch_bounds__(512) k_mergew(const Cand* __restrict__ in, long rs, long ls, int nin,
                                                Cand* __restrict__ out, int nout, const Seq* __restrict__ seqs, int B,
                                                int* __restrict__ idx, int* __restrict__ cntout) {
  check_rule<R>();
  enter<PDL>();
  constexpr int L = list_len<R>(), F = kFanW, WPL = 16 / F, SEG = L / WPL, EL = SEG / 32;
  static_assert(16 % F == 0 && SEG % 32 == 0 && EL <= 64, "k_mergew: whole warp segments of ≤ 64 entries a lane");
  extern __shared__ __align__(16) uint8_t smw[];
  uint32_t* const sk = reinterpret_cast<uint32_t*>(smw);
  int* const sg = reinterpret_cast<int*>(smw + size_t(F) * L * 4);
  short* const pre = reinterpret_cast<short*>(smw + size_t(F) * L * 8);  // [F][L + 1]
  __shared__ int cnt[F];
  __shared__ int wt[16];
  __shared__ RadixSh sh;
  const int row = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  int p = -1;
  if (kFinal) {
    p = row_pos(seqs, B, row);
    if (dense_row<R, 512>(p, row, idx, cntout)) return;
  }
  const int l0 = F * blockIdx.x, nl = min(F, nin - l0);
  if (tid < F) cnt[tid] = tid < nl ? list_count<R>(in + row * rs + (l0 + tid) * ls) : 0;
  __syncthreads();
  for (int i = tid; i < F * L; i += 512) {
    const int li = i / L, j = i % L;
    if (li < nl && j < cnt[li]) {
      const Cand e = in[row * rs + (l0 + li) * ls + j];
      sk[i] = e.key, sg[i] = e.g;
    } else {
      sk[i] = 0, sg[i] = INT_MAX;
    }
  }
  __syncthreads();
  int total = 0;
  for (int j = 0; j < F; j++) total += cnt[j];
  const int K = min(R::kTop, total);
  auto gof = [&](int i) { return sg[i] == INT_MAX ? -1 : sg[i]; };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = total > K ? radix_kth(kof, nl * L, gof, K, sh) : 0;
  {  // per-list exclusive prefix of the selected
    const int li = w / WPL, wsg = w % WPL, i0 = li * L + wsg * SEG + EL * lane;
    uint64_t f = 0;
    int cn = 0;
    if (li < nl) {
#pragma unroll
      for (int j = 0; j < EL; j++) {
        const int i = i0 + j;
        const bool s = sg[i] != INT_MAX && key64(sk[i], sg[i]) >= T;
        f |= uint64_t(s) << j, cn += s;
      }
    }
    int x = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kFull, x, o);
      if (lane >= o) x += u;
    }
    if (lane == 31) wt[w] = x;
    __syncthreads();
    if (li < nl) {
      int e = x - cn;
      for (int v = li * WPL; v < w; v++) e += wt[v];
      short* pl = pre + li * (L + 1) + wsg * SEG + EL * lane;
#pragma unroll
      for (int j = 0; j < EL; j++) {
        pl[j] = short(e);
        e += int((f >> j) & 1);
      }
      if (wsg == WPL - 1 && lane == 31) pre[li * (L + 1) + L] = short(e);
    }
  }
  __syncthreads();
  int* orow = kFinal ? idx + (size_t)row * R::kLd : nullptr;
  Cand* olist = kFinal ? nullptr : out + ((size_t)row * nout + blockIdx.x) * L;
  for (int i = tid; i < nl * L; i += 512) {
    const int li = i / L, j = i % L, g = sg[i];
    if (g == INT_MAX || key64(sk[i], g) < T) continue;
    int pos = pre[li * (L + 1) + j];
    for (int m = 0; m < nl; m++) {
      if (m == li) continue;
      int lo = 0, hi = cnt[m];  // lower_bound of g in list m
      const int* a = sg + m * L;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (a[mid] < g) lo = mid + 1;
        else hi = mid;
      }
      pos += pre[m * (L + 1) + lo];
    }
    if constexpr (kFinal) {
      if constexpr (R::kPool == 4) reinterpret_cast<int4*>(orow)[pos] = make_int4(4 * g, 4 * g + 1, 4 * g + 2, 4 * g + 3);
      else orow[pos] = g;
    } else {
      olist[pos] = {sk[i], g};
    }
  }
  if (kFinal) final_tail<R, 512>(orow, K, p, row, cntout);
  else list_tail<R>(olist, K);
}

// ---- sampled-bound path (Hy4 P2114): T0 and the candidates' top K -------------------------------------------------------
// sample keys Lk [rows][ldl] → T0 = the K-th largest key64 of the row's sample (0 when it has ≤ K); cnt = 0.
// app (GLM P2110): the sample's keys ≥ T0 appended to the row's candidates (cnt = their number) — the model's score pass
// then scores only the pools outside the sample: the same candidate set without scoring the sample twice. 256 threads.
template <class R>
__global__ void __launch_bounds__(256) k_t0(const uint32_t* __restrict__ Lk, int ldl, const Seq* __restrict__ seqs,
                                            int B, int r0, int rank, int nrank, int st, uint64_t* __restrict__ T0,
                                            int* __restrict__ cnt, uint32_t* __restrict__ ck, int* __restrict__ cg,
                                            long cand_ld, int app) {
  __shared__ RadixSh sh;
  __shared__ int nap;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int n = sample_count(row_ul<R>(seqs, B, r, rank, nrank), st);
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  auto gof = [=](int i) { return global<R>(sample_lg(i, st), rank, nrank); };
  if (!app) {
    if (tid == 0) cnt[blockIdx.x] = 0;
    if (n <= R::kTop) {
      if (tid == 0) T0[blockIdx.x] = 0;
      return;
    }
    auto kof = [=](int i) { return kr[i]; };
    const uint64_t T = radix_kth(kof, n, gof, R::kTop, sh);
    if (tid == 0) T0[blockIdx.x] = T;
    return;
  }
  auto kof = [=](int i) { return kr[i]; };
  const uint64_t T = n > R::kTop ? radix_kth(kof, n, gof, R::kTop, sh) : 0;
  if (tid == 0) T0[blockIdx.x] = T, nap = 0;
  __syncthreads();
  const int lane = tid & 31;
  uint32_t* ko = ck + (size_t)blockIdx.x * cand_ld;
  int* go = cg + (size_t)blockIdx.x * cand_ld;
  for (int b0 = 0; b0 < n; b0 += 256) {
    const int i = b0 + tid;
    const uint32_t k = i < n ? kr[i] : 0u;
    const int g = i < n ? gof(i) : 0;
    const bool keep = i < n && key64(k, g) >= T;
    const unsigned bal = __ballot_sync(kFull, keep);
    int at = 0;
    if (lane == 0 && bal) at = atomicAdd(&nap, __popc(bal));
    at = __shfl_sync(kFull, at, 0);
    if (keep) {
      const int o = at + __popc(bal & ((1u << lane) - 1));
      ko[o] = k, go[o] = g;
    }
  }
  __syncthreads();
  if (tid == 0) cnt[blockIdx.x] = nap;
}
// candidates ck / cg [rows][ld] (cnt each) → the top K by key64, sorted by g (bitonic over L, pads INT_MAX) → list.
// 256 threads.
template <class R>
__global__ void __launch_bounds__(256) k_csel(const uint32_t* __restrict__ ck, const int* __restrict__ cg, long ld,
                                              const int* __restrict__ cnt, const Seq* __restrict__ seqs, int B, int r0,
                                              int rank, int nrank, Cand* __restrict__ out) {
  check_rule<R>();
  constexpr int L = list_len<R>();
  __shared__ RadixSh sh;
  __shared__ uint32_t sk[L];
  __shared__ int sg[L];
  __shared__ int nsel;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int K = min(R::kTop, row_ul<R>(seqs, B, r, rank, nrank)), cn = cnt[blockIdx.x];
  const uint32_t* kr = ck + (size_t)blockIdx.x * ld;
  const int* gr = cg + (size_t)blockIdx.x * ld;
  auto gof = [=](int i) { return gr[i]; };
  auto kof = [=](int i) { return kr[i]; };
  const uint64_t T = cn > K ? radix_kth(kof, cn, gof, K, sh) : 0;
  if (tid == 0) nsel = 0;
  __syncthreads();
  for (int i = tid; i < cn; i += 256) {
    const uint32_t k = kr[i];
    const int g = gr[i];
    if (key64(k, g) >= T) {
      const int at = atomicAdd(&nsel, 1);
      sk[at] = k, sg[at] = g;
    }
  }
  __syncthreads();
  for (int i = K + tid; i < L; i += 256) sk[i] = 0, sg[i] = INT_MAX;
  __syncthreads();
  for (int k = 2; k <= L; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int h = 0; h < L / 256; h++) {
        const int i = tid + 256 * h, ixj = i ^ j;
        if (ixj > i) {
          const bool up = (i & k) == 0;
          const int a = sg[i], b = sg[ixj];
          if ((a > b) == up) {
            sg[i] = b, sg[ixj] = a;
            const uint32_t t = sk[i];
            sk[i] = sk[ixj], sk[ixj] = t;
          }
        }
      }
      __syncthreads();
    }
  Cand* o = out + (size_t)blockIdx.x * L;
  for (int i = tid; i < K; i += 256) o[i] = {sk[i], sg[i]};
  list_tail<R>(o, K);
}

// ---- 11-bit prefix levels (GLM P2109 / P2112 / P2113) ---------------------------------------------------------------------
// GLM P2109 idx_dec_sel: one CTA a row selecting from its okeys at the local index — the exact count of the keys per
// 11-bit prefix (2048 bins, then the threshold bin's next 11 bits, then the last 10, while the threshold prefix still
// has more than `cap` members); keys above the threshold prefix are selected, its members (≤ cap) collected and the
// rest of the K taken from them by the radix rule (key64: higher score, then lower pool); exact ties beyond cap at the
// full 32 bits: the lowest pools first, in index order. Sorted by g (bitonic) → the dense path's list, the same bits.
// kHist (GLM P2112): the first level's counts are the score pass's gh [rows][2048], and the key passes load 4 uint4 a
// thread ahead (the same counts, the same members: the lists do not depend on the order keys are visited in).
// Lk [rows][ldl] (16-byte rows) → out [rows][L]; cap ≤ dsel_cap<R>() (kDselCap for 512-entry lists, else kDselCapW:
// the static shared memory of 2048-entry lists; tests: less). L / 512 list entries a thread.
constexpr int kDselThreads = 512, kDselCap = 3072, kDselCapW = 2048;
template <int L, int CAP>
struct DselShT {
  int hist[2048];
  uint32_t sk[L];
  int sg[L];
  uint32_t ck[CAP];
  int cg[CAP];
  int wsum[kDselThreads / 32];
  int nsel, ncand, dsel, dneed, dcnt;
  RadixSh rsh;
};
using DselSh = DselShT<kList, kDselCap>;
template <class R>
__host__ __device__ constexpr int dsel_cap() {
  return list_len<R>() == kList ? kDselCap : kDselCapW;
}
template <class R, bool PDL = false, bool kHist = false>
__global__ void __launch_bounds__(kDselThreads) k_dsel(const uint32_t* __restrict__ Lk, int ldl,
                                                       const Seq* __restrict__ seqs, int B, int r0, int rank, int nrank,
                                                       Cand* __restrict__ out, int cap, const int* __restrict__ gh) {
  check_rule<R>();
  enter<PDL>();
  constexpr int kNT = kDselThreads, L = list_len<R>(), E = L / kNT;  // list entries a thread
  static_assert(L % kNT == 0, "whole list entries a thread");
  __shared__ DselShT<L, dsel_cap<R>()> sh;
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int ul = row_ul<R>(seqs, B, r, rank, nrank);
  Cand* o = out + (size_t)blockIdx.x * L;
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  if (ul <= R::kTop) {  // every local pool (none for rows whose pools all fit the top: the merge lists their tokens)
    for (int i = tid; i < ul; i += kNT) o[i] = {kr[i], global<R>(i, rank, nrank)};
    list_tail<R>(o, ul);
    return;
  }
  const int n4 = ul >> 2;  // whole uint4s; the rest (< 4) by thread 0
  auto each = [&](auto&& f) {
    constexpr int U = kHist ? 4 : 1;  // uint4s a thread in flight
    const uint4* kr4 = reinterpret_cast<const uint4*>(kr);
    for (int v0 = tid; v0 < n4; v0 += U * kNT) {
      uint4 x[U];
#pragma unroll
      for (int u = 0; u < U; u++) x[u] = v0 + u * kNT < n4 ? __ldg(kr4 + v0 + u * kNT) : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int v = v0 + u * kNT;
        if (v < n4) f(4 * v, x[u].x), f(4 * v + 1, x[u].y), f(4 * v + 2, x[u].z), f(4 * v + 3, x[u].w);
      }
    }
    if (tid == 0)
      for (int i = 4 * n4; i < ul; i++) f(i, kr[i]);
  };

  // threshold prefix: P = the top hb bits of the K-th key; need = how many of its members are selected
  uint32_t P = 0;
  int hb = 0, need = R::kTop, dcnt = 0;
  for (;;) {
    const int wd = hb < 22 ? 11 : 10, sh_ = 32 - hb - wd, nb = 1 << wd;
    if (kHist && hb == 0) {  // P2112: the score pass counted the first level
      for (int i = tid; i < 2048; i += kNT) sh.hist[i] = __ldg(gh + (size_t)blockIdx.x * 2048 + i);
    } else {
      for (int i = tid; i < 2048; i += kNT) sh.hist[i] = 0;
      __syncthreads();
      each([&](int, uint32_t k) {
        if (hb == 0 || (k >> (32 - hb)) == P) atomicAdd(&sh.hist[(k >> sh_) & (nb - 1)], 1);
      });
    }
    __syncthreads();
    // from the top digit down: thread t owns digits nb − 1 − 4t … nb − 4 − 4t (none when 4t ≥ nb)
    int hv[4], s = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int d = nb - 1 - 4 * tid - j;
      hv[j] = d >= 0 ? sh.hist[d] : 0;
      s += hv[j];
    }
    int x = s;
#pragma unroll
    for (int of = 1; of < 32; of <<= 1) {
      const int u = __shfl_up_sync(kFull, x, of);
      if (lane >= of) x += u;
    }
    if (lane == 31) sh.wsum[w] = x;
    __syncthreads();
    int above = x - s;
    for (int j = 0; j < w; j++) above += sh.wsum[j];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (above < need && above + hv[j] >= need) sh.dsel = nb - 1 - 4 * tid - j, sh.dneed = need - above, sh.dcnt = hv[j];
      above += hv[j];
    }
    __syncthreads();
    P = hb == 0 ? uint32_t(sh.dsel) : (P << wd) | uint32_t(sh.dsel);
    hb += wd, need = sh.dneed, dcnt = sh.dcnt;
    __syncthreads();
    if (dcnt <= cap || hb == 32) break;
  }

  // selected: keys above the prefix; collected: its members (when ≤ cap)
  if (tid == 0) sh.nsel = 0, sh.ncand = 0;
  __syncthreads();
  const bool fits = dcnt <= cap;
  const int shp = 32 - hb;
  each([&](int i, uint32_t k) {
    const uint32_t pk = shp == 0 ? k : k >> shp;
    if (pk > P) {
      const int at = atomicAdd(&sh.nsel, 1);
      sh.sk[at] = k, sh.sg[at] = global<R>(i, rank, nrank);
    } else if (pk == P && fits) {
      const int at = atomicAdd(&sh.ncand, 1);
      sh.ck[at] = k, sh.cg[at] = global<R>(i, rank, nrank);
    }
  });
  __syncthreads();
  if (fits) {
    auto kof = [&](int i) { return sh.ck[i]; };
    auto gof = [&](int i) { return sh.cg[i]; };
    const uint64_t T = dcnt > need ? radix_kth(kof, dcnt, gof, need, sh.rsh) : 0;
    for (int i = tid; i < dcnt; i += kNT)
      if (key64(sh.ck[i], sh.cg[i]) >= T) {
        const int at = atomicAdd(&sh.nsel, 1);
        sh.sk[at] = sh.ck[i], sh.sg[at] = sh.cg[i];
      }
  } else {  // > cap keys equal to P (all 32 bits): the lowest pools of them, in index order
    int b0 = 0, left = need;
    while (left > 0 && b0 < ul) {
      const int i = b0 + tid;
      const bool m = i < ul && kr[i] == P;
      const unsigned bal = __ballot_sync(kFull, m);
      if (lane == 0) sh.wsum[w] = __popc(bal);
      __syncthreads();
      int before = 0, tot = 0;
      for (int j = 0; j < kNT / 32; j++) before += j < w ? sh.wsum[j] : 0, tot += sh.wsum[j];
      const int pos = before + __popc(bal & ((1u << lane) - 1));
      if (m && pos < left) {
        const int at = atomicAdd(&sh.nsel, 1);
        sh.sk[at] = P, sh.sg[at] = global<R>(i, rank, nrank);
      }
      left -= min(tot, left), b0 += kNT;
      __syncthreads();
    }
  }
  if constexpr (R::kTop < L) {  // (K = L: every entry selected)
    __syncthreads();
#pragma unroll
    for (int h = 0; h < E; h++) {
      const int i = tid + kNT * h;
      if (i >= R::kTop) sh.sk[i] = 0, sh.sg[i] = INT_MAX;
    }
  }
  __syncthreads();
  // the K selected (unordered) → ascending g
  for (int k = 2; k <= L; k <<= 1)
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int h = 0; h < E; h++) {
        const int i = tid + kNT * h, ixj = i ^ j;
        if (ixj > i) {
          const bool up = (i & k) == 0;
          const int a = sh.sg[i], b = sh.sg[ixj];
          if ((a > b) == up) {
            sh.sg[i] = b, sh.sg[ixj] = a;
            const uint32_t tk = sh.sk[i];
            sh.sk[i] = sh.sk[ixj], sh.sk[ixj] = tk;
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
  for (int h = 0; h < E; h++) {
    const int i = tid + kNT * h;
    o[i] = i < R::kTop ? Cand{sh.sk[i], sh.sg[i]} : unused<R>(i, R::kTop);
  }
}

// GLM P2113 idx_pf_hist: the sampled bound's two row kernels in P2109's form — exact counts of 11-bit key prefixes (then
// the threshold prefix's next 11 bits, then the last 10, while it has more than a cap of members), keys read with 4
// uint4 a thread in flight — instead of the radix over 8-bit digits of key64 (a __match_any_sync and both key and pool
// arrays per pass, 4–6 passes over global memory):
//   k_t0s   T0 = the lower edge of the threshold prefix of the sample's K-th key (a prefix with ≤ kT0Cap members, or
//           all 32 bits) — a lower bound of the row's K-th key64 as k_t0's T0 (≥ K sample keys are ≥ it), so the
//           candidates ⊇ the row's top K (a few more than k_t0's when the prefix has members below the K-th); the
//           sample's keys ≥ T0 appended (app, P2110) as k_t0
//   k_csels the exact top K of the candidates: keys above the threshold prefix, the rest of the K from its members by
//           the radix on key64; > kCselCap members sharing all 32 bits: the radix over every candidate; sorted by pool
//           (bitonic) — k_csel's list, the same bits
constexpr int kLvThreads = 512;
constexpr int kT0Cap = 32;     // k_t0s: threshold prefix members at most (else refined)
constexpr int kCselCap = 2048; // k_csels: members collected at most (else refined)
struct LvSh {
  int hist[2048];
  int wsum[kLvThreads / 32];
  int dsel, dneed, dcnt;
};

// keys kr[0, n) visited with 4 uint4 a thread in flight (kr 16-byte aligned)
template <class F>
__device__ __forceinline__ void each_key(const uint32_t* __restrict__ kr, int n, F&& f) {
  constexpr int U = 4, kNT = kLvThreads;
  const int tid = threadIdx.x, n4 = n >> 2;
  const uint4* kr4 = reinterpret_cast<const uint4*>(kr);
  for (int v0 = tid; v0 < n4; v0 += U * kNT) {
    uint4 x[U];
#pragma unroll
    for (int u = 0; u < U; u++) x[u] = v0 + u * kNT < n4 ? __ldg(kr4 + v0 + u * kNT) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int v = v0 + u * kNT;
      if (v < n4) f(4 * v, x[u].x), f(4 * v + 1, x[u].y), f(4 * v + 2, x[u].z), f(4 * v + 3, x[u].w);
    }
  }
  if (tid == 0)
    for (int i = 4 * n4; i < n; i++) f(i, kr[i]);
}

// P2109's levels: P = the top hb bits of the K-th largest key (okey), need = how many keys with that prefix are among
// the top K, dcnt = how many keys have it; refined while dcnt > cap and hb < 32
__device__ void levels(const uint32_t* __restrict__ kr, int n, int K, int cap, LvSh& sh, uint32_t& P, int& hb,
                       int& need, int& dcnt) {
  constexpr int kNT = kLvThreads;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  P = 0, hb = 0, need = K, dcnt = 0;
  for (;;) {
    const int wd = hb < 22 ? 11 : 10, sh_ = 32 - hb - wd, nb = 1 << wd;
    for (int i = tid; i < 2048; i += kNT) sh.hist[i] = 0;
    __syncthreads();
    const uint32_t Pc = P;
    const int hbc = hb;
    each_key(kr, n, [&](int, uint32_t k) {
      if (hbc == 0 || (k >> (32 - hbc)) == Pc) atomicAdd(&sh.hist[(k >> sh_) & (nb - 1)], 1);
    });
    __syncthreads();
    int hv[4], s = 0;  // thread t owns digits nb − 1 − 4t … nb − 4 − 4t
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int d = nb - 1 - 4 * tid - j;
      hv[j] = d >= 0 ? sh.hist[d] : 0;
      s += hv[j];
    }
    int x = s;
#pragma unroll
    for (int of = 1; of < 32; of <<= 1) {
      const int u = __shfl_up_sync(kFull, x, of);
      if (lane >= of) x += u;
    }
    if (lane == 31) sh.wsum[w] = x;
    __syncthreads();
    int above = x - s;
    for (int j = 0; j < w; j++) above += sh.wsum[j];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (above < need && above + hv[j] >= need) sh.dsel = nb - 1 - 4 * tid - j, sh.dneed = need - above, sh.dcnt = hv[j];
      above += hv[j];
    }
    __syncthreads();
    P = hb == 0 ? uint32_t(sh.dsel) : (P << wd) | uint32_t(sh.dsel);
    hb += wd, need = sh.dneed, dcnt = sh.dcnt;
    __syncthreads();
    if (dcnt <= cap || hb == 32) break;
  }
}

// sample keys Lk [rows][ldl] → T0 [rows] (and with app: the sample's keys ≥ T0 appended, cnt = their number; else cnt 0)
template <class R>
__global__ void __launch_bounds__(kLvThreads) k_t0s(const uint32_t* __restrict__ Lk, int ldl,
                                                    const Seq* __restrict__ seqs, int B, int r0, int rank, int nrank,
                                                    int st, uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                                    uint32_t* __restrict__ ck, int* __restrict__ cg, long cand_ld,
                                                    int app) {
  constexpr int kNT = kLvThreads;
  __shared__ LvSh sh;
  __shared__ int nap;
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int n = sample_count(row_ul<R>(seqs, B, r, rank, nrank), st);
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  uint32_t lo = 0;  // T0 = lo << 32
  if (n > R::kTop) {
    uint32_t P;
    int hb, need, dcnt;
    levels(kr, n, R::kTop, kT0Cap, sh, P, hb, need, dcnt);
    lo = hb == 32 ? P : P << (32 - hb);
  }
  if (tid == 0) T0[blockIdx.x] = uint64_t(lo) << 32, nap = 0;
  if (!app) {
    if (tid == 0) cnt[blockIdx.x] = 0;
    return;
  }
  __syncthreads();
  uint32_t* ko = ck + (size_t)blockIdx.x * cand_ld;
  int* go = cg + (size_t)blockIdx.x * cand_ld;
  for (int b0 = 0; b0 < n; b0 += kNT) {
    const int i = b0 + tid;
    const uint32_t k = i < n ? kr[i] : 0u;
    const bool keep = i < n && k >= lo;
    const unsigned bal = __ballot_sync(kFull, keep);
    int at = 0;
    if (lane == 0 && bal) at = atomicAdd(&nap, __popc(bal));
    at = __shfl_sync(kFull, at, 0);
    if (keep) {
      const int o = at + __popc(bal & ((1u << lane) - 1));
      ko[o] = k, go[o] = global<R>(sample_lg(i, st), rank, nrank);
    }
  }
  __syncthreads();
  if (tid == 0) cnt[blockIdx.x] = nap;
}

// candidates ck / cg [rows][ld] (16-byte rows; cnt each) → the top K = min(kTop, local pools) by key64, sorted by g
template <class R>
__global__ void __launch_bounds__(kLvThreads) k_csels(const uint32_t* __restrict__ ck, const int* __restrict__ cg,
                                                      long ld, const int* __restrict__ cnt,
                                                      const Seq* __restrict__ seqs, int B, int r0, int rank, int nrank,
                                                      Cand* __restrict__ out) {
  check_rule<R>();
  constexpr int kNT = kLvThreads, L = list_len<R>(), E = L / kNT;  // list entries a thread
  static_assert(L % kNT == 0, "whole list entries a thread");
  __shared__ LvSh sh;
  __shared__ RadixSh rsh;
  __shared__ uint32_t sk[L];
  __shared__ int sg[L];
  __shared__ uint32_t mk[kCselCap];
  __shared__ int mg[kCselCap];
  __shared__ int nsel, nmem;
  const int r = r0 + blockIdx.x, tid = threadIdx.x;
  const int K = min(R::kTop, row_ul<R>(seqs, B, r, rank, nrank)), cn = cnt[blockIdx.x];
  const uint32_t* kr = ck + (size_t)blockIdx.x * ld;
  const int* gr = cg + (size_t)blockIdx.x * ld;
  if (tid == 0) nsel = 0, nmem = 0;
  __syncthreads();
  if (cn <= K) {  // every candidate (cn = K: k_csel's T = 0)
    for (int i = tid; i < cn; i += kNT) sk[i] = kr[i], sg[i] = gr[i];
    if (tid == 0) nsel = cn;
  } else {
    uint32_t P;
    int hb, need, dcnt;
    levels(kr, cn, K, kCselCap, sh, P, hb, need, dcnt);
    if (dcnt <= kCselCap) {  // keys above the prefix; its members collected
      const int shp = 32 - hb;
      each_key(kr, cn, [&](int i, uint32_t k) {
        const uint32_t pk = shp == 0 ? k : k >> shp;
        if (pk > P) {
          const int at = atomicAdd(&nsel, 1);
          sk[at] = k, sg[at] = __ldg(gr + i);
        } else if (pk == P) {
          const int at = atomicAdd(&nmem, 1);
          mk[at] = k, mg[at] = __ldg(gr + i);
        }
      });
      __syncthreads();
      auto kof = [&](int i) { return mk[i]; };
      auto gof = [&](int i) { return mg[i]; };
      const uint64_t T = dcnt > need ? radix_kth(kof, dcnt, gof, need, rsh) : 0;
      for (int i = tid; i < dcnt; i += kNT)
        if (key64(mk[i], mg[i]) >= T) {
          const int at = atomicAdd(&nsel, 1);
          sk[at] = mk[i], sg[at] = mg[i];
        }
    } else {  // > kCselCap candidates equal the K-th key in all 32 bits: the radix over every candidate
      auto kof = [=](int i) { return kr[i]; };
      auto gof = [=](int i) { return gr[i]; };
      const uint64_t T = radix_kth(kof, cn, gof, K, rsh);
      for (int i = tid; i < cn; i += kNT) {
        const uint32_t k = kr[i];
        const int g = gr[i];
        if (key64(k, g) >= T) {
          const int at = atomicAdd(&nsel, 1);
          sk[at] = k, sg[at] = g;
        }
      }
    }
  }
  __syncthreads();
  for (int i = nsel + tid; i < L; i += kNT) sk[i] = 0, sg[i] = INT_MAX;  // nsel = K
  __syncthreads();
  for (int k = 2; k <= L; k <<= 1)  // ascending g (E elements a thread)
    for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
      for (int h = 0; h < E; h++) {
        const int i = tid + kNT * h, ixj = i ^ j;
        if (ixj > i) {
          const bool up = (i & k) == 0;
          const int a = sg[i], b = sg[ixj];
          if ((a > b) == up) {
            sg[i] = b, sg[ixj] = a;
            const uint32_t t = sk[i];
            sk[i] = sk[ixj], sk[ixj] = t;
          }
        }
      }
      __syncthreads();
    }
  Cand* o = out + (size_t)blockIdx.x * L;
#pragma unroll
  for (int h = 0; h < E; h++) {
    const int i = tid + kNT * h;
    o[i] = i < K ? Cand{sk[i], sg[i]} : unused<R>(i, K);
  }
}

// ---- two-level selection (idxsel.h "Two-level selection"; DeepSeek-V4.1 layer 20 → 24, 28, 32, 36) -------------------
// Rules: R the entry rule (its U per row: pools<R>(p)), Rb the block lists' (kList = kTop = K blocks, kPool 1, kDense
// false — k_mergew's non-final merges), BLK entries a block (a divisor of 64: blocks never straddle a 64-entry block).
// Entries and blocks are global (no rank split: the models that use it replicate the indexer).
// the count of a sorted candidate list of L entries (the entries before the first unused, g = INT_MAX)
template <int L>
__device__ __forceinline__ int cand_count(const Cand* a) {
  int lo = 0, hi = L;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (a[mid].g != INT_MAX) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
// level one, first stage: block maxima Lb [rows][ldb] (block g of row r at Lb + r·ldb + g: the best score of its
// entries < U) → per chunk of K blocks every block of the row's nb = ⌈U / BLK⌉ as a candidate {okey(max), g}, the
// newest block nb − 1 as {okey(+inf), nb − 1}; sorted by g (the chunk's blocks in order). Grid (chunks, rows), 512
// threads; out [row][chunk][K]. The merge tree (k_mergew<Rb, false>) then keeps the top K of the chunks.
template <class R, class Rb, int BLK>
__global__ void __launch_bounds__(512) k_blk0(const float* __restrict__ Lb, int ldb, const Seq* __restrict__ seqs,
                                              int B, int r0, Cand* __restrict__ out, int nch) {
  check_rule<Rb>();
  static_assert(64 % BLK == 0, "blocks inside the 64-entry blocks");
  constexpr int K = list_len<Rb>();
  static_assert(Rb::kTop == K, "the block lists hold the top K blocks");
  const int r = r0 + blockIdx.y, ch = blockIdx.x, tid = threadIdx.x;
  const int si = find_seq(seqs, B, r);
  const int U = si < 0 ? 0 : pools<R>(seqs[si].pos0 + r - seqs[si].row0);
  const int nb = (U + BLK - 1) / BLK, lo = ch * K, n = max(0, min(K, nb - lo));
  const bool sel = nb > K;  // ≤ K blocks: all of them (their keys are not read: no selection)
  const float* Lr = Lb + (size_t)blockIdx.y * ldb + lo;
  Cand* o = out + ((size_t)blockIdx.y * nch + ch) * K;
  for (int i = tid; i < K; i += 512) {
    const int g = lo + i;
    o[i] = i < n ? Cand{g == nb - 1 ? okey(INFINITY) : sel ? okey(Lr[i]) : 0u, g} : Cand{0u, INT_MAX};
  }
}
// level two: the compact scores Lc [rows][ldl] of the candidate blocks' entries (compact index i = BLK·j + e: entry e of
// the row's j-th listed block, the list cb [rows][ldb] sorted by block) → per chunk of kC0 compact entries the chunk's
// top min(kTop, n) by key64 with g = the global entry BLK·cb[j].g + e (k_sel0's code with that map). nc [rows]: the
// row's valid compact entries (its newest block's entries ≥ U excluded: the last ones); a dense row (kDense, U ≤ kTop)
// selects nothing here (its final list is every entry). Grid (chunks, rows), 512 threads; out [row][chunk][L].
template <class R, int BLK, bool PDL = false>
__global__ void __launch_bounds__(512) k_selc(const float* __restrict__ Lc, int ldl, const Cand* __restrict__ cb,
                                              int ldb, const int* __restrict__ nc, const Seq* __restrict__ seqs,
                                              int B, int r0, Cand* __restrict__ out, int nch) {
  check_rule<R>();
  enter<PDL>();
  __shared__ uint32_t sk[kC0];
  __shared__ RadixSh sh;
  __shared__ int wsum[16];
  const int r = r0 + blockIdx.y, ch = blockIdx.x, tid = threadIdx.x;
  Cand* o = out + ((size_t)blockIdx.y * nch + ch) * list_len<R>();
  const int si = find_seq(seqs, B, r);
  const int U = si < 0 ? 0 : pools<R>(seqs[si].pos0 + r - seqs[si].row0);
  const int ul = (si < 0 || (R::kDense && U <= R::kTop)) ? 0 : nc[blockIdx.y];
  const int lo = ch * kC0, n = max(0, min(kC0, ul - lo)), K = min(R::kTop, n);
  const float* Lr = Lc + (size_t)blockIdx.y * ldl + lo;
  const Cand* cr = cb + (size_t)blockIdx.y * ldb;
  for (int i = tid; i < n; i += 512) sk[i] = okey(Lr[i]);
  __syncthreads();
  auto gof = [=](int i) { return BLK * cr[(lo + i) / BLK].g + (lo + i) % BLK; };
  auto kof = [&](int i) { return sk[i]; };
  const uint64_t T = n > K ? radix_kth(kof, n, gof, K, sh) : 0;
  constexpr int kPer = kC0 / 512;
  int cn = 0;
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    cn += i < n && key64(sk[i], gof(i)) >= T;
  }
  int total;
  int pos = block_excl(cn, wsum, &total);
#pragma unroll
  for (int j = 0; j < kPer; j++) {
    const int i = kPer * tid + j;
    if (i < n && key64(sk[i], gof(i)) >= T) o[pos++] = {sk[i], gof(i)};
  }
  list_tail<R>(o, total);
}

// ---- launches ----------------------------------------------------------------------------------------------------------
// the PDL instance (P380 dec_pdl) or the plain one — the same kernel body
template <typename... P, typename... A>
void launch(bool pdl, void (*kb)(P...), void (*kp)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, A... args) {
  if (pdl) p380::launch(kp, g, b, smem, s, args...);
  else kb<<<g, b, smem, s>>>(static_cast<P>(args)...);
}

// k_merge's 512-entry lists of 4-token pools; any other rule takes k_mergew
template <class R>
constexpr bool narrow() {
  return list_len<R>() == kList && R::kPool == 4;
}
// k_mergew's dynamic shared memory limit, once per rule (first call: before a graph capture — every engine warms up eagerly)
template <class R>
void mergew_init() {
  static const bool done = [] {
    const int b = int(mergew_smem<R>());
    CUDA_CHECK(cudaFuncSetAttribute(k_mergew<R, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    CUDA_CHECK(cudaFuncSetAttribute(k_mergew<R, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    CUDA_CHECK(cudaFuncSetAttribute(k_mergew<R, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    CUDA_CHECK(cudaFuncSetAttribute(k_mergew<R, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, b));
    return true;
  }();
  (void)done;
}

// the dense path of one pass of rows r0 … r0 + rows − 1: fp32 scores L [rows][ldl] at the local index → this rank's
// lists out [rows][list_len]; nch = cdiv(the most local pools, kC0) chunks, la / lb: the merge tree's lists
// ([rows][nch][list_len], [rows][cdiv(nch, fan_of)][list_len]; unused when nch = 1)
template <class R>
void select_dense(const float* L, int ldl, const Seq* seqs, int B, int r0, int rows, int rank, int nrank, int nch,
                  Cand* la, Cand* lb, Cand* out, bool pdl, cudaStream_t s) {
  constexpr int LL = list_len<R>();
  Cand* o0 = nch == 1 ? out : la;
  launch(pdl, k_sel0<R, false>, k_sel0<R, true>, dim3(nch, rows), dim3(512), 0, s, L, ldl, seqs, B, r0, rank, nrank, o0,
     nch);
  Cand *in = la, *nx = lb;
  if constexpr (narrow<R>()) {
    for (int n = nch; n > 1;) {
      const int no = cdiv(n, kFan);
      Cand* o = no == 1 ? out : nx;
      launch(pdl, k_merge<R, false, false>, k_merge<R, false, true>, dim3(no, rows), dim3(512), 0, s, in,
         long(n) * kList, long(kList), n, o, no, seqs, B, (int*)nullptr, (int*)nullptr);
      std::swap(in, nx);
      n = no;
    }
  } else {
    if (nch > 1) mergew_init<R>();
    for (int n = nch; n > 1;) {
      const int no = cdiv(n, kFanW);
      Cand* o = no == 1 ? out : nx;
      launch(pdl, k_mergew<R, false, false>, k_mergew<R, false, true>, dim3(no, rows), dim3(512), mergew_smem<R>(), s,
         in, long(n) * LL, long(LL), n, o, no, seqs, B, (int*)nullptr, (int*)nullptr);
      std::swap(in, nx);
      n = no;
    }
  }
}
// the final merge: cand [nrank][M][list_len] (rank order) → idx [M][kLd] (+ cnt [M], kCount). k_mergew rules: nrank ≤
// kFanW; cand may be null when every row is dense (kDense, U ≤ kTop).
template <class R>
void merge_final(const Cand* cand, int nrank, const Seq* seqs, int B, int M, int* idx, int* cnt, bool pdl,
                 cudaStream_t s) {
  if constexpr (narrow<R>()) {
    launch(pdl, k_merge<R, true, false>, k_merge<R, true, true>, dim3(1, M), dim3(512), 0, s, cand, long(kList),
       long(M) * kList, nrank, (Cand*)nullptr, 1, seqs, B, idx, cnt);
  } else {
    if (nrank > kFanW) qlog::fail("idxsel", "merge_final: %d rank lists > %d", nrank, kFanW);
    mergew_init<R>();
    constexpr int LL = list_len<R>();
    launch(pdl, k_mergew<R, true, false>, k_mergew<R, true, true>, dim3(1, M), dim3(512), mergew_smem<R>(), s, cand,
       long(LL), long(M) * LL, nrank, (Cand*)nullptr, 1, seqs, B, idx, cnt);
  }
}

// the k_mergew tree of nch lists a row (in: [rows][nch][L]) → out [rows][L] (nch = 1: in is out — the caller passed out)
template <class R>
void merge_tree(int nch, int rows, Cand* la, Cand* lb, Cand* out, bool pdl, cudaStream_t s) {
  constexpr int LL = list_len<R>();
  if (nch > 1) mergew_init<R>();
  Cand *in = la, *nx = lb;
  for (int n = nch; n > 1;) {
    const int no = cdiv(n, kFanW);
    Cand* o = no == 1 ? out : nx;
    launch(pdl, k_mergew<R, false, false>, k_mergew<R, false, true>, dim3(no, rows), dim3(512), mergew_smem<R>(), s,
       in, long(n) * LL, long(LL), n, o, no, (const Seq*)nullptr, 0, (int*)nullptr, (int*)nullptr);
    std::swap(in, nx);
    n = no;
  }
}
// level one of the two-level selection: block maxima Lb [rows][ldb] of rows r0 … r0 + rows − 1 → each row's top K blocks
// (newest pinned) as a sorted list out [rows][K]; nch = cdiv(the most blocks a row, K) chunks, la / lb the tree's lists
// ([rows][nch][K], [rows][cdiv(nch, kFanW)][K]; unused when nch = 1)
template <class R, class Rb, int BLK>
void select_blocks(const float* Lb, int ldb, const Seq* seqs, int B, int r0, int rows, int nch, Cand* la, Cand* lb,
                   Cand* out, cudaStream_t s) {
  k_blk0<R, Rb, BLK><<<dim3(nch, rows), 512, 0, s>>>(Lb, ldb, seqs, B, r0, nch == 1 ? out : la, nch);
  merge_tree<Rb>(nch, rows, la, lb, out, false, s);
}
// level two: the compact scores Lc of the rows' candidate entries (cb, nc: k_selc) → this rank's lists out [rows][L]
// (then merge_final); nch = cdiv(the most compact entries a row, kC0)
template <class R, int BLK>
void select_cand(const float* Lc, int ldl, const Cand* cb, int ldb, const int* nc, const Seq* seqs, int B, int r0,
                 int rows, int nch, Cand* la, Cand* lb, Cand* out, bool pdl, cudaStream_t s) {
  launch(pdl, k_selc<R, BLK, false>, k_selc<R, BLK, true>, dim3(nch, rows), dim3(512), 0, s, Lc, ldl, cb, ldb, nc, seqs,
     B, r0, nch == 1 ? out : la, nch);
  if constexpr (narrow<R>()) {
    Cand *in = la, *nx = lb;
    for (int n = nch; n > 1;) {
      const int no = cdiv(n, kFan);
      Cand* o = no == 1 ? out : nx;
      launch(pdl, k_merge<R, false, false>, k_merge<R, false, true>, dim3(no, rows), dim3(512), 0, s, in,
         long(n) * kList, long(kList), n, o, no, seqs, B, (int*)nullptr, (int*)nullptr);
      std::swap(in, nx);
      n = no;
    }
  } else {
    merge_tree<R>(nch, rows, la, lb, out, pdl, s);
  }
}

}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
