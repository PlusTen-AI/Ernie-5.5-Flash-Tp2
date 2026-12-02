// plan.cuh — moe_common: the routing plan of a call as an integer counting sort, two launches (header only).
// Input: ids [P] (pair i = row·K + slot → its expert). Output: each expert's pairs in pair-index order (= rows
// ascending: a row picks an expert at most once), experts in id order, and the expert tiles of ≤ NP pairs in that
// order — deterministic and batch-invariant (no float anywhere; the order never depends on timing).
//   plan_count  PC CTAs over PC chunks of the ids: each counts its chunk per expert (shared-memory integer atomics:
//               order-free) → hist [PC][E]
//   plan_place  PC CTAs of E threads (thread e = expert e): the chunk's base inside every expert (the counts of the
//               chunks before it) and the expert offsets (all chunks' counts, warp scans), then the chunk placed — warp w
//               a sub-chunk, h[w][e] its count / base, __match_any_sync groups the lanes of one expert — so an expert's
//               pairs come out in pair-index order. CTA 0 also writes the per-expert records and the totals.
// From ERNIE P2702 (k_plan65a / b: the same instructions, E / K / NP / PC as template constants). The model says what
// the plan writes through Out (a struct of device pointers, by value):
//   out.expert(e, c, off, nt, tile0, act)  CTA 0, thread e: count c, first pair off, nt = ⌈c / NP⌉ tiles from tile
//                                          index tile0, act = the expert's place among the used ones (when c > 0)
//   out.total(P', tiles, used)             CTA 0, thread E − 1: pairs placed, tiles, used experts
//   out.pair(p, i)                         pair i is the p-th of the plan
// Check = true counts and places only ids in [0, E) (a pair without an expert is left out, as HY4's valid_e); false
// trusts every id (ERNIE).
// Scratch: hist [PC][E] int. Launch: plan_count<<<PC, 256>>>, plan_place<<<PC, E>>> (E a multiple of 32, ≤ 1024;
// a chunk of ≤ 65535 pairs: P ≤ PC · 65535).
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {
namespace moe_common {

template <int E, bool Check>
__device__ __forceinline__ bool plan_ok(int e) {
  if constexpr (Check) return e >= 0 && e < E;
  else return true;
}

template <int E, int PC, bool Check>
__global__ void __launch_bounds__(256) plan_count(const int* __restrict__ ids, int P, int* hist) {
  __shared__ int c[E];
  for (int e = threadIdx.x; e < E; e += 256) c[e] = 0;
  __syncthreads();
  const int chunk = (P + PC - 1) / PC, b0 = blockIdx.x * chunk, b1 = min(P, b0 + chunk);
  for (int i = b0 + threadIdx.x; i < b1; i += 256) {
    const int e = ids[i];
    if (plan_ok<E, Check>(e)) atomicAdd(&c[e], 1);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += 256) hist[blockIdx.x * E + e] = c[e];
}

template <int E, int NP, int PC, bool Check, class Out>
__global__ void __launch_bounds__(E) plan_place(const int* __restrict__ ids, int P, const int* __restrict__ hist,
                                                Out out) {
  static_assert(E % 32 == 0 && E <= 1024, "a thread per expert");
  constexpr int NW = E / 32;
  __shared__ uint16_t h[NW][E];  // a sub-chunk's counts, then its bases inside the chunk's
  __shared__ int s_off[E], s_wc[NW], s_wn[NW], s_wa[NW];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cb = blockIdx.x;
  // this chunk's base inside expert tid, the expert's total
  int base = 0, c = 0;
  for (int k = 0; k < PC; k++) {
    const int v = hist[k * E + tid];
    base += k < cb ? v : 0, c += v;
  }
  const int nt = (c + NP - 1) / NP, ia0 = c > 0;
  int ic = c, in = nt, ia = ia0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int x = __shfl_up_sync(0xffffffffu, ic, o), y = __shfl_up_sync(0xffffffffu, in, o),
              z = __shfl_up_sync(0xffffffffu, ia, o);
    if (lane >= o) ic += x, in += y, ia += z;
  }
  if (lane == 31) s_wc[warp] = ic, s_wn[warp] = in, s_wa[warp] = ia;
  for (int i = tid; i < NW * E / 2; i += E) reinterpret_cast<uint32_t*>(&h[0][0])[i] = 0;
  __syncthreads();
  {
    int bc = 0, bn = 0, ba = 0;
    for (int w = 0; w < warp; w++) bc += s_wc[w], bn += s_wn[w], ba += s_wa[w];
    const int oc = bc + ic - c, on = bn + in - nt, oa = ba + ia - ia0;
    s_off[tid] = oc + base;
    if (cb == 0) {
      out.expert(tid, c, oc, nt, on, oa);
      if (tid == E - 1) out.total(oc + c, on + nt, oa + ia0);
    }
  }
  // place the chunk: warp w owns the sub-chunk [s0, s1)
  const int chunk = (P + PC - 1) / PC, b0 = cb * chunk, b1 = min(P, b0 + chunk);
  const int sub = (b1 - b0 + NW - 1) / NW, s0 = min(b1, b0 + warp * sub), s1 = min(b1, s0 + sub);
  constexpr int U = 4;
  auto fetch = [&](int i0, int (&v)[U]) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + 32 * u + lane;
      v[u] = i < s1 ? ids[i] : -1 - lane;  // idle lanes: distinct negatives, alone in their match group
      if constexpr (Check)
        if (!plan_ok<E, Check>(v[u])) v[u] = -1 - lane;
    }
  };
  for (int i0 = s0; i0 < s1; i0 += 32 * U) {
    int v[U];
    fetch(i0, v);
#pragma unroll
    for (int u = 0; u < U; u++) {
      const unsigned mask = __match_any_sync(0xffffffffu, v[u]);
      if (v[u] >= 0 && lane == __ffs(mask) - 1) h[warp][v[u]] += __popc(mask);
      __syncwarp();
    }
  }
  __syncthreads();
  {
    int run = s_off[tid];
    for (int w = 0; w < NW; w++) {
      const int x = h[w][tid];
      h[w][tid] = uint16_t(run - s_off[tid]);  // base inside this chunk's part of the expert (≤ chunk)
      run += x;
    }
  }
  __syncthreads();
  for (int i0 = s0; i0 < s1; i0 += 32 * U) {
    int v[U];
    fetch(i0, v);
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + 32 * u + lane;
      const unsigned mask = __match_any_sync(0xffffffffu, v[u]);
      if (v[u] >= 0) out.pair(s_off[v[u]] + h[warp][v[u]] + __popc(mask & ((1u << lane) - 1u)), i);
      __syncwarp();
      if (v[u] >= 0 && lane == __ffs(mask) - 1) h[warp][v[u]] += __popc(mask);
      __syncwarp();
    }
  }
}

}  // namespace moe_common
}  // namespace PLUS_NS
