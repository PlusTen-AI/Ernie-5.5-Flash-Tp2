// chain.cuh — moe_common: the prefill combine as ordered chains, run by a warp in a down tile's epilogue (header only).
// out[row] = Σ_slot w_slot · y_slot over the row's K pairs in one fixed slot order: a chain per (row, 64-column
// segment), a = fma(w0, y0, 0), a = fma(wk, yk, a) for k = 1 … K − 1 (fp32, __fmaf_rn), rounded once at the end — the
// same bits as a plain combine kernel's loop over the K slots, whatever order the experts' tiles finish in.
// Protocol (lock-free, nobody waits): one 32-bit state word per chain — bits 0–3 the next slot to apply, bit 8 + k
// slot k parked. A pair's y is applied by the lane that finds the chain at its slot (the running sum kept in an
// L2-resident fp32 buffer, evict_last); otherwise it is parked (written to a park buffer) and its bit set, and whoever
// owns the chain when it reaches that slot applies it. The owner lets go with a CAS of the next slot (it fails only
// when a slot got parked meanwhile: apply it, try again); the K-th application writes the output and resets the
// state to 0 for the next call.
// The warp form (ERNIE P2704, then GLM's W4A4 down tiles): a warp applies its 16 staged pairs together — lane j < 16
// owns pair j's chain state, the data moves coalesced (lanes 0–15 one pair's 64 values, lanes 16–31 the next one's),
// every round trip batched over the 16 pairs (__syncwarp orders the lanes' data around lane j's acquire / release),
// and the sums stay in place of y in shared memory (a register copy made ptxas spill the tile's accumulators).
// The engine's policy (template arguments and Pol, a struct of device pointers):
//   K          slots a row (the chain's length, ≤ 15)                  N    row length of run / park (elements)
//   YS         staged row stride (floats) of ysw                       Fence a __threadfence before the warp barrier
//                                                                            that precedes each state update (GLM)
//   pol.park_put(pair, c, v) / pol.park_get(pair, c) → float4         the park buffer (its type: fp32 ERNIE, bf16 GLM
//                                                                      — y is bf16-exact there)
//   pol.next(row, slot, pair&, w&)                                     the pair and weight of a row's slot
//   pol.put(row, c, v)                                                  the complete sum → the output (its rounding,
//                                                                      a shared-expert add)
// Caller (one warp, after staging y): ysw = its 16 pairs × YS floats; col = the segment's first column; lane j < 16
// valid: pair pj, row rowj, slot kj, weight wj, state word spj, sj = ld_acquire(spj); run = the running sums; pl =
// pol_last().
#pragma once
#include <cstdint>

#include "kernels/moe_common/sync.cuh"

namespace PLUS_NS {
namespace moe_common {

template <int K, int N, int YS, bool Fence, class Pol>
__device__ __forceinline__ void chain16(const Pol& pol, float* ysw, int col, int lane, bool valid, int pj, int rowj,
                                        int kj, float wj, uint32_t* spj, uint32_t sj, float* run, uint64_t pl) {
  static_assert(K <= 15 && YS % 4 == 0, "the next slot in bits 0–3, K parked bits from bit 8; float4 rows");
  const int half = lane >> 4, c4 = lane & 15;
  bool own = valid && (sj & 15u) == uint32_t(kj);
  // the data lanes' view: pair jj = 2i + half, float4 c4 of its 64 values, the sum kept in place of y in ysw
  float4* y4 = reinterpret_cast<float4*>(ysw) + c4;
  const unsigned pm = __ballot_sync(0xffffffffu, valid && !own);
  if (pm) {  // park, then tell the chain; if it reached the slot meanwhile, the pair is ours after all
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int jj = 2 * i + half, pii = __shfl_sync(0xffffffffu, pj, jj);
      if (pm >> jj & 1u) pol.park_put(pii, col + 4 * c4, y4[jj * (YS / 4)]);
    }
    if constexpr (Fence) __threadfence();
    __syncwarp();
    if (valid && !own) {
      const uint32_t o = atom_or(spj, 1u << (8 + kj));
      own = (o & 15u) == uint32_t(kj);
      sj = o | (1u << (8 + kj));
    }
  }
  const unsigned om = __ballot_sync(0xffffffffu, own);
  if (!om) return;
  __syncwarp();  // the state acquires before the running-sum loads
#pragma unroll
  for (int i0 = 0; i0 < 8; i0 += 4) {  // 4 pairs a lane at a time (register pressure)
    float4 v[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int jj = 2 * (i0 + u) + half;
      const int rii = __shfl_sync(0xffffffffu, rowj, jj), kii = __shfl_sync(0xffffffffu, kj, jj);
      v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      if ((om >> jj & 1u) && kii != 0) v[u] = ldcg4p(run + size_t(rii) * N + col + 4 * c4, pl);
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int jj = 2 * (i0 + u) + half;
      const float wii = __shfl_sync(0xffffffffu, wj, jj);
      float4& y = y4[jj * (YS / 4)];
      if (om >> jj & 1u) y = fma4(wii, y, v[u]);
    }
  }
  int nx = kj + 1;
  for (;;) {
    for (;;) {  // parked successors, in slot order
      const bool need = own && nx < K && (sj >> (8 + nx) & 1u);
      const unsigned nm = __ballot_sync(0xffffffffu, need);
      if (!nm) break;
      int sp = 0;
      float sw = 0.f;
      if (need) pol.next(rowj, nx, sp, sw);
#pragma unroll
      for (int i0 = 0; i0 < 8; i0 += 4) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int jj = 2 * (i0 + u) + half, spi = __shfl_sync(0xffffffffu, sp, jj);
          if (nm >> jj & 1u) v[u] = pol.park_get(spi, col + 4 * c4);
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int jj = 2 * (i0 + u) + half;
          const float swi = __shfl_sync(0xffffffffu, sw, jj);
          float4& y = y4[jj * (YS / 4)];
          if (nm >> jj & 1u) y = fma4(swi, v[u], y);
        }
      }
      if (need) nx++;
    }
    const bool fin = own && nx == K;
    const unsigned fm = __ballot_sync(0xffffffffu, fin);
    if (fm) {  // complete sums: the output, and the chain reset for the next call
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int jj = 2 * i + half, rii = __shfl_sync(0xffffffffu, rowj, jj);
        if (fm >> jj & 1u) pol.put(rii, col + 4 * c4, y4[jj * (YS / 4)]);
      }
      if (fin) {
        st_rlx(spj, 0u);
        own = false;
      }
    }
    const unsigned rm = __ballot_sync(0xffffffffu, own);
    if (!rm) break;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int jj = 2 * i + half, rii = __shfl_sync(0xffffffffu, rowj, jj);
      if (rm >> jj & 1u) stcg4p(run + size_t(rii) * N + col + 4 * c4, y4[jj * (YS / 4)], pl);
    }
    if constexpr (Fence) __threadfence();
    __syncwarp();  // the running sums stored before lane j lets go
    if (own) {
      const uint32_t o = atom_cas(spj, sj, (sj & ~15u) | uint32_t(nx));
      if (o == sj) own = false;
      else sj = o;  // a successor got parked meanwhile: apply it, try again
    }
    if (!__ballot_sync(0xffffffffu, own)) break;
    __syncwarp();  // the CAS results (acquire) before the parked loads
  }
}

}  // namespace moe_common
}  // namespace PLUS_NS
