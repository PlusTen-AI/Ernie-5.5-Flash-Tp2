// route.cuh — moe_common: top-k selection of one row by one warp (header only).
// Every engine's routing is the same rule — K argmax rounds over the choice values (score + bias), ties → the lower
// expert id — around its model's own score function and weight rule. The rounds live here in the three warp forms the
// engines run (each one's arithmetic and instruction order as it was, so every engine keeps its bits and its speed);
// the score function, the bias, the weight rule (renormalisation, scale) and where the results go stay the model's
// policy, written in its routing function around one of these calls:
//   GLM    σ(l) (fast exp, NaN/Inf → 0) + bias, topk_strided<9, 8> (its slot-order Σ), w = s · (2.5 / Σ)
//   ERNIE  σ(l0) + σ(l1) (IEEE), + bias, topk_blocked<16, 10>, then vLLM-ERNIE's topk(sorted=False) slots and the
//          16-slot tree Σ, w = s / max(Σ, 1e-20) · scale[id]
//   HY4    0.5·tanh(0.5·l) + 0.5 (non-finite → never picked), + bias, topk_shfl64<16, 16> on (okey, 65535 − id),
//          cg::reduce Σ, w = s · (3.998 / (Σ + 1e-20))
//   Qwen   (not on this library yet: softmax top-10 inside its router launch, kernels/moe of the model)
// Keys: okey = an order-preserving uint32 of a float (larger float → larger key; every non-NaN float > 0), so a max of
// keys is a max of values; okey64 = (okey(v), 65535 − id): one max picks the larger value, then the lower id.
// The forms (lane = the warp lane; each returns, in lane k < K, round k's winner):
//   topk_strided<NJ, K>  lane holds experts 32 j + lane (j < NJ). A round: each lane's best not-yet-taken value (the
//                        first j of the largest key), redux max of the keys, redux min of the ids holding it, the owner
//                        marks it taken; every lane adds the winner's s to Σ (slot order, __fadd_rn from 0).
//   topk_blocked<NJ, K>  lane holds experts NJ·lane + j (vector loads). The lane's best is kept between rounds; a
//                        round is redux max of the keys, redux min of the ids holding it, and only the owner rescans
//                        (its winner's key → 0, below every real key). Lane k gets (id, key, s).
//   topk_shfl64<NJ, K>   lane holds experts 32 j + lane as 64-bit keys (okey64). A round: each lane's max key, a
//                        5-step xor butterfly max, every lane zeroes the key equal to it. Lane k gets the key.
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {
namespace moe_common {

// order-preserving uint32 of a float: larger float → larger key, > 0 for every non-NaN float
__device__ __forceinline__ uint32_t okey(float x) {
  const uint32_t b = __float_as_uint(x);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
// vLLM's TopKRedType: (okey(v), 65535 − e) — the larger value first, equal values → the lower id
__device__ __forceinline__ uint64_t okey64(float v, int e) {
  return (uint64_t(okey(v)) << 32) | uint32_t(0xFFFF & (65535 - e));
}

// c: choice values (score + bias) of experts 32 j + lane; s: the scores the weights use. Lane k < K: id_out / s_out of
// round k; every lane: sum_out = Σ s over the K rounds in round order.
template <int NJ, int K>
__device__ __forceinline__ void topk_strided(const float (&c)[NJ], const float (&s)[NJ], int lane, int& id_out,
                                             float& s_out, float& sum_out) {
  static_assert(NJ <= 32 && K <= 32, "a lane's taken mask and the slot lanes");
  unsigned taken = 0;
  float sum = 0.f;
  int myid = 0;
  float mys = 0.f;
#pragma unroll
  for (int k = 0; k < K; k++) {
    unsigned best = 0;
    int bi = NJ;
#pragma unroll
    for (int i = 0; i < NJ; i++) {
      const unsigned key = okey(c[i]);
      if (!((taken >> i) & 1) && (bi == NJ || key > best)) { best = key; bi = i; }
    }
    const unsigned gbest = __reduce_max_sync(~0u, bi < NJ ? best : 0u);
    const unsigned id = __reduce_min_sync(~0u, (bi < NJ && best == gbest) ? unsigned(32 * bi + lane) : 0xffffffffu);
    float sv = 0.f;
#pragma unroll
    for (int i = 0; i < NJ; i++)
      if (unsigned(32 * i + lane) == id) { taken |= 1u << i; sv = s[i]; }
    sv = __shfl_sync(~0u, sv, int(id & 31));
    sum = __fadd_rn(sum, sv);
    if (lane == k) { myid = int(id); mys = sv; }
  }
  id_out = myid;
  s_out = mys;
  sum_out = sum;
}

// key: okey(choice) of experts NJ·lane + j (consumed: winners → 0); s: their scores. Lane k < K: id_out, key_out
// (the winning key) and s_out of round k.
template <int NJ, int K>
__device__ __forceinline__ void topk_blocked(uint32_t (&key)[NJ], const float (&s)[NJ], int lane, int& id_out,
                                             uint32_t& key_out, float& s_out) {
  static_assert(NJ > 0 && (NJ & (NJ - 1)) == 0 && NJ * 32 <= 0xffff, "NJ a power of two; ids below the empty mark");
  constexpr int kSh = NJ == 1 ? 0 : NJ == 2 ? 1 : NJ == 4 ? 2 : NJ == 8 ? 3 : NJ == 16 ? 4 : NJ == 32 ? 5 : 6;
  auto local_best = [&](uint32_t& bk, int& bj) {
    bk = 0, bj = 0;
#pragma unroll
    for (int j = 0; j < NJ; j++)
      if (key[j] > bk) bk = key[j], bj = j;  // strict: the lower id of a tie
  };
  uint32_t bk;
  int bj;
  local_best(bk, bj);
  int my_id = 0;  // lane k < K keeps selection k
  uint32_t my_v = 0;
  float my_s = 0.f;
#pragma unroll 1
  for (int k = 0; k < K; k++) {
    const uint32_t vmax = __reduce_max_sync(0xffffffffu, bk);
    const int id = int(__reduce_min_sync(0xffffffffu, bk == vmax ? uint32_t(NJ * lane + bj) : 0xffffu));
    float park = 0.f;
    if (lane == (id >> kSh)) {  // the owner takes the winner out and rescans
#pragma unroll
      for (int j = 0; j < NJ; j++)
        if (j == bj) park = s[j], key[j] = 0;
      local_best(bk, bj);
    }
    const float sv = __shfl_sync(0xffffffffu, park, id >> kSh);
    if (lane == k) my_id = id, my_v = vmax, my_s = sv;
  }
  id_out = my_id;
  key_out = my_v;
  s_out = my_s;
}

// key: okey64 of experts 32 j + lane (consumed: winners → 0). Returns, in lane k < K, round k's key (the id is
// 65535 − its low 16 bits).
template <int NJ, int K>
__device__ __forceinline__ uint64_t topk_shfl64(uint64_t (&key)[NJ], int lane) {
  uint64_t mine = 0;
  for (int k = 0; k < K; ++k) {
    uint64_t best = key[0];
#pragma unroll
    for (int j = 1; j < NJ; ++j) best = key[j] > best ? key[j] : best;
    uint64_t top = best;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
      const uint64_t o = __shfl_xor_sync(0xffffffffu, top, m);
      top = o > top ? o : top;
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j)
      if (key[j] == top) key[j] = 0;  // below every real key
    if (lane == k) mine = top;
  }
  return mine;
}

}  // namespace moe_common
}  // namespace PLUS_NS
