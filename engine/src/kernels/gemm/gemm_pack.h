// gemm_pack.h — the upload side of the format GEMMs (host): the K split rule of a weight (fixed at upload from its shape
// alone, never from M) and the packed lane word of a 16-row tile's k32 block. Every engine's FP8 / MXFP8 GEMM packs
// with these, so a weight's split and bytes follow from (rule, n, k) and the layout alone. Namespace PLUS_NS::gk.
#pragma once
#include <cstdint>
#include <cstring>

namespace PLUS_NS {
namespace gk {

// K split: the smallest S ≤ smax that divides the k units (unit k each) and gives (64-row blocks) × S ≥ min_ctas
// CTAs; else the largest such S. The rule is part of an engine's bits (a row's chain and its split sums follow S).
struct SplitRule {
  int unit, smax, min_ctas;
};
constexpr SplitRule kSplitG{128, 8, 96};   // fp8b / mxfp8_a8 (GLM): 128-k groups, ≤ 8 (one thread-block cluster)
constexpr SplitRule kSplitE8{256, 16, 96};  // e8b (ERNIE's): 256-k units, ≤ 16 (dec / mid run ≤ 8 as a cluster, the base
                                             // kernel and the prefill schedules any)
inline int pick_split(int npad, int k, SplitRule r) {
  const int ctas = npad / 64, units = k / r.unit;
  int best = 1;
  for (int s = 1; s <= r.smax; s++) {
    if (units % s) continue;
    best = s;
    if (ctas * s >= r.min_ctas) return s;
  }
  return best;
}

// The lane's 16-byte word of one k32 block of a 16-row tile: lane (g = lane >> 2, t = lane & 3), ra / rb = the block's
// 32 bytes of rows 16T + g / 16T + g + 8 (nullptr: a padding row, left zero).
//   kPackNat: the m16n8k32 A operand in the natural slot order — a0 = ra[4t …], a1 = rb[4t …], a2 = ra[16+4t …],
//             a3 = rb[16+4t …] (fp8b, e8b)
//   kPackMx : the slot permutation of mxfp8_a8 — a0 = ra[8t …], a1 = rb[8t …], a2 = ra[8t+4 …], a3 = rb[8t+4 …]
enum PackLayout : int { kPackNat = 0, kPackMx = 1 };
inline void pack_lane(int layout, const uint8_t* ra, const uint8_t* rb, int t, uint8_t* o) {
  const int c0 = layout == kPackMx ? 8 * t : 4 * t, c1 = layout == kPackMx ? 8 * t + 4 : 16 + 4 * t;
  if (ra) std::memcpy(o, ra + c0, 4), std::memcpy(o + 8, ra + c1, 4);
  if (rb) std::memcpy(o + 4, rb + c0, 4), std::memcpy(o + 12, rb + c1, 4);
}

// A block scale that must be a positive power of two (an e8b weight) as its UE8M0 byte; false: it is not.
inline bool pow2_e8(float f, uint8_t& e) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  if ((b & 0x807FFFFFu) || !(b >> 23)) return false;
  e = uint8_t(b >> 23);
  return true;
}

}  // namespace gk
}  // namespace PLUS_NS
