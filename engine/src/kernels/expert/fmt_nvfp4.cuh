// fmt_nvfp4.cuh — expert GEMM library, format policy NVFP4 W4A16 (e2m1 · e4m3 per 16 k · fp32 global): the weights
// dequantized exactly to bf16 for mma.m16n8k16, the global scale on the fp32 sum. Header-only (expert.h).
//
// A fragment word: the 8 e2m1 codes of a lane (r = lane / 4, q = lane % 4) at one 16-k step, nibbles from the low end
// [a6, a4, a2, a0, a7, a5, a3, a1] with a0,a1 = (row r, k 2q, 2q+1), a2,a3 = (r+8, 2q…), a4,a5 = (r, 2q+8…),
// a6,a7 = (r+8, 2q+8…) — so a shift + mask puts code (s, e1 e0, m) in a bf16's sign / low exponent / top mantissa bits
// = e2m1 · 2^-126 exactly (pack_word, dq_fp4). Times a bf16 scale broadcast s · 2^c: A = e2m1 · s · 2^(c − 126), ≤ 6
// significant bits, exact. Two scale forms:
//   sc_fp4   e4m3 bytes shifted into a bf16 exponent: s · 2^118 (normal scales only: a subnormal byte 0000 0mmm reads
//            as 2^-7 · (1 + m/8) instead of m · 2^-9; zero scales replaced at load — the group's codes zeroed, the
//            product is zero either way), A = e2m1 · s · 2^-8 (Qwen experts — their stored scales, unchanged here)
//   sc_fp4_cvt  the same broadcasts by cvt.rn.bf16x2.e4m3x2 (exact for every byte: subnormal and zero too) × 2^118
//            (exact): sc_fp4's bits for every normal scale; kernels/linear's NVFP4 copies (drafter / draft lm_head)
//   dq_pair  cvt.rn.bf16x2.e4m3x2 (exact, subnormal and zero scales included) × 2^119 (exact), A = e2m1 · s · 2^-7; the
//            fp32 sum then carries 2^-7, so the global scale is applied as acc · (g · kLift) (b12x native_nvfp4_scales)
//
// Pair layout (Pairs<H, I>, packed at load by k_pack): a "pair" = two 16-row tiles T0, T1 one warp computes together
//   gate/up pair i (I/16 an expert): T0 = gate rows 16i … 16i+15, T1 = up rows 16i … (h = SwiGLU of the pair in registers)
//   down pair j (H/32 an expert):    T0 = output rows 32j …, T1 = 32j + 16 …
// over K in super-chunks of 8 k-steps (128 k), 2304 B each, a pair's super-chunks contiguous:
//   [g = 0 … 3][lane 0 … 31] uint4 = {T0 word ks 2g, T1 word ks 2g, T0 word ks 2g+1, T1 word ks 2g+1}   2048 B
//   [r = 0 … 7][32 B]: byte 8g + 4h + 2t + i = e4m3 scale of tile Tt, row r + 8i, k-step 2g + h        256 B
// Requests: a warp's weight load = 512 B (16 B a lane); the scale block is in lane order (lane 4r + g's 8 B = row r,
// chunk g): one 256-B request, the other chunks' words by shuffle. Expert block: gate/up pairs, then down pairs.
#pragma once
#include <cstring>

#include "core/common.h"
#include "kernels/expert/expert.h"

namespace PLUS_NS::expert::nvfp4 {

constexpr int kSuperK = 8;      // k-steps (16 k) a super-chunk
constexpr int kSuperB = 2304;   // bytes a super-chunk (pair)
constexpr float kLift = 128.f;  // 2^(126 - 119): dq_pair's global scale factor companion

template <int H, int I>  // expert hidden (gate/up K, down N) and intermediate (gate/up rows, down K) on this rank
struct Pairs {
  static constexpr int kH = H, kI = I, kSuperB = nvfp4::kSuperB;
  static constexpr int kUpSC = H / 16 / kSuperK;  // super-chunks a gate/up pair
  static constexpr int kDnSC = I / 16 / kSuperK;  // a down pair
  static constexpr int kUpPairs = I / 16;
  static constexpr int kDnPairs = H / 32;
  static constexpr int kUpPairB = kUpSC * kSuperB;
  static constexpr int kDnPairB = kDnSC * kSuperB;
  static constexpr size_t kUpBytes = size_t(kUpPairs) * kUpPairB;
  static constexpr size_t kDnBytes = size_t(kDnPairs) * kDnPairB;
  static constexpr size_t kExpertBytes = kUpBytes + kDnBytes;
  static_assert(H % 128 == 0 && I % 128 == 0 && kUpSC % 2 == 0 && kDnSC % 2 == 0, "two super-chunks in flight");
};

// ---- device: dequant ------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {  // bf16x2 multiply, subnormals kept
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// e4m3 scales of rows r / r+8 (low 16 bits) → bf16x2 broadcasts of s·2^118 (normal scales)
__device__ __forceinline__ void sc_fp4(uint32_t two, uint32_t& lo, uint32_t& hi) {
  const uint32_t bits = (__byte_perm(two, 0, 0x4140) << 4) + 0x77007700u;
  lo = __byte_perm(bits, 0, 0x1010);
  hi = __byte_perm(bits, 0, 0x3232);
}
// the same broadcasts for every e4m3 byte (subnormal: m · 2^-9 · 2^118 = m · 2^109, a normal bf16; zero: 0): cvt is
// exact and × 2^118 (0x7A80) is exact, so a normal scale gives sc_fp4's bits
__device__ __forceinline__ void sc_fp4_cvt(uint32_t two, uint32_t& lo, uint32_t& hi) {
  uint32_t b;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, l; }" : "=r"(b) : "r"(two));
  b = hmul2(b, 0x7A807A80u);
  lo = __byte_perm(b, 0, 0x1010);
  hi = __byte_perm(b, 0, 0x3232);
}
// a lane's word (8 e2m1 codes) and its rows' scale broadcasts → A fragment (bf16x2 × 4) = e2m1 · 2^-126 × scale
__device__ __forceinline__ void dq_fp4(uint32_t q, uint32_t lo, uint32_t hi, uint32_t a[4]) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t w = q << (4 * j);
    a[j] = hmul2((w & 0x80008000u) | ((w & 0x70007000u) >> 6), (j & 1) ? hi : lo);
  }
}
// both tiles of a pair at k-step 2g + h (one cvt pair, shared by the two tiles): A = e2m1 · s · 2^-7 exactly
__device__ __forceinline__ void dq_pair(const uint4& w, uint32_t sw, int h, uint32_t a0[4], uint32_t a1[4]) {
  uint32_t b;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, l; }" : "=r"(b) : "r"(sw));
  uint32_t c;
  asm("{ .reg .b16 l, u; mov.b32 {l, u}, %1; cvt.rn.bf16x2.e4m3x2 %0, u; }" : "=r"(c) : "r"(sw));
  b = hmul2(b, 0x7B007B00u);
  c = hmul2(c, 0x7B007B00u);
  dq_fp4(h ? w.z : w.x, __byte_perm(b, 0, 0x1010), __byte_perm(b, 0, 0x3232), a0);
  dq_fp4(h ? w.w : w.y, __byte_perm(c, 0, 0x1010), __byte_perm(c, 0, 0x3232), a1);
}

// ---- pack -----------------------------------------------------------------------------------------------------------
// A fragment word of lane (r, q) for a 16-row tile at k-step ks: p0 / p1 = the e2m1 bytes of rows r / r+8
__host__ __device__ __forceinline__ uint32_t pack_word(const uint8_t* p0, const uint8_t* p1, int ks, int q) {
  const uint32_t b0 = p0[8 * ks + q], b4 = p0[8 * ks + q + 4], c0 = p1[8 * ks + q], c4 = p1[8 * ks + q + 4];
  // nibbles from the low end: a6 a4 a2 a0 a7 a5 a3 a1 (a0 = lo(b0), a1 = hi(b0), a2 = lo(c0), a3 = hi(c0),
  // a4 = lo(b4), a5 = hi(b4), a6 = lo(c4), a7 = hi(c4))
  return (c4 & 15) | (b4 & 15) << 4 | (c0 & 15) << 8 | (b0 & 15) << 12 | (c4 >> 4) << 16 | (b4 >> 4) << 20 |
         (c0 >> 4) << 24 | (b0 >> 4) << 28;
}

struct PackSrc {  // one expert + its destination block
  ExpertSrc s;
  uint8_t* dst;
};
// checkpoint layout → the pair layout of P; grid: one thread per 16-B output piece of the expert block (weights: uint4
// of (pair, super-chunk, g, lane); scales: two uint4 of (pair, super-chunk, r) = 16 B halves)
template <class P>
__global__ void k_pack(PackSrc a) {
  constexpr int kUpW = P::kUpPairs * P::kUpSC * 4 * 32, kDnW = P::kDnPairs * P::kDnSC * 4 * 32;
  constexpr int kUpS = P::kUpPairs * P::kUpSC * 8 * 2, kDnS = P::kDnPairs * P::kDnSC * 8 * 2;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= kUpW + kDnW + kUpS + kDnS) return;
  const ExpertSrc& s = a.s;
  auto rows = [&](bool up, int pair, int t, int rr, const uint8_t*& w, const uint8_t*& sc) {
    if (up) {
      const int row = 16 * pair + rr;
      w = t ? s.up + size_t(row) * s.ld_up : s.gate + size_t(row) * s.ld_gate;
      sc = t ? s.up_s + size_t(row) * s.ld_up_s : s.gate_s + size_t(row) * s.ld_gate_s;
    } else {
      const int row = 32 * pair + 16 * t + rr;
      w = s.down + size_t(row) * s.ld_down;
      sc = s.down_s + size_t(row) * s.ld_down_s;
    }
  };
  if (id < kUpW + kDnW) {
    const bool up = id < kUpW;
    const int x = up ? id : id - kUpW, lane = x & 31, g = (x >> 5) & 3, rest = x >> 7;
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc, r = lane >> 2, q = lane & 3;
    uint32_t v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int t = i & 1, h = i >> 1, ks = kSuperK * sc + 2 * g + h;
      const uint8_t *p0, *p1, *dummy;
      rows(up, pair, t, r, p0, dummy);
      rows(up, pair, t, r + 8, p1, dummy);
      v[i] = pack_word(p0, p1, ks, q);
    }
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) +
                 size_t(sc) * kSuperB + (g * 32 + lane) * 16;
    *reinterpret_cast<uint4*>(d) = make_uint4(v[0], v[1], v[2], v[3]);
  } else {
    const int y = id - kUpW - kDnW;
    const bool up = y < kUpS;
    const int x = up ? y : y - kUpS, half = x & 1, r = (x >> 1) & 7, rest = x >> 4;
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc;
    uint8_t b[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int byte = 16 * half + j, g = byte >> 3, h = (byte >> 2) & 1, t = (byte >> 1) & 1, i = byte & 1;
      const uint8_t *w, *scp;
      rows(up, pair, t, r + 8 * i, w, scp);
      b[j] = scp[kSuperK * sc + 2 * g + h];
    }
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) +
                 size_t(sc) * kSuperB + 2048 + 32 * r + 16 * half;
    uint4 o;
    memcpy(&o, b, 16);
    *reinterpret_cast<uint4*>(d) = o;
  }
}
template <class P>
inline int pack_threads() {
  return P::kUpPairs * P::kUpSC * (4 * 32 + 16) + P::kDnPairs * P::kDnSC * (4 * 32 + 16);
}

}  // namespace PLUS_NS::expert::nvfp4
