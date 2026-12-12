// fmt_mxfp4_a4.cuh — expert GEMM library, format policy MXFP4 W4A4 (kernels/expert/expert.h): OCP MXFP4 weights (e2m1
// codes, one e8m0 scale a 32-k group, no global scale; e.g. AMD Quark's `fp4` export: U8 [N, K/2] codes with the even
// k in the low nibble + U8 [N, K/32] scales) × MXFP4 activations quantized at run time (W4A4), native block-scaled MMA
// mma.sync m16n8k64 kind::mxf4nvf4 scale_vec::2X (e2m1 × e2m1, ue8m0 per 32 k, fp32 accumulate).
//
// Fragments (the same A / B registers as fmt_nvfp4_a4: lane g = lane / 4, t = lane % 4; a k64 row segment = 32 bytes of
// the row-major codes, low nibble = lower k — measured on GB10, ERNIE's indexer and moe_probe_a4):
//   A a0 = row g bytes 4t … 4t+3, a1 = row g+8 bytes 4t …, a2 = row g bytes 16+4t …, a3 = row g+8 bytes 16+4t …
//   B b0 = column g bytes 4t …, b1 = column g bytes 16+4t …          (a token row of the quantized activation, as stored)
//   sfa = a 32-bit word of A row g + 8·(t & 1), sfb = one of B column g; the byte selector BA / BB (0 or 2) picks two
//         bytes of the word: byte BA → k 0–31, byte BA + 1 → k 32–63 (the thread selector 0); D as every m16n8
// Weight layout: the pair / super-chunk grid of fmt_nvfp4 (a "pair" = two 16-row tiles one warp computes together:
// gate/up pair i = gate rows 16i … and up rows 16i …; down pair j = output rows 32j …, 32j + 16 …; a super-chunk = 128 k
// = two k64 steps kk), Pairs<H, I> with 2176-B super-chunks:
//   [w = 2·kk + T][lane][16 B] = {a0, a1, a2, a3} of tile T at k64 step kk  (= fmt_nvfp4_a4's code half)   2048 B
//   [r = 0 … 15][kk][T][2 B] = the two e8m0 scales (k 0–31, 32–63 of step kk) of tile T's row r                128 B
// so lane (g, t) loads 8 B at 2048 + 8·(g + 8·(t & 1)) = {word of step 0, word of step 1} of its scale row, and tile T's
// MMA at step kk takes that word with BA = 2T (one 128-B request a super-chunk, no shuffles). The checkpoint's bytes
// reach the MMA unchanged (packing re-tiles only): an expert block is exactly the stored bytes.
// Activations (B): row-major codes [M][K/2] (low nibble = even k) + e8m0 scales [M][K/32]; a super-chunk's B scale word
// = the row's 4 scale bytes of its 128 k, step kk with BB = 2kk.
//
// Activation quantization = the format's dynamic rule (Quark `fp4` per_group 32, scale_calculation_mode "even",
// round_method half_even; docs: models/glm-5.3/docs/formats.md §2): per 32 values, a = max |v| (exact),
//   b = (bits(a) + 0x200000) & 0x7F800000 (a mantissa ≥ 0.75 rounds a up to the next power of two),
//   e = max(b >> 23 − 129, −127), scale byte e + 127, codes = cvt.rn.satfinite.e2m1x2(v · 2^−e)  (v · 2^−e is exact),
// a zero code always +0 (Quark's; the sign of a zero changes no sum).
//
// The chain step (mma_add): the MMA runs with C = 0 and its result is added to the running fp32 sum with one
// __fadd_rn — every output = (((0 + S_0) + S_1) + …) in k64 order, the same in every regime and tile shape. S_k = the
// instruction's sum of the step's 64 products e2m1 · e2m1 · 2^(sa + sb − 254), measured on GB10 (models/glm-5.3
// engine/tests/test_mxfp4.py probe, 2,097,152 sums, all four selector pairs): the exact sum rounded toward zero to fp32
// whenever the two 32-groups' exponents E = sa + sb differ by ≤ 33 (exact when it is a float: a 32-group's sum is a
// multiple of 2^(E − 2) below 2^(E + 11)); at 34 … 42 the smaller group's low bits are partly dropped (2,879 of the
// probe's sums differ from that rule there). With C ≠ 0 the instruction would round C + sum at its own alignment —
// C = 0 keeps every step a function of its 64 products only.
#pragma once
#include <cstring>

#include "kernels/expert/fmt_nvfp4_a4.cuh"

namespace PLUS_NS::expert::mxfp4a4 {

constexpr int kSuperB = 2176;  // a super-chunk (pair, 128 k): 2048 B codes + 128 B e8m0 scales

template <int H, int I>  // expert hidden (gate/up K, down N) and intermediate (gate/up rows, down K) on this rank
struct Pairs {
  static constexpr int kH = H, kI = I, kSuperB = mxfp4a4::kSuperB;
  static constexpr int kUpSC = H / 128;  // super-chunks a gate/up pair
  static constexpr int kDnSC = I / 128;  // a down pair
  static constexpr int kUpPairs = I / 16;
  static constexpr int kDnPairs = H / 32;
  static constexpr int kUpPairB = kUpSC * kSuperB;
  static constexpr int kDnPairB = kDnSC * kSuperB;
  static constexpr size_t kUpBytes = size_t(kUpPairs) * kUpPairB;
  static constexpr size_t kDnBytes = size_t(kDnPairs) * kDnPairB;
  static constexpr size_t kExpertBytes = kUpBytes + kDnBytes;
  static_assert(H % 256 == 0 && I % 256 == 0, "two super-chunks in flight");
};

// ---- MMA ------------------------------------------------------------------------------------------------------------
// d += A·B with the scale words' byte selectors BA / BB (0: bytes 0, 1; 2: bytes 2, 3) — the instruction of ERNIE's
// indexer (models/ernie-5.5-flash kernels/attn/p046_select.cuh mma_e2m1_k64 = this with BA = BB = 0, p091 mma_k64)
template <int BA, int BB>
__device__ __forceinline__ void mma_k64(float d[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  static_assert((BA == 0 || BA == 2) && (BB == 0 || BB == 2), "scale_vec::2X byte selectors");
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%13, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BA), "n"(BB));
}
// the chain step: acc += the step's sum (the MMA from C = 0, then one fp32 add a lane value)
template <int BA, int BB>
__device__ __forceinline__ void mma_add(float acc[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa,
                                        uint32_t sfb) {
  float d[4] = {0.f, 0.f, 0.f, 0.f};
  mma_k64<BA, BB>(d, a, b0, b1, sfa, sfb);
#pragma unroll
  for (int i = 0; i < 4; i++) acc[i] = __fadd_rn(acc[i], d[i]);
}

// ---- activation quantization ----------------------------------------------------------------------------------------
// the e8m0 scale of a 32-group with absolute maximum amax (exact fp32 of the values): returns the byte e + 127 and
// mul = 2^−e (a normal float for every e in −127 … 126)
__device__ __forceinline__ uint32_t scale_e8(float amax, float& mul) {
  const uint32_t b = (__float_as_uint(amax) + 0x00200000u) & 0x7F800000u;
  const int e = max(int(b >> 23) - 129, -127);
  mul = __uint_as_float(uint32_t(127 - e) << 23);
  return uint32_t(e + 127);
}
// a word of e2m1 nibbles with every −0 code (8) made +0
__device__ __forceinline__ uint32_t pos0(uint32_t w) {
  const uint32_t nz = ((w & 0x77777777u) + 0x77777777u) & 0x88888888u;  // bit 3 of a nibble: magnitude ≠ 0
  return w & (0x77777777u | nz);
}
// two values → one byte of codes (x0 in the low nibble): x · mul rounded to nearest even on the e2m1 grid, ±6 at most
__device__ __forceinline__ uint32_t e2m1x2(float x0, float x1, float mul) { return pos0(nvfp4a4::e2m1x2(x0, x1, mul)); }

// ---- pack (device kernel): checkpoint layout → pair super-chunks ---------------------------------------------------
// a lane's 16-B code piece of tile rows r0 (row g) / r8 (row g + 8) at the k64 step whose codes start at byte kb of a row:
//   A8 false (this file, mma.m16n8k64 kind::mxf4nvf4): {a0, a1, a2, a3} = r0[4t …] | r8[4t …] | r0[16+4t …] | r8[16+4t …]
//   A8 true (fmt_mxfp4_a8.cuh, mma.m16n8k32 kind::mxf8f6f4, two k32 blocks a step): {x, y, z, w} = block 0's
//            (r0 codes k 4t … 4t+3 | r8's << 16), (r0 codes k 16+4t … | r8's << 16), then block 1's the same — the same
//            bytes of the checkpoint in another order (the scale half of a super-chunk is the same in both)
template <bool A8>
__device__ __forceinline__ uint4 code_piece(const uint8_t* r0, const uint8_t* r8, int kb, int t) {
  auto word = [](const uint8_t* p) {  // 4 bytes, possibly unaligned rows: byte loads
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
  };
  if constexpr (!A8) {
    return make_uint4(word(r0 + kb + 4 * t), word(r8 + kb + 4 * t), word(r0 + kb + 16 + 4 * t), word(r8 + kb + 16 + 4 * t));
  } else {
    auto half = [](const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; };
    auto two = [&](int o) { return half(r0 + kb + o + 2 * t) | half(r8 + kb + o + 2 * t) << 16; };
    return make_uint4(two(0), two(8), two(16), two(24));
  }
}
// ExpertSrc (expert.h) with MXFP4 rows: gate / up [I] × H/2 B, scales [I] × H/32; down [H] × I/2, scales [H] × I/32
// (row strides in bytes; g_* unused). grid: one thread per 16-B piece of the expert block (codes: (pair, super-chunk,
// w, lane); scales: (pair, super-chunk, two rows))
template <class P, bool A8 = false>
__global__ void k_pack(nvfp4::PackSrc a) {
  constexpr int kUpW = P::kUpPairs * P::kUpSC * 4 * 32, kDnW = P::kDnPairs * P::kDnSC * 4 * 32;
  constexpr int kUpS = P::kUpPairs * P::kUpSC * 8, kDnS = P::kDnPairs * P::kDnSC * 8;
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
    const int x = up ? id : id - kUpW, lane = x & 31, w = (x >> 5) & 3, rest = x >> 7;
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc, g = lane >> 2, t = lane & 3;
    const int kk = w >> 1, T = w & 1, kb = 32 * (2 * sc + kk);  // byte offset of the k64 step in a row
    const uint8_t *r0, *r8, *dummy;
    rows(up, pair, T, g, r0, dummy);
    rows(up, pair, T, g + 8, r8, dummy);
    const uint4 v = code_piece<A8>(r0, r8, kb, t);
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) + size_t(sc) * kSuperB +
                 (w * 32 + lane) * 16;
    *reinterpret_cast<uint4*>(d) = v;
  } else {
    const int y = id - kUpW - kDnW;
    const bool up = y < kUpS;
    const int x = up ? y : y - kUpS, rp = x & 7, rest = x >> 3;  // rows 2rp, 2rp + 1
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc;
    uint8_t b[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {  // byte 8r + 4kk + 2T + gi of the block
      const int r = 2 * rp + (j >> 3), kk = (j >> 2) & 1, T = (j >> 1) & 1, gi = j & 1;
      const uint8_t *dummy, *scp;
      rows(up, pair, T, r, dummy, scp);
      b[j] = scp[4 * sc + 2 * kk + gi];
    }
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) + size_t(sc) * kSuperB +
                 2048 + 16 * rp;
    uint4 o;
    memcpy(&o, b, 16);
    *reinterpret_cast<uint4*>(d) = o;
  }
}
template <class P>
inline int pack_threads() { return P::kUpPairs * P::kUpSC * (4 * 32 + 8) + P::kDnPairs * P::kDnSC * (4 * 32 + 8); }

// ---- compact scales (the P1200 moe_scale4 technique in the e8m0 form): a 4-bit offset a group on a per-row base -----
// Expert block in regions (all 16-B aligned, the block 128-B): gate/up codes [kUpPairs][kUpSC][2048 B] (the super-chunk
// code layout above) · down codes [kDnPairs][kDnSC][2048] · gate/up nibble words [kUpPairs][kUpSC][64 B] · down
// [kDnPairs][kDnSC][64] · gate/up pair headers [kUpPairs][48 B] · down [kDnPairs][48]
// (Pairs<6144, 512>: 4,876,800 B instead of 5,013,504, −2.73 %)
//   nibbles  word r (4 B) of a super-chunk = scale row r's 8 scales: byte j = d(step 0, j) | d(step 1, j) << 4 with
//            j = 2T + gi (tile T, group gi of the k64 step), d = scale − base(T, r); so (w & 0x0F0F0F0F) + B and
//            ((w >> 4) & 0x0F0F0F0F) + B, B = base(0, r) · 0x0101 + base(1, r) · 0x01010000, are the byte form's scale
//            words of steps 0 / 1 (no carries: a base + 15 ≤ 254)
//   header   byte 2r + T = base(T, r) = the row's smallest scale over the pair's K; [32] u64 = the pair's escape: 0, or
//            the device address of its scales in the byte form ([kSC][128 B], the scale-block layout above) — a pair
//            with a row whose scales span more than 16 values (so every checkpoint byte stays representable)
// Every scale byte reaches the MMA unchanged: the same operands, the same bits as the byte form.
namespace cs {
template <class P>  // the regions of an expert block of P (Pairs)
struct Layout {
  static constexpr size_t kUC = 0, kDC = kUC + size_t(P::kUpPairs) * P::kUpSC * 2048;
  static constexpr size_t kUN = kDC + size_t(P::kDnPairs) * P::kDnSC * 2048;
  static constexpr size_t kDN = kUN + size_t(P::kUpPairs) * P::kUpSC * 64;
  static constexpr size_t kUH = kDN + size_t(P::kDnPairs) * P::kDnSC * 64;
  static constexpr size_t kDH = kUH + size_t(P::kUpPairs) * 48;
  static constexpr size_t kExpert = kDH + size_t(P::kDnPairs) * 48;
  static_assert(kExpert % 128 == 0 && kUN % 16 == 0 && kUH % 16 == 0 && kDH % 16 == 0, "cs layout");
};
// a pair row's scale bytes in the checkpoint layout: gate/up pair i T0 = gate row 16i + r, T1 = up row 16i + r; down pair j
// T = rows 32j + 16T + r
__device__ __forceinline__ const uint8_t* srow(const ExpertSrc& s, bool up, int pair, int T, int r) {
  if (up) {
    const int row = 16 * pair + r;
    return T ? s.up_s + size_t(row) * s.ld_up_s : s.gate_s + size_t(row) * s.ld_gate_s;
  }
  return s.down_s + size_t(32 * pair + 16 * T + r) * s.ld_down_s;
}
// codes only, into the code regions (k_pack's code pieces)
template <class P, bool A8 = false>
__global__ void k_pack_codes(nvfp4::PackSrc a) {
  using L = Layout<P>;
  constexpr int kUpW = P::kUpPairs * P::kUpSC * 4 * 32, kDnW = P::kDnPairs * P::kDnSC * 4 * 32;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= kUpW + kDnW) return;
  const ExpertSrc& s = a.s;
  const bool up = id < kUpW;
  const int x = up ? id : id - kUpW, lane = x & 31, w = (x >> 5) & 3, rest = x >> 7;
  const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc, g = lane >> 2, t = lane & 3;
  const int kk = w >> 1, T = w & 1, kb = 32 * (2 * sc + kk);
  auto rowp = [&](int rr) -> const uint8_t* {
    if (up) {
      const int row = 16 * pair + rr;
      return T ? s.up + size_t(row) * s.ld_up : s.gate + size_t(row) * s.ld_gate;
    }
    return s.down + size_t(32 * pair + 16 * T + rr) * s.ld_down;
  };
  const uint8_t *r0 = rowp(g), *r8 = rowp(g + 8);
  const uint4 v = code_piece<A8>(r0, r8, kb, t);
  *reinterpret_cast<uint4*>(a.dst + (up ? L::kUC : L::kDC) + (size_t(pair) * nsc + sc) * 2048 + (w * 32 + lane) * 16) = v;
}
// bases: one thread per pair row (gate/up pairs then down pairs, 32 rows a pair: T = bit 4, r = bits 0–3) — the row's
// smallest scale over K into its header byte; a row spanning more than 16 values flags its pair (flag[pair index],
// zeroed by the caller); the header's escape address zeroed
template <class P>
__global__ void k_base(ExpertSrc s, uint8_t* blk, unsigned* flag) {
  using L = Layout<P>;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= (P::kUpPairs + P::kDnPairs) * 32) return;
  const bool up = id < P::kUpPairs * 32;
  const int x = up ? id : id - P::kUpPairs * 32, pair = x >> 5, T = (x >> 4) & 1, r = x & 15;
  const int n = up ? P::kH / 32 : P::kI / 32;
  const uint8_t* sp = srow(s, up, pair, T, r);
  int lo = 255, hi = 0;
  for (int k = 0; k < n; k++) {
    const int v = sp[k];
    lo = min(lo, v);
    hi = max(hi, v);
  }
  uint8_t* h = blk + (up ? L::kUH : L::kDH) + size_t(pair) * 48;
  h[2 * r + T] = uint8_t(lo);
  if (hi - lo > 15) atomicOr(flag + (up ? pair : P::kUpPairs + pair), 1u);
  if (x % 32 == 0) *reinterpret_cast<unsigned long long*>(h + 32) = 0ull;
}
// records: one thread per (pair, super-chunk, scale row r): the nibble word of row r (both tiles, both k64 steps); a pair
// with an escape address: its byte-form 8 B of row r into the escape block instead (nibble word 0)
template <class P>
__global__ void k_rec(ExpertSrc s, uint8_t* blk) {
  using L = Layout<P>;
  constexpr int NU = P::kUpPairs * P::kUpSC * 16, ND = P::kDnPairs * P::kDnSC * 16;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= NU + ND) return;
  const bool up = id < NU;
  const int x = up ? id : id - NU, r = x & 15, rest = x >> 4, nsc = up ? P::kUpSC : P::kDnSC;
  const int sc = rest % nsc, pair = rest / nsc;
  const uint8_t* h = blk + (up ? L::kUH : L::kDH) + size_t(pair) * 48;
  uint8_t* esc = reinterpret_cast<uint8_t*>(*reinterpret_cast<const unsigned long long*>(h + 32));
  uint8_t v[8];  // byte-form order 4kk + 2T + gi
#pragma unroll
  for (int T = 0; T < 2; T++) {
    const uint8_t* sp = srow(s, up, pair, T, r) + 4 * sc;
#pragma unroll
    for (int kk = 0; kk < 2; kk++)
#pragma unroll
      for (int gi = 0; gi < 2; gi++) v[4 * kk + 2 * T + gi] = sp[2 * kk + gi];
  }
  uint32_t nw = 0;
  if (esc) {
    uint2 o;
    memcpy(&o, v, 8);
    *reinterpret_cast<uint2*>(esc + size_t(sc) * 128 + 8 * r) = o;
  } else {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t b = h[2 * r + (j >> 1)];
      nw |= ((uint32_t(v[j]) - b) | (uint32_t(v[4 + j]) - b) << 4) << (8 * j);
    }
  }
  *reinterpret_cast<uint32_t*>(blk + (up ? L::kUN : L::kDN) + (size_t(pair) * nsc + sc) * 64 + 4 * r) = nw;
}
// the byte form's scale word of k64 step kk from a nibble word and its row's base word B
__device__ __forceinline__ uint32_t expand(uint32_t nw, int kk, uint32_t B) {
  return ((kk ? nw >> 4 : nw) & 0x0F0F0F0Fu) + B;
}
// B of a header's base pair (a u16: base(0, r) | base(1, r) << 8)
__device__ __forceinline__ uint32_t base_word(uint32_t b) { return (b & 255u) * 0x0101u + (b >> 8) * 0x01010000u; }
}  // namespace cs

}  // namespace PLUS_NS::expert::mxfp4a4
