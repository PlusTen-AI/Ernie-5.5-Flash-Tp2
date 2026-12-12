// gemm_fmt.cuh — format policies of the GEMM skeleton (gemm.h: fp8b, mxfp8_a8, mx4_a8; e8b has its own schedules,
// gemm_e8*.cuh). A policy defines only what depends on the weight format:
//   · AF a_frag(uint4 word, uint32_t sc): the lane's 16-byte packed weight word of one k32 block (+ its weight-scale
//     value) → the MMA's A operand (the e4m3 bytes as packed at upload);
//   · kWsc / wsc(a tile's staged scales, kb): whether a_frag takes a weight-scale value, and which (mxfp8_a8: its row's
//     byte of block kb — kSGroup: the tile's scales staged by whole 128-k groups);
//   · the staged activation tile (bytes an element XE, row bytes xrow(KS), 16-B chunk placement xchunk) and
//     BF b_frag(stage, row, row bytes, kb, t, scales, kq): one n8 token tile's B operand of k32 block kb (kq: its
//     index in the 128-k group; scales: the stage's 4 bytes a token — fp8b one fp32, mxfp8_a8 four ue8m0);
//   · mma(d, A, B): the MMA kind (fp8b: m16n8k32 e4m3 with unit block scales; mxfp8_a8: m16n8k32 e4m3 with the
//     weight's and the activation's ue8m0 block scales in hardware);
//   · kStage, pscale(sw, sa), promote(acc, stage, s): whether a 128-k group's MMA chain runs into a stage accumulator
//     from 0 that then joins acc (fp8b: the fp32 scales are applied in software), or straight into acc;
//   · Act: the activation's quantization rule (gemm_act.cuh) — 4 scale bytes a token a 128-k group for every rule, so
//     the skeleton stages them the same way;
//   · kPack (gemm_pack.h): the lane word's k order at upload.
// A bf16 / EXL3 policy later: a wider packed word and its own a_frag; the skeleton's loops, splits, folds and epilogues
// stay. (An MXFP8 W8A16 policy — the weight dequantized exactly to bf16 — was here; a weight-only MXFP8 label runs on
// kernels/linear's MXFP8 path instead.)
#pragma once
#include "kernels/gemm/gemm_act.cuh"
#include "kernels/gemm/gemm_pack.h"

namespace PLUS_NS {
namespace gk {

// SiluAndMulWithClamp (vLLM activation_kernels.cu packed path, alpha 1, beta 0) on the bf16 GEMM outputs hg, hu
__device__ __forceinline__ float swiglu(float hg, float hu, float lim) {
  const float g = fminf(hg, lim), u = fmaxf(fminf(hu, lim), -lim);
  const float sl = bf16r(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))));
  return bf16r(__fmul_rn(sl, __fadd_rn(u, 0.f)));
}

// FP8 block 128 × 128 with fp32 scales (any value): per 128-k group the unit-scale MMA chain into a stage accumulator
// from 0, then acc = fma(stage, sw · sa, acc) (b12x block_fp8)
struct fmt_fp8b {
  static constexpr int kId = 2;  // kGemmFp8b
  static constexpr int XE = 1;   // staged activation: e4m3 (+ fp32 scale a token a group)
  static constexpr bool kActQ = true;
  static constexpr bool kStage = true;  // a group's chain from 0, then acc = fma(stage, sw · sa, acc)
  static constexpr int WSB = 0;  // weight scales: fp32 a (tile, 128-k group)
  static constexpr bool kSGroup = false;
  static constexpr bool kWsc = false;
  static constexpr int kPack = kPackNat;
  using Act = ActF32;
  struct AF {
    uint32_t a[4];
  };
  struct BF {
    uint32_t b0, b1;
  };
  // staged rows of KS e4m3 padded by 16 B (row strides 80 / 144 B = 20 / 36 words: the 4-byte fragment reads of
  // rows g = 0 … 7, t = 0 … 3 hit 32 distinct banks)
  __host__ __device__ static constexpr int xrow(int KS) { return KS + 16; }
  __device__ static int xchunk(int, int c, int) { return c; }
  __device__ static AF a_frag(uint4 w, uint32_t) { return AF{{w.x, w.y, w.z, w.w}}; }
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t*, int) {
    const uint8_t* p = st + r * rb + kb * 32 + 4 * t;
    return BF{*reinterpret_cast<const uint32_t*>(p), *reinterpret_cast<const uint32_t*>(p + 16)};
  }
  __device__ static void mma(float (&d)[4], const AF& A, const BF& B) {
    mma_e4m3(d, A.a[0], A.a[1], A.a[2], A.a[3], B.b0, B.b1);
  }
  __device__ static float pscale(float sw, float sa) { return __fmul_rn(sw, sa); }
  __device__ static void promote(float& acc, float st, float s) { acc = __fmaf_rn(st, s, acc); }
};

// fp8b with the activation staged in rows of exactly KS bytes, 16-B chunks XOR-swizzled by the row instead of the
// 16-B row pad (P1014's 128-k stages: with the pad two stages of 128 × 64 exceed 49 KB, 2 CTAs an SM). 128-B rows:
// chunk c ^ (r & 7) — the 4-byte fragment reads of rows g = 0 … 7, t = 0 … 3 hit 32 distinct banks; 64-B rows:
// c ^ ((r >> 1) & 3). The same bytes as fmt_fp8b reach the same MMAs: same arithmetic, same bits.
struct fmt_fp8b_sw : fmt_fp8b {
  __host__ __device__ static constexpr int xrow(int KS) { return KS; }
  __device__ static int xchunk(int r, int c, int rb) {
    return rb >= 128 ? c ^ (r & 7) : rb == 64 ? c ^ ((r >> 1) & 3) : c;
  }
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t*, int) {
    const uint8_t* row = st + r * rb + 4 * t;
    return BF{*reinterpret_cast<const uint32_t*>(row + xchunk(r, 2 * kb, rb) * 16),
              *reinterpret_cast<const uint32_t*>(row + xchunk(r, 2 * kb + 1, rb) * 16)};
  }
};

// MXFP8 W8A8 (the checkpoint's MXFP8 as labelled): the activation MXFP8 (ActMx), m16n8k32 with both ue8m0 scales in
// hardware, chained straight into acc. Slot permutation of a k32 block on both operands: slots 4t … 4t+3 ↔ k 8t … 8t+3,
// slots 16+4t … ↔ k 8t+4 … 8t+7 (one scale a 32-k block: the products and their scales are the block's whatever the
// slot), so a lane's B operand is 8 contiguous bytes of its token row. Packed at upload (gemm_make, kPackMx) in the
// MMA's own order — lane word = a0 a1 a2 a3 = row g k 8t … 8t+3 | row g+8 k 8t … | row g k 8t+4 … | row g+8 k 8t+4 …
// (one 16-B load is the A operand, no register shuffles) — and the weight scales per (16-row tile, 128-k group) as 64 B
// [16 rows][4 k32 blocks] (a lane's 4 blocks of its row in one 32-bit word; the same 16 B a tile a k32 block, so a
// tile's scales stay nkb · 16 contiguous bytes from any group boundary).
struct fmt_mxfp8_a8 {
  static constexpr int kId = 3;  // kGemmMxfp8A8
  static constexpr int XE = 1;
  static constexpr bool kActQ = true;
  static constexpr bool kStage = false;
  static constexpr int WSB = 16;  // weight-scale bytes a (16-row tile, k32 block)
  static constexpr bool kSGroup = true;  // … staged by whole 128-k groups ([tile][group][16 rows][4 blocks])
  static constexpr bool kWsc = true;
  static constexpr int kPack = kPackMx;
  using Act = ActMx;
  struct AF {
    uint32_t a[4], sf;
  };
  struct BF {
    uint32_t b0, b1, sf;
  };
  // the lane's MMA scale byte (row g + 8·(lane & 1): the scale_vec::1X A layout, mma_mx) of k32 block kb, from a
  // tile's staged scales starting at a group boundary
  __device__ static int srow() { return ((threadIdx.x & 31) >> 2) + 8 * (threadIdx.x & 1); }
  __device__ static uint32_t wsc(const uint8_t* s, int kb) { return s[(kb >> 2) * 64 + srow() * 4 + (kb & 3)]; }
  // staged rows of KS e4m3 (rb = KS): a half-warp's 8-B reads hit rows 4p … 4p+3, 32 B each; 128-B rows XOR their
  // 16-B chunks by 2·(r & 3), 64-B rows by 2·((r >> 1) & 1), 32-B rows need nothing — conflict-free
  __host__ __device__ static constexpr int xrow(int KS) { return KS; }
  __device__ static int xchunk(int r, int c, int rb) {
    return rb >= 128 ? c ^ ((r & 3) << 1) : rb == 64 ? c ^ (((r >> 1) & 1) << 1) : c;
  }
  __device__ static AF a_frag(uint4 w, uint32_t sc) {  // sc: wsc()
    return AF{{w.x, w.y, w.z, w.w}, sc};
  }
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t* xs, int kq) {
    const uint2 v = *reinterpret_cast<const uint2*>(st + r * rb + xchunk(r, kb * 2 + (t >> 1), rb) * 16 + (t & 1) * 8);
    return BF{v.x, v.y, xs[r * 4 + kq]};
  }
  __device__ static void mma(float (&d)[4], const AF& A, const BF& B) {
    mma_mx(d, A.a[0], A.a[1], A.a[2], A.a[3], B.b0, B.b1, A.sf, B.sf);
  }
  __device__ static float pscale(float, float) { return 1.f; }
  __device__ static void promote(float& acc, float st, float) { acc += st; }
};

// MXFP4 weights × FP8 activations (W4A8; gemm.h kGemmMx4A8): fp8b's skeleton — the activation per token per 128-k group
// with an fp32 scale (ActF32), a group's 4 k32 MMAs into a stage accumulator from 0, then acc = fma(stage, sa, acc) —
// with the weight's ue8m0 scale (one a row a k32 block) in the instruction instead of a block scale in the promote:
// m16n8k32 kind::mxf8f6f4.block_scale e2m1 × e4m3, sfa = the lane's row byte (row g + 8·(lane & 1), mxfp8_a8's
// staging [tile][128-k group][16 rows][4 blocks]), sfb = the unit byte. Every product e2m1 · 2^(sw − 127) · e4m3 is
// exact; the instruction's fp32 sum of a k32 block joins the stage (the MMA's C operand), groups in ascending k.
// The lane word (kPackNat) holds the block's e2m1 codes one a byte in bits 5:2 (the instruction's operand form;
// expanded once at upload from the checkpoint's nibbles: the same codes).
struct fmt_mx4_a8 {
  static constexpr int kId = 5;  // kGemmMx4A8
  static constexpr int XE = 1;
  static constexpr bool kActQ = true;
  static constexpr bool kStage = true;   // a group's chain from 0, then acc = fma(stage, sa, acc)
  static constexpr int WSB = 16;         // weight-scale bytes a (16-row tile, k32 block)
  static constexpr bool kSGroup = true;  // … staged by whole 128-k groups
  static constexpr bool kWsc = true;
  static constexpr int kPack = kPackNat;
  using Act = ActF32;
  struct AF {
    uint32_t a[4], sf;
  };
  using BF = fmt_fp8b::BF;
  __host__ __device__ static constexpr int xrow(int KS) { return fmt_fp8b::xrow(KS); }
  __device__ static int xchunk(int r, int c, int rb) { return fmt_fp8b::xchunk(r, c, rb); }
  __device__ static uint32_t wsc(const uint8_t* s, int kb) { return fmt_mxfp8_a8::wsc(s, kb); }
  __device__ static AF a_frag(uint4 w, uint32_t sc) { return AF{{w.x, w.y, w.z, w.w}, sc}; }
  __device__ static BF b_frag(const uint8_t* st, int r, int rb, int kb, int t, const uint8_t* xs, int kq) {
    return fmt_fp8b::b_frag(st, r, rb, kb, t, xs, kq);
  }
  __device__ static void mma(float (&d)[4], const AF& A, const BF& B) {
    mma_e2m1_e4m3(d, A.a[0], A.a[1], A.a[2], A.a[3], B.b0, B.b1, A.sf, 0x7Fu);
  }
  __device__ static float pscale(float, float sa) { return sa; }  // (the weight's scale is in the instruction)
  __device__ static void promote(float& acc, float st, float s) { acc = __fmaf_rn(st, s, acc); }
};

}  // namespace gk
}  // namespace PLUS_NS
