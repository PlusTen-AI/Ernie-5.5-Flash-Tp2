// fmt_mxfp4_a8.cuh — expert GEMM library, format policy MXFP4 W4A8 (kernels/expert/expert.h): OCP MXFP4 weights (e2m1
// codes, one e8m0 scale a row a 32-k group, no global scale — the storage of fmt_mxfp4_a4: U8 [N, K/2] codes with the
// even k in the low nibble + U8 [N, K/32] scales; compressed-tensors `mxfp4-pack-quantized` `weight_packed` /
// `weight_scale`, Quark's `fp4` export, ERNIE's experts) × 8-bit float activations (e4m3), native block-scaled MMA
//   mma.sync m16n8k32 kind::mxf8f6f4.block_scale scale_vec::1X  e2m1 × e4m3, ue8m0 scales, fp32 accumulate
// — the kernel form of ERNIE's routed experts (models/ernie-5.5-flash kernels/moe/moe.cu k_up / k_down: one 8-byte word
// of packed codes a lane a k32 block, expanded to the byte-per-code operand in registers, the row's e8m0 byte as the
// instruction's A scale), on this library's pair grid. Two activation rules:
//   ActG128 (compressed-tensors input_activations: float 8 bit, group 128, dynamic — GLM-5.3's RedHat pack; = the GEMM
//            library's ActF32, kernels/gemm/gemm_act.cuh): per token per 128 consecutive k, s = max(amax, 1e-10) / 448
//            (fp32, IEEE), q = e4m3_rn_sat(clamp(x / s, ±448)); the scale is not a power of two, so the instruction runs
//            with a unit B scale and a 128-k group's four k32 MMAs chain into a stage accumulator from 0 (C = the
//            running stage), then acc = fma(stage, s, acc) — groups in ascending k. Bit for bit the GEMM library's
//            kGemmMx4A8 (gemm_fmt.cuh fmt_mx4_a8): a dense MXFP4 linear and a routed expert are one arithmetic.
//   ActE32  (MXFP8 activations: e4m3 + one ue8m0 a 32-k group — ERNIE's): the activation's scale byte is the
//            instruction's B scale; the k32 blocks chain straight into one fp32 accumulator from 0 (C = acc) — ERNIE's
//            chain; on ERNIE's shapes this is its kernel's arithmetic (the check: models/glm-5.3 docs/formats.md §8.6).
// Every product e2m1 · 2^(sw − 127) · e4m3 (· 2^(sx − 127)) is exact; a k32 block's value is the instruction's fp32
// sum of its 32 products and C.
//
// Layout = fmt_mxfp4_a4's pair / super-chunk grid with the code half re-ordered for k32 blocks (Pairs<H, I>, 2176-B
// super-chunks; the compact-scale form mxfp4a4::cs — P1200 — unchanged: its scale regions and headers serve both):
//   [w = 2·kk + T][lane][16 B] = {x, y, z, w} of tile T at k64 step kk: x = block j = 2kk codes k 4t … 4t+3 of row g |
//       row g + 8's << 16, y = the same rows' codes k 16+4t …, z / w = block 2kk + 1 likewise                      2048 B
//   [r = 0 … 15][kk][T][2 B] = the e8m0 scales of tile T's row r: byte gi = k32 block 2kk + gi                      128 B
// so a lane's four 16-B loads of a super-chunk are its four blocks of both tiles, and its 8-B scale load (row g +
// 8·(t & 1): {word of step 0, word of step 1}) holds the scale of (tile T, block 2kk + gi) in byte 2T + gi of word kk —
// the instruction's byte selector. The checkpoint's bytes reach the MMA unchanged (packing re-tiles only; mxfp4a4
// k_pack / k_pack_codes with A8 = true).
// A −0 code (compressed-tensors keeps the sign of a zero) changes no sum.
#pragma once
#include "kernels/expert/pair_chain.cuh"
#include "kernels/gemm/gemm_act.cuh"

namespace PLUS_NS::expert::mxfp4a8 {

constexpr int kSuperB = mxfp4a4::kSuperB;  // 2176: a super-chunk (pair, 128 k) = 2048 B codes + 128 B e8m0 scales
template <int H, int I>
using Pairs = mxfp4a4::Pairs<H, I>;        // the same grid and sizes (an expert block is the stored bytes)
namespace cs = mxfp4a4::cs;                // P1200's compact scales: the same regions (codes in this file's order)

// ---- MMA ------------------------------------------------------------------------------------------------------------
// d = A·B + d: A = 16 rows × 32 k of e2m1 codes one a byte (bits 5:2), B = 32 k × 8 tokens of e4m3; sfa: a 32-bit word of
// A row g + 8·(t & 1) whose byte BA is the block's e8m0 scale; sfb: a word of B column (token) g whose byte BB is its
// e8m0 scale (0x7F: 2^0). (gemm_prim.cuh mma_e2m1_e4m3 = this with BA = BB = 0 through register selectors.)
template <int BA, int BB>
__device__ __forceinline__ void mma_k32(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                        uint32_t b1, uint32_t sfa, uint32_t sfb) {
  static_assert(BA >= 0 && BA < 4 && BB >= 0 && BB < 4, "scale_vec::1X byte selectors");
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, 0}, %11, {%13, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(BA), "n"(BB));
}
constexpr uint32_t kUnit = 0x7F7F7F7Fu;  // the unit ue8m0 scale in every byte

// the A operand of block gi (0 / 1) of a lane's 16-B code piece (a k64 step of one tile)
struct AFrag {
  uint32_t a[4];
};
__device__ __forceinline__ AFrag a_frag(const uint4& w, int gi) {
  const uint32_t lo = gi ? w.z : w.x, hi = gi ? w.w : w.y;
  return AFrag{{gk::e2m1x4_expand(lo & 0xFFFFu), gk::e2m1x4_expand(lo >> 16), gk::e2m1x4_expand(hi & 0xFFFFu),
                gk::e2m1x4_expand(hi >> 16)}};
}

// ---- the decode / mid chain (pair_chain.cuh's skeleton: a warp streams a pair's super-chunks, two in flight) --------
// B operands of one super-chunk (one 128-k activation group) for NB n8 token tiles: the lane's token row g (e4m3, K
// bytes a row) and — ActG128 — the fp32 scales of the lane's two D columns (tokens 2t, 2t + 1 of the tile)
template <int NB>
struct BA8 {
  uint32_t b[NB][4][2];  // [n8][k32 block j][b0, b1]
  float s[NB][2];        // [n8][D column parity]
};
// src[n]: the lane's token row (nullptr: no row → zeros); ss[n][c]: the scale row (fp32 [K / 128]) of the token of D
// column 2t + c (nullptr → 0: its outputs are not stored)
template <int NB>
__device__ __forceinline__ void ldb_a8(BA8<NB>& d, const uint8_t* const (&src)[NB], const float* const (&ss)[NB][2],
                                       int sc, int lane) {
  const int t = lane & 3;
#pragma unroll
  for (int n = 0; n < NB; n++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint8_t* p = src[n] + 128 * sc + 32 * j + 4 * t;
      d.b[n][j][0] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(p)) : 0u;
      d.b[n][j][1] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(p + 16)) : 0u;
    }
#pragma unroll
    for (int c = 0; c < 2; c++) d.s[n][c] = ss[n][c] ? __ldcg(ss[n][c] + sc) : 0.f;
  }
}
// mma_k32 on byte `ba` (0 … 3, a constant after unrolling) of the A scale word: the word shifted so the byte is byte 0
// and the instruction's selectors stay 0 — the form of ERNIE's kernels and of the GEMM library (gemm_prim.cuh
// mma_e2m1_e4m3), the one that has run on GB10. (The immediate selectors 1 … 3 of mma_k32<BA, 0> assemble but have not
// run: the build that used them died of another instruction — a cp.async form of its tile kernels, GLM-5.3 moe.cu
// cp16pa's note — and they were not tried again.)
__device__ __forceinline__ void mma_k32s(int ba, float d[4], const AFrag& A, uint32_t b0, uint32_t b1, uint32_t sfa) {
  mma_k32<0, 0>(d, A.a[0], A.a[1], A.a[2], A.a[3], b0, b1, sfa >> (8 * ba), kUnit);
}
// one super-chunk of a pair under ActG128: per (tile, n8) the four k32 MMAs in ascending k into a stage from 0, then
// acc = fma(stage, s, acc). Block by block (a block's A fragments expanded once); the (tile, n8) chains are independent,
// so the order across them is free.
template <int NB>
__device__ __forceinline__ void super_mma_a8(const Super& c, const BA8<NB>& b, float (&acc)[2][NB][4]) {
  float st[2][NB][4];
#pragma unroll
  for (int T = 0; T < 2; T++)
#pragma unroll
    for (int n = 0; n < NB; n++) st[T][n][0] = st[T][n][1] = st[T][n][2] = st[T][n][3] = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {  // k32 block j of the group: k64 step kk = j / 2, block gi = j % 2 of the step
    const int kk = j >> 1, gi = j & 1;
    const AFrag A0 = a_frag(c.w[2 * kk], gi), A1 = a_frag(c.w[2 * kk + 1], gi);
    const uint32_t sw = kk ? c.s.y : c.s.x;  // byte 2T + gi: the scale of (tile T, block 2kk + gi)
#pragma unroll
    for (int n = 0; n < NB; n++) {
      mma_k32s(gi, st[0][n], A0, b.b[n][j][0], b.b[n][j][1], sw);
      mma_k32s(2 + gi, st[1][n], A1, b.b[n][j][0], b.b[n][j][1], sw);
    }
  }
#pragma unroll
  for (int n = 0; n < NB; n++)
#pragma unroll
    for (int T = 0; T < 2; T++) {
      acc[T][n][0] = __fmaf_rn(st[T][n][0], b.s[n][0], acc[T][n][0]);
      acc[T][n][1] = __fmaf_rn(st[T][n][1], b.s[n][1], acc[T][n][1]);
      acc[T][n][2] = __fmaf_rn(st[T][n][2], b.s[n][0], acc[T][n][2]);
      acc[T][n][3] = __fmaf_rn(st[T][n][3], b.s[n][1], acc[T][n][3]);
    }
}
// stream NSC super-chunks of a pair (two in flight, c0 / c1 loaded by the caller with FmMx4::load / load_cs — the scale
// half and the load addresses are fmt_mxfp4_a4's) against one n8 tile of FP8 activation rows, the B words of a
// super-chunk requested with its weights (pair_chain_a4's stream); CS: the weight scales from the compact layout
// through the pair view P (pair_mx4c) — the same scale bytes reach the MMAs.
// One n8 tile a call (NB 1): a super-chunk's B words are 10 registers an n8 tile, and with two tiles the chain does not
// fit 128 registers a thread beside two super-chunks of weights (measured: ptxas spills accumulators, LDL.LU reloads in
// the loop) — a caller with more rows runs the chain once an n8 tile (the pair's weights again, from L2).
template <int NB, int NSC, bool CS>
__device__ __forceinline__ void pair_chain_a8(const uint8_t* W, PairMx4C& P, Super& c0, Super& c1,
                                              const uint8_t* const (&src)[NB], const float* const (&ss)[NB][2], int lane,
                                              float (&acc)[2][NB][4]) {
  static_assert(NB == 1, "one n8 tile a chain");
  BA8<NB> b0, b1;
  ldb_a8<NB>(b0, src, ss, 0, lane);
  ldb_a8<NB>(b1, src, ss, 1, lane);
#pragma unroll 1
  for (int sc = 0; sc < NSC; sc += 2) {
    if constexpr (CS) FmMx4::scales_cs(c0, P, sc, lane);
    super_mma_a8<NB>(c0, b0, acc);
    if (sc + 2 < NSC) {
      if constexpr (CS) FmMx4::load_cs(c0, P, sc + 2, lane);
      else FmMx4::load(c0, W + size_t(sc + 2) * kSuperB, lane);
      ldb_a8<NB>(b0, src, ss, sc + 2, lane);
    }
    if constexpr (CS) FmMx4::scales_cs(c1, P, sc + 1, lane);
    super_mma_a8<NB>(c1, b1, acc);
    if (sc + 3 < NSC) {
      if constexpr (CS) FmMx4::load_cs(c1, P, sc + 3, lane);
      else FmMx4::load(c1, W + size_t(sc + 3) * kSuperB, lane);
      ldb_a8<NB>(b1, src, ss, sc + 3, lane);
    }
  }
}

// ---- activation quantization ----------------------------------------------------------------------------------------
// ActG128 = gk::ActF32 (gemm_act.cuh): a bf16 row [K] → e4m3 [K] + fp32 [K / 128]. Whole rows: gemm_act_quant(kGemmFp8b
// | kGemmMx4A8, …) — the bytes a shared-expert / dense FP8 GEMM on the same input already holds (one quantization of x
// serves the shared expert and the routed experts). In a producer kernel: gk::act_q8_group<E> (a warp of 128 / E lanes a
// group; an h group of 128 intermediate values = 8 gate/up pair tiles of 16).
// TP note: a rank part whose K cut is a multiple of 128 keeps whole groups — per-rank quantization of h is the unsplit
// one, bit for bit.

// ---- reference chains from the row-major layouts (tests; one warp a (16-row weight tile, 8-token tile)) --------------
// wq [N][K/2] codes + ws [N][K/32] e8m0 (N % 16 == 0, K % 128 == 0); aq [R][K] e4m3 (row stride K);
//   E32 false: as fp32 [R][K/128] (ActG128) → y[r][n] = the staged chain (super_mma_a8's order)
//   E32 true:  as ue8m0 bytes [R][K/32] (ActE32) → y[r][n] = the straight chain (ERNIE's order)
// y fp32 [R][N]. No packed layout, no pair grid: the arithmetic alone.
template <bool E32>
__global__ void k_ref_a8(const uint8_t* __restrict__ aq, const void* __restrict__ as, int R, const uint8_t* __restrict__ wq,
                         const uint8_t* __restrict__ ws, int N, int K, float* __restrict__ y) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, r0 = blockIdx.y * 8;
  const int tok = r0 + g, K2 = K / 2, KB = K / 32;
  const bool live = tok < R;
  const uint8_t* wa = wq + size_t(16 * tile + g) * K2;
  const uint8_t* wb = wa + size_t(8) * K2;
  const uint8_t* sr = ws + size_t(16 * tile + g + 8 * (lane & 1)) * KB;  // the lane's scale row
  const uint8_t* xr = aq + size_t(live ? tok : 0) * K;
  auto half = [](const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8; };
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, st[4] = {0.f, 0.f, 0.f, 0.f};
  for (int kb = 0; kb < KB; kb++) {
    const uint32_t a0 = gk::e2m1x4_expand(half(wa + 16 * kb + 2 * t)), a1 = gk::e2m1x4_expand(half(wb + 16 * kb + 2 * t));
    const uint32_t a2 = gk::e2m1x4_expand(half(wa + 16 * kb + 8 + 2 * t));
    const uint32_t a3 = gk::e2m1x4_expand(half(wb + 16 * kb + 8 + 2 * t));
    const uint32_t b0 = live ? *reinterpret_cast<const uint32_t*>(xr + 32 * kb + 4 * t) : 0u;
    const uint32_t b1 = live ? *reinterpret_cast<const uint32_t*>(xr + 32 * kb + 16 + 4 * t) : 0u;
    if constexpr (E32) {
      const uint32_t sx = live ? static_cast<const uint8_t*>(as)[size_t(tok) * KB + kb] : 0x7Fu;
      mma_k32<0, 0>(acc, a0, a1, a2, a3, b0, b1, sr[kb], sx);
    } else {
      mma_k32<0, 0>(st, a0, a1, a2, a3, b0, b1, sr[kb], kUnit);
      if ((kb & 3) == 3) {  // the 128-k group ends: promote with the D columns' token scales
        const float* sp = static_cast<const float*>(as);
        const int c0 = r0 + 2 * t, c1 = c0 + 1, gi = kb >> 2;
        const float s0 = c0 < R ? sp[size_t(c0) * (KB / 4) + gi] : 0.f, s1 = c1 < R ? sp[size_t(c1) * (KB / 4) + gi] : 0.f;
        acc[0] = __fmaf_rn(st[0], s0, acc[0]), acc[1] = __fmaf_rn(st[1], s1, acc[1]);
        acc[2] = __fmaf_rn(st[2], s0, acc[2]), acc[3] = __fmaf_rn(st[3], s1, acc[3]);
        st[0] = st[1] = st[2] = st[3] = 0.f;
      }
    }
  }
#pragma unroll
  for (int c = 0; c < 2; c++) {
    const int col = r0 + 2 * t + c;
    if (col >= R) continue;
    y[size_t(col) * N + 16 * tile + g] = acc[c];
    y[size_t(col) * N + 16 * tile + g + 8] = acc[2 + c];
  }
}
// launch: grid (N / 16, ⌈R / 8⌉), 32 threads

}  // namespace PLUS_NS::expert::mxfp4a8
