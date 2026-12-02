// gemm_act.cuh — activation quantization rules of the W8A8 formats (gemm.h): each format's official dynamic
// quantization of a bf16 activation to e4m3 with one scale a group of G elements along K, bit for bit. A rule is a
// policy (ActF32, ActMx, ActE8) the GEMM skeleton, its act-quant launch and its epilogues call; every rule keeps 4 scale
// bytes a token a 128-k group (the skeleton stages them alike): ActF32 one fp32, ActMx four ue8m0 (one a 32-group),
// ActE8 its ue8m0 in all four bytes.
//   ActF32 (FP8 block, fp32 scales — GLM fp8b): per_token_group_quant_fp8 (vLLM csrc, use_ue8m0 = false), G = 128:
//          amax from eps 1e-10; s = amax / 448 (IEEE division); q = e4m3(clamp(x / s, ±448)) round-to-nearest-even.
//   ActMx  (MXFP8 — GLM mxfp8_a8): upstream vLLM _mxfp8_e4m3_quantize_torch, G = 32 (below).
//   ActE8  (FP8 block, UE8M0 scales — ERNIE / DeepSeek's fp8 activation, G = 128): e = ceil(log2(max(amax, 1e-10) /
//          448)) as a UE8M0 byte (IEEE division, exact ceil from the bits); q = e4m3(clamp(x / 2^(e−127), ±448)).
// Namespace PLUS_NS::gk. Header only.
#pragma once
#include "kernels/gemm/gemm_prim.cuh"

namespace PLUS_NS {
namespace gk {

// ---- ActF32 ------------------------------------------------------------------------------------------------------------
constexpr float kQEps = 1e-10f, kQMax = 448.f;
__device__ __forceinline__ float act_scale(float amax) { return __fdiv_rn(fmaxf(amax, kQEps), kQMax); }
__device__ __forceinline__ uint32_t act_q(float x, float s) {
  const float q = fminf(fmaxf(__fdiv_rn(x, s), -kQMax), kQMax);
  return (uint32_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}
// The fp8b activation quantization written by a producer kernel (GLM P1017: no gemm_act_quant launch): one 128-group
// held by LG = 128 / E aligned consecutive lanes of a warp, E values a lane in k order (the producer's bf16 outputs as
// floats) — gemm_act_quant's arithmetic (k_act_q8: amax from kQEps over |x|, act_scale, act_q): max is exact, so the
// lane split changes nothing — the same bytes. q: the lane's E bytes; qs: the group's scale (the group's first lane).
// Every lane of the warp calls it (shuffles).
template <int E>
__device__ __forceinline__ void act_q8_group(const float (&v)[E], uint8_t* q, float* qs) {
  constexpr int LG = 128 / E;
  static_assert(E == 4 || E == 8 || E == 16, "4, 8 or 16 values a lane");
  float m = kQEps;
#pragma unroll
  for (int i = 0; i < E; i++) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
  for (int o = LG / 2; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float s = act_scale(m);
  uint32_t w[E / 4];
#pragma unroll
  for (int j = 0; j < E / 4; j++)
    w[j] = act_q(v[4 * j], s) | act_q(v[4 * j + 1], s) << 8 | act_q(v[4 * j + 2], s) << 16 | act_q(v[4 * j + 3], s) << 24;
  if constexpr (E == 16) *reinterpret_cast<uint4*>(q) = make_uint4(w[0], w[1], w[2], w[3]);
  else if constexpr (E == 8) *reinterpret_cast<uint2*>(q) = make_uint2(w[0], w[1]);
  else *reinterpret_cast<uint32_t*>(q) = w[0];
  if ((threadIdx.x & (LG - 1)) == 0) *qs = s;
}

// ---- ActMx -------------------------------------------------------------------------------------------------------------
// MXFP8 activation quantization, upstream vLLM _mxfp8_e4m3_quantize_torch (U:model_executor/layers/quantization/
// utils/mxfp8_utils.py, the torch path; on GB10 upstream calls FlashInfer's mxfp8_quantize instead, outside our refs):
// per 32 elements amax = max(|x|, FLT_MIN); sb = clamp(ceil(log2(amax · fl(1/448))) + 127, 0, 254) (torch divides a
// tensor by a scalar as a multiply by its float reciprocal); q = e4m3(x / 2^(sb − 127)) (|x / 2^…| ≤ 448 by
// construction; the clamp only guards ties of log2's rounding)
constexpr float kMxTiny = 1.17549435e-38f, kMxInv = 1.0f / 448.0f;
__device__ __forceinline__ uint32_t mx_scale(float amax) {
  const float sb = ceilf(log2f(__fmul_rn(fmaxf(amax, kMxTiny), kMxInv))) + 127.f;
  return (uint32_t)fminf(fmaxf(sb, 0.f), 254.f);
}
// q = e4m3(clamp(x / 2^(sb − 127))) as x · 2^(127 − sb): sb ∈ [0, 254], so the reciprocal 2^(127 − sb) is exact
// (2^−127 … 2^127, ue8m0f(254 − sb)) and the product is one correct rounding of the same real as the IEEE division —
// the same bits as act_q(x, ue8m0f(sb)) for every x (±0, subnormals, ±inf, NaN → the clamp), without the division
__device__ __forceinline__ uint32_t mx_q(float x, uint32_t sb) {
  const float q = fminf(fmaxf(__fmul_rn(x, ue8m0f(254u - sb)), -kQMax), kQMax);
  return (uint32_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}

// ---- ActE8 -------------------------------------------------------------------------------------------------------------
// UE8M0 byte of 2^ceil(log2(max(amax, eps) / 448)) — IEEE division as the reference, exact ceil from the bits
__device__ __forceinline__ uint32_t act_scale_e8(float amax, float eps) {
  const uint32_t b = __float_as_uint(fmaxf(amax, eps) / 448.0f);
  return ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0);
}
// x / 2^(e−127) to e4m3 (round to nearest even, saturating at ±448); 1 ≤ e ≤ 253
__device__ __forceinline__ uint32_t quant_e4m3(float x, uint32_t e) {
  const float q = fminf(fmaxf(x * __uint_as_float((254u - e) << 23), -448.0f), 448.0f);
  return (uint32_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}

// ---- the rules as policies -----------------------------------------------------------------------------------------
// G: elements a scale; kM0: the amax a group starts from; scale(amax) → S; q(x, S) → the e4m3 byte; stage(p, c, s): the
// scale into a token's 4 staged bytes of its 128-k group (p), c = the group's first column within the 128 (called by
// the group's first lane); store(qs, tok, ldq, c, s): into the caller's scales of rows ldq bytes apart (c: the group's
// first column).
struct ActF32 {
  static constexpr int G = 128;
  static constexpr float kM0 = kQEps;
  using S = float;
  __device__ static S scale(float amax) { return act_scale(amax); }
  __device__ static uint32_t q(float x, S s) { return act_q(x, s); }
  __device__ static void stage(uint8_t* p, int, S s) { *reinterpret_cast<float*>(p) = s; }
  __device__ static void store(void* qs, size_t tok, int ldq, int c, S s) {
    static_cast<float*>(qs)[tok * (ldq >> 7) + (c >> 7)] = s;
  }
};
struct ActMx {
  static constexpr int G = 32;
  static constexpr float kM0 = 0.f;
  using S = uint32_t;
  __device__ static S scale(float amax) { return mx_scale(amax); }
  __device__ static uint32_t q(float x, S s) { return mx_q(x, s); }
  __device__ static void stage(uint8_t* p, int c, S s) { p[c >> 5] = uint8_t(s); }
  __device__ static void store(void* qs, size_t tok, int ldq, int c, S s) {
    static_cast<uint8_t*>(qs)[tok * (ldq >> 5) + (c >> 5)] = uint8_t(s);
  }
};
struct ActE8 {
  static constexpr int G = 128;
  static constexpr float kM0 = 0.f;
  using S = uint32_t;
  __device__ static S scale(float amax) { return act_scale_e8(amax, kQEps); }
  __device__ static uint32_t q(float x, S s) { return quant_e4m3(x, s); }
  __device__ static void stage(uint8_t* p, int, S s) { *reinterpret_cast<uint32_t*>(p) = s * 0x01010101u; }
  __device__ static void store(void* qs, size_t tok, int ldq, int c, S s) {
    static_cast<uint32_t*>(qs)[tok * (ldq >> 7) + (c >> 7)] = s * 0x01010101u;
  }
};

}  // namespace gk
}  // namespace PLUS_NS
