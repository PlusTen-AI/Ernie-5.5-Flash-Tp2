// keyfmt.cuh — key-row formats of the latent-attention library (kernels/latent): the cache rows an engine writes and
// the in-place expansion its policy's expand hook runs inside the skeletons (dec.cuh / pf.cuh, Pol::kFp8; a row of
// either kind of a two-kind policy, dec.cuh "Two key kinds"). The formats are DeepSeek-V4.1's in-place quantizers
// (HF deepseek-ai/DeepSeek-V4.1-Flash-1214 @1589ebaa inference/kernel.py act_quant 41-124, fp4_quant_kernel /
// fp4_act_quant 127-204, inplace = True): the cache keeps the codes, and a row's expansion is exactly the bf16 values
// the reference keeps after its quantize-dequantize — every value is code × scale, exact in fp32 and in bf16.
//
//   Fp8x32  [D e4m3][D/32 UE8M0]          per 32 values: s = 2^ceil(log2(fl(max(amax, 1e-4) · fl(1/448)))) (the
//           (D 512: 528 B)                exponent bits of the product: kernel.py fast_round_scale), q =
//                                         e4m3_rn_satfinite(clamp(x / s, ±448)) (x / s exact: s a power of two)
//   Fp4x16  [D/2 e2m1 pairs][D/16 e4m3]   per 16 values: s = e4m3_rn(max(amax, 6·2^-9) / 6) (IEEE division, the
//           (D 512: 288 B)                tilelang kernel's — the torch stand-in's amax · fl(1/6) differs only when
//                                         amax / 6 sits on an e4m3 rounding boundary), q = e2m1_rne(clamp(x / s, ±6))
//                                         (IEEE division)
//   Fp4x32  [D/2 e2m1 pairs][D/32 UE8M0]  per 32 values: s = 2^ceil(log2(fl(max(amax, 6·2^-126) · fl(1/6)))), q =
//           (D 128: 68 B)                 e2m1_rne(clamp(x / s, ±6)) — the indexer's keys and queries
//   e2m1 pairs: the even value in the low nibble; e2m1_rne: round to nearest even on {0, .5, 1, 1.5, 2, 3, 4, 6}, the
//   sign kept (−0 for a small negative value, as the reference's cast). amax is over the input's values as given (the
//   caller's bf16 values as floats).
// Writers: one lane a scale group's share (below); expanders: one warp a row slot of the skeleton (bf16 [D] at the slot
// start, the row's bytes at byte offset OFF of the slot), every read of the row before any write (__syncwarp).
// Device code, namespace PLUS_NS::latent::kf. Exactness notes: e4m3 · 2^k and e2m1 · e4m3 have ≤ 4 and ≤ 6 significant
// bits — every product below is exact, so the order of the two roundings the reference takes (fp32 product, bf16 cast)
// does not matter.
#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace latent {
namespace kf {

// ---- numbers ----------------------------------------------------------------------------------------------------------
// UE8M0 byte of 2^ceil(log2(v)), v positive normal (exponent bits; a mantissa carries the exponent up)
__device__ __forceinline__ uint32_t ceil_pow2_byte(float v) {
  const uint32_t b = __float_as_uint(v);
  return ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0);
}
// 2^(e − 127) for a UE8M0 byte e in 1 … 254, and its exact reciprocal
__device__ __forceinline__ float ue8m0_val(uint32_t e) { return __uint_as_float(e << 23); }
__device__ __forceinline__ float ue8m0_inv(uint32_t e) { return __uint_as_float((254u - e) << 23); }
__device__ __forceinline__ uint32_t e4m3_rn(float x) {  // saturating, round to nearest even
  return (uint32_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float e4m3_val(uint32_t c) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)c, __NV_E4M3);
  return __half2float(__half(h));
}
// e2m1 code (bit 3 the sign) of v already clamped to [−6, 6]: nearest, ties to the even code
__device__ __forceinline__ uint32_t e2m1_rne(float v) {
  const float a = fabsf(v);
  const uint32_t c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
  return c | (__float_as_uint(v) >> 31 << 3);
}
__device__ __forceinline__ float e2m1_val(uint32_t c) {  // the code's value (−0 for code 8)
  const uint32_t m = c & 7;
  const float v = m < 4 ? 0.5f * float(m) : (m < 6 ? float(m - 2) : float(2 * m - 8));  // 0 .5 1 1.5 | 2 3 | 4 6
  return (c & 8) ? -v : v;
}

// ---- scale rules (kernel.py) ------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t fp8x32_scale(float amax) {  // UE8M0 byte
  return ceil_pow2_byte(__fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f));
}
__device__ __forceinline__ uint32_t fp4x32_scale(float amax) {  // UE8M0 byte
  return ceil_pow2_byte(__fmul_rn(fmaxf(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f));
}
__device__ __forceinline__ uint32_t fp4x16_scale(float amax) {  // e4m3 byte
  return e4m3_rn(__fdiv_rn(fmaxf(amax, 6.0f * 0x1p-9f), 6.0f));
}
__device__ __forceinline__ uint32_t fp8_code(float x, uint32_t e) {  // x / 2^(e−127): exact as x · 2^(127−e)
  return e4m3_rn(fminf(fmaxf(__fmul_rn(x, ue8m0_inv(e)), -448.f), 448.f));
}
__device__ __forceinline__ uint32_t fp4_code_p2(float x, uint32_t e) {  // power-of-two scale (Fp4x32)
  return e2m1_rne(fminf(fmaxf(__fmul_rn(x, ue8m0_inv(e)), -6.f), 6.f));
}
__device__ __forceinline__ uint32_t fp4_code_e4(float x, float s) {  // e4m3 scale (Fp4x16): IEEE division
  return e2m1_rne(fminf(fmaxf(__fdiv_rn(x, s), -6.f), 6.f));
}

// ---- writers ----------------------------------------------------------------------------------------------------------
// Fp8x32 of a 512-value row by one warp: lane l holds values 16l … 16l + 15 (v, floats of the caller's bf16 values) —
// codes at row + 16l (16 B), the scale of group l / 2 at row + 512 + l / 2 (even lanes). Every lane calls it.
__device__ __forceinline__ void fp8x32_store16(uint8_t* row, int lane, const float (&v)[16]) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  const uint32_t e = fp8x32_scale(am);
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; j++)
    w[j] = fp8_code(v[4 * j], e) | fp8_code(v[4 * j + 1], e) << 8 | fp8_code(v[4 * j + 2], e) << 16 |
           fp8_code(v[4 * j + 3], e) << 24;
  *reinterpret_cast<uint4*>(row + 16 * lane) = make_uint4(w[0], w[1], w[2], w[3]);
  if (!(lane & 1)) row[512 + (lane >> 1)] = uint8_t(e);
}
// the values Fp8x32 keeps (what the expansion gives), for a writer that also needs them (e.g. a staged bf16 copy)
__device__ __forceinline__ void fp8x32_values16(int lane, float (&v)[16]) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  const uint32_t e = fp8x32_scale(am);
  const float s = ue8m0_val(e);
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = __fmul_rn(e4m3_val(fp8_code(v[i], e)), s);
}
// Fp4x16 of a 512-value row by one warp: lane l holds values 16l … 16l + 15 = one scale group — codes at row + 8l
// (8 B), its e4m3 scale at row + 256 + l
__device__ __forceinline__ void fp4x16_store16(uint8_t* row, int lane, const float (&v)[16]) {
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) am = fmaxf(am, fabsf(v[i]));
  const uint32_t sc = fp4x16_scale(am);
  const float s = e4m3_val(sc);
  uint32_t w[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 16; i++) w[i >> 3] |= fp4_code_e4(v[i], s) << (4 * (i & 7));
  *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(w[0], w[1]);
  row[256 + lane] = uint8_t(sc);
}
// Fp4x32 of a 128-value vector by one warp: lane l holds values 4l … 4l + 3 (a scale group = 8 lanes) — codes at
// row + 2l (2 B), the scale of group l / 8 at row + 64 + l / 8 (lanes ≡ 0 mod 8). Rows 4-byte aligned (68 B apart).
__device__ __forceinline__ void fp4x32_store4(uint8_t* row, int lane, const float (&v)[4]) {
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 1; o < 8; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const uint32_t e = fp4x32_scale(am);
  const uint32_t c = fp4_code_p2(v[0], e) | fp4_code_p2(v[1], e) << 4 | fp4_code_p2(v[2], e) << 8 |
                     fp4_code_p2(v[3], e) << 12;
  *reinterpret_cast<uint16_t*>(row + 2 * lane) = uint16_t(c);
  if (!(lane & 7)) row[64 + (lane >> 3)] = uint8_t(e);
}

// ---- expanders (one warp, one row slot of the skeleton: bf16 [512] at the slot start, the row's bytes at OFF) -------
// 8 values (16 B of bf16) from 8 codes and their scale
__device__ __forceinline__ uint4 deq8_fp8(uint2 x, float s) {
  const uint32_t w[2] = {x.x, x.y};
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t((w[i] >> (16 * j)) & 0xFFFFu), __NV_E4M3);
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hr));
      o[2 * i + j] = pack2(__fmul_rn(f.x, s), __fmul_rn(f.y, s));
    }
  return make_uint4(o[0], o[1], o[2], o[3]);
}
__device__ __forceinline__ uint4 deq8_fp4(uint32_t c8, float s) {  // 8 nibbles, the low one first
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    o[i] = pack2(__fmul_rn(e2m1_val((c8 >> (8 * i)) & 15), s), __fmul_rn(e2m1_val((c8 >> (8 * i + 4)) & 15), s));
  return make_uint4(o[0], o[1], o[2], o[3]);
}
// Fp8x32, D 512 (528 B at OFF, 16-byte aligned): lane l → values 16l … 16l + 15
template <int OFF>
__device__ __forceinline__ void fp8x32_expand(bf16* slot, int lane) {
  static_assert(OFF % 16 == 0 && OFF >= 0, "Fp8x32 rows at a 16-byte offset");
  uint8_t* b = reinterpret_cast<uint8_t*>(slot);
  const uint4 x = *reinterpret_cast<const uint4*>(b + OFF + 16 * lane);
  const float s = ue8m0_val(b[OFF + 512 + (lane >> 1)]);
  __syncwarp();
  *reinterpret_cast<uint4*>(b + 32 * lane) = deq8_fp8(make_uint2(x.x, x.y), s);
  *reinterpret_cast<uint4*>(b + 32 * lane + 16) = deq8_fp8(make_uint2(x.z, x.w), s);
  __syncwarp();
}
// Fp4x16, D 512 (288 B at OFF, 8-byte aligned): lane l → values 16l … 16l + 15 (its scale group)
template <int OFF>
__device__ __forceinline__ void fp4x16_expand(bf16* slot, int lane) {
  static_assert(OFF % 8 == 0 && OFF >= 0, "Fp4x16 rows at an 8-byte offset");
  uint8_t* b = reinterpret_cast<uint8_t*>(slot);
  const uint2 x = *reinterpret_cast<const uint2*>(b + OFF + 8 * lane);
  const float s = e4m3_val(b[OFF + 256 + lane]);
  __syncwarp();
  *reinterpret_cast<uint4*>(b + 32 * lane) = deq8_fp4(x.x, s);
  *reinterpret_cast<uint4*>(b + 32 * lane + 16) = deq8_fp4(x.y, s);
  __syncwarp();
}
// the value of value i of an Fp8x32 / Fp4x16 row in memory (tests, slow paths)
__device__ __forceinline__ float fp8x32_at(const uint8_t* row, int i) {
  return __fmul_rn(e4m3_val(row[i]), ue8m0_val(row[512 + (i >> 5)]));
}
__device__ __forceinline__ float fp4x16_at(const uint8_t* row, int i) {
  return __fmul_rn(e2m1_val((row[i >> 1] >> (4 * (i & 1))) & 15), e4m3_val(row[256 + (i >> 4)]));
}

}  // namespace kf
}  // namespace latent
}  // namespace PLUS_NS
