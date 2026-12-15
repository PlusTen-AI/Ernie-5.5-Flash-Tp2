// dev.cuh — device helpers of the GQA attention library (kernels/gqa): ex2, packed loads, the transposed ldmatrix, the
// e4m3 ↔ bf16 conversions of an FP8 KV row, and the Hadamard-rotated INT4 KV format (store, read-back, the rotation of
// a warp's vector / of an MMA accumulator). Ergo and Inkling-2-Small's attention (models/*/kernels/attn) and the core
// skeleton (core.cuh) use them; none rounds anything beyond what its name says. Moved here from the two engines'
// attn.cu (12-14 C1), the code unchanged.
//
// INT4 KV (a head vector of 128 dims; Inkling's full layers, attn.h "INT4"): H = the 128-point Sylvester Hadamard / √128,
// applied as the butterfly stages of index bits 0 … 6 in that order ((a, b) → (a + b, a − b), fp32, each rounded), then
// × fp32(128^-½). y = H·x; groups of 32 along the 128: scale = fp16_rn(amax ⊘ 7), code = clamp(rint(y ⊘ scale), −7, 7)
// (0 when scale = 0), nibble = code + 8 (byte b of a head's 64 B: dims 2b low, 2b + 1 high); read back as
// bf16_rn(code · scale) (the fp32 product is exact).
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "core/common.h"
#include "kernels/gemm/gemm_prim.cuh"

namespace PLUS_NS {
namespace gqa {

constexpr float kC1 = float(0.08838834764831845 * 1.4426950408889634);  // fp32(128^-½ · log2 e): the score scale
constexpr float kL2E = 1.4426950408889634f;                              // log2 e (a bias in the log2 domain)

__device__ __forceinline__ float ex2a(float x) {  // ex2.approx.ftz
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void l2pf(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void ld4(const bf16* p, float v[4]) {  // four bf16 (8 B) → fp32
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  v[0] = gk::bf16_lo(u.x), v[1] = gk::bf16_hi(u.x), v[2] = gk::bf16_lo(u.y), v[3] = gk::bf16_hi(u.y);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(s));
}
// four e4m3 (bytes 0…3) → bf16 pairs (exact)
__device__ __forceinline__ uint2 fp8x4_bf16(uint32_t w) {
  uint32_t h0, h1;
  asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
      : "=r"(h0), "=r"(h1)
      : "r"(w));
  const float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<__half2*>(&h1));
  return make_uint2(gk::pack_bf16x2(a.x, a.y), gk::pack_bf16x2(b.x, b.y));
}
// four fp32 → e4m3 RNE saturating, byte i = value i
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

// ---- INT4 KV (above) ------------------------------------------------------------------------------------------------
constexpr int kI4Codes = 64;  // bytes of a head vector's codes (128 nibbles); a row: K codes [KvH] ‖ V codes [KvH] ‖ the
                              // scales [KvH][K 4 ‖ V 4 fp16] (16 B a KV head) at 2·KvH·kI4Codes
constexpr float kHs = 0.08838834764831845f;  // fp32(128^-½)
__device__ __forceinline__ void bfly(float& a, float& b) {
  const float x = __fadd_rn(a, b), y = __fsub_rn(a, b);
  a = x, b = y;
}
// a warp's 128-vector, lane holding dims 4·lane + i: index bits 0, 1 in the lane, bits 2 … 6 across lanes (xor 1 … 16)
__device__ __forceinline__ void had_lane(float y[4], int lane) {
  bfly(y[0], y[1]), bfly(y[2], y[3]);
  bfly(y[0], y[2]), bfly(y[1], y[3]);
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = __shfl_xor_sync(0xffffffffu, y[i], m);
      y[i] = (lane & m) ? __fsub_rn(p, y[i]) : __fadd_rn(y[i], p);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = __fmul_rn(y[i], kHs);
}
// the MMA accumulator rows of a warp (O[dt][2·hr + e] = dim 8·dt + 2·t4 + e of row hr): bit 0 = e, bits 1, 2 = t4
// (xor 1, 2 within the quad), bits 3 … 6 = dt; every lane must call it (the quad shuffles)
__device__ __forceinline__ void had_frag(float O[16][4], int t4) {
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) bfly(O[dt][0], O[dt][1]), bfly(O[dt][2], O[dt][3]);
#pragma unroll
  for (int m = 1; m <= 2; m <<= 1) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float p = __shfl_xor_sync(0xffffffffu, O[dt][j], m);
        O[dt][j] = (t4 & m) ? __fsub_rn(p, O[dt][j]) : __fadd_rn(O[dt][j], p);
      }
    }
  }
#pragma unroll
  for (int hb = 1; hb < 16; hb <<= 1) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
      if (dt & hb) continue;
#pragma unroll
      for (int j = 0; j < 4; ++j) bfly(O[dt][j], O[dt + hb][j]);
    }
  }
#pragma unroll
  for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) O[dt][j] = __fmul_rn(O[dt][j], kHs);
  }
}
// a warp's head vector y (lane: dims 4·lane + i, fp32) → H·y as INT4: the lane's 4 nibbles (dims 4·lane …, 16 bits) and
// its group's fp16 scale (group = lane / 8)
__device__ __forceinline__ uint32_t kv4_pack(float y[4], int lane, __half& sh) {
  had_lane(y, lane);
  float am = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  sh = __float2half_rn(__fdiv_rn(am, 7.f));
  const float sc = __half2float(sh);
  uint32_t nib = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float c = sc > 0.f ? fminf(fmaxf(rintf(__fdiv_rn(y[i], sc)), -7.f), 7.f) : 0.f;
    nib |= uint32_t(int(c) + 8) << (4 * i);
  }
  return nib;
}
// 8 nibbles (dims 8·i … of a group, low nibble first) × the group's scale → 8 bf16 (bf16_rn of the exact fp32 product)
__device__ __forceinline__ uint4 kv4_word(uint32_t w, float sc) {
  float f[8];
#pragma unroll
  for (int n = 0; n < 8; ++n)
    f[n] = __fmul_rn(__uint_as_float(0x4B000000u | ((w >> (4 * n)) & 15u)) - 8388616.f, sc);  // (2^23 + u) − (2^23 + 8)
  return make_uint4(gk::pack_bf16x2(f[0], f[1]), gk::pack_bf16x2(f[2], f[3]), gk::pack_bf16x2(f[4], f[5]),
                    gk::pack_bf16x2(f[6], f[7]));
}
// one 32-dim group (16 B of codes, its scale) → the four 16-B chunks 4·grp … of a bf16 row (the tiles' swizzle)
__device__ __forceinline__ void kv4_group(const uint4 c, float sc, uint8_t* row, int grp, int key) {
  const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(row + (((4 * grp + i) ^ (key & 7)) << 4)) = kv4_word(w[i], sc);
}

}  // namespace gqa
}  // namespace PLUS_NS
