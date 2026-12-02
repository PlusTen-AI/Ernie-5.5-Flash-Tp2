// gemm_prim.cuh — the device primitives of the format GEMM library (gemm.h) and of the engines' other block-scaled
// kernels: loads (streamed weights, cp.async, programmatic launch, L2 prefetch), the tensor-core instructions on GB10
// (sm_121a) and a few number helpers. Namespace PLUS_NS::gk (an engine's own names for them: e.g. ERNIE's
// kernels/gemm/mma.cuh). Header only; nothing here rounds differently from the instruction it wraps.
//
// m16n8k32 8-bit operands (mma.sync kind::mxf8f6f4.block_scale, scale_vec::1X, byte / thread selectors 0 — the layout
// DeepSeekV4.1-Flash-Pico's micro/mma.cu (MIT) measured on GB10, checked again by the engines' tests), lane (g = lane>>2,
// t = lane&3):
//   A (16 × 32, row-major bytes): a0 = A[g][4t…4t+3], a1 = A[g+8][4t…], a2 = A[g][16+4t…], a3 = A[g+8][16+4t…]
//   B (32 × 8, column j = 32 bytes along k): b0 = B[col g][4t…4t+3], b1 = B[col g][16+4t…]
//   D (16 × 8 fp32): d0, d1 = D[g][2t, 2t+1]; d2, d3 = D[g+8][2t, 2t+1]
//   sfa = UE8M0 scale of A row g + 8·(lane & 1) (byte 0 of the register), sfb = that of B column g (each per 32 k)
//   e2m1 operands (kind::mxf8f6f4): one value per byte, in bits 5:2
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace PLUS_NS {
namespace gk {

// ---- loads ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint4 ldg_stream(const void* p) {  // weights: read once, L1 bypassed
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool ok) {  // 16 B, zero-filled when !ok
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp4(void* smem, const void* gmem, bool ok) {  // 4 B, zero-filled when !ok
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(gmem), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
// four 8 × 8 b16 matrices from shared memory (lane l gives row l & 7 of matrix l >> 3): r_i = matrix i's row g, cols 2t
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(s));
}

// ---- MMA ------------------------------------------------------------------------------------------------------------
// D += A(16×16 bf16) · B(16×8 bf16): a0 = A[g][2t, 2t+1], a1 = A[g+8][…], a2 = A[g][2t+8, 2t+9], a3 = A[g+8][…];
// b0 = B[col g][2t, 2t+1], b1 = B[col g][2t+8, 2t+9]; d0, d1 = D[g][2t, 2t+1], d2, d3 = D[g+8][…]
__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// D += A(16×32 e4m3) · B(32×8 e4m3) with ue8m0 block scales per 32 k: sfa = the scale of A row g + 8·(lane & 1), sfb =
// that of B column g (byte 0 of each register)
__device__ __forceinline__ void mma_mx(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
// the same with block scales 2^0 (the official kernels' unit-scale MXF8 MMA)
__device__ __forceinline__ void mma_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  constexpr uint32_t kUnit = 0x7F7F7F7Fu;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kUnit), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(kUnit), "h"((uint16_t)0), "h"((uint16_t)0));
}
// D = A · B + 0 (unit block scales): a 128-k group's first MMA into a stage accumulator — the chain from 0 (the stage
// zeroed, then mma_e4m3) without the zeroing: the same C value, the same bits
__device__ __forceinline__ void mma_e4m3_z(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                           uint32_t b1) {
  constexpr uint32_t kUnit = 0x7F7F7F7Fu;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},{%14},{%15,%16},{%17},{%18,%19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f), "r"(kUnit),
        "h"((uint16_t)0), "h"((uint16_t)0), "r"(kUnit), "h"((uint16_t)0), "h"((uint16_t)0));
}
// A in e2m1 (MXFP4 weights), B in e4m3 (MXFP8 activations)
__device__ __forceinline__ void mma_e2m1_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
// both operands e2m1 (MXFP4 × MXFP4)
__device__ __forceinline__ void mma_e2m1_e2m1(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// ---- numbers ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float ue8m0f(uint32_t s) { return __uint_as_float(s == 0 ? 0x00400000u : (s << 23)); }
__device__ __forceinline__ float ue8m0_f32(uint32_t e) { return __uint_as_float(e << 23); }  // (e = 0 → 0)
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// four packed e2m1 codes (16 bits, low nibble = lower k) → four bytes, code in bits 5:2
__device__ __forceinline__ uint32_t e2m1x4_expand(uint32_t v16) {
  const uint32_t p = __byte_perm(v16, 0, 0x1100);  // b0 b0 b1 b1
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

}  // namespace gk
}  // namespace PLUS_NS
