// mma.cuh — ERNIE's names for the format GEMM library's primitives (common kernels/gemm: gemm_prim.cuh, gemm_act.cuh),
// shared by the GEMM, MoE and attention kernels: the tensor-core instructions on GB10 (sm_121a, the block-scaled operand
// layouts in gemm_prim.cuh), the activation's UE8M0 quantization (ActE8: act_scale_e8, quant_e4m3) and number / load /
// warp helpers. Same instructions, same expressions as before the library: same bits.
#pragma once
#include "kernels/gemm/gemm_act.cuh"
#include "kernels/gemm/gemm_prim.cuh"

namespace e55 {

using gk::act_scale_e8;
using gk::bf16_hi;
using gk::bf16_lo;
using gk::e2m1x4_expand;
using gk::mma_bf16;
using gk::mma_e2m1_e2m1;
using gk::mma_e2m1_e4m3;
using gk::pack_bf16x2;
using gk::quant_e4m3;
using gk::ue8m0_f32;
using gk::warp_max;
using gk::warp_sum;

// e4m3 × e4m3 with UE8M0 scales per 32 k (sfa: A row g + 8·(lane & 1), sfb: B column g)
__device__ __forceinline__ void mma_e4m3_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  gk::mma_mx(d, a0, a1, a2, a3, b0, b1, sfa, sfb);
}
// cp.async 16 B global → shared; ok == false fills zeros
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) { gk::cp16(smem, gmem, ok); }
__device__ __forceinline__ void cp_async_commit() { gk::cp_commit(); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  gk::cp_wait<N>();
}

}  // namespace e55
