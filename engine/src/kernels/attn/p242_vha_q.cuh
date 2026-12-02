// p242_vha_q.cuh — P1018 dsa_vha_q: dsa_vha_gate written as o_proj's FP8-block activation, selected by
// patch::on(dsa_vha_q). Included by dsa.cu inside its anonymous namespace (after p047_vha.cuh).
//
// Bitwise contract — the bytes of the e8b act quant (common kernels/gemm, group 128) on dsa_vha_gate's bf16 y:
// every y element is the base's (a = Σ_r V[h][r]·z[r][d] as the same fma chain over r = 0 … 15 from 0, o' = bf16(o +
// a), y = bf16(o'·gate)); per 128 columns of a row amax = the max of |y| (fmaxf: any order is the same value), the
// scale e = act_scale_e8(amax, 1e-10), each byte quant_e4m3(y, e) — the library's ActE8 helpers on the same floats. No
// bf16 y is stored and no act quant launch runs (GLM5.3F P1017's form: the producer writes the GEMM's input).
// Schedule: one CTA a row (P2203's), 256 threads = 4 heads × 64 lanes of 4 consecutive dims; a warp holds one 128-column
// quantization group (its amax one warp reduction, its 128 bytes one 4-byte store a lane); z[·][d…d+3] in registers,
// V in shared memory.
#pragma once

namespace p242 {

__global__ void __launch_bounds__(256) k_vha_q(const bf16* __restrict__ o, const float* __restrict__ z,
                                               const float* __restrict__ V, const bf16* __restrict__ gate, uint8_t* q,
                                               uint8_t* qs, long ldo, long ldq, long ldqs) {
  __shared__ float Vs[kLH * kVhaRank];
  const int m = blockIdx.x, tid = threadIdx.x, d = 4 * (tid & 63), hq = tid >> 6;
  for (int i = tid; i < kLH * kVhaRank; i += 256) Vs[i] = V[i];
  float zr[kVhaRank][4];
#pragma unroll
  for (int r = 0; r < kVhaRank; r++) {
    const float4 v = *reinterpret_cast<const float4*>(z + ((size_t)m * kVhaRank + r) * kMlaV + d);
    zr[r][0] = v.x, zr[r][1] = v.y, zr[r][2] = v.z, zr[r][3] = v.w;
  }
  __syncthreads();
#pragma unroll 2
  for (int it = 0; it < kLH / 4; it++) {
    const int h = 4 * it + hq;
    const uint2 ov = *reinterpret_cast<const uint2*>(o + (size_t)m * ldo + h * kMlaV + d);
    const uint2 gv = *reinterpret_cast<const uint2*>(gate + ((size_t)m * kLH + h) * kMlaV + d);
    const float of[4] = {gk::bf16_lo(ov.x), gk::bf16_hi(ov.x), gk::bf16_lo(ov.y), gk::bf16_hi(ov.y)};
    const float gf[4] = {gk::bf16_lo(gv.x), gk::bf16_hi(gv.x), gk::bf16_lo(gv.y), gk::bf16_hi(gv.y)};
    float y[4], mx = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float a = 0.f;
#pragma unroll
      for (int r = 0; r < kVhaRank; r++) a += Vs[h * kVhaRank + r] * zr[r][j];
      const float v = __bfloat162float(__float2bfloat16_rn(of[j] + a));
      y[j] = __bfloat162float(__float2bfloat16_rn(v * gf[j]));
      mx = fmaxf(mx, fabsf(y[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const uint32_t e = gk::act_scale_e8(mx, 1e-10f);
    const uint32_t w = gk::quant_e4m3(y[0], e) | gk::quant_e4m3(y[1], e) << 8 | gk::quant_e4m3(y[2], e) << 16 |
                       gk::quant_e4m3(y[3], e) << 24;
    *reinterpret_cast<uint32_t*>(q + (size_t)m * ldq + h * kMlaV + d) = w;
    if ((tid & 31) == 0) qs[(size_t)m * ldqs + ((h * kMlaV + d) >> 7)] = uint8_t(e);
  }
}

inline void run(const bf16* o, const float* z, const float* V, const bf16* gate, int M, uint8_t* q, uint8_t* qs,
                cudaStream_t s, long ldo) {
  k_vha_q<<<M, 256, 0, s>>>(o, z, V, gate, q, qs, ldo, long(kLH) * kMlaV, long(kLH) * kMlaV / 128);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace p242
