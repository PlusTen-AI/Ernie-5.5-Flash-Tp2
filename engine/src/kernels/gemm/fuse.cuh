// fuse.cuh — ERNIE's own ops in the format GEMM library's e8b launches (common kernels/gemm: gemm_e8_ops.cuh, the hook
// policy GemmHooks; gemm.cu includes this before the library): its RMSNorm (kernels/glue rmsnorm's k_rms reduction tree,
// so a fused norm is that kernel's bits — kProNorm, and the side kv norm of GemmAux) and SiTU (situ_bf16's vLLM
// situ_and_mul — kProAct, kEpiActQ). Patches: P1005 f8_fuse_ops / P1011 f8_situ_epi (gemm.cu gemm_model()).
#pragma once
#include "kernels/gemm/gemm.h"
#include "kernels/gemm/gemm_prim.cuh"

#define PLUS_GEMM_HOOKS 1

namespace e55 {
namespace fuse {
using namespace gk;

// k_rms: 256 threads, thread i sums x[i + 256·s]² in order s (ss += v·v), warp_sum, then one warp_sum over the 8 warp
// sums in lanes 0–7 (lanes 8–31 zero), rs = rsqrt(sum / n + eps). The zero lanes of that last butterfly drop out exactly
// (x + 0 = x; sums of squares are never −0), leaving ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)).
__device__ __forceinline__ float rs_of(const float* w8, int n) {
  return rsqrtf(__fdiv_rn(((w8[0] + w8[4]) + (w8[2] + w8[6])) + ((w8[1] + w8[5]) + (w8[3] + w8[7])), float(n)) + kEps);
}

// One warp per row (n = 256·NS): lane l plays thread 32·v + l of each virtual warp v — the same chains and butterflies.
// xv: the row's values x[256·s + 32·v + l].
template <int NS>
__device__ __forceinline__ float rms_scale(const bf16* x, int lane, float (&xv)[NS][8]) {
#pragma unroll
  for (int s = 0; s < NS; s++)
#pragma unroll
    for (int v = 0; v < 8; v++) xv[s][v] = __bfloat162float(x[256 * s + 32 * v + lane]);
  float p[8];
#pragma unroll
  for (int v = 0; v < 8; v++) {
    float ss = 0.f;
#pragma unroll
    for (int s = 0; s < NS; s++) ss += xv[s][v] * xv[s][v];
    p[v] = warp_sum(ss);
  }
  return rs_of(p, NS * 256);
}

// rs of rows 0 … mv − 1 (mv ≤ 8, row stride ldx) by the whole CTA (128 threads): threads 0–63 take one row, 64–127 the
// next (4 row pairs, every load in flight); thread j = tid & 63 plays k_rms threads 4j … 4j+3 (one 8-byte load per
// 256-column slab s, chains in order s) — lanes 4(j & 7) + b of virtual warp j >> 3, so the virtual butterfly's steps
// 16, 8, 4 are shuffles xor 4, 2, 1 and steps 2, 1 are local: warp total = (p0 + p2) + (p1 + p3).
// red: shared [8][8], rs: shared [mv]; ends with __syncthreads.
template <int NS>
__device__ __forceinline__ void rms_rows(const bf16* x, int ldx, int mv, float* red, float* rs) {
  const int tid = threadIdx.x, j = tid & 63, half = tid >> 6, lane = tid & 31, w = tid >> 5;
  uint2 u[4][NS];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int r = 2 * i + half;
#pragma unroll
    for (int s = 0; s < NS; s++)
      u[i][s] = r < mv ? *reinterpret_cast<const uint2*>(x + (size_t)r * ldx + 256 * s + 4 * j) : make_uint2(0, 0);
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    if (2 * i >= mv) break;  // CTA-uniform
    float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < NS; s++) {
      const float v0 = bf16_lo(u[i][s].x), v1 = bf16_hi(u[i][s].x), v2 = bf16_lo(u[i][s].y), v3 = bf16_hi(u[i][s].y);
      p[0] += v0 * v0, p[1] += v1 * v1, p[2] += v2 * v2, p[3] += v3 * v3;
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
#pragma unroll
      for (int b = 0; b < 4; b++) p[b] += __shfl_xor_sync(0xffffffffu, p[b], o);
    const int r = 2 * i + half;
    if ((lane & 7) == 0 && r < mv) red[r * 8 + 4 * (w & 1) + (lane >> 3)] = (p[0] + p[2]) + (p[1] + p[3]);
  }
  __syncthreads();
  if (tid < mv) rs[tid] = rs_of(red + tid * 8, NS * 256);
  __syncthreads();
}

// the side RMSNorm (GemmAux), row r by one warp: y = bf16(x · rs · w) (k_rms's bits)
template <int NS>
__device__ __forceinline__ void aux_row(const GemmAux& x, int r, int lane) {
  const bf16* xr = x.x + (size_t)r * x.ldx;
  float xv[NS][8];
  const float rs = rms_scale<NS>(xr, lane, xv);
  bf16* yr = x.y + (size_t)r * x.ldy;
#pragma unroll
  for (int s = 0; s < NS; s++)
#pragma unroll
    for (int v = 0; v < 8; v++) {
      const int i = 256 * s + 32 * v + lane;
      yr[i] = __float2bfloat16_rn(xv[s][v] * rs * __bfloat162float(x.w[i]));
    }
}

}  // namespace fuse

struct GemmHooks {
  static constexpr bool kHave = true;
  static bool norm_ok(int n) { return n == 512 || n == 1024 || n == 2048; }  // (fuse::rms_rows / aux_row: 256·NS)
  __device__ static void rows_rs(const bf16* x, int ldx, int n, int mv, float* red, float* rs) {
    if (n == 1024) fuse::rms_rows<4>(x, ldx, mv, red, rs);
    else if (n == 2048) fuse::rms_rows<8>(x, ldx, mv, red, rs);
    else fuse::rms_rows<2>(x, ldx, mv, red, rs);
  }
  __device__ static float norm(float x, float rs, float w) { return x * rs * w; }  // k_rms: x · rs · w
  // situ_bf16's expression (vLLM situ_and_mul), unchanged
  __device__ static float act(float g, float u) {
    const float gate = (0.5f * 4.0f) * tanhf(g * 0.25f) * (1.0f + tanhf(g * 0.5f));
    const float up = 25.0f * tanhf(u * (1.0f / 25.0f));
    return gate * up;
  }
  __device__ static void aux_rows(const GemmAux& x, int M, int r0, int step, int lane) {
    for (int r = r0; r < M; r += step) {
      if (x.n == 512) fuse::aux_row<2>(x, r, lane);
      else if (x.n == 1024) fuse::aux_row<4>(x, r, lane);
      else fuse::aux_row<8>(x, r, lane);
    }
  }
};

}  // namespace e55
