// ihc_lib.cuh — the hyper-connection library's iHC skeleton (contract, policy and math: ihc_lib.h): the base schedule
// (slice statistics on kSlices × ⌈T/tb⌉ one-warp CTAs, then one 384-thread CTA a token), P2410 onepass (persistent
// 4-CTA clusters, T ≥ 65) and the decode-size schedule dec (P2411 PDL, P2412 the post-all-reduce RMSNorm folded into
// the statistics). Header-only: an engine's kernels/ihc/ihc.cu includes it and dispatches. Every schedule gives the
// base's bits.
#pragma once
#include <algorithm>

#include "core/log.h"
#include "kernels/mhc/ihc_lib.h"

namespace PLUS_NS::ihclib {
namespace {



__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]));
    const uint32_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]));
    w[i] = lo | (hi << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float fold32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// R'_j = bf16(fmaf(post_j, y, R_j)), 8 elements a thread
__global__ void k_post(bf16* __restrict__ R, const bf16* __restrict__ y, const float* __restrict__ post, int T) {
  const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (i >= size_t(T) * kQ) return;
  const int t = int(i / kQ), q = int(i % kQ), j = q / kHidden, h = q % kHidden;
  float r[8], yy[8];
  unpack8(*reinterpret_cast<const uint4*>(R + i), r);
  unpack8(*reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h), yy);
  const float p = post[t * 4 + j];
#pragma unroll
  for (int v = 0; v < 8; v++) r[v] = fmaf(p, yy[v], r[v]);
  *reinterpret_cast<uint4*>(R + i) = pack8(r);
}

// Slice statistics: grid (48, ⌈T/tb⌉), one warp. ws[(s·T + t)·(NM+1) + n]: n < NM mixer partials, n = NM Σ F².
template <int NM, bool POST>
__global__ void __launch_bounds__(32) k_stats(const float* __restrict__ fn, bf16* __restrict__ R,
                                              const bf16* __restrict__ y, const float* __restrict__ post, int T,
                                              int tb, float* __restrict__ ws) {
  const int s = blockIdx.x, lane = threadIdx.x;
  const int q0 = s * kSliceQ + lane * 8, j = q0 / kHidden, h = q0 % kHidden;
  float w[NM][8];
#pragma unroll
  for (int m = 0; m < NM; m++) {
    const float4 a = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0);
    const float4 b = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0 + 4);
    w[m][0] = a.x, w[m][1] = a.y, w[m][2] = a.z, w[m][3] = a.w;
    w[m][4] = b.x, w[m][5] = b.y, w[m][6] = b.z, w[m][7] = b.w;
  }
  const int t0 = blockIdx.y * tb, t1 = min(T, t0 + tb);
  for (int t = t0; t < t1; t++) {
    bf16* rp = R + size_t(t) * kQ + q0;
    float f[8];
    unpack8(*reinterpret_cast<const uint4*>(rp), f);
    if constexpr (POST) {
      float yy[8];
      unpack8(*reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h), yy);
      const float p = post[t * 4 + j];
#pragma unroll
      for (int v = 0; v < 8; v++) f[v] = rbf(fmaf(p, yy[v], f[v]));
      *reinterpret_cast<uint4*>(rp) = pack8(f);
    }
    float acc[NM + 1];
#pragma unroll
    for (int n = 0; n <= NM; n++) acc[n] = 0.f;
#pragma unroll
    for (int v = 0; v < 8; v++) {
#pragma unroll
      for (int m = 0; m < NM; m++) acc[m] = fmaf(f[v], w[m][v], acc[m]);
      acc[NM] = fmaf(f[v], f[v], acc[NM]);
    }
#pragma unroll
    for (int n = 0; n <= NM; n++) acc[n] = fold32(acc[n]);
    if (lane == 0) {
#pragma unroll
      for (int n = 0; n <= NM; n++) ws[(size_t(s) * T + t) * (NM + 1) + n] = acc[n];
    }
  }
}

// Finish: one 384-thread CTA a token. Gates, the gated reduction (ROUND: head form), the norm.
template <int NM, bool ROUND>
__global__ void __launch_bounds__(384) k_finish(const float* __restrict__ ws, const float* __restrict__ sb,
                                                const bf16* __restrict__ normw, const bf16* __restrict__ R, int T,
                                                float* __restrict__ post_out, bf16* __restrict__ out) {
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float st[NM + 1], pre[4], red[12];
  if (tid <= NM) {
    float v = ws[size_t(t) * (NM + 1) + tid];
    for (int s = 1; s < kSlices; s++) v = __fadd_rn(v, ws[(size_t(s) * T + t) * (NM + 1) + tid]);
    st[tid] = v;
  }
  __syncthreads();
  if (tid < 4) {
    const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(st[NM], float(kQ)), kEps));
    pre[tid] = __fadd_rn(sigm(fmaf(__fmul_rn(st[tid], rstd), sb[NM], sb[tid])), 1e-6f);
    if constexpr (NM == 8)
      post_out[t * 4 + tid] =
          __fadd_rn(__fmul_rn(2.f, sigm(fmaf(__fmul_rn(st[4 + tid], rstd), sb[NM + 1], sb[4 + tid]))), 1e-6f);
  }
  __syncthreads();
  const int h = tid * 8;
  float a[8];
#pragma unroll
  for (int v = 0; v < 8; v++) a[v] = 0.f;
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    float r[8];
    unpack8(*reinterpret_cast<const uint4*>(R + size_t(t) * kQ + jj * kHidden + h), r);
    const float p = pre[jj];
#pragma unroll
    for (int v = 0; v < 8; v++) a[v] = ROUND ? __fadd_rn(a[v], __fmul_rn(p, r[v])) : fmaf(p, r[v], a[v]);
  }
  float sq = 0.f;
#pragma unroll
  for (int v = 0; v < 8; v++) {
    if constexpr (ROUND) a[v] = rbf(a[v]);
    sq = fmaf(a[v], a[v], sq);
  }
  sq = fold32(sq);
  if (lane == 0) red[warp] = sq;
  __syncthreads();
  float tot = red[0];
#pragma unroll
  for (int w = 1; w < 12; w++) tot = __fadd_rn(tot, red[w]);
  const float rn = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(kHidden)), kEps));
  float nw[8];
  unpack8(*reinterpret_cast<const uint4*>(normw + h), nw);
#pragma unroll
  for (int v = 0; v < 8; v++) a[v] = __fmul_rn(__fmul_rn(a[v], rn), nw[v]);
  *reinterpret_cast<uint4*>(out + size_t(t) * kHidden + h) = pack8(a);
}

int tokens_per_cta(int T) { return T <= 64 ? 1 : 8; }  // weights reuse only; no effect on any value

template <int NM, bool ROUND>
void run(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* out,
         cudaStream_t s) {
  if (T <= 0) return;
  const int tb = tokens_per_cta(T);
  const dim3 g1(kSlices, cdiv(T, tb));
  if (y) k_stats<NM, true><<<g1, 32, 0, s>>>(w.fn, R, y, post_in, T, tb, ws);
  else k_stats<NM, false><<<g1, 32, 0, s>>>(w.fn, R, nullptr, nullptr, T, tb, ws);
  k_finish<NM, ROUND><<<T, 384, 0, s>>>(ws, w.sb, w.normw, R, T, post_out, out);
  CUDA_CHECK(cudaGetLastError());
}


// onepass — P2410 ihc_onepass: a boundary (post step + pre
// statistics + gated reduction + norm) at T ≥ 65 as one launch of persistent 4-CTA clusters instead of k_stats +
// k_finish. Each CTA keeps the fn weights of its 48/C slices in registers for the whole call (read once per cluster,
// not once per 8 tokens; C = 48 / slices a CTA); per group of 8 tokens: phase 1 (every CTA: its slices of each token — the post step, R'
// stored, the slice partials stored) → one cluster barrier (release / acquire: the partials and R' through L2) →
// phase 2 (CTA c finishes tokens c, c + C, … of the group: k_finish's code, R' read back from L2 instead of DRAM).
// Every value is computed by exactly the base's operations in the base's order (the slice chains, the warp folds,
// stat = P_0 + P_1 + … + P_47, the per-row reduction of 384 threads) → the same bits; only the partials' workspace
// layout differs (token-major [t][48][nm + 1], same size).
namespace onepass {

constexpr int kG = 8;        // tokens a group (one cluster barrier)
constexpr int kMinT = 65;    // used from T = 65 (measured at T = 1 / 6 with 8-CTA clusters: 4.8 → 5.2 / 5.2 → 7.9 µs)

__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }

// grid (C, clusters), cluster (C, 1, 1); CTA c of a cluster owns slices s = c·NS + w (warp w < NS)
template <int C, int NM, bool POST, bool ROUND>
__global__ void __launch_bounds__(384, 1) k_one(const float* __restrict__ fn, const float* __restrict__ sb,
                                                const bf16* __restrict__ normw, bf16* R, const bf16* __restrict__ y,
                                                const float* post_in, int T, float* ws, float* post_out,
                                                bf16* __restrict__ out) {
  constexpr int NS = kSlices / C;
  const int c = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ng = cdiv(T, kG);
  const bool act = warp < NS;
  const int s = c * NS + warp;
  const int q0 = s * kSliceQ + lane * 8, j = q0 / kHidden, h1 = q0 % kHidden;
  float w[NM][8];
  if (act) {
#pragma unroll
    for (int m = 0; m < NM; m++) {
      const float4 a = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0);
      const float4 b = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0 + 4);
      w[m][0] = a.x, w[m][1] = a.y, w[m][2] = a.z, w[m][3] = a.w;
      w[m][4] = b.x, w[m][5] = b.y, w[m][6] = b.z, w[m][7] = b.w;
    }
  }
  __shared__ float st[NM + 1], pre[4], red[12];
  for (int g = blockIdx.y; g < ng; g += gridDim.y) {
    const int t0 = g * kG, nt = min(kG, T - t0);
    // ---- phase 1: this CTA's slices of the group's tokens (k_stats' operations) ----
    if (act) {
#pragma unroll
      for (int u0 = 0; u0 < kG; u0 += 4) {
        uint4 rv[4], yv[4];
        float pv[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int t = t0 + u0 + u;
          if (u0 + u < nt) {
            rv[u] = *reinterpret_cast<const uint4*>(R + size_t(t) * kQ + q0);
            if constexpr (POST) {
              yv[u] = *reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h1);
              pv[u] = post_in[t * 4 + j];
            }
          }
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
          if (u0 + u >= nt) break;
          const int t = t0 + u0 + u;
          float f[8];
          unpack8(rv[u], f);
          if constexpr (POST) {
            float yy[8];
            unpack8(yv[u], yy);
#pragma unroll
            for (int v = 0; v < 8; v++) f[v] = rbf(fmaf(pv[u], yy[v], f[v]));
            *reinterpret_cast<uint4*>(R + size_t(t) * kQ + q0) = pack8(f);
          }
          float acc[NM + 1];
#pragma unroll
          for (int n = 0; n <= NM; n++) acc[n] = 0.f;
#pragma unroll
          for (int v = 0; v < 8; v++) {
#pragma unroll
            for (int m = 0; m < NM; m++) acc[m] = fmaf(f[v], w[m][v], acc[m]);
            acc[NM] = fmaf(f[v], f[v], acc[NM]);
          }
#pragma unroll
          for (int n = 0; n <= NM; n++) acc[n] = fold32(acc[n]);
          if (lane == 0) {
#pragma unroll
            for (int n = 0; n <= NM; n++) ws[(size_t(t) * kSlices + s) * (NM + 1) + n] = acc[n];
          }
        }
      }
    }
    cl_arrive();
    cl_wait();
    // ---- phase 2: tokens c, c + C, … of the group (k_finish's operations) ----
    for (int u = c; u < nt; u += C) {
      const int t = t0 + u;
      const float* wt = ws + size_t(t) * kSlices * (NM + 1);
      if (tid <= NM) {
        float pv[kSlices];
#pragma unroll
        for (int q = 0; q < kSlices; q++) pv[q] = __ldcg(wt + q * (NM + 1) + tid);
        float v = pv[0];
#pragma unroll
        for (int q = 1; q < kSlices; q++) v = __fadd_rn(v, pv[q]);
        st[tid] = v;
      }
      __syncthreads();
      if (tid < 4) {
        const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(st[NM], float(kQ)), kEps));
        pre[tid] = __fadd_rn(sigm(fmaf(__fmul_rn(st[tid], rstd), sb[NM], sb[tid])), 1e-6f);
        if constexpr (NM == 8)
          post_out[t * 4 + tid] =
              __fadd_rn(__fmul_rn(2.f, sigm(fmaf(__fmul_rn(st[4 + tid], rstd), sb[NM + 1], sb[4 + tid]))), 1e-6f);
      }
      __syncthreads();
      const int h = tid * 8;
      float a[8];
#pragma unroll
      for (int v = 0; v < 8; v++) a[v] = 0.f;
      uint4 rr[4];
#pragma unroll
      for (int jj = 0; jj < 4; jj++) rr[jj] = __ldcg(reinterpret_cast<const uint4*>(R + size_t(t) * kQ + jj * kHidden + h));
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        float r[8];
        unpack8(rr[jj], r);
        const float p = pre[jj];
#pragma unroll
        for (int v = 0; v < 8; v++) a[v] = ROUND ? __fadd_rn(a[v], __fmul_rn(p, r[v])) : fmaf(p, r[v], a[v]);
      }
      float sq = 0.f;
#pragma unroll
      for (int v = 0; v < 8; v++) {
        if constexpr (ROUND) a[v] = rbf(a[v]);
        sq = fmaf(a[v], a[v], sq);
      }
      sq = fold32(sq);
      if (lane == 0) red[warp] = sq;
      __syncthreads();
      float tot = red[0];
#pragma unroll
      for (int ww = 1; ww < 12; ww++) tot = __fadd_rn(tot, red[ww]);
      const float rn = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(kHidden)), kEps));
      float nw[8];
      unpack8(*reinterpret_cast<const uint4*>(normw + h), nw);
#pragma unroll
      for (int v = 0; v < 8; v++) a[v] = __fmul_rn(__fmul_rn(a[v], rn), nw[v]);
      *reinterpret_cast<uint4*>(out + size_t(t) * kHidden + h) = pack8(a);
      __syncthreads();  // st / pre / red reused by the next token
    }
  }
}

template <int C, int NM, bool POST, bool ROUND>
void launch(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* out,
            cudaStream_t s) {
  static int fit = 0;  // co-resident clusters (persistent grid)
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cudaLaunchConfig_t cfg{dim3(C, 1), dim3(384), 0, s, at, 1};
  if (!fit) {
    CUDA_CHECK(cudaOccupancyMaxActiveClusters(&fit, k_one<C, NM, POST, ROUND>, &cfg));
    if (fit < 1) qlog::fail("ihc", "P2410: no %d-CTA cluster fits", C);
  }
  cfg.gridDim = dim3(C, std::min(fit, cdiv(T, kG)));
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_one<C, NM, POST, ROUND>, (const float*)w.fn, (const float*)w.sb,
                                (const bf16*)w.normw, R, y, post_in, T, ws, post_out, out));
}

template <int NM, bool ROUND>
void run(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* out,
         cudaStream_t s) {
  if (y) launch<4, NM, true, ROUND>(w, R, y, post_in, T, ws, post_out, out, s);
  else launch<4, NM, false, ROUND>(w, R, nullptr, nullptr, T, ws, post_out, out, s);
}

}  // namespace onepass

// dec — the decode-size iHC boundary (T ≤ kMaxT).
// P2411 ihc_pdl: k_stats / k_finish / k_post as programmatic dependents: each lets the next launch start at entry
//   (griddepcontrol.launch_dependents), loads its constant weights (fn slice, sb, the norm weights), then waits
//   (griddepcontrol.wait) before it reads its predecessor's outputs — so the statistics' fn loads run under the
//   all-reduce's network wait and the finish is resident when the statistics end. The base's code otherwise.
// P2412 ihc_norm (with P2411): the post-all-reduce RMSNorm folded into the statistics kernel (ihc_pre_norm): every
//   slice CTA recomputes its token's row norm of z in k_rmsnorm's order (384 threads' chains, the warp folds, the 12
//   warp sums in order — emulated by one warp's 12 passes), y = bf16((z · rn) · w) for its own 8 h; the stream-0
//   slices store y (the sublayer output buffer as rmsnorm wrote it). One launch fewer a boundary.
// Every value is the base's operations in the base's order: the same bits (test_ihc).
namespace dec {

constexpr int kMaxT = 64;

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }

// grid (48, T), one warp, one token a CTA. NORM: y = RMSNorm_zw(z) (z: the raw all-reduce output), stored by the
// stream-0 slices into yout; else y read from memory (POST).
template <int NM, bool POST, bool NORM>
__global__ void __launch_bounds__(32) k_stats(const float* __restrict__ fn, bf16* __restrict__ R,
                                              const bf16* __restrict__ y, const float* __restrict__ post,
                                              const bf16* __restrict__ zw, bf16* __restrict__ yout, int T,
                                              float* __restrict__ ws) {
  pdl_launch();
  const int s = blockIdx.x, lane = threadIdx.x, t = blockIdx.y;
  const int q0 = s * kSliceQ + lane * 8, j = q0 / kHidden, h = q0 % kHidden;
  float w[NM][8];
#pragma unroll
  for (int m = 0; m < NM; m++) {
    const float4 a = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0);
    const float4 b = *reinterpret_cast<const float4*>(fn + size_t(m) * kQ + q0 + 4);
    w[m][0] = a.x, w[m][1] = a.y, w[m][2] = a.z, w[m][3] = a.w;
    w[m][4] = b.x, w[m][5] = b.y, w[m][6] = b.z, w[m][7] = b.w;
  }
  float g[8];
  if constexpr (NORM) unpack8(*reinterpret_cast<const uint4*>(zw + h), g);
  pdl_wait();
  bf16* rp = R + size_t(t) * kQ + q0;
  float f[8];
  unpack8(*reinterpret_cast<const uint4*>(rp), f);
  if constexpr (POST) {
    float yy[8];
    if constexpr (NORM) {
      // k_rmsnorm (384 threads, thread i owns 8i..8i+7): pass w = warp w's chains and fold; tot = w0 + … + w11
      const bf16* zr = y + size_t(t) * kHidden;
      uint4 zu[12];
#pragma unroll
      for (int k = 0; k < 12; k++) zu[k] = *reinterpret_cast<const uint4*>(zr + (k * 32 + lane) * 8);
      float tot = 0.f;
      const int mine = h / 256;  // the pass that holds this lane's own 8 h
#pragma unroll
      for (int k = 0; k < 12; k++) {
        float x[8];
        unpack8(zu[k], x);
        float sq = 0.f;
#pragma unroll
        for (int v = 0; v < 8; v++) sq = fmaf(x[v], x[v], sq);
        sq = fold32(sq);
        tot = k == 0 ? sq : __fadd_rn(tot, sq);
        if (k == mine) {
#pragma unroll
          for (int v = 0; v < 8; v++) yy[v] = x[v];
        }
      }
      const float r = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(kHidden)), kEps));
#pragma unroll
      for (int v = 0; v < 8; v++) yy[v] = rbf(__fmul_rn(__fmul_rn(yy[v], r), g[v]));
      if (j == 0) *reinterpret_cast<uint4*>(yout + size_t(t) * kHidden + h) = pack8(yy);
    } else {
      unpack8(*reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h), yy);
    }
    const float p = post[t * 4 + j];
#pragma unroll
    for (int v = 0; v < 8; v++) f[v] = rbf(fmaf(p, yy[v], f[v]));
    *reinterpret_cast<uint4*>(rp) = pack8(f);
  }
  float acc[NM + 1];
#pragma unroll
  for (int n = 0; n <= NM; n++) acc[n] = 0.f;
#pragma unroll
  for (int v = 0; v < 8; v++) {
#pragma unroll
    for (int m = 0; m < NM; m++) acc[m] = fmaf(f[v], w[m][v], acc[m]);
    acc[NM] = fmaf(f[v], f[v], acc[NM]);
  }
#pragma unroll
  for (int n = 0; n <= NM; n++) acc[n] = fold32(acc[n]);
  if (lane == 0) {
#pragma unroll
    for (int n = 0; n <= NM; n++) ws[(size_t(s) * T + t) * (NM + 1) + n] = acc[n];
  }
}

// the base k_finish with the PDL prologue (sb, the norm weights before the wait)
template <int NM, bool ROUND>
__global__ void __launch_bounds__(384) k_finish(const float* __restrict__ ws, const float* __restrict__ sb,
                                                const bf16* __restrict__ normw, const bf16* __restrict__ R, int T,
                                                float* __restrict__ post_out, bf16* __restrict__ out) {
  pdl_launch();
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float st[NM + 1], pre[4], red[12];
  const int h = tid * 8;
  float nw[8];
  unpack8(*reinterpret_cast<const uint4*>(normw + h), nw);
  float sbb = 0.f, sbs0 = 0.f, sbp = 0.f, sbs1 = 0.f;
  if (tid < 4) {
    sbb = sb[tid], sbs0 = sb[NM];
    if constexpr (NM == 8) sbp = sb[4 + tid], sbs1 = sb[NM + 1];
  }
  pdl_wait();
  if (tid <= NM) {
    float v = ws[size_t(t) * (NM + 1) + tid];
    for (int s = 1; s < kSlices; s++) v = __fadd_rn(v, ws[(size_t(s) * T + t) * (NM + 1) + tid]);
    st[tid] = v;
  }
  __syncthreads();
  if (tid < 4) {
    const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(st[NM], float(kQ)), kEps));
    pre[tid] = __fadd_rn(sigm(fmaf(__fmul_rn(st[tid], rstd), sbs0, sbb)), 1e-6f);
    if constexpr (NM == 8)
      post_out[t * 4 + tid] = __fadd_rn(__fmul_rn(2.f, sigm(fmaf(__fmul_rn(st[4 + tid], rstd), sbs1, sbp))), 1e-6f);
  }
  __syncthreads();
  float a[8];
#pragma unroll
  for (int v = 0; v < 8; v++) a[v] = 0.f;
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    float r[8];
    unpack8(*reinterpret_cast<const uint4*>(R + size_t(t) * kQ + jj * kHidden + h), r);
    const float p = pre[jj];
#pragma unroll
    for (int v = 0; v < 8; v++) a[v] = ROUND ? __fadd_rn(a[v], __fmul_rn(p, r[v])) : fmaf(p, r[v], a[v]);
  }
  float sq = 0.f;
#pragma unroll
  for (int v = 0; v < 8; v++) {
    if constexpr (ROUND) a[v] = rbf(a[v]);
    sq = fmaf(a[v], a[v], sq);
  }
  sq = fold32(sq);
  if (lane == 0) red[warp] = sq;
  __syncthreads();
  float tot = red[0];
#pragma unroll
  for (int w = 1; w < 12; w++) tot = __fadd_rn(tot, red[w]);
  const float rn = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(kHidden)), kEps));
#pragma unroll
  for (int v = 0; v < 8; v++) a[v] = __fmul_rn(__fmul_rn(a[v], rn), nw[v]);
  *reinterpret_cast<uint4*>(out + size_t(t) * kHidden + h) = pack8(a);
}

// the base k_post with the PDL entry
__global__ void k_post(bf16* __restrict__ R, const bf16* __restrict__ y, const float* __restrict__ post, int T) {
  pdl_launch();
  pdl_wait();
  const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (i >= size_t(T) * kQ) return;
  const int t = int(i / kQ), q = int(i % kQ), j = q / kHidden, h = q % kHidden;
  float r[8], yy[8];
  unpack8(*reinterpret_cast<const uint4*>(R + i), r);
  unpack8(*reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h), yy);
  const float p = post[t * 4 + j];
#pragma unroll
  for (int v = 0; v < 8; v++) r[v] = fmaf(p, yy[v], r[v]);
  *reinterpret_cast<uint4*>(R + i) = pack8(r);
}

template <typename... P, typename... A>
void launch(void (*k)(P...), dim3 grid, int threads, cudaStream_t s, A... args) {
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{grid, dim3(threads), 0, s, at, 1};
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<P>(args)...));
}

// y: the sublayer output (POST), or with zw the raw all-reduce output z (NORM: y = RMSNorm_zw(z) → yout)
template <int NM, bool ROUND>
void run(const IhcW& w, bf16* R, const bf16* y, const bf16* zw, bf16* yout, const float* post_in, int T, float* ws,
         float* post_out, bf16* out, cudaStream_t s) {
  if (T <= 0) return;
  const dim3 g1(kSlices, T);
  if (y && zw) launch(k_stats<NM, true, true>, g1, 32, s, w.fn, R, y, post_in, zw, yout, T, ws);
  else if (y) launch(k_stats<NM, true, false>, g1, 32, s, w.fn, R, y, post_in, nullptr, nullptr, T, ws);
  else launch(k_stats<NM, false, false>, g1, 32, s, w.fn, R, nullptr, nullptr, nullptr, nullptr, T, ws);
  launch(k_finish<NM, ROUND>, dim3(T), 384, s, ws, w.sb, w.normw, R, T, post_out, out);
}

inline void post(bf16* R, const bf16* y, const float* p, int T, cudaStream_t s) {
  const size_t n8 = size_t(T) * kQ / 8;
  launch(k_post, dim3(unsigned((n8 + 255) / 256)), 256, s, R, y, p, T);
}

}  // namespace dec

}  // namespace
}  // namespace PLUS_NS::ihclib
