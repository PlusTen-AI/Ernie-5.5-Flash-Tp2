// hc_lib.cuh — the hyper-connection library's HC skeleton (gated hyper-connections; policy: hc_lib.h). Header-only:
// an engine's kernels include it and call the entries at the end (upload, combine_mix, combine, expand, pack_*).
//
// HC module = 4 kernels chained by programmatic dependent launch (each prefetches its weights before the wait):
//   K1 combine   grid (4 streams, M)      X ← bf16(X + bo·w_s) in place, rrms[m,s] = rsqrt(mean(X_s²) + eps)
//   K2 down      40 CTAs × 7 warps        partial[kc] = xn[:, 256-col chunk kc] · Wdᵀ   (324 rows: 320 lora + 4 inject)
//   K2b reduce   one thread per output    z = Σ_kc partial (kc ascending) → lora = bf16(silu(bf16(z)/4)), inj = bf16(z)
//   K3 up+mix    640 warps (160 CTAs)     G = bf16(lora · Wupᵀ) for a 16-row tile (4 hidden × 4 streams),
//                                         u = bf16(¼ Σ_s σ(G_s)·xn_s)
// xn = bf16(y + y·g), y = X'·rrms (grouped Gemma RMSNorm) is rebuilt identically in K2 and K3 (never stored).
// GEMMs: mma.sync m16n8k16 bf16 → fp32, weight rows on the MMA M side (pre-packed fragments, one 16 B load per lane),
// activation rows on the N side. A value's arithmetic is fixed by the shapes (k-steps ascending, 40 fixed K-chunks
// summed in order) and MMA columns are independent → deterministic and batch-invariant (never depends on M).
// Schedules: decode passes of 64 rows (K1 → K2 → K2b → K3, PDL chained; P2415 pack12: K2 / K3 on the lossless 12-bit
// copy), large M (K1 → pre::k_down → pre::k_up; P2414 fused: p3, K1 + K2 in one persistent cluster kernel, then K3)
// — the same per-row values every way.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "core/log.h"
#include "kernels/mhc/hc_lib.h"

namespace PLUS_NS::hclib {
namespace {

constexpr int H = kHidden, D = kStreams * kHidden;  // 2560, 10240
constexpr int kChunkM = 64;                          // rows per pass: ≤ 8 n8 tiles
constexpr int kDnKs = D / 16, kDnChunks = 40, kDnStep = kDnKs / kDnChunks, kDnWarps = 7;  // 640 k-steps, 16 per CTA
constexpr int kUpKs = kHcRank / 16, kUpTiles = D / 16, kUpWarps = 4;  // 20 k-steps, 640 tiles, 4 per CTA
constexpr int kXsW = 132, kLsW = 164;  // smem row pitch in 32-bit words (≡ 4 mod 32 → conflict-free B fragments)
// from this M on the prefill kernels are faster than 64-row passes of the decode kernels (GB10: 365 vs 470 µs at
// M = 384, 330 vs 272 µs at 256 — the large-M down kernel walks all of K in one CTA). Both give the same bits.
constexpr int kHcBigRows = 384;

struct Ws {
  float* rrms = nullptr;  // [kHcMaxRows, 4]
  float* part = nullptr;  // [40, 324, 64] (decode path)
  bf16* lora = nullptr;   // [kHcMaxRows, 320]
} g_ws;  // shared by all modules: calls are stream-ordered (one stream)

// ---- device helpers ----------------------------------------------------------------------------------------------
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

__device__ __forceinline__ void mma(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }  // round to bf16
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ void unpack8(const uint4& v, float (&f)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  return make_uint4(pack2(f[0], f[1]), pack2(f[2], f[3]), pack2(f[4], f[5]), pack2(f[6], f[7]));
}
__device__ __forceinline__ void load8f(const float* p, float (&f)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
}

// Sum over the block (NW warps), fixed order: xor tree in each warp, then warps 0..NW-1. Every thread gets the sum.
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = 0.f;
#pragma unroll
  for (int i = 0; i < NW; i++) r += red[i];
  __syncthreads();
  return r;
}

// xn = bf16(y + y·g), y = x·rrms — identical in K2 and K3 (explicit roundings, no contraction).
__device__ __forceinline__ float hc_norm1(float x, float r, float g) {
  const float y = __fmul_rn(x, r);
  return bfr(__fmaf_rn(y, g, y));
}

// ---- K1: combine + per-stream rrms ---------------------------------------------------------------------------
// X'_s = bf16(X_s + bo · w_s), w_s = 2σ(inj_s/4) (inj == nullptr → 1). bo == nullptr: no combine (stats only).
__global__ void __launch_bounds__(320) k_combine(bf16* X, const bf16* bo, const bf16* inj, float* rrms) {
  __shared__ float red[10];
  pdl_launch();
  pdl_wait();  // P2416: launched early behind the all-reduce that produced bo (no-op without PDL)
  const int s = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
  uint4* xp = reinterpret_cast<uint4*>(X + size_t(m) * D + s * H) + t;
  float x[8];
  unpack8(*xp, x);
  if (bo) {
    const float w = inj ? 2.f * sigm(b2f(inj[m * kStreams + s]) * 0.25f) : 1.f;
    float b[8];
    unpack8(reinterpret_cast<const uint4*>(bo + size_t(m) * H)[t], b);
#pragma unroll
    for (int e = 0; e < 8; e++) x[e] = bfr(__fmaf_rn(b[e], w, x[e]));
    *xp = pack8(x);
  }
  if (!rrms) return;
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = __fmaf_rn(x[e], x[e], ss);
  ss = block_sum<10>(ss, red);
  if (t == 0) rrms[m * kStreams + s] = rsqrtf(ss / float(H) + kEps);
}

// ---- K2: down projection, split-K partials -------------------------------------------------------------------
// Warp w owns row tiles w, w+7, w+14 (tile 20 = the 4 inject rows, compact fragments: lanes 0..15, rows g < 4).
template <bool INJ>
__device__ __forceinline__ void dn_load(uint4 (&a)[3], const uint4* Wd, const uint2* Wi, int w, int lane, int ks) {
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int rt = w + kDnWarps * i;
    if (rt < 20) {
      a[i] = __ldcs(Wd + (size_t(rt) * kDnKs + ks) * 32 + lane);
    } else if (INJ && lane < 16) {
      const uint2 v = __ldcs(Wi + ks * 16 + lane);
      a[i] = make_uint4(v.x, 0u, v.y, 0u);
    } else {
      a[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

template <int NT, bool INJ>
__global__ void __launch_bounds__(kDnWarps * 32) k_down(const uint4* __restrict__ Wd, const uint2* __restrict__ Wi,
                                                         const bf16* X, const float* rrms, const float* g, float* part,
                                                         int M) {
  extern __shared__ __align__(16) uint32_t xs[];  // xn chunk [NT·8][256 (+8)] bf16
  constexpr int N = INJ ? kHcDown : kHcRank, RT = INJ ? 21 : 20, PF = 4;
  const int kc = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
  const int ks0 = kc * kDnStep;
  uint4 a[PF][3];
#pragma unroll
  for (int p = 0; p < PF; p++) dn_load<INJ>(a[p], Wd, Wi, w, lane, ks0 + p);
  pdl_launch();
  pdl_wait();
  {  // xn for columns [256·kc, +256) (one stream) of all rows; rows ≥ M are zero. Loads first, then math.
    constexpr int RW = kDnWarps, IT = (NT * 8 + RW - 1) / RW;  // rows m = w + 7q
    const int s = kc / (H / 256), k0 = kc * 256, v = lane;
    float gw[8];
    load8f(g + k0 + 8 * v, gw);
    uint4 xv[IT];
    float rr[IT];
#pragma unroll
    for (int q = 0; q < IT; q++) {
      const int m = w + RW * q;
      xv[q] = make_uint4(0u, 0u, 0u, 0u), rr[q] = 0.f;
      if (m < M) xv[q] = *reinterpret_cast<const uint4*>(X + size_t(m) * D + k0 + 8 * v), rr[q] = rrms[m * kStreams + s];
    }
#pragma unroll
    for (int q = 0; q < IT; q++) {
      const int m = w + RW * q;
      if (m >= NT * 8) continue;
      uint4 o = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) {
        float x[8];
        unpack8(xv[q], x);
#pragma unroll
        for (int e = 0; e < 8; e++) x[e] = hc_norm1(x[e], rr[q], gw[e]);
        o = pack8(x);
      }
      *reinterpret_cast<uint4*>(xs + m * kXsW + 4 * v) = o;
    }
  }
  __syncthreads();
  float c[3][NT][4] = {};
#pragma unroll
  for (int j = 0; j < kDnStep; j++) {
    uint4 cur[3] = {a[j % PF][0], a[j % PF][1], a[j % PF][2]};
    if (j + PF < kDnStep) dn_load<INJ>(a[j % PF], Wd, Wi, w, lane, ks0 + j + PF);
    uint32_t b[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      b[nt][0] = xs[(nt * 8 + gq) * kXsW + j * 8 + tq];
      b[nt][1] = xs[(nt * 8 + gq) * kXsW + j * 8 + tq + 4];
    }
#pragma unroll
    for (int i = 0; i < 3; i++)
      if (w + kDnWarps * i < RT)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) mma(c[i][nt], cur[i], b[nt][0], b[nt][1]);
  }
  float* pk = part + size_t(kc) * N * M;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int rt = w + kDnWarps * i;
    if (rt >= RT) continue;
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int n = rt * 16 + gq + 8 * h;
        if (n >= N) continue;
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int m = nt * 8 + 2 * tq + e;
          if (m < M) pk[size_t(n) * M + m] = c[i][nt][2 * h + e];
        }
      }
  }
}

// ---- K2b: fixed-order split-K sum + SiLU epilogue (reference: bf16 GEMM output → silu(x/4) → bf16) ------------
__global__ void __launch_bounds__(256) k_down_reduce(const float* part, bf16* lora, bf16* inj, int M, int N) {
  pdl_launch();
  pdl_wait();
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= N * M) return;
  const int n = idx / M, m = idx - n * M;
  float z = 0.f;
#pragma unroll
  for (int kc = 0; kc < kDnChunks; kc++) z += part[size_t(kc) * N * M + idx];
  const float zb = bfr(z);
  if (n < kHcRank) {
    const float x = zb * 0.25f;
    lora[m * kHcRank + n] = __float2bfloat16_rn(x * sigm(x));
  } else if (inj) {
    inj[m * kStreams + n - kHcRank] = __float2bfloat16_rn(zb);
  }
}

// ---- K3: up projection + sigmoid gate + mean over streams ----------------------------------------------------
// Tile j rows r = 4s + hh ↔ Wup row s·2560 + 4j + hh. Lane (g, t), e = g>>2: rows g, g+8 = streams e, 2+e of hidden
// h = 4j + (g&3); lane ^ 16 holds the other two streams. Lane e outputs column 2t+e (row m = 8nt + 2t + e).
template <int NT, int WU = kUpWarps>
__global__ void __launch_bounds__(WU * 32) k_up(const uint4* __restrict__ Wu, const bf16* lora, const bf16* X,
                                               const float* rrms, const float* g, bf16* u, int M) {
  extern __shared__ __align__(16) uint32_t ls[];  // lora rows of one pass [NG·8][320 (+8)] bf16
  constexpr int NG = NT < 4 ? NT : 4;             // n8 tiles per pass
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
  const int j = blockIdx.x * WU + w, e = gq >> 2, h = 4 * j + (gq & 3);
  uint4 a[kUpKs];
#pragma unroll
  for (int ks = 0; ks < kUpKs; ks++) a[ks] = __ldcs(Wu + (size_t(j) * kUpKs + ks) * 32 + lane);
  pdl_wait();
  float gw[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; s++) gw[s] = g[s * H + h];
#pragma unroll
  for (int p0 = 0; p0 < NT; p0 += NG) {
    float xn[NG][kStreams];  // this lane's xn (rows 8(p0+nt) + 2t + e, hidden h), loaded before the MMAs
#pragma unroll
    for (int nt = 0; nt < NG; nt++) {
      const int m = (p0 + nt) * 8 + 2 * tq + e;
#pragma unroll
      for (int s = 0; s < kStreams; s++)
        xn[nt][s] = m < M ? hc_norm1(b2f(X[size_t(m) * D + s * H + h]), rrms[m * kStreams + s], gw[s]) : 0.f;
    }
    if (p0) __syncthreads();
    for (int i = threadIdx.x; i < NG * 8 * 40; i += WU * 32) {
      const int r = i / 40, v = i - r * 40, m = p0 * 8 + r;
      uint4 o = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) o = *reinterpret_cast<const uint4*>(lora + m * kHcRank + 8 * v);
      *reinterpret_cast<uint4*>(ls + r * kLsW + 4 * v) = o;
    }
    __syncthreads();
    float c[NG][4] = {};
#pragma unroll
    for (int ks = 0; ks < kUpKs; ks++)
#pragma unroll
      for (int nt = 0; nt < NG; nt++)
        if (p0 + nt < NT)
          mma(c[nt], a[ks], ls[(nt * 8 + gq) * kLsW + ks * 8 + tq], ls[(nt * 8 + gq) * kLsW + ks * 8 + tq + 4]);
#pragma unroll
    for (int nt = 0; nt < NG; nt++) {
      // e=0 needs streams 1,3 of column 2t from the partner (its c0, c2); e=1 needs streams 0,2 of column 2t+1 (c1, c3)
      const float pa = __shfl_xor_sync(~0u, e ? c[nt][0] : c[nt][1], 16);
      const float pb = __shfl_xor_sync(~0u, e ? c[nt][2] : c[nt][3], 16);
      const float G[4] = {e ? pa : c[nt][0], e ? c[nt][1] : pa, e ? pb : c[nt][2], e ? c[nt][3] : pb};
      const int m = (p0 + nt) * 8 + 2 * tq + e;
      if (m >= M) continue;
      float acc = 0.f;
#pragma unroll
      for (int s = 0; s < kStreams; s++) acc = __fmaf_rn(sigm(bfr(G[s])), xn[nt][s], acc);
      u[size_t(m) * H + h] = __float2bfloat16_rn(acc * 0.25f);
    }
  }
}

// ---- small elementwise kernels --------------------------------------------------------------------------------
__global__ void __launch_bounds__(320) k_expand(const bf16* x0, bf16* X) {
  const int m = blockIdx.x, t = threadIdx.x;
  const uint4 v = reinterpret_cast<const uint4*>(x0 + size_t(m) * H)[t];
#pragma unroll
  for (int s = 0; s < kStreams; s++) reinterpret_cast<uint4*>(X + size_t(m) * D + s * H)[t] = v;
}

// ---- pre: large-M (prefill, M ≥ kHcBigRows) kernels ----
// Bitwise contract: every value equals the decode kernels' (K2+K2b, K3, k_gemv, k_ple_conv) for the same row — the
// same MMA instructions with identical fragments (weights on the MMA M side, activation rows on the N side) chained in
// the same order, the same split fold and the same epilogue arithmetic. Only the work split differs.
namespace pre {

__device__ __forceinline__ void cpz(void* dst, const void* src, bool valid) {  // 16 B, L2 only, zero-fill if !valid
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// four 8×8 b16 matrices; lane i addresses row i%8 of matrix i/8
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// ---- K2 down (large M) -----------------------------------------------------------------------------------------
// K2 + K2b of one row: z = 0; z += P_kc for kc = 0..39, P_kc = MMA chain over the 16 k16 steps of 256-col chunk kc
// from 0; lora = bf16(silu(bf16(z)/4)), inj = bf16(z). Here a CTA owns 128 weight rows (group grp of 3: tiles
// 8grp..8grp+7; tile 20 = the 4 inject rows, compact fragments; tiles ≥ 21 idle) × BM = 32·WM rows and keeps z in
// registers across K. Warp (wn, wm): tiles 2wn, 2wn+1 × rows 32wm..+31 (4 n8). Stages of 32 columns (2 k16 steps):
// weights [8 tiles][2][512 B], X [BM rows][80 B] and g [32] fp32 by cp.async; after the barrier that opens stage c
// every thread normalises the X piece of stage c+1 it copied (xn = bf16(y + y·g), rrms of its row in registers), and
// the next barrier publishes it. The three groups of a row tile are adjacent CTAs (X comes from DRAM once).
constexpr int kDbSt = 5, kDbXp = 80, kDbW = 8 * 2 * 512;  // stages, X row pitch (B), weight bytes per stage
template <int WM> constexpr int down_smem() { return kDbSt * (kDbW + 32 * WM * kDbXp + 128); }

template <int WM, int NJ, bool INJ>  // NJ = n8 tiles (8 rows) per warp; 4 (16 warps at WM 4) beat 8 on GB10
__global__ void __launch_bounds__(512 * WM / NJ, 1) k_down(const uint4* __restrict__ Wd, const uint2* __restrict__ Wi,
                                                          const bf16* X, const float* rrms, const float* g, bf16* lora,
                                                          bf16* inj, int M) {
  extern __shared__ __align__(128) uint8_t sm[];
  constexpr int BM = 32 * WM, NTH = 512 * WM / NJ, PPT = NJ / 4, GOFF = kDbW + BM * kDbXp, STAGE = GOFF + 128;
  constexpr int NST = D / 32, N = INJ ? kHcDown : kHcRank;
  static_assert(BM * 4 == NTH * PPT, "X pieces per thread");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, tq = lane & 3;
  const int wn = warp & 3, wm = warp >> 2, grp = blockIdx.x % 3, m0 = (blockIdx.x / 3) * BM;
  const int T0 = grp * 8 + 2 * wn;                                // this warp's tiles T0, T0 + 1
  const bool act0 = T0 < 20 || (INJ && T0 == 20), act1 = T0 + 1 < 20;  // tile 21+ does not exist

  auto load = [&](int c, int buf) {  // stage c: columns [32c, +32)
    uint8_t* st = sm + buf * STAGE;
    for (int p = tid; p < kDbW / 16; p += NTH) {  // tile i = p/64: 2 k16 blocks = 1024 contiguous bytes
      const int T = grp * 8 + p / 64, q = p % 64;
      if (T < 20) cpz(st + p * 16, reinterpret_cast<const uint8_t*>(Wd) + (size_t(T) * kDnKs + 2 * c) * 512 + q * 16, true);
      else if (INJ && T == 20 && (q & 31) < 8)  // compact inject: 128 B per k16 step → first 128 B of its 512-B slot
        cpz(st + p * 16, reinterpret_cast<const uint8_t*>(Wi) + (2 * c + q / 32) * 128 + (q & 31) * 16, true);
    }
#pragma unroll
    for (int i = 0; i < PPT; i++) {  // X pieces p = tid + i·NTH (row p/4, 16-B column p%4)
      const int p = tid + i * NTH, r = p >> 2, q = p & 3, m = m0 + r;
      cpz(st + kDbW + r * kDbXp + q * 16, X + size_t(min(m, M - 1)) * D + c * 32 + q * 8, m < M);
    }
    if (tid < 8) cpz(st + GOFF + tid * 16, g + c * 32 + tid * 4, true);
  };
  float rr4[PPT][kStreams];  // rrms of the rows of this thread's X pieces
#pragma unroll
  for (int i = 0; i < PPT; i++) {
    const int m = m0 + ((tid + i * NTH) >> 2);
    const float4 v = m < M ? *reinterpret_cast<const float4*>(rrms + size_t(m) * kStreams) : make_float4(0.f, 0.f, 0.f, 0.f);
    rr4[i][0] = v.x, rr4[i][1] = v.y, rr4[i][2] = v.z, rr4[i][3] = v.w;
  }
  auto convert = [&](int c, int buf) {  // the pieces this thread copied; rows ≥ M stay zero (as K2)
    const int sidx = (c * 32) / H;
#pragma unroll
    for (int i = 0; i < PPT; i++) {
      const int p = tid + i * NTH, r = p >> 2, q = p & 3, m = m0 + r;
      if (m >= M) continue;
      uint4* ptr = reinterpret_cast<uint4*>(sm + buf * STAGE + kDbW + r * kDbXp + q * 16);
      float x[8], gw[8];
      unpack8(*ptr, x);
      load8f(reinterpret_cast<const float*>(sm + buf * STAGE + GOFF) + q * 8, gw);
      const float rr = sidx == 0 ? rr4[i][0] : sidx == 1 ? rr4[i][1] : sidx == 2 ? rr4[i][2] : rr4[i][3];
#pragma unroll
      for (int e = 0; e < 8; e++) x[e] = hc_norm1(x[e], rr, gw[e]);
      *ptr = pack8(x);
    }
  };

  float z[2][NJ][4], acc[2][NJ][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) z[i][j][e] = 0.f, acc[i][j][e] = 0.f;
#pragma unroll
  for (int i = 0; i < kDbSt - 1; i++) {
    load(i, i);
    cp_commit();
  }
  cp_wait<kDbSt - 2>();
  __syncthreads();
  convert(0, 0);
  for (int c = 0; c < NST; c++) {
    cp_wait<kDbSt - 3>();  // my copies of stage c + 1 landed
    __syncthreads();       // stage c normalised (and stage c + 1 copied) by everyone; stage c - 1 free
    if (c + 1 < NST) convert(c + 1, (c + 1) % kDbSt);
    if (c + kDbSt - 1 < NST) load(c + kDbSt - 1, (c + kDbSt - 1) % kDbSt);
    cp_commit();
    const uint8_t* st = sm + (c % kDbSt) * STAGE;
    uint4 A[2][2];  // tile i, k16 step s
#pragma unroll
    for (int s = 0; s < 2; s++) {
      if (T0 == 20) {  // inject tile: lanes 0..15 hold rows 0..3 (a1 = a3 = 0)
        const uint2 v = lane < 16 ? *reinterpret_cast<const uint2*>(st + ((2 * wn) * 2 + s) * 512 + lane * 8)
                                  : make_uint2(0u, 0u);
        A[0][s] = make_uint4(v.x, 0u, v.y, 0u);
      } else {
        A[0][s] = *reinterpret_cast<const uint4*>(st + ((2 * wn) * 2 + s) * 512 + lane * 16);
      }
      A[1][s] = *reinterpret_cast<const uint4*>(st + ((2 * wn + 1) * 2 + s) * 512 + lane * 16);
    }
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      uint32_t b[4];  // steps 0, 1 of rows 8·NJ·wm + 8j + gq
      ldsm4(b, st + kDbW + (wm * 8 * NJ + j * 8 + (lane & 7)) * kDbXp + (lane >> 3) * 16);
      if (act0) mma(acc[0][j], A[0][0], b[0], b[1]);
      if (act1) mma(acc[1][j], A[1][0], b[0], b[1]);
      if (act0) mma(acc[0][j], A[0][1], b[2], b[3]);
      if (act1) mma(acc[1][j], A[1][1], b[2], b[3]);
    }
    if ((c & 7) == 7) {  // end of 256-col chunk kc = c/8: z += P_kc
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) z[i][j][e] += acc[i][j][e], acc[i][j][e] = 0.f;
    }
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    if (!(i ? act1 : act0)) continue;
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int n = (T0 + i) * 16 + gq + 8 * h;
        if (n >= N) continue;
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int m = m0 + wm * 8 * NJ + j * 8 + 2 * tq + e;
          if (m >= M) continue;
          const float zb = bfr(z[i][j][2 * h + e]);
          if (n < kHcRank) {
            const float x = zb * 0.25f;
            lora[size_t(m) * kHcRank + n] = __float2bfloat16_rn(x * sigm(x));
          } else if (inj) {
            inj[m * kStreams + n - kHcRank] = __float2bfloat16_rn(zb);
          }
        }
      }
  }
}

// ---- K3 up + gate mix (large M) ----------------------------------------------------------------------------------
// As K3: warp = 16-row tile j of Wup (rows 4s + hh ↔ stream s, hidden 4j + hh), its 20 A fragments in registers; G =
// chain over the 20 k16 steps from 0, then u = bf16(¼ Σ_s σ(bf16(G_s))·xn_s) (fma chain s = 0..3). CTA = 8 tiles (32
// hidden) × chunks of 32 rows; lora rows, the X slice [32 rows][4 streams][32 hidden] (row pitch 272 B) and rrms of
// the rows through shared memory (cp.async, 3 stages). Each lane normalises its xn after the chunk's MMAs are issued;
// the gate-mix epilogue of chunk c−1 is interleaved with the MMAs of chunk c (in-order issue). Launch: 3 row ranges
// per hidden group (240 CTAs = 5 waves of one CTA per SM).
constexpr int kUbW = 8, kUbRows = 32, kUbGroups = kUpTiles / kUbW, kUbSt = 3, kUbXp = kStreams * kUbW * 4 * 2 + 16;
constexpr int kUbLs = kUbRows * kLsW * 4, kUbXs = kUbRows * kUbXp, kUbStage = kUbLs + kUbXs + kUbRows * 16;
constexpr int kUbSmem = kUbSt * kUbStage;

__global__ void __launch_bounds__(kUbW * 32, 1) k_up(const uint4* __restrict__ Wu, const bf16* lora, const bf16* X,
                                                   const float* rrms, const float* g, bf16* u, int M, int nch) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3, e = gq >> 2, tid = threadIdx.x;
  const int hg = blockIdx.x % kUbGroups, c0 = (blockIdx.x / kUbGroups) * nch;
  const int j = hg * kUbW + w, hl = 4 * w + (gq & 3), h = hg * kUbW * 4 + hl;
  const int n = min(nch, cdiv(M, kUbRows) - c0);
  constexpr int NT = kUbRows / 8;

  auto load = [&](int c, int buf) {
    uint8_t* st = sm + buf * kUbStage;
    const int m0 = (c0 + c) * kUbRows;
    for (int p = tid; p < kUbRows * 40; p += kUbW * 32) {  // lora: 40 pieces per row
      const int r = p / 40, v = p - r * 40, m = m0 + r;
      cpz(st + r * kLsW * 4 + v * 16, lora + size_t(min(m, M - 1)) * kHcRank + 8 * v, m < M);
    }
    for (int p = tid; p < kUbRows * kStreams * 4; p += kUbW * 32) {  // X slice: 4 pieces (32 hidden) per (row, s)
      const int r = p >> 4, s = (p >> 2) & 3, q = p & 3, m = m0 + r;
      cpz(st + kUbLs + r * kUbXp + (p & 15) * 16, X + size_t(min(m, M - 1)) * D + s * H + hg * kUbW * 4 + 8 * q, m < M);
    }
    if (tid < kUbRows) cpz(st + kUbLs + kUbXs + tid * 16, rrms + size_t(min(m0 + tid, M - 1)) * kStreams, m0 + tid < M);
  };

  uint4 a[kUpKs];
#pragma unroll
  for (int ks = 0; ks < kUpKs; ks++) a[ks] = __ldcg(Wu + (size_t(j) * kUpKs + ks) * 32 + lane);
  float gw[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; s++) gw[s] = g[s * H + h];
#pragma unroll
  for (int i = 0; i < kUbSt - 1; i++) {
    if (i < n) load(i, i);
    cp_commit();
  }
  // gate-mix epilogue of one n8 tile of chunk c (rows 8nt + 2tq + e)
  auto epi = [&](int c, int nt, const float (&cc)[4], const bf16 (&xv)[kStreams]) {
    const float pa = __shfl_xor_sync(~0u, e ? cc[0] : cc[1], 16);
    const float pb = __shfl_xor_sync(~0u, e ? cc[2] : cc[3], 16);
    const float G[4] = {e ? pa : cc[0], e ? cc[1] : pa, e ? pb : cc[2], e ? cc[3] : pb};
    const int m = (c0 + c) * kUbRows + nt * 8 + 2 * tq + e;
    if (m >= M) return;
    float acc = 0.f;
#pragma unroll
    for (int s = 0; s < kStreams; s++) acc = __fmaf_rn(sigm(bfr(G[s])), b2f(xv[s]), acc);
    u[size_t(m) * H + h] = __float2bfloat16_rn(acc * 0.25f);
  };
  // chunk c: MMAs into cc, this lane's xn (rows 8nt + 2tq + e, 4 streams) into xv; the epilogue of chunk pc (< 0:
  // none) is interleaved with the MMAs (in-order issue: it must not wait behind all of them)
  auto stage = [&](int c, float (&cc)[NT][4], bf16 (&xv)[NT][kStreams], int pc, const float (&pcc)[NT][4],
                   const bf16 (&pxv)[NT][kStreams]) {
    cp_wait<kUbSt - 2>();
    __syncthreads();
    if (c + kUbSt - 1 < n) load(c + kUbSt - 1, (c + kUbSt - 1) % kUbSt);
    cp_commit();
    const uint8_t* st = sm + (c % kUbSt) * kUbStage;
    const uint32_t* ls = reinterpret_cast<const uint32_t*>(st);
#pragma unroll
    for (int nt = 0; nt < NT; nt++) cc[nt][0] = cc[nt][1] = cc[nt][2] = cc[nt][3] = 0.f;
#pragma unroll
    for (int kp = 0; kp < kUpKs / 2; kp++) {
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        uint32_t b[4];  // steps 2kp, 2kp+1 of rows nt·8 + gq
        ldsm4(b, ls + (nt * 8 + (lane & 7)) * kLsW + kp * 16 + (lane >> 3) * 4);
        mma(cc[nt], a[2 * kp], b[0], b[1]);
        mma(cc[nt], a[2 * kp + 1], b[2], b[3]);
      }
      if ((kp & 1) && kp / 2 < NT && pc >= 0) epi(pc, kp / 2, pcc[kp / 2], pxv[kp / 2]);
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {  // xn of this lane's row, hidden h, 4 streams (bf16-exact)
      const int r = nt * 8 + 2 * tq + e;
      const bf16* xr = reinterpret_cast<const bf16*>(st + kUbLs + r * kUbXp) + hl;
      const float4 rr = *reinterpret_cast<const float4*>(st + kUbLs + kUbXs + r * 16);
      const float rv[4] = {rr.x, rr.y, rr.z, rr.w};
#pragma unroll
      for (int s = 0; s < kStreams; s++) xv[nt][s] = __float2bfloat16_rn(hc_norm1(b2f(xr[s * kUbW * 4]), rv[s], gw[s]));
    }
  };
  float cc0[NT][4], cc1[NT][4];
  bf16 xv0[NT][kStreams], xv1[NT][kStreams];
  for (int c = 0; c < n; c++) {
    if (c & 1) stage(c, cc1, xv1, c - 1, cc0, xv0);
    else stage(c, cc0, xv0, c - 1, cc1, xv1);
  }
  if (n > 0) {
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      if ((n - 1) & 1) epi(n - 1, nt, cc1[nt], xv1[nt]);
      else epi(n - 1, nt, cc0[nt], xv0[nt]);
    }
  }
}

}  // namespace pre

// ---- p3: P2414 hc_fused_prefill: the large-M HC module in two kernels instead of
// three. (uses pre::cpz / cp_commit / cp_wait /
// ldsm4 / kUb* and the helpers above). combine_mix runs it when its `fused` switch is on and M ≥ kHcBigRows;
// otherwise the base path (K1 combine → pre::k_down → pre::k_up) runs unchanged.
//
// Why (GB10, M = 8192, per module): K1 is DRAM-bound (reads X and bo, writes X': 1.58 ms); pre::k_down reads X' back
// from DRAM and is bound by its per-stage barrier — convert, loads and MMAs of all warps run in lock step, so the tensor
// pipe idles while the warps convert (1.35 ms; its MMAs alone take 0.70 ms); pre::k_up likewise (1.42 ms).
//
// K12 = K1 + pre::k_down in one persistent kernel. A cluster of 3 CTAs owns a 64-row tile (CTA rank g = weight group of
// pre::k_down: tiles 8g..8g+7 of the 324 output rows) and walks its tiles cid, cid + NC, … Warp roles per CTA, handing
// 32-column stages around a ring of kSt shared-memory slots (weights, X' rows, g) with mbarriers:
//   loader (2 warps)    — cp.async of a stage's weights, X' rows and g into a free slot (`empty`), completion signalled
//                         by cp.async.mbarrier.arrive (`lded`): it never waits for data, so up to kSt stages are in flight;
//   converter (2 warps) — xn = bf16(y + y·g), y = X'·rrms (hc_norm1), of the slot's X' pieces in place → `full`;
//   MMA (8 warps)       — pre::k_down's warp tile (weight tiles 8g + 2wn, +1 × rows 32wm..+31) with its MMA chains,
//                         split fold (z += P_kc every 8 stages) and epilogue; they only wait for `full` and free the
//                         slot, so their MMAs overlap the loads and conversions;
//   producer (4 warps)  — K1 for this CTA's third of the tile rows, stream by stream (gs = 4·tile + s): per (row,
//                         256-col block) a warp holds 512 B of X and bo (register prefetch, kPd blocks ahead),
//                         X' = bf16(X + bo·w_s) written in place (each piece read and written by one lane), the 8-column
//                         fma chains, K1's xor tree over the 32 lanes and the blocks 0..9 in order → rrms into the
//                         3 CTAs' shared memory (DSMEM) and to global (for K3).
// Stream handoff (mbarriers of the cluster): producers arrive on `rdy` (gs & 1) of all 3 CTAs when their rows of stream
// gs are written; loaders wait for it before the first X' load of the stream, converters before taking the rows' rrms,
// after which they arrive on `fre` of all 3 CTAs; producers wait for `fre` of stream gs − 1 before stream gs (its rrms
// slot is free again and they stay at most one stream ahead).
// L2 (24 MB): 16 clusters × 64 rows = 1024 rows in flight, so X' of ~1.5 streams (8 MB), bo of the tiles (5 MB) and the
// weights (6.6 MB) can stay in L2 while X streams through with an evict-first hint and bo is read with evict-last until
// its 4th read: the loaders' X' read and the 4 bo reads per row hit L2 (128-row tiles, 2048 rows in flight: measured
// 1.7× slower per tile). DRAM traffic ≈ K1's alone. (cp.async with an L2 cache hint is an illegal instruction on GB10;
// ld.global with one is fine.)
//
// K3 = pre::k_up's arithmetic with the same warp specialisation (k_up below): 8 MMA warps, 4 loader warps that also
// convert the X slice to xn.
// Bitwise: per element the same operations as K1 + K2 + K3 (only scheduled differently; bf16 pairs are rounded with one
// cvt.rn.bf16x2 = two cvt.rn.bf16), so u, inj, lora, X and rrms equal the base path for every row and every M.

namespace p3 {

using pre::cp_commit;
using pre::cp_wait;
using pre::cpz;
using pre::ldsm4;

constexpr int kBM = 64;                          // tile rows
constexpr int kNst = D / 32, kSps = H / 32;      // 32-column stages per tile (320) and per stream (80)
constexpr int kMW = 8, kLW = 2, kVW = 2, kPW = 4;  // MMA / loader / converter / producer warps
constexpr int kNTH = 32 * (kMW + kLW + kVW + kPW);
constexpr int kSt = 7;                           // ring slots
constexpr int kW = 8 * 2 * 512, kXp = 80;        // weight bytes per stage (8 tiles × 2 k16 steps), X' row pitch (B)
constexpr int kG = kW + kBM * kXp, kCst = kG + 128;  // slot: weights, X', g (32 fp32)
constexpr int kPd = 5;                           // producer units in flight per warp (registers; divides 10)
constexpr int kXpt = kBM * 4 / (32 * kVW);       // X' pieces (16 B) per loader / converter thread
constexpr int kRrs = kSt * kCst, kBar = kRrs + 2 * kBM * 4;
constexpr int kSmem = kBar + (3 * kSt + 4) * 8;
static_assert(kCst % 128 == 0 && kSmem <= 101376, "layout");
static_assert(kLW == kVW && kW / 16 == 8 * 32 * kLW, "loader: 8 weight pieces (one per tile) per thread");

#ifdef P3_PROF
__device__ unsigned long long g_prof[4][4];  // DEV: role (MMA, loader, converter, producer) × (total, wait a, wait b, wait c)
#define P3_DECL long long p3acc[4] = {0, 0, 0, 0}
#define P3_T0(v) const long long v = clock64()
#define P3_ACC(i, v) (p3acc[i] += clock64() - (v))
#define P3_FLUSH(r) \
  if (lane == 0)    \
    for (int i_ = 0; i_ < 4; i_++) atomicAdd(&g_prof[r][i_], (unsigned long long)p3acc[i_])
#else
#define P3_DECL
#define P3_T0(v)
#define P3_ACC(i, v)
#define P3_FLUSH(r)
#endif

__device__ __forceinline__ uint32_t sa(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {  // same smem offset in CTA `rank`
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ uint32_t cl_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
}
__device__ __forceinline__ void mb_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sa(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {  // release, CTA scope
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mb_arrive_cp(uint64_t* b) {  // arrives once all prior cp.async of the thread landed
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mb_arrive_cl(uint32_t rb) {  // barrier in a cluster CTA (mapa address), release
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" ::"r"(rb) : "memory");
}
// acquire at CTA or cluster scope; the suspend-time hint lets a waiting warp sleep until the phase completes instead of
// spinning (each SM sub-partition runs warps of several roles)
template <bool CL>
__device__ __forceinline__ void mb_wait(const uint64_t* b, uint32_t parity) {
  uint32_t done;
  do {
    if (CL)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2, %3;\n"
                   " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(done) : "r"(sa(b)), "r"(parity), "n"(1000000) : "memory");
    else
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n"
                   " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(done) : "r"(sa(b)), "r"(parity), "n"(1000000) : "memory");
  } while (!done);
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("barrier.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void st_cl(uint32_t ra, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;\n" ::"r"(ra), "f"(v) : "memory");
}
// L2 eviction priority (createpolicy; the cp.async form with a cache hint is an illegal instruction on GB10, the plain
// ld form is fine): X is read once (evict first), bo 4 times (evict last until its 4th read)
__device__ __forceinline__ uint64_t pol_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 ldg_hint(const void* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t bf2(float a, float b, float& ra, float& rb) {  // RN pair (a low) and its values
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  ra = __low2float(v), rb = __high2float(v);
  return *reinterpret_cast<const uint32_t*>(&v);
}

template <bool INJ, bool COMB>
__global__ void __launch_bounds__(kNTH, 1) k_fused(const uint4* __restrict__ Wd, const uint2* __restrict__ Wi,
                                                  bf16* X, const bf16* __restrict__ bo,
                                                  const unsigned short* __restrict__ injp, float* rrms,
                                                  const float* __restrict__ g, bf16* lora, bf16* inj, int M,
                                                  int ntiles) {
  constexpr int NJ = 4, N = INJ ? kHcDown : kHcRank;
  extern __shared__ __align__(128) uint8_t sm[];
  float* rrs = reinterpret_cast<float*>(sm + kRrs);         // [2][kBM] rrms of the tile rows, by stream parity
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + kBar);  // [kSt] slot converted (converter threads)
  uint64_t* empty = full + kSt;                             // [kSt] slot read (MMA threads)
  uint64_t* lded = empty + kSt;                             // [kSt] slot's copies landed (loader threads)
  uint64_t* rdy = lded + kSt;                               // [2] stream published (producer warps of the cluster)
  uint64_t* fre = rdy + 2;                                  // [2] stream's rrms taken (converter warps of the cluster)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  P3_DECL;
  const int grp = int(cl_rank()), cid = blockIdx.x / 3, NC = gridDim.x / 3;
  const int NS = (ntiles - cid + NC - 1) / NC * kNst, GS = NS / kSps;  // stages and streams of the cluster's tiles
  if (tid == 0) {
    for (int i = 0; i < kSt; i++) mb_init(full + i, 32 * kVW), mb_init(empty + i, 32 * kMW), mb_init(lded + i, 32 * kLW);
    for (int i = 0; i < 2; i++) mb_init(rdy + i, 3 * kPW), mb_init(fre + i, 3 * kVW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  cl_sync();  // every CTA's barriers are initialised before the first remote arrive

  if (warp < kMW) {  // ---------------- MMA: pre::k_down's warp tile ----------------
    const int gq = lane >> 2, tq = lane & 3, wn = warp & 3, wm = warp >> 2;
    const int T0 = grp * 8 + 2 * wn;                                    // this warp's weight tiles T0, T0 + 1
    const bool act0 = T0 < 20 || (INJ && T0 == 20), act1 = T0 + 1 < 20;  // tile 21+ does not exist
    float z[2][NJ][4], acc[2][NJ][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) z[i][j][e] = 0.f, acc[i][j][e] = 0.f;
    P3_T0(t0);
    for (int S = 0, c = 0, m0 = cid * kBM; S < NS; S++) {
      P3_T0(tw);
      mb_wait<false>(full + S % kSt, (S / kSt) & 1);
      P3_ACC(1, tw);
      const uint8_t* st = sm + (S % kSt) * kCst;
      uint4 A[2][2];  // tile i, k16 step s
#pragma unroll
      for (int s = 0; s < 2; s++) {
        if (T0 == 20) {  // inject tile: lanes 0..15 hold rows 0..3 (a1 = a3 = 0)
          const uint2 v = lane < 16 ? *reinterpret_cast<const uint2*>(st + ((2 * wn) * 2 + s) * 512 + lane * 8)
                                    : make_uint2(0u, 0u);
          A[0][s] = make_uint4(v.x, 0u, v.y, 0u);
        } else {
          A[0][s] = *reinterpret_cast<const uint4*>(st + ((2 * wn) * 2 + s) * 512 + lane * 16);
        }
        A[1][s] = *reinterpret_cast<const uint4*>(st + ((2 * wn + 1) * 2 + s) * 512 + lane * 16);
      }
      uint32_t b[NJ][4];  // steps 0, 1 of rows 32wm + 8j + gq
#pragma unroll
      for (int j = 0; j < NJ; j++) ldsm4(b[j], st + kW + (wm * 32 + j * 8 + (lane & 7)) * kXp + (lane >> 3) * 16);
      mb_arrive(empty + S % kSt);  // the slot is in registers: the converters may refill it
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        if (act0) mma(acc[0][j], A[0][0], b[j][0], b[j][1]);
        if (act1) mma(acc[1][j], A[1][0], b[j][0], b[j][1]);
        if (act0) mma(acc[0][j], A[0][1], b[j][2], b[j][3]);
        if (act1) mma(acc[1][j], A[1][1], b[j][2], b[j][3]);
      }
      if ((c & 7) == 7) {  // end of 256-col chunk kc = c/8: z += P_kc
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) z[i][j][e] += acc[i][j][e], acc[i][j][e] = 0.f;
      }
      if (c == kNst - 1) {  // tile done: epilogue as pre::k_down, z ← 0
#pragma unroll
        for (int i = 0; i < 2; i++) {
          if (!(i ? act1 : act0)) continue;
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
              const int n = (T0 + i) * 16 + gq + 8 * h;
              if (n >= N) continue;
#pragma unroll
              for (int e = 0; e < 2; e++) {
                const int m = m0 + wm * 32 + j * 8 + 2 * tq + e;
                if (m >= M) continue;
                const float zb = bfr(z[i][j][2 * h + e]);
                if (n < kHcRank) {
                  const float x = zb * 0.25f;
                  lora[size_t(m) * kHcRank + n] = __float2bfloat16_rn(x * sigm(x));
                } else if (inj) {
                  inj[m * kStreams + n - kHcRank] = __float2bfloat16_rn(zb);
                }
              }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) z[i][j][e] = 0.f;
      }
      if (++c == kNst) c = 0, m0 += NC * kBM;
    }
    P3_ACC(0, t0);
    P3_FLUSH(0);
  } else if (warp < kMW + kLW) {  // ---------------- loader: weights, X' and g into ring slots ----------------
    const int lt = tid - 32 * kMW, q = lt & 3, r0 = lt >> 2;  // X' pieces: rows r0 + 16k, 16-B column q
    P3_T0(t0);
    for (int L = 0, lc = 0, lm = cid * kBM; L < NS; L++) {
      if (lc % kSps == 0) {  // first stage of stream gs: its X' is written
        P3_T0(tw);
        mb_wait<true>(rdy + ((L / kSps) & 1), ((L / kSps) >> 1) & 1);
        P3_ACC(1, tw);
      }
      if (L >= kSt) {  // the MMA warps are done with the slot's previous stage
        P3_T0(tw);
        mb_wait<false>(empty + L % kSt, (L / kSt - 1) & 1);
        P3_ACC(2, tw);
      }
      uint8_t* st = sm + (L % kSt) * kCst;
#pragma unroll
      for (int k = 0; k < 8; k++) {  // weight tile 8g + k: 2 k16 blocks = 1024 contiguous bytes, 16 B per thread
        const int T = grp * 8 + k;
        if (T < 20) cpz(st + k * 1024 + lt * 16, reinterpret_cast<const uint8_t*>(Wd) + (size_t(T) * kDnKs + 2 * lc) * 512 + lt * 16, true);
        else if (INJ && T == 20 && (lt & 31) < 8)  // compact inject: 128 B per k16 step
          cpz(st + k * 1024 + lt * 16, reinterpret_cast<const uint8_t*>(Wi) + (2 * lc + lt / 32) * 128 + (lt & 31) * 16, true);
      }
#pragma unroll
      for (int k = 0; k < kXpt; k++) {
        const int r = r0 + 16 * k, m = lm + r;
        cpz(st + kW + r * kXp + q * 16, X + size_t(min(m, M - 1)) * D + lc * 32 + q * 8, m < M);
      }
      if (lt < 8) cpz(st + kG + lt * 16, g + lc * 32 + lt * 4, true);
      mb_arrive_cp(lded + L % kSt);
      if (++lc == kNst) lc = 0, lm += NC * kBM;
    }
    P3_ACC(0, t0);
    P3_FLUSH(1);
  } else if (warp < kMW + kLW + kVW) {  // ---------------- converter: xn of the X' pieces in place ----------------
    const int ct = tid - 32 * (kMW + kLW), q = ct & 3, r0 = ct >> 2;  // the loader thread ct's pieces
    float rr[kXpt];
    P3_T0(t0);
    for (int V = 0, vc = 0, vm = cid * kBM; V < NS; V++) {
      if (vc % kSps == 0) {  // first stage of stream gs: take its rrms (published with `rdy`), free the rrms slot
        const int gs = V / kSps;
        P3_T0(tw);
        mb_wait<true>(rdy + (gs & 1), (gs >> 1) & 1);
        P3_ACC(1, tw);
#pragma unroll
        for (int k = 0; k < kXpt; k++) rr[k] = rrs[(gs & 1) * kBM + r0 + 16 * k];
        __syncwarp();
        if (lane == 0)
          for (int k = 0; k < 3; k++) mb_arrive_cl(mapa(sa(fre + (gs & 1)), k));
      }
      P3_T0(tw);
      mb_wait<false>(lded + V % kSt, (V / kSt) & 1);
      P3_ACC(3, tw);
      uint8_t* st = sm + (V % kSt) * kCst;
#pragma unroll
      for (int k = 0; k < kXpt; k++) {  // rows >= M stay zero
        const int r = r0 + 16 * k;
        if (vm + r >= M) continue;
        uint4* ptr = reinterpret_cast<uint4*>(st + kW + r * kXp + q * 16);
        float x[8], gw[8], d0, d1;
        unpack8(*ptr, x);
        load8f(reinterpret_cast<const float*>(st + kG) + q * 8, gw);
        uint32_t o[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {  // hc_norm1 of a pair
          const float y0 = __fmul_rn(x[2 * e], rr[k]), y1 = __fmul_rn(x[2 * e + 1], rr[k]);
          o[e] = bf2(__fmaf_rn(y0, gw[2 * e], y0), __fmaf_rn(y1, gw[2 * e + 1], y1), d0, d1);
        }
        *ptr = make_uint4(o[0], o[1], o[2], o[3]);
      }
      mb_arrive(full + V % kSt);
      if (++vc == kNst) vc = 0, vm += NC * kBM;
    }
    P3_ACC(0, t0);
    P3_FLUSH(2);
  } else {  // ---------------- producer: K1 for my rows, at most a stream ahead ----------------
    const int pw = warp - kMW - kLW - kVW;
    const int pr0 = grp * kBM / 3, prn = (grp + 1) * kBM / 3 - pr0;  // rows [pr0, pr0 + prn) of the tile
    const int nr = (prn - pw + kPW - 1) / kPW;                       // my rows pr0 + pw + kPW·i, i < nr
    const int NU = GS * nr * 10;  // units (stream, row, 256-col block) in order
    const uint64_t pol_x = pol_first(), pol_b = pol_last();
    int lg = 0, lr = 0, lj = 0;  // next unit to load
    uint4 bx[kPd], bb[kPd];      // units u + 0..kPd−1 in flight: X and bo of my lane (registers)
    auto uload = [&](int u, uint4& vx, uint4& vb) {  // unit u (= lg, lr, lj); rows ≥ M read as zero
      if (u < NU) {
        const int t = lg >> 2, s = lg & 3, m = (cid + t * NC) * kBM + pr0 + pw + kPW * lr;
        vx = vb = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) {
          vx = ldg_hint(X + size_t(m) * D + s * H + lj * 256 + lane * 8, pol_x);
          if (COMB) vb = ldg_hint(bo + size_t(m) * H + lj * 256 + lane * 8, s == 3 ? pol_x : pol_b);
        }
        if (++lj == 10) {
          lj = 0;
          if (++lr == nr) lr = 0, lg++;
        }
      }
    };
    auto ldinj = [&](int gs) -> unsigned {  // raw inj[m, s] of my row `lane` in stream gs (lane < nr)
      const int m = (cid + (gs >> 2) * NC) * kBM + pr0 + pw + kPW * lane;
      return COMB && injp && gs < GS && lane < nr && m < M ? unsigned(__ldg(injp + size_t(m) * kStreams + (gs & 3))) : 0u;
    };
    unsigned inx = ldinj(0);  // one stream ahead
    P3_T0(t0);
#pragma unroll
    for (int k = 0; k < kPd; k++) uload(k, bx[k], bb[k]);
    for (int gs = 0, u = 0; gs < GS; gs++) {
      const int t = gs >> 2, s = gs & 3, m0 = (cid + t * NC) * kBM + pr0 + pw;
      const float wl = injp ? 2.f * sigm(__uint_as_float(inx << 16) * 0.25f) : 1.f;  // w_s of my row `lane` (K1)
      inx = ldinj(gs + 1);
      if (gs >= 1) {  // converters took stream gs − 1: rrms slot gs & 1 is free, and we stay a stream ahead
        P3_T0(tw);
        mb_wait<true>(fre + ((gs - 1) & 1), ((gs - 1) >> 1) & 1);
        P3_ACC(1, tw);
      }
      for (int r = 0; r < nr; r++, u += 10) {
        const int m = m0 + kPW * r;
        const float wc = __shfl_sync(~0u, wl, r);
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 10; j++) {  // unit u + j sits in buffer j % kPd (rows start at multiples of 10)
          float x[8];
          unpack8(bx[j % kPd], x);
          if (COMB) {  // X' = bf16(X + bo·w_s), w_s = 2σ(inj_s/4) (1 without inj) — K1
            float b[8];
            unpack8(bb[j % kPd], b);
            uint32_t o[4];
#pragma unroll
            for (int e = 0; e < 4; e++)
              o[e] = bf2(__fmaf_rn(b[2 * e], wc, x[2 * e]), __fmaf_rn(b[2 * e + 1], wc, x[2 * e + 1]), x[2 * e], x[2 * e + 1]);
            if (m < M) *reinterpret_cast<uint4*>(X + size_t(m) * D + s * H + j * 256 + lane * 8) = make_uint4(o[0], o[1], o[2], o[3]);
          }
          uload(u + j + kPd, bx[j % kPd], bb[j % kPd]);
          float a = 0.f;  // K1: 8-column fma chain, xor tree over the 32 groups of the block, blocks in order
#pragma unroll
          for (int e = 0; e < 8; e++) a = __fmaf_rn(x[e], x[e], a);
#pragma unroll
          for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
          ss += a;  // 0 + red_0 = red_0
        }
        if (lane == 0) {
          const float rr = rsqrtf(ss / float(H) + kEps);
          const uint32_t dst = sa(rrs + (s & 1) * kBM + pr0 + pw + kPW * r);
#pragma unroll
          for (int k = 0; k < 3; k++) st_cl(mapa(dst, k), rr);
          if (m < M) rrms[m * kStreams + s] = rr;
        }
      }
      asm volatile("fence.acq_rel.cluster;\n" ::: "memory");  // my X' and rrms stores before the warp's arrive
      __syncwarp();
      if (lane == 0)
        for (int k = 0; k < 3; k++) mb_arrive_cl(mapa(sa(rdy + (s & 1)), k));
    }
    P3_ACC(0, t0);
    P3_FLUSH(3);
  }
  cl_sync();  // no CTA exits while a peer may still arrive on its barriers or write its rrs
}

// ---- K3: pre::k_up with its loads and the xn conversion in separate warps -------------------------------------------
// Per output the arithmetic of pre::k_up (the same A fragments, chain over the 20 k16 steps from 0, gate-mix epilogue
// with the fma chain over s = 0..3), but its 8 MMA warps no longer wait for each other at a per-chunk barrier: 4 loader
// warps fill a ring of kUSt chunk slots (lora rows, the X slice converted in place to xn = bf16(y + y·g) — k_up's
// hc_norm1 — and rrms) and hand them over by mbarrier (full / empty). Same CTA grid as pre::k_up.
constexpr int kUW = pre::kUbW, kUL = 4, kUTH = 32 * (kUW + kUL), kUSt = 3, kULA = 1;
constexpr int kUSmem = kUSt * pre::kUbStage + 2 * kUSt * 8;
static_assert(pre::kUbStage % 16 == 0 && kUSmem <= 101376, "k_up layout");

// σ(x) = 1/(1 + e^-x) with div.rn's fast path (MUFU.RCP + Newton, operands scaled by 2^-64 when b > 2^64; b = +inf → 0)
// instead of the `/` call: the same bits as sigm() — checked for all 65536 bf16 x (the gate mix takes σ(bf16(G))).
__device__ __forceinline__ float sigm_bf(float x) {
  const float b = 1.f + __expf(-x), sc = b > 0x1p64f ? 0x1p-64f : 1.f, bs = b * sc;
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(bs));
  const float e = fmaf(-bs, r, 1.f), r1 = fmaf(r, e, r), q = sc * r1, rem = fmaf(-bs, q, sc);
  return b == __int_as_float(0x7f800000) ? 0.f : fmaf(r1, rem, q);
}

__global__ void __launch_bounds__(kUTH, 1) k_up(const uint4* __restrict__ Wu, const bf16* lora, const bf16* X,
                                               const float* rrms, const float* __restrict__ g, bf16* u, int M,
                                               int nch) {
  using pre::kUbGroups, pre::kUbLs, pre::kUbRows, pre::kUbStage, pre::kUbXp, pre::kUbXs;
  extern __shared__ __align__(16) uint8_t sm[];
  uint64_t* full = reinterpret_cast<uint64_t*>(sm + kUSt * kUbStage);  // [kUSt] chunk loaded and converted
  uint64_t* empty = full + kUSt;                                         // [kUSt] chunk read by the MMA warps
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int hg = blockIdx.x % kUbGroups, c0 = (blockIdx.x / kUbGroups) * nch;
  const int n = min(nch, cdiv(M, kUbRows) - c0);
  if (tid == 0)
    for (int i = 0; i < kUSt; i++) mb_init(full + i, 32 * kUL), mb_init(empty + i, 32 * kUW);
  __syncthreads();
  if (w < kUW) {  // ---------------- MMA + gate mix (pre::k_up's warp) ----------------
    constexpr int NT = kUbRows / 8;
    const int gq = lane >> 2, tq = lane & 3, e = gq >> 2;
    const int j = hg * kUW + w, hl = 4 * w + (gq & 3), h = hg * kUW * 4 + hl;
    uint4 a[kUpKs];
#pragma unroll
    for (int ks = 0; ks < kUpKs; ks++) a[ks] = __ldcg(Wu + (size_t(j) * kUpKs + ks) * 32 + lane);
    auto epi = [&](int c, int nt, const float (&cc)[4], const bf16 (&xv)[kStreams]) {  // as pre::k_up
      const float pa = __shfl_xor_sync(~0u, e ? cc[0] : cc[1], 16);
      const float pb = __shfl_xor_sync(~0u, e ? cc[2] : cc[3], 16);
      const float G[4] = {e ? pa : cc[0], e ? cc[1] : pa, e ? pb : cc[2], e ? cc[3] : pb};
      const int m = (c0 + c) * kUbRows + nt * 8 + 2 * tq + e;
      if (m >= M) return;
      float acc = 0.f;
#pragma unroll
      for (int s = 0; s < kStreams; s++) acc = __fmaf_rn(sigm_bf(bfr(G[s])), b2f(xv[s]), acc);
      u[size_t(m) * H + h] = __float2bfloat16_rn(acc * 0.25f);
    };
    // chunk c: MMAs into cc, this lane's xn (rows 8nt + 2tq + e, 4 streams) into xv; the epilogue of chunk pc (< 0:
    // none) is interleaved with the MMAs (in-order issue)
    auto stage = [&](int c, float (&cc)[NT][4], bf16 (&xv)[NT][kStreams], int pc, const float (&pcc)[NT][4],
                     const bf16 (&pxv)[NT][kStreams]) {
      mb_wait<false>(full + c % kUSt, (c / kUSt) & 1);
      const uint8_t* st = sm + (c % kUSt) * kUbStage;
      const uint32_t* ls = reinterpret_cast<const uint32_t*>(st);
#pragma unroll
      for (int nt = 0; nt < NT; nt++) cc[nt][0] = cc[nt][1] = cc[nt][2] = cc[nt][3] = 0.f;
#pragma unroll
      for (int kp = 0; kp < kUpKs / 2; kp++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          uint32_t b[4];  // steps 2kp, 2kp+1 of rows nt·8 + gq
          ldsm4(b, ls + (nt * 8 + (lane & 7)) * kLsW + kp * 16 + (lane >> 3) * 4);
          mma(cc[nt], a[2 * kp], b[0], b[1]);
          mma(cc[nt], a[2 * kp + 1], b[2], b[3]);
        }
        if ((kp & 1) && kp / 2 < NT && pc >= 0) epi(pc, kp / 2, pcc[kp / 2], pxv[kp / 2]);
      }
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const bf16* xr = reinterpret_cast<const bf16*>(st + kUbLs + (nt * 8 + 2 * tq + e) * kUbXp) + hl;
#pragma unroll
        for (int s = 0; s < kStreams; s++) xv[nt][s] = xr[s * kUW * 4];
      }
      mb_arrive(empty + c % kUSt);
    };
    float cc0[NT][4], cc1[NT][4];
    bf16 xv0[NT][kStreams], xv1[NT][kStreams];
    for (int c = 0; c < n; c++) {
      if (c & 1) stage(c, cc1, xv1, c - 1, cc0, xv0);
      else stage(c, cc0, xv0, c - 1, cc1, xv1);
    }
    if (n > 0) {
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        if ((n - 1) & 1) epi(n - 1, nt, cc1[nt], xv1[nt]);
        else epi(n - 1, nt, cc0[nt], xv0[nt]);
      }
    }
  } else {  // ---------------- loader: lora rows, X slice → xn, rrms ----------------
    const int vt = tid - 32 * kUW, xs = (vt >> 2) & 3, xq = vt & 3, xr0 = vt >> 4;  // X pieces: rows xr0 + 8k
    float gx[8];  // g of my 8 hidden columns in stream xs
    load8f(g + xs * H + hg * kUW * 4 + 8 * xq, gx);
    for (int L = 0; L < n + kULA; L++) {
      if (L < n) {
        if (L >= kUSt) mb_wait<false>(empty + L % kUSt, (L / kUSt - 1) & 1);
        uint8_t* st = sm + (L % kUSt) * kUbStage;
        const int m0 = (c0 + L) * kUbRows;
#pragma unroll
        for (int k = 0; k < kUbRows * 40 / (32 * kUL); k++) {  // lora: 40 pieces per row
          const int p = vt + 32 * kUL * k, r = p / 40, v = p - r * 40, m = m0 + r;
          cpz(st + r * kLsW * 4 + v * 16, lora + size_t(min(m, M - 1)) * kHcRank + 8 * v, m < M);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {  // X slice: 4 pieces (32 hidden) per (row, stream)
          const int r = xr0 + 8 * k, m = m0 + r;
          cpz(st + kUbLs + r * kUbXp + (vt & 15) * 16, X + size_t(min(m, M - 1)) * D + xs * H + hg * kUW * 4 + 8 * xq,
              m < M);
        }
        if (vt < kUbRows) cpz(st + kUbLs + kUbXs + vt * 16, rrms + size_t(min(m0 + vt, M - 1)) * kStreams, m0 + vt < M);
      }
      cp_commit();
      if (L >= kULA) {  // chunk V = L − kULA landed (all loaders: rrms come from threads 0..31) → xn in place
        const int V = L - kULA;
        cp_wait<kULA>();
        bar_sync(1, 32 * kUL);
        uint8_t* st = sm + (V % kUSt) * kUbStage;
#pragma unroll
        for (int k = 0; k < 4; k++) {  // rows ≥ M: zero X and rrms → xn 0 (never stored)
          const int r = xr0 + 8 * k;
          const float rr = reinterpret_cast<const float*>(st + kUbLs + kUbXs + r * 16)[xs];
          uint4* ptr = reinterpret_cast<uint4*>(st + kUbLs + r * kUbXp + (vt & 15) * 16);
          float x[8], d0, d1;
          unpack8(*ptr, x);
          uint32_t o[4];
#pragma unroll
          for (int i = 0; i < 4; i++) {  // hc_norm1 of a pair
            const float y0 = __fmul_rn(x[2 * i], rr), y1 = __fmul_rn(x[2 * i + 1], rr);
            o[i] = bf2(__fmaf_rn(y0, gx[2 * i], y0), __fmaf_rn(y1, gx[2 * i + 1], y1), d0, d1);
          }
          *ptr = make_uint4(o[0], o[1], o[2], o[3]);
        }
        mb_arrive(full + V % kUSt);
      }
    }
  }
}

int g_maxc = 0;  // co-resident 3-CTA clusters (0: not set up yet)

// once, on the first patched call — not in hc_upload, so the base path never depends on the cluster placement
void init_once() {
  if (g_maxc) return;
  auto big = [](auto k) { CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem)); };
  big(k_fused<true, true>), big(k_fused<true, false>), big(k_fused<false, true>), big(k_fused<false, false>);
  CUDA_CHECK(cudaFuncSetAttribute(k_up, cudaFuncAttributeMaxDynamicSharedMemorySize, kUSmem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(3), cfg.blockDim = dim3(kNTH), cfg.dynamicSmemBytes = kSmem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 3, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cfg.attrs = at, cfg.numAttrs = 1;
  CUDA_CHECK(cudaOccupancyMaxActiveClusters(&g_maxc, k_fused<true, true>, &cfg));
  if (g_maxc < 1) qlog::fail("hc", "P2414: cannot launch a 3-CTA cluster");
}

template <bool INJ, bool COMB>
void launch_fused(const uint4* Wd, const uint2* Wi, bf16* X, const bf16* bo, const bf16* injp, const float* g,
                  bf16* inj_out, int M, cudaStream_t s) {
  init_once();
  const int ntiles = cdiv(M, kBM), nc = std::min(ntiles, g_maxc);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(3 * nc), cfg.blockDim = dim3(kNTH), cfg.dynamicSmemBytes = kSmem, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 3, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  cfg.attrs = at, cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_fused<INJ, COMB>, Wd, Wi, X, bo, reinterpret_cast<const unsigned short*>(injp),
                                g_ws.rrms, g, g_ws.lora, inj_out, M, ntiles));
}

// combine + down (K12), then up + gate mix (K3) — same outputs as the base large-M branch of hc_combine_mix
void run(const HcW& w, const uint4* Wd, const uint2* Wi, const uint4* Wu, bf16* X, const bf16* bo,
         const bf16* inj_prev, bf16* u, bf16* inj_out, int M, cudaStream_t s) {
  const bf16* ip = bo ? inj_prev : nullptr;
  if (w.inject) {
    if (bo) launch_fused<true, true>(Wd, Wi, X, bo, ip, w.norm, inj_out, M, s);
    else launch_fused<true, false>(Wd, Wi, X, bo, ip, w.norm, inj_out, M, s);
  } else {
    if (bo) launch_fused<false, true>(Wd, Wi, X, bo, ip, w.norm, nullptr, M, s);
    else launch_fused<false, false>(Wd, Wi, X, bo, ip, w.norm, nullptr, M, s);
  }
  const int chunks = cdiv(M, pre::kUbRows), nch = cdiv(chunks, std::min(3, chunks));
  k_up<<<pre::kUbGroups * cdiv(chunks, nch), kUTH, kUSmem, s>>>(Wu, g_ws.lora, X, g_ws.rrms, w.norm, u, M, nch);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace p3

// ---- host helpers ---------------------------------------------------------------------------------------------
template <class... P, class... A>
void launch(void (*k)(P...), dim3 g, dim3 b, size_t smem, cudaStream_t s, bool pdl, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g, cfg.blockDim = b, cfg.dynamicSmemBytes = smem, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}

template <class T>
T* to_dev(const void* h, size_t bytes) {
  T* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, bytes));
  CUDA_CHECK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
  return d;
}

// mma A fragments of 16-row tiles: out[((tile·KS + ks)·32 + lane)·8 ..] = rows g, g+8 (g = lane/4) × cols
// 16ks + 2t + {0, 1, 8, 9} (t = lane%4) in register order a0..a3. row(tile, r) → pointer to K bf16 values.
std::vector<uint16_t> pack_tiles(int tiles, int K, const std::function<const uint16_t*(int, int)>& row) {
  const int KS = K / 16;
  std::vector<uint16_t> out(size_t(tiles) * KS * 256);
  for (int tl = 0; tl < tiles; tl++) {
    const uint16_t* r[16];
    for (int i = 0; i < 16; i++) r[i] = row(tl, i);
    for (int ks = 0; ks < KS; ks++)
      for (int lane = 0; lane < 32; lane++) {
        const int g = lane >> 2, k = ks * 16 + 2 * (lane & 3);
        uint16_t* o = out.data() + ((size_t(tl) * KS + ks) * 32 + lane) * 8;
        o[0] = r[g][k], o[1] = r[g][k + 1], o[2] = r[g + 8][k], o[3] = r[g + 8][k + 1];
        o[4] = r[g][k + 8], o[5] = r[g][k + 9], o[6] = r[g + 8][k + 8], o[7] = r[g + 8][k + 9];
      }
  }
  return out;
}

#define HC_NT_SWITCH(nt, F) \
  switch (nt) {              \
    case 1: F(1); break;     \
    case 2: F(2); break;     \
    case 3: F(3); break;     \
    case 4: F(4); break;     \
    case 5: F(5); break;     \
    case 6: F(6); break;     \
    case 7: F(7); break;     \
    default: F(8); break;    \
  }

// ---- p12: P2415 hc_pack12: the decode-path HC kernels (M < kHcBigRows, 64-row passes) read a
// lossless 12-bit copy of the down (320 lora rows) and up weights instead of bf16 (−25 % of the bytes every decode step
// reads per module). The prefill paths and the
// base decode kernels keep reading the bf16 copy (both copies stay on the device).
//
// Format (per weight row along K: 10240 values for down, 320 for up). Row base b = max(Emax − 14, 1) (Emax = largest
// exponent field of the row's nonzero values); a bf16 value s·E·m is stored as 12 bits s · c (4) · m (7):
//   c = E − b + 1 for b ≤ E ≤ b + 14, c = 0 for ±0 (sign kept); anything else (E below the window, subnormal) is an
//   exception: c = 0 in the stream and the exact bf16 in a side list (0.01–0.04 % of the values).
// Decode: mini = s<<15 | c<<7 | m is ±0 or a normal bf16 (exponent field c), and mini × 2^(b−1) (mul.rn.bf16x2 with the
// row scale, a power of two: exact) is the original value. b ≤ 128 is required (|w| < 2^16), else the module stays bf16.
// Stream (A fragments in pack_tiles order, words x y z w = rows g, g+8, g, g+8 of the tile): a k-step of a lane is 4 mini
// words M0..M3 whose bits 11..14 and 27..30 are zero; M3's 24 bits fill those gaps → 3 words
//   W0 = M0 | (M3 & 0x000F000F) << 11 · W1 = M1 | (M3 & 0x00F000F0) << 7 · W2 = M2 | (M3 & 0x07000700) << 3 | (M3 & 0x80008000) >> 1
// group = 4 k-steps = 3 uint4 per lane (uint4 v = W_v of the 4 k-steps), 512 B rows (32 lanes):
//   down: [kc 40][tile 20][group 4][v 3][32] (a K2 CTA's 120 KB contiguous) · up: [tile 640][group 5][v 3][32].
// Exceptions: per warp work unit a list of uint32 entries value << 16 | blk << 8 | lane << 3 | elem (sorted by the low
// 16 bits; blk = 4·k-step + tile slot for down, k-step for up). A warp holds 32 entries in registers (one per lane) and
// patches its decoded fragment when the next entry's blk is the current one (a warp-uniform test per fragment).
// The inject rows (4 × 10240) stay bf16 (compact tile of the base). Per element the MMA operands, k-step order, the 40
// K-chunks and every rounding point are those of the base kernels → bitwise equal outputs for every M.

namespace p12 {

constexpr int kDnG = kDnStep / 4, kUpG = kUpKs / 4;                    // groups per K2 CTA (4) / per up tile (5)
constexpr size_t kDnB = size_t(kDnChunks) * 20 * kDnG * 3 * 512;        // 4,915,200 B
constexpr size_t kUpB = size_t(kUpTiles) * kUpG * 3 * 512;              // 4,915,200 B
constexpr int kDnUnits = kDnChunks * kDnWarps, kUpUnits = kUpTiles;     // exception lists: (kc, warp) / up tile
constexpr int kUpPieces = 40;                                           // bulk L2 prefetch pieces of the up copy (K2b)
constexpr size_t al16(size_t x) { return (x + 15) / 16 * 16; }
// uint4 row (lane 0) of (kc, tile, group, v) in the down part / (tile, group, v) in the up part
__host__ __device__ constexpr size_t dn_row(int kc, int tl, int G, int v) {
  return ((size_t(kc) * 20 + tl) * kDnG + G) * 3 + v;
}
__host__ __device__ constexpr size_t up_row(int tl, int G, int v) { return (size_t(tl) * kUpG + G) * 3 + v; }
constexpr size_t kOScD = kDnB + kUpB, kOScU = kOScD + 20 * 8 * 4;       // row scales: per tile 8 × (s_g | s_g+8 << 16)
constexpr size_t kOEoD = al16(kOScU + size_t(kUpTiles) * 8 * 4);        // list offsets (absolute entry indices)
constexpr size_t kOEoU = al16(kOEoD + (kDnUnits + 1) * 4);
constexpr size_t kOEnt = al16(kOEoU + (kUpUnits + 1) * 4);              // entries: down lists, then up lists

// ---- device ------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// bulk prefetch of [p, p + bytes) into L2 (TMA engine; bytes multiple of 16)
__device__ __forceinline__ void l2_bulk(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t comp(const uint4& v, int q) { return q == 0 ? v.x : q == 1 ? v.y : q == 2 ? v.z : v.w; }

// one k-step of a lane: W0..W2 → A fragment (sg / sh: bf16x2 scales of rows g / g+8)
__device__ __forceinline__ uint4 dec(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t sg, uint32_t sh) {
  constexpr uint32_t K = 0x87FF87FFu;
  const uint32_t m3 = ((w0 >> 11) & 0x000F000Fu) | ((w1 >> 7) & 0x00F000F0u) | ((w2 >> 3) & 0x07000700u) |
                      ((w2 << 1) & 0x80008000u);
  return make_uint4(hmul2(w0 & K, sg), hmul2(w1 & K, sh), hmul2(w2 & K, sg), hmul2(m3, sh));
}
__device__ __forceinline__ uint4 dec_q(const uint4 (&p)[3], int q, uint32_t sg, uint32_t sh) {
  return dec(comp(p[0], q), comp(p[1], q), comp(p[2], q), sg, sh);
}
__device__ __forceinline__ void scales(uint32_t x, uint32_t& sg, uint32_t& sh) {
  sg = __byte_perm(x, 0, 0x1010), sh = __byte_perm(x, 0, 0x3232);
}

// A warp's exception list [p, end): entries c0 … c0+31 in registers (lane l holds c0 + l), nk = blk of entry p.
struct Exc {
  const uint32_t* ent;
  int p, end, c0;
  uint32_t r, nk;
  __device__ __forceinline__ void load(const uint32_t* e, int b, int n, int lane) {  // issue the load only
    ent = e, p = c0 = b, end = n;
    r = b + lane < n ? __ldg(e + b + lane) : 0u;
  }
  __device__ __forceinline__ void start() { nk = p < end ? (__shfl_sync(~0u, r, 0) >> 8) & 0xFF : 0x100u; }
  // patch fragment v (block blk) with every entry of blk
  __device__ __forceinline__ void apply(uint4& v, uint32_t blk, int lane) {
    if (nk != blk) return;
    do {
      const uint32_t e = __shfl_sync(~0u, r, p - c0);
      if (int((e >> 3) & 31) == lane) {
        const uint32_t el = e & 7, sh = (el & 1) * 16, km = ~(0xFFFFu << sh), nv = (e >> 16) << sh;
        if ((el >> 1) == 0) v.x = (v.x & km) | nv;
        else if ((el >> 1) == 1) v.y = (v.y & km) | nv;
        else if ((el >> 1) == 2) v.z = (v.z & km) | nv;
        else v.w = (v.w & km) | nv;
      }
      if (++p - c0 == 32 && p < end) c0 = p, r = c0 + lane < end ? __ldg(ent + c0 + lane) : 0u;  // > 32 entries: rare
      nk = p < end ? (__shfl_sync(~0u, r, p - c0) >> 8) & 0xFF : 0x100u;
    } while (nk == blk);
  }
};

// ---- K2: down projection from the packed copy (grid, warps, tiles, xs, MMA order and stores of hc.cu k_down) ---------
// Warp w: slots i = 0..2 ↔ tiles w + 7i; tile 20 (inject, bf16 compact) is slot 2 of warp 6. Two groups in flight.
// Order of the memory traffic of a module (measured, GB10): the DRAM serves open-row streams first, so a small DRAM miss
// issued during a stream waits for its end; the warps' loads are issue-limited (outstanding requests per SM). Hence:
// small tables first, then the bulk L2 prefetch of the slice, then the warps' own loads; dependents launched at half.
template <bool INJ>
__device__ __forceinline__ void dn_load(uint4 (&b)[3][3], const uint4* P, const uint2* Wi, int kc, int w, int lane,
                                        int G) {
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int rt = w + kDnWarps * i;
    if (rt < 20) {
#pragma unroll
      for (int v = 0; v < 3; v++) b[i][v] = __ldcs(P + dn_row(kc, rt, G, v) * 32 + lane);
    } else if (INJ && lane < 16) {
      const int ks = kc * kDnStep + 4 * G;
      const uint2 a0 = __ldcs(Wi + (ks + 0) * 16 + lane), a1 = __ldcs(Wi + (ks + 1) * 16 + lane);
      const uint2 a2 = __ldcs(Wi + (ks + 2) * 16 + lane), a3 = __ldcs(Wi + (ks + 3) * 16 + lane);
      b[i][0] = make_uint4(a0.x, a0.y, a1.x, a1.y), b[i][1] = make_uint4(a2.x, a2.y, a3.x, a3.y);
      b[i][2] = make_uint4(0u, 0u, 0u, 0u);
    } else {
#pragma unroll
      for (int v = 0; v < 3; v++) b[i][v] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

template <int NT, bool INJ>
__global__ void __launch_bounds__(kDnWarps * 32) k_down(const uint4* __restrict__ P, const uint32_t* __restrict__ sc,
                                                         const uint32_t* __restrict__ eo, const uint32_t* __restrict__ ent,
                                                         const uint2* __restrict__ Wi, const bf16* X, const float* rrms,
                                                         const float* g, float* part, int M, int S) {
  extern __shared__ __align__(16) uint32_t xs[];  // xn chunk [NT·8][256 (+8)] bf16
  constexpr int N = INJ ? kHcDown : kHcRank, RT = INJ ? 21 : 20, PF = 2;  // groups in flight per warp
  const int kc = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
  uint32_t sw[3], sg[3], sh[3];  // small loads first (not queued behind the weight stream), used after it is issued
#pragma unroll
  for (int i = 0; i < 3; i++) sw[i] = w + kDnWarps * i < 20 ? __ldg(sc + (w + kDnWarps * i) * 8 + gq) : 0u;
  const int e0 = __ldg(eo + kc * kDnWarps + w), e1 = __ldg(eo + kc * kDnWarps + w + 1);
  // the CTA's 120 KB slice into L2 in one bulk request (TMA): a sequential stream per CTA, ahead of the warps' loads
  if (threadIdx.x == 0) l2_bulk(P + dn_row(kc, 0, 0, 0) * 32, 20 * kDnG * 3 * 512);
  uint4 bf[PF][3][3];
#pragma unroll
  for (int G = 0; G < PF; G++) dn_load<INJ>(bf[G], P, Wi, kc, w, lane, G);
  Exc ex;
  ex.load(ent, e0, e1, lane);
#pragma unroll
  for (int i = 0; i < 3; i++) scales(sw[i], sg[i], sh[i]);
  pdl_wait();
  {  // xn for columns [256·kc, +256) (one stream) of all rows; rows ≥ M are zero (as hc.cu k_down)
    constexpr int RW = kDnWarps, IT = (NT * 8 + RW - 1) / RW;
    const int s = kc / (H / 256), k0 = kc * 256, v = lane;
    float gw[8];
    load8f(g + k0 + 8 * v, gw);
    uint4 xv[IT];
    float rr[IT];
#pragma unroll
    for (int q = 0; q < IT; q++) {
      const int m = w + RW * q;
      xv[q] = make_uint4(0u, 0u, 0u, 0u), rr[q] = 0.f;
      if (m < M) xv[q] = *reinterpret_cast<const uint4*>(X + size_t(m) * D + k0 + 8 * v), rr[q] = rrms[m * kStreams + s];
    }
#pragma unroll
    for (int q = 0; q < IT; q++) {
      const int m = w + RW * q;
      if (m >= NT * 8) continue;
      uint4 o = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) {
        float x[8];
        unpack8(xv[q], x);
#pragma unroll
        for (int e = 0; e < 8; e++) x[e] = hc_norm1(x[e], rr[q], gw[e]);
        o = pack8(x);
      }
      *reinterpret_cast<uint4*>(xs + m * kXsW + 4 * v) = o;
    }
  }
  __syncthreads();
  ex.start();
  float c[3][NT][4] = {};
#pragma unroll
  for (int G = 0; G < kDnG; G++) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int j = 4 * G + q;
      uint4 cur[3];
#pragma unroll
      for (int i = 0; i < 3; i++) {
        const uint4 (&b)[3] = bf[G % PF][i];
        if (w + kDnWarps * i < 20) {
          cur[i] = dec_q(b, q, sg[i], sh[i]);
          ex.apply(cur[i], 4 * j + i, lane);
        } else {  // inject tile (bf16, lanes < 16) or nothing
          const uint4& u = b[q >> 1];
          cur[i] = (q & 1) ? make_uint4(u.z, 0u, u.w, 0u) : make_uint4(u.x, 0u, u.y, 0u);
        }
      }
      if (q == 3 && G + PF < kDnG) dn_load<INJ>(bf[G % PF], P, Wi, kc, w, lane, G + PF);
      // K2b / K3 launch when every CTA is half through its slice: K3's weight loads queue behind the rest of the down
      // stream (earlier they would delay it, later the DRAM would idle before them)
      if (q == 3 && G == 1) pdl_launch();
      uint32_t bb[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        bb[nt][0] = xs[(nt * 8 + gq) * kXsW + j * 8 + tq];
        bb[nt][1] = xs[(nt * 8 + gq) * kXsW + j * 8 + tq + 4];
      }
#pragma unroll
      for (int i = 0; i < 3; i++)
        if (w + kDnWarps * i < RT)
#pragma unroll
          for (int nt = 0; nt < NT; nt++) mma(c[i][nt], cur[i], bb[nt][0], bb[nt][1]);
    }
  }
  float* pk = part + size_t(kc) * S;  // K-chunk stride S ≥ N·M, a multiple of 32 (128-byte lines, see k_reduce)
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int rt = w + kDnWarps * i;
    if (rt >= RT) continue;
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int n = rt * 16 + gq + 8 * h;
        if (n >= N) continue;
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int m = nt * 8 + 2 * tq + e;
          if (m < M) pk[size_t(n) * M + m] = c[i][nt][2 * h + e];
        }
      }
  }
}

// ---- K2b: hc.cu k_down_reduce (same sum order and epilogue) over partials with K-chunk stride S (128-byte aligned) --
// Launched when K2 is half through its slices, CTA c < kUpPieces first sends piece c of the up copy into L2 (bulk, TMA):
// the up stream follows the down stream without waiting for K3's CTAs (they get SM room only as K2 CTAs exit), and
// this grid completes once the pieces are in L2, which is when K3 (waiting for it) needs them. The grid has at least
// kUpPieces CTAs (the extra ones only prefetch). Each warp then discards the 40 L2 lines of partials it read: they are
// dead, and dirty lines would be written to DRAM when evicted (M = 64: 3.3 MB per module). One warp reads a line.
__global__ void __launch_bounds__(256) k_reduce(const float* part, bf16* lora, bf16* inj, int M, int N, int S,
                                                const uint8_t* up) {
  if (threadIdx.x == 0 && blockIdx.x < kUpPieces) l2_bulk(up + size_t(blockIdx.x) * (kUpB / kUpPieces), kUpB / kUpPieces);
  pdl_launch();
  pdl_wait();
  const int idx = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31;
  if (idx - lane >= N * M) return;
  float z = 0.f;
  if (idx < N * M) {
#pragma unroll
    for (int kc = 0; kc < kDnChunks; kc++) z += part[size_t(kc) * S + idx];
  }
  asm volatile("" ::"f"(z));  // every lane has its 40 values before the warp discards the lines
  __syncwarp();
  for (int kc = lane; kc < kDnChunks; kc += 32)
    asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(part + size_t(kc) * S + idx - lane) : "memory");
  if (idx >= N * M) return;
  const int n = idx / M, m = idx - n * M;
  const float zb = bfr(z);
  if (n < kHcRank) {
    const float x = zb * 0.25f;
    lora[m * kHcRank + n] = __float2bfloat16_rn(x * sigm(x));
  } else if (inj) {
    inj[m * kStreams + n - kHcRank] = __float2bfloat16_rn(zb);
  }
}

// ---- K3: up projection + gate mix from the packed copy (hc.cu k_up after the weight prologue) ------------------------
// The tile's 20 fragments (in L2 or on their way: K2b's prefetch) are decoded and patched before the dependency wait.
template <int NT, int WU = kUpWarps>
__global__ void __launch_bounds__(WU * 32) k_up(const uint4* __restrict__ P, const uint32_t* __restrict__ sc,
                                               const uint32_t* __restrict__ eo, const uint32_t* __restrict__ ent,
                                               const bf16* lora, const bf16* X, const float* rrms, const float* g,
                                               bf16* u, int M) {
  extern __shared__ __align__(16) uint32_t ls[];  // lora rows of one pass [NG·8][320 (+8)] bf16
  constexpr int NG = NT < 4 ? NT : 4;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
  const int j = blockIdx.x * WU + w, e = gq >> 2, h = 4 * j + (gq & 3);
  uint4 a[kUpKs];
  {
    const uint32_t sw = __ldg(sc + j * 8 + gq);
    const int e0 = __ldg(eo + j), e1 = __ldg(eo + j + 1);
    uint4 pw[kUpG][3];
#pragma unroll
    for (int G = 0; G < kUpG; G++)
#pragma unroll
      for (int v = 0; v < 3; v++) pw[G][v] = __ldcs(P + up_row(j, G, v) * 32 + lane);
    uint32_t sg, sh;
    scales(sw, sg, sh);
    Exc ex;
    ex.load(ent, e0, e1, lane);
    ex.start();
#pragma unroll
    for (int ks = 0; ks < kUpKs; ks++) {
      a[ks] = dec_q(pw[ks >> 2], ks & 3, sg, sh);
      ex.apply(a[ks], ks, lane);
    }
  }
  // xn of the first pass before the wait: X' and rrms are K1's, which completed before K2 passed its wait, and K3 is
  // launched only after K2 triggers (after that wait) → read from L2 (ld.cg); lora (K2b) only after the wait
  float gw[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; s++) gw[s] = g[s * H + h];
  float xn0[NG][kStreams];
#pragma unroll
  for (int nt = 0; nt < NG; nt++) {
    const int m = nt * 8 + 2 * tq + e;
#pragma unroll
    for (int s = 0; s < kStreams; s++)
      xn0[nt][s] = m < M ? hc_norm1(b2f(__ldcg(X + size_t(m) * D + s * H + h)), __ldcg(rrms + m * kStreams + s), gw[s])
                         : 0.f;
  }
  pdl_wait();
#pragma unroll
  for (int p0 = 0; p0 < NT; p0 += NG) {
    float xn[NG][kStreams];
#pragma unroll
    for (int nt = 0; nt < NG; nt++) {
      const int m = (p0 + nt) * 8 + 2 * tq + e;
#pragma unroll
      for (int s = 0; s < kStreams; s++)
        xn[nt][s] = p0 == 0 ? xn0[nt][s]
                            : m < M ? hc_norm1(b2f(X[size_t(m) * D + s * H + h]), rrms[m * kStreams + s], gw[s]) : 0.f;
    }
    if (p0) __syncthreads();
    for (int i = threadIdx.x; i < NG * 8 * 40; i += WU * 32) {
      const int r = i / 40, v = i - r * 40, m = p0 * 8 + r;
      uint4 o = make_uint4(0u, 0u, 0u, 0u);
      if (m < M) o = *reinterpret_cast<const uint4*>(lora + m * kHcRank + 8 * v);
      *reinterpret_cast<uint4*>(ls + r * kLsW + 4 * v) = o;
    }
    __syncthreads();
    float c[NG][4] = {};
#pragma unroll
    for (int ks = 0; ks < kUpKs; ks++)
#pragma unroll
      for (int nt = 0; nt < NG; nt++)
        if (p0 + nt < NT)
          mma(c[nt], a[ks], ls[(nt * 8 + gq) * kLsW + ks * 8 + tq], ls[(nt * 8 + gq) * kLsW + ks * 8 + tq + 4]);
#pragma unroll
    for (int nt = 0; nt < NG; nt++) {
      const float pa = __shfl_xor_sync(~0u, e ? c[nt][0] : c[nt][1], 16);
      const float pb = __shfl_xor_sync(~0u, e ? c[nt][2] : c[nt][3], 16);
      const float G[4] = {e ? pa : c[nt][0], e ? c[nt][1] : pa, e ? pb : c[nt][2], e ? c[nt][3] : pb};
      const int m = (p0 + nt) * 8 + 2 * tq + e;
      if (m >= M) continue;
      float acc = 0.f;
#pragma unroll
      for (int s = 0; s < kStreams; s++) acc = __fmaf_rn(sigm(bfr(G[s])), xn[nt][s], acc);
      u[size_t(m) * H + h] = __float2bfloat16_rn(acc * 0.25f);
    }
  }
}

// ---- upload check: decode every fragment as the kernels do and compare with the bf16 copy ----------------------------
// grid kDnChunks + kUpTiles / 4 CTAs × 128 threads: CTA < 40 = down chunk kc (warps 0..3 walk the 7 (kc, w) units),
// else 4 up tiles. bad[0] += differing fragments, bad[1] += lists not consumed to their end.
__global__ void __launch_bounds__(128) k_verify(const uint8_t* pk, const uint4* Wd, const uint4* Wu, unsigned* bad) {
  const uint4* P = reinterpret_cast<const uint4*>(pk);
  const uint32_t *scd = reinterpret_cast<const uint32_t*>(pk + kOScD), *scu = reinterpret_cast<const uint32_t*>(pk + kOScU);
  const uint32_t *eod = reinterpret_cast<const uint32_t*>(pk + kOEoD), *eou = reinterpret_cast<const uint32_t*>(pk + kOEoU);
  const uint32_t* ent = reinterpret_cast<const uint32_t*>(pk + kOEnt);
  const int w4 = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2;
  unsigned nb = 0, nl = 0;
  if (blockIdx.x < kDnChunks) {
    const int kc = blockIdx.x;
    for (int w = w4; w < kDnWarps; w += 4) {
      Exc ex;
      ex.load(ent, eod[kc * kDnWarps + w], eod[kc * kDnWarps + w + 1], lane);
      ex.start();
      uint32_t sg[3], sh[3];
      for (int i = 0; i < 3; i++) scales(w + kDnWarps * i < 20 ? scd[(w + kDnWarps * i) * 8 + gq] : 0u, sg[i], sh[i]);
      for (int G = 0; G < kDnG; G++) {
        uint4 b[3][3];
        dn_load<false>(b, P, nullptr, kc, w, lane, G);
        for (int q = 0; q < 4; q++)
          for (int i = 0; i < 3; i++) {
            const int rt = w + kDnWarps * i;
            if (rt >= 20) continue;
            uint4 v = dec_q(b[i], q, sg[i], sh[i]);
            ex.apply(v, 4 * (4 * G + q) + i, lane);
            const uint4 r = Wd[(size_t(rt) * kDnKs + kc * kDnStep + 4 * G + q) * 32 + lane];
            nb += v.x != r.x || v.y != r.y || v.z != r.z || v.w != r.w;
          }
      }
      nl += lane == 0 && ex.p != ex.end;
    }
  } else {
    const int j = (blockIdx.x - kDnChunks) * 4 + w4;
    Exc ex;
    ex.load(ent, eou[j], eou[j + 1], lane);
    ex.start();
    uint32_t sg, sh;
    scales(scu[j * 8 + gq], sg, sh);
    for (int G = 0; G < kUpG; G++) {
      uint4 b[3];
      for (int v = 0; v < 3; v++) b[v] = P[kDnB / 16 + up_row(j, G, v) * 32 + lane];
      for (int q = 0; q < 4; q++) {
        const int ks = 4 * G + q;
        uint4 v = dec_q(b, q, sg, sh);
        ex.apply(v, ks, lane);
        const uint4 r = Wu[(size_t(j) * kUpKs + ks) * 32 + lane];
        nb += v.x != r.x || v.y != r.y || v.z != r.z || v.w != r.w;
      }
    }
    nl += lane == 0 && ex.p != ex.end;
  }
  if (nb) atomicAdd(bad, nb);
  if (nl) atomicAdd(bad + 1, nl);
}

// ---- host: packing ---------------------------------------------------------------------------------------------------
struct Stats {
  int modules = 0, bf16_modules = 0;
  long long values = 0, exc = 0;
  int max_dn_list = 0, max_up_list = 0;
} g_st;

inline int row_base(const uint16_t* r, int K, int stride) {
  int mx = 0;
  for (int k = 0; k < K; k++) {
    const uint16_t v = r[size_t(k) * stride];
    if (v & 0x7FFF) mx = std::max(mx, (v >> 7) & 0xFF);
  }
  return std::max(mx - 14, 1);
}

// tiles of bf16 fragments t ([tile][ks][lane][8], pack_tiles), row bases base[tile·16 + r] → stream words + exceptions.
// at(tile, ks, v) → uint4 row of the k-step's group; unit(tile, ks) → list; blk(tile, ks) → block id.
template <class At, class Unit, class Blk>
void pack_part(const std::vector<uint16_t>& t, int tiles, int KS, const std::vector<int>& base, uint32_t* out, At at,
               Unit unit, Blk blk, std::vector<std::vector<uint32_t>>& lists, long long& nexc) {
  for (int tl = 0; tl < tiles; tl++)
    for (int ks = 0; ks < KS; ks++) {
      const int q = ks & 3;
      auto& L = lists[unit(tl, ks)];
      for (int lane = 0; lane < 32; lane++) {
        const uint16_t* o = t.data() + ((size_t(tl) * KS + ks) * 32 + lane) * 8;
        const int g = lane >> 2;
        uint32_t Mw[4];
        for (int wd = 0; wd < 4; wd++) {
          const int b = base[tl * 16 + g + 8 * (wd & 1)];
          uint32_t mm = 0;
          for (int hh = 0; hh < 2; hh++) {
            const uint16_t v = o[2 * wd + hh];
            const int E = (v >> 7) & 0xFF;
            uint32_t mini;
            if (E == 0 && (v & 0x7F) == 0) {
              mini = v & 0x8000u;
            } else if (E >= b && E <= b + 14) {
              mini = (v & 0x807Fu) | uint32_t(E - b + 1) << 7;
            } else {
              mini = v & 0x8000u;
              L.push_back(uint32_t(v) << 16 | uint32_t(blk(tl, ks)) << 8 | uint32_t(lane) << 3 | uint32_t(2 * wd + hh));
              nexc++;
            }
            mm |= mini << (16 * hh);
          }
          Mw[wd] = mm;
        }
        const uint32_t m3 = Mw[3];
        const uint32_t W[3] = {Mw[0] | (m3 & 0x000F000Fu) << 11, Mw[1] | (m3 & 0x00F000F0u) << 7,
                               Mw[2] | (m3 & 0x07000700u) << 3 | (m3 & 0x80008000u) >> 1};
        for (int v = 0; v < 3; v++) out[(at(tl, ks, v) * 32 + lane) * 4 + q] = W[v];
      }
    }
}

unsigned* g_bad = nullptr;  // device counters of k_verify

// 12-bit copy of a module (dn: [320, 10240] rows, up: [10240, 320] rows, row-major bf16; td / tu: their bf16 fragment
// tiles as uploaded; Wd / Wu: the device bf16 copies) → device block, checked bit-exact on the device; nullptr if a row
// does not fit (b > 128: the module stays on the bf16 kernels).
void* pack(const uint16_t* dn, const uint16_t* up, const std::vector<uint16_t>& td, const std::vector<uint16_t>& tu,
           const void* Wd, const void* Wu) {
  std::vector<int> bd(20 * 16), bu(size_t(kUpTiles) * 16);
  bool ok = true;
  for (int r = 0; r < kHcRank; r++) bd[r] = row_base(dn + size_t(r) * D, D, 1);
  for (int tl = 0; tl < kUpTiles; tl++)
    for (int r = 0; r < 16; r++) bu[tl * 16 + r] = row_base(up + size_t((r >> 2) * H + 4 * tl + (r & 3)) * kHcRank, kHcRank, 1);
  for (int b : bd) ok &= b <= 128;
  for (int b : bu) ok &= b <= 128;
  g_st.modules++;
  if (!ok) {
    g_st.bf16_modules++;
    qlog::warn("hc", "P2415: row with exponent out of range → bf16 kernel for this module");
    return nullptr;
  }
  std::vector<uint32_t> head(kOEnt / 4, 0u);
  std::vector<std::vector<uint32_t>> ld(kDnUnits), lu(kUpUnits);
  long long nexc = 0;
  pack_part(td, 20, kDnKs, bd, head.data(),
            [](int tl, int ks, int v) { return dn_row(ks / kDnStep, tl, (ks % kDnStep) / 4, v); },
            [](int tl, int ks) { return (ks / kDnStep) * kDnWarps + tl % kDnWarps; },
            [](int tl, int ks) { return 4 * (ks % kDnStep) + tl / kDnWarps; }, ld, nexc);
  pack_part(tu, kUpTiles, kUpKs, bu, head.data() + kDnB / 4,
            [](int tl, int ks, int v) { return up_row(tl, ks / 4, v); }, [](int tl, int) { return tl; },
            [](int, int ks) { return ks; }, lu, nexc);
  auto sct = [&](const std::vector<int>& b, int tiles, uint32_t* o) {
    for (int tl = 0; tl < tiles; tl++)
      for (int g = 0; g < 8; g++)
        o[tl * 8 + g] = uint32_t(b[tl * 16 + g] + 126) << 7 | uint32_t(b[tl * 16 + g + 8] + 126) << 23;
  };
  sct(bd, 20, head.data() + kOScD / 4);
  sct(bu, kUpTiles, head.data() + kOScU / 4);
  std::vector<uint32_t> ent;
  auto lists = [&](std::vector<std::vector<uint32_t>>& L, uint32_t* off, int& mx) {
    for (size_t i = 0; i < L.size(); i++) {
      std::sort(L[i].begin(), L[i].end(), [](uint32_t a, uint32_t b) { return (a & 0xFFFF) < (b & 0xFFFF); });
      off[i] = uint32_t(ent.size());
      ent.insert(ent.end(), L[i].begin(), L[i].end());
      mx = std::max(mx, int(L[i].size()));
    }
    off[L.size()] = uint32_t(ent.size());
  };
  int mxd = 0, mxu = 0;
  lists(ld, head.data() + kOEoD / 4, mxd);
  lists(lu, head.data() + kOEoU / 4, mxu);
  uint8_t* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, kOEnt + ent.size() * 4 + 16));
  CUDA_CHECK(cudaMemcpy(d, head.data(), kOEnt, cudaMemcpyHostToDevice));
  if (!ent.empty()) CUDA_CHECK(cudaMemcpy(d + kOEnt, ent.data(), ent.size() * 4, cudaMemcpyHostToDevice));
  if (!g_bad) CUDA_CHECK(cudaMalloc(&g_bad, 8));
  CUDA_CHECK(cudaMemset(g_bad, 0, 8));
  k_verify<<<kDnChunks + kUpTiles / 4, 128>>>(d, static_cast<const uint4*>(Wd), static_cast<const uint4*>(Wu), g_bad);
  unsigned bad[2];
  CUDA_CHECK(cudaMemcpy(bad, g_bad, 8, cudaMemcpyDeviceToHost));
  if (bad[0] || bad[1]) qlog::fail("hc", "P2415: 12-bit decode ≠ bf16 (fragments %u · lists %u)", bad[0], bad[1]);
  g_st.values += 2LL * kHcRank * D, g_st.exc += nexc;
  g_st.max_dn_list = std::max(g_st.max_dn_list, mxd), g_st.max_up_list = std::max(g_st.max_up_list, mxu);
  return d;
}

// ---- host: decode pass with the packed kernels (hc_combine_mix, M < kHcBigRows) --------------------------------------
void down(const HcW& w, const uint2* Wi, const bf16* x, float* part, int mc, int nt, int S, cudaStream_t s) {
  const uint8_t* b = static_cast<const uint8_t*>(w.pk);
  const uint4* P = reinterpret_cast<const uint4*>(b);
  const uint32_t *sc = reinterpret_cast<const uint32_t*>(b + kOScD), *eo = reinterpret_cast<const uint32_t*>(b + kOEoD),
                 *ent = reinterpret_cast<const uint32_t*>(b + kOEnt);
#define HC_P12D(NT)                                                                                              \
  if (w.inject)                                                                                                   \
    launch(k_down<NT, true>, dim3(kDnChunks), dim3(kDnWarps * 32), size_t(NT) * 8 * kXsW * 4, s, true, P, sc, eo, \
           ent, Wi, x, (const float*)g_ws.rrms, w.norm, part, mc, S);                                                \
  else                                                                                                            \
    launch(k_down<NT, false>, dim3(kDnChunks), dim3(kDnWarps * 32), size_t(NT) * 8 * kXsW * 4, s, true, P, sc, eo, \
           ent, Wi, x, (const float*)g_ws.rrms, w.norm, part, mc, S);
  HC_NT_SWITCH(nt, HC_P12D)
#undef HC_P12D
}

void up(const HcW& w, const bf16* lora, const bf16* x, bf16* u, int mc, int nt, cudaStream_t s) {
  const uint8_t* b = static_cast<const uint8_t*>(w.pk);
  const uint4* P = reinterpret_cast<const uint4*>(b + kDnB);
  const uint32_t *sc = reinterpret_cast<const uint32_t*>(b + kOScU), *eo = reinterpret_cast<const uint32_t*>(b + kOEoU),
                 *ent = reinterpret_cast<const uint32_t*>(b + kOEnt);
#define HC_P12U(NT)                                                                                              \
  launch(k_up<NT>, dim3(kUpTiles / kUpWarps), dim3(kUpWarps * 32), size_t(NT < 4 ? NT : 4) * 8 * kLsW * 4, s, true, \
         P, sc, eo, ent, lora, x, (const float*)g_ws.rrms, w.norm, u, mc);
  HC_NT_SWITCH(nt, HC_P12U)
#undef HC_P12U
}

}  // namespace p12

// ---- entries ----
// norm fp32 [S·H]; dn bf16 bits [r][S·H] (the LoRA down rows), inj [S][S·H] (inject only), upw [S·H][r]; pack12: P2415
HcW upload(const float* norm, const uint16_t* dn, const uint16_t* inj_w, const uint16_t* upw, bool inject, bool pack12) {
  if (!g_ws.part) {  // once per process, sized for kHcMaxRows (no allocation inside forward calls)
    CUDA_CHECK(cudaMalloc(&g_ws.rrms, sizeof(float) * kHcMaxRows * kStreams));
    CUDA_CHECK(cudaMalloc(&g_ws.part, sizeof(float) * kDnChunks * kHcDown * kChunkM));
    CUDA_CHECK(cudaMalloc(&g_ws.lora, sizeof(bf16) * kHcMaxRows * kHcRank));
    auto big = [](auto k, int bytes) { CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)); };
#define HC_DS(WM, NJ) big(pre::k_down<WM, NJ, true>, pre::down_smem<WM>()), big(pre::k_down<WM, NJ, false>, pre::down_smem<WM>());
    HC_DS(1, 4) HC_DS(2, 4) HC_DS(4, 4)
#undef HC_DS
    big(pre::k_up, pre::kUbSmem);
  }
  HcW w;
  w.inject = inject;
  w.norm = to_dev<float>(norm, sizeof(float) * D);
  std::vector<uint16_t> td;
  {
    const uint16_t* p = dn;
    auto& t = td = pack_tiles(20, D, [&](int tl, int r) { return p + size_t(tl * 16 + r) * D; });
    size_t main = t.size() * 2, extra = 0;
    std::vector<uint16_t> inj;
    if (inject) {  // compact tile: lanes 0..15 (row g < 4) × cols 16ks + 2t + {0, 1, 8, 9}
      const uint16_t* q = inj_w;
      inj.resize(size_t(kDnKs) * 16 * 4);
      for (int ks = 0; ks < kDnKs; ks++)
        for (int lane = 0; lane < 16; lane++) {
          const int g = lane >> 2, k = ks * 16 + 2 * (lane & 3);
          uint16_t* o = inj.data() + (size_t(ks) * 16 + lane) * 4;
          o[0] = q[size_t(g) * D + k], o[1] = q[size_t(g) * D + k + 1];
          o[2] = q[size_t(g) * D + k + 8], o[3] = q[size_t(g) * D + k + 9];
        }
      extra = inj.size() * 2;
    }
    uint8_t* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, main + extra));
    CUDA_CHECK(cudaMemcpy(d, t.data(), main, cudaMemcpyHostToDevice));
    if (extra) CUDA_CHECK(cudaMemcpy(d + main, inj.data(), extra, cudaMemcpyHostToDevice));
    w.down = d;
  }
  std::vector<uint16_t> tu;
  {
    const uint16_t* p = upw;
    auto& t = tu = pack_tiles(kUpTiles, kHcRank, [&](int tl, int r) {
      return p + size_t((r >> 2) * H + 4 * tl + (r & 3)) * kHcRank;
    });
    w.up = to_dev<uint8_t>(t.data(), t.size() * 2);
  }
  if (pack12)  // P2415: 12-bit copy for the decode kernels, checked against w.down / w.up
    w.pk = p12::pack(dn, upw, td, tu, w.down, w.up);
  return w;
}

size_t pack_bytes(const HcW& w) {
  if (!w.pk) return 0;
  uint32_t n = 0;  // entries = last up list offset
  CUDA_CHECK(cudaMemcpy(&n, static_cast<const uint8_t*>(w.pk) + p12::kOEoU + p12::kUpUnits * 4, 4, cudaMemcpyDeviceToHost));
  return p12::kOEnt + size_t(n) * 4;
}

std::string pack_stats() {
  const auto& s = p12::g_st;
  char b[256];
  std::snprintf(b, sizeof b, "modules %d (bf16 %d) · values %lld · exceptions %lld (%.4f%%) · longest list down %d up %d",
                s.modules, s.bf16_modules, s.values, s.exc, s.values ? 100.0 * s.exc / s.values : 0.0, s.max_dn_list,
                s.max_up_list);
  return b;
}

// fused: P2414 hc_fused_prefill · pack12: P2415 hc_pack12 · after_ar_pdl: P2416 hc_after_ar_pdl
void combine_mix(const HcW& w, bf16* X, const bf16* bo, const bf16* inj_prev, bf16* u, bf16* inj_out, int M,
                 cudaStream_t s, bool fused, bool pack12, bool after_ar_pdl) {
  const int N = w.inject ? kHcDown : kHcRank;
  const uint4* Wd = reinterpret_cast<const uint4*>(w.down);
  const uint2* Wi = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(w.down) + size_t(20) * kDnKs * 512);
  const uint4* Wu = reinterpret_cast<const uint4*>(w.up);
  if (M >= kHcBigRows) {  // prefill: combine over all rows, then the large-M down and up kernels (same per-row values)
    if (M > kHcMaxRows) qlog::fail("hc", "M %d > %d", M, kHcMaxRows);
    if (fused) return p3::run(w, Wd, Wi, Wu, X, bo, inj_prev, u, inj_out, M, s);
    launch(k_combine, dim3(kStreams, M), dim3(320), 0, s, false, X, bo, bo && inj_prev ? inj_prev : nullptr, g_ws.rrms);
    const int wm = cdiv(M, 128) * 3 >= 96 ? 4 : cdiv(M, 64) * 3 >= 96 ? 2 : 1;  // rows per CTA 32·wm
#define HC_DB(WM, NJ)                                                                                            \
  if (w.inject)                                                                                                   \
    pre::k_down<WM, NJ, true><<<cdiv(M, 32 * WM) * 3, 512 * WM / NJ, pre::down_smem<WM>(), s>>>(                  \
        Wd, Wi, X, g_ws.rrms, w.norm, g_ws.lora, inj_out, M);                                                     \
  else                                                                                                            \
    pre::k_down<WM, NJ, false><<<cdiv(M, 32 * WM) * 3, 512 * WM / NJ, pre::down_smem<WM>(), s>>>(                 \
        Wd, Wi, X, g_ws.rrms, w.norm, g_ws.lora, nullptr, M);
    if (wm == 4) { HC_DB(4, 4) } else if (wm == 2) { HC_DB(2, 4) } else { HC_DB(1, 4) }
#undef HC_DB
    // 3 row ranges per hidden group: 240 CTAs = 5 full waves on 48 SMs (one CTA per SM), weights loaded once per CTA
    const int chunks = cdiv(M, pre::kUbRows), nch = cdiv(chunks, std::min(3, chunks));
    pre::k_up<<<pre::kUbGroups * cdiv(chunks, nch), pre::kUbW * 32, pre::kUbSmem, s>>>(Wu, g_ws.lora, X, g_ws.rrms,
                                                                                      w.norm, u, M, nch);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const bool pk = w.pk && pack12;  // P2415: down / up read the 12-bit copy
  for (int m0 = 0; m0 < M; m0 += kChunkM) {
    const int mc = std::min(kChunkM, M - m0), nt = cdiv(mc, 8);
    bf16* x = X + size_t(m0) * D;
    // P2416 hc_after_ar_pdl: K1 as a programmatic dependent — behind an RDMA all-reduce (which lets dependents launch
    // at its start) K1 waits in place and K2 already streams its weights into L2 while the GPU idles on the network
    launch(k_combine, dim3(kStreams, mc), dim3(320), 0, s, after_ar_pdl, x,
           bo ? bo + size_t(m0) * H : nullptr, bo && inj_prev ? inj_prev + m0 * kStreams : nullptr, g_ws.rrms);
    if (pk) {
      const int S = cdiv(N * mc, 32) * 32;  // partials: K-chunk stride in whole 128-byte lines (≤ the workspace's)
      p12::down(w, Wi, x, g_ws.part, mc, nt, S, s);
      launch(p12::k_reduce, dim3(std::max(cdiv(N * mc, 256), p12::kUpPieces)), dim3(256), 0, s, true,
             (const float*)g_ws.part, g_ws.lora + size_t(m0) * kHcRank, inj_out ? inj_out + m0 * kStreams : nullptr, mc,
             N, S, (const uint8_t*)w.pk + p12::kDnB);
      p12::up(w, g_ws.lora + size_t(m0) * kHcRank, x, u + size_t(m0) * H, mc, nt, s);
      continue;
    }
#define HC_DOWN(NT)                                                                                              \
  if (w.inject)                                                                                                   \
    launch(k_down<NT, true>, dim3(kDnChunks), dim3(kDnWarps * 32), size_t(NT) * 8 * kXsW * 4, s, true, Wd, Wi,    \
           (const bf16*)x, (const float*)g_ws.rrms, w.norm, g_ws.part, mc);                                       \
  else                                                                                                            \
    launch(k_down<NT, false>, dim3(kDnChunks), dim3(kDnWarps * 32), size_t(NT) * 8 * kXsW * 4, s, true, Wd, Wi,   \
           (const bf16*)x, (const float*)g_ws.rrms, w.norm, g_ws.part, mc);
    HC_NT_SWITCH(nt, HC_DOWN)
#undef HC_DOWN
    launch(k_down_reduce, dim3(cdiv(N * mc, 256)), dim3(256), 0, s, true, (const float*)g_ws.part,
           g_ws.lora + size_t(m0) * kHcRank, inj_out ? inj_out + m0 * kStreams : nullptr, mc, N);
#define HC_UP(NT)                                                                                                \
  launch(k_up<NT>, dim3(kUpTiles / kUpWarps), dim3(kUpWarps * 32), size_t(NT < 4 ? NT : 4) * 8 * kLsW * 4, s, true, Wu, \
         (const bf16*)g_ws.lora + size_t(m0) * kHcRank,                                                          \
         (const bf16*)x, (const float*)g_ws.rrms, w.norm, u + size_t(m0) * H, mc);
    HC_NT_SWITCH(nt, HC_UP)
#undef HC_UP
  }
}

void combine(bf16* X, const bf16* bo, const bf16* inj, int M, cudaStream_t s) {
  if (M > 0) launch(k_combine, dim3(kStreams, M), dim3(320), 0, s, false, X, bo, inj, (float*)nullptr);
}

void expand(const bf16* x0, bf16* X, int M, cudaStream_t s) {
  if (M > 0) k_expand<<<M, 320, 0, s>>>(x0, X);
}

}  // namespace
}  // namespace PLUS_NS::hclib
