// dsk.cu — kernels of the common DSpark drafter library (contract: dsk.h). From Inkling's DSpark kernels
// (models/inkling-2-small kernels/dspark), every size an argument: norms over any hidden (one CTA a row), the block
// attention for any block × group ≤ 64 query rows with a causal / sliding-window mask per row, the vanilla Markov
// head's pieces. Fixed reduction orders throughout (no atomics): deterministic, batch-invariant.
#include <cuda_fp8.h>

#include <cfloat>
#include <climits>
#include <cmath>

#include "core/log.h"
#include "kernels/dsk/dsk.h"
#include "kernels/misc/p380_pdl.cuh"

namespace PLUS_NS {
namespace dsk {
namespace {

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// block sum (fixed order: warp xor tree, then the warps in order); every thread gets the sum
__device__ __forceinline__ float block_sum(float v, float* sm /*[32]*/) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
  __syncthreads();
  if (l == 0) sm[w] = v;
  __syncthreads();
  float a = 0.f;
  for (int i = 0; i < nw; i++) a += sm[i];
  return a;
}
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float2 x = __bfloat1622float2(p[k]);
    f[2 * k] = x.x, f[2 * k + 1] = x.y;
  }
}

// ---- norms: one CTA a row, 256 threads, 8 elements a vector ---------------------------------------------------------
constexpr int kNT = 256;
// y = bf16(bf16(x · r) · w), r = rsqrt(Σ x² / n + eps) of the row (x: bf16 values)
__device__ __forceinline__ void norm_row(const bf16* x, int n, const bf16* w, float eps, bf16* y, float* sm) {
  float ss = 0.f;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float v[8];
    unpack8(*reinterpret_cast<const uint4*>(x + c), v);
#pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(v[e], v[e], ss);
  }
  const float r = rsqrtf(block_sum(ss, sm) / float(n) + eps);
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
    float v[8], wv[8];
    unpack8(*reinterpret_cast<const uint4*>(x + c), v);
    unpack8(*reinterpret_cast<const uint4*>(w + c), wv);
    uint4 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int k = 0; k < 4; k++)
      p[k] = __floats2bfloat162_rn(rbf(v[2 * k] * r) * wv[2 * k], rbf(v[2 * k + 1] * r) * wv[2 * k + 1]);
    *reinterpret_cast<uint4*>(y + c) = u;
  }
}
template <bool PDL>
__global__ void __launch_bounds__(kNT) k_rms_rows(const bf16* __restrict__ x, long long ldx, int n,
                                                  const bf16* __restrict__ w, float eps, bf16* y, long long ldy) {
  if constexpr (PDL) p380::enter();
  __shared__ float sm[32];
  norm_row(x + blockIdx.x * ldx, n, w, eps, y + blockIdx.x * ldy, sm);
}
template <bool PDL>
__global__ void __launch_bounds__(kNT) k_embed_block(const bf16* __restrict__ anchor, const bf16* __restrict__ mask,
                                                     int block, int n, const bf16* __restrict__ w, float eps, bf16* res,
                                                     bf16* h) {
  if constexpr (PDL) p380::enter();
  __shared__ float sm[32];
  const int m = blockIdx.x, b = m / block, j = m % block;
  const bf16* src = j == 0 ? anchor + size_t(b) * n : mask;
  bf16* r = res + size_t(m) * n;
  for (int c = threadIdx.x * 8; c < n; c += kNT * 8)
    *reinterpret_cast<uint4*>(r + c) = *reinterpret_cast<const uint4*>(src + c);
  norm_row(src, n, w, eps, h + size_t(m) * n, sm);
}
template <bool PDL>
__global__ void __launch_bounds__(kNT) k_add_norm(bf16* res, const bf16* __restrict__ x, int n,
                                                  const bf16* __restrict__ w, float eps, bf16* h) {
  if constexpr (PDL) p380::enter();
  __shared__ float sm[32];
  bf16* r = res + size_t(blockIdx.x) * n;
  if (x) {
    const bf16* xr = x + size_t(blockIdx.x) * n;
    for (int c = threadIdx.x * 8; c < n; c += kNT * 8) {
      float a[8], v[8];
      unpack8(*reinterpret_cast<const uint4*>(r + c), a);
      unpack8(*reinterpret_cast<const uint4*>(xr + c), v);
      uint4 u;
      __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
      for (int k = 0; k < 4; k++) p[k] = __floats2bfloat162_rn(a[2 * k] + v[2 * k], a[2 * k + 1] + v[2 * k + 1]);
      *reinterpret_cast<uint4*>(r + c) = u;
    }
    __syncthreads();  // (the same thread reads its own elements back: the barrier only orders the block_sum below)
  }
  norm_row(r, n, w, eps, h + size_t(blockIdx.x) * n, sm);
}

// ---- per-head RMSNorm + RoPE (one warp a head: lane holds dims lane, lane + 32 | lane + 64, lane + 96) ---------------
__device__ __forceinline__ void put(bf16* y, int i, float v) { y[i] = __float2bfloat16_rn(v); }
__device__ __forceinline__ void put(__nv_fp8_storage_t* y, int i, float v) {
  y[i] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}
// q / k head: bf16(bf16(x · r) · w) (vLLM rms_norm), then neox RoPE in fp32 → y (bf16 or e4m3, one rounding)
template <typename T>
__device__ __forceinline__ void head_norm_rope(const bf16* x, const bf16* w, float eps, const float* inv,
                                               long long pos, T* y) {
  const int l = threadIdx.x & 31;
  float v[4], ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) v[k] = b2f(x[l + 32 * k]), ss = fmaf(v[k], v[k], ss);
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss / 128.f + eps);
#pragma unroll
  for (int k = 0; k < 4; k++) v[k] = rbf(rbf(v[k] * r) * b2f(w[l + 32 * k]));
  __syncwarp();  // (in place: every lane read its values before any writes)
#pragma unroll
  for (int k = 0; k < 2; k++) {  // pairs (i, i + 64), i = lane + 32k
    const int i = l + 32 * k;
    const float ang = float(pos) * inv[i];
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float x1 = v[k], x2 = v[k + 2];
    put(y, i, x1 * cs - x2 * sn);
    put(y, i + 64, x2 * cs + x1 * sn);
  }
}
__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ void copy_head(const bf16* x, bf16* y) {
  const int l = threadIdx.x & 31;
  reinterpret_cast<uint2*>(y)[l] = reinterpret_cast<const uint2*>(x)[l];
}
__device__ __forceinline__ void copy_head(const bf16* x, uint8_t* y) {  // bf16 → e4m3 (exact bf16 → fp32 first)
  const int l = threadIdx.x & 31;
  const uint2 u = reinterpret_cast<const uint2*>(x)[l];
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  reinterpret_cast<uint32_t*>(y)[l] = fp8x4(a.x, a.y, b.x, b.y);
}
// four e4m3 (bytes 0 … 3) → bf16 pairs (exact)
__device__ __forceinline__ uint2 fp8x4_bf16(uint32_t w) {
  uint32_t h0, h1;
  asm("{.reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;}\n"
      : "=r"(h0), "=r"(h1)
      : "r"(w));
  const float2 a = __half22float2(*reinterpret_cast<__half2*>(&h0));
  const float2 b = __half22float2(*reinterpret_cast<__half2*>(&h1));
  __nv_bfloat162 x = __floats2bfloat162_rn(a.x, a.y), y = __floats2bfloat162_rn(b.x, b.y);
  return make_uint2(*reinterpret_cast<uint32_t*>(&x), *reinterpret_cast<uint32_t*>(&y));
}
// a k head (norm + rope) and its v head into a cache row
__device__ __forceinline__ void put_kv(const Caches& c, int h, const bf16* xk, const bf16* xv, const bf16* kn,
                                       float eps, const float* inv, long long pos, uint8_t* row) {
  if (c.kf8) head_norm_rope(xk, kn, eps, inv, pos, reinterpret_cast<__nv_fp8_storage_t*>(row) + h * 128);
  else head_norm_rope(xk, kn, eps, inv, pos, reinterpret_cast<bf16*>(row) + h * 128);
  uint8_t* v = row + c.voff();
  if (c.vf8) copy_head(xv, v + h * 128);
  else copy_head(xv, reinterpret_cast<bf16*>(v) + h * 128);
}
// grid (block · B, nqh + kvh), one warp: q head (norm + rope in place) or k head (norm + rope → cache) + v head
template <bool PDL>
__global__ void k_qk_block(bf16* q, const bf16* __restrict__ k, const bf16* __restrict__ v, const Seq* __restrict__ seq,
                           int block, int nqh, const bf16* __restrict__ qn, const bf16* __restrict__ kn, float eps,
                           const float* __restrict__ inv, Caches c, int layer) {
  if constexpr (PDL) p380::enter();
  const int m = blockIdx.x, hh = blockIdx.y, kvh = c.kvh;
  const Seq sq = seq[m / block];
  const long long pos = sq.pos + m % block;
  if (hh < nqh) {
    bf16* x = q + (long long)m * nqh * 128 + hh * 128;
    head_norm_rope(x, qn, eps, inv, pos, x);
  } else {
    const int h = hh - nqh;
    const long long r = (long long)m * kvh * 128 + h * 128;
    put_kv(c, h, k + r, v + r, kn, eps, inv, pos, c.row(layer, sq.slot, pos));
  }
}
// grid (K, layers), 32 · kvh threads: warp h = k head h (norm + rope) and v head h of layer blockIdx.y
template <bool PDL>
__global__ void k_ctx_kv(const bf16* __restrict__ k, const bf16* __restrict__ v, const CtxRow* __restrict__ meta,
                         int layers, const bf16* __restrict__ kn, float eps, const float* __restrict__ inv, Caches c) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, layer = blockIdx.y, h = threadIdx.x >> 5, kvh = c.kvh;
  const CtxRow m = meta[r];
  if (c.l[layer].ring && m.pos <= m.last - c.l[layer].ring) return;  // a later row of this call takes the ring row
  const long long o = ((long long)r * layers + layer) * (kvh * 128) + h * 128;
  put_kv(c, h, k + o, v + o, kn + layer * 128, eps, inv, m.pos, c.row(layer, m.slot, m.pos));
}

// ---- block attention: one CTA = (chunk, kv head, sequence), R / 16 warps × 16 query rows (row i: position i / grp,
// head h · grp + i % grp) -------------------------------------------------------------------------------------------
constexpr int kTile = 64, kLdS = 136;  // keys a tile; smem row stride (bf16): 272 B, conflict-free fragments
constexpr int kMaxRows = 64;
// shared memory: a region for K, then one for V; a bf16 part: two tiles (the stages); an e4m3 part: two stages of its
// bytes + one bf16 tile (converted exactly before the tile's MMAs)
constexpr int kTileB = kTile * kLdS * 2, kStg8 = kTile * 128, kRegion = 2 * kTileB;
constexpr size_t kAttnSmem = size_t(2) * kRegion;
static_assert(2 * kStg8 + kTileB <= kRegion, "e4m3 stages and their tile fit in a part's region");

struct Span {
  long long lo, n;  // keys [lo, lo + n)
  int nch, csz;
};
__host__ __device__ inline Span span(long long p, int block, int window) {
  Span s;
  s.lo = window ? (p - window + 1 > 0 ? p - window + 1 : 0) : 0;
  s.n = p + block - s.lo;
  int nch = int((s.n + kChunk - 1) / kChunk);
  if (nch > kMaxChunks) nch = kMaxChunks;
  s.csz = int(((s.n + nch - 1) / nch + kTile - 1) / kTile * kTile);
  s.nch = int((s.n + s.csz - 1) / s.csz);
  return s;
}
__host__ __device__ inline size_t part_floats(int rows) { return size_t(rows) * (2 + 128); }

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void cp16(void* sm, const void* g, bool ok) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(sm));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}

// one part (K or V) of a tile's 64 keys into stage st: off = the head's byte offset in a row
template <bool F8>
__device__ __forceinline__ void load_part(uint8_t* region, int st, const Caches& c, int layer, int slot, long long kb,
                                          long long k0, long long k1, int off, int nt_) {
  constexpr int P = F8 ? 8 : 16;  // 16-byte pieces a key
  for (int i = threadIdx.x; i < kTile * P; i += nt_) {
    const int key = i / P, o = (i % P) * 16;
    const long long kp = kb + key;
    const bool ok = kp < k1;
    const uint8_t* row = c.row(layer, slot, ok ? kp : k0);
    uint8_t* d = F8 ? region + st * kStg8 + key * 128 + o : region + st * kTileB + key * kLdS * 2 + o;
    cp16(d, row + off + o, ok);
  }
}
// the part's bf16 tile of stage st (an e4m3 part: converted from its stage first; the caller syncs after)
template <bool F8>
__device__ __forceinline__ const bf16* tile_part(uint8_t* region, int st, int nt_) {
  if constexpr (!F8) {
    return reinterpret_cast<const bf16*>(region + st * kTileB);
  } else {
    bf16* T = reinterpret_cast<bf16*>(region + 2 * kStg8);
    for (int i = threadIdx.x; i < kTile * 8; i += nt_) {
      const int key = i >> 3, o = (i & 7) * 16;
      const uint4 v = *reinterpret_cast<const uint4*>(region + st * kStg8 + key * 128 + o);
      const uint2 a = fp8x4_bf16(v.x), bb = fp8x4_bf16(v.y), cq = fp8x4_bf16(v.z), d = fp8x4_bf16(v.w);
      bf16* dst = T + key * kLdS + o;
      reinterpret_cast<uint4*>(dst)[0] = make_uint4(a.x, a.y, bb.x, bb.y);
      reinterpret_cast<uint4*>(dst)[1] = make_uint4(cq.x, cq.y, d.x, d.y);
    }
    return T;
  }
}

template <bool PDL, bool KF8, bool VF8>
__global__ void __launch_bounds__(128) k_attn(const bf16* __restrict__ q, int ldq, const Seq* __restrict__ seq,
                                              int block, int grp, Caches c, int layer, int causal, int window,
                                              float* __restrict__ ws) {
  if constexpr (PDL) p380::enter();
  extern __shared__ __align__(16) bf16 smem[];
  const int ch = blockIdx.x, h = blockIdx.y, b = blockIdx.z, kvh = c.kvh, R = block * grp, nt_ = blockDim.x;
  const Seq sq = seq[b];
  const Span sp = span(sq.pos, block, window);
  if (ch >= sp.nch) return;
  const long long k0 = sp.lo + (long long)ch * sp.csz;
  const long long k1 = min(sp.lo + sp.n, k0 + sp.csz);
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int r0 = 16 * w + g, r1 = r0 + 8;
  // each of the thread's two rows: its keys [lo, hi]
  long long lo[2], hi[2];
#pragma unroll
  for (int e = 0; e < 2; e++) {
    const int j = (e ? r1 : r0) / grp;
    const long long me = sq.pos + (causal ? j : 0);  // causal 2 (non-causal, row window): the row's own position
    hi[e] = causal == 1 ? sq.pos + j : sq.pos + block - 1;
    lo[e] = window ? (me - window + 1 > 0 ? me - window + 1 : 0) : 0;
  }
  uint32_t qa[8][4];
  {
    const bf16* q0 = q + (long long)(b * block + r0 / grp) * ldq + (h * grp + r0 % grp) * 128;
    const bf16* q1 = q + (long long)(b * block + r1 / grp) * ldq + (h * grp + r1 % grp) * 128;
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(q0 + ks * 16 + 2 * t);
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(q1 + ks * 16 + 2 * t);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(q0 + ks * 16 + 8 + 2 * t);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(q1 + ks * 16 + 8 + 2 * t);
    }
  }
  const float sc = 0.08838834764831845f * 1.4426950408889634f;  // 128^-0.5 · log2(e)
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  float o[16][4];
#pragma unroll
  for (int d = 0; d < 16; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;

  const int ntile = int((k1 - k0 + kTile - 1) / kTile);
  uint8_t* RK = reinterpret_cast<uint8_t*>(smem);
  uint8_t* RV = RK + kRegion;
  const int koff = h * 128 * (KF8 ? 1 : 2), voff = c.voff() + h * 128 * (VF8 ? 1 : 2);
  auto load = [&](int ti, int st) {
    const long long kb = k0 + (long long)ti * kTile;
    load_part<KF8>(RK, st, c, layer, sq.slot, kb, k0, k1, koff, nt_);
    load_part<VF8>(RV, st, c, layer, sq.slot, kb, k0, k1, voff, nt_);
    asm volatile("cp.async.commit_group;\n" ::);
  };
  load(0, 0);
  for (int ti = 0; ti < ntile; ti++) {
    const int st = ti & 1;
    if (ti + 1 < ntile) {
      load(ti + 1, st ^ 1);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();
    const bf16* Ks = tile_part<KF8>(RK, st, nt_);
    const bf16* Vs = tile_part<VF8>(RV, st, nt_);
    if constexpr (KF8 || VF8) __syncthreads();
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
      const bf16* kr = Ks + (nt * 8 + g) * kLdS + 2 * t;
#pragma unroll
      for (int ks = 0; ks < 8; ks++)
        mma16816(s[nt], qa[ks], *reinterpret_cast<const uint32_t*>(kr + ks * 16),
                 *reinterpret_cast<const uint32_t*>(kr + ks * 16 + 8));
    }
    const long long kb = k0 + (long long)ti * kTile;
    float mx[2] = {mrow[0], mrow[1]};
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const long long kp = kb + nt * 8 + 2 * t + (e & 1);
        const int rr = e >> 1;
        const bool ok = kp < k1 && kp >= lo[rr] && kp <= hi[rr];
        s[nt][e] = ok ? s[nt][e] * sc : -INFINITY;
        mx[rr] = fmaxf(mx[rr], s[nt][e]);
      }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
    }
    float al[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      al[r] = mrow[r] == -INFINITY ? 0.f : exp2f(mrow[r] - mx[r]);
      mrow[r] = mx[r];
      lrow[r] *= al[r];
    }
#pragma unroll
    for (int d = 0; d < 16; d++) o[d][0] *= al[0], o[d][1] *= al[0], o[d][2] *= al[1], o[d][3] *= al[1];
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float p = s[nt][e] == -INFINITY ? 0.f : exp2f(s[nt][e] - mrow[e >> 1]);
        s[nt][e] = p;
        lrow[e >> 1] += p;
      }
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t pa[4];
      pa[0] = pack2(s[2 * kk][0], s[2 * kk][1]);
      pa[1] = pack2(s[2 * kk][2], s[2 * kk][3]);
      pa[2] = pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[3] = pack2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      const bf16* v0 = Vs + (kk * 16 + 2 * t) * kLdS + g;
#pragma unroll
      for (int d = 0; d < 16; d++) {
        const bf16* v = v0 + d * 8;
        __nv_bfloat162 x0, x1;
        x0.x = v[0], x0.y = v[kLdS], x1.x = v[8 * kLdS], x1.y = v[9 * kLdS];
        mma16816(o[d], pa, *reinterpret_cast<uint32_t*>(&x0), *reinterpret_cast<uint32_t*>(&x1));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
  float* P = ws + ((size_t(b) * kvh + h) * kMaxChunks + ch) * part_floats(R);
  if (t == 0) P[r0] = mrow[0], P[r1] = mrow[1], P[R + r0] = lrow[0], P[R + r1] = lrow[1];
  float* O = P + 2 * R;
#pragma unroll
  for (int d = 0; d < 16; d++) {
    O[r0 * 128 + d * 8 + 2 * t] = o[d][0], O[r0 * 128 + d * 8 + 2 * t + 1] = o[d][1];
    O[r1 * 128 + d * 8 + 2 * t] = o[d][2], O[r1 * 128 + d * 8 + 2 * t + 1] = o[d][3];
  }
}
// grid (R rows, kvh, B), 128 threads (a dim each): the chunks merged in order
template <bool PDL>
__global__ void k_attn_merge(const float* __restrict__ ws, const Seq* __restrict__ seq, int block, int grp, int kvh,
                             int nqh, int window, bf16* o) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x, R = block * grp;
  const Span sp = span(seq[b].pos, block, window);
  const size_t pf = part_floats(R);
  const float* P0 = ws + (size_t(b) * kvh + h) * kMaxChunks * pf;
  float M = -INFINITY;
  for (int c = 0; c < sp.nch; c++) M = fmaxf(M, P0[c * pf + i]);
  float L = 0.f, A = 0.f;
  for (int c = 0; c < sp.nch; c++) {
    const float* P = P0 + c * pf;
    const float f = P[i] == -INFINITY ? 0.f : exp2f(P[i] - M);
    L = fmaf(f, P[R + i], L);
    A = fmaf(f, P[2 * R + i * 128 + d], A);
  }
  o[(size_t(b) * block + i / grp) * (nqh * 128) + (h * grp + i % grp) * 128 + d] = __float2bfloat16_rn(A / L);
}

template <bool PDL>
__global__ void k_silu_mul(const bf16* __restrict__ gu, int n, bf16* out) {
  if constexpr (PDL) p380::enter();
  const size_t m = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float x = b2f(gu[m * 2 * n + i]), u = b2f(gu[m * 2 * n + n + i]);
    out[m * n + i] = __float2bfloat16_rn(__fdiv_rn(x, 1.f + expf(-x)) * u);
  }
}

// ---- Markov / logits -------------------------------------------------------------------------------------------------
__device__ __forceinline__ float e2m1(int c) {
  constexpr float tab[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = tab[c & 7];
  return c & 8 ? -v : v;
}
// grid B, n / 2 threads: one code byte (two elements) a thread
template <bool PDL>
__global__ void k_nvfp4_rows(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sc, float g, int n,
                             const int* __restrict__ idx, bf16* out, bf16* out2) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x, j = threadIdx.x;
  const size_t r = size_t(idx[b]);
  const uint8_t cb = codes[r * (n / 2) + j];
  const float s = __half2float(__half(__nv_cvt_fp8_to_halfraw(sc[r * (n / 16) + (2 * j) / 16], __NV_E4M3)));
  const bf16 lo = __float2bfloat16_rn(e2m1(cb & 15) * s * g), hi = __float2bfloat16_rn(e2m1(cb >> 4) * s * g);
  out[size_t(b) * n + 2 * j] = lo, out[size_t(b) * n + 2 * j + 1] = hi;
  if (out2) out2[size_t(b) * n + 2 * j] = lo, out2[size_t(b) * n + 2 * j + 1] = hi;
}
template <bool PDL>
__global__ void k_take_rows(const bf16* __restrict__ table, int n, const int* __restrict__ idx, bf16* out) {
  if constexpr (PDL) p380::enter();
  const uint4* a = reinterpret_cast<const uint4*>(table + size_t(idx[blockIdx.x]) * n);
  uint4* d = reinterpret_cast<uint4*>(out + size_t(blockIdx.x) * n);
  for (int i = threadIdx.x; i < n / 8; i += blockDim.x) d[i] = a[i];
}
constexpr int kLogT = 256, kLogE = 8, kLogBlk = kLogT * kLogE;
__device__ __forceinline__ bool better(float v, int id, float bv, int bid) {  // first maximum (NaN as −inf)
  return v > bv || (v == bv && id < bid);
}
template <bool PDL>
__global__ void __launch_bounds__(kLogT) k_logits(const float* __restrict__ base, int stride_b, int row,
                                                  const float* __restrict__ bias, int Vp, int off, int vreal, bf16* zh,
                                                  float2* part) {
  if constexpr (PDL) p380::enter();
  __shared__ float sv[kLogT / 32];
  __shared__ int si[kLogT / 32];
  const int blk = blockIdx.x, b = blockIdx.y;
  const float* br = base + (size_t(b) * stride_b + row) * Vp;
  const float* ar = bias ? bias + size_t(b) * Vp : nullptr;
  float bv = -INFINITY;
  int bid = INT_MAX;
  for (int e = 0; e < kLogE; e++) {
    const int v = blk * kLogBlk + e * kLogT + threadIdx.x;
    if (v >= Vp) break;
    float z = ar ? rbf(rbf(br[v]) + rbf(ar[v])) : rbf(br[v]);
    if (off + v >= vreal) z = -INFINITY;
    if (zh) zh[size_t(b) * Vp + v] = __float2bfloat16_rn(z);
    const float zc = z != z ? -INFINITY : z;
    if (better(zc, off + v, bv, bid)) bv = zc, bid = off + v;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
    const int i2 = __shfl_xor_sync(0xffffffffu, bid, o);
    if (better(v2, i2, bv, bid)) bv = v2, bid = i2;
  }
  if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bid;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int k = 1; k < kLogT / 32; k++)
      if (better(sv[k], si[k], bv, bid)) bv = sv[k], bid = si[k];
    part[size_t(b) * gridDim.x + blk] = make_float2(bv, __int_as_float(bid));
  }
}
template <bool PDL>
__global__ void k_argmax(const float2* __restrict__ part, int nb, float2* cand) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x;
  float bv = -INFINITY;
  int bid = INT_MAX;
  for (int k = 0; k < nb; k++) {  // (one thread, fixed order)
    const float2 p = part[size_t(b) * nb + k];
    if (better(p.x, __float_as_int(p.y), bv, bid)) bv = p.x, bid = __float_as_int(p.y);
  }
  cand[b] = make_float2(bv, __int_as_float(bid));
}
template <bool PDL>
__global__ void k_pick(const float2* __restrict__ cand, int world, int B, int i, int nd, int* prev, int* drafts,
                       float* qp) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= B) return;
  float bv = -INFINITY;
  int bid = INT_MAX;
  for (int r = 0; r < world; r++) {
    const float2 p = cand[size_t(b) * world + r];
    if (better(p.x, __float_as_int(p.y), bv, bid)) bv = p.x, bid = __float_as_int(p.y);
  }
  if (bid == INT_MAX) bid = 0;
  prev[b] = bid, drafts[b * nd + i] = bid, qp[b * nd + i] = 1.f;
}
template <bool PDL>
__global__ void k_qrows(const bf16* __restrict__ full, int V, int vreal, float* out) {
  if constexpr (PDL) p380::enter();
  const size_t b = blockIdx.y;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x)
    out[b * V + v] = v < vreal ? b2f(full[b * V + v]) : -INFINITY;
}
template <bool PDL>
__global__ void k_put(const int* __restrict__ tok, const float* __restrict__ prob, int i, int nd, int* prev,
                      int* drafts, float* qp, const float* __restrict__ rows, int V, const Seq* __restrict__ seq,
                      const float* __restrict__ temp, float* qs) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.y;
  if (blockIdx.x == 0 && threadIdx.x == 0) prev[b] = tok[b], drafts[b * nd + i] = tok[b], qp[b * nd + i] = prob[b];
  if (!(temp[b] > 0.f)) return;
  const float4* s = reinterpret_cast<const float4*>(rows + size_t(b) * V);
  float4* d = reinterpret_cast<float4*>(qs + (size_t(seq[b].slot) * nd + i) * V);
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V / 4; v += gridDim.x * blockDim.x) d[v] = s[v];
}
template <bool PDL>
__global__ void k_put_qp(const float* __restrict__ prob, int B, int i, int nd, float* qp) {
  if constexpr (PDL) p380::enter();
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b < B) qp[b * nd + i] = prob[b];
}
// one warp a (sequence, draft): fp32 dot of [H row ; mem row] with w, lane-strided chains, xor tree
template <bool PDL>
__global__ void k_conf(const bf16* __restrict__ H, int block, int row0, const bf16* __restrict__ mem, int B, int nd,
                       int hidden, int r, const float* __restrict__ w, const float* __restrict__ bias, float* conf) {
  if constexpr (PDL) p380::enter();
  const int k = blockIdx.x, b = k / nd, i = k % nd, l = threadIdx.x;
  const bf16* x = H + (size_t(b) * block + row0 + i) * hidden;
  const bf16* y = mem + (size_t(i) * B + b) * r;
  float a = 0.f;
  for (int c = l; c < hidden; c += 32) a = fmaf(w[c], b2f(x[c]), a);
  for (int c = l; c < r; c += 32) a = fmaf(w[hidden + c], b2f(y[c]), a);
#pragma unroll
  for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  if (l == 0) conf[size_t(b) * nd + i] = a + bias[0];
}

}  // namespace

// a kernel's base instance (<<<>>>) or, pdl, its programmatic-dependent instance (p380::launch)
#define DSK_GO(KERN, GRID, BLOCK, SMEM, STREAM, PDL_ON, ...)                       \
  do {                                                                             \
    if (PDL_ON) p380::launch(KERN<true>, GRID, BLOCK, SMEM, STREAM, __VA_ARGS__);  \
    else KERN<false><<<GRID, BLOCK, SMEM, STREAM>>>(__VA_ARGS__);                  \
    CUDA_CHECK(cudaGetLastError());                                                \
  } while (0)

void rms_rows(const bf16* x, long long ldx, int M, int n, const bf16* w, float eps, bf16* y, long long ldy,
              cudaStream_t s, bool pdl) {
  if (M <= 0) return;
  if (n % 8) qlog::fail("dsk", "rms_rows: width %d", n);
  DSK_GO(k_rms_rows, dim3(M), dim3(kNT), 0, s, pdl, x, ldx, n, w, eps, y, ldy);
}
void embed_block(const bf16* anchor, const bf16* mask, int B, int block, int n, const bf16* w, float eps, bf16* res,
                 bf16* h, cudaStream_t s, bool pdl) {
  DSK_GO(k_embed_block, dim3(B * block), dim3(kNT), 0, s, pdl, anchor, mask, block, n, w, eps, res, h);
}
void add_norm(bf16* res, const bf16* x, const bf16* w, int M, int n, float eps, bf16* h, cudaStream_t s, bool pdl) {
  DSK_GO(k_add_norm, dim3(M), dim3(kNT), 0, s, pdl, res, x, n, w, eps, h);
}
void qk_block(bf16* q, const bf16* k, const bf16* v, const Seq* seq, int B, int block, int nqh, const bf16* qn,
              const bf16* kn, float eps, const float* inv, Caches c, int layer, cudaStream_t s, bool pdl) {
  DSK_GO(k_qk_block, dim3(B * block, nqh + c.kvh), dim3(32), 0, s, pdl, q, k, v, seq, block, nqh, qn, kn, eps, inv, c,
         layer);
}
void ctx_kv(const bf16* k, const bf16* v, const CtxRow* meta, int K, int layers, const bf16* kn, float eps,
            const float* inv, Caches c, cudaStream_t s, bool pdl) {
  if (K <= 0) return;
  DSK_GO(k_ctx_kv, dim3(K, layers), dim3(32 * c.kvh), 0, s, pdl, k, v, meta, layers, kn, eps, inv, c);
}
size_t attn_ws(int B, int kvh, int rows) { return size_t(B) * kvh * kMaxChunks * part_floats(rows) * sizeof(float); }
int attn_chunks(int hmax, int block, int window) {
  // span()'s chunk count grows with the key count up to kMaxChunks · kChunk keys; past it the chunk size grows and the
  // count may drop below that of a shorter sequence — the grid is then kMaxChunks (surplus CTAs exit)
  const long long p = hmax - block;
  const Span sp = span(p < 0 ? 0 : p, block, window);
  return sp.n > (long long)kMaxChunks * kChunk ? kMaxChunks : sp.nch;
}
void attn(const bf16* q, int ldq, const Seq* seq, int B, int block, int grp, Caches c, int layer, bool causal,
          int window, int hmax, void* ws, bf16* o, cudaStream_t s, bool pdl, bool row_window) {
  const int R = block * grp;
  if (R % 16 || R > kMaxRows) qlog::fail("dsk", "attention: %d query rows a kv head (block %d × %d)", R, block, grp);
  static bool attr = false;
  if (!attr) {
    for (auto k : {k_attn<false, false, false>, k_attn<true, false, false>, k_attn<false, true, false>,
                   k_attn<true, true, false>, k_attn<false, false, true>, k_attn<true, false, true>,
                   k_attn<false, true, true>, k_attn<true, true, true>})
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kAttnSmem)));
    attr = true;
  }
  float* w = static_cast<float*>(ws);
  const dim3 grid(attn_chunks(hmax, block, window), c.kvh, B), thr(2 * R);
  const int cz = causal ? 1 : (row_window && window ? 2 : 0);  // 2: non-causal, each row's own window bound
  using K = void (*)(const bf16*, int, const Seq*, int, int, Caches, int, int, int, float*);
  const K ks[2][2][2] = {{{k_attn<false, false, false>, k_attn<false, false, true>},
                          {k_attn<false, true, false>, k_attn<false, true, true>}},
                         {{k_attn<true, false, false>, k_attn<true, false, true>},
                          {k_attn<true, true, false>, k_attn<true, true, true>}}};
  const K k = ks[pdl ? 1 : 0][c.kf8 ? 1 : 0][c.vf8 ? 1 : 0];
  if (pdl) p380::launch(k, grid, thr, kAttnSmem, s, q, ldq, seq, block, grp, c, layer, cz, window, w);
  else k<<<grid, thr, kAttnSmem, s>>>(q, ldq, seq, block, grp, c, layer, cz, window, w);
  CUDA_CHECK(cudaGetLastError());
  DSK_GO(k_attn_merge, dim3(R, c.kvh, B), dim3(128), 0, s, pdl, w, seq, block, grp, c.kvh, c.kvh * grp, window, o);
}
void silu_mul(const bf16* gu, int M, int n, bf16* out, cudaStream_t s, bool pdl) {
  DSK_GO(k_silu_mul, dim3(cdiv(n, 512), M), dim3(512), 0, s, pdl, gu, n, out);
}
void nvfp4_rows(const uint8_t* codes, const uint8_t* sc, float g, int n, const int* idx, int B, bf16* out, bf16* out2,
                cudaStream_t s, bool pdl) {
  if (n % 32 || n > 2048) qlog::fail("dsk", "nvfp4_rows: width %d", n);
  DSK_GO(k_nvfp4_rows, dim3(B), dim3(n / 2), 0, s, pdl, codes, sc, g, n, idx, out, out2);
}
void take_rows(const bf16* table, int n, const int* idx, int B, bf16* out, cudaStream_t s, bool pdl) {
  if (n % 8) qlog::fail("dsk", "take_rows: width %d", n);
  if (B <= 0) return;
  DSK_GO(k_take_rows, dim3(B), dim3(256), 0, s, pdl, table, n, idx, out);
}
int logit_blocks(int Vp) { return cdiv(Vp, kLogBlk); }
void logits(const float* base, int stride_b, int row, const float* bias, int B, int Vp, int off, int vreal, bf16* zh,
            float2* part, cudaStream_t s, bool pdl) {
  DSK_GO(k_logits, dim3(logit_blocks(Vp), B), dim3(kLogT), 0, s, pdl, base, stride_b, row, bias, Vp, off, vreal, zh,
         part);
}
void argmax(const float2* part, int nb, int B, float2* cand, cudaStream_t s, bool pdl) {
  DSK_GO(k_argmax, dim3(B), dim3(1), 0, s, pdl, part, nb, cand);
}
void pick(const float2* cand, int world, int B, int i, int nd, int* prev, int* drafts, float* qp, cudaStream_t s,
          bool pdl) {
  DSK_GO(k_pick, dim3(cdiv(B, 64)), dim3(64), 0, s, pdl, cand, world, B, i, nd, prev, drafts, qp);
}
void qrows(const bf16* full, int B, int V, int vreal, float* out, cudaStream_t s, bool pdl) {
  DSK_GO(k_qrows, dim3(cdiv(V, 1024), B), dim3(256), 0, s, pdl, full, V, vreal, out);
}
void put(const int* tok, const float* prob, int B, int i, int nd, int* prev, int* drafts, float* qp, const float* rows,
         int V, const Seq* seq, const float* temp, float* qs, cudaStream_t s, bool pdl) {
  DSK_GO(k_put, dim3(64, B), dim3(256), 0, s, pdl, tok, prob, i, nd, prev, drafts, qp, rows, V, seq, temp, qs);
}
void put_qp(const float* prob, int B, int i, int nd, float* qp, cudaStream_t s, bool pdl) {
  DSK_GO(k_put_qp, dim3(cdiv(B, 64)), dim3(64), 0, s, pdl, prob, B, i, nd, qp);
}
void confidence(const bf16* H, int block, int row0, const bf16* mem, int B, int nd, int hidden, int r, const float* w,
                const float* bias, float* conf, cudaStream_t s, bool pdl) {
  DSK_GO(k_conf, dim3(B * nd), dim3(32), 0, s, pdl, H, block, row0, mem, B, nd, hidden, r, w, bias, conf);
}

}  // namespace dsk
}  // namespace PLUS_NS
