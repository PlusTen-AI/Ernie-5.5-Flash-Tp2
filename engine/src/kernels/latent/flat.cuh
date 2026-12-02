// flat.cuh — the flat-chunk skeleton of the latent-attention library (kernels/latent): ERNIE's base attention (HCA
// hca_attn and DSA dsa_attn; their patches P2000 … P2014 are ERNIE's own schedules of these bits). 32 heads a CTA.
//
// Bits of a row (its keys in the order the source gives them, cut into chunks of kChunk = 256 by key index):
//   per chunk, tiles of kKT = 32 keys:  s = (Q·K)·scale   one m16n8k16 chain over the kQk dims (k16 steps from +0)
//                                       mx = max(m, max_tile s);  f = e^(m − mx);  p_j = e^(s_j − mx)
//                                       l = l·f + Σ_j p_j  (key order, one thread a head);  o = o·f + bf16(p)·V
//   chunk partials (m_c, l_c, o_c) [m 32][l 32][o 32 × 512] fp32 in the workspace, then the flat merge in chunk order:
//     M = max(sink, m_c …) (no sink for a partial: −inf);  den = Σ_c e^(m_c − M)·l_c (+ e^(sink − M));
//     o = bf16((Σ_c e^(m_c − M)·o_c) / den)  — the sums as written (the compiler contracts a·b + c to an FMA: part of
//     ERNIE's bits; the skeleton keeps the expressions exactly).
// V = dims 0 … 511 of the key row (64 a warp).
//
// The source (template argument Src, the model's):
//   Params                                     the kernel's arguments (by value)
//   Row                                        what a row's code reads once; Row::nk = its key count
//   kQk, kUnroll                               score dims (smem row kQk + 8 bf16), the QK loop's unroll (schedule only)
//   Row row(const Params&, int r)
//   int nkeys(const Params&, int r)            the merge's key count of row r (= row(P, r).nk)
//   const bf16* q(const Params&, int r)        row r's q [32][kQk]
//   float scale()                              score scale
//   void fill(const Params&, const Row&, int key, int kend, int part, bf16* krow)
//                                              thread `part` (0 … 7) of key `key`'s 8 writes its share of the smem key row
//                                              (bf16, exactly the values the MMAs read); key ≥ kend: zeros
#pragma once
#include "kernels/latent/math.cuh"

namespace PLUS_NS {
namespace latent {

namespace flat {
constexpr int kH = 32;        // heads a CTA
constexpr int kChunk = 256;   // keys a chunk (part of the bits)
constexpr int kKT = 32;       // keys a tile
constexpr int kV = 512;       // P·V dims
constexpr int kSlab = 2 * kH + kH * kV;  // floats of a chunk partial (and of DSA's rank partial)

template <int QK>
struct Smem {
  bf16 q[kH][QK + 8];
  bf16 k[kKT][QK + 8];
  float s[kH][kKT + 1];
  bf16 p[kH][kKT + 8];
  float m[kH], l[kH], fac[kH];
};

// the merge's output: none set — final with the sink into o [r][32][512]; f32 — the merge's terms without the sink
// (m, den, Σ e^(m_c − M)·o_c) at f32 + r·kSlab; o / lse — bf16(o / den) at o + r·ldo + h·512, M + log(den) at lse +
// r·ldl + h (a row with no key: not written)
struct Out {
  float* f32 = nullptr;
  bf16* o = nullptr;
  float* lse = nullptr;
  long ldo = 0, ldl = 0;
};
}  // namespace flat

// grid (rows of the pass, chunks); 256 threads = 8 warps. ws: [row of the pass][chunk][kSlab]
template <class Src>
__global__ void __launch_bounds__(256) k_flat(typename Src::Params P, int row0, int nch, float* ws) {
  using namespace flat;
  constexpr int QK = Src::kQk;
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem<QK>& S = *reinterpret_cast<Smem<QK>*>(smraw);
  const int r = row0 + blockIdx.x, ch = blockIdx.y;
  const typename Src::Row rw = Src::row(P, r);
  const int nk = rw.nk, kbeg = ch * kChunk;
  if (kbeg >= nk) return;
  const int kend = min(nk, kbeg + kChunk);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bf16* q = Src::q(P, r);
  for (int i = tid; i < kH * QK / 8; i += 256) {
    const int h = i / (QK / 8), c8 = i % (QK / 8);
    *reinterpret_cast<uint4*>(&S.q[h][c8 * 8]) = *reinterpret_cast<const uint4*>(q + (size_t)h * QK + c8 * 8);
  }
  if (tid < kH) S.m[tid] = -INFINITY, S.l[tid] = 0.f;
  float o[2][8][4];
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 8; b++) o[a][b][0] = o[a][b][1] = o[a][b][2] = o[a][b][3] = 0.f;
  const float scale = Src::scale();
  for (int k0 = kbeg; k0 < kend; k0 += kKT) {
    __syncthreads();
    Src::fill(P, rw, k0 + (tid >> 3), kend, tid & 7, S.k[tid >> 3]);  // thread (key tid/8, part tid%8)
    __syncthreads();
    {  // S = Q·Kᵀ: warp → heads 16·(warp/4) …, keys 8·(warp%4) …
      const int mt16 = warp >> 2, nt8 = warp & 3;
      float sacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll(Src::kUnroll)
      for (int kk = 0; kk < QK / 16; kk++) {
        uint32_t a0, a1, a2, a3, b0, b1;
        ldsm_x4(a0, a1, a2, a3, &S.q[16 * mt16 + (lane & 15)][16 * kk + (lane >> 4) * 8]);
        ldsm_x2(b0, b1, &S.k[8 * nt8 + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
        mma_bf16(sacc, a0, a1, a2, a3, b0, b1);
      }
      const int g = lane >> 2, t = lane & 3;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int h = 16 * mt16 + g + (i >= 2 ? 8 : 0), kk = 8 * nt8 + 2 * t + (i & 1);
        S.s[h][kk] = k0 + kk < kend ? sacc[i] * scale : -INFINITY;
      }
    }
    __syncthreads();
    if (tid < kH) {  // online softmax, one thread a head (key order)
      const int h = tid;
      float mx = S.m[h];
      for (int j = 0; j < kKT; j++) mx = fmaxf(mx, S.s[h][j]);
      const float f = expf(S.m[h] - mx);
      float sum = 0.f;
      for (int j = 0; j < kKT; j++) {
        const float e = expf(S.s[h][j] - mx);
        sum += e;
        S.p[h][j] = __float2bfloat16_rn(e);
      }
      S.l[h] = S.l[h] * f + sum;
      S.m[h] = mx;
      S.fac[h] = f;
    }
    __syncthreads();
    {  // O = O·fac + P·V: warp → dims 64·warp …
      const int g = lane >> 2;
#pragma unroll
      for (int a = 0; a < 2; a++) {
        const float f0 = S.fac[16 * a + g], f1 = S.fac[16 * a + g + 8];
#pragma unroll
        for (int b = 0; b < 8; b++) o[a][b][0] *= f0, o[a][b][1] *= f0, o[a][b][2] *= f1, o[a][b][3] *= f1;
      }
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++)
#pragma unroll
        for (int a = 0; a < 2; a++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.p[16 * a + (lane & 15)][16 * ks + (lane >> 4) * 8]);
#pragma unroll
          for (int b = 0; b < 8; b++) {
            uint32_t b0, b1;
            ldsm_x2_t(b0, b1, &S.k[16 * ks + (lane & 15)][64 * warp + 8 * b]);
            mma_bf16(o[a][b], a0, a1, a2, a3, b0, b1);
          }
        }
    }
  }
  __syncthreads();
  float* w = ws + ((size_t)blockIdx.x * nch + ch) * kSlab;  // [m 32][l 32][O 32 × 512]
  if (tid < kH) w[tid] = S.m[tid], w[kH + tid] = S.l[tid];
  float* wo = w + 2 * kH;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 8; b++) {
      const int h0 = 16 * a + g, d = 64 * warp + 8 * b + 2 * t;
      wo[h0 * kV + d] = o[a][b][0], wo[h0 * kV + d + 1] = o[a][b][1];
      wo[(h0 + 8) * kV + d] = o[a][b][2], wo[(h0 + 8) * kV + d + 1] = o[a][b][3];
    }
}

// the flat merge of a row's chunks in chunk order (with the sink, or a partial: flat::Out): grid rows of the pass,
// 256 threads — head tid / 8, dims (tid % 8)·64 …
template <class Src>
__global__ void __launch_bounds__(256) k_flat_merge(typename Src::Params P, const float* __restrict__ sink, int row0,
                                                    int nch, const float* __restrict__ ws, bf16* o, flat::Out out) {
  using namespace flat;
  const int r = row0 + blockIdx.x, tid = threadIdx.x, h = tid >> 3, part = tid & 7;
  const int n = (Src::nkeys(P, r) + kChunk - 1) / kChunk;
  const bool fin = !out.f32 && !out.o;  // final (with the sink) or this rank's partial
  if (!fin && n == 0) return;
  const size_t stride = kSlab;
  const float* w = ws + (size_t)blockIdx.x * nch * stride;
  float M = fin ? sink[h] : -INFINITY;
  for (int c = 0; c < n; c++) M = fmaxf(M, w[c * stride + h]);
  float den = 0.f;
  for (int c = 0; c < n; c++) den += expf(w[c * stride + h] - M) * w[c * stride + kH + h];
  if (fin) den += expf(sink[h] - M);
  float* sl = out.f32 ? out.f32 + (size_t)r * kSlab : nullptr;
  if (part == 0 && sl) sl[h] = M, sl[kH + h] = den;
  if (part == 0 && out.lse) out.lse[(size_t)r * out.ldl + h] = M + logf(den);
  for (int d = part * 64; d < part * 64 + 64; d += 2) {
    float a = 0.f, b = 0.f;
    for (int c = 0; c < n; c++) {
      const float f = expf(w[c * stride + h] - M);
      const float* x = w + c * stride + 2 * kH + h * kV + d;
      a += f * x[0], b += f * x[1];
    }
    if (sl) {
      sl[2 * kH + h * kV + d] = a, sl[2 * kH + h * kV + d + 1] = b;
      continue;
    }
    bf16* dst = out.o ? out.o + (size_t)r * out.ldo + h * kV + d : o + ((size_t)r * kH + h) * kV + d;
    *reinterpret_cast<uint32_t*>(dst) = pack2(__fdiv_rn(a, den), __fdiv_rn(b, den));
  }
}

}  // namespace latent
}  // namespace PLUS_NS
