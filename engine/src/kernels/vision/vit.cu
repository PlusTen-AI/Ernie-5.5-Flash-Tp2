// vit.cu — kernels/vision/vit.h (the math and the contracts there). The attention is GLM-5.3-Flash's k_attn with its
// shape constants (heads, the qkv / output row layout) as arguments: the same loads, MMAs and float operations in the
// same order, so its bits for GLM's shape are GLM's.
#include <cmath>

#include <cuda_fp16.h>

#include "core/log.h"
#include "kernels/vision/vit.h"

namespace PLUS_NS {
namespace vit {
namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  const int n = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t r[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
// d += a · b, m16n8k16 fp16 (P902's P · V), fp32 accumulate
__device__ __forceinline__ void mma_h(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a bf16 pair → the fp16 pair (exact for |v| < 65,520 above fp16's subnormal range)
__device__ __forceinline__ uint32_t bf2_to_h2(uint32_t x) {
  const __half2 h = __floats2half2_rn(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
// d += a · b, m16n8k16 bf16, fp32 accumulate
__device__ __forceinline__ void mma(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

constexpr int AQ = kQTile, AK = 64, kAThreads = 128;
constexpr float kScaleLog2 = 0.125f * 1.4426950408889634f;  // 64^-½ · log2(e)
static_assert(kHeadDim == 64, "the tiles below are 64 dims (8 chunks of 16 B a row)");

__device__ __forceinline__ void a_load_kv(uint8_t* ks, uint8_t* vs, const bf16* qkv, const AttnShape& sh, int start,
                                          int len, int k0, int h, int tid) {
#pragma unroll
  for (int i = 0; i < 4; i++) {  // K and V: 64 rows × 8 chunks each
    const int c = tid + i * kAThreads, r = c >> 3, ch = c & 7, key = k0 + r;
    const bool ok = key < len;
    const bf16* src = qkv + (ok ? size_t(start + key) * sh.ld_qkv + h * kHeadDim + ch * 8 : 0);
    const int off = r * 128 + ((ch ^ (r & 7)) << 4);
    cp16(ks + off, src + (ok ? sh.off_k : 0), ok);
    cp16(vs + off, src + (ok ? sh.off_v : 0), ok);
  }
}

// FORM 0: P bf16 (the base) · 1: P901, P as a bf16 pair through two PV MMAs · 2: P902, P fp16 and V converted to
// fp16 in registers, one PV MMA
template <int FORM>
__global__ void __launch_bounds__(kAThreads) k_attn(const bf16* __restrict__ qkv, bf16* __restrict__ o,
                                                    const int4* __restrict__ tiles, const AttnShape sh) {
  __shared__ __align__(128) uint8_t qs[AQ * 128];
  __shared__ __align__(128) uint8_t kvs[2][2][AK * 128];
  const int4 tl = tiles[blockIdx.x];
  const int start = tl.x, len = tl.y, q0 = tl.z, h = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int c = tid + i * kAThreads, r = c >> 3, ch = c & 7, q = q0 + r;
    const bool ok = q < len;
    cp16(qs + r * 128 + ((ch ^ (r & 7)) << 4), qkv + (ok ? size_t(start + q) * sh.ld_qkv + h * kHeadDim + ch * 8 : 0),
         ok);
  }
  a_load_kv(kvs[0][0], kvs[0][1], qkv, sh, start, len, 0, h, tid);
  cp_commit();
  const int nkt = (len + AK - 1) / AK;
  uint32_t qf[4][4];
  float oacc[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) oacc[j][e] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  for (int kt = 0; kt < nkt; kt++) {
    if (kt + 1 < nkt) a_load_kv(kvs[(kt + 1) & 1][0], kvs[(kt + 1) & 1][1], qkv, sh, start, len, (kt + 1) * AK, h, tid);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if (kt == 0) {
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const int r = warp * 16 + (lane & 15), ch = s * 2 + (lane >> 4);
        ldsm4(qf[s], qs + r * 128 + ((ch ^ (r & 7)) << 4));
      }
    }
    const uint8_t* ks = kvs[kt & 1][0];
    const uint8_t* vs = kvs[kt & 1][1];
    float sacc[8][4];
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) sacc[j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {  // key tiles 2jj, 2jj + 1
        uint32_t b[4];
        const int mi = lane >> 3, r = (2 * jj + (mi >> 1)) * 8 + (lane & 7), ch = 2 * s + (mi & 1);
        ldsm4(b, ks + r * 128 + ((ch ^ (r & 7)) << 4));
        mma(sacc[2 * jj], qf[s], b[0], b[1]);
        mma(sacc[2 * jj + 1], qf[s], b[2], b[3]);
      }
    }
    // mask keys past the sequence, online softmax (rows g, g + 8 of this warp's 16)
    const int kbase = kt * AK;
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = kbase + j * 8 + 2 * t + (e & 1);
        float v = key < len ? sacc[j][e] * kScaleLog2 : -INFINITY;
        sacc[j][e] = v;
        mx[e >> 1] = fmaxf(mx[e >> 1], v);
      }
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      const float mn = fmaxf(mrow[r], mx[r]);
      corr[r] = mrow[r] == -INFINITY ? 0.f : ex2(mrow[r] - mn);
      mrow[r] = mn;
      lrow[r] *= corr[r];
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      oacc[j][0] *= corr[0], oacc[j][1] *= corr[0], oacc[j][2] *= corr[1], oacc[j][3] *= corr[1];
    }
    uint32_t pf[4][4], pl[4][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float p[4];
#pragma unroll
      for (int e = 0; e < 4; e++) p[e] = ex2(sacc[j][e] - mrow[e >> 1]);
      lrow[0] += p[0] + p[1], lrow[1] += p[2] + p[3];  // fp32 P sums (FlashAttention-2), bf16 P for the PV MMA
      if constexpr (FORM == 2) {
        pf[j >> 1][(j & 1) * 2 + 0] = pack_h2(p[0], p[1]);
        pf[j >> 1][(j & 1) * 2 + 1] = pack_h2(p[2], p[3]);
      } else {
        pf[j >> 1][(j & 1) * 2 + 0] = pack_bf2(p[0], p[1]);
        pf[j >> 1][(j & 1) * 2 + 1] = pack_bf2(p[2], p[3]);
      }
      if constexpr (FORM == 1) {  // P901: P's remainder past its bf16 as a second bf16 (P ≈ hi + lo to ~16 bits)
        const uint32_t h0 = pf[j >> 1][(j & 1) * 2 + 0], h1 = pf[j >> 1][(j & 1) * 2 + 1];
        pl[j >> 1][(j & 1) * 2 + 0] = pack_bf2(p[0] - __uint_as_float(h0 << 16), p[1] - __uint_as_float(h0 & 0xffff0000u));
        pl[j >> 1][(j & 1) * 2 + 1] = pack_bf2(p[2] - __uint_as_float(h1 << 16), p[3] - __uint_as_float(h1 & 0xffff0000u));
      }
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {  // keys 16u … 16u + 15
      const uint32_t a4[4] = {pf[u][0], pf[u][1], pf[u][2], pf[u][3]};
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {  // dim tiles 2jj, 2jj + 1
        uint32_t b[4];
        const int mi = lane >> 3, r = u * 16 + (mi & 1) * 8 + (lane & 7), ch = 2 * jj + (mi >> 1);
        ldsm4t(b, vs + r * 128 + ((ch ^ (r & 7)) << 4));
        if constexpr (FORM == 2) {
          mma_h(oacc[2 * jj], a4, bf2_to_h2(b[0]), bf2_to_h2(b[1]));
          mma_h(oacc[2 * jj + 1], a4, bf2_to_h2(b[2]), bf2_to_h2(b[3]));
          continue;
        }
        mma(oacc[2 * jj], a4, b[0], b[1]);
        mma(oacc[2 * jj + 1], a4, b[2], b[3]);
        if constexpr (FORM == 1) {
          const uint32_t l4[4] = {pl[u][0], pl[u][1], pl[u][2], pl[u][3]};
          mma(oacc[2 * jj], l4, b[0], b[1]);
          mma(oacc[2 * jj + 1], l4, b[2], b[3]);
        }
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int q = q0 + warp * 16 + g + r * 8;
    if (q >= len) continue;
    const float inv = 1.f / lrow[r];
    bf16* orow = o + size_t(start + q) * sh.ld_o + h * kHeadDim;
#pragma unroll
    for (int j = 0; j < 8; j++)
      *reinterpret_cast<uint32_t*>(orow + j * 8 + 2 * t) = pack_bf2(oacc[j][2 * r] * inv, oacc[j][2 * r + 1] * inv);
  }
}

}  // namespace

int attn_tiles(const int* seq_rows, int nseq, int* tiles, int cap) {
  int n = 0, start = 0;
  for (int i = 0; i < nseq; i++) {
    for (int q0 = 0; q0 < seq_rows[i]; q0 += AQ) {
      if (n >= cap) qlog::fail("vit", "attention tiles > %d", cap);
      tiles[4 * n] = start, tiles[4 * n + 1] = seq_rows[i], tiles[4 * n + 2] = q0, tiles[4 * n + 3] = 0;
      n++;
    }
    start += seq_rows[i];
  }
  return n;
}

void attn(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s) {
  if (ntiles <= 0) return;
  if (sh.heads <= 0 || sh.ld_qkv % 8 || sh.off_k % 8 || sh.off_v % 8 || sh.ld_o % 2 ||
      sh.off_k < long(sh.heads) * kHeadDim || sh.off_v < sh.off_k + long(sh.heads) * kHeadDim ||
      sh.ld_qkv < sh.off_v + long(sh.heads) * kHeadDim || sh.ld_o < long(sh.heads) * kHeadDim)
    qlog::fail("vit", "attention shape: %d heads, ld %ld, k %ld, v %ld, ld_o %ld", sh.heads, sh.ld_qkv, sh.off_k,
               sh.off_v, sh.ld_o);
  if (sh.p16)  // P902 vit_p16
    k_attn<2><<<dim3(unsigned(ntiles), unsigned(sh.heads)), kAThreads, 0, s>>>(qkv, o,
                                                                             reinterpret_cast<const int4*>(tiles), sh);
  else if (sh.p32)  // P901 vit_p32
    k_attn<1><<<dim3(unsigned(ntiles), unsigned(sh.heads)), kAThreads, 0, s>>>(qkv, o,
                                                                                reinterpret_cast<const int4*>(tiles), sh);
  else
    k_attn<0><<<dim3(unsigned(ntiles), unsigned(sh.heads)), kAThreads, 0, s>>>(qkv, o,
                                                                                 reinterpret_cast<const int4*>(tiles), sh);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace vit
}  // namespace PLUS_NS
