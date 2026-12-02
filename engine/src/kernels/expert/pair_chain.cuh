// pair_chain.cuh — expert GEMM library, the skeleton's decode / mid chain (kernels/expert/expert.h): one warp streams a
// pair tile's super-chunks (fmt_nvfp4 Pairs layout, two in flight) against NB n8 activation row tiles, every output an
// fp32 MMA chain over all of K in k order, under a format policy:
//   pair_chain     NVFP4 W4A16 (fmt_nvfp4 dq_pair → mma.m16n8k16 bf16); B = the rows in B-fragment order (bf16)
//   pair_chain_a4  NVFP4 W4A4 (fmt_nvfp4_a4 mma kind::mxf4nvf4); B = the rows' e2m1 bytes + ue4m3 scales;
//                  CS: the weight scales from the compressed (cs) layout, the same scale bytes reach the MMA
//   quant_h16      the W4A4 gate/up epilogue's NVFP4 quantization of a 16-inter h block (the down input)
// The engine's items around it pick the pair, the rows and the epilogue (SwiGLU, scales, combine).
#pragma once
#include "core/common.h"
#include "kernels/expert/fmt_nvfp4.cuh"
#include "kernels/expert/fmt_nvfp4_a4.cuh"
#include "kernels/moe_common/sync.cuh"

namespace PLUS_NS::expert {

using moe_common::ld_stream;

__device__ __forceinline__ void mma_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct Super {
  uint4 w[4];
  uint2 s;  // scale words (h = 0, 1) of row r = lane / 4 at chunk g = lane % 4 (the block is in lane order)
  uint32_t nw;  // P1200: the lane's nibble word and the super-chunk's slots (s is built from them at use)
  uint4 sl;
};
__device__ __forceinline__ uint32_t ld_stream4(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
// P1200: one pair's compressed view (fmt_nvfp4_a4.cuh cs): codes, nibble words, slots of its super-chunks; the header's
// bases of this lane's rows, escape bitmap and first pool block (read at the first use)
struct PairCS {
  const uint8_t *codes, *nib, *sl, *hdr, *pool;
  int w;  // the lane's word index 16·(t >> 1) + 2g + (t & 1)
  uint32_t blo, bhi, bm, b0;
  bool hv;
};
template <class F>
__device__ __forceinline__ PairCS pair_cs(const uint8_t* blk, const uint8_t* pool, bool up, int pair, int lane) {
  using C = nvfp4a4::cs::Layout<F>;
  const int nsc = up ? F::kUpSC : F::kDnSC, g = lane >> 2, t = lane & 3;
  PairCS P;
  P.codes = blk + (up ? C::kUC : C::kDC) + size_t(pair) * nsc * 2048;
  P.nib = blk + (up ? C::kUN : C::kDN) + size_t(pair) * nsc * 128;
  P.sl = blk + (up ? C::kUS : C::kDS) + size_t(pair) * nsc * 16;
  P.hdr = blk + (up ? C::kUH : C::kDH) + size_t(pair) * 48;
  P.pool = pool;
  P.w = 16 * (t >> 1) + 2 * g + (t & 1);
  P.hv = false;
  return P;
}
__device__ __forceinline__ void pair_cs_hdr(PairCS& P) {
  const uint32_t b = __ldg(reinterpret_cast<const uint16_t*>(P.hdr) + (P.w & 15));
  P.blo = b & 255u, P.bhi = b >> 8;
  P.bm = __ldg(reinterpret_cast<const uint32_t*>(P.hdr + 32));
  P.b0 = __ldg(reinterpret_cast<const uint32_t*>(P.hdr + 36));
  P.hv = true;
}
__device__ __forceinline__ uint2 ld_stream8(const void* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
// a super-chunk: four 512-B weight requests and one 256-B scale request (every lane a distinct 8 B)
__device__ __forceinline__ void super_load(Super& d, const uint8_t* p, int lane) {
#pragma unroll
  for (int g = 0; g < 4; g++) d.w[g] = ld_stream(p + g * 512 + lane * 16);
  d.s = ld_stream8(p + 2048 + 8 * lane);
}
// P1200: four 512-B code requests, one 128-B nibble request, the 16-B slots (one request, every lane the same)
__device__ __forceinline__ void super_load_cs(Super& d, const PairCS& P, int sc, int lane) {
#pragma unroll
  for (int g = 0; g < 4; g++) d.w[g] = ld_stream(P.codes + size_t(sc) * 2048 + g * 512 + lane * 16);
  d.nw = ld_stream4(P.nib + size_t(sc) * 128 + 4 * P.w);
  d.sl = ld_stream(P.sl + size_t(sc) * 16);
}
// P1200: the expanded scale words of a loaded super-chunk (the header read at the first use; an escaped super-chunk's
// words from the pool — a dependent load, rare)
__device__ __forceinline__ void super_scales_cs(Super& d, PairCS& P, int sc, int lane) {
  namespace C = nvfp4a4::cs;
  if (!P.hv) pair_cs_hdr(P);
  if ((P.bm >> sc) & 1u) {
    const uint32_t b = P.b0 + __popc(P.bm & ((1u << sc) - 1u));
    d.s = ld_stream8(P.pool + size_t(b) * 256 + 8 * lane);
    return;
  }
  d.s.x = C::patch(C::expand(d.nw, 0, P.blo), d.sl, P.w, 0);
  d.s.y = C::patch(C::expand(d.nw, 1, P.bhi), d.sl, P.w, 1);
}
// one super-chunk of a pair × NB n8 row tiles; b[n][g] = the rows' B words of chunk g (uint4: k-steps 2g, 2g+1)
template <int NB>
__device__ __forceinline__ void super_mma(const Super& c, const uint4 (&b)[NB][4], float (&acc)[2][NB][4]) {
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const int src = (threadIdx.x & 28) | g;  // lane (r, g) holds row r's words of chunk g
    const uint32_t sw[2] = {__shfl_sync(~0u, c.s.x, src), __shfl_sync(~0u, c.s.y, src)};
#pragma unroll
    for (int h = 0; h < 2; h++) {
      uint32_t a0[4], a1[4];
      nvfp4::dq_pair(c.w[g], sw[h], h, a0, a1);
#pragma unroll
      for (int n = 0; n < NB; n++) {
        const uint32_t b0 = h ? b[n][g].z : b[n][g].x, b1 = h ? b[n][g].w : b[n][g].y;
        mma_bf16(acc[0][n], a0, b0, b1);
        mma_bf16(acc[1][n], a1, b0, b1);
      }
    }
  }
}
// stream NSC super-chunks of a pair (two in flight) against NB n8 rows of B rows src[n] (frag order, K = 128·NSC)
template <int NB, int NSC>
__device__ __forceinline__ void pair_chain(const uint8_t* W, Super& c0, Super& c1, const bf16* const (&src)[NB],
                                           int lane, float (&acc)[2][NB][4]) {
  const int q = lane & 3;
  if constexpr (NB == 1) {  // B words of a super-chunk requested with its weights (two in flight)
    auto ldb = [&](uint4 (&b)[1][4], int sc) {
#pragma unroll
      for (int g = 0; g < 4; g++)
        b[0][g] = src[0] ? __ldcg(reinterpret_cast<const uint4*>(src[0] + 32 * (4 * sc + g) + 8 * q))
                         : make_uint4(0, 0, 0, 0);
    };
    uint4 b0[1][4], b1[1][4];
    ldb(b0, 0);
    ldb(b1, 1);
#pragma unroll 1
    for (int sc = 0; sc < NSC; sc += 2) {
      super_mma<1>(c0, b0, acc);
      if (sc + 2 < NSC) {
        super_load(c0, W + size_t(sc + 2) * nvfp4::kSuperB, lane);
        ldb(b0, sc + 2);
      }
      super_mma<1>(c1, b1, acc);
      if (sc + 3 < NSC) {
        super_load(c1, W + size_t(sc + 3) * nvfp4::kSuperB, lane);
        ldb(b1, sc + 3);
      }
    }
  } else {  // NB = 2: B words loaded per super-chunk (registers)
#pragma unroll 1
  for (int sc = 0; sc < NSC; sc += 2) {
    uint4 b[NB][4];
#pragma unroll
    for (int n = 0; n < NB; n++)
#pragma unroll
      for (int g = 0; g < 4; g++)
        b[n][g] = src[n] ? __ldcg(reinterpret_cast<const uint4*>(src[n] + 32 * (4 * sc + g) + 8 * q))
                         : make_uint4(0, 0, 0, 0);
    super_mma<NB>(c0, b, acc);
    if (sc + 2 < NSC) super_load(c0, W + size_t(sc + 2) * nvfp4::kSuperB, lane);
#pragma unroll
    for (int n = 0; n < NB; n++)
#pragma unroll
      for (int g = 0; g < 4; g++)
        b[n][g] = src[n] ? __ldcg(reinterpret_cast<const uint4*>(src[n] + 32 * (4 * sc + 4 + g) + 8 * q))
                         : make_uint4(0, 0, 0, 0);
    super_mma<NB>(c1, b, acc);
    if (sc + 3 < NSC) super_load(c1, W + size_t(sc + 3) * nvfp4::kSuperB, lane);
  }
  }
}

// ---- fmt_nvfp4_a4 decode chain: a super-chunk = two k64 steps; B = the rows' e2m1 bytes + ue4m3 scales -------------
template <int NB>
struct BA4 {             // a super-chunk's B operands of NB n8 row tiles
  uint32_t b[NB][2][2];  // [n8][kk][b0, b1]
  uint32_t s[NB][2];     // [n8][kk] sfb
};
// B rows src[n] (e2m1 bytes, K/2 a row) / ssrc[n] (scales, K/16 a row): lane (g, t) of row g
template <int NB>
__device__ __forceinline__ void ldb_a4(BA4<NB>& d, const uint8_t* const (&src)[NB], const uint8_t* const (&ssrc)[NB],
                                       int sc, int lane) {
  const int t = lane & 3;
#pragma unroll
  for (int n = 0; n < NB; n++)
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const int j = 2 * sc + kk;
      d.b[n][kk][0] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(src[n] + 32 * j + 4 * t)) : 0u;
      d.b[n][kk][1] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(src[n] + 32 * j + 16 + 4 * t)) : 0u;
      d.s[n][kk] = src[n] ? __ldcg(reinterpret_cast<const uint32_t*>(ssrc[n] + 4 * j)) : 0u;
    }
}
template <int NB>
__device__ __forceinline__ void super_mma_a4(const Super& c, const BA4<NB>& b, float (&acc)[2][NB][4], int lane) {
#pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    uint32_t sfa[2];
#pragma unroll
    for (int T = 0; T < 2; T++) {  // lane (g, 2kk + T) holds rows g / g+8 of tile T at step kk
      const int src = (lane & 28) | (2 * kk + T);
      const uint32_t w0 = __shfl_sync(~0u, c.s.x, src), w1 = __shfl_sync(~0u, c.s.y, src);
      sfa[T] = (lane & 1) ? w1 : w0;
    }
#pragma unroll
    for (int n = 0; n < NB; n++) {
      nvfp4a4::mma(acc[0][n], c.w[2 * kk], b.b[n][kk][0], b.b[n][kk][1], sfa[0], b.s[n][kk]);
      nvfp4a4::mma(acc[1][n], c.w[2 * kk + 1], b.b[n][kk][0], b.b[n][kk][1], sfa[1], b.s[n][kk]);
    }
  }
}
template <int NB, int NSC, bool CS>
__device__ __forceinline__ void pair_chain_a4(const uint8_t* W, PairCS& P, Super& c0, Super& c1,
                                              const uint8_t* const (&src)[NB], const uint8_t* const (&ssrc)[NB], int lane,
                                              float (&acc)[2][NB][4]) {
  BA4<NB> b0, b1;
  ldb_a4<NB>(b0, src, ssrc, 0, lane);
  ldb_a4<NB>(b1, src, ssrc, 1, lane);
#pragma unroll 1
  for (int sc = 0; sc < NSC; sc += 2) {
    if constexpr (CS) super_scales_cs(c0, P, sc, lane);
    super_mma_a4<NB>(c0, b0, acc, lane);
    if (sc + 2 < NSC) {
      if constexpr (CS) super_load_cs(c0, P, sc + 2, lane);
      else super_load(c0, W + size_t(sc + 2) * nvfp4::kSuperB, lane);
      ldb_a4<NB>(b0, src, ssrc, sc + 2, lane);
    }
    if constexpr (CS) super_scales_cs(c1, P, sc + 1, lane);
    super_mma_a4<NB>(c1, b1, acc, lane);
    if (sc + 3 < NSC) {
      if constexpr (CS) super_load_cs(c1, P, sc + 3, lane);
      else super_load(c1, W + size_t(sc + 3) * nvfp4::kSuperB, lane);
      ldb_a4<NB>(b1, src, ssrc, sc + 3, lane);
    }
  }
}
// h of a gate/up pair-tile (16 inter = one 16-k block of the down input) → NVFP4: lane (r, q) holds inter r (v0) and
// r + 8 (v1) of one row; the block maximum over the 8 r lanes, codes paired with lane r ^ 1 into bytes
__device__ __forceinline__ void quant_h16(float v0, float v1, float gs, float rgs, int lane, bool ok, uint8_t* hrow,
                                          uint8_t* hsrow, int blk) {
  float am = fmaxf(fabsf(v0), fabsf(v1));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 4));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 8));
  am = fmaxf(am, __shfl_xor_sync(~0u, am, 16));
  float os;
  const uint32_t sb = nvfp4a4::block_scale(am, gs, rgs, os);
  const float p0 = __shfl_xor_sync(~0u, v0, 4), p1 = __shfl_xor_sync(~0u, v1, 4);
  const int r = lane >> 2;
  if (ok && !(r & 1)) {
    hrow[8 * blk + (r >> 1)] = uint8_t(nvfp4a4::e2m1x2(v0, p0, os));
    hrow[8 * blk + 4 + (r >> 1)] = uint8_t(nvfp4a4::e2m1x2(v1, p1, os));
    if (r == 0) hsrow[blk] = uint8_t(sb);
  }
}


}  // namespace PLUS_NS::expert
