// fmt_nvfp4_a4.cuh — expert GEMM library, format policy NVFP4 W4A4 (kernels/expert/expert.h): NVFP4
// weights × NVFP4 activations (W4A4, a checkpoint's `NVFP4` label for experts), native block-scaled MMA
// mma.sync m16n8k64 kind::mxf4nvf4 scale_vec::4X (e2m1 × e2m1, ue4m3 per 16 k, fp32 accumulate).
//
// Fragments (measured on GB10 with moe_probe_a4, lane g = lane / 4, t = lane % 4; a k64 row segment = 32 bytes of the
// row-major e2m1 codes, low nibble = lower k):
//   A a0 = row g bytes 4t … 4t+3, a1 = row g+8 bytes 4t …, a2 = row g bytes 16+4t …, a3 = row g+8 bytes 16+4t …
//   B b0 = column g bytes 4t …, b1 = column g bytes 16+4t …        (a token row of the quantized activation, as stored)
//   sfa = the 4 ue4m3 scales (k blocks 0 … 3 in bytes 0 … 3) of A row g + 8·(lane & 1); sfb = those of B column g
//   D  d0, d1 = (row g, columns 2t, 2t+1), d2, d3 = (row g+8, …)
// Weight layout: the same pair / super-chunk grid as fmt_nvfp4 Pairs<H, I> (2304 B per pair per 128 k, so the same block sizes,
// queue items and prefetch depth), a super-chunk = two k64 steps kk:
//   [w = 2·kk + T][lane][16 B] = {a0, a1, a2, a3} of tile T at k64 step kk                                    2048 B
//   [lane][8 B]: lane (g, t) holds k64 step kk = t >> 1, tile T = t & 1: {scales of row g, scales of row g+8}    256 B
//   (a lane's sfa for (kk, T) is word lane & 1 of lane (g, 2·kk + T): two shuffles; one 256-B request)
// Activation quantization (upstream vLLM: ref_nvfp4_quant / scaled_fp4_quant semantics, the IEEE form): per row and
// 16-k block, gs = 1 / input_scale,
//   sf  = e4m3_rn(min(gs · (amax · fp32(1/6)), 448)),   os = sf ≠ 0 ? 1 / (sf · (1 / gs)) : 0,
//   q   = e2m1_rn(clamp(x · os, ±6))                    (cvt.rn.satfinite = the reference's thresholds)
// and the GEMM output = acc · α, α = weight_scale_2 · input_scale (upstream's g_alphas).
#pragma once
#include <cstring>

#include "kernels/expert/fmt_nvfp4.cuh"

namespace PLUS_NS::expert::nvfp4a4 {

using nvfp4::kSuperB;

__device__ __forceinline__ void mma(float d[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// ---- activation quantization (one 16-k block) ------------------------------------------------------------------------
constexpr float kInv6 = 1.0f / 6.0f;  // fp32(1/6), the reference's FLOAT4_E2M1_MAX_RECIPROCAL in fp32
// block scale byte and the multiplier os for a block with absolute maximum amax (bf16 values, so exact), gs = 1/input_scale
__device__ __forceinline__ uint32_t block_scale(float amax, float gs, float rgs, float& os) {
  const float v = fminf(__fmul_rn(gs, __fmul_rn(amax, kInv6)), 448.0f);
  const uint32_t b = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
  __nv_fp8_e4m3 f;
  f.__x = uint8_t(b);
  const float sf = float(f);
  os = sf != 0.f ? __frcp_rn(__fmul_rn(sf, rgs)) : 0.f;
  return b;
}
// two values → one byte of e2m1 codes (x0 in the low nibble), x · os rounded to nearest even, saturating at ±6
__device__ __forceinline__ uint32_t e2m1x2(float x0, float x1, float os) {
  const float a = __fmul_rn(x0, os), b = __fmul_rn(x1, os);
  uint16_t d;
  asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }" : "=h"(d) : "f"(a), "f"(b));
  return d & 0xFFu;
}

// ---- pack (device kernel): checkpoint layout → pair super-chunks ---------------------------------------------------
// grid: one thread per 16-B piece of the expert block (weights: (pair, super-chunk, w, lane); scales: (pair,
// super-chunk, two lanes))
template <class P>
__global__ void k_pack(nvfp4::PackSrc a) {
  constexpr int kUpW = P::kUpPairs * P::kUpSC * 4 * 32, kDnW = P::kDnPairs * P::kDnSC * 4 * 32;
  constexpr int kUpS = P::kUpPairs * P::kUpSC * 16, kDnS = P::kDnPairs * P::kDnSC * 16;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= kUpW + kDnW + kUpS + kDnS) return;
  const ExpertSrc& s = a.s;
  auto rows = [&](bool up, int pair, int t, int rr, const uint8_t*& w, const uint8_t*& sc) {
    if (up) {
      const int row = 16 * pair + rr;
      w = t ? s.up + size_t(row) * s.ld_up : s.gate + size_t(row) * s.ld_gate;
      sc = t ? s.up_s + size_t(row) * s.ld_up_s : s.gate_s + size_t(row) * s.ld_gate_s;
    } else {
      const int row = 32 * pair + 16 * t + rr;
      w = s.down + size_t(row) * s.ld_down;
      sc = s.down_s + size_t(row) * s.ld_down_s;
    }
  };
  auto word = [](const uint8_t* p) {  // 4 bytes, possibly unaligned rows: byte loads
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
  };
  if (id < kUpW + kDnW) {
    const bool up = id < kUpW;
    const int x = up ? id : id - kUpW, lane = x & 31, w = (x >> 5) & 3, rest = x >> 7;
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc, g = lane >> 2, t = lane & 3;
    const int kk = w >> 1, T = w & 1, kb = 32 * (2 * sc + kk);  // byte offset of the k64 step in a row
    const uint8_t *r0, *r8, *dummy;
    rows(up, pair, T, g, r0, dummy);
    rows(up, pair, T, g + 8, r8, dummy);
    const uint4 v = make_uint4(word(r0 + kb + 4 * t), word(r8 + kb + 4 * t), word(r0 + kb + 16 + 4 * t),
                               word(r8 + kb + 16 + 4 * t));
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) + size_t(sc) * kSuperB +
                 (w * 32 + lane) * 16;
    *reinterpret_cast<uint4*>(d) = v;
  } else {
    const int y = id - kUpW - kDnW;
    const bool up = y < kUpS;
    const int x = up ? y : y - kUpS, lp = x & 15, rest = x >> 4;  // lanes 2lp, 2lp+1
    const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc;
    uint32_t v[4];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int lane = 2 * lp + h, g = lane >> 2, t = lane & 3, kk = t >> 1, T = t & 1, kq = 4 * (2 * sc + kk);
      const uint8_t *dummy, *s0, *s8;
      rows(up, pair, T, g, dummy, s0);
      rows(up, pair, T, g + 8, dummy, s8);
      v[2 * h] = word(s0 + kq);
      v[2 * h + 1] = word(s8 + kq);
    }
    uint8_t* d = a.dst + (up ? 0 : P::kUpBytes) + size_t(pair) * (up ? P::kUpPairB : P::kDnPairB) + size_t(sc) * kSuperB +
                 2048 + 16 * lp;
    *reinterpret_cast<uint4*>(d) = make_uint4(v[0], v[1], v[2], v[3]);
  }
}
template <class P>
inline int pack_threads() { return P::kUpPairs * P::kUpSC * (4 * 32 + 16) + P::kDnPairs * P::kDnSC * (4 * 32 + 16); }

// ---- P1200 moe_scale4: the weight scales read compressed (4-bit codes on a per-row base, exceptions in slots) -------
// Expert block in regions (all 128-B aligned): gate/up codes [64 pairs][32 sc][2048 B] (the super-chunk code layout
// above) · down codes [128][8][2048] · gate/up nibble words [64][32][128 B] · down [128][8][128] · gate/up slots
// [64][32][16 B] · down [128][8][16] · gate/up pair headers [64][48 B] · down [128][48] = 6,743,040 B (expanded:
// 7,077,888; −4.73 %).
//   header   bytes (2g + T)·2 + i = the base b of tile T, row g + 8i (b ≤ 111: the 16-code window b … b + 15 holding the
//            most of the row's scales over the pair's whole K, lowest b on ties); [32] u32 escape bitmap (bit sc: that
//            super-chunk's scales are in the layer's escape pool), [36] u32 its first pool block
//   nibbles  word w = 16·kk + 2g + T (the k64 step kk, tile T, rows g / g + 8): byte j = d(row g, k16 block j) in the low
//            nibble, d(row g + 8, j) in the high one, d = scale − b; so (w & 0x0F0F0F0F) + b·0x01010101 is the expanded
//            word of row g (no carries: b + 15 ≤ 0x7E) — lane (g, t) reads word 16·(t >> 1) + 2g + (t & 1)
//   slots    8 × u16, (w << 10) | (i << 9) | (j << 7) | scale for the scales outside their window (nibble 0), in (w, i, j)
//            order, 0xFFFF after the last; a super-chunk with more than 8 escapes whole: its 256 B of expanded scales
//            (the layout above: [lane][8 B]) in the pool block first + popc(bitmap below sc)
// Every scale byte reaches the MMA unchanged: the same operands, same bits as the expanded layout.
namespace cs {
template <class P>  // the regions of an expert block of P (fmt_nvfp4 Pairs)
struct Layout {
  static constexpr size_t kUC = 0, kDC = kUC + size_t(P::kUpPairs) * P::kUpSC * 2048;
  static constexpr size_t kUN = kDC + size_t(P::kDnPairs) * P::kDnSC * 2048;
  static constexpr size_t kDN = kUN + size_t(P::kUpPairs) * P::kUpSC * 128, kUS = kDN + size_t(P::kDnPairs) * P::kDnSC * 128;
  static constexpr size_t kDS = kUS + size_t(P::kUpPairs) * P::kUpSC * 16, kUH = kDS + size_t(P::kDnPairs) * P::kDnSC * 16;
  static constexpr size_t kDH = kUH + size_t(P::kUpPairs) * 48, kExpert = kDH + size_t(P::kDnPairs) * 48;
  static_assert(kExpert % 128 == 0, "cs layout");
};
constexpr int kSlots = 8;
constexpr uint32_t kNone = 0xFFFFu;

// one super-chunk's 256 scales from the decoded scale rows: s(T, row, k16 block) of pair `pair` (up: gate / up rows
// 16·pair + row; down: rows 32·pair + 16·T + row), k16 blocks 8·sc + 4·kk + j
__device__ __forceinline__ const uint8_t* srow(const ExpertSrc& s, bool up, int pair, int T, int rr) {
  if (up) {
    const int row = 16 * pair + rr;
    return T ? s.up_s + size_t(row) * s.ld_up_s : s.gate_s + size_t(row) * s.ld_gate_s;
  }
  const int row = 32 * pair + 16 * T + rr;
  return s.down_s + size_t(row) * s.ld_down_s;
}
// a lane's word w = 16·kk + 2g + T of super-chunk sc: its 8 scales (row g: bytes 0–3, row g + 8: 4–7) and the bases
__device__ __forceinline__ void lane_scales(const ExpertSrc& s, bool up, int pair, int sc, int w, uint8_t (&v)[8]) {
  const int kk = w >> 4, g = (w >> 1) & 7, T = w & 1;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint8_t* r = srow(s, up, pair, T, g + 8 * i) + 8 * sc + 4 * kk;
#pragma unroll
    for (int j = 0; j < 4; j++) v[4 * i + j] = r[j];
  }
}

// bases: one warp per (matrix row): the window over the row's whole K (gate / up 256 scales, down 64)
template <class P>
__global__ void k_base(ExpertSrc s, uint8_t* blk) {
  using L = Layout<P>;
  const int lane = threadIdx.x & 31, wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (wid >= 2 * P::kI + P::kH) return;
  const bool up = wid < 2 * P::kI;
  const uint8_t* r;
  int n, pair, T, rr;
  if (up) {
    T = wid >= P::kI;
    const int row = wid - T * P::kI;
    pair = row >> 4, rr = row & 15;
    r = T ? s.up_s + size_t(row) * s.ld_up_s : s.gate_s + size_t(row) * s.ld_gate_s;
    n = P::kH / 16;
  } else {
    const int row = wid - 2 * P::kI;
    pair = row >> 5, T = (row >> 4) & 1, rr = row & 15;
    r = s.down_s + size_t(row) * s.ld_down_s;
    n = P::kI / 16;
  }
  // count(b) for b = lane + 32m (b ≤ 111), each lane over all n scales
  int cnt[4] = {0, 0, 0, 0};
  for (int k = 0; k < n; k++) {
    const int v = r[k];
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const int b = lane + 32 * m;
      cnt[m] += (v >= b && v <= b + 15);
    }
  }
  unsigned best = 0;  // key: count (high) ‖ 127 − b (low): max = most scales, then the lowest b
#pragma unroll
  for (int m = 0; m < 4; m++) {
    const int b = lane + 32 * m;
    if (b <= 111) best = max(best, unsigned(cnt[m]) << 8 | unsigned(127 - b));
  }
  best = __reduce_max_sync(~0u, best);
  if (lane == 0) {
    uint8_t* h = blk + (up ? L::kUH + size_t(pair) * 48 : L::kDH + size_t(pair) * 48);
    h[(2 * (rr & 7) + T) * 2 + (rr >> 3)] = uint8_t(127 - (best & 255));
  }
}
// a lane's nibble word, its exceptions (count, entries in (i, j) order) against the header bases
__device__ __forceinline__ uint32_t lane_word(const uint8_t (&v)[8], const uint8_t* h, int w, uint16_t (&ex)[8], int& nex) {
  const int g = (w >> 1) & 7, T = w & 1;
  uint32_t nw = 0;
  nex = 0;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int b = h[(2 * g + T) * 2 + i];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int d = int(v[4 * i + j]) - b;
      if (d >= 0 && d <= 15) nw |= uint32_t(d) << (8 * j + 4 * i);
      else ex[nex++] = uint16_t(w << 10 | i << 9 | j << 7 | v[4 * i + j]);
    }
  }
  return nw;
}
// records: one warp per (pair, sc), lane = word w. pass 0: escape flags (> 8 exceptions) into flag[]; pass 1: nibbles,
// slots, escaped super-chunks' expanded scales into the pool (header bitmap / first block from k_alloc)
template <class P, int PASS>
__global__ void k_rec(ExpertSrc s, uint8_t* blk, uint8_t* flag, uint8_t* pool) {
  using L = Layout<P>;
  const int lane = threadIdx.x & 31, wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  constexpr int NU = P::kUpPairs * P::kUpSC, ND = P::kDnPairs * P::kDnSC;
  if (wid >= NU + ND) return;
  const bool up = wid < NU;
  const int x = up ? wid : wid - NU, nsc = up ? P::kUpSC : P::kDnSC, pair = x / nsc, sc = x % nsc;
  const uint8_t* h = blk + (up ? L::kUH : L::kDH) + size_t(pair) * 48;
  uint8_t v[8];
  lane_scales(s, up, pair, sc, lane, v);
  uint16_t ex[8];
  int nex;
  const uint32_t nw = lane_word(v, h, lane, ex, nex);
  int pre = nex;  // exclusive prefix of the exception counts over lanes (word order)
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(~0u, pre, o);
    if (lane >= o) pre += y;
  }
  const int tot = __shfl_sync(~0u, pre, 31);
  pre -= nex;
  if (PASS == 0) {
    if (lane == 0) flag[wid] = tot > kSlots;
    return;
  }
  const uint32_t bm = *reinterpret_cast<const uint32_t*>(h + 32);
  if ((bm >> sc) & 1u) {  // escaped: the expanded 256 B, lane (g, t) = word 16·(t >> 1) + 2g + (t & 1)'s two words
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(h + 36) + __popc(bm & ((1u << sc) - 1u));
    const int g = lane >> 2, t = lane & 3, w = 16 * (t >> 1) + 2 * g + (t & 1);
    uint8_t u[8];
    lane_scales(s, up, pair, sc, w, u);
    uint2 o;
    memcpy(&o, u, 8);
    *reinterpret_cast<uint2*>(pool + size_t(b0) * 256 + 8 * lane) = o;
  }
  // nibbles (zero when escaped: never read) and slots
  *reinterpret_cast<uint32_t*>(blk + (up ? L::kUN : L::kDN) + size_t(x) * 128 + 4 * lane) = ((bm >> sc) & 1u) ? 0u : nw;
  uint16_t* sl = reinterpret_cast<uint16_t*>(blk + (up ? L::kUS : L::kDS) + size_t(x) * 16);
  if (!((bm >> sc) & 1u) && tot <= kSlots)  // (more without an escape: pool overflow, the load fails)
    for (int k = 0; k < nex; k++) sl[pre + k] = ex[k];
  __syncwarp();
  if (lane < kSlots && (((bm >> sc) & 1u) || lane >= tot)) sl[lane] = uint16_t(kNone);
}
// one thread per pair: escape bitmap and pool blocks (atomic count; the placement order does not matter)
template <class P>
__global__ void k_alloc(uint8_t* blk, const uint8_t* flag, unsigned* cnt, unsigned cap) {
  using L = Layout<P>;
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= P::kUpPairs + P::kDnPairs) return;
  const bool up = p < P::kUpPairs;
  const int pair = up ? p : p - P::kUpPairs, nsc = up ? P::kUpSC : P::kDnSC;
  const uint8_t* f = flag + (up ? pair * P::kUpSC : P::kUpPairs * P::kUpSC + pair * P::kDnSC);
  uint32_t bm = 0;
  for (int sc = 0; sc < nsc; sc++) bm |= uint32_t(f[sc]) << sc;
  const unsigned n = __popc(bm);
  unsigned b0 = 0;
  if (n) {
    b0 = atomicAdd(cnt, n);
    if (b0 + n > cap) bm = 0, b0 = 0xFFFFFFFFu, atomicAdd(cnt + 1, 1u);  // overflow: reported by the host
  }
  uint8_t* h = blk + (up ? L::kUH : L::kDH) + size_t(pair) * 48;
  *reinterpret_cast<uint32_t*>(h + 32) = bm;
  *reinterpret_cast<uint32_t*>(h + 36) = b0;
}
// codes only, into the code regions (k_pack's weight pieces)
template <class P>
__global__ void k_pack_codes(nvfp4::PackSrc a) {
  using L = Layout<P>;
  constexpr int kUpW = P::kUpPairs * P::kUpSC * 4 * 32, kDnW = P::kDnPairs * P::kDnSC * 4 * 32;
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= kUpW + kDnW) return;
  const ExpertSrc& s = a.s;
  const bool up = id < kUpW;
  const int x = up ? id : id - kUpW, lane = x & 31, w = (x >> 5) & 3, rest = x >> 7;
  const int nsc = up ? P::kUpSC : P::kDnSC, sc = rest % nsc, pair = rest / nsc, g = lane >> 2, t = lane & 3;
  const int kk = w >> 1, T = w & 1, kb = 32 * (2 * sc + kk);
  auto rowp = [&](int rr) -> const uint8_t* {
    if (up) {
      const int row = 16 * pair + rr;
      return T ? s.up + size_t(row) * s.ld_up : s.gate + size_t(row) * s.ld_gate;
    }
    return s.down + size_t(32 * pair + 16 * T + rr) * s.ld_down;
  };
  auto word = [](const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
  };
  const uint8_t *r0 = rowp(g), *r8 = rowp(g + 8);
  const uint4 v = make_uint4(word(r0 + kb + 4 * t), word(r8 + kb + 4 * t), word(r0 + kb + 16 + 4 * t),
                             word(r8 + kb + 16 + 4 * t));
  *reinterpret_cast<uint4*>(a.dst + (up ? L::kUC : L::kDC) + (size_t(pair) * nsc + sc) * 2048 + (w * 32 + lane) * 16) = v;
}

// ---- device decode --------------------------------------------------------------------------------------------------
// the expanded word of row g + 8i from a nibble word and that row's base b
__device__ __forceinline__ uint32_t expand(uint32_t nw, int i, uint32_t b) {
  return ((i ? nw >> 4 : nw) & 0x0F0F0F0Fu) + b * 0x01010101u;
}
// patch word `wd` (word index w, row half i) with the super-chunk's slots sl (4 × u32 = 8 entries, the same in every lane)
__device__ __forceinline__ uint32_t patch(uint32_t wd, const uint4& sl, int w, int i) {
  const uint32_t e[4] = {sl.x, sl.y, sl.z, sl.w};
#pragma unroll
  for (int k = 0; k < kSlots; k++) {
    const uint32_t x = (e[k >> 1] >> (16 * (k & 1))) & 0xFFFFu;
    if (x == kNone) break;  // warp-uniform
    if (int(x >> 9) == 2 * w + i) {
      const int sh = 8 * ((x >> 7) & 3);
      wd = (wd & ~(0xFFu << sh)) | ((x & 0x7Fu) << sh);
    }
  }
  return wd;
}
}  // namespace cs

}  // namespace PLUS_NS::expert::nvfp4a4
