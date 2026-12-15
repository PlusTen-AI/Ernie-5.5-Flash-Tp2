// gemm_impl.cuh — the format GEMM library's host side (contract: gemm.h): packing at upload, the activation
// quantization, and the dispatch of a call to the dec-kind skeleton kernel (gemm_dec.cuh) or the prefill-kind ones
// (gemm_pf.cuh, gemm_pffb.cuh) with the weight's format policy (gemm_fmt.cuh) — or, e8b, to its schedules (gemm_e8.cuh).
// Included once by the model's kernels/gemm/gemm.cu, which also defines gemm_model() (its SwiGLU clamp and schedule
// switches). The formats built: PLUS_GEMM_FB (fp8b + mxfp8_a8, default 1), PLUS_GEMM_E8 (e8b, default 0) — defined
// before the include; a format not built fails at upload. e8b with the model's own fused ops: PLUS_GEMM_HOOKS 1 and its
// struct GemmHooks (gemm_e8_ops.cuh) before the include.
#include "kernels/gemm/gemm.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>
#include <type_traits>

#include "core/log.h"
#include "core/tune.h"
// clang-format off
#include "kernels/gemm/gemm_fmt.cuh"
#include "kernels/gemm/gemm_dec.cuh"
#include "kernels/gemm/gemm_pf.cuh"
#include "kernels/gemm/gemm_pffb.cuh"
// clang-format on

#ifndef PLUS_GEMM_E8
#define PLUS_GEMM_E8 0
#endif
#ifndef PLUS_GEMM_FB
#define PLUS_GEMM_FB 1
#endif
#ifndef PLUS_GEMM_MX4  // mx4_a8 (MXFP4 weights, FP8 activations) on fp8b's skeleton: built only where a model asks
#define PLUS_GEMM_MX4 0
#endif
#ifndef PLUS_GEMM_HOOKS
#define PLUS_GEMM_HOOKS 0
#endif
#if PLUS_GEMM_E8
#include "kernels/gemm/gemm_e8.cuh"
#endif

namespace PLUS_NS {
namespace {

using gk::fmt_fp8b;
using gk::fmt_mx4_a8;
using gk::fmt_mxfp8_a8;

constexpr int kMaxSmem = kSmemBlock;

template <class F>
void parallel_for(int n, F f) {
  const int nt = std::max(1, std::min<int>(16, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for (int i = 0; i < nt; i++)
    th.emplace_back([&, i] {
      for (int j = i; j < n; j += nt) f(j);
    });
  for (auto& x : th) x.join();
}

void launch_cfg(const void* fn, dim3 grid, dim3 block, size_t smem, cudaStream_t s, int cluster, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid, cfg.blockDim = block, cfg.dynamicSmemBytes = smem, cfg.stream = s;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (cluster > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = cluster, at[na].val.clusterDim.y = 1, at[na].val.clusterDim.z = 1;
    na++;
  }
  at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;  // weights stream under the previous kernel
  at[na].val.programmaticStreamSerializationAllowed = 1;
  na++;
  cfg.attrs = at, cfg.numAttrs = na;
  CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}
template <class K>
void opt_in(K* fn, int smem) {  // once per instantiation, at first use (an upload or a warm-up runs before capture)
  CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
}

bool built(int fmt) {
  return (PLUS_GEMM_FB && (fmt == kGemmFp8b || fmt == kGemmMxfp8A8 || (PLUS_GEMM_MX4 && fmt == kGemmMx4A8))) ||
         (PLUS_GEMM_E8 && fmt == kGemmFp8e8);
}
gk::SplitRule split_rule(int fmt) { return fmt == kGemmFp8e8 ? gk::kSplitE8 : gk::kSplitG; }

#if PLUS_GEMM_FB
// ---- activation quantization -----------------------------------------------------------------------------------------
// one half-warp a (row, 128-group), 8 elements a lane (per_token_group_quant_fp8's 16 threads a group); rule A
// (gemm_act.cuh) a G-group = G / 8 lanes, its scale stored by the group's first lane (A::store)
template <class A>
__global__ void __launch_bounds__(256) k_act_q8(const bf16* __restrict__ x, int ldx, int M, int G, uint8_t* q, int ldq,
                                                void* qs) {
  gk::pdl_wait();
  gk::pdl_launch();
  const long pair = (long)blockIdx.x * 16 + (threadIdx.x >> 4);
  const int hl = threadIdx.x & 15, lane = threadIdx.x & 31;
  const bool ok = pair < (long)M * G;
  const int r = ok ? int(pair / G) : 0, gi = ok ? int(pair % G) : 0;
  const uint4 v = ok ? *reinterpret_cast<const uint4*>(x + (size_t)r * ldx + gi * 128 + hl * 8) : make_uint4(0, 0, 0, 0);
  const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
  float f[8], m = A::kM0;
#pragma unroll
  for (int e = 0; e < 4; e++) {
    f[2 * e] = __uint_as_float(w4[e] << 16), f[2 * e + 1] = __uint_as_float(w4[e] & 0xffff0000u);
    m = fmaxf(m, fmaxf(fabsf(f[2 * e]), fabsf(f[2 * e + 1])));
  }
  const unsigned hmask = lane < 16 ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
  for (int o = A::G / 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(hmask, m, o));
  if (!ok) return;
  uint32_t q0 = 0, q1 = 0;
  const typename A::S sc = A::scale(m);
#pragma unroll
  for (int e = 0; e < 4; e++) q0 |= A::q(f[e], sc) << (8 * e), q1 |= A::q(f[4 + e], sc) << (8 * e);
  if ((hl & (A::G / 8 - 1)) == 0) A::store(qs, (size_t)r, ldq, gi * 128 + hl * 8, sc);
  *reinterpret_cast<uint2*>(q + (size_t)r * ldq + gi * 128 + hl * 8) = make_uint2(q0, q1);
}

// ---- dec kind -------------------------------------------------------------------------------------------------------
int mt_for(int M) {
  if (M <= 8) return 8;
  if (M <= 16) return 16;
  if (M <= 64) return 32;
  return 64;
}
// a launch's token tile: the model's table (P900; any MT keeps a row's chains), else mt_for
int dec_tile(int fmt, const GemmOut* outs, const int* ids, int n, int Mc, const GemmModel& md) {
  int rows = 0;
  for (int i = 0; i < n; i++) rows += outs[ids[i]].L->n;
  const GemmOut& o = outs[ids[0]];
  const int t = tune::pick(tune::kGemmDec, fmt, rows, o.L->k, o.epi, Mc, md.tune);
  return t > 0 ? t : mt_for(Mc);
}
template <class P, int MT, bool WHOLE, bool LATE>
void dec_launch(const gdec::Args& a, cudaStream_t s) {
  auto* fn = gdec::k_dec<P, MT, WHOLE, LATE>;
  static bool init = (opt_in(fn, kMaxSmem), true);
  (void)init;
  // shared memory: ring (or whole range) | weight scales of the widest k range among the parts
  int wsb = 0;
  for (int i = 0; i < a.np; i++) {
    const int klen = a.k / a.p[i].split;
    wsb = std::max(wsb, 4 * (P::WSB ? klen / 32 * P::WSB : klen / 128 * 4));
  }
  const int smem = a.ringb + wsb;
  if (smem > kMaxSmem) qlog::fail("gemm", "dec kernel shared memory %d B", smem);
  gdec::Args aa = a;
  void* args[] = {&aa};
  launch_cfg(reinterpret_cast<const void*>(fn), dim3(a.smax, a.units * a.H), dim3(128), smem, s, a.smax, args);
}
template <class P, bool WHOLE, bool LATE>
void dec_mt(int MT, const gdec::Args& a, cudaStream_t s) {
  if constexpr (WHOLE) return dec_launch<P, 8, true, LATE>(a, s);
  switch (MT) {
    case 8: return dec_launch<P, 8, false, LATE>(a, s);
    case 16: return dec_launch<P, 16, false, LATE>(a, s);
    case 32: return dec_launch<P, 32, false, LATE>(a, s);
    default: return dec_launch<P, 64, false, LATE>(a, s);
  }
}
template <class P, bool LATE>
void dec_fmt(bool whole, int MT, const gdec::Args& a, cudaStream_t s) {
  if (whole) dec_mt<P, true, LATE>(MT, a, s);
  else dec_mt<P, false, LATE>(MT, a, s);
}
template <class P>
int ring_bytes(int MT, bool whole, int ng_max) {
  int stb = MT * P::xrow(gdec::kKS) + (P::kActQ ? MT * 4 : 0);
  const int ns = whole ? ng_max : (MT >= 64 ? 2 : 3);
  return std::max(ns * stb, MT * gdec::kPS * 4);
}
constexpr int kWholeMax = 24 * 1024;  // WHOLE: the CTA's quantized k range (8 rows) at most this (fp8b / e8b rows ≥ a8's)

// The source of a call's activation for the kernels (quantized rows; WHOLE: bf16 rows)
struct Src {
  const uint8_t* x = nullptr;
  long ldx = 0;
  const float* xs = nullptr;
  int ldxs = 0;
  const bf16* xb = nullptr;  // WHOLE
  int ldxb = 0;
};

// one dec-kind launch: weights Ls on one activation, Mc ≤ 128 rows from row m0; ys / epilogues per weight
void dec_once(int fmt, const GemmOut* outs, const int* ids, int n, const Src& src, int m0, int Mc, bool whole,
              bool late, const GemmModel& md, GemmWs& ws, cudaStream_t s) {
  gdec::Args a{};
  a.np = n, a.k = outs[ids[0]].L->k, a.M = Mc, a.smax = 1, a.lim = md.glu_limit, a.pfn = gdec::kD;
  const bool gq = md.gluq_dec;  // GluQ's quantization in the kernel
  a.cnt = ws.cnt, a.cntld = ws.cntld;
  for (int i = 0; i < n; i++) a.smax = std::max(a.smax, outs[ids[i]].L->split);
  const int MT = whole ? 8 : dec_tile(fmt, outs, ids, n, Mc, md);
  a.H = cdiv(Mc, MT);
  int units = 0, ngmax = 0;
  for (int i = 0; i < n; i++) {
    const GemmOut& o = outs[ids[i]];
    const GemmLin& L = *o.L;
    gdec::Part& p = a.p[i];
    p.w = reinterpret_cast<const uint4*>(L.w), p.ws = L.s, p.n = L.n, p.split = L.split, p.blocks = L.npad / 64;
    p.glu = L.glu, p.ubeg = units, p.epi = o.epi == kEpiGluQ && !gq ? kEpiGlu : o.epi;
    const size_t es = o.epi == kEpiF32 ? 4 : 2;
    if (o.epi == kEpiGluQ) p.y = ws.h, p.ldy = L.n / 2;
    else p.y = static_cast<uint8_t*>(o.y) + (size_t)m0 * o.ldy * es, p.ldy = o.ldy;
    if (o.epi == kEpiGluQ && gq)
      p.q = o.q + (size_t)m0 * o.ldq, p.qs = static_cast<uint8_t*>(o.qs) + (size_t)m0 * (o.ldq / 32), p.ldq = o.ldq;
    p.e = o.e ? o.e + (size_t)m0 * o.lde : nullptr, p.lde = o.lde;
    units += cdiv(p.blocks, a.smax / L.split);
    ngmax = std::max(ngmax, L.k / L.split / 128);
  }
  a.units = units;
  if (whole) {
    a.xb = src.xb + (size_t)m0 * src.ldxb, a.ldxb = src.ldxb;
  } else {
    a.x = src.x + (size_t)m0 * src.ldx, a.ldx = src.ldx;
    a.xs = src.xs ? src.xs + (size_t)m0 * src.ldxs : nullptr, a.ldxs = src.ldxs;
  }
  if (fmt == kGemmFp8b) {
    a.ringb = ring_bytes<fmt_fp8b>(MT, whole, ngmax);
    late ? dec_fmt<fmt_fp8b, true>(whole, MT, a, s) : dec_fmt<fmt_fp8b, false>(whole, MT, a, s);
#if PLUS_GEMM_MX4
  } else if (fmt == kGemmMx4A8) {
    a.ringb = ring_bytes<fmt_mx4_a8>(MT, whole, ngmax);
    late ? dec_fmt<fmt_mx4_a8, true>(whole, MT, a, s) : dec_fmt<fmt_mx4_a8, false>(whole, MT, a, s);
#endif
  } else {
    a.ringb = ring_bytes<fmt_mxfp8_a8>(MT, whole, ngmax);
    late ? dec_fmt<fmt_mxfp8_a8, true>(whole, MT, a, s) : dec_fmt<fmt_mxfp8_a8, false>(whole, MT, a, s);
  }
  for (int i = 0; i < n && !gq; i++) {  // kEpiGluQ: the SwiGLU rows quantized as the next GEMM's activation
    const GemmOut& o = outs[ids[i]];
    if (o.epi != kEpiGluQ) continue;
    const int d = o.L->n / 2;
    gemm_act_quant(fmt, ws.h, d, Mc, d, o.q + (size_t)m0 * o.ldq, o.ldq,
                   static_cast<uint8_t*>(o.qs) + (size_t)m0 * (o.ldq / 32), s);  // (4 scale bytes a 128-k group)
  }
}

// ---- prefill kind ---------------------------------------------------------------------------------------------------
template <class P, int BN, int BM, int ST, int KS, int NJ, int EPP, bool LATE>
void pf_launch(const gpf::Args& a, cudaStream_t s) {
  using C = gpf::Cfg<P, BN, BM, ST, KS, NJ, EPP>;
  auto* fn = gpf::k_pf<P, BN, BM, ST, KS, NJ, EPP, LATE>;
  static bool init = (opt_in(fn, C::SMEM), true);
  (void)init;
  gpf::Args aa = a;
  void* args[] = {&aa};
  // full raster groups × GM × ntiles + the last group's token tiles × ntiles
  const int full = a.mtiles / gpf::GM, last = a.mtiles - full * gpf::GM;
  const int nblk = (full * gpf::GM + last) * a.ntiles;
  launch_cfg(reinterpret_cast<const void*>(fn), dim3(nblk), dim3(C::NTH), C::SMEM, s, 1, args);
}
template <bool LATE>
void pf_mx_launch(const gpf::Args& a, cudaStream_t s) {  // pf_mx2 (GLM P1101)
  auto* fn = gpf::k_pfmx<LATE>;
  static bool init = (opt_in(fn, gpf::pmx::SMEM), true);
  (void)init;
  gpf::Args aa = a;
  void* args[] = {&aa};
  const int full = a.mtiles / gpf::GM, last = a.mtiles - full * gpf::GM;
  const int nblk = (full * gpf::GM + last) * a.ntiles;
  launch_cfg(reinterpret_cast<const void*>(fn), dim3(nblk), dim3(gpf::pmx::NTH), gpf::pmx::SMEM, s, 1, args);
}
template <bool B, bool LATE>
void pf_fb2_launch(const gpf::Args& a, cudaStream_t s) {  // pf_fb2 (GLM P1016)
  auto* fn = B ? gpf::k_pffb<LATE> : gpf::k_pffa<LATE>;
  constexpr int smem = B ? gpf::PfbCfg::SMEM : gpf::PfaCfg::SMEM;
  static bool init = (opt_in(fn, smem), true);
  (void)init;
  gpf::Args aa = a;
  void* args[] = {&aa};
  const int full = a.mtiles / gpf::GM, last = a.mtiles - full * gpf::GM;
  const int nblk = (full * gpf::GM + last) * a.ntiles;
  launch_cfg(reinterpret_cast<const void*>(fn), dim3(nblk), dim3(B ? gpf::PfbCfg::NTH : gpf::PfaCfg::NTH), smem, s, 1,
             args);
}
// tile configs (rows × tokens) — same bits whatever the tile. mxfp8_a8 (no stage accumulator): 0 = 128 × 128, 4 warps
// of 64 × 64, one k32 block a stage, 3 stages, the epilogue in 2 passes (≤ 37 KB: 2 CTAs an SM); 1 = 128 × 64 (≤ 512
// rows); 5 = pf_mx2 (GLM P1101): 0's tile and chains in ERNIE P1007's form (gemm_pf.cuh k_pfmx: 3 stages of 64 k, scale
// words in registers). fp8b: 0 = 1 = 128 × 64, 4 warps of 64 × 32, 64-k stages, 3 stages (2 CTAs an SM: measured faster
// than 128 × 128 at 8 warps, M 4096: DSA o 3.49 → 3.10 ms, q_b 1.27 → 1.18); 2 = 256 × 64 (fp8b kEpiGluQ: 128 SwiGLU
// features a CTA); pf_fb (GLM P1014): 9 = 128 × 64 of 4 warps in 2 stages of 128 k (a 128-k group a stage, the promotion
// at its end; rows swizzled, fmt_fp8b_sw; 49 KB: 2 CTAs an SM), 8 = its kEpiGluQ form 256 × 64 of 8 warps in 2 stages
// of 128 k (1 CTA an SM). 3 = tests: the 8-warp 128 × 128 tile of 64 × 32 warp tiles. pf_fb2 (GLM P1016; fp8b but
// kEpiGluQ, gemm_pffb.cuh): 10 = 128 × 64 of 4 warps (64 × 32) in 4 stages of 64 k; 12 (n ≥ 8192, k ≤ 2048: q_b) = 128
// × 128 of 4 warps (64 × 64, the group in quarters). Measured 11-30 (one GPU): GLM patches.def P1014 / P1101 / P1016.
// (e8b: its own schedules, gemm_e8.cuh.)
int g_pf_force = -1;  // tests
int pf_cfg(int fmt, const GemmOut& o, int M, const GemmModel& md) {
  if (g_pf_force >= 0) return g_pf_force;
  // P900: the model's table, among the forms whose switches are on
  const int t = tune::pick(tune::kGemmPf, fmt, o.L->n, o.L->k, o.epi, M, md.tune);
  if (t >= 0 && (t == 5 ? md.pf_mx2 : t == 8 || t == 9 ? md.pf_fb : t == 10 || t == 12 ? md.pf_fb2 : true)) return t;
  const bool glq = o.epi == kEpiGluQ;
  if (M > 512 && fmt == kGemmMxfp8A8 && md.pf_mx2) return 5;
  if (M > 512 && fmt == kGemmFp8b && !glq && md.pf_fb2) return o.L->n >= 8192 && o.L->k <= 2048 ? 12 : 10;
  if (M > 512 && fmt == kGemmFp8b && md.pf_fb) return glq ? 8 : 9;
  const bool glq_fb = glq && (fmt == kGemmFp8b || fmt == kGemmMx4A8);  // (mx4_a8: the base stage forms 0 / 1 / 2 only)
  return glq_fb ? 2 : M > 512 ? 0 : 1;
}
void pf_tile(int fmt, int cfg, int& BN, int& BM) {
  BN = cfg == 2 || cfg == 8 ? 256 : 128;
  BM = fmt == kGemmMxfp8A8 ? (cfg == 1 ? 64 : 128) : (cfg == 3 || cfg == 12 ? 128 : 64);  // (the staged formats: 64)
}
template <class P, bool LATE>
void pf_dispatch(int cfg, const gpf::Args& a, cudaStream_t s) {
  if constexpr (P::kStage) {
    if (cfg == 0 || cfg == 1) return pf_launch<P, 128, 64, 3, 64, 4, 1, LATE>(a, s);
    if (cfg == 2) return pf_launch<P, 256, 64, 3, 64, 4, 1, LATE>(a, s);
    if (cfg == 3) return pf_launch<P, 128, 128, 4, 64, 4, 1, LATE>(a, s);
    if constexpr (std::is_same_v<P, fmt_fp8b>) {  // fp8b's own forms (P1014, P1016)
      if (cfg == 8) return pf_launch<gk::fmt_fp8b_sw, 256, 64, 2, 128, 4, 1, LATE>(a, s);
      if (cfg == 9) return pf_launch<gk::fmt_fp8b_sw, 128, 64, 2, 128, 4, 1, LATE>(a, s);
      if (cfg == 10) return pf_fb2_launch<false, LATE>(a, s);
      if (cfg == 12) return pf_fb2_launch<true, LATE>(a, s);
    }
  } else {
    if (cfg == 0) return pf_launch<P, 128, 128, 3, 32, 8, 2, LATE>(a, s);
    if (cfg == 1) return pf_launch<P, 128, 64, 3, 32, 4, 1, LATE>(a, s);
    if (cfg == 3) return pf_launch<P, 128, 128, 3, 64, 4, 1, LATE>(a, s);
    if constexpr (std::is_same_v<P, fmt_mxfp8_a8>)
      if (cfg == 5) return pf_mx_launch<LATE>(a, s);
  }
  qlog::fail("gemm", "tile config %d", cfg);
}
void pf_once(int fmt, const GemmOut* outs, const int* ids, int n, const Src& src, int M, int cfg, bool late,
             const GemmModel& md, cudaStream_t s) {
  gpf::Args a{};
  a.np = n, a.k = outs[ids[0]].L->k, a.M = M, a.lim = md.glu_limit;
  int BN, BM;
  pf_tile(fmt, cfg, BN, BM);
  a.mtiles = cdiv(M, BM);
  int nt = 0;
  for (int i = 0; i < n; i++) {
    const GemmOut& o = outs[ids[i]];
    const GemmLin& L = *o.L;
    gpf::Part& p = a.p[i];
    p.w = L.w, p.ws = L.s, p.n = L.n, p.npad = L.npad, p.glu = L.glu, p.nt0 = nt, p.ntiles = cdiv(L.npad, BN);
    p.epi = o.epi, p.y = o.y, p.ldy = o.ldy, p.e = o.e, p.lde = o.lde, p.q = o.q, p.qs = o.qs, p.ldq = o.ldq;
    nt += p.ntiles;
  }
  a.ntiles = nt;
  a.x = src.x, a.ldx = src.ldx, a.xs = src.xs, a.ldxs = src.ldxs;
  if (fmt == kGemmFp8b) late ? pf_dispatch<fmt_fp8b, true>(cfg, a, s) : pf_dispatch<fmt_fp8b, false>(cfg, a, s);
#if PLUS_GEMM_MX4
  else if (fmt == kGemmMx4A8) late ? pf_dispatch<fmt_mx4_a8, true>(cfg, a, s) : pf_dispatch<fmt_mx4_a8, false>(cfg, a, s);
#endif
  else late ? pf_dispatch<fmt_mxfp8_a8, true>(cfg, a, s) : pf_dispatch<fmt_mxfp8_a8, false>(cfg, a, s);
}
#endif  // PLUS_GEMM_FB

}  // namespace

// ---- upload ---------------------------------------------------------------------------------------------------------
GemmLin gemm_make(int fmt, int n, int k, const uint8_t* w, const std::vector<const void*>& s,
                  const std::vector<int>& parts, int glu, int split, int groups) {
  if (!built(fmt)) qlog::fail("gemm", "format %d (not built here)", fmt);
  // ue8m0 [n, k/32] scales (mxfp8_a8, mx4_a8); else fp32 per 128 × 128 block and part
  const bool mx = fmt == kGemmMxfp8A8 || fmt == kGemmMx4A8;
  const bool e8 = fmt == kGemmFp8e8;    // e8b: the block scales as UE8M0 bytes
  const gk::SplitRule rule = split_rule(fmt);
  if (n <= 0 || n % 16 || k <= 0 || k % rule.unit) qlog::fail("gemm", "shape %d×%d (n %% 16, k %% %d)", n, k, rule.unit);
  if (glu && (n % 64 || e8)) qlog::fail("gemm", "glu weight of %d rows (multiple of 64; fp8b / mxfp8_a8)", n);
  if (groups < 1 || (groups > 1 && (!e8 || n % groups || (n / groups) % 64)))
    qlog::fail("gemm", "groups %d of %d rows (e8b, groups of 64-row multiples)", groups, n);
  int psum = 0;
  for (int p : parts) psum += p;
  if (psum != n || (!mx && s.size() != parts.size()) || (mx && s.size() != 1))
    qlog::fail("gemm", "parts / scales do not match %d rows", n);
  GemmLin L;
  L.fmt = fmt, L.n = n, L.k = k, L.npad = cdiv(n, 64) * 64, L.glu = glu, L.groups = groups;
  L.split = split > 0 ? split : gk::pick_split(L.npad, k, rule);
  if ((k / rule.unit) % L.split || L.split > rule.smax) qlog::fail("gemm", "split %d of k %d", L.split, k);
  const int KB = k / 32, KG = k / 128, tiles = L.npad / 16, d = n / 2;
  const int pack = fmt == kGemmMxfp8A8 ? gk::kPackMx : gk::kPackNat;
  auto lrow = [&](int pr) {  // packed row → logical row (glu: per 64-row block gate 32 ‖ up 32)
    if (!glu) return pr;
    const int b = pr / 64, i = pr % 64;
    return i < 32 ? 32 * b + i : d + 32 * b + (i - 32);
  };
  std::vector<uint8_t> pw((size_t)tiles * KB * 512, 0);
  std::vector<uint8_t> ps(mx ? (size_t)tiles * KB * 16 : (size_t)tiles * KG * (e8 ? 1 : 4), 0);
  std::vector<int> pstart(parts.size());
  for (size_t i = 1; i < parts.size(); i++) pstart[i] = pstart[i - 1] + parts[i - 1];
  std::atomic<int> bad{-1};
  parallel_for(tiles, [&](int T) {
    if (16 * T >= n) return;  // padding tiles: zero weights, zero scales
    if (!mx) {                // the tile's 128-row block scale (its 16 logical rows: one part, one block)
      const int lr = lrow(16 * T);
      int p = int(parts.size()) - 1;
      while (lr < pstart[p]) p--;
      const int rp = lr - pstart[p];
      if (lrow(16 * T + 15) != lr + 15 || rp + 15 >= parts[p] || rp / 128 != (rp + 15) / 128)
        qlog::fail("gemm", "16-row tile %d straddles a part or a 128-row block", T);
      const float* sp = static_cast<const float*>(s[p]);
      for (int kg = 0; kg < KG; kg++) {
        if (!e8) std::memcpy(&ps[((size_t)T * KG + kg) * 4], &sp[(size_t)(rp / 128) * KG + kg], 4);
        else if (!gk::pow2_e8(sp[(size_t)(rp / 128) * KG + kg], ps[(size_t)T * KG + kg])) bad = T;  // its UE8M0 byte
      }
    }
    for (int kb = 0; kb < KB; kb++) {
      uint8_t* blk = pw.data() + ((size_t)T * KB + kb) * 512;
      for (int lane = 0; lane < 32; lane++) {
        const int g = lane >> 2, t = lane & 3, p0 = 16 * T + g, p1 = p0 + 8;
        const uint8_t* ra = p0 < n ? w + (size_t)lrow(p0) * k + kb * 32 : nullptr;
        const uint8_t* rb = p1 < n ? w + (size_t)lrow(p1) * k + kb * 32 : nullptr;
        gk::pack_lane(pack, ra, rb, t, blk + lane * 16);
      }
      if (mx) {  // [tile][128-k group][16 rows][4 k32 blocks]
        const uint8_t* sc = static_cast<const uint8_t*>(s[0]);
        uint8_t* sd = ps.data() + ((size_t)T * KG + kb / 4) * 64 + kb % 4;
        for (int r = 0; r < 16; r++) sd[4 * r] = 16 * T + r < n ? sc[(size_t)lrow(16 * T + r) * KB + kb] : 0;
      }
    }
  });
  if (bad >= 0) qlog::fail("gemm", "e8b: a block scale of tile %d is not a positive power of two", int(bad));
  CUDA_CHECK(cudaMalloc(&L.w, pw.size()));
  CUDA_CHECK(cudaMemcpy(L.w, pw.data(), pw.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&L.s, ps.size()));
  CUDA_CHECK(cudaMemcpy(L.s, ps.data(), ps.size(), cudaMemcpyHostToDevice));
  return L;
}

GemmLin gemm_upload(const Weights& W, const std::vector<std::string>& names, int glu, int fp8, int groups) {
  if (names.empty()) qlog::fail("gemm", "tensor list is empty");
  if (fp8 != kGemmFp8b && fp8 != kGemmFp8e8) qlog::fail("gemm", "FP8 block format %d", fp8);
  std::vector<uint8_t> wb, sm;  // weights; ue8m0 scales (concatenated)
  std::vector<std::vector<uint8_t>> sp;  // fp8 block scales per part
  std::vector<int> parts;
  int fmt = 0, n = 0, k = -1;
  for (const auto& name : names) {
    const auto& ti = W.info(name);
    // "…weight_packed": MXFP4 codes, two a byte (the even k in the low nibble), scales "…weight_scale" U8 [n, k/32]
    const bool pk = name.size() > 7 && name.compare(name.size() - 7, 7, "_packed") == 0;
    const std::string base = pk ? name.substr(0, name.size() - 7) : name;
    if (ti.dtype != (pk ? "U8" : "F8_E4M3"))
      qlog::fail("gemm", "%s: %s is not %s", name.c_str(), ti.dtype.c_str(), pk ? "packed e2m1 (U8)" : "e4m3");
    const std::string sn = W.has(base + "_scale") ? base + "_scale" : base + "_scale_inv";
    const std::string sdt = W.info(sn).dtype;
    std::vector<int64_t> sh, ss;
    auto b = W.slice(name, &sh);
    auto sc = W.slice(sn, &ss);
    if (sh.size() != 2) qlog::fail("gemm", "%s: shape mismatch", name.c_str());
    const int64_t kk = pk ? 2 * sh[1] : sh[1];  // elements along K
    if (k >= 0 && kk != k) qlog::fail("gemm", "%s: shape mismatch", name.c_str());
    if (pk ? sdt != "U8" : (sdt != "U8" && sdt != "F32" && sdt != "BF16"))
      qlog::fail("gemm", "%s: scale dtype %s", sn.c_str(), sdt.c_str());
    const int f = pk ? kGemmMx4A8 : sdt == "U8" ? kGemmMxfp8A8 : fp8;
    if (fmt && f != fmt) qlog::fail("gemm", "%s: mixed formats", name.c_str());
    fmt = f, k = int(kk), n += int(sh[0]);
    const bool s32 = f == kGemmMxfp8A8 || f == kGemmMx4A8;  // ue8m0 a row a 32-k group
    int64_t se = 1;
    for (auto v : ss) se *= v;
    if (s32 ? se != sh[0] * (kk / 32) : se != ((sh[0] + 127) / 128) * (kk / 128))
      qlog::fail("gemm", "%s: %lld elements for %lld×%lld", sn.c_str(), (long long)se, (long long)sh[0], (long long)kk);
    parts.push_back(int(sh[0]));
    if (pk) {  // the codes one a byte, in bits 5:2 (the mxf8f6f4 e2m1 operand): byte 2j = low nibble, 2j + 1 = high
      const size_t at = wb.size();
      wb.resize(at + b.size() * 2);
      for (size_t j = 0; j < b.size(); j++) wb[at + 2 * j] = uint8_t((b[j] & 15) << 2), wb[at + 2 * j + 1] = uint8_t((b[j] >> 4) << 2);
    } else {
      wb.insert(wb.end(), b.begin(), b.end());
    }
    if (s32) {
      sm.insert(sm.end(), sc.begin(), sc.end());
    } else if (sdt == "BF16") {  // a bf16 block scale: the same multiplier, widened exactly (its bits in the high half)
      std::vector<uint8_t> f32(sc.size() * 2, 0);
      for (size_t j = 0; j < sc.size() / 2; j++) f32[4 * j + 2] = sc[2 * j], f32[4 * j + 3] = sc[2 * j + 1];
      sp.push_back(std::move(f32));
    } else {
      sp.push_back(std::move(sc));
    }
  }
  std::vector<const void*> s;
  if (fmt == kGemmMxfp8A8 || fmt == kGemmMx4A8) s.push_back(sm.data());
  else
    for (auto& v : sp) s.push_back(v.data());
  return gemm_make(fmt, n, k, wb.data(), s, parts, glu, 0, groups);
}

void gemm_free(GemmLin& L) {
  if (L.w) cudaFree(L.w);
  if (L.s) cudaFree(L.s);
  L = GemmLin{};
}

GemmWs gemm_ws_alloc(int max_rows, int max_k, int max_d, size_t part_bytes) {
  GemmWs ws;
  ws.max_rows = max_rows, ws.max_k = max_k, ws.max_d = max_d;
  if (max_rows > 0 && max_k > 0) {
    CUDA_CHECK(cudaMalloc(&ws.q, (size_t)max_rows * max_k));
    CUDA_CHECK(cudaMalloc(&ws.qs, (size_t)max_rows * (max_k / 32)));  // 4 bytes a token a 128-k group
  }
  if (max_d > 0) CUDA_CHECK(cudaMalloc(&ws.h, (size_t)kGemmMaxDecRows * max_d * 2));
  if (max_d > 0) {  // gluq_dec tickets: [128 / 8 token tiles][max_d / 32 groups], zero between calls
    ws.cntld = cdiv(max_d, 32);
    const size_t cb = (size_t)(kGemmMaxDecRows / 8) * ws.cntld * sizeof(int);
    CUDA_CHECK(cudaMalloc(&ws.cnt, cb));
    CUDA_CHECK(cudaMemset(ws.cnt, 0, cb));
  }
  if (part_bytes > 0) {
    CUDA_CHECK(cudaMalloc(&ws.part, part_bytes));
    ws.part_bytes = part_bytes;
  }
  return ws;
}
void gemm_ws_free(GemmWs& ws) {
  if (ws.q) cudaFree(ws.q);
  if (ws.qs) cudaFree(ws.qs);
  if (ws.h) cudaFree(ws.h);
  if (ws.cnt) cudaFree(ws.cnt);
  if (ws.part) cudaFree(ws.part);
  ws = GemmWs{};
}
size_t gemm_ws_part(const GemmLin& L, int M) {
  return L.fmt == kGemmFp8e8 && L.split > 1 ? (size_t)L.split * M * L.n * 4 : 0;
}

void gemm_act_quant(int fmt, const bf16* x, int ldx, int M, int k, uint8_t* q, int ldq, void* qs, cudaStream_t s) {
  if (M <= 0) return;
  if (!built(fmt)) qlog::fail("gemm", "act quant of format %d", fmt);
#if PLUS_GEMM_E8
  if (fmt == kGemmFp8e8) return ge8::act_quant(x, ldx, M, k, 128, q, ldq, static_cast<uint8_t*>(qs), s);
#endif
#if PLUS_GEMM_FB
  if (k % 128 || ldq % 128 || ldx % 8) qlog::fail("gemm", "act quant k %d ldq %d ldx %d", k, ldq, ldx);
  const long pairs = (long)M * (k / 128);
  int G = k / 128;
  void* args[] = {&x, &ldx, &M, &G, &q, &ldq, &qs};
  const void* fn = fmt != kGemmMxfp8A8 ? reinterpret_cast<const void*>(k_act_q8<gk::ActF32>)  // (fp8b, mx4_a8)
                                    : reinterpret_cast<const void*>(k_act_q8<gk::ActMx>);
  launch_cfg(fn, dim3(unsigned((pairs + 15) / 16)), dim3(256), 0, s, 1, args);
#endif
}
void gemm_act_quant_e8(const bf16* x, int ldx, int M, int k, int G, uint8_t* q, int ldq, uint8_t* qs, cudaStream_t s) {
#if PLUS_GEMM_E8
  ge8::act_quant(x, ldx, M, k, G, q, ldq, qs, s);
#else
  (void)x, (void)ldx, (void)M, (void)k, (void)G, (void)q, (void)ldq, (void)qs, (void)s;
  qlog::fail("gemm", "e8b act quant (not built here)");
#endif
}

// ---- the call -------------------------------------------------------------------------------------------------------
void gemm(int kind, const GemmOut* outs, int n, const GemmAct& act, int M, GemmWs& ws, cudaStream_t s, bool chain,
          const GemmAux* aux) {
  if (M <= 0 || n <= 0) return;
  if (n > kGemmMaxParts) qlog::fail("gemm", "%d weights in one call", n);
  const int fmt = outs[0].L->fmt, k = outs[0].L->k;
  const GemmModel md = gemm_model();
  for (int i = 1; i < n; i++)
    if (outs[i].L->fmt != fmt || outs[i].L->k != k) qlog::fail("gemm", "one call: one format, one k");
  if (fmt == kGemmFp8e8) {
#if PLUS_GEMM_E8
    for (int i = 0; i < n; i++)
      if (outs[i].epi == kEpiGlu || outs[i].epi == kEpiGluQ) qlog::fail("gemm", "e8b: epilogue %d", outs[i].epi);
    return ge8::call(outs, n, act, M, ws, s, aux, md);
#endif
  }
#if PLUS_GEMM_FB
  if (aux || act.pro || act.gx || act.gs) qlog::fail("gemm", "a side op, a prologue op, a grouped activation: e8b");
  int ngluq = 0;
  for (int i = 0; i < n; i++) {
    const GemmOut& o = outs[i];
    if (o.epi > kEpiGluQ) qlog::fail("gemm", "epilogue %d: e8b", o.epi);
    const bool g = o.epi == kEpiGlu || o.epi == kEpiGluQ;
    if (g != (o.L->glu != 0)) qlog::fail("gemm", "epilogue %d on a %sglu weight", o.epi, o.L->glu ? "" : "non-");
    if (o.epi == kEpiGluQ) {
      if ((o.L->n / 2) % 128 || o.ldq % 128 || !o.q || !o.qs)
        qlog::fail("gemm", "kEpiGluQ: n/2 and ldq multiples of 128, q / qs given");
      if (kind == kGemmDec && (!ws.h || o.L->n / 2 > ws.max_d)) qlog::fail("gemm", "kEpiGluQ: GemmWs::h too small");
      ngluq++;
    } else if (!o.y || o.ldy % 8) {
      qlog::fail("gemm", "output missing or ldy %d not a multiple of 8", o.ldy);
    }
    if (o.epi == kEpiAdd && (!o.e || o.lde % 8)) qlog::fail("gemm", "kEpiAdd: e / lde");
  }
  if (ngluq > 1) qlog::fail("gemm", "one kEpiGluQ weight a call");
  Src src;
  bool whole = false;
  if (act.q) {
    if (act.ldq % 16 || !act.qs) qlog::fail("gemm", "quantized activation: ldq %d (%% 16), qs", act.ldq);
    src.x = act.q, src.ldx = act.ldq, src.xs = static_cast<const float*>(act.qs);
    src.ldxs = act.ldqs > 0 ? act.ldqs : act.ldq / 128;
  } else {
    if (!act.x || act.ldx % 8) qlog::fail("gemm", "bf16 or quantized activation (ldx %% 8)");
    whole = kind == kGemmDec && M <= 8;
    for (int i = 0; whole && i < n; i++)
      whole = ring_bytes<fmt_fp8b>(8, true, outs[i].L->k / outs[i].L->split / 128) <= kWholeMax;  // (≥ a8's)
    if (whole) {
      src.xb = act.x, src.ldxb = act.ldx;
    } else {
      if (M > ws.max_rows || k > ws.max_k) qlog::fail("gemm", "GemmWs %d × %d < %d × %d", ws.max_rows, ws.max_k, M, k);
      gemm_act_quant(fmt, act.x, act.ldx, M, k, ws.q, k, ws.qs, s);
      src.x = ws.q, src.ldx = k, src.xs = static_cast<const float*>(ws.qs), src.ldxs = k / 128;
      chain = false;  // the quantization launch is now the activation's producer
    }
  }
  int ids[kGemmMaxParts];
  if (kind == kGemmDec) {
    // one launch for all where every split divides the largest; else one each
    int smax = 1;
    for (int i = 0; i < n; i++) smax = std::max(smax, outs[i].L->split);
    bool one = true;
    for (int i = 0; i < n; i++) one = one && smax % outs[i].L->split == 0;
    for (int m0 = 0; m0 < M; m0 += kGemmMaxDecRows) {
      const int Mc = std::min(kGemmMaxDecRows, M - m0);
      if (one) {
        for (int i = 0; i < n; i++) ids[i] = i;
        dec_once(fmt, outs, ids, n, src, m0, Mc, whole, chain, md, ws, s);
      } else {
        for (int i = 0; i < n; i++)
          ids[0] = i, dec_once(fmt, outs, ids, 1, src, m0, Mc, whole, chain && i == 0, md, ws, s);
      }
    }
    return;
  }
  // prefill: weights of one tile config in one grid
  int done = 0;
  bool first = true;
  while (done != (1 << n) - 1) {
    int cfg = -1, nn = 0;
    for (int i = 0; i < n; i++) {
      if (done & (1 << i)) continue;
      const int c = pf_cfg(fmt, outs[i], M, md);
      if (cfg < 0) cfg = c;
      if (c == cfg) ids[nn++] = i, done |= 1 << i;
    }
    pf_once(fmt, outs, ids, nn, src, M, cfg, chain && first, md, s);
    first = false;
  }
#else
  (void)kind, (void)act, (void)ws, (void)s, (void)chain, (void)aux, (void)md;
  qlog::fail("gemm", "format %d (not built here)", fmt);
#endif
}

// ---- e8b questions and tests ----------------------------------------------------------------------------------------
bool gemm_ops_ok(int M) { return M >= 1 && gemm_model().e8_ops; }
bool gemm_act_in_cta(int M) {
  const GemmModel md = gemm_model();
  return M <= 8 && md.e8_fuse_act && md.e8_dec;
}
bool gemm_epi_in_store(const GemmLin& L, int M, int epi, const GemmWs& ws) {
#if PLUS_GEMM_E8
  if (L.fmt == kGemmFp8e8) {
    GemmOut o;
    o.L = &L, o.epi = epi;
    return ge8::tile_epi(L, M, o, nullptr, 0, 0, ws.part, gemm_model());
  }
#endif
  (void)L, (void)M, (void)epi, (void)ws;
  return false;
}
int gemm_test_e8(int what, int v) {
  int o = 0;
#if PLUS_GEMM_E8
  int& r = what == kTestE8Seq ? ge8::seq::g_cfg : what == kTestE8Mid ? ge8::mid::g_mt : ge8::dec::g_pfn;
  o = r, r = v;
#else
  (void)what, (void)v;
#endif
  return o;
}

int gemm_test_pf_cfg(int c) {
#if PLUS_GEMM_FB
  const int o = g_pf_force;
  g_pf_force = c;
  return o;
#else
  return c;
#endif
}

const char* gemm_path(int kind, const GemmLin& L, int M, int epi) {
  static thread_local char buf[96];
#if PLUS_GEMM_E8
  if (L.fmt == kGemmFp8e8) return ge8::path(L, M, epi, gemm_model());
#endif
#if PLUS_GEMM_FB
  if (kind == kGemmDec) {
    GemmOut o;
    o.L = &L, o.epi = epi;
    const int id = 0, Mc = std::min(M, kGemmMaxDecRows), MT = dec_tile(L.fmt, &o, &id, 1, Mc, gemm_model());
    const bool whole = M <= 8 && ring_bytes<fmt_fp8b>(8, true, L.k / L.split / 128) <= kWholeMax;
    snprintf(buf, sizeof buf, "dec MT %d × H %d, split %d%s", whole ? 8 : MT, cdiv(Mc, whole ? 8 : MT), L.split,
             whole ? ", act quant in the CTA" : "");
  } else {
    GemmOut o;
    o.L = &L, o.epi = epi;
    const int c = pf_cfg(L.fmt, o, M, gemm_model());
    int BN, BM;
    pf_tile(L.fmt, c, BN, BM);
    snprintf(buf, sizeof buf, "prefill cfg %d %d×%d", c, BN, BM);
  }
#else
  (void)kind, (void)M, (void)epi;
  buf[0] = 0;
#endif
  return buf;
}

}  // namespace PLUS_NS
