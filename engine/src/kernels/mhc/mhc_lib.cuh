// mhc_lib.cuh — manifold-constrained hyper-connections (mHC): pre, post + pre and layer-0 pre over a 4-stream residual,
// one skeleton × a policy (mhc_policy.h). Header-only: an engine's kernels/mhc/mhc.cu includes it (its policy, its
// dispatch by step kind / M and its patch switches; its head / last post) — no common source is compiled for engines
// without mHC. Every schedule here gives the base's bits for a policy and MODE (engine/tests/test_mhc.py).
// Sources: ERNIE 5.5's laddered kernels (P2400 / P2401 / P2402 / P2403 / P2404 / P2405 / P2406) and their GLM-5.3 port
// (k_chunk / k_rows / k_pf, P2407 k_pf2, P2408, P2409).
//
// ---- shape (the policy's kHidden H: 4096 when it names none — ERNIE 5.5, GLM-5.3; 5120: DeepSeek-V4.1) ---------------
// Below, the numbers are H 4096's; at another H: chunks of 64 dims as at 4096, H / 64 of them (5120: 80) folded in
// order; the collapse on H / 16 threads (5120: 320 = 10 warps) of 16 dims, its butterfly over H / 512 warp sums; k_rows
// H / 16 + 32 threads. An H 4096 policy compiles to the same expressions as before the shape was a policy member.
// ---- pre from the previous mixer (policy kPrePrev, default false; DeepSeek-V4.1's Block.forward, model.py 983–996) -----
// kPrePrev: the collapse of a boundary weights R' with the pre of the PREVIOUS mixer (Args::pre_in [M][4] fp32: the
// last boundary's pre_out; MODE 2 (layer 0 / a drafter's first stage): the identity [1, 0, 0, 0], pre_in not read), and
// this mixer's pre_i (the same expression as below) goes to Args::pre_out [M][4] for the next boundary. pre_in and
// pre_out may be one buffer (a row's pre is read before it is written, by the CTA that writes it). post / comb as
// below. The tail (tail()): post alone, or post + the collapse with pre_in (+ the norm): the last boundary, a drafter's
// head, the post before a layer that changes R (Engram). stream_mean(): bf16(Σ_j R_j · 1/4) of a stored R.
// kNormRounded (default false; DeepSeek-V4.1): the collapse's statistic s over bf16(ol)² instead of ol² (the model's
// RMSNorm reads the bf16 hc_pre output) — every schedule's collapse (collapse, collapse4, the tail) alike.
// ---- arithmetic (every schedule) -----------------------------------------------------------------------------------
// R [M, 4, 4096] bf16 (stream-major per row). post fp32 [M, 4], comb fp32 [M, 16] (comb[4i + j]).
// post:  r_j = fma(c[12+j], R_3, fma(c[8+j], R_2, fma(c[4+j], R_1, fma(c[j], R_0, post_j · out))))   fp32 (vLLM's order)
//        R'_j = bf16(r_j) (stored in place)
// x_q (q = 4h + j, h-major): MODE 1: r_j[h] (unrounded) · MODE 3: bf16(r_j[h]) · MODE 0: R_j[h] (a stored R) ·
//        MODE 2 (layer 0, R = [e, e, e, e]): e[h] at q = h with the broadcast fn Σ_j fn[n][j·4096 + h] (fp32, j in order)
// chunks c = 0 … 63 of 256 q (h ∈ [64c, 64c + 64), all 4 streams; layer 0: 64 h): partial P_c[n] = sequential fmaf
//        from 0 over the chunk's q in order of fn[n][q]·x_q (n < 24) and x_q·x_q (n = 24);
//        y[n] = P_0[n], y += P_c[n] for c = 1 … 63 in order;  f = factor(y[24]) (policy);  m_n = y[n] · f
// pre_i  = σ(fma(m_i, s0, b_i)) + ε_hc      post_i = σ(fma(m_{4+i}, s1, b_{4+i})) · post_mult     σ(x) = 1 / (1 + expf(−x))
// comb   = l = fma(m_{8+k}, s2, b_{8+k}); row softmax (max, expf(l − max), sequential sum, IEEE ÷) + ε_hc;
//          colnorm (÷ (((c0 + c1) + c2) + c3 + ε_hc)), then (sinkhorn − 1)× {rownorm, colnorm}
// inp    = per dim: ol = the collapse chain (policy kCol) over R' (the stored bf16; layer 0: e); thread t of 256 owns
//          dims 16t … 16t + 15: s_t = sequential fmaf(ol, ol) over them; warp butterfly (xor 16 … 1), then warp 0's
//          butterfly over the 8 warp sums (lanes ≥ 8 zero); rs = rsqrtf(s / 4096 + ε_norm); inp = bf16((bf16(ol)·rs)·w)
//
// ---- schedules (host entries at the end; every one reads / writes only its rows: row ranges and lanes agree) --------
// base        one CTA (256 threads) a row — the reference
// chunk_rows  k_chunk: one CTA a (chunk, block of rb rows) — fn by one bulk copy before griddepcontrol.wait, the rows'
//             residual / post / comb lines prefetched into L2 before it, rows in passes of 16 made right before each
//             pass, chunk partials register-blocked (R rows a warp chain, a fn quad loaded once for its R rows), Σx² on
//             warp 8; then k_rows: one CTA a row (PDL; norm weights and sb before its wait, the 64 partials before the
//             coefficient chain, the collapse on warps 0–7, post / comb on warp 8). rb 128: one block at decode sizes
//             (ERNIE P2405 / P2406, GLM dec); rb 16: blocks of 16 rows (ERNIE P2400 / P2401, GLM prefill pre).
//             early_rows: k_rows lets its dependent launch right after its wait (ERNIE P2404; P2405 / GLM always);
//             Args::early: k_chunk lets k_rows launch right after its own wait (GLM P2409)
// pf          one launch: 64 chunks × groups of NB blocks of 16 rows (NB 1: ERNIE P2402, 2: P2403 / GLM k_pf); warps 0–3
//             make x and R' and load the next block, warps 4–7 the partials (a lane 4 rows' chains); the last chunk CTA
//             of a block finishes it from L2 after the CTA's own blocks (64 partial loads in flight a sum, the collapse 4
//             rows at a time: 64 threads doing 4 base threads' work each, the base's reduction)
// pf2         pf's work with a 9th warp taking the tickets (named barriers: the block loop never waits on the fence /
//             atomic), NB 2 / 4 (GLM P2407); disc: a finished full aligned block's partial lines discarded from L2 (P2408)
// cpa         (chunk_rows / pf / pf2's last argument, default false = the forms above; P2417 mhc_fn_cpa at an engine's
//             dispatch): the chunk's fn brought by warp 0 as 16-byte cp.async pieces (lane l: pieces l, l + 32, …) whose
//             copies arrive on the fn mbarrier (count 32) instead of thread 0's one bulk copy — the same bytes in the
//             same buffer before any chain reads them: the same bits. Why: on sm_121 the bulk copy is a driver routine
//             (cpa_load's comment); this form links none.
//
// Workspace: chunk partials ws_off<P>(c, m) of absolute row m (6.5 KB a row; H 5120: 8.1 KB) + one ticket a row,
// reserve<P>(rows) once at load (before any graph capture; policies of other shapes in one module: the largest);
// a call on rows [r0, r0 + M) uses absolute rows r0 … — calls on disjoint row ranges may run concurrently, calls on
// overlapping rows must not.
#pragma once
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#define PLUS_MHCLIB_SHAPES 1  // the shape and kPrePrev are policy members (Shp<P>), tail / stream_mean (tests/bind)

#include "core/common.h"
#include "core/log.h"
#include "kernels/mhc/mhc_policy.h"

namespace PLUS_NS::mhclib {

// ---- shape -------------------------------------------------------------------------------------------------------------
constexpr int kStreams = 4, kMix = kStreams * (kStreams + 2);
constexpr int kOut = kMix + 1;           // 25 partial rows: the mixer rows + Σx²
constexpr int kCh = 64;                  // 64 dims h a chunk (every shape)
constexpr int kCq = kStreams * kCh;      // 256 x_q a chunk (q = 4h + j)
constexpr int kQuads = kCq / 4;          // fn quads a chunk (a quad = the 4 streams of one dim)
constexpr int kQuadsB = kCh / 4;         // layer 0: 16 quads of 4 dims
constexpr uint32_t kWBytesB = kQuadsB * kMix * 16;  // 6144: a chunk's fp32 broadcast fn
constexpr int kNT = 288;                 // k_chunk / pf2: 9 warps (8 chain / unit warps + the Σx² / ticket warp)
constexpr int kPass = 16;                // rows a pass through the x buffer (k_chunk)
constexpr int kXs = kCq + 4;             // x row stride (floats), row-parallel loads conflict-free
constexpr int kDecRB = 128;              // k_chunk rows a CTA at decode sizes (more rows: more row blocks, same chains)
constexpr int kPfRB = 16;                // rows a block (pf / pf2; chunk_rows rb 16)
constexpr int kPfNT = 256;
constexpr int kWsReg = 416;              // floats a workspace region (16 rows × 25 = 400, padded to 13 lines of 128 B)
static_assert(kWsReg * 4 % 128 == 0 && kWsReg >= kPfRB * kOut, "workspace regions: whole lines");
static_assert(kStreams == 4, "post / comb lane maps assume 4 streams (comb's 16 entries on 16 lanes; a fn quad = 4 streams)");
static_assert(kCh == 64, "units of 8 dims: 8 a row a chunk");
static_assert(kOut <= 32, "a lane a partial row");

// the policy's optional members: kHidden (default 4096), kPrePrev (default false), kNormRounded (default false)
template <class P, class = void>
struct hidden_of : std::integral_constant<int, 4096> {};
template <class P>
struct hidden_of<P, std::void_t<decltype(P::kHidden)>> : std::integral_constant<int, P::kHidden> {};
template <class P, class = void>
struct pre_prev_of : std::false_type {};
template <class P>
struct pre_prev_of<P, std::void_t<decltype(P::kPrePrev)>> : std::integral_constant<bool, P::kPrePrev> {};
template <class P, class = void>
struct norm_rounded_of : std::false_type {};
template <class P>
struct norm_rounded_of<P, std::void_t<decltype(P::kNormRounded)>> : std::integral_constant<bool, P::kNormRounded> {};

// a policy's shape
template <class P>
struct Shp {
  static constexpr int kHidden = hidden_of<P>::value;
  static constexpr int kHcDim = kStreams * kHidden;
  static constexpr int kChunks = kHidden / kCh;  // the fixed fp32 fold: 64 chunk partials (5120: 80)
  static constexpr int kColT = kHidden / 16;     // collapse threads, 16 dims each (256; 5120: 320)
  static constexpr int kColW = kColT / 32;       // collapse warps (8; 5120: 10)
  static constexpr int kRowNT = kColT + 32;      // k_rows: the collapse warps + the coefficient warp (288; 5120: 352)
  static constexpr bool kPrePrev = pre_prev_of<P>::value;
  static constexpr bool kNormRounded = norm_rounded_of<P>::value;
  static_assert(kHidden % kCh == 0 && kHidden % 512 == 0, "chunks of 64 dims; whole collapse warps of 16 dims a thread");
  static_assert(kColW % 2 == 0 && kColW <= 32, "pf's collapse: base warp pairs; the warp-sum butterfly: one lane each");
  static_assert(kRowNT <= 1024, "k_rows: one CTA a row");
};
struct Shape4096 {};  // the shape of the calls that name no policy (make_args without one)

template <class P>
constexpr uint32_t wbytes() {  // a chunk's fn: 64 quads × 24 rows (bf16: 12288 B, fp32: 24576 B)
  return uint32_t(kQuads) * kMix * (P::kFnF32 ? 16 : 8);
}
template <class P>
constexpr bool fn_f32(int mode) {  // the fn a MODE reads: layer 0's broadcast fn is fp32
  return mode == 2 || P::kFnF32;
}
// MODE: 0 pre on a stored R · 1 post + pre, x = r · 2 layer-0 pre on e · 3 post + pre, x = bf16(r)
constexpr bool is_post(int mode) { return mode == 1 || mode == 3; }

template <class P>
__host__ __device__ __forceinline__ size_t ws_off(int c, int m) {
  return (size_t(m >> 4) * Shp<P>::kChunks + c) * kWsReg + (m & 15) * kOut;
}
template <class P>
inline size_t ws_floats(int rows) { return size_t((rows + kPfRB - 1) / kPfRB) * Shp<P>::kChunks * kWsReg; }

// ---- arithmetic helpers (the only place each value's expression is written) ------------------------------------------
__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack2(float a, float b) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);  // .x (low) = a
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float rbf(float a) { return __bfloat162float(__float2bfloat16_rn(a)); }
__device__ __forceinline__ void unpack8(const uint4 u, float* f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) f[2 * i] = lo16(w[i]), f[2 * i + 1] = hi16(w[i]);
}
__device__ __forceinline__ float warp_sum(float v) {  // butterfly: every lane ends with the same sum
#pragma unroll
  for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))); }

// post of one element of stream j: post_j · out, then the comb terms of streams i = 0..3 (vLLM's FMA order)
__device__ __forceinline__ float post1(const float (&c)[16], const float (&p)[4], int j, float x0, float x1, float x2,
                                       float x3, float o) {
  float v = __fmul_rn(p[j], o);
  v = __fmaf_rn(c[j], x0, v);
  v = __fmaf_rn(c[4 + j], x1, v);
  v = __fmaf_rn(c[8 + j], x2, v);
  return __fmaf_rn(c[12 + j], x3, v);
}
// the collapse of one dim: Σ_i pre_i · R'_i (policy kCol: the chain's first two terms)
template <class P>
__device__ __forceinline__ float col1(const float (&pre)[4], float x0, float x1, float x2, float x3) {
  float v;
  if constexpr (P::kCol == Col::fma01) {
    v = __fmaf_rn(pre[0], x0, __fmul_rn(pre[1], x1));
  } else {
    v = __fmul_rn(pre[0], x0);
    v = __fmaf_rn(pre[1], x1, v);
  }
  v = __fmaf_rn(pre[2], x2, v);
  return __fmaf_rn(pre[3], x3, v);
}
// the collapse's RMS statistic term of one dim: ol (default) or bf16(ol) (kNormRounded: the norm of the stored hc_pre
// output, DeepSeek-V4.1's RMSNorm(hc_pre(x)) — model.py 961-962, 288-293)
template <class P>
__device__ __forceinline__ float stat1(float ol) {
  if constexpr (Shp<P>::kNormRounded) return rbf(ol);
  else return ol;
}
// the mixer's RMS factor from Σx² (D = 16384; layer 0: 4096)
template <class P, int MODE>
__device__ __forceinline__ float mix_factor(float y24) {
  constexpr float D = float(MODE == 2 ? Shp<P>::kHidden : Shp<P>::kHcDim);
  if constexpr (P::kFactor == Factor::inv_sqrt_eps) return __fdiv_rn(1.0f, __fadd_rn(__fsqrt_rn(__fdiv_rn(y24, D)), P::kFactorEps));
  else return rsqrtf(__fadd_rn(__fdiv_rn(y24, D), P::kFactorEps));
}
template <class P>
__device__ __forceinline__ float pre_of(float y, float f, float s0, float b) {
  return __fadd_rn(sigm(__fmaf_rn(__fmul_rn(y, f), s0, b)), P::kHcEps);
}

// One row's post (lanes L < 4 meaningful) and comb element L = lane & 15 on 16 lanes; hb = 0 or 16: the lane half
// holding this row (a warp may run two rows). vm: the row's y[25] (shared), f: its factor; s1 = sb[25], s2 = sb[26],
// bp = sb[4 + (lane & 3)], bc = sb[8 + (lane & 15)] (the lane's constants). All 32 lanes call it.
template <class P>
__device__ __forceinline__ void coeffs_k(const float* vm, float f, float s1, float s2, float bp, float bc, int hb,
                                         float& po, float& cm) {
  const unsigned full = 0xffffffffu;
  const int lane = threadIdx.x & 31, L = lane & 15, i4 = L & ~3, jc = L & 3;
  po = __fmul_rn(sigm(__fmaf_rn(__fmul_rn(vm[4 + (lane & 3)], f), s1, bp)), P::kPostMult);
  const float l = __fmaf_rn(__fmul_rn(vm[8 + L], f), s2, bc);
  float mx = -INFINITY;
#pragma unroll
  for (int k = 0; k < 4; k++) mx = fmaxf(mx, __shfl_sync(full, l, hb + i4 + k));
  const float e = expf(__fsub_rn(l, mx));
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) s = __fadd_rn(s, __shfl_sync(full, e, hb + i4 + k));
  cm = __fadd_rn(__fdiv_rn(e, s), P::kHcEps);
  auto colnorm = [&] {
    const float c0 = __shfl_sync(full, cm, hb + jc), c1 = __shfl_sync(full, cm, hb + 4 + jc);
    const float c2 = __shfl_sync(full, cm, hb + 8 + jc), c3 = __shfl_sync(full, cm, hb + 12 + jc);
    cm = __fdiv_rn(cm, __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3), P::kHcEps));
  };
  auto rownorm = [&] {
    const float c0 = __shfl_sync(full, cm, hb + i4), c1 = __shfl_sync(full, cm, hb + i4 + 1);
    const float c2 = __shfl_sync(full, cm, hb + i4 + 2), c3 = __shfl_sync(full, cm, hb + i4 + 3);
    cm = __fdiv_rn(cm, __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(c0, c1), c2), c3), P::kHcEps));
  };
  colnorm();
#pragma unroll 1
  for (int it = 0; it < P::kSinkhorn - 1; it++) rownorm(), colnorm();
}
template <class P>
__device__ __forceinline__ void coeffs(const float* vm, float f, const float* __restrict__ sb, int hb, float& po,
                                       float& cm) {
  const int lane = threadIdx.x & 31;
  coeffs_k<P>(vm, f, sb[25], sb[26], sb[4 + (lane & 3)], sb[8 + (lane & 15)], hb, po, cm);
}

// the collapse reduction: per base thread its sequential Σol² (s), warp butterfly, warp 0's butterfly over the NW warp
// sums (8; H 5120: 10). NAMED: barrier 2 over threads 0 … 32·NW − 1 only (a coefficient warp runs beside them).
template <bool NAMED, int NW = 8>
__device__ __forceinline__ void bsync() {
  if constexpr (NAMED && NW == 8) asm volatile("bar.sync 2, 256;\n" ::: "memory");
  else if constexpr (NAMED) asm volatile("bar.sync 2, %0;\n" ::"n"(NW * 32) : "memory");
  else __syncthreads();
}
template <bool NAMED, int NW = 8>
__device__ __forceinline__ float block_sum256(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  bsync<NAMED, NW>();
  if (l == 0) red[w] = v;
  bsync<NAMED, NW>();
  if (w == 0) {
    v = l < NW ? red[l] : 0.f;
    v = warp_sum(v);
    if (l == 0) red[0] = v;
  }
  bsync<NAMED, NW>();
  return red[0];
}
template <class P>
__device__ __forceinline__ float norm_rs(float s2) {
  return rsqrtf(__fadd_rn(__fdiv_rn(s2, float(Shp<P>::kHidden)), P::kNormEps));
}
__device__ __forceinline__ float norm_out(float olb, float rs, float w) { return __fmul_rn(__fmul_rn(olb, rs), w); }

// inp = RMSNorm_w(Σ_j pre_j R'_j) for thread tid's 16 dims (x[j][i]: stream j, dim 16·tid + i; w: its weights).
// OL (the tail's): also bf16(ol) to ol_row (the collapse before the norm).
template <class P, bool NAMED, bool OL = false>
__device__ __forceinline__ void collapse(const float (&x)[4][16], const float (&pre)[4], const float (&w)[16], float* red,
                                         bf16* inp_row, bf16* ol_row = nullptr) {
  float ol[16], s2 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    ol[i] = col1<P>(pre, x[0][i], x[1][i], x[2][i], x[3][i]);
    const float q = stat1<P>(ol[i]);
    s2 = __fmaf_rn(q, q, s2);
  }
  if constexpr (OL) {
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = pack2(ol[2 * i], ol[2 * i + 1]);
    uint4* d = reinterpret_cast<uint4*>(ol_row + threadIdx.x * 16);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]);
    d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  s2 = block_sum256<NAMED, Shp<P>::kColW>(s2, red);
  const float rs = norm_rs<P>(s2);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = pack2(norm_out(rbf(ol[2 * i]), rs, w[2 * i]), norm_out(rbf(ol[2 * i + 1]), rs, w[2 * i + 1]));
  uint4* d = reinterpret_cast<uint4*>(inp_row + threadIdx.x * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// a fn quad (q = 4Q … 4Q + 3) of mixer row n: bf16 quads (8 B) or fp32 quads (16 B)
template <bool F32>
__device__ __forceinline__ float4 fquad(const void* W, int Q, int n) {
  if constexpr (F32) {
    return reinterpret_cast<const float4*>(W)[Q * kMix + n];
  } else {
    const uint2 u = reinterpret_cast<const uint2*>(W)[Q * kMix + n];
    return make_float4(lo16(u.x), hi16(u.x), lo16(u.y), hi16(u.y));
  }
}

// x_q's slot in a row of a chunk (q < 256): each 32-q segment's 8 float4 rotated by the segment index, so the 8
// threads that write a row's 8 segments (STS.128) hit distinct banks
__device__ __forceinline__ int xsw(int q) { return (q & ~31) | ((((q >> 2) + (q >> 5)) & 7) << 2) | (q & 3); }

// ---- PTX ----------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* b) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(su32(b)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(su32(dst)),
               "l"(src), "r"(bytes), "r"(su32(b))
               : "memory");
}
// cpa (P2417): tma_load's copy without the bulk instruction — warp 0's lane l brings the 16-byte pieces l, l + 32, …
// of BYTES by cp.async and arrives on b once its copies have landed (no pending count: b is initialized to the 32
// lanes by mbar_init32, by lane 0 before a __syncwarp). On sm_121 cp.async.bulk is linked as a driver routine
// (__cuda_syscall_cp_async_bulk_unicast) and the first launch of a kernel that has it raises the context's per-thread
// stack limit to about 16 KB (stack × SMs × threads an SM of device memory: 1.0 GiB on GB10).
__device__ __forceinline__ void mbar_init32(uint64_t* b) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;\n" ::"r"(su32(b)) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
template <uint32_t BYTES>
__device__ __forceinline__ void cpa_load(void* dst, const void* src, int lane, uint64_t* b) {
  static_assert(BYTES % (16 * 32) == 0, "fn in 16-byte pieces, the same count a lane");
  const uint32_t d = su32(dst) + 16 * lane;
  const uint8_t* s = static_cast<const uint8_t*>(src) + 16 * lane;
#pragma unroll
  for (uint32_t i = 0; i < BYTES / (16 * 32); i++)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d + 512 * i), "l"(s + 512 * i) : "memory");
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
  asm volatile(
      "{\n .reg .pred P1;\n WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra DONE;\n bra WAIT;\n"
      " DONE:\n }\n" ::"r"(su32(b)),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ unsigned atom_add_acq_rel(unsigned* p, unsigned v) {
  unsigned r;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;\n" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }

struct Args {
  const void* w;     // fnq (quads in the policy's type) or fnb (MODE 2: fp32 quads)
  const float* sb;   // base[24], scale[3]
  const bf16* nw;    // the fused RMSNorm weight
  bf16* R;           // [M][4][H]
  const bf16* in;    // MODE 1 / 3: the sublayer output [M][H]; MODE 2 (not kEmbedFromR): e [M][H]
  float* post;       // [M][4]
  float* comb;       // [M][16]
  bf16* inp;         // [M][H]
  float* ws;         // chunk partials (ws_off of the absolute row wr0 + m)
  unsigned* cnt;     // pf / pf2 tickets (at the absolute row of a block's first row)
  int M;
  int wr0;           // the absolute row of the call's row 0 (workspace rows, tickets); the pointers above are at it
  int early = 0;     // k_chunk: its dependent launched right after griddepcontrol.wait instead of at its end
  const float* pre_in = nullptr;  // kPrePrev: [M][4] the previous mixer's pre (the collapse's; MODE 2: not read)
  float* pre_out = nullptr;       // kPrePrev: [M][4] this mixer's pre (may be pre_in)
};

// layer 0's e of row m: R's stream 0 (kEmbedFromR) or `in`
template <class P>
__device__ __forceinline__ const bf16* e_row(const Args& a, int m) {
  if constexpr (P::kEmbedFromR) return a.R + (size_t)m * Shp<P>::kHcDim;
  else return a.in + (size_t)m * Shp<P>::kHidden;
}
// kPrePrev: the collapse's pre of row m (MODE 2: the identity) — read before any write of pre_out on the row
template <class P, int MODE>
__device__ __forceinline__ void pre_prev(const Args& a, int m, float (&pre)[4]) {
  if constexpr (MODE == 2) {
    pre[0] = 1.f, pre[1] = 0.f, pre[2] = 0.f, pre[3] = 0.f;
  } else {
    const float4 p = __ldcg(reinterpret_cast<const float4*>(a.pre_in + (size_t)m * 4));
    pre[0] = p.x, pre[1] = p.y, pre[2] = p.z, pre[3] = p.w;
  }
}

// ---- the unit: row m, dims h0 … h0 + 7 of a chunk → v (x_q for q = 4(h0 + k) + j at v[4k + j]; MODE 2: v[k] = e) ------
// MODE 1 / 3 write R' (the post) in place, MODE 2 writes R = [e, e, e, e] (not kEmbedFromR); chunks own disjoint dims.
template <class P, int MODE>
__device__ __forceinline__ void make_unit(const Args& a, int m, int h0, float (&v)[32]) {
  bf16* r = a.R + (size_t)m * Shp<P>::kHcDim;
  if constexpr (is_post(MODE)) {
    float cm[16], p[4], xi[4][8], o[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 c4 = reinterpret_cast<const float4*>(a.comb + (size_t)m * 16)[i];
      cm[4 * i] = c4.x, cm[4 * i + 1] = c4.y, cm[4 * i + 2] = c4.z, cm[4 * i + 3] = c4.w;
    }
    {
      const float4 p4 = *reinterpret_cast<const float4*>(a.post + (size_t)m * 4);
      p[0] = p4.x, p[1] = p4.y, p[2] = p4.z, p[3] = p4.w;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(r + j * Shp<P>::kHidden + h0), xi[j]);
    unpack8(*reinterpret_cast<const uint4*>(a.in + (size_t)m * Shp<P>::kHidden + h0), o);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t wv[4];
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        const float v0 = post1(cm, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]);
        const float v1 = post1(cm, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]);
        wv[k / 2] = pack2(v0, v1);
        v[4 * k + j] = MODE == 3 ? lo16(wv[k / 2]) : v0;
        v[4 * (k + 1) + j] = MODE == 3 ? hi16(wv[k / 2]) : v1;
      }
      *reinterpret_cast<uint4*>(r + j * Shp<P>::kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
    }
  } else if constexpr (MODE == 0) {
    float xi[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(r + j * Shp<P>::kHidden + h0), xi[j]);
#pragma unroll
    for (int k = 0; k < 8; k++) v[4 * k] = xi[0][k], v[4 * k + 1] = xi[1][k], v[4 * k + 2] = xi[2][k], v[4 * k + 3] = xi[3][k];
  } else {
    const uint4 u = *reinterpret_cast<const uint4*>(e_row<P>(a, m) + h0);
    unpack8(u, v);
    if constexpr (!P::kEmbedFromR) {
#pragma unroll
      for (int j = 0; j < 4; j++) *reinterpret_cast<uint4*>(r + j * Shp<P>::kHidden + h0) = u;
    }
  }
}
// the unit's x into its row of the x buffer (hl = h0 − 64c)
template <int MODE>
__device__ __forceinline__ void store_unit(float* xr, int hl, const float (&v)[32]) {
  if constexpr (MODE == 2) {
#pragma unroll
    for (int k = 0; k < 8; k += 4) *reinterpret_cast<float4*>(xr + hl + k) = make_float4(v[k], v[k + 1], v[k + 2], v[k + 3]);
  } else {
#pragma unroll
    for (int k = 0; k < 8; k++)
      *reinterpret_cast<float4*>(xr + xsw(4 * hl + 4 * k)) = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
  }
}

// ---- the chunk partials (k_chunk): sequential fmaf from 0 over the chunk's q in order ------------------------------------
// Rows g0 … g0 + mp − 1 (x in xs[0 … mp − 1]). Warps 0–7: lane n < 24 = mixer row n, R consecutive rows a warp — each
// fn quad loaded once for its R rows, the next quad's loads in flight under the FMAs. Warp 8: Σx² (lane = row).
template <class P, int MODE, int R>
__device__ __forceinline__ void chains(const void* W, const float (*xs)[kXs], const Args& a, int c, int g0, int mp) {
  float* ws = a.ws;
  const int w0 = a.wr0 + g0;  // the absolute row of xs[0]
  constexpr bool F32 = fn_f32<P>(MODE), L0 = MODE == 2;
  constexpr int NQ = L0 ? kQuadsB : kQuads;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  auto xo = [](int q) { return L0 ? q : xsw(q); };
  if (warp < 8) {
    const int r0 = warp * R;
    if (r0 >= mp || lane >= kMix) return;
    const float* xr[R];
#pragma unroll
    for (int r = 0; r < R; r++) xr[r] = xs[min(r0 + r, mp - 1)];
    float acc[R];
    float4 x[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f, x[r] = *reinterpret_cast<const float4*>(xr[r] + xo(0));
    float4 w = fquad<F32>(W, 0, lane);
#pragma unroll 4
    for (int Q = 0; Q < NQ; Q++) {
      const int Qn = Q + 1 < NQ ? Q + 1 : Q;  // the next quad's loads (the last re-reads its own)
      const float4 wn = fquad<F32>(W, Qn, lane);
      float4 xn[R];
#pragma unroll
      for (int r = 0; r < R; r++) xn[r] = *reinterpret_cast<const float4*>(xr[r] + xo(4 * Qn));
#pragma unroll
      for (int r = 0; r < R; r++) {
        acc[r] = __fmaf_rn(w.x, x[r].x, acc[r]);
        acc[r] = __fmaf_rn(w.y, x[r].y, acc[r]);
        acc[r] = __fmaf_rn(w.z, x[r].z, acc[r]);
        acc[r] = __fmaf_rn(w.w, x[r].w, acc[r]);
      }
      w = wn;
#pragma unroll
      for (int r = 0; r < R; r++) x[r] = xn[r];
    }
#pragma unroll
    for (int r = 0; r < R; r++)
      if (r0 + r < mp) ws[ws_off<P>(c, w0 + r0 + r) + lane] = acc[r];
  } else if (lane < mp) {
    const float* xr = xs[lane];
    float acc = 0.f;
    float4 x = *reinterpret_cast<const float4*>(xr + xo(0));
#pragma unroll 4
    for (int Q = 0; Q < NQ; Q++) {
      const float4 xn = *reinterpret_cast<const float4*>(xr + xo(4 * (Q + 1 < NQ ? Q + 1 : Q)));
      acc = __fmaf_rn(x.x, x.x, acc);
      acc = __fmaf_rn(x.y, x.y, acc);
      acc = __fmaf_rn(x.z, x.z, acc);
      acc = __fmaf_rn(x.w, x.w, acc);
      x = xn;
    }
    ws[ws_off<P>(c, w0 + lane) + kMix] = acc;
  }
}

// ---- base: one CTA (256 threads; H / 16) per row — the reference schedule ------------------------------------------------
template <class P, int MODE>
__global__ void __launch_bounds__(Shp<P>::kColT) k_base(Args a) {
  using S = Shp<P>;
  constexpr bool F32 = fn_f32<P>(MODE);
  constexpr int K = MODE == 2 ? kCh : kCq;  // q a chunk
  extern __shared__ float xs[];             // x_q [16384] (MODE 2: e [4096]), q in order
  __shared__ float Pp[S::kChunks][kOut], vmix[kOut], red[S::kColW], pre_s[4];
  const int m = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float x[4][16];  // the stored bf16 R' (MODE 2: e) of this thread's 16 dims, for the collapse
  float pp[4];     // kPrePrev: the collapse's pre (read before this CTA writes pre_out)
  if constexpr (S::kPrePrev) pre_prev<P, MODE>(a, m, pp);
#pragma unroll
  for (int c8 = 0; c8 < 2; c8++) {
    const int h0 = tid * 16 + c8 * 8;
    float v[32];
    make_unit<P, MODE>(a, m, h0, v);
    if constexpr (MODE == 2) {
#pragma unroll
      for (int k = 0; k < 8; k++) xs[h0 + k] = v[k], x[0][c8 * 8 + k] = x[1][c8 * 8 + k] = x[2][c8 * 8 + k] = x[3][c8 * 8 + k] = v[k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++)
#pragma unroll
        for (int j = 0; j < 4; j++) xs[4 * (h0 + k) + j] = v[4 * k + j];
    }
  }
  if constexpr (MODE != 2) {  // the collapse reads the stored R' (written above by this thread)
    const bf16* r = a.R + (size_t)m * Shp<P>::kHcDim;
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int c8 = 0; c8 < 2; c8++) unpack8(*reinterpret_cast<const uint4*>(r + j * Shp<P>::kHidden + tid * 16 + c8 * 8), &x[j][c8 * 8]);
  }
  __syncthreads();
  for (int cc = warp; cc < S::kChunks; cc += S::kColW)
    if (lane < kOut) {
      const char* wc = reinterpret_cast<const char*>(a.w) + (size_t)cc * (MODE == 2 ? kWBytesB : wbytes<P>());
      float acc = 0.f;
      for (int q = 0; q < K; q++) {
        const float xv = xs[cc * K + q];
        float wv = xv;
        if (lane < kMix) {
          const float4 f4 = fquad<F32>(wc, q >> 2, lane);
          wv = (q & 3) == 0 ? f4.x : (q & 3) == 1 ? f4.y : (q & 3) == 2 ? f4.z : f4.w;
        }
        acc = __fmaf_rn(wv, xv, acc);
      }
      Pp[cc][lane] = acc;
    }
  __syncthreads();
  if (tid < kOut) {
    float y = Pp[0][tid];
    for (int c = 1; c < Shp<P>::kChunks; c++) y = __fadd_rn(y, Pp[c][tid]);
    vmix[tid] = y;
  }
  __syncthreads();
  const float f = mix_factor<P, MODE>(vmix[24]);
  if (warp == 0) {
    float po, cm;
    coeffs<P>(vmix, f, a.sb, 0, po, cm);
    if (lane < 4) a.post[(size_t)m * 4 + lane] = po;
    if (lane < 16) a.comb[(size_t)m * 16 + lane] = cm;
  }
  if (tid < 4) {
    const float pn = pre_of<P>(vmix[tid], f, a.sb[24], a.sb[tid]);
    if constexpr (S::kPrePrev) a.pre_out[(size_t)m * 4 + tid] = pn;
    else pre_s[tid] = pn;
  }
  __syncthreads();
  float w[16];
  unpack8(*reinterpret_cast<const uint4*>(a.nw + tid * 16), w);
  unpack8(*reinterpret_cast<const uint4*>(a.nw + tid * 16 + 8), w + 8);
  if constexpr (S::kPrePrev) {
    collapse<P, false>(x, pp, w, red, a.inp + (size_t)m * S::kHidden);
  } else {
    const float pr[4] = {pre_s[0], pre_s[1], pre_s[2], pre_s[3]};
    collapse<P, false>(x, pr, w, red, a.inp + (size_t)m * S::kHidden);
  }
}

// ---- k_chunk: one CTA a chunk over a block of rows, in passes of 16 ------------------------------------------------------
// grid (64 chunks, ⌈M / rb⌉ row blocks), kNT threads, programmatic launch. Before griddepcontrol.wait: the chunk's fn
// (one bulk copy), the norm weights / sb (what k_rows reads first) and the rows' residual / post / comb lines into L2
// (prefetches: nothing read). The sublayer output `out` is not prefetched (the all-reduce writes it). CPA: the fn by
// warp 0's cp.async pieces (the head comment's cpa; warp 0's lanes 1 … 31 have nothing else before the wait).
template <class P, int MODE, int R, bool CPA = false>
__global__ void __launch_bounds__(kNT, 2) k_chunk(Args a, int rb) {
  __shared__ __align__(128) uint8_t W[wbytes<P>()];  // the chunk's fn (MODE 2: 6 KB used)
  __shared__ __align__(16) float xs[kPass][kXs];     // x_q of a pass's rows
  __shared__ __align__(8) uint64_t bar;
  const int c = blockIdx.x, tid = threadIdx.x;
  const int b0 = blockIdx.y * rb, MB = min(rb, a.M - b0);
  constexpr uint32_t wb = MODE == 2 ? kWBytesB : wbytes<P>();
  if (tid < 32) {
    if constexpr (CPA) {
      if (tid == 0) mbar_init32(&bar);
      __syncwarp();
      cpa_load<wb>(W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, tid, &bar);
    } else if (tid == 0) {
      mbar_init(&bar);
      tma_load(W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, wb, &bar);
    }
  } else if (tid == 32) {
    prefetch_l2(a.nw + c * 64);
    if (c == 0) prefetch_l2(a.sb);
    if (c == 1) prefetch_l2(a.sb + 26);
  } else if (is_post(MODE) && tid > 32 && tid < 64) {  // comb [rows][16], post [rows][4]
    const int nc = (MB * 16 + 31) / 32, np = (MB * 4 + 31) / 32;
    for (int i = tid - 33; i < nc + np; i += 31)
      prefetch_l2(i < nc ? a.comb + (size_t)b0 * 16 + i * 32 : a.post + (size_t)b0 * 4 + (i - nc) * 32);
  } else if (tid >= 64) {  // this chunk's residual lines (128 B a row and stream; MODE 2: e's line)
    for (int i = tid - 64; i < 4 * MB; i += kNT - 64) {
      const int m = b0 + (i >> 2), j = i & 3;
      if constexpr (MODE == 2) {
        if (j == 0) prefetch_l2(e_row<P>(a, m) + c * kCh);
      } else {
        prefetch_l2(a.R + (size_t)m * Shp<P>::kHcDim + j * Shp<P>::kHidden + c * kCh);
      }
    }
  }
  griddep_wait();  // R, out, post, comb come from the previous kernels
  if (a.early) griddep_launch();  // k_rows resident (its prologue done) while the chunks run
  const int hl = (tid & 7) * 8, h0 = c * kCh + hl;
  for (int p0 = 0; p0 < MB; p0 += kPass) {
    const int mp = min(kPass, MB - p0);
    if (p0) __syncthreads();  // the previous pass's chains have read xs
    if (tid < 8 * mp) {
      float v[32];
      make_unit<P, MODE>(a, b0 + p0 + (tid >> 3), h0, v);
      store_unit<MODE>(xs[tid >> 3], hl, v);
    }
    __syncthreads();
    if (p0 == 0) mbar_wait(&bar, 0);
    chains<P, MODE, R>(W, xs, a, c, b0 + p0, mp);
  }
  if (!a.early) griddep_launch();  // k_rows (its prologue: the norm weights) under the chains' tail
}

// ---- the row finish (k_rows): one CTA a row, programmatic dependent of k_chunk ----------------------------------------
struct Wts {
  float w[16], s24, sbi[4];    // collapse warps
  float s25, s26, sbp, sbc;    // the coefficient warp (lane L: comb element L)
};
template <class P>
__device__ __forceinline__ void load_wts(const Args& a, Wts& t) {
  if (threadIdx.x < Shp<P>::kColT) {
    unpack8(*reinterpret_cast<const uint4*>(a.nw + threadIdx.x * 16), t.w);
    unpack8(*reinterpret_cast<const uint4*>(a.nw + threadIdx.x * 16 + 8), t.w + 8);
    t.s24 = a.sb[24];
#pragma unroll
    for (int i = 0; i < 4; i++) t.sbi[i] = a.sb[i];
  } else {
    t.s25 = a.sb[25], t.s26 = a.sb[26], t.sbp = a.sb[4 + (threadIdx.x & 3)], t.sbc = a.sb[8 + (threadIdx.x & 15)];
  }
}

// one row's finish (k_rows' CTA; kRowNT threads): the 64 partials folded in chunk order, the coefficients on warp 8
// (H 5120: warp 10), pre + the collapse on warps 0–7 (0–9). part: 64 × 25 floats, vmix / red: shared.
template <class P, int MODE>
__device__ __forceinline__ void row_finish(const Args& a, int m, const Wts& t, float* part, float* vmix, float* red) {
  using S = Shp<P>;
  const int tid = threadIdx.x;
  constexpr int NT = S::kRowNT, PER = (S::kChunks * kOut + NT - 1) / NT;
  float pp[4];  // kPrePrev: the collapse's pre, read before the CTA writes pre_out
  if constexpr (S::kPrePrev)
    if (tid < S::kColT) pre_prev<P, MODE>(a, m, pp);
  float pv[PER];
#pragma unroll
  for (int k = 0; k < PER; k++) {
    const int i = tid + k * NT;
    pv[k] = i < S::kChunks * kOut ? __ldcg(a.ws + ws_off<P>(i / kOut, a.wr0 + m) + i % kOut) : 0.f;
  }
#pragma unroll
  for (int k = 0; k < PER; k++)
    if (tid + k * NT < S::kChunks * kOut) part[tid + k * NT] = pv[k];
  __syncthreads();
  if (tid < kOut) {
    float y = part[tid];
    for (int c = 1; c < Shp<P>::kChunks; c++) y = __fadd_rn(y, part[c * kOut + tid]);
    vmix[tid] = y;
  }
  __syncthreads();
  const float f = mix_factor<P, MODE>(vmix[24]);
  if (tid >= S::kColT) {  // warp 8: post (lanes 0–3) and comb (lane L = element L; lanes 16–31 duplicate)
    float po, cm;
    coeffs_k<P>(vmix, f, t.s25, t.s26, t.sbp, t.sbc, 0, po, cm);
    const int lane = tid & 31;
    if (lane < 4) a.post[(size_t)m * 4 + lane] = po;
    if (lane < 16) a.comb[(size_t)m * 16 + lane] = cm;
  } else {
    float pre[4];
#pragma unroll
    for (int i = 0; i < 4; i++) pre[i] = pre_of<P>(vmix[i], f, t.s24, t.sbi[i]);
    if constexpr (S::kPrePrev) {
      if (tid == 0) *reinterpret_cast<float4*>(a.pre_out + (size_t)m * 4) = make_float4(pre[0], pre[1], pre[2], pre[3]);
#pragma unroll
      for (int i = 0; i < 4; i++) pre[i] = pp[i];
    }
    float x[4][16];
    if constexpr (MODE == 2) {
      float e[16];
      const bf16* er = e_row<P>(a, m) + tid * 16;
      unpack8(__ldcg(reinterpret_cast<const uint4*>(er)), e);
      unpack8(__ldcg(reinterpret_cast<const uint4*>(er + 8)), e + 8);
#pragma unroll
      for (int i = 0; i < 16; i++) x[0][i] = x[1][i] = x[2][i] = x[3][i] = e[i];
    } else {
      const bf16* r = a.R + (size_t)m * Shp<P>::kHcDim;
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int c8 = 0; c8 < 2; c8++)
          unpack8(__ldcg(reinterpret_cast<const uint4*>(r + j * Shp<P>::kHidden + tid * 16 + c8 * 8)), &x[j][c8 * 8]);
    }
    collapse<P, true>(x, pre, t.w, red, a.inp + (size_t)m * Shp<P>::kHidden);
  }
}

// EARLY: the dependent launch right after griddepcontrol.wait (the next kernel's prologue under this finish); else at
// the kernel's end
template <class P, int MODE, bool EARLY>
__global__ void __launch_bounds__(Shp<P>::kRowNT) k_rows(Args a) {
  __shared__ float vmix[kOut], red[Shp<P>::kColW], part[Shp<P>::kChunks * kOut];
  Wts t;
  load_wts<P>(a, t);
  griddep_wait();
  if constexpr (EARLY) griddep_launch();
  row_finish<P, MODE>(a, blockIdx.x, t, part, vmix, red);
}

// ---- pf / pf2: 64 chunks × groups of NB blocks of 16 rows, one launch ----------------------------------------------------
template <class P>
struct PfSmem {
  uint8_t W[wbytes<P>()];    // the chunk's fn, loaded once
  float xs[kPfRB][kCq];      // x_q of the block's rows (xsw order; MODE 2: q = h); in the finish: the norm weights (bf16)
  float vmix[kPfRB * kOut], pre_s[kPfRB * 4], red[4][2][Shp<P>::kColW];
  uint64_t bar;
  unsigned ticket;
  static_assert(Shp<P>::kHidden * 2 <= kPfRB * kCq * 4, "the norm weights in xs");
};
// the inputs of one unit (row, 8 dims of the chunk): MODE 1 / 3: R's 4 streams, out, comb, post · MODE 0: R's 4
// streams · MODE 2: e (r[0])
struct Unit {
  uint4 r[4], o;
  float4 cm[4], p;
};
template <class P, int MODE>
__device__ __forceinline__ void unit_load(const Args& a, int m, int h0, Unit& d) {
  if constexpr (MODE == 2) {
    d.r[0] = *reinterpret_cast<const uint4*>(e_row<P>(a, m) + h0);
  } else {
    const bf16* r = a.R + (size_t)m * Shp<P>::kHcDim;
#pragma unroll
    for (int j = 0; j < 4; j++) d.r[j] = *reinterpret_cast<const uint4*>(r + j * Shp<P>::kHidden + h0);
    if constexpr (is_post(MODE)) {
      d.o = *reinterpret_cast<const uint4*>(a.in + (size_t)m * Shp<P>::kHidden + h0);
#pragma unroll
      for (int i = 0; i < 4; i++) d.cm[i] = reinterpret_cast<const float4*>(a.comb + (size_t)m * 16)[i];
      d.p = *reinterpret_cast<const float4*>(a.post + (size_t)m * 4);
    }
  }
}
// make_unit's arithmetic on preloaded inputs (the same expressions), x into the block's x row xr
template <class P, int MODE>
__device__ __forceinline__ void unit_make(const Args& a, int m, int h0, int hl, const Unit& d, float* xr) {
  if constexpr (MODE == 2) {  // R = [e, e, e, e] (not kEmbedFromR), x = e
    if constexpr (!P::kEmbedFromR) {
      bf16* r = a.R + (size_t)m * Shp<P>::kHcDim;
#pragma unroll
      for (int j = 0; j < 4; j++) *reinterpret_cast<uint4*>(r + j * Shp<P>::kHidden + h0) = d.r[0];
    }
    float v[8];
    unpack8(d.r[0], v);
    *reinterpret_cast<float4*>(xr + hl) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(xr + hl + 4) = make_float4(v[4], v[5], v[6], v[7]);
    return;
  } else {
    float v[32], xi[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(d.r[j], xi[j]);
    if constexpr (MODE == 0) {
#pragma unroll
      for (int k = 0; k < 8; k++) v[4 * k] = xi[0][k], v[4 * k + 1] = xi[1][k], v[4 * k + 2] = xi[2][k], v[4 * k + 3] = xi[3][k];
    } else {
      float cm[16], p[4], o[8];
#pragma unroll
      for (int i = 0; i < 4; i++) cm[4 * i] = d.cm[i].x, cm[4 * i + 1] = d.cm[i].y, cm[4 * i + 2] = d.cm[i].z, cm[4 * i + 3] = d.cm[i].w;
      p[0] = d.p.x, p[1] = d.p.y, p[2] = d.p.z, p[3] = d.p.w;
      unpack8(d.o, o);
      bf16* r = a.R + (size_t)m * Shp<P>::kHcDim;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t wv[4];
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
          const float v0 = post1(cm, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]);
          const float v1 = post1(cm, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]);
          wv[k / 2] = pack2(v0, v1);
          v[4 * k + j] = MODE == 3 ? lo16(wv[k / 2]) : v0;
          v[4 * (k + 1) + j] = MODE == 3 ? hi16(wv[k / 2]) : v1;
        }
        *reinterpret_cast<uint4*>(r + j * Shp<P>::kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
      }
    }
#pragma unroll
    for (int k = 0; k < 8; k++)
      *reinterpret_cast<float4*>(xr + xsw(4 * hl + 4 * k)) = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
  }
}
// the chunk partials of 4 rows r0 … r0 + 3 of the block (a lane: mixer row n < 24, or Σx² for lanes ≥ 24), stored for
// those < M: the k_chunk chains' order (one fn quad pair loaded for 4 rows)
template <class P, int MODE>
__device__ __forceinline__ void pf_chains(const Args& a, const PfSmem<P>& s, int c, int m0, int r0, int M) {
  constexpr bool F32 = fn_f32<P>(MODE), L0 = MODE == 2;
  constexpr int NQ = L0 ? kCh : kCq;  // x_q a row a chunk
  const int lane = threadIdx.x & 31;
  const int n = lane < kMix ? lane : 0;
  const bool ssl = lane >= kMix;
  const float* x0 = s.xs[r0];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
  for (int q0 = 0; q0 < NQ; q0 += 8) {
    const float4 wa = fquad<F32>(s.W, q0 >> 2, n), wb = fquad<F32>(s.W, (q0 >> 2) + 1, n);
    const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int rr = 0; rr < 4; rr++) {
      const float4 xa = *reinterpret_cast<const float4*>(x0 + rr * kCq + (L0 ? q0 : xsw(q0)));
      const float4 xb = *reinterpret_cast<const float4*>(x0 + rr * kCq + (L0 ? q0 + 4 : xsw(q0 + 4)));
      const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
      for (int k = 0; k < 8; k++) acc[rr] = __fmaf_rn(ssl ? xv[k] : wv[k], xv[k], acc[rr]);
    }
  }
#pragma unroll
  for (int rr = 0; rr < 4; rr++)
    if (r0 + rr < M) a.ws[ws_off<P>(c, a.wr0 + m0 + r0 + rr) + lane] = acc[rr];
}

// the collapse of row mg by group g (64 threads: warps 2g, 2g + 1), thread t: the work of base threads
// e = 32·(2k + rw) + lane, k = 0 … KB − 1 (KB = 4; H 5120: 5) — the same 16 dims a thread, the same sequential Σol², the
// same warp butterflies (a base warp's lanes are this warp's lanes), the same butterfly over the 8 (10) warp sums. nws:
// the norm weights (shared). MODE 2: R = [e, e, e, e] — e read once (8 KB a row, not R's 32 KB), the same values in
// every stream.
template <class P, int MODE>
__device__ __forceinline__ void collapse4(const Args& a, int mg, const float (&pre)[4], float* red, int t, int g,
                                          const bf16* nws) {
  using S = Shp<P>;
  constexpr int NS = MODE == 2 ? 1 : 4;  // streams read
  constexpr int KB = S::kColW / 2;       // base warps a warp of the group
  const int rw = t >> 5, l = t & 31;
  const bf16* r = MODE == 2 ? e_row<P>(a, mg) : a.R + (size_t)mg * S::kHcDim;
  float s[KB];
  uint32_t pk[KB][8];  // bf16(ol) of the KB base threads' 16 dims
#pragma unroll
  for (int k2 = 0; k2 < KB; k2 += 2) {
    uint4 u[2][NS][2];
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      if (k2 + kk >= KB) break;
      const int e = 32 * (2 * (k2 + kk) + rw) + l;
#pragma unroll
      for (int j = 0; j < NS; j++)
#pragma unroll
        for (int c8 = 0; c8 < 2; c8++) u[kk][j][c8] = __ldcg(reinterpret_cast<const uint4*>(r + j * S::kHidden + e * 16 + c8 * 8));
    }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      if (k2 + kk >= KB) break;
      float x[4][16];
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int c8 = 0; c8 < 2; c8++) unpack8(u[kk][MODE == 2 ? 0 : j][c8], &x[j][c8 * 8]);
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const float o0 = col1<P>(pre, x[0][i], x[1][i], x[2][i], x[3][i]);
        const float q0 = stat1<P>(o0);
        s2 = __fmaf_rn(q0, q0, s2);
        const float o1 = col1<P>(pre, x[0][i + 1], x[1][i + 1], x[2][i + 1], x[3][i + 1]);
        const float q1 = stat1<P>(o1);
        s2 = __fmaf_rn(q1, q1, s2);
        pk[k2 + kk][i / 2] = pack2(o0, o1);
      }
      s[k2 + kk] = s2;
    }
  }
#pragma unroll
  for (int k = 0; k < KB; k++) s[k] = warp_sum(s[k]);  // base warp 2k + rw
  if (l == 0) {
#pragma unroll
    for (int k = 0; k < KB; k++) red[2 * k + rw] = s[k];
  }
  asm volatile("bar.sync %0, 64;\n" ::"r"(1 + g) : "memory");
  float v = l < S::kColW ? red[l] : 0.f;  // the base's warp 0 over the 8 (10) warp sums
  v = warp_sum(v);
  const float rs = norm_rs<P>(v);
#pragma unroll
  for (int k = 0; k < KB; k++) {
    const int e = 32 * (2 * k + rw) + l;
    float w[16];
    unpack8(*reinterpret_cast<const uint4*>(nws + e * 16), w);
    unpack8(*reinterpret_cast<const uint4*>(nws + e * 16 + 8), w + 8);
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = pack2(norm_out(lo16(pk[k][i]), rs, w[2 * i]), norm_out(hi16(pk[k][i]), rs, w[2 * i + 1]));
    uint4* d = reinterpret_cast<uint4*>(a.inp + (size_t)mg * Shp<P>::kHidden + e * 16);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]);
    d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

// the finish of row block b (this CTA arrived last at it): its rows' partials are in L2. Threads ≥ 256 (pf2's ticket
// warp) only take the barriers. DISC: a full block on aligned absolute rows (its partial lines its own) drops its
// partial lines from L2 once read (discard: no write-back of dead lines to DRAM).
template <class P, int MODE, bool DISC>
__device__ __noinline__ void pf_finish(const Args& a, PfSmem<P>& s, int b) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool w8 = tid < kPfNT;
  const int m0 = b * kPfRB, M = min(kPfRB, a.M - m0);
  bf16* nws = reinterpret_cast<bf16*>(&s.xs[0][0]);
  if (w8) {
    for (int i = tid; i < Shp<P>::kHidden / 8; i += kPfNT) reinterpret_cast<uint4*>(nws)[i] = reinterpret_cast<const uint4*>(a.nw)[i];
    for (int i = tid; i < M * kOut; i += kPfNT) {  // y = P_0, y += P_c in chunk order; the 64 loads in flight
      const int m = i / kOut, n = i % kOut;
      const float* src = a.ws + ws_off<P>(0, a.wr0 + m0 + m) + n;  // chunk k at + k · kWsReg
      float pv[Shp<P>::kChunks];
#pragma unroll
      for (int k = 0; k < Shp<P>::kChunks; k++) pv[k] = __ldcg(src + (size_t)k * kWsReg);
      float y = pv[0];
#pragma unroll
      for (int k = 1; k < Shp<P>::kChunks; k++) y = __fadd_rn(y, pv[k]);
      s.vmix[i] = y;
    }
  }
  __syncthreads();
  if constexpr (DISC) {
    if (M == kPfRB && ((a.wr0 + m0) & (kPfRB - 1)) == 0) {
      const char* base = reinterpret_cast<const char*>(a.ws + ws_off<P>(0, a.wr0 + m0));
      for (int l = tid; l < Shp<P>::kChunks * (kWsReg * 4 / 128); l += blockDim.x)
        asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(base + (size_t)l * 128) : "memory");
    }
  }
  if (w8) {  // coefficients: warp w → rows 2w (lanes 0–15), 2w + 1 (lanes 16–31); pre for every row
    const int hb = lane & 16, m = 2 * warp + (hb >> 4);
    const float* vm = s.vmix + min(m, M - 1) * kOut;  // rows past the block compute a copy (all lanes shuffle)
    float po, cm;
    coeffs<P>(vm, mix_factor<P, MODE>(vm[24]), a.sb, hb, po, cm);
    if (m < M) {
      if ((lane & 15) < 4) a.post[(size_t)(m0 + m) * 4 + (lane & 3)] = po;
      a.comb[(size_t)(m0 + m) * 16 + (lane & 15)] = cm;
    }
    if (tid < M * 4) {
      const float* v2 = s.vmix + (tid >> 2) * kOut;
      const float pn = pre_of<P>(v2[tid & 3], mix_factor<P, MODE>(v2[24]), a.sb[24], a.sb[tid & 3]);
      if constexpr (Shp<P>::kPrePrev) {  // the collapse's pre: the previous mixer's (read, then this one's written)
        const size_t i = size_t(m0) * 4 + tid;
        s.pre_s[tid] = MODE == 2 ? ((tid & 3) == 0 ? 1.f : 0.f) : __ldcg(a.pre_in + i);
        a.pre_out[i] = pn;
      } else {
        s.pre_s[tid] = pn;
      }
    }
  }
  __syncthreads();
  if (w8) {  // the collapse: group g (warps 2g, 2g + 1) → rows g, g + 4, g + 8, g + 12
    const int g = tid >> 6, t = tid & 63;
#pragma unroll 1
    for (int m = g, it = 0; m < M; m += 4, it++) {
      const float pr[4] = {s.pre_s[4 * m], s.pre_s[4 * m + 1], s.pre_s[4 * m + 2], s.pre_s[4 * m + 3]};
      collapse4<P, MODE>(a, m0 + m, pr, s.red[g][it & 1], t, g, nws);
    }
  }
  if (tid == 0) a.cnt[a.wr0 + m0] = 0u;
  __syncthreads();  // xs / vmix / pre_s / red reused by the next finish
}

// pf: grid (64 chunks, ⌈M / (16·NB)⌉ groups of NB row blocks), 256 threads, programmatic launch. Warps 0–3 make x
// (and R') one unit a thread, then load the next block's inputs; warps 4–7 the chunk partials, a lane 4 rows' chains;
// tid 128 takes the block's ticket; a block the CTA arrived last at is finished after the CTA's own blocks. CPA: the
// fn by warp 0's cp.async pieces (the head comment's cpa).
template <class P, int MODE, int NB, bool CPA = false>
__global__ void __launch_bounds__(kPfNT, 2) k_pf(Args a) {
  __shared__ __align__(128) PfSmem<P> s;
  const int c = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nblk = (a.M + kPfRB - 1) / kPfRB, b0 = blockIdx.y * NB, b1 = min(b0 + NB, nblk);
  constexpr uint32_t wb = MODE == 2 ? kWBytesB : wbytes<P>();
  if constexpr (CPA) {
    if (tid < 32) {
      if (tid == 0) mbar_init32(&s.bar);
      __syncwarp();
      cpa_load<wb>(s.W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, tid, &s.bar);
    }
  } else if (tid == 0) {
    mbar_init(&s.bar);
    tma_load(s.W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, wb, &s.bar);
  }
  griddep_wait();
  const int um = tid >> 3, hl = (tid & 7) * 8, h0 = c * kCh + hl;  // warps 0–3: unit (row um, dims h0 …)
  Unit d;
  if (tid < 128 && b0 * kPfRB + um < a.M) unit_load<P, MODE>(a, b0 * kPfRB + um, h0, d);
  unsigned pend = 0;  // blocks (bit b − b0) to finish
#pragma unroll 1
  for (int b = b0; b < b1; b++) {
    const int m0 = b * kPfRB, M = min(kPfRB, a.M - m0);
    if (tid < 128 && um < M) unit_make<P, MODE>(a, m0 + um, h0, hl, d, s.xs[um]);
    __syncthreads();  // [A] xs ready
    if (tid < 128) {
      if (b + 1 < b1 && m0 + kPfRB + um < a.M) unit_load<P, MODE>(a, m0 + kPfRB + um, h0, d);  // the next block in flight
    } else if (lane < kOut && 4 * (warp - 4) < M) {  // warp 4 + k → rows 4k … 4k + 3
      if (b == b0) mbar_wait(&s.bar, 0);
      pf_chains<P, MODE>(a, s, c, m0, 4 * (warp - 4), M);
    }
    __syncthreads();  // [B] partials stored, xs free
    if (tid == 128) {  // release: bar.sync, then one thread's fence and acq_rel atomic
      __threadfence();
      s.ticket = atom_add_acq_rel(a.cnt + a.wr0 + m0, 1u);
    }
    __syncthreads();  // [C]
    if (s.ticket == Shp<P>::kChunks - 1) pend |= 1u << (b - b0);
  }
  griddep_launch();
  if (!pend) return;
  __threadfence();
#pragma unroll 1
  for (int b = b0; b < b1; b++)
    if (pend >> (b - b0) & 1) pf_finish<P, MODE, false>(a, s, b);
}

// pf2: pf's work and order per block (the same units, chains, partial stores and finish: bitwise pf) with NB blocks a
// CTA and a 9th warp taking the tickets: [A] / [B] are named barriers of warps 0–7; the consumers (warps 4–7) arrive
// at TK once their partials are stored, the ticket warp syncs TK, arrives at the next block's [A] (so TK's next
// arrivals come after this sync) and only then fences and takes the ticket.
constexpr int kBarA = 1, kBarB = 2, kBarTK = 3;  // pf_finish's collapse4 uses 1 + g (g < 4) only after the loop

template <class P, int MODE, int NB, bool DISC, bool CPA = false>  // CPA: the fn by warp 0's cp.async pieces
__global__ void __launch_bounds__(kNT, 2) k_pf2(Args a) {
  __shared__ __align__(128) PfSmem<P> s;
  const int c = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nblk = (a.M + kPfRB - 1) / kPfRB, b0 = blockIdx.y * NB, b1 = min(b0 + NB, nblk);
  constexpr uint32_t wb = MODE == 2 ? kWBytesB : wbytes<P>();
  if constexpr (CPA) {
    if (tid < 32) {
      if (tid == 0) mbar_init32(&s.bar);
      __syncwarp();
      cpa_load<wb>(s.W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, tid, &s.bar);
    }
  } else if (tid == 0) {
    mbar_init(&s.bar);
    tma_load(s.W, reinterpret_cast<const uint8_t*>(a.w) + (size_t)c * wb, wb, &s.bar);
  }
  griddep_wait();
  if (warp == 8) {  // the ticket warp
    unsigned pend = 0;
    nb_arrive(kBarA, kNT);
#pragma unroll 1
    for (int b = b0; b < b1; b++) {
      nb_sync(kBarTK, 160);
      if (b + 1 < b1) nb_arrive(kBarA, kNT);
      if (lane == 0) {
        __threadfence();
        if (atom_add_acq_rel(a.cnt + a.wr0 + b * kPfRB, 1u) == Shp<P>::kChunks - 1) pend |= 1u << (b - b0);
      }
    }
    if (lane == 0) s.ticket = pend;
  } else {
    const int um = tid >> 3, hl = (tid & 7) * 8, h0 = c * kCh + hl;  // warps 0–3: unit (row um, dims h0 …)
    Unit d;
    if (tid < 128 && b0 * kPfRB + um < a.M) unit_load<P, MODE>(a, b0 * kPfRB + um, h0, d);
#pragma unroll 1
    for (int b = b0; b < b1; b++) {
      const int m0 = b * kPfRB, M = min(kPfRB, a.M - m0);
      if (tid < 128 && um < M) unit_make<P, MODE>(a, m0 + um, h0, hl, d, s.xs[um]);
      nb_sync(kBarA, kNT);  // [A] xs ready (and the ticket warp done with the previous block's TK)
      if (tid < 128) {
        if (b + 1 < b1 && m0 + kPfRB + um < a.M) unit_load<P, MODE>(a, m0 + kPfRB + um, h0, d);  // the next block
      } else {
        if (lane < kOut && 4 * (warp - 4) < M) {  // warp 4 + k → rows 4k … 4k + 3
          if (b == b0) mbar_wait(&s.bar, 0);
          pf_chains<P, MODE>(a, s, c, m0, 4 * (warp - 4), M);
        }
        nb_arrive(kBarTK, 160);  // this block's partials stored (for the ticket warp)
      }
      nb_sync(kBarB, kPfNT);  // [B] xs free
    }
  }
  __syncthreads();
  const unsigned pend = s.ticket;
  griddep_launch();
  if (!pend) return;
  __threadfence();
#pragma unroll 1
  for (int b = b0; b < b1; b++)
    if (pend >> (b - b0) & 1) pf_finish<P, MODE, DISC>(a, s, b);
}

// ---- tail: the post alone, and / or the collapse with the previous mixer's pre (kPrePrev models) --------------------------
// One CTA (H / 16 threads, 16 dims a thread: the base's collapse threads) a row, programmatic launch. in: the post
// (R'_j = bf16(post1(…)), the expression of make_unit, stored in place; nullptr: R as stored). pre: the collapse of the
// stored bf16 R' with pre [M][4] (the base's collapse: inp = bf16((bf16(ol) · rs) · w), w = nw; ol (optional): bf16(ol)
// before the norm); nullptr: the post alone (before a layer that changes R: Engram). Uses: the last boundary
// (model.py 1271: hc_pre with the last FFN's pre, then the final norm), a drafter's head (forward_head 1147: x = hc_pre
// → ol for the confidence head, norm(x) → inp for the head).
struct Tail {
  bf16* R;            // [M][4][H]
  const bf16* in;     // [M][H] the last sublayer's output (nullptr: no post)
  const float* post;  // [M][4]
  const float* comb;  // [M][16]
  const float* pre;   // [M][4] (nullptr: no collapse)
  const bf16* nw;     // [H] the norm weight (with pre)
  bf16* inp;          // [M][H] the normed collapse (with pre)
  bf16* ol;           // [M][H] bf16(ol) or nullptr
  int M;
};
template <class P, bool OL>
__global__ void __launch_bounds__(Shp<P>::kColT) k_tail(Tail t) {
  using S = Shp<P>;
  __shared__ float red[S::kColW];
  const int m = blockIdx.x, tid = threadIdx.x;
  griddep_wait();  // R, in, post, comb, pre come from the previous kernels
  bf16* r = t.R + (size_t)m * S::kHcDim;
  float x[4][16];
  float cm[16], p[4];
  if (t.in) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 c4 = reinterpret_cast<const float4*>(t.comb + (size_t)m * 16)[i];
      cm[4 * i] = c4.x, cm[4 * i + 1] = c4.y, cm[4 * i + 2] = c4.z, cm[4 * i + 3] = c4.w;
    }
    const float4 p4 = *reinterpret_cast<const float4*>(t.post + (size_t)m * 4);
    p[0] = p4.x, p[1] = p4.y, p[2] = p4.z, p[3] = p4.w;
  }
#pragma unroll
  for (int c8 = 0; c8 < 2; c8++) {
    const int h0 = tid * 16 + c8 * 8;
    float xi[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(r + j * S::kHidden + h0), xi[j]);
    if (t.in) {
      float o[8];
      unpack8(*reinterpret_cast<const uint4*>(t.in + (size_t)m * S::kHidden + h0), o);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t wv[4];
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
          wv[k / 2] = pack2(post1(cm, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]),
                            post1(cm, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]));
          x[j][c8 * 8 + k] = lo16(wv[k / 2]), x[j][c8 * 8 + k + 1] = hi16(wv[k / 2]);
        }
        *reinterpret_cast<uint4*>(r + j * S::kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int k = 0; k < 8; k++) x[j][c8 * 8 + k] = xi[j][k];
    }
  }
  griddep_launch();
  if (!t.pre) return;
  const float4 p4 = *reinterpret_cast<const float4*>(t.pre + (size_t)m * 4);
  const float pre[4] = {p4.x, p4.y, p4.z, p4.w};
  float w[16];
  unpack8(*reinterpret_cast<const uint4*>(t.nw + tid * 16), w);
  unpack8(*reinterpret_cast<const uint4*>(t.nw + tid * 16 + 8), w + 8);
  collapse<P, false, OL>(x, pre, w, red, t.inp + (size_t)m * S::kHidden, OL ? t.ol + (size_t)m * S::kHidden : nullptr);
}

// ---- stream_mean: out[m][h] = bf16((((R_0 + R_1) + R_2) + R_3) · 0.25) of a stored R (fp32 adds; torch's bf16
// mean(dim = streams): DSpark's main hidden, model.py 1269). One thread 8 dims, programmatic launch. ldo: out's row
// stride (elements; the target layers' pieces of one [M][3H] row).
template <class P>
__global__ void __launch_bounds__(256) k_smean(const bf16* R, int M, bf16* out, int ldo) {
  using S = Shp<P>;
  griddep_wait();
  const int i = blockIdx.x * 256 + threadIdx.x, m = i / (S::kHidden / 8), h0 = (i % (S::kHidden / 8)) * 8;
  if (m < M) {
    const bf16* r = R + (size_t)m * S::kHcDim + h0;
    float x[4][8];
#pragma unroll
    for (int j = 0; j < 4; j++) unpack8(*reinterpret_cast<const uint4*>(r + j * S::kHidden), x[j]);
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
      const float a0 = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(x[0][k], x[1][k]), x[2][k]), x[3][k]), 0.25f);
      const float a1 = __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(x[0][k + 1], x[1][k + 1]), x[2][k + 1]), x[3][k + 1]), 0.25f);
      o[k / 2] = pack2(a0, a1);
    }
    *reinterpret_cast<uint4*>(out + (size_t)m * ldo + h0) = make_uint4(o[0], o[1], o[2], o[3]);
  }
  griddep_launch();
}

// ---- host ---------------------------------------------------------------------------------------------------------------
template <class... Pa, class... A>
void launch_pdl(void (*k)(Pa...), dim3 grid, int threads, size_t smem, cudaStream_t s, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}

// the workspace (one an engine module): chunk partials and the tickets (0 between calls)
inline float* g_ws = nullptr;
inline unsigned* g_cnt = nullptr;
inline int g_rows = 0;
inline size_t g_ws_bytes = 0;  // the largest reserve's partials (policies of other shapes in one module)
inline int g_rows_force = 0;  // tests: rows a k_chunk warp chain (1, 2, 4, 8); 0 = from M

// once at load, before any graph capture, for the largest absolute row any call reaches
template <class P>
void reserve(int max_rows) {
  static const bool attrs = [] {  // k_base's shared-memory opt-ins, once
    CUDA_CHECK(cudaFuncSetAttribute(k_base<P, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, Shp<P>::kHcDim * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_base<P, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, Shp<P>::kHcDim * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_base<P, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, Shp<P>::kHcDim * 4));
    CUDA_CHECK(cudaFuncSetAttribute(k_base<P, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, Shp<P>::kHidden * 4));
    return true;
  }();
  (void)attrs;
  const int rows = max_rows > g_rows ? max_rows : g_rows;
  const size_t bytes = ws_floats<P>(rows) * 4;
  if (rows <= g_rows && bytes <= g_ws_bytes) return;
  if (g_ws) cudaFree(g_ws), cudaFree(g_cnt);
  const size_t nb = bytes > g_ws_bytes ? bytes : g_ws_bytes;
  CUDA_CHECK(cudaMalloc(&g_ws, nb));
  CUDA_CHECK(cudaMalloc(&g_cnt, size_t(rows) * sizeof(unsigned)));
  CUDA_CHECK(cudaMemset(g_cnt, 0, size_t(rows) * sizeof(unsigned)));
  g_rows = rows, g_ws_bytes = nb;
}
inline size_t ws_bytes() { return g_ws_bytes; }

// a call's arguments on rows [r0, r0 + M) of buffers whose row 0 the pointers are at (in: [·][H], R: [·][4H],
// post / comb, inp; kPrePrev: pre_in / pre_out [·][4]); w: fnq (MODE 0 / 1 / 3) or fnb (MODE 2)
template <class P>
inline Args make_args(const void* w, const float* sb, const bf16* nw, const bf16* in, bf16* R, int r0, int M,
                      float* post, float* comb, bf16* inp, const float* pre_in = nullptr, float* pre_out = nullptr) {
  using S = Shp<P>;
  if (r0 < 0 || !g_ws || r0 + M > g_rows || ws_floats<P>(r0 + M) * 4 > g_ws_bytes)
    qlog::fail("mhc", "rows %d … %d beyond the %d reserved (mhc reserve at load)", r0, r0 + M - 1, g_rows);
  const size_t o = size_t(r0);
  Args a{w,           sb,           nw,  R ? R + o * S::kHcDim : nullptr, in ? in + o * S::kHidden : nullptr,
         post + o * 4, comb + o * 16, inp + o * S::kHidden, g_ws, g_cnt, M, r0};
  a.pre_in = pre_in ? pre_in + o * 4 : nullptr;
  a.pre_out = pre_out ? pre_out + o * 4 : nullptr;
  return a;
}
// the calls that name no policy: H 4096, no pre_in / pre_out (as before the shape was a policy member)
inline Args make_args(const void* w, const float* sb, const bf16* nw, const bf16* in, bf16* R, int r0, int M,
                      float* post, float* comb, bf16* inp) {
  return make_args<Shape4096>(w, sb, nw, in, R, r0, M, post, comb, inp);
}

// rows a warp chain: the 8 warps cover ⌈rows a pass / R⌉ (ERNIE P2405's measured choice)
inline int rows_of(int M) {
  const int mp = M < kPass ? M : kPass;
  if (g_rows_force) return g_rows_force > (mp + 7) / 8 ? g_rows_force : (mp + 7) / 8;
  return M == 1 ? 1 : mp <= 8 ? 2 : 4;
}

// kPrePrev: pre_out always, pre_in unless MODE 2 (the identity)
template <class P, int MODE>
inline void pre_check(const Args& a) {
  if constexpr (Shp<P>::kPrePrev)
    if (!a.pre_out || (MODE != 2 && !a.pre_in)) qlog::fail("mhc", "a kPrePrev call (mode %d) without pre_in / pre_out", MODE);
}

template <class P, int MODE>
void base(const Args& a, cudaStream_t s) {
  if (a.M <= 0) return;
  pre_check<P, MODE>(a);
  k_base<P, MODE><<<a.M, Shp<P>::kColT, size_t(MODE == 2 ? Shp<P>::kHidden : Shp<P>::kHcDim) * 4, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

// cpa (the last argument of the three schedules; default false = the bulk-copy forms): the kernels' CPA forms — the
// same bits (the head comment). Only the form that runs is touched: the bulk form's first launch raises the context's
// stack limit (cpa_load's comment).
template <class P, int MODE, int R>
void launch_chunk(bool cpa, dim3 g, cudaStream_t s, const Args& a, int rb) {
  if (cpa) launch_pdl(k_chunk<P, MODE, R, true>, g, kNT, 0, s, a, rb);
  else launch_pdl(k_chunk<P, MODE, R, false>, g, kNT, 0, s, a, rb);
}

template <class P, int MODE>
void chunk_rows(const Args& a, int rb, bool early_rows, cudaStream_t s, bool cpa = false) {
  if (a.M <= 0) return;
  pre_check<P, MODE>(a);
  const dim3 g(Shp<P>::kChunks, (a.M + rb - 1) / rb);
  switch (rows_of(a.M < rb ? a.M : rb)) {
    case 1: launch_chunk<P, MODE, 1>(cpa, g, s, a, rb); break;
    case 2: launch_chunk<P, MODE, 2>(cpa, g, s, a, rb); break;
    case 4: launch_chunk<P, MODE, 4>(cpa, g, s, a, rb); break;
    default: launch_chunk<P, MODE, 8>(cpa, g, s, a, rb); break;
  }
  if (early_rows) launch_pdl(k_rows<P, MODE, true>, dim3(a.M), Shp<P>::kRowNT, 0, s, a);
  else launch_pdl(k_rows<P, MODE, false>, dim3(a.M), Shp<P>::kRowNT, 0, s, a);
}

template <class P, int MODE>
void pf(const Args& a, int nb, cudaStream_t s, bool cpa = false) {  // nb 1 | 2
  if (a.M <= 0) return;
  pre_check<P, MODE>(a);
  const dim3 g(Shp<P>::kChunks, (a.M + kPfRB * nb - 1) / (kPfRB * nb));
  auto k = nb == 1 ? (cpa ? k_pf<P, MODE, 1, true> : k_pf<P, MODE, 1, false>)
                   : (cpa ? k_pf<P, MODE, 2, true> : k_pf<P, MODE, 2, false>);
  launch_pdl(k, g, kPfNT, 0, s, a);
}

template <class P, int MODE>
void pf2(const Args& a, int nb, bool disc, cudaStream_t s, bool cpa = false) {  // nb 2 | 4
  if (a.M <= 0) return;
  pre_check<P, MODE>(a);
  const dim3 g(Shp<P>::kChunks, (a.M + kPfRB * nb - 1) / (kPfRB * nb));
  auto k = cpa ? (nb == 4 ? (disc ? k_pf2<P, MODE, 4, true, true> : k_pf2<P, MODE, 4, false, true>)
                          : (disc ? k_pf2<P, MODE, 2, true, true> : k_pf2<P, MODE, 2, false, true>))
               : (nb == 4 ? (disc ? k_pf2<P, MODE, 4, true, false> : k_pf2<P, MODE, 4, false, false>)
                          : (disc ? k_pf2<P, MODE, 2, true, false> : k_pf2<P, MODE, 2, false, false>));
  launch_pdl(k, g, kNT, 0, s, a);
}

template <class P>
void tail(const Tail& t, cudaStream_t s) {
  if (t.M <= 0) return;
  if (t.pre && (!t.nw || !t.inp)) qlog::fail("mhc", "tail: a collapse needs nw and inp");
  if (t.ol && t.pre) launch_pdl(k_tail<P, true>, dim3(t.M), Shp<P>::kColT, 0, s, t);
  else launch_pdl(k_tail<P, false>, dim3(t.M), Shp<P>::kColT, 0, s, t);
}
template <class P>
void stream_mean(const bf16* R, int M, bf16* out, int ldo, cudaStream_t s) {
  if (M <= 0) return;
  const int n = M * (Shp<P>::kHidden / 8);
  launch_pdl(k_smean<P>, dim3((n + 255) / 256), 256, 0, s, R, M, out, ldo);
}

// ---- upload ---------------------------------------------------------------------------------------------------------------
struct Mixer {  // (H = the policy's kHidden: 4096 or 5120)
  void* fnq = nullptr;   // device [H h][24][4 j] in the policy's fn type: fn[n][j·H + h] (q = 4h + j)
  float* fnb = nullptr;  // device fp32 [H / 4][24][4]: Σ_j fn[n][j·H + h] at [h / 4][n][h % 4] (broadcast only)
  float* sb = nullptr;   // device [27]: base[24], scale[3]
  bf16* nw = nullptr;    // device [H]: the fused RMSNorm weight
};
template <class T>
T* upload_vec(const std::vector<T>& v) {
  T* d;
  CUDA_CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
inline uint16_t bf16_bits_rn(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// fn(n, q): mixer row n < 24, input q = j·H + h, as fp32 (exact in the policy's fn type); base [24], scale [3]
// (pre, post, comb); nw: the norm weight's bf16 bits [H]; broadcast: also the layer-0 fnb (fp32 sums, j in order)
template <class P, class F>
Mixer upload(F fn, const float* base, const float* scale, const uint16_t* nw, bool broadcast) {
  Mixer m;
  if constexpr (P::kFnF32) {
    std::vector<float> q(size_t(Shp<P>::kHcDim) * kMix);
    for (int h = 0; h < Shp<P>::kHidden; h++)
      for (int n = 0; n < kMix; n++)
        for (int j = 0; j < kStreams; j++) q[(size_t(h) * kMix + n) * 4 + j] = fn(n, j * Shp<P>::kHidden + h);
    m.fnq = upload_vec(q);
  } else {
    std::vector<uint16_t> q(size_t(Shp<P>::kHcDim) * kMix);
    for (int h = 0; h < Shp<P>::kHidden; h++)
      for (int n = 0; n < kMix; n++)
        for (int j = 0; j < kStreams; j++) q[(size_t(h) * kMix + n) * 4 + j] = bf16_bits_rn(fn(n, j * Shp<P>::kHidden + h));
    m.fnq = upload_vec(q);
  }
  if (broadcast) {
    std::vector<float> b(size_t(Shp<P>::kHidden) * kMix);
    for (int n = 0; n < kMix; n++)
      for (int h = 0; h < Shp<P>::kHidden; h++) {
        float s = fn(n, h);
        for (int j = 1; j < kStreams; j++) s += fn(n, j * Shp<P>::kHidden + h);
        b[(size_t(h / 4) * kMix + n) * 4 + h % 4] = s;
      }
    m.fnb = upload_vec(b);
  }
  std::vector<float> sb(27);
  std::memcpy(sb.data(), base, kMix * 4);
  std::memcpy(sb.data() + kMix, scale, 3 * 4);
  m.sb = upload_vec(sb);
  m.nw = reinterpret_cast<bf16*>(upload_vec(std::vector<uint16_t>(nw, nw + Shp<P>::kHidden)));
  return m;
}
inline void release(Mixer& m) {
  cudaFree(m.fnq), cudaFree(m.fnb), cudaFree(m.sb), cudaFree(m.nw);
  m = Mixer{};
}

}  // namespace PLUS_NS::mhclib
