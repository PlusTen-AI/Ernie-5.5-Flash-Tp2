// delta.cuh — gated delta-rule linear attention (Gated DeltaNet, Kimi Delta Attention): decode / verify / commit as one
// kernel skeleton, each model's numerics as a policy. Included by the model's kernel file (models/<m>/engine/src/
// kernels/<family>/<family>.cu: Qwen gdn, GLM kda), which defines its policy, wraps the launches in its own API and
// keeps its prefill kernels (they take the device helpers below). Types: delta.h. Header-only: no build list changes.
//
// dec_kernel<P, SPEC, PEND> (from Qwen Plus gdn.cu: P2503's base kernel + P2504's fused commit; GLM's KDA decode was its
// port with a per-channel decay): grid (H × NC, B), cluster HPK × NC = the HPK v-heads of one k-head × NC V-slices of
// R = 128 / NC rows. Each CTA cp.asyncs its constants (conv taps, norm weight, a per-channel dt_bias) before the PDL
// wait, then the rows' inputs (conv window of the k-head's q|k channels and its own v rows, z, β, gate input), then
// streams its S slice [R, 128] fp32 into registers. Per on-chip chunk of ≤ TC rows: conv + silu, e^g, β, l2norm →
// delta rule per row with S in registers → bf16 o → gated RMSNorm (Σo² of the head summed over the NC slices through
// DSMEM, fixed order) → core. S is read once and written once a call (stored after the norm's cluster barrier).
//   S in registers: warp wp owns rows v0 + wp·RW + [0, RW); lane (g = lane/8, p = lane%8) holds rows g + 4m (m < RM)
//   at float4 columns p + 8j (j < 4) — every load / store instruction covers whole 128-B lines, a row reduces over 8
//   lanes only (dot4 then row_sum8, the same tree for every policy).
//   Conv state race: q|k channels are shared by the cluster; every CTA has its copy of the old state before the first
//   cluster barrier, cluster rank 0 writes the new q|k state after it. v channels have one owner.
// SPEC (verify): the same arithmetic and outputs, S and the conv state only read; the record of sequence b receives
//   per row e^g, δ, k̂ and the pre-conv x. Once δ is known the update S ← fma(δ, k̂, S·e^g) is elementwise, so the
//   state after any prefix of the rows is rebuilt from the record with the kernel's two roundings in its order.
// PEND (with SPEC): the previous verify's kept rows (pending: rows 0 … np−1 of pend[b], np = npend[b] ≤ 0: none) are
//   applied first — the conv window of the new rows comes from (old conv ‖ pending x rows), stored as the committed
//   conv state after the first cluster barrier; S is replayed in registers before the delta rule (commit_kernel's
//   arithmetic, row after row) and stored at once. S read once + written once a round. In place (pend[b] == recs[b])
//   is safe: every pending value a CTA reads is shared at most within its cluster (δ: own rows; k̂, e^g, q|k x: the
//   k-head's cluster; v x: own rows), all of it lands in smem before the first cluster barrier, and every record store
//   comes after it.
// commit_kernel<P>: the pending rows without a new verify (flush; before prefill, snapshots, plain steps), all layers
//   in one launch: pair p = l·B + b advances *states[p] by the first n[b] rows of *recs[p].
// Contracts (every policy): verify + commit(n) == plain on those n rows — S, conv state and core bitwise; a row's bits
// never depend on B or the other sequences (rows alone == batched); a chain of pending verifies + a flush == verify +
// commit after each round. Graph-capturable (device-indexed states / rows, no host sync), no global scratch.
//
// ---- the policy: a struct of static constexpr fields (the model's kernel file) ------------------------------------
//   shape     kH, kHK          v-heads / k-heads of the rank (HPK = kH / kHK v-heads share a k-head's q, k)
//             kTC              rows a chunk on chip (smem)
//             kMinBlocks       __launch_bounds__ min blocks an SM
//             kRecRows         rows of one sequence a verify call holds (record capacity)
//             kRecEg, kRecDl, kRecK, kRecX   the record's per-row strides (elements)
//   numerics  ConvW, kConv     conv taps: Conv::bfp — bf16 taps, each product rounded to bf16, fp32 adds (vLLM's
//                              causal_conv1d_update) | Conv::fma — fp32 taps, an fma chain in tap order
//             kGateCh          e^g per key channel (true) or one per v-head (false); dt_bias likewise
//             kGate, kGateLB   e^g: Gate::softplus — exp(A·softplus(a + dt_bias)), IEEE expf / logf, A = −exp(A_log)
//                              | Gate::lbsig — ex2.approx(lb·sigmoid(expA·(g + dt_bias))·log2 e), expA = exp(A_log)
//             kL2, kL2Eps      l2norm: L2::div — x / sqrtf(Σx² + eps) | L2::rsq — x · rsqrtf(Σx² + eps); q also ·128^-½
//             kSig             sigmoid of β and of the output gate z: Sig::ieee — 1/(1 + expf(−x)) | Sig::fast — __expf
//             kNormEps         gated RMSNorm eps: core = bf16(((o·rsqrt(Σo²/128 + eps))·w)·sigmoid(z)), o bf16
//   launch    kPdlAlways       PDL entry (launch_dependents, then wait) always | only when the launch asks (`pdl`)
// Fixed for every policy: head dim 128 (q, k, v), 4 conv taps, conv silu = bf16(c / (1 + __expf(−c))), NC = 2, 256
// threads, the S layout and reduction trees above, the commit's 2 × 64-row blocks a head.
#pragma once
#include <cooperative_groups.h>

#include <cstdio>
#include <type_traits>

#include "core/common.h"
#include "core/log.h"
#include "kernels/delta/delta.h"

namespace PLUS_NS {
namespace delta {

enum class Conv : int { bfp = 0, fma = 1 };
enum class Gate : int { softplus = 0, lbsig = 1 };
enum class L2 : int { div = 0, rsq = 1 };
enum class Sig : int { ieee = 0, fast = 1 };

constexpr int kD = 128;                      // q / k / v head dim
constexpr int kNC = 2, kR = kD / kNC;        // CTAs a v-head, v rows a CTA
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kCH = 2 * kD + kR;             // conv channels a CTA: q | k of the k-head, own v rows
constexpr int kRW = kR / kWarps, kRM = kRW / 4;  // S rows a warp, a lane
constexpr int kCmRows = 64, kCmJ = kCmRows / kWarps;  // commit: S rows a block, a thread
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kQScale = 0.08838834764831845f;  // 128^-½
static_assert(kRW % 4 == 0 && kR % kWarps == 0 && kR % 8 == 0, "split");

// ---- device helpers (also the models' prefill kernels') ----------------------------------------------------------
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }      // Sig::fast
__device__ __forceinline__ float sig_ieee(float x) { return 1.f / (1.f + expf(-x)); }   // Sig::ieee
__device__ __forceinline__ float word_bf(uint32_t word, int h) {  // head h's bf16 from the 4-B word holding it
  const uint16_t u = (h & 1) ? uint16_t(word >> 16) : uint16_t(word & 0xffffu);
  return __bfloat162float(__ushort_as_bfloat16(u));
}
// Gate::lbsig in log2: lb · sigmoid(expA · (g + dtb)) · log2(e) (decay e^g = ex2 of it)
__device__ __forceinline__ float lbsig_g2(float g, float dtb, float expA, float lb) {
  return lb * sigm(expA * (g + dtb)) * kLog2e;
}
// Gate::softplus: exp(A · softplus(a + dtb)), softplus linear above 20
__device__ __forceinline__ float softplus_eg(float a, float dtb, float A) {
  const float xa = a + dtb;
  const float sp = xa <= 20.f ? logf(1.f + expf(xa)) : xa;
  return expf(A * sp);
}
// conv1d (4 taps) + silu, rounded to bf16. Conv::fma: fp32 fma chain in tap order; Conv::bfp: products rounded to bf16
__device__ __forceinline__ float silu_bf(float acc) { return bfr(acc / (1.f + __expf(-acc))); }
__device__ __forceinline__ float conv_silu_fma(float x0, float x1, float x2, float x3, const float4& w) {
  float acc = x0 * w.x;
  acc = fmaf(x1, w.y, acc);
  acc = fmaf(x2, w.z, acc);
  acc = fmaf(x3, w.w, acc);
  return silu_bf(acc);
}
__device__ __forceinline__ float conv_silu_bfp(float x0, float x1, float x2, float x3, const float4& w) {
  float acc = bfr(w.x * x0);
  acc += bfr(w.y * x1);
  acc += bfr(w.z * x2);
  acc += bfr(w.w * x3);
  return silu_bf(acc);
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);  // identical result in every lane
  return v;
}
__device__ __forceinline__ float row_sum8(float v) {  // over the 8 lanes of a row group, same result in each
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {  // async 16-B global → smem (L2 only)
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N = 0>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
// split cluster barrier (all threads, converged): arrive has release semantics unless relaxed; wait is acquire
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }

// More rows than a record holds: `say` threads print, every thread traps. Not inlined and noreturn, so the printf call
// stays out of the kernels' register allocation: nothing is live across the call.
[[noreturn]] static __device__ __noinline__ void rec_overflow(const char* fn, int seq, int rows, int cap, bool say) {
  if (say) printf("[delta] %s: sequence %d: %d rows > record capacity %d\n", fn, seq, rows, cap);
  __trap();
}

// ---- policy-derived shape and numerics ---------------------------------------------------------------------------
template <class P>
struct Shape {
  static constexpr int H = P::kH, HK = P::kHK, HPK = H / HK, KQ = HK * kD, QKV = 2 * KQ + H * kD;
  static constexpr int TC = P::kTC, GW = P::kGateCh ? kD : 1;  // e^g values a row of a v-head
  static_assert(H % HK == 0 && TC >= 1 && TC <= P::kRecRows, "policy shape");
  static_assert(P::kGateCh || P::kRecEg % 4 == 0, "a head gate's pending e^g is read as the 16-B chunk holding it");
  static_assert(cdiv(QKV, kThreads * 8) <= H * (kD / kCmRows), "commit: conv-shift blocks");
};

// The model's constants for one layer (device pointers): conv taps [QKV][4] (ConvW), the gate's per-head scale a [H]
// (Gate::softplus: A = −exp(A_log); Gate::lbsig: exp(A_log)), dt_bias [H] or [H][128] (kGateCh), norm weight [128].
template <class P>
struct Consts {
  const typename P::ConvW* conv_w = nullptr;
  const float* a = nullptr;
  const float* dt_bias = nullptr;
  const bf16* norm_w = nullptr;
};

template <class P>
__device__ __forceinline__ float sig(float x) {
  if constexpr (P::kSig == Sig::ieee) return sig_ieee(x);
  else return sigm(x);
}
template <class P>
__device__ __forceinline__ float decay(float x, float dtb, float a) {  // e^g from the raw gate input x
  if constexpr (P::kGate == Gate::softplus) return softplus_eg(x, dtb, a);
  else return ex2(lbsig_g2(x, dtb, a, P::kGateLB));
}

template <class P, bool SPEC, bool PEND>
struct __align__(16) DecSmem {
  using K = Shape<P>;
  static constexpr int TC = K::TC, GC = P::kGateCh ? TC : 1;
  alignas(16) bf16 xs[TC + 3][kCH];               // pre-conv x(t0−3 … t0+n−1) of the CTA's channels (q|k, own v)
  alignas(16) bf16 zs[TC][kR];                    // z of own v rows
  alignas(16) bf16 os[TC][kR];                    // bf16 o of own v rows
  alignas(16) bf16 gr[GC][P::kGateCh ? kD : 8];   // raw per-channel gate of the head
  alignas(16) float qs[TC][kD], ks[TC][kD];       // q̂·128^-½, k̂
  alignas(16) float egs[TC][K::GW];               // e^g
  alignas(16) float vs[TC][kR];                   // v (conv output) of own rows
  alignas(16) float dls[SPEC ? TC : 1][kR];       // δ of own rows (record; pending rows staged here first)
  alignas(16) float kp[PEND ? TC : 1][kD];        // pending rows: k̂ of the k-head
  alignas(16) float ep[PEND ? TC : 1][P::kGateCh ? kD : 4];  // pending e^g (a head gate: the 16-B chunk holding it)
  alignas(16) typename P::ConvW cws[kCH][4];      // conv taps
  alignas(16) float dtb[P::kGateCh ? kD : 4];     // per-channel dt_bias of the head
  alignas(16) bf16 nw[kR];                        // norm weight of own rows
  uint32_t bw[TC], aw[TC];                        // raw β words, raw per-head gate words
  float beta[TC], part[TC], rstd[TC];
};

template <class P, bool SPEC, bool PEND>
__global__ void __launch_bounds__(kThreads, P::kMinBlocks)
    dec_kernel(Consts<P> w, In in, bf16* __restrict__ core, bf16* __restrict__ o_tap, State* const* __restrict__ states,
               const int* __restrict__ seq_start, Rec* const* __restrict__ recs, Rec* const* __restrict__ pend,
               const int* __restrict__ npend, int pdl) {
  static_assert(SPEC || !PEND, "PEND needs SPEC");
  using K = Shape<P>;
  constexpr int TC = K::TC;
  extern __shared__ __align__(16) unsigned char delta_raw[];
  DecSmem<P, SPEC, PEND>& sm = *reinterpret_cast<DecSmem<P, SPEC, PEND>*>(delta_raw);
  namespace cg = cooperative_groups;
  cg::cluster_group cl = cg::this_cluster();
  const int cr = int(cl.block_rank()), hk = blockIdx.x / (K::HPK * kNC), hl = cr / kNC, v0 = (cr % kNC) * kR;
  const int h = hk * K::HPK + hl, b = blockIdx.y, tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  auto chan = [&](int c) {  // local conv channel → channel of the rank's q|k|v (8-aligned groups stay contiguous)
    return c < kD ? hk * kD + c : c < 2 * kD ? K::KQ + hk * kD + (c - kD) : 2 * K::KQ + h * kD + v0 + (c - 2 * kD);
  };
  // constants first (no step kernel writes them): requested before griddepcontrol.wait
  {
    constexpr int CPC = 16 / (4 * int(sizeof(typename P::ConvW))), NCW = kCH / CPC;  // channels a 16-B copy
    constexpr int ND = P::kGateCh ? kD / 4 : 0;
    for (int i = tid; i < NCW + ND + kR / 8; i += kThreads) {
      if (i < NCW) cp16(&sm.cws[i * CPC][0], w.conv_w + size_t(chan(i * CPC)) * 4);
      else if (i < NCW + ND) cp16(&sm.dtb[(i - NCW) * 4], w.dt_bias + h * kD + (i - NCW) * 4);
      else cp16(&sm.nw[(i - NCW - ND) * 8], w.norm_w + v0 + (i - NCW - ND) * 8);
    }
    cp_commit();
  }
  const float ga = __ldg(w.a + h), gdt = P::kGateCh ? 0.f : __ldg(w.dt_bias + h);
  if (P::kPdlAlways || pdl) {
    pdl_launch();
    pdl_wait();
  }
  const int row0 = seq_start[b], T = seq_start[b + 1] - row0;
  if (T <= 0) {  // uniform over the cluster: no barrier is reached
    cp_wait<0>();
    return;
  }
  if (SPEC && T > P::kRecRows) rec_overflow("verify", b, T, P::kRecRows, tid == 0 && cr == 0 && hk == 0);
  const State st = *states[b];
  Rec rc;
  if constexpr (SPEC) rc = *recs[b];
  int np = 0;  // PEND: pending rows of sequence b (≤ 0: none)
  Rec pr;
  if constexpr (PEND) {
    np = max(npend[b], 0);
    if (np > P::kRecRows) rec_overflow("commit", b, np, P::kRecRows, tid == 0 && cr == 0 && hk == 0);
    if (np) pr = *pend[b];
  }
  auto fetch = [&](int t0, int n) {
    constexpr int XC = kCH / 8, GC = P::kGateCh ? kD / 8 : 1, ZC = kR / 8, WC = P::kGateCh ? 1 : 2;
    const int nx = (n + 3) * XC, ng = P::kGateCh ? n * GC : 0, nz = n * ZC;
    for (int i = tid; i < nx + ng + nz + n * WC; i += kThreads) {
      if (i < nx) {
        const int r = i / XC, c = (i % XC) * 8, t = t0 - 3 + r;
        const bf16* x;
        if (t >= 0) {
          x = in.qkv + size_t(row0 + t) * in.ld_qkv;
        } else if constexpr (PEND) {  // committed conv state = (old conv ‖ pending x) rows np … np+2
          const int k = 3 + t + np;
          x = k < 3 ? st.conv + size_t(k) * K::QKV : pr.x + size_t(k - 3) * P::kRecX;
        } else {
          x = st.conv + size_t(3 + t) * K::QKV;
        }
        cp16(&sm.xs[r][c], x + chan(c));
      } else if (i < nx + ng) {
        const int j = i - nx, r = j / GC, c = (j % GC) * 8;
        cp16(&sm.gr[r][c], in.g + size_t(row0 + t0 + r) * in.ld_g + h * kD + c);
      } else if (i < nx + ng + nz) {
        const int j = i - nx - ng, r = j / ZC, c = (j % ZC) * 8;
        cp16(&sm.zs[r][c], in.z + size_t(row0 + t0 + r) * in.ld_z + h * kD + v0 + c);
      } else {
        const int j = i - nx - ng - nz, r = j % n;
        if (j < n) cp4(&sm.bw[r], in.beta + size_t(row0 + t0 + r) * in.ld_beta + (h & ~1));
        else cp4(&sm.aw[r], in.g + size_t(row0 + t0 + r) * in.ld_g + (h & ~1));
      }
    }
    cp_commit();
  };
  auto fetch_pend = [&](int t1, int n) {  // pending rows t1 … t1+n−1: δ of own rows, k̂ of the k-head, e^g of the head
    constexpr int DC = kR / 4, KC = kD / 4, EC = P::kGateCh ? kD / 4 : 1, PC = DC + KC + EC;
    for (int i = tid; i < n * PC; i += kThreads) {
      const int t = i / PC, c = i % PC;
      const size_t tt = size_t(t1 + t);
      if (c < DC) cp16(&sm.dls[t][c * 4], pr.dl + tt * P::kRecDl + h * kD + v0 + c * 4);
      else if (c < DC + KC) cp16(&sm.kp[t][(c - DC) * 4], pr.k + tt * P::kRecK + hk * kD + (c - DC) * 4);
      else if constexpr (P::kGateCh)
        cp16(&sm.ep[t][(c - DC - KC) * 4], pr.eg + tt * P::kRecEg + h * kD + (c - DC - KC) * 4);
      else cp16(&sm.ep[t][0], pr.eg + tt * P::kRecEg + (h & ~3));
    }
    cp_commit();
  };
  fetch(0, min(TC, T));
  if constexpr (PEND) {
    if (np) fetch_pend(0, min(TC, np));
  }
  cp_wait<0>();  // inputs land before the S stream starts (issued alongside, they would arrive only after it)
  __syncthreads();

  const int g = lane >> 3, p = lane & 7;
  float* Sg = st.S + (size_t(h) * kD + v0 + wp * kRW + g) * kD + p * 4;
  float4 S[kRM][4];
#pragma unroll
  for (int m = 0; m < kRM; m++)
#pragma unroll
    for (int j = 0; j < 4; j++) S[m][j] = __ldcs(reinterpret_cast<const float4*>(Sg + m * 512 + j * 32));

  for (int t0 = 0; t0 < T; t0 += TC) {
    const int n = min(TC, T - t0);
    if (t0) {
      fetch(t0, n);
      cp_wait<0>();
      __syncthreads();
    }
    for (int c = tid; c < kCH; c += kThreads) {  // conv1d + silu
      float4 wc;
      if constexpr (std::is_same_v<typename P::ConvW, float>) {
        wc = *reinterpret_cast<const float4*>(sm.cws[c]);
      } else {
        wc = make_float4(bf(sm.cws[c][0]), bf(sm.cws[c][1]), bf(sm.cws[c][2]), bf(sm.cws[c][3]));
      }
      float x0 = bf(sm.xs[0][c]), x1 = bf(sm.xs[1][c]), x2 = bf(sm.xs[2][c]);
      for (int i = 0; i < n; i++) {
        const float x3 = bf(sm.xs[3 + i][c]);
        float y;
        if constexpr (P::kConv == Conv::fma) y = conv_silu_fma(x0, x1, x2, x3, wc);
        else y = conv_silu_bfp(x0, x1, x2, x3, wc);
        if (c < kD) sm.qs[i][c] = y;
        else if (c < 2 * kD) sm.ks[i][c - kD] = y;
        else sm.vs[i][c - 2 * kD] = y;
        x0 = x1, x1 = x2, x2 = x3;
      }
    }
    if constexpr (P::kGateCh) {  // e^g per key channel
      for (int e = tid; e < n * kD; e += kThreads) {
        const int i = e / kD, c = e % kD;
        sm.egs[i][c] = decay<P>(bf(sm.gr[i][c]), sm.dtb[c], ga);
      }
    } else if (tid < n) {  // e^g of the v-head
      sm.egs[tid][0] = decay<P>(word_bf(sm.aw[tid], h), gdt, ga);
    }
    if (tid < n) sm.beta[tid] = sig<P>(word_bf(sm.bw[tid], h));
    __syncthreads();
    for (int i = wp; i < n; i += kWarps) {  // l2norm (eps inside the root), q·128^-½
      float4 q = reinterpret_cast<float4*>(sm.qs[i])[lane], k = reinterpret_cast<float4*>(sm.ks[i])[lane];
      if constexpr (P::kL2 == L2::div) {
        const float nq = sqrtf(warp_sum(dot4(q, q)) + P::kL2Eps), nk = sqrtf(warp_sum(dot4(k, k)) + P::kL2Eps);
        q.x = q.x / nq * kQScale, q.y = q.y / nq * kQScale, q.z = q.z / nq * kQScale, q.w = q.w / nq * kQScale;
        k.x /= nk, k.y /= nk, k.z /= nk, k.w /= nk;
      } else {
        const float rq = rsqrtf(warp_sum(dot4(q, q)) + P::kL2Eps), rk = rsqrtf(warp_sum(dot4(k, k)) + P::kL2Eps);
        q.x = q.x * rq * kQScale, q.y = q.y * rq * kQScale, q.z = q.z * rq * kQScale, q.w = q.w * rq * kQScale;
        k.x *= rk, k.y *= rk, k.z *= rk, k.w *= rk;
      }
      reinterpret_cast<float4*>(sm.qs[i])[lane] = q;
      reinterpret_cast<float4*>(sm.ks[i])[lane] = k;
    }
    __syncthreads();
    if constexpr (PEND) {
      if (t0 == 0 && np) {  // pending commit: commit_kernel's replay (S·e^g rounded, then the fma), S stored
        for (int t1 = 0; t1 < np; t1 += TC) {
          const int nn = min(TC, np - t1);
          if (t1) {
            __syncthreads();
            fetch_pend(t1, nn);
            cp_wait<0>();
            __syncthreads();
          }
          for (int t = 0; t < nn; t++) {
            float4 kk[4], ee[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
              kk[j] = reinterpret_cast<const float4*>(sm.kp[t])[p + 8 * j];
              if constexpr (P::kGateCh) {
                ee[j] = reinterpret_cast<const float4*>(sm.ep[t])[p + 8 * j];
              } else {
                const float e = sm.ep[t][h & 3];
                ee[j] = make_float4(e, e, e, e);
              }
            }
#pragma unroll
            for (int m = 0; m < kRM; m++) {
              const float dl = sm.dls[t][wp * kRW + g + 4 * m];
#pragma unroll
              for (int j = 0; j < 4; j++) {
                S[m][j].x = fmaf(dl, kk[j].x, __fmul_rn(S[m][j].x, ee[j].x));
                S[m][j].y = fmaf(dl, kk[j].y, __fmul_rn(S[m][j].y, ee[j].y));
                S[m][j].z = fmaf(dl, kk[j].z, __fmul_rn(S[m][j].z, ee[j].z));
                S[m][j].w = fmaf(dl, kk[j].w, __fmul_rn(S[m][j].w, ee[j].w));
              }
            }
          }
        }
#pragma unroll
        for (int m = 0; m < kRM; m++)
#pragma unroll
          for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * 512 + j * 32), S[m][j]);
        __syncwarp();  // the delta rule below rewrites dls rows of this warp (row group's lane 0)
      }
    }
    // delta rule: S ← S·e^g; δ = β(v − S k̂); S ← S + δ k̂ᵀ; o = S q̂
    for (int i = 0; i < n; i++) {
      float4 kk[4], qq[4], ee[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        kk[j] = reinterpret_cast<const float4*>(sm.ks[i])[p + 8 * j];
        qq[j] = reinterpret_cast<const float4*>(sm.qs[i])[p + 8 * j];
        if constexpr (P::kGateCh) {
          ee[j] = reinterpret_cast<const float4*>(sm.egs[i])[p + 8 * j];
        } else {
          const float e = sm.egs[i][0];
          ee[j] = make_float4(e, e, e, e);
        }
      }
      const float beta = sm.beta[i];
      float d[kRM];
#pragma unroll
      for (int m = 0; m < kRM; m++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          S[m][j].x = __fmul_rn(S[m][j].x, ee[j].x), S[m][j].y = __fmul_rn(S[m][j].y, ee[j].y);
          S[m][j].z = __fmul_rn(S[m][j].z, ee[j].z), S[m][j].w = __fmul_rn(S[m][j].w, ee[j].w);
        }
        d[m] = row_sum8((dot4(S[m][0], kk[0]) + dot4(S[m][1], kk[1])) + (dot4(S[m][2], kk[2]) + dot4(S[m][3], kk[3])));
      }
#pragma unroll
      for (int m = 0; m < kRM; m++) {
        const int r = wp * kRW + g + 4 * m;
        const float dl = (sm.vs[i][r] - d[m]) * beta;
        if (SPEC && p == 0) sm.dls[i][r] = dl;  // same value in the row's 8 lanes
#pragma unroll
        for (int j = 0; j < 4; j++) {
          S[m][j].x = fmaf(dl, kk[j].x, S[m][j].x), S[m][j].y = fmaf(dl, kk[j].y, S[m][j].y);
          S[m][j].z = fmaf(dl, kk[j].z, S[m][j].z), S[m][j].w = fmaf(dl, kk[j].w, S[m][j].w);
        }
        d[m] = row_sum8((dot4(S[m][0], qq[0]) + dot4(S[m][1], qq[1])) + (dot4(S[m][2], qq[2]) + dot4(S[m][3], qq[3])));
      }
      if (p == 0) {
#pragma unroll
        for (int m = 0; m < kRM; m++) sm.os[i][wp * kRW + g + 4 * m] = __float2bfloat16_rn(d[m]);
      }
    }
    __syncthreads();
    for (int i = wp; i < n; i += kWarps) {  // Σ bf16(o)² over this CTA's rows
      float s = 0.f;
      for (int r = lane; r < kR; r += 32) {
        const float o = bf(sm.os[i][r]);
        s = fmaf(o, o, s);
      }
      s = warp_sum(s);
      if (lane == 0) sm.part[i] = s;
    }
    // After this barrier the head's partial sums are visible and every CTA of the cluster holds the old conv state.
    // No global stores are in flight here (a release arrive would wait for them), so S is stored after it.
    cl_arrive(), cl_wait();
    if (tid < n) {
      float tot = 0.f;
#pragma unroll
      for (int j = 0; j < kNC; j++) tot += *cl.map_shared_rank(&sm.part[tid], hl * kNC + j);
      sm.rstd[tid] = rsqrtf(tot / 128.f + P::kNormEps);
    }
    cl_arrive_relaxed();  // done reading remote smem; matched by the wait at the end of the chunk
    __syncthreads();
    const bool last = t0 + n == T;
    if (!SPEC && last) {
#pragma unroll
      for (int m = 0; m < kRM; m++)
#pragma unroll
        for (int j = 0; j < 4; j++) __stcs(reinterpret_cast<float4*>(Sg + m * 512 + j * 32), S[m][j]);
    }
    for (int e = tid; e < n * kR; e += kThreads) {  // gated RMSNorm: ((o·rstd)·w)·sigmoid(z)
      const int i = e / kR, r = e % kR;
      const size_t at = size_t(row0 + t0 + i) * (K::H * kD) + h * kD + v0 + r;
      const float o = bf(sm.os[i][r]);
      core[at] = __float2bfloat16_rn(o * sm.rstd[i] * bf(sm.nw[r]) * sig<P>(bf(sm.zs[i][r])));
      if (o_tap) o_tap[at] = sm.os[i][r];
    }
    if (!SPEC && last) {  // new conv state = x(T−3 … T−1) = xs rows n … n+2 (q|k by cluster rank 0, v rows by owner)
      for (int i = tid; i < 3 * (kCH / 8); i += kThreads) {
        const int s = i / (kCH / 8), c = (i % (kCH / 8)) * 8;
        if (c >= 2 * kD || cr == 0)
          *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + chan(c)) =
              *reinterpret_cast<const uint4*>(&sm.xs[n + s][c]);
      }
    }
    if constexpr (PEND) {  // committed conv state = x(−3 … −1) = xs rows 0 … 2 of the first chunk, same owners
      if (t0 == 0 && np) {
        for (int i = tid; i < 3 * (kCH / 8); i += kThreads) {
          const int s = i / (kCH / 8), c = (i % (kCH / 8)) * 8;
          if (c >= 2 * kD || cr == 0)
            *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + chan(c)) =
                *reinterpret_cast<const uint4*>(&sm.xs[s][c]);
        }
      }
    }
    if constexpr (SPEC) {  // record rows t0 … t0+n−1: δ of own rows; e^g of the v-head (V-slice 0); k̂ of the k-head
      // and x of the q|k channels (cluster rank 0); x of own v rows — each value written by one CTA
      for (int e = tid; e < n * (kR / 4); e += kThreads) {
        const int i = e / (kR / 4), c = (e % (kR / 4)) * 4;
        *reinterpret_cast<float4*>(rc.dl + size_t(t0 + i) * P::kRecDl + h * kD + v0 + c) =
            *reinterpret_cast<const float4*>(&sm.dls[i][c]);
      }
      if (v0 == 0) {
        if constexpr (P::kGateCh) {
          for (int e = tid; e < n * (kD / 4); e += kThreads)
            reinterpret_cast<float4*>(rc.eg + size_t(t0 + e / (kD / 4)) * P::kRecEg + h * kD)[e % (kD / 4)] =
                reinterpret_cast<const float4*>(sm.egs[e / (kD / 4)])[e % (kD / 4)];
        } else if (tid < n) {
          rc.eg[size_t(t0 + tid) * P::kRecEg + h] = sm.egs[tid][0];
        }
      }
      if (cr == 0) {
        for (int e = tid; e < n * (kD / 4); e += kThreads)
          reinterpret_cast<float4*>(rc.k + size_t(t0 + e / (kD / 4)) * P::kRecK + hk * kD)[e % (kD / 4)] =
              reinterpret_cast<const float4*>(sm.ks[e / (kD / 4)])[e % (kD / 4)];
      }
      for (int e = tid; e < n * (kCH / 8); e += kThreads) {
        const int i = e / (kCH / 8), c = (e % (kCH / 8)) * 8;
        if (c >= 2 * kD || cr == 0)
          *reinterpret_cast<uint4*>(rc.x + size_t(t0 + i) * P::kRecX + chan(c)) =
              *reinterpret_cast<const uint4*>(&sm.xs[3 + i][c]);
      }
    }
    if (!last) __syncthreads();  // smem reads of this chunk done before the next chunk overwrites it
    cl_wait();  // peers are done with this CTA's part[] before reuse / exit
  }
}

// commit_kernel: grid (H × 2, L·B), pair p = blockIdx.y. Block x: v-head x/2, V-half x%2 = S rows [64, 128] fp32;
// thread (warp wp, lane) holds rows wp + 8j (j < 8) at float4 column `lane`, so every load / store covers a whole
// 512-B row. The block stages e^g, δ of its rows and k̂ of the k-head for the n rows, then replays row after row
// S ← fma(δ_t[r], k̂_t[c], S·e^g_t) — dec_kernel's two roundings in its order (__fmul_rn keeps the product a separate
// rounding). The first blocks also shift the conv state, one 16-B column chunk a thread (all three rows read before any
// is written: in place). n ≤ 0: the block exits without touching memory.
template <class P>
__global__ void __launch_bounds__(kThreads) commit_kernel(State* const* __restrict__ states,
                                                          Rec* const* __restrict__ recs, const int* __restrict__ nacc,
                                                          int B) {
  using K = Shape<P>;
  __shared__ __align__(16) float egs[P::kRecRows][K::GW], kss[P::kRecRows][kD], dls[P::kRecRows][kCmRows];
  const int pr = blockIdx.y, n = nacc[pr % B], tid = threadIdx.x, wp = tid >> 5, lane = tid & 31;
  if (n <= 0) return;
  if (n > P::kRecRows) rec_overflow("commit", pr, n, P::kRecRows, tid == 0 && blockIdx.x == 0 && pr < B);
  const State st = *states[pr];
  const Rec rc = *recs[pr];
  const int h = blockIdx.x >> 1, hk = h / K::HPK, r0 = (blockIdx.x & 1) * kCmRows;
  float* Sg = st.S + (size_t(h) * kD + r0 + wp) * kD + lane * 4;
  float4 S[kCmJ];
#pragma unroll
  for (int j = 0; j < kCmJ; j++) S[j] = __ldcs(reinterpret_cast<const float4*>(Sg + j * kWarps * kD));
  constexpr int DC = kCmRows / 4, EC = P::kGateCh ? kD / 4 : 0, RC = DC + kD / 4 + EC;  // float4 a row: δ | k̂ | e^g
  for (int e = tid; e < n * RC; e += kThreads) {
    const int t = e / RC, c = e % RC;
    if (c < DC) {
      reinterpret_cast<float4*>(dls[t])[c] =
          reinterpret_cast<const float4*>(rc.dl + size_t(t) * P::kRecDl + h * kD + r0)[c];
    } else if (c < DC + kD / 4) {
      reinterpret_cast<float4*>(kss[t])[c - DC] =
          reinterpret_cast<const float4*>(rc.k + size_t(t) * P::kRecK + hk * kD)[c - DC];
    } else {
      reinterpret_cast<float4*>(egs[t])[c - DC - kD / 4] =
          reinterpret_cast<const float4*>(rc.eg + size_t(t) * P::kRecEg + h * kD)[c - DC - kD / 4];
    }
  }
  if constexpr (!P::kGateCh) {
    if (tid < n) egs[tid][0] = rc.eg[size_t(tid) * P::kRecEg + h];
  }
  if (blockIdx.x < cdiv(K::QKV, kThreads * 8)) {
    const int c = (blockIdx.x * kThreads + tid) * 8;
    if (c < K::QKV) {
      uint4 x[3];
#pragma unroll
      for (int s = 0; s < 3; s++) {
        const bf16* src = s + n < 3 ? st.conv + size_t(s + n) * K::QKV : rc.x + size_t(s + n - 3) * P::kRecX;
        x[s] = *reinterpret_cast<const uint4*>(src + c);
      }
#pragma unroll
      for (int s = 0; s < 3; s++) *reinterpret_cast<uint4*>(st.conv + size_t(s) * K::QKV + c) = x[s];
    }
  }
  __syncthreads();
  for (int t = 0; t < n; t++) {
    const float4 k = reinterpret_cast<const float4*>(kss[t])[lane];
    float4 e;
    if constexpr (P::kGateCh) e = reinterpret_cast<const float4*>(egs[t])[lane];
    else e = make_float4(egs[t][0], egs[t][0], egs[t][0], egs[t][0]);
#pragma unroll
    for (int j = 0; j < kCmJ; j++) {
      const float dl = dls[t][wp + j * kWarps];
      S[j].x = fmaf(dl, k.x, __fmul_rn(S[j].x, e.x)), S[j].y = fmaf(dl, k.y, __fmul_rn(S[j].y, e.y));
      S[j].z = fmaf(dl, k.z, __fmul_rn(S[j].z, e.z)), S[j].w = fmaf(dl, k.w, __fmul_rn(S[j].w, e.w));
    }
  }
#pragma unroll
  for (int j = 0; j < kCmJ; j++) __stcs(reinterpret_cast<float4*>(Sg + j * kWarps * kD), S[j]);
}

// ---- launches (host) ---------------------------------------------------------------------------------------------
// One layer, B sequences (seq_start [B+1] device, states / recs / pend [B] device): plain (SPEC = PEND = false), verify
// (SPEC), verify with the pending rows applied first (SPEC + PEND). recs / pend / npend unused when their flag is off.
// pdl: launched as a programmatic dependent of the kernel before it (the model's rule, e.g. P380 dec_pdl).
template <class P, bool SPEC, bool PEND>
void launch_dec(const Consts<P>& w, const In& in, bf16* core, bf16* o_tap, State* const* states, Rec* const* recs,
                Rec* const* pend, const int* npend, const int* seq_start, int B, bool pdl, cudaStream_t s) {
  using K = Shape<P>;
  constexpr int smem = int(sizeof(DecSmem<P, SPEC, PEND>));
  if constexpr (smem > kSmemDefault) {  // > 48 KiB dynamic smem: opt in once per instance
    static const bool attr = [] {
      CUDA_CHECK(cudaFuncSetAttribute(dec_kernel<P, SPEC, PEND>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      return true;
    }();
    (void)attr;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(K::H * kNC, B);
  cfg.blockDim = dim3(kThreads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = K::HPK * kNC, at[0].val.clusterDim.y = 1, at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 2 : 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, dec_kernel<P, SPEC, PEND>, w, in, core, o_tap, states, seq_start, recs, pend,
                                npend, pdl ? 1 : 0));
}

// L layers × B sequences: pair p = l·B + b advances *states[p] by the first n[b] rows of *recs[p] (states, recs [L·B],
// n [B] device; n[b] ≤ 0: unchanged).
template <class P>
void launch_commit(State* const* states, Rec* const* recs, const int* n, int L, int B, cudaStream_t s) {
  if (L <= 0 || B <= 0) return;
  commit_kernel<P><<<dim3(P::kH * (kD / kCmRows), L * B), kThreads, 0, s>>>(states, recs, n, B);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace delta
}  // namespace PLUS_NS
