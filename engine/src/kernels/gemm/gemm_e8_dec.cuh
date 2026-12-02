// gemm_e8_dec.cuh — the e8b dec schedules (gemm.h kGemmFp8e8, ERNIE's): dec (P1000, M ≤ 32, gemm_model().e8_dec) and
// mid (P1012, 17 / 33 … 128 rows, e8_mid / e8_mid32), with P1002 (e8_fuse_act: a bf16 activation quantized in the CTA),
// P1003 (e8_pdl: programmatic launch), P1004 (e8_multi: up to 3 weights on one activation in one launch), P1005 (e8_ops:
// the fused ops of gemm_e8_ops.cuh), P1006 (e8_pf_next: L2 prefetch after the wait). The base kernel (gemm_e8.cuh
// k_f8 + k_reduce) runs where they are off. Included by gemm_e8.cuh.
//
// dec — bitwise contract: every output element is the base kernel's: the same weights layout and 16-row tiles, the same
// MMA instruction with the same operands (k32 blocks of one split chained in ascending order into one fp32 accumulator
// from 0), the same fixed K splits (L.split, chosen at upload), the same split sum v = p0 + p1 + … in order z = 0..S−1,
// the same bf16 / fp32 output rounding. Fused activation quantization is the e8b act quant's arithmetic (amax of the
// 128-group, act_scale_e8, quant_e4m3), so the operands are the same bytes. Only scheduling differs:
//   · weights stream straight to registers, D k32 blocks (D × 512 B per warp) in flight from the first instruction
//     (they do not depend on the previous kernel), L1 bypassed; each warp owns one 16-row weight tile;
//   · the activation (MT tokens × the CTA's k range) and all its scales are staged in shared memory once, the weight
//     tiles' block scales too — no barrier inside the k loop;
//   · split > 1: the S split CTAs of a 64-row block form a thread-block cluster and the partial tiles are summed in
//     rank order through distributed shared memory — no workspace, no k_reduce launch (measured: as fast as or faster
//     than one warp running all S chains of its tile, which leaves too few warps streaming on the small shapes);
//   · P1003: launched as a programmatic dependent — the weight stream starts under the previous kernel's tail;
//   · P1004: several weights in one grid (cluster units per weight, see Part) — the second weight's stream starts with
//     the first's instead of after a launch gap;
//   · P1006: after griddepcontrol.wait, each warp's next weight blocks are prefetched into L2 (bulk), so the activation
//     prologue does not leave DRAM idle;
//   · P1005 (FUSE only): the activation is computed in the prologue from the previous kernel's output (GemmPro: the
//     model's RMSNorm / x ⊙ e / the model's gated activation, each with its separate kernel's arithmetic and bf16
//     rounding, then the act quant's), the bf16 output gets an epilogue (Part::epi: σ / + e / MXFP8 copy), and one extra
//     cluster unit may run the side op (GemmAux) — each saves a launch and a round trip; every value is the separate
//     kernels' (the hooks reproduce the model's kernels exactly).
#pragma once

namespace PLUS_NS {
namespace ge8 {
using namespace gk;

namespace dec {
namespace cg = cooperative_groups;

constexpr int kMaxSmem = 99 * 1024 - 1024;  // dynamic opt-in; the rest of the 99 KB for static shared (P1005 rs_s)

constexpr int kParts = kGemmMaxParts;  // P1004: up to 3 weights on one activation per launch

// one weight of a launch: its 64-row blocks are grouped in cluster units of smax / split blocks (smax = the launch's
// largest split = cluster size); a unit's CTAs: rank z → block z / split of the unit, K split z % split
struct Part {
  const uint4* w;
  const uint8_t* ws;
  void* y;
  int n, ldy, split, rows_per_group;
  int blocks;  // npad / 64
  int ubeg;    // first cluster unit (blockIdx.y) of this weight
  int epi;     // P1005: kEpi* on the bf16 output
  const bf16* e;
  int lde;
  uint8_t* q;   // kEpiQ32: e4m3 [M][ldy], scales [M][ldy / 32]
  uint8_t* qs;
};

struct Args {
  Part p[kParts];
  int np, k, smax;
  const uint8_t* xq;
  const uint8_t* xs;
  int ld;
  long gx, gs;
  const bf16* x;  // P1002: bf16 activation (quantized here) instead of xq / xs; row stride ldx
  int ldx;
  int M;
  const bf16* pw;  // P1005 prologue operand (XAct::pw, pld)
  int pld;
  int units;  // GEMM units (blockIdx.y < units); blockIdx.y == units: the Aux unit
  GemmAux aux;  // P1005: the side op (the model's) by the unit after the GEMM units (x == nullptr: none)
  int pfn;    // P1006: k32 blocks per warp prefetched into L2 after griddepcontrol.wait (0: off)
};

constexpr int kD = 8;  // k32 weight blocks in flight per warp (16: measured no faster)
int g_pfn = kD;        // P1006: blocks prefetched after the wait (tests: gemm_test_e8)

// bf16 output element (m, r) of part P with its epilogue (P1005)
template <bool F32>
__device__ __forceinline__ void put_out(const Part& P, int m, int r, float v) {
  if (F32) {
    reinterpret_cast<float*>(P.y)[(size_t)m * P.ldy + r] = v;
    return;
  }
  bf16 h = __float2bfloat16_rn(v);
  if (P.epi == kEpiSigmoid) h = ops::sigmoid_bf16(h);
  else if (P.epi == kEpiAdd) h = __float2bfloat16_rn(__bfloat162float(h) + __bfloat162float(P.e[(size_t)m * P.lde + r]));
  reinterpret_cast<bf16*>(P.y)[(size_t)m * P.ldy + r] = h;
}

// shared memory: staged activation [MT][klen + 16] + scales [MT][klen/128] + weight scales [4][klen/128]; split > 1
// reuses it for the partial tile [MT][68] fp32
__host__ __device__ constexpr int smem_bytes(int MT, int klen) {
  const int stage = MT * (klen + 16) + MT * (klen / 128) + 4 * (klen / 128);
  const int part = MT * 68 * 4;
  return ((stage > part ? stage : part) + 15) / 16 * 16;
}

// MT tokens per CTA (n8 tiles: MT / 8); FUSE: quantize a.x (group 128) here, PRO: computed by GemmPro op PRO first
template <int MT, bool F32, bool FUSE, int PRO>
__global__ void __launch_bounds__(128) k_dec(Args a) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int NT = MT / 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int u = blockIdx.y;
  if (u >= a.units) {  // P1005 Aux unit: no cluster barriers here (none of its CTAs takes part in one)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
    if (blockIdx.z) return;
    GemmHooks::aux_rows(a.aux, a.M, blockIdx.x * 4 + warp, gridDim.x * 4, lane);
    return;
  }
  Part P = a.p[0];
#pragma unroll
  for (int i = 1; i < kParts; i++)
    if (i < a.np && u >= a.p[i].ubeg) P = a.p[i];
  const int S = P.split, z = blockIdx.x, zl = z % S, b = z / S;  // K split, block of the unit
  const int blk = (u - P.ubeg) * (a.smax / S) + b;                // this CTA's 64-row block
  if (blk >= P.blocks) {  // past the weight's last block: idle, but in its cluster's barriers
    if (S > 1) cg::this_cluster().sync(), cg::this_cluster().sync();
    return;
  }
  const int T = blk * 4 + warp;             // this warp's 16-row weight tile
  const int r0 = blk * 64;
  const int t0 = blockIdx.z * MT;
  const int klen = a.k / S, kbeg = zl * klen;  // this CTA's k range
  const int nkb = klen >> 5, kgl = klen >> 7;
  const int KB = a.k >> 5, KG = a.k >> 7;
  const int RB = klen + 16;                 // staged row bytes (conflict-free fragment reads)
  uint8_t* sx = smem;                       // [MT][RB]
  uint8_t* ssx = smem + MT * RB;            // [MT][kgl] activation scales
  uint8_t* ssw = ssx + MT * kgl;            // [4][kgl] weight block scales

  // 1. the weight stream starts before anything else
  const uint4* wt = P.w + ((size_t)T * KB + (kbeg >> 5)) * 32 + lane;
  uint4 wr[kD];
#pragma unroll
  for (int i = 0; i < kD; i++) wr[i] = ldg_stream(wt + i * 32);

  // 2. block scales of the 4 tiles; then (P1003) wait for the previous kernel, let the next one start; then the
  //    activation and its scales (both griddepcontrol instructions are no-ops without programmatic launch)
  for (int c = threadIdx.x; c < 4 * kgl; c += 128)
    ssw[c] = P.ws[(size_t)(blk * 4 + c / kgl) * KG + (kbeg >> 7) + c % kgl];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  // P1006: the first kD blocks have often landed already (requested under the previous kernel); while the
  // activation is staged / computed below, the next a.pfn blocks of this warp go to L2, so DRAM keeps streaming
  if (a.pfn && lane == 0 && nkb > kD) {
    const uint32_t bytes = uint32_t(min(nkb - kD, a.pfn)) * 512u;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(wt - lane + (size_t)kD * 32), "r"(bytes) : "memory");
  }
  const int grp = r0 / P.rows_per_group;
  if constexpr (FUSE) {
    // one thread per 8 consecutive elements, 16 threads per 128-group (the act quant's arithmetic); valid rows only
    // (4 loads in flight per thread), rows past M zero
    const int per = klen >> 3;  // multiple of 32: a warp never straddles rows, 16 lanes = one group
    const int mv = min(MT, a.M - t0), tot = mv * per;
    [[maybe_unused]] __shared__ float rs_s[MT], red_s[8 * 8];  // P1005 kProNorm: each row's rs
    if constexpr (PRO == kProNorm) {
      static_assert(MT <= 8, "rms_rows: 8 rows");
      GemmHooks::rows_rs(a.x + (size_t)t0 * a.ldx, a.ldx, a.k, mv, red_s, rs_s);
    }
    for (int c0 = threadIdx.x; c0 < tot; c0 += 4 * 128) {
      uint4 u[4];
      [[maybe_unused]] uint4 u2[4];  // P1005: the second operand (norm weight / gate / up half)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int c = c0 + j * 128, row = c / per, col = (c - row * per) * 8;
        const bool in = c < tot;
        const bf16* xp = a.x + (size_t)(t0 + row) * a.ldx + kbeg + col;
        u[j] = in ? *reinterpret_cast<const uint4*>(xp) : make_uint4(0, 0, 0, 0);
        if constexpr (PRO == kProNorm)
          u2[j] = in ? *reinterpret_cast<const uint4*>(a.pw + kbeg + col) : make_uint4(0, 0, 0, 0);
        else if constexpr (PRO == kProMul)
          u2[j] = in ? *reinterpret_cast<const uint4*>(a.pw + (size_t)(t0 + row) * a.pld + kbeg + col)
                     : make_uint4(0, 0, 0, 0);
        else if constexpr (PRO == kProAct)
          u2[j] = in ? *reinterpret_cast<const uint4*>(xp + a.k) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int c = c0 + j * 128;
        if (c >= tot) break;  // warp-uniform (tot is a multiple of 32)
        const int row = c / per, col = (c - row * per) * 8;
        float v[8] = {bf16_lo(u[j].x), bf16_hi(u[j].x), bf16_lo(u[j].y), bf16_hi(u[j].y),
                      bf16_lo(u[j].z), bf16_hi(u[j].z), bf16_lo(u[j].w), bf16_hi(u[j].w)};
        if constexpr (PRO != kProNone) {
          const float w[8] = {bf16_lo(u2[j].x), bf16_hi(u2[j].x), bf16_lo(u2[j].y), bf16_hi(u2[j].y),
                              bf16_lo(u2[j].z), bf16_hi(u2[j].z), bf16_lo(u2[j].w), bf16_hi(u2[j].w)};
          [[maybe_unused]] const float rs = PRO == kProNorm ? rs_s[row] : 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            if constexpr (PRO == kProNorm) v[i] = bf16r(GemmHooks::norm(v[i], rs, w[i]));  // the model's RMSNorm
            else if constexpr (PRO == kProMul) v[i] = bf16r(v[i] * w[i]);                      // a · b
            else v[i] = bf16r(GemmHooks::act(v[i], w[i]));                // the gated activation
          }
        }
        float m = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const uint32_t e = act_scale_e8(m, 1e-10f);
        uint32_t q0 = 0, q1 = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) q0 |= quant_e4m3(v[i], e) << (8 * i), q1 |= quant_e4m3(v[4 + i], e) << (8 * i);
        *reinterpret_cast<uint2*>(sx + row * RB + col) = make_uint2(q0, q1);
        if ((col & 127) == 0) ssx[row * kgl + (col >> 7)] = uint8_t(e);
      }
    }
    for (int c = mv * (RB >> 4) + threadIdx.x; c < MT * (RB >> 4); c += 128)
      reinterpret_cast<uint4*>(sx)[c] = make_uint4(0, 0, 0, 0);
    for (int c = mv * kgl + threadIdx.x; c < MT * kgl; c += 128) ssx[c] = 0;
  } else {
    const uint8_t* xq = a.xq + grp * a.gx;
    const uint8_t* xs = a.xs + grp * a.gs;
    const int per = klen >> 4;
    for (int c = threadIdx.x; c < MT * per; c += 128) {
      const int row = c / per, ch = c - row * per, tok = t0 + row;
      const bool ok = tok < a.M;
      cp16(sx + row * RB + ch * 16, xq + (size_t)(ok ? tok : 0) * a.ld + kbeg + ch * 16, ok);
    }
    cp_commit();
    const int sld = a.ld >> 7;
    for (int c = threadIdx.x; c < MT * kgl; c += 128) {
      const int row = c / kgl, j = c - row * kgl, tok = t0 + row;
      ssx[c] = tok < a.M ? xs[(size_t)tok * sld + (kbeg >> 7) + j] : 0;
    }
    cp_wait<0>();
  }
  __syncthreads();

  // 3. the chain: k32 blocks of this split in ascending order, kD weight blocks in flight
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  const uint8_t* bx = sx + g * RB + 4 * t;
  const uint8_t* bs = ssx + g * kgl;
  const uint8_t* ws = ssw + warp * kgl;
  for (int kb0 = 0; kb0 < nkb; kb0 += kD) {
#pragma unroll
    for (int i = 0; i < kD; i++) {
      const int kb = kb0 + i;
      const uint4 wa = wr[i];
      if (kb + kD < nkb) wr[i] = ldg_stream(wt + (size_t)(kb + kD) * 32);
      const uint32_t sfa = ws[kb >> 2];
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const uint8_t* p = bx + nt * 8 * RB + kb * 32;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(p + 16);
        const uint32_t sfb = bs[nt * 8 * kgl + (kb >> 2)];
        mma_mx(acc[nt], wa.x, wa.y, wa.z, wa.w, b0, b1, sfa, sfb);
      }
    }
  }

  // 4. epilogue: D[row g / g+8][token 2t / 2t+1]
  if (S == 1) {
    const int ra = 16 * T + g, rb = ra + 8;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int tk = t0 + nt * 8 + 2 * t;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = i < 2 ? ra : rb, m = tk + (i & 1);
        if (r >= P.n || m >= a.M) continue;
        put_out<F32>(P, m, r, acc[nt][i]);
      }
    }
    return;
  }
  // cluster: partial tile Pt[token][row of the 64] in shared memory, summed over the block's ranks in split order
  __syncthreads();  // Pt aliases the staged activations
  float* Pt = reinterpret_cast<float*>(smem);
  {
    const int ra = warp * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int m = nt * 8 + 2 * t;
      Pt[m * 68 + ra] = acc[nt][0];
      Pt[(m + 1) * 68 + ra] = acc[nt][1];
      Pt[m * 68 + ra + 8] = acc[nt][2];
      Pt[(m + 1) * 68 + ra + 8] = acc[nt][3];
    }
  }
  cg::cluster_group cl = cg::this_cluster();
  cl.sync();
  const int mv = min(MT, a.M - t0), r0k = b * S;  // the block's ranks: r0k … r0k + S − 1
  for (int e = zl * 128 + threadIdx.x; e < mv * 64; e += S * 128) {  // a warp: 32 consecutive rows of one token
    const int m = e >> 6, rr = e & 63, r = r0 + rr;
    if (P.epi != kEpiQ32 && r >= P.n) continue;  // (kEpiQ32: n % 64 == 0, checked on the host)
    const int o = m * 68 + rr;
    float v = cl.map_shared_rank(Pt, r0k)[o];
    for (int s = 1; s < S; s++) v += cl.map_shared_rank(Pt, r0k + s)[o];
    put_out<F32>(P, t0 + m, r, v);
    if (!F32 && P.epi == kEpiQ32) {  // the UE8M0 quantization (G 32) of the bf16 output: amax over the warp's 32 rows
      const float h = bf16r(v);
      const uint32_t ex = act_scale_e8(warp_max(fabsf(h)), 1e-10f);
      P.q[(size_t)(t0 + m) * P.ldy + r] = uint8_t(quant_e4m3(h, ex));
      if (lane == 0) P.qs[(size_t)(t0 + m) * (P.ldy / 32) + r / 32] = uint8_t(ex);
    }
  }
  cl.sync();  // keep every rank's shared memory alive until all have read it
}

template <int MT, bool F32, bool FUSE, int PRO>
void launch(const Args& a, int units, int smem, cudaStream_t s, bool pdl) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_dec<MT, F32, FUSE, PRO>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.smax, units + (a.aux.x ? 1 : 0), cdiv(a.M, MT));
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (a.smax > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = a.smax, at[na].val.clusterDim.y = 1, at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {  // P1003: may start while the previous kernel runs (waits in the kernel)
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_dec<MT, F32, FUSE, PRO>, a));
}

inline int mt_for(int M) { return M <= 8 ? 8 : M <= 16 ? 16 : 32; }

// can this path run (L, M)? cluster ≤ 8 ranks; the staged chunk (MT tokens × K/S) within 33 KB (≥ 3 CTAs per SM) —
// beyond it (M > 8 with K/S ≥ 2048) the base kernel is as fast or faster (measured: fewer CTAs per SM, or more token
// tiles each re-reading the weights from DRAM)
inline bool ok(const GemmLin& L, int M) {
  if (M > 32 || L.split > 8) return false;
  return smem_bytes(mt_for(M), L.k / L.split) <= 33 * 1024;
}
// P1002: fused quantization only at M ≤ 8, ungrouped
inline bool fuse_ok(const GemmLin& L, int M) { return M <= 8 && L.groups == 1 && ok(L, M); }

// one launch for weights Ls[0..n) on the same activation (n ≤ kParts, same k; every split divides the largest);
// outs (P1005, may be null): each weight's epilogue; aux (P1005, may be null): the side RMSNorm
template <bool F32>
void forward_parts(const GemmLin* const* Ls, void* const* ys, const int* ldys, int n, const XAct& x, int M,
                   cudaStream_t s, long gx, long gs, const GemmModel& md, const GemmOut* outs = nullptr,
                   const GemmAux* aux = nullptr) {
  Args a{};
  a.np = n, a.k = Ls[0]->k, a.xq = x.q, a.xs = x.s, a.ld = x.ld, a.gx = gx, a.gs = gs, a.x = x.x, a.ldx = x.ldx;
  a.M = M, a.smax = 1, a.pw = x.pw, a.pld = x.pld;
  for (int i = 0; i < n; i++) a.smax = std::max(a.smax, Ls[i]->split);
  const int MT = x.x ? 8 : mt_for(M);
  int units = 0, smem = 0;
  for (int i = 0; i < n; i++) {
    const GemmLin& L = *Ls[i];
    Part& p = a.p[i];
    p.w = reinterpret_cast<const uint4*>(L.w), p.ws = L.s, p.y = ys[i], p.ldy = ldys[i];
    p.n = L.n, p.split = L.split, p.rows_per_group = L.n / L.groups, p.blocks = L.npad / 64, p.ubeg = units;
    if (outs)
      p.epi = outs[i].epi, p.e = outs[i].e, p.lde = outs[i].lde, p.q = outs[i].q,
      p.qs = static_cast<uint8_t*>(outs[i].qs);
    units += cdiv(p.blocks, a.smax / L.split);
    smem = std::max(smem, smem_bytes(MT, L.k / L.split));
  }
  a.units = units;
  if (aux) a.aux = *aux;
  a.pfn = md.e8_pf_next ? g_pfn : 0;
  const bool pdl = md.e8_pdl;
  if (x.x) {
    switch (x.pro) {
      case kProNorm: return launch<8, F32, true, kProNorm>(a, units, smem, s, pdl);
      case kProMul: return launch<8, F32, true, kProMul>(a, units, smem, s, pdl);
      case kProAct: return launch<8, F32, true, kProAct>(a, units, smem, s, pdl);
      default: return launch<8, F32, true, kProNone>(a, units, smem, s, pdl);
    }
  }
  switch (MT) {
    case 8: return launch<8, F32, false, kProNone>(a, units, smem, s, pdl);
    case 16: return launch<16, F32, false, kProNone>(a, units, smem, s, pdl);
    default: return launch<32, F32, false, kProNone>(a, units, smem, s, pdl);
  }
}

template <bool F32>
void forward(const GemmLin& L, const XAct& x, int M, void* y, int ldy, cudaStream_t s, long gx, long gs,
             const GemmModel& md, const GemmOut* out = nullptr) {
  const GemmLin* Ls[1] = {&L};
  void* ys[1] = {y};
  const int ldys[1] = {ldy};
  forward_parts<F32>(Ls, ys, ldys, 1, x, M, s, gx, gs, md, out);
}

// P1004: may these weights run as one launch? (each would take this path alone; same k; splits divide the largest)
inline bool multi_ok(const GemmLin* const* Ls, int n, const XAct& x, int M) {
  if (n < 2 || n > kParts) return false;
  int smax = 1;
  for (int i = 0; i < n; i++) {
    const GemmLin& L = *Ls[i];
    if (L.k != Ls[0]->k || L.groups != 1 || !(x.x ? fuse_ok(L, M) : ok(L, M))) return false;
    smax = std::max(smax, L.split);
  }
  for (int i = 0; i < n; i++)
    if (smax % Ls[i]->split) return false;
  return true;
}

}  // namespace dec

// mid — P1012 (e8_mid): dec's kernel for 33 … 128 rows (verify steps of 4 / 8 / 16
// sequences: 32 / 64 / 128 rows, their drafts 28 / 56 / 112), selected by e8_mid and gemm_e8.cuh mid_takes (the measured rule). Below it P1000 (M ≤ 32),
// today at these rows the base kernel (k_f8<64 / 128> + k_reduce) or P1001's prefill tiles.
// (dec's Args / Part / put_out / kD / g_pfn.)
//
// Bitwise contract — every output element is P1000's (= the base kernel's): the same packed weights and 16-row tiles,
// the same MMA instruction with the same operands (weight tile = A, 8 tokens = B, the tile's 128-block scale and the
// token's group scale as UE8M0), the k32 blocks of one K split chained in ascending order into one fp32 accumulator
// from 0, the fixed splits of the upload (L.split), the split sum v = p0 + p1 + … in rank order z = 0..S−1 through
// distributed shared memory (P1000's cluster loop, unchanged), the same bf16 / fp32 output rounding and P1005 epilogues
// (put_out: σ / + e; kEpiQ32 in the cluster loop). A row's result does not depend on M or on the other rows. Only the
// schedule differs from P1000:
//   · token tiles of MT = 32 / 64 (/ 128) rows, H = ⌈M / MT⌉ CTAs a 64-row weight block, adjacent in blockIdx.y: each
//     weight fragment streamed to registers (P1000's kD = 8 k32 blocks in flight a warp, L1 bypassed) feeds MT / 8
//     MMAs, and the block's other tiles read it from L2, so the weights come from DRAM about once a call (mt_for);
//   · the activation does not fit in shared memory whole (P1000 stages MT × K/S bytes): it comes through a 2-stage
//     cp.async ring of 128 k a stage (one scale group: the stage's scales are read once into registers); the
//     activation and weight scales of the CTA's k range are staged once at the start (as P1000);
//   · P1003 programmatic launch, P1004 several weights in one grid (P1000's cluster units), P1006 L2 prefetch after
//     griddepcontrol.wait — as P1000. No P1002 fused quantization and no P1005 Aux unit (M > 8: ops::prep first).

namespace mid {
namespace cg = cooperative_groups;
using dec::Args;
using dec::kD;
using dec::Part;

constexpr int kKS = 128;         // k bytes per ring stage: 4 k32 blocks, one 128-group scale
constexpr int kNS = 2;           // ring stages
constexpr int kRB = kKS + 16;    // staged row bytes: fragment reads conflict-free (bank 4g + t)
constexpr int kMaxKgl = 32;      // k range of a CTA ≤ 4096 (scales staged once: MT × kgl bytes)
constexpr int kMinM = 33, kMaxM = 128;

// shared memory: ring [kNS][MT][kRB] (the cluster's partial tile [MT][68] fp32 aliases it) | activation scales
// [MT][kgl] | weight block scales [4][kgl]
__host__ __device__ constexpr int ring_bytes(int MT) {
  const int ring = kNS * MT * kRB, part = MT * 68 * 4;
  return ((ring > part ? ring : part) + 15) / 16 * 16;
}
__host__ __device__ constexpr int smem_bytes(int MT, int kgl) { return ring_bytes(MT) + (MT + 4) * kgl; }

template <int MT, bool F32>
__global__ void __launch_bounds__(128) k_mid(Args a) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int NT = MT / 8;
  static_assert(kD == 8 && kKS == 128, "the register ring covers two stages");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int H = gridDim.y / a.units, u = blockIdx.y / H;  // H token tiles of a weight block: adjacent y (L2 reuse)
  const int t0 = (blockIdx.y - u * H) * MT, Mv = min(MT, a.M - t0);  // this CTA's token rows t0 … t0 + Mv − 1
  Part P = a.p[0];
#pragma unroll
  for (int i = 1; i < dec::kParts; i++)
    if (i < a.np && u >= a.p[i].ubeg) P = a.p[i];
  const int S = P.split, z = blockIdx.x, zl = z % S, b = z / S;  // K split, block of the unit (P1000's units)
  const int blk = (u - P.ubeg) * (a.smax / S) + b;                // this CTA's 64-row block
  if (blk >= P.blocks) {  // past the weight's last block: idle, but in its cluster's barriers
    if (S > 1) cg::this_cluster().sync(), cg::this_cluster().sync();
    return;
  }
  const int T = blk * 4 + warp;  // this warp's 16-row weight tile
  const int r0 = blk * 64;
  const int klen = a.k / S, kbeg = zl * klen;  // this CTA's k range
  const int nkb = klen >> 5, kgl = klen >> 7;  // k32 blocks, 128-groups = ring stages (even: klen % 256 == 0)
  const int KB = a.k >> 5, KG = a.k >> 7;
  uint8_t* ssx = smem + ring_bytes(MT);  // [MT][kgl] activation scales
  uint8_t* ssw = ssx + MT * kgl;         // [4][kgl] weight block scales

  // 1. the weight stream starts before anything else (P1000)
  const uint4* wt = P.w + ((size_t)T * KB + (kbeg >> 5)) * 32 + lane;
  uint4 wr[kD];
#pragma unroll
  for (int i = 0; i < kD; i++) wr[i] = ldg_stream(wt + i * 32);

  // 2. block scales of the 4 tiles; wait for the previous kernel (P1003), let the next one start; P1006 prefetch; the
  //    first ring stage and all activation scales of the k range (rows past M: zeros)
  for (int c = threadIdx.x; c < 4 * kgl; c += 128)
    ssw[c] = P.ws[(size_t)(blk * 4 + c / kgl) * KG + (kbeg >> 7) + c % kgl];
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  if (a.pfn && lane == 0 && nkb > kD) {
    const uint32_t bytes = uint32_t(min(nkb - kD, a.pfn)) * 512u;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(wt - lane + (size_t)kD * 32), "r"(bytes) : "memory");
  }
  const int grp = r0 / P.rows_per_group;
  const uint8_t* xq = a.xq + grp * a.gx + (size_t)t0 * a.ld + kbeg;
  const uint8_t* xs = a.xs + grp * a.gs + (size_t)t0 * (a.ld >> 7);
  auto load = [&](int st) {  // ring stage st: MT rows × 128 k bytes → buffer st % 2
    uint8_t* dst = smem + (st & 1) * (MT * kRB);
    for (int c = threadIdx.x; c < MT * (kKS / 16); c += 128) {
      const int row = c >> 3, ch = c & 7;
      const bool ok = row < Mv;
      cp16(dst + row * kRB + ch * 16, xq + (size_t)(ok ? row : 0) * a.ld + st * kKS + ch * 16, ok);
    }
    cp_commit();
  };
  load(0);
  {
    const int sld = a.ld >> 7;
    for (int c = threadIdx.x; c < MT * kgl; c += 128) {
      const int row = c / kgl, j = c - row * kgl;
      ssx[c] = row < Mv ? xs[(size_t)row * sld + (kbeg >> 7) + j] : 0;
    }
  }

  // 3. the chain: k32 blocks of this split in ascending order, kD weight blocks in flight (two ring stages)
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  const uint8_t* bs = ssx + g * kgl;      // token g's scales (+ nt · 8 · kgl)
  const uint8_t* wsc = ssw + warp * kgl;  // this tile's block scales
  for (int st0 = 0; st0 < kgl; st0 += 2) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int st = st0 + h;
      cp_wait<0>();
      __syncthreads();  // stage st landed (and the scales, first time); the other buffer's readers are done
      if (st + 1 < kgl) load(st + 1);
      const uint8_t* bx = smem + (st & 1) * (MT * kRB) + g * kRB + 4 * t;
      const uint32_t sfa = wsc[st];
      uint32_t sfb[NT];
#pragma unroll
      for (int nt = 0; nt < NT; nt++) sfb[nt] = bs[nt * 8 * kgl + st];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int kb = st * 4 + i;  // k32 block of the split; it sits in wr[(kb) % kD] = wr[h · 4 + i]
        const uint4 wa = wr[h * 4 + i];
        if (kb + kD < nkb) wr[h * 4 + i] = ldg_stream(wt + (size_t)(kb + kD) * 32);
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          const uint8_t* p = bx + nt * 8 * kRB + i * 32;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(p + 16);
          mma_mx(acc[nt], wa.x, wa.y, wa.z, wa.w, b0, b1, sfa, sfb[nt]);
        }
      }
    }
  }

  // 4. epilogue (P1000's with t0 = 0): D[row g / g+8][token 2t / 2t+1]
  if (S == 1) {
    const int ra = 16 * T + g, rb = ra + 8;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int tk = nt * 8 + 2 * t;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int r = i < 2 ? ra : rb, m = tk + (i & 1);
        if (r >= P.n || m >= Mv) continue;
        dec::put_out<F32>(P, t0 + m, r, acc[nt][i]);
      }
    }
    return;
  }
  // cluster: partial tile Pt[token][row of the 64] in shared memory, summed over the block's ranks in split order
  __syncthreads();  // Pt aliases the ring
  float* Pt = reinterpret_cast<float*>(smem);
  {
    const int ra = warp * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int m = nt * 8 + 2 * t;
      Pt[m * 68 + ra] = acc[nt][0];
      Pt[(m + 1) * 68 + ra] = acc[nt][1];
      Pt[m * 68 + ra + 8] = acc[nt][2];
      Pt[(m + 1) * 68 + ra + 8] = acc[nt][3];
    }
  }
  cg::cluster_group cl = cg::this_cluster();
  cl.sync();
  const int mv = Mv, r0k = b * S;  // the block's ranks: r0k … r0k + S − 1
  for (int e = zl * 128 + threadIdx.x; e < mv * 64; e += S * 128) {  // a warp: 32 consecutive rows of one token
    const int m = t0 + (e >> 6), rr = e & 63, r = r0 + rr;
    if (P.epi != kEpiQ32 && r >= P.n) continue;  // (kEpiQ32: n % 64 == 0, checked on the host)
    const int o = (e >> 6) * 68 + rr;
    float v = cl.map_shared_rank(Pt, r0k)[o];
    for (int s = 1; s < S; s++) v += cl.map_shared_rank(Pt, r0k + s)[o];
    dec::put_out<F32>(P, m, r, v);
    if (!F32 && P.epi == kEpiQ32) {  // the UE8M0 quantization (G 32) of the bf16 output: amax over the warp's 32 rows
      const float hv = bf16r(v);
      const uint32_t ex = act_scale_e8(warp_max(fabsf(hv)), 1e-10f);
      P.q[(size_t)m * P.ldy + r] = uint8_t(quant_e4m3(hv, ex));
      if (lane == 0) P.qs[(size_t)m * (P.ldy / 32) + r / 32] = uint8_t(ex);
    }
  }
  cl.sync();  // keep every rank's shared memory alive until all have read it
}

template <int MT, bool F32>
void launch(const Args& a, int units, int H, int smem, cudaStream_t s, bool pdl) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_mid<MT, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    smem_bytes(MT, kMaxKgl)));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(a.smax, units * H, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (a.smax > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = a.smax, at[na].val.clusterDim.y = 1, at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {  // P1003: may start while the previous kernel runs (waits in the kernel)
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_mid<MT, F32>, a));
}

int g_mt = 0;  // tests (gemm_test_e8): this token tile (32 / 64 / 128) wherever P1012 can run (0: the measured rule)

// the token tile MT for weight L at M rows: H = ⌈M / MT⌉ CTAs a 64-row weight block, adjacent in blockIdx.y, so the
// weights come from DRAM once and the other tiles' reads hit L2. Measured on B (cold, 2026-11-28): MT 128 is never the
// fastest (40 KB of shared memory: 2 CTAs an SM, 128+ CTAs a tile → 2 waves); MT 32 is at 33 … 64 rows, MT 64 at
// 65 … 128 except on long split-1 chains (dense gate/up 14336 × 4096: MT 32, 272 vs 280 µs at 128 rows)
inline int mt_for(const GemmLin& L, int M) {
  if (g_mt) return g_mt;
  if (M <= 64) return 32;
  return L.split == 1 && L.k >= 4096 ? 32 : 64;
}

// can this path run (L, M)? (whether it should: gemm_e8.cuh mid_takes, the measured rule) 33 … 128 rows, cluster ≤ 8 ranks (P1000's), a CTA's k range ≤ 4096 (staged scales)
// P1013 (e8_mid32): from 17 rows (gemm_e8.cuh tries P1000 first, so P1012 takes only the shapes P1000 cannot stage at MT 32)
constexpr int kMinM32 = 17;
inline bool ok(const GemmLin& L, int M, bool mid32) {
  const int lo = mid32 ? kMinM32 : kMinM;
  if (M < lo || M > kMaxM || L.split > 8) return false;
  return (L.k / L.split) / 128 <= kMaxKgl;
}

// one launch for weights Ls[0..n) on the same quantized activation (n ≤ kParts, same k; every split divides the
// largest); outs (P1005, may be null): each weight's epilogue (σ / + e in put_out, kEpiQ32 on the cluster path)
template <bool F32>
void forward_parts(const GemmLin* const* Ls, void* const* ys, const int* ldys, int n, const XAct& x, int M,
                   cudaStream_t s, long gx, long gs, const GemmModel& md, const GemmOut* outs = nullptr, int mt = 0) {
  if (x.x || x.pro) qlog::fail("gemm", "P1012 takes a quantized activation (M %d)", M);
  Args a{};
  a.np = n, a.k = Ls[0]->k, a.xq = x.q, a.xs = x.s, a.ld = x.ld, a.gx = gx, a.gs = gs, a.M = M, a.smax = 1;
  for (int i = 0; i < n; i++) a.smax = std::max(a.smax, Ls[i]->split);
  int MT = mt;  // 0: the rule (several weights: the largest tile any of them takes); mt: P900's pick
  for (int i = 0; i < n && !mt; i++) MT = std::max(MT, mt_for(*Ls[i], M));
  int units = 0, smem = 0;
  for (int i = 0; i < n; i++) {
    const GemmLin& L = *Ls[i];
    Part& p = a.p[i];
    p.w = reinterpret_cast<const uint4*>(L.w), p.ws = L.s, p.y = ys[i], p.ldy = ldys[i];
    p.n = L.n, p.split = L.split, p.rows_per_group = L.n / L.groups, p.blocks = L.npad / 64, p.ubeg = units;
    if (outs)
      p.epi = outs[i].epi, p.e = outs[i].e, p.lde = outs[i].lde, p.q = outs[i].q,
      p.qs = static_cast<uint8_t*>(outs[i].qs);
    units += cdiv(p.blocks, a.smax / L.split);
    smem = std::max(smem, smem_bytes(MT, L.k / L.split / 128));
  }
  a.units = units;
  a.pfn = md.e8_pf_next ? dec::g_pfn : 0;
  const int H = cdiv(M, MT);
  if (MT == 32) return launch<32, F32>(a, units, H, smem, s, md.e8_pdl);
  if (MT == 64) return launch<64, F32>(a, units, H, smem, s, md.e8_pdl);
  return launch<128, F32>(a, units, H, smem, s, md.e8_pdl);
}

template <bool F32>
void forward(const GemmLin& L, const XAct& x, int M, void* y, int ldy, cudaStream_t s, long gx, long gs,
             const GemmModel& md, int mt = 0) {
  const GemmLin* Ls[1] = {&L};
  void* ys[1] = {y};
  const int ldys[1] = {ldy};
  forward_parts<F32>(Ls, ys, ldys, 1, x, M, s, gx, gs, md, nullptr, mt);
}

// P1004 with P1012: may these weights run as one launch? (each would take this path alone; same k; ungrouped;
// splits divide the largest)
inline bool multi_ok(const GemmLin* const* Ls, int n, int M, bool mid32) {
  if (n < 2 || n > dec::kParts) return false;
  int smax = 1;
  for (int i = 0; i < n; i++) {
    const GemmLin& L = *Ls[i];
    if (L.k != Ls[0]->k || L.groups != 1 || !ok(L, M, mid32)) return false;
    smax = std::max(smax, L.split);
  }
  for (int i = 0; i < n; i++)
    if (smax % Ls[i]->split) return false;
  return true;
}

}  // namespace mid
}  // namespace ge8
}  // namespace PLUS_NS
