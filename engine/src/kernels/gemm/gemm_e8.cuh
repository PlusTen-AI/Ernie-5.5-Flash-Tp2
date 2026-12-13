// gemm_e8.cuh — the e8b format (gemm.h kGemmFp8e8): FP8 block 128 × 128 whose scales are powers of two, W8A8 with the
// activation's UE8M0 groups (ERNIE's FP8 block linears; DeepSeek's UE8M0 FP8). Its base kernel and act quant, and the
// host side of its schedules (gemm_e8_dec.cuh: dec, mid; gemm_e8_pf.cuh: pf, tile, seq) and fused ops
// (gemm_e8_ops.cuh): the choice by M with the measured rules and the model's switches (gemm_model().e8_*, ERNIE's
// patches P1000–P1013, every one keeps the bits). Included by gemm_impl.cuh when PLUS_GEMM_E8.
//
// Layouts: weights packed as every format's (gemm.h, kPackNat), their block scales UE8M0 bytes [npad/16][k/128] (a
// 16-row tile's 128-row block); the activation e4m3 [M][ld] with UE8M0 bytes [M][ld/128] (a grouped weight's block j
// at q + j·gx, qs + j·gs — GemmAct gx / gs).
// Arithmetic — one rule for both step kinds (gemm()'s kind is not read; the schedule follows M): swap-AB (weight rows
// the MMA's A side, tokens B) m16n8k32 kind::mxf8f6f4.block_scale e4m3 × e4m3 with the weight's and the activation's
// UE8M0 per 32 k in hardware, the k32 blocks of a K split chained in ascending k into one fp32 accumulator from 0, the
// S splits (fixed at upload by kSplitE8: 256-k units, ≤ 16) summed v = p0, v += p1 … in split order, bf16 / fp32
// rounding and the epilogue op at the store. Every schedule is that arithmetic: a row's bits never depend on M, the
// other rows or the kernel (deterministic, batch-invariant). The act quant (ActE8): e = ceil(log2(max(amax, 1e-10) /
// 448)) as UE8M0 a 128-group (32 for an MXFP8 activation by the same rule: gemm_act_quant_e8), q = e4m3(x / 2^(e−127)).
#pragma once

namespace PLUS_NS {
namespace ge8 {
using namespace gk;

// a call's activation as the schedules take it (from GemmAct): q / s / ld the quantized rows — or, with x set, where
// x (or the prologue op's result) is quantized when the schedule does not do it in the CTA
struct XAct {
  uint8_t* q = nullptr;
  uint8_t* s = nullptr;
  int ld = 0;  // row bytes; scales a row ld / 128
  const bf16* x = nullptr;
  int ldx = 0;
  int pro = 0;  // GemmPro
  const bf16* pw = nullptr;
  int pld = 0;
};

// the base kernel's workspace of a call (split > 1: the partials [split][M][n] fp32)
inline size_t ws_part(const GemmLin& L, int M) { return L.split > 1 ? (size_t)L.split * M * L.n * 4 : 0; }

// ---- the base kernel (every switch off): 64-row CTAs of 4 warps, the activation through a 2-stage cp.async ring of
// 256 k, K splits as grid z with the partials summed in split order by k_reduce ------------------------------------
namespace base {


constexpr int kCtaRows = 64;  // 4 warps × one 16-row weight tile
constexpr int kStage = 256;   // k bytes per shared-memory stage (8 k32 steps, 2 scale groups)
constexpr int kPad = 16;      // row padding of the staged activations (conflict-free fragment reads)

struct Args {
  const uint4* w;
  const uint8_t* ws;
  int n, k, split, rows_per_group;
  const uint8_t* xq;
  const uint8_t* xs;
  int ld;  // activation row stride (bytes); scales per row = ld / 128
  long gx, gs;
  int M;
  void* y;
  int ldy;
  float* part;  // split > 1: [split][M][n]
};

template <int MT, bool F32>
__global__ void __launch_bounds__(128) k_f8(Args a) {
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int RB = kStage + kPad;            // staged row bytes
  uint8_t* sx = smem;                          // [2][MT][RB]
  uint8_t* ssc = smem + 2 * MT * RB;           // [2][MT][2] scales of the stage's two groups
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int T = blockIdx.x * 4 + warp;         // this warp's 16-row weight tile
  const int r0 = blockIdx.x * kCtaRows;
  const int grp = r0 / a.rows_per_group;
  const uint8_t* xq = a.xq + grp * a.gx;
  const uint8_t* xs = a.xs + grp * a.gs;
  const int t0 = blockIdx.y * MT;
  const int KB = a.k >> 5, KG = a.k >> 7;
  const int kz = blockIdx.z, klen = a.k / a.split, kbeg = kz * klen;
  const int nst = klen / kStage;
  const int sld = a.ld >> 7;

  auto load_stage = [&](int st, int buf) {
    const int kk = kbeg + st * kStage;
    uint8_t* dst = sx + buf * MT * RB;
    for (int c = threadIdx.x; c < MT * (kStage / 16); c += 128) {
      const int row = c / (kStage / 16), ch = c % (kStage / 16);
      const int tok = t0 + row;
      const bool ok = tok < a.M;
      const uint8_t* src = xq + (size_t)(ok ? tok : 0) * a.ld + kk + ch * 16;
      cp16(dst + row * RB + ch * 16, src, ok);
    }
    uint8_t* sd = ssc + buf * MT * 2;
    for (int c = threadIdx.x; c < MT * 2; c += 128) {
      const int row = c >> 1, j = c & 1, tok = t0 + row;
      sd[c] = tok < a.M ? xs[(size_t)tok * sld + (kk >> 7) + j] : 0;
    }
    cp_commit();
  };

  float acc[MT / 8][4];
#pragma unroll
  for (int i = 0; i < MT / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

  const uint4* wt = a.w + ((size_t)T * KB + (kbeg >> 5)) * 32 + lane;
  const uint8_t* wst = a.ws + (size_t)T * KG;
  uint4 wn = __ldg(wt);
  load_stage(0, 0);
  for (int st = 0; st < nst; st++) {
    const int buf = st & 1;
    if (st + 1 < nst) {
      load_stage(st + 1, buf ^ 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const uint8_t* bx = sx + buf * MT * RB;
    const uint8_t* bs = ssc + buf * MT * 2;
#pragma unroll
    for (int kb = 0; kb < kStage / 32; kb++) {
      const uint4 wa = wn;
      const int kbg = (kbeg >> 5) + st * (kStage / 32) + kb;  // global k32 index
      if (kbg + 1 < (kbeg >> 5) + (klen >> 5)) wn = __ldg(wt + (size_t)(st * (kStage / 32) + kb + 1) * 32);
      const uint32_t sfa = wst[kbg >> 2];
#pragma unroll
      for (int nt = 0; nt < MT / 8; nt++) {
        const uint8_t* p = bx + (nt * 8 + g) * RB + kb * 32 + 4 * t;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(p + 16);
        const uint32_t sfb = bs[(nt * 8 + g) * 2 + (kb >> 2)];
        mma_mx(acc[nt], wa.x, wa.y, wa.z, wa.w, b0, b1, sfa, sfb);
      }
    }
    __syncthreads();
  }
  // D[row g / g+8][token 2t / 2t+1] → y[token][row]
  const int ra = 16 * T + g, rb = ra + 8;
#pragma unroll
  for (int nt = 0; nt < MT / 8; nt++) {
    const int tk = t0 + nt * 8 + 2 * t;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int r = i < 2 ? ra : rb, m = tk + (i & 1);
      if (r >= a.n || m >= a.M) continue;
      if (a.split > 1) {
        a.part[((size_t)kz * a.M + m) * a.n + r] = acc[nt][i];
      } else if (F32) {
        reinterpret_cast<float*>(a.y)[(size_t)m * a.ldy + r] = acc[nt][i];
      } else {
        reinterpret_cast<bf16*>(a.y)[(size_t)m * a.ldy + r] = __float2bfloat16_rn(acc[nt][i]);
      }
    }
  }
}

template <bool F32>
__global__ void k_reduce(const float* part, int split, int M, int n, void* y, int ldy) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)M * n) return;
  const int m = int(i / n), r = int(i % n);
  float v = part[i];
  for (int z = 1; z < split; z++) v += part[(size_t)z * M * n + i];
  if (F32) reinterpret_cast<float*>(y)[(size_t)m * ldy + r] = v;
  else reinterpret_cast<bf16*>(y)[(size_t)m * ldy + r] = __float2bfloat16_rn(v);
}

// one thread per 4 consecutive elements; a group of G/4 threads (a whole warp for G = 128) shares the scale
__global__ void k_act_quant(const bf16* x, int ldx, int M, int k, int G, uint8_t* q, uint8_t* sc, int ld) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int q4 = k >> 2;
  const bool ok = i < (size_t)M * q4;
  const int row = ok ? int(i / q4) : 0, c = ok ? int(i % q4) * 4 : 0;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  if (ok) {
    const uint2 u = *reinterpret_cast<const uint2*>(x + (size_t)row * ldx + c);
    v[0] = bf16_lo(u.x), v[1] = bf16_hi(u.x), v[2] = bf16_lo(u.y), v[3] = bf16_hi(u.y);
  }
  float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  for (int o = (G >> 3); o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const uint32_t e = act_scale_e8(m, 1e-10f);
  if (!ok) return;
  uint32_t out = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) out |= quant_e4m3(v[j], e) << (8 * j);
  *reinterpret_cast<uint32_t*>(q + (size_t)row * ld + c) = out;
  if ((c % G) == 0) sc[(size_t)row * (ld / G) + c / G] = uint8_t(e);
}

template <int MT, bool F32>
void launch(const GemmLin& L, const Args& a, cudaStream_t s) {
  const size_t sm = 2 * MT * (kStage + kPad) + 2 * MT * 2;
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_f8<MT, F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm)));
    attr = true;
  }
  dim3 grid(L.npad / kCtaRows, cdiv(a.M, MT), L.split);
  k_f8<MT, F32><<<grid, 128, sm, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}


}  // namespace base
}  // namespace ge8
}  // namespace PLUS_NS

// clang-format off
#include "kernels/gemm/gemm_e8_ops.cuh"
#include "kernels/gemm/gemm_e8_dec.cuh"
#include "kernels/gemm/gemm_e8_pf.cuh"
// clang-format on

namespace PLUS_NS {
namespace ge8 {

inline void act_quant(const bf16* x, int ldx, int M, int k, int G, uint8_t* q, int ld, uint8_t* sc, cudaStream_t s) {
  if (M <= 0) return;
  if ((G != 32 && G != 128) || k % 128 || ld % 128) qlog::fail("gemm", "e8b act quant group %d k %d ld %d", G, k, ld);
  const size_t thr = (size_t)M * (k / 4);
  base::k_act_quant<<<unsigned((thr + 255) / 256), 256, 0, s>>>(x, ldx, M, k, G, q, sc, ld);
  CUDA_CHECK(cudaGetLastError());
}

// P1012: does mid take weight L at M rows alone — switch on, the shape runs, and the measured rule (B, cold µs,
// 2026-11-28, ERNIE): always where the choice would be the base kernel (pf
// off or not taking the shape: the split-4 q / kv / fc1 / shared gate-up at ≤ 64 rows); against pf at ≤ 64 rows where
// a CTA's chain is long (split 1, or k / split ≥ 2048: pf wins the split-2 chains of 512 / 1024 k), at 65 … 128 rows
// only k / split ≥ 3072 (dense down, DSA o_proj, dense gate/up). Several weights in one call: one mid launch where
// some weight takes it alone or has split 1 (HCA q_up + gate, DSA q_b + gate + iq: −6…−36 µs at 128 rows).
// Tests: mid::g_mt forces it wherever it can run.
inline bool mid_takes(const GemmLin& L, int M, const GemmModel& md) {
  if (!md.e8_mid || !mid::ok(L, M, md.e8_mid32)) return false;
  if (mid::g_mt || !md.e8_pf || !pf::ok(L, M)) return true;
  const int klen = L.k / L.split;
  return M <= 64 ? L.split == 1 || klen >= 2048 : klen >= 3072;  // (2048 at 65+: wo_a / o_proj +6…9 µs alone)
}

// P1010: does seq take weight L at M rows with activation x (switch on, the shape runs and its measured choice)?
inline bool seq_takes(const GemmLin& L, int M, const XAct& x, long gx, long gs, const GemmModel& md) {
  return md.e8_seq && seq::ok(L, M, x, gx, gs) && seq::cfg_of(L, M) >= 0;
}

// P1022 / P1024 on the shapes with short K chains (K ≤ 2048, chains ≤ 1024 k, M ≥ 512 — ERNIE's q_up, q_b / iq, gates,
// shared down, fc2): rast — tile (split 1) rastered as one group of all token tiles when the activation (M · K bytes)
// ≤ 8 MB stays in L2 (each weight tile read from DRAM once; GM = 8 token tiles a group re-read it MT / 8 times); ilv —
// seq C3, and tile (split 1) with an epilogue op, issue a stage's copies after each k32 step's operand reads instead
// of in one burst before them (measured, ERNIE M = 1024 / 2048: gate σ on seq −3 / 0 %, fc2 + shared −4 / −2 %, DSA
// gate σ on tile −11 / −8 %; a plain tile +3…5 %, so not there)
inline bool short_k(const GemmLin& L, int M) { return M >= 512 && L.k <= 2048 && L.k / L.split <= 1024; }
inline bool rast_all(const GemmLin& L, int M, const GemmModel& md) {
  return md.e8_rast && short_k(L, M) && L.split == 1 && (size_t)M * L.k <= (size_t(8) << 20);
}
inline bool ilv_on(const GemmLin& L, int M, const GemmModel& md) { return md.e8_ilv && short_k(L, M); }

// one weight, no epilogue op (bf16 or fp32 out): the schedule by M
template <bool F32>
void forward(const GemmLin& L, const XAct& x0, int M, void* y, int ldy, float* ws, cudaStream_t s, long gx, long gs,
             const GemmModel& md) {
  if (M <= 0) return;
  XAct x = x0;
  const bool dk = md.e8_dec;
  if (x.x) {  // P1002: unquantized activation — quantized in the dec CTAs, else by the act quant into x.q / x.s first
    if (L.groups > 1) qlog::fail("gemm", "a grouped GEMM takes a quantized activation");
    if (dk && dec::fuse_ok(L, M)) return dec::forward<F32>(L, x, M, y, ldy, s, gx, gs, md);
    if (x.pro) qlog::fail("gemm", "P1005 prologue op %d without the dec kernel (M %d, %d×%d)", x.pro, M, L.n, L.k);
    if (!x.q || !x.s) qlog::fail("gemm", "e8b: a bf16 activation of %d rows needs xq / xqs or the GemmWs", M);
    act_quant(x.x, x.ldx, M, L.k, 128, x.q, x.ld, x.s, s);
    x.x = nullptr;
  }
  // P900: the model's table (core/tune.h kGemmE8) — 10 dec · 21 / 22 / 23 mid at 32 / 64 / 128 token rows · 30 + c seq
  // config c · 40 tile · 50 pf, where that kernel takes the shape and its switch is on (ungrouped): the same chains and
  // split sums as the rule's kernel
  const bool tab = !gx && !gs && L.groups == 1;
  const int t = tab ? tune::pick(tune::kGemmE8, kGemmFp8e8, L.n, L.k, F32 ? kEpiF32 : kEpiBf16, M, md.tune) : -1;
  if (t == 10 && dk && dec::ok(L, M)) return dec::forward<F32>(L, x, M, y, ldy, s, gx, gs, md);
  if (t / 10 == 2 && md.e8_mid && mid::ok(L, M, md.e8_mid32))
    return mid::forward<F32>(L, x, M, y, ldy, s, gx, gs, md, 16 << (t % 10));
  const bool ra = rast_all(L, M, md), il = ilv_on(L, M, md);  // P1022, P1024
  if (t / 10 == 3 && md.e8_seq && seq::ok(L, M, x, gx, gs) && L.n % seq::BN == 0)
    return seq::forward<F32>(L, x, M, y, ldy, s, gx, gs, md.e8_pdl, nullptr, false, t % 10, il);
  if (t == 40 && md.e8_tile && tile::ok(L, M, x, gx, gs, ws))
    return tile::forward<F32>(L, x, M, y, ldy, ws, s, gx, gs, md.e8_pdl, nullptr, false, false, false, ra);
  if (t == 50 && md.e8_pf && pf::ok(L, M)) return pf::forward<F32>(L, x, M, y, ldy, s, gx, gs);
  if (dk && dec::ok(L, M)) return dec::forward<F32>(L, x, M, y, ldy, s, gx, gs, md);
  if (mid_takes(L, M, md)) return mid::forward<F32>(L, x, M, y, ldy, s, gx, gs, md);
  if (seq_takes(L, M, x, gx, gs, md))
    return seq::forward<F32>(L, x, M, y, ldy, s, gx, gs, md.e8_pdl, nullptr, false, -1, il);
  if (md.e8_tile && tile::ok(L, M, x, gx, gs, ws) && tile::prefer(L, M))
    return tile::forward<F32>(L, x, M, y, ldy, ws, s, gx, gs, md.e8_pdl, nullptr, false, false, false, ra);
  if (md.e8_pf && pf::ok(L, M)) return pf::forward<F32>(L, x, M, y, ldy, s, gx, gs);
  base::Args a{reinterpret_cast<const uint4*>(L.w), L.s, L.n, L.k, L.split, L.n / L.groups, x.q, x.s, x.ld, gx, gs,
               M, y, ldy, ws};
  if (L.split > 1 && !ws) qlog::fail("gemm", "split %d needs GemmWs::part", L.split);
  if (M <= 8) base::launch<8, F32>(L, a, s);
  else if (M <= 16) base::launch<16, F32>(L, a, s);
  else if (M <= 32) base::launch<32, F32>(L, a, s);
  else if (M <= 64) base::launch<64, F32>(L, a, s);
  else base::launch<128, F32>(L, a, s);
  if (L.split > 1) {
    const size_t tot = (size_t)M * L.n;
    base::k_reduce<F32><<<unsigned((tot + 255) / 256), 256, 0, s>>>(ws, L.split, M, L.n, y, ldy);
    CUDA_CHECK(cudaGetLastError());
  }
}

// P1008: may epilogue o.epi of weight L run in tile's store — or seq's (P1008 on, seq takes the shape) — (switches on,
// the kernel takes the shape; x: the activation, or nullptr for the shape alone)?
inline bool tile_epi(const GemmLin& L, int M, const GemmOut& o, const XAct* x, long gx, long gs, const float* ws,
                     const GemmModel& md) {
  if (!md.e8_tile_epi) return false;
  XAct d{};
  d.q = reinterpret_cast<uint8_t*>(uintptr_t(256)), d.s = d.q, d.ld = L.k;  // aligned stand-in
  if (x && (x->x || x->pro)) return false;
  if (seq::epi_ok(L, o.epi, md.e8_act_epi) && seq_takes(L, M, x ? *x : d, gx, gs, md)) return true;
  if (o.epi == kEpiActQ) return false;  // (seq only)
  if (!md.e8_tile || !tile::epi_ok(L, o.epi, o.e, o.lde)) return false;
  if (o.epi == kEpiMulQ && ((o.e == nullptr && x) || M < (md.e8_mulq ? 256 : 2048))) return false;  // (tile::epi_ok)
  return tile::ok(L, M, x ? *x : d, gx, gs, ws);
}
// a GEMM on the tiled kernels with its epilogue o (if any) in the store (tile_epi said yes) or a P1009 chain member:
// seq where it takes the shape (and the epilogue), else tile
inline void tiled(const GemmLin& L, const XAct& x, int M, void* y, int ldy, float* ws, cudaStream_t s, long gx, long gs,
                  const GemmOut* o, bool late, const GemmModel& md) {
  const bool ra = rast_all(L, M, md), il = ilv_on(L, M, md);  // P1022, P1024
  if (seq_takes(L, M, x, gx, gs, md) && (!o || seq::epi_ok(L, o->epi, md.e8_act_epi)))
    return seq::forward<false>(L, x, M, y, ldy, s, gx, gs, md.e8_pdl, o, late, -1, il);
  tile::forward<false>(L, x, M, y, ldy, ws, s, gx, gs, md.e8_pdl, o, late, md.e8_mulq, md.e8_eadd, ra,
                       il && o && o->epi != kEpiBf16);
}

// P1005: one or more weights on one activation, with the activation op (XAct::pro), the side op (aux) and each
// weight's epilogue (GemmOut::epi) — at M ≤ 8 all inside the dec launch; else the op + quantization (and aux) in one
// launch first (x.q / x.s / x.ld: the caller's buffers or the GemmWs), the epilogues in dec's / mid's store or tile's /
// seq's (P1008), else one launch each after the GEMM. Without any of them: P1004's one launch, else one forward a
// weight.
inline void multi(const GemmOut* ob, int n, const XAct& a, int M, float* ws, cudaStream_t s, const GemmAux* aux,
                  const GemmModel& md) {
  if (M <= 0 || n < 1) return;
  if (n > dec::kParts) qlog::fail("gemm", "e8b: %d weights in one call", n);
  const GemmLin* Ls[dec::kParts];
  void* ys[dec::kParts];
  int ldys[dec::kParts];
  bool epi = false;
  for (int i = 0; i < n; i++) {
    Ls[i] = ob[i].L, ys[i] = ob[i].y, ldys[i] = ob[i].ldy, epi |= ob[i].epi != kEpiBf16;
    if (ob[i].epi == kEpiQ32 && (ob[i].L->n % 32 || ob[i].ldy % 32 || (ob[i].ldq && ob[i].ldq != ob[i].ldy)))
      qlog::fail("gemm", "P1005 MXFP8 epilogue: n %d, ldy %d (multiples of 32), ldq = ldy", ob[i].L->n, ob[i].ldy);
  }
  if (aux && !GemmHooks::norm_ok(aux->n)) qlog::fail("gemm", "P1005 side op over %d columns (the model's hooks)", aux->n);
  if (a.pro && (!a.x || (a.pro == kProNorm && !GemmHooks::norm_ok(Ls[0]->k)) ||
                ((a.pro == kProNorm || a.pro == kProAct) && !GemmHooks::kHave)))
    qlog::fail("gemm", "P1005 activation op %d over k %d", a.pro, Ls[0]->k);
  const bool dk = md.e8_dec, mul = md.e8_multi;
  auto dec_ok = [&](const XAct& x) {  // one dec launch for all weights with activation x?
    if (!dk) return false;
    if (n == 1) return Ls[0]->groups == 1 && (x.x ? dec::fuse_ok(*Ls[0], M) : dec::ok(*Ls[0], M));
    return mul && dec::multi_ok(Ls, n, x, M);
  };
  auto mid_ok = [&](const XAct& x) {  // P1012: one mid launch for all weights (quantized activation)?
    if (!md.e8_mid || x.x || x.pro) return false;
    if (n == 1) return Ls[0]->groups == 1 && mid_takes(*Ls[0], M, md);
    if (!mul || !mid::multi_ok(Ls, n, M, md.e8_mid32)) return false;
    for (int i = 0; i < n; i++)  // one launch where some weight would take mid alone or has split 1 (mid ≈ pf alone
      if (mid::g_mt || mid_takes(*Ls[i], M, md) || Ls[i]->split == 1) return true;  // there; the launches saved)
    return false;
  };
  XAct x = a;
  if ((x.pro || aux) && !(x.x && dec_ok(x))) {  // M > 8 (or no fused dec launch): op + quantization first
    if (!x.q || !x.s || x.ld < Ls[0]->k) qlog::fail("gemm", "P1005 activation op at M %d needs xq / xqs / ldxq", M);
    ops::prep(x, M, Ls[0]->k, aux, s, md.e8_pdl);
    x.x = nullptr, x.pro = 0, aux = nullptr;
  }
  bool in_store = dec_ok(x);  // epilogues in dec's store: kEpiQ32 needs the cluster path (a K split, 64-row blocks)
  bool in_mid = mid_ok(x);    // mid (M ≥ 17 / 33): the same store (x.pro / aux already done by ops::prep)
  for (int i = 0; i < n; i++) {
    const bool q32 = ob[i].epi == kEpiQ32 && (Ls[i]->split < 2 || Ls[i]->n % 64);
    if (q32 || ob[i].epi == kEpiMulQ) in_store = false;
    if (q32 || ob[i].epi == kEpiMulQ || ob[i].epi == kEpiActQ) in_mid = false;
  }
  if (in_store && (n >= 2 || epi || x.pro || aux))
    return dec::forward_parts<false>(Ls, ys, ldys, n, x, M, s, 0, 0, md, epi ? ob : nullptr, aux);
  if (in_mid && (n >= 2 || epi)) return mid::forward_parts<false>(Ls, ys, ldys, n, x, M, s, 0, 0, md, epi ? ob : nullptr);
  if (x.pro || aux) qlog::fail("gemm", "P1005: no dec launch for the fused activation (M %d)", M);  // not reached
  // P1009: every weight on tile / seq with its epilogue in the store, programmatic launches, at most one on tile with a
  // K split (the workspace; seq needs none) — the 2nd / 3rd GEMM waits for its predecessor only after its main loop
  bool chain = n > 1 && md.e8_chain && md.e8_pdl;
  int nws = 0;
  for (int i = 0; chain && i < n; i++) {
    const bool sq = seq_takes(*Ls[i], M, x, 0, 0, md) && seq::epi_ok(*Ls[i], ob[i].epi, md.e8_act_epi) &&
                    (ob[i].epi == kEpiBf16 || tile_epi(*Ls[i], M, ob[i], &x, 0, 0, ws, md));
    chain = sq || (md.e8_tile && tile::ok(*Ls[i], M, x, 0, 0, ws) &&
                   (ob[i].epi == kEpiBf16 || tile_epi(*Ls[i], M, ob[i], &x, 0, 0, ws, md)));
    nws += !sq && Ls[i]->split > 1;
  }
  chain = chain && nws <= 1;
  for (int i = 0; i < n; i++) {
    const bool fe = ob[i].epi != kEpiBf16 && tile_epi(*Ls[i], M, ob[i], &x, 0, 0, ws, md);  // P1008: in the store
    if (fe || (chain && i > 0)) {
      tiled(*Ls[i], x, M, ob[i].y, ob[i].ldy, ws, s, 0, 0, fe ? &ob[i] : nullptr, chain && i > 0, md);
      continue;
    }
    if (ob[i].epi == kEpiMulQ || ob[i].epi == kEpiActQ)
      qlog::fail("gemm", "epilogue %d without its tile kernel (M %d)", ob[i].epi, M);
    forward<false>(*Ls[i], x, M, ob[i].y, ob[i].ldy, ws, s, 0, 0, md);
    if (ob[i].epi != kEpiBf16) ops::epi(ob[i], M, s, md.e8_pdl);
  }
}

// the library call on e8b weights (gemm.h gemm()): bf16 out → multi (one weight without an op: the plain forward),
// fp32 out → forward<true>, a grouped weight → its own path (a quantized activation, no prologue op)
inline void call(const GemmOut* outs, int n, const GemmAct& A, int M, GemmWs& W, cudaStream_t s, const GemmAux* aux,
                 const GemmModel& md) {
  const int k = outs[0].L->k;
  XAct x;
  if (A.q) {
    if (A.ldqs && A.ldqs * 128 != A.ldq) qlog::fail("gemm", "e8b: activation scales ldq / 128 bytes a row");
    x.q = const_cast<uint8_t*>(A.q), x.s = static_cast<uint8_t*>(const_cast<void*>(A.qs)), x.ld = A.ldq;
    if (A.pro) qlog::fail("gemm", "a prologue op on a quantized activation");
  } else {
    if (!A.x) qlog::fail("gemm", "e8b: no activation (q or x)");
    x.x = A.x, x.ldx = A.ldx, x.pro = A.pro, x.pw = A.pw, x.pld = A.pld;
    if (A.xq) {
      x.q = A.xq, x.s = A.xqs, x.ld = A.ldxq;
    } else if (W.q && (long)M * k <= (long)W.max_rows * W.max_k) {
      x.q = W.q, x.s = static_cast<uint8_t*>(W.qs), x.ld = k;
    }
  }
  float* ws = W.part;
  if (outs[0].epi == kEpiF32) {
    if (n != 1 || aux || x.pro) qlog::fail("gemm", "e8b fp32 out: one weight, no op");
    return forward<true>(*outs[0].L, x, M, outs[0].y, outs[0].ldy, ws, s, A.gx, A.gs, md);
  }
  if (A.gx || A.gs) {  // a grouped weight (block-diagonal: wo_a)
    const GemmOut& o = outs[0];
    if (n != 1 || aux || x.x || x.pro) qlog::fail("gemm", "a grouped GEMM: one weight, a quantized activation");
    if (o.epi != kEpiBf16 && tile_epi(*o.L, M, o, &x, A.gx, A.gs, ws, md))
      return tiled(*o.L, x, M, o.y, o.ldy, ws, s, A.gx, A.gs, &o, false, md);
    if (o.epi == kEpiMulQ || o.epi == kEpiActQ) qlog::fail("gemm", "epilogue %d without its tile kernel (M %d)", o.epi, M);
    forward<false>(*o.L, x, M, o.y, o.ldy, ws, s, A.gx, A.gs, md);
    if (o.epi != kEpiBf16) ops::epi(o, M, s, md.e8_pdl);
    return;
  }
  multi(outs, n, x, M, ws, s, aux, md);
}

// tests: the kernel a call takes (aligned activation)
inline const char* path(const GemmLin& L, int M, int epi, const GemmModel& md) {
  XAct d{};
  d.q = reinterpret_cast<uint8_t*>(uintptr_t(256)), d.s = d.q, d.ld = L.k;
  float* ws = reinterpret_cast<float*>(uintptr_t(256));
  if (md.e8_dec && dec::ok(L, M)) return "P1000";
  if (mid_takes(L, M, md)) return "P1012";
  if (epi != kEpiBf16) {
    GemmOut o;
    o.L = &L, o.epi = epi;
    if (tile_epi(L, M, o, &d, 0, 0, ws, md))
      return seq_takes(L, M, d, 0, 0, md) && seq::epi_ok(L, epi, md.e8_act_epi) ? "P1010+epi" : "P1007+epi";
  }
  if (seq_takes(L, M, d, 0, 0, md)) return "P1010";
  if (md.e8_tile && tile::ok(L, M, d, 0, 0, ws) && tile::prefer(L, M)) return "P1007";
  if (md.e8_pf && pf::ok(L, M)) return "P1001";
  return "base";
}

}  // namespace ge8
}  // namespace PLUS_NS
