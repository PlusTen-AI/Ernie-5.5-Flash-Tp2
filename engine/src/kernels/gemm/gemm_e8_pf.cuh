// gemm_e8_pf.cuh — the e8b prefill schedules (gemm.h kGemmFp8e8, ERNIE's): pf (P1001 e8_pf, M > 32: 64 × 128 tiles),
// tile (P1007 e8_tile, M ≥ 256: 128 × 128 tiles, a K split of 2 as a 2-CTA cluster; P1008 e8_tile_epi: the fused
// epilogues in its store; P1009 e8_chain: late wait of sibling GEMMs), seq (P1010 e8_seq, M ≥ 256 with a K split: the
// split chains in K order in the same warps; P1011 e8_act_epi: the gated activation + the next GEMM's quantization in
// the gate/up store). Included by gemm_e8.cuh.
//
// pf — bitwise contract: every output element is the base kernel's: the same packed weights and 16-row tiles, the same
// MMA instruction with the same operands (swap-AB: weight tile = A, 8 tokens = B, the 128-block scale and the token's
// group scale as UE8M0), the k32 blocks of each K split chained in ascending order into one fp32 accumulator from 0,
// the fixed splits of the upload (L.split) summed as the base reduce does (v = p0, v += p1, … in split order — here in
// registers: one CTA runs a tile's splits one after the other, so no workspace and no reduce launch), the same bf16 /
// fp32 output rounding. Only the schedule differs from the base (4 warps × 16 rows, weights from global per warp):
//   · CTA tile 64 weight rows × 128 tokens, 4 warps as 2 × 2, warp tile 32 rows × 64 tokens (2 × 8 MMA tiles): each
//     A fragment is used 8 times and each B fragment twice from registers; 2 CTAs per SM (one's pipeline fill and
//     epilogue run under the other's MMAs);
//   · both operands through a 3-stage cp.async pipeline, 64 k bytes per stage (weights 4 tiles × 2 k32 blocks as
//     packed, tokens [128][64 B] XOR-swizzled for conflict-free ldmatrix), all block / group scales of the CTA staged
//     once at the start;
//   · grouped raster (GM token tiles sweep the weight tiles together: activations and weights reused from L2);
//   · epilogue through shared memory, 16-byte coalesced stores.
#pragma once

namespace PLUS_NS {
namespace ge8 {
using namespace gk;

namespace pf {

constexpr int BM = 128, KS = 64;  // tokens per CTA tile, k bytes per stage (2 k32 blocks)
constexpr int MI = 2, NJ = 8;     // warp tile: MI m16 weight tiles × NJ n8 token tiles (32 rows × 64 tokens)
constexpr int GM = 8;             // token tiles per raster group
constexpr int BST = BM * KS;      // tokens per stage
constexpr int kMaxKG = 64;        // k ≤ 8192

// WN warps along the weight rows (CTA tile BN = 32·WN rows) × 2 along the tokens, ST pipeline stages, MINB CTAs / SM
template <int WN_, int ST_, int MINB_>
struct Cfg {
  static constexpr int WN = WN_, ST = ST_, MINB = MINB_, BN = 32 * WN, NTH = 64 * WN;
  static constexpr int AST = (BN / 16) * 2 * 512;  // weights per stage: BN/16 tiles × 2 k32 × 512 B
  static constexpr int STAGE = AST + BST;
  static int smem(int KG, bool f32) {  // pipeline + scales, or the epilogue tile
    const int pipe = ST * STAGE + (BN / 16) * KG + BM * (KG + 4);
    const int epi = BM * (f32 ? (BN + 4) * 4 : (BN + 8) * 2);
    return pipe > epi ? pipe : epi;
  }
};

struct Args {
  const uint8_t* w;
  const uint8_t* ws;
  int n, k, split, rows_per_group, tiles;  // tiles = npad / 16
  const uint8_t* xq;
  const uint8_t* xs;
  int ld;
  long gx, gs;
  int M, NT, MT;  // NT weight-row tiles of 128, MT token tiles of 128
  void* y;
  int ldy;
  bool vec;  // y rows 16-byte aligned
};

template <class C, bool F32, bool SPLIT>
__global__ void __launch_bounds__(C::NTH, C::MINB) k_pre(Args a) {
  constexpr int BN = C::BN, NTH = C::NTH, ST = C::ST, AST = C::AST, STAGE = C::STAGE;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wn = warp % C::WN, wm = warp / C::WN;
  // grouped raster: GM token tiles share the sweep over the weight tiles
  const int per = GM * a.NT, grp = blockIdx.x / per, fm = grp * GM, gm = min(a.MT - fm, GM);
  const int rem = blockIdx.x - grp * per, mt = fm + rem % gm, nt = rem / gm;
  const int T0 = nt * (BN / 16), r0 = nt * BN, t0 = mt * BM;
  const int KB = a.k >> 5, KG = a.k >> 7, KGP = KG + 4, nst = a.k / KS;
  const int kgrp = r0 / a.rows_per_group;
  const uint8_t* xq = a.xq + kgrp * a.gx;
  const uint8_t* xs = a.xs + kgrp * a.gs;
  uint8_t* ssa = sm + ST * STAGE;          // [8 tiles][KG] weight block scales
  uint8_t* ssb = ssa + (BN / 16) * KG;     // [128 tokens][KGP] token group scales

  auto load = [&](int st, int buf) {
    uint8_t* sa = sm + buf * STAGE;
    uint8_t* sb = sa + AST;
    const int kb = st * 2;  // first k32 block of the stage
#pragma unroll
    for (int p = tid; p < AST / 16; p += NTH) {  // tile p/64: 1 KB contiguous (2 k32 blocks)
      const int tl = p >> 6, T = T0 + tl;
      const bool ok = T < a.tiles;
      cp16(sa + p * 16, a.w + ((size_t)(ok ? T : 0) * KB + kb) * 512 + (p & 63) * 16, ok);
    }
#pragma unroll
    for (int p = tid; p < BST / 16; p += NTH) {  // token p/4, 16-B chunk p%4, swizzled
      const int r = p >> 2, c = p & 3, tok = t0 + r;
      const bool ok = tok < a.M;
      cp16(sb + r * KS + ((c ^ ((r >> 1) & 3)) << 4), xq + (size_t)(ok ? tok : 0) * a.ld + st * KS + c * 16, ok);
    }
  };

  // prologue: ST−1 stages in flight, then the scales (plain loads, under the copies)
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    if (s < nst) load(s, s);
    cp_commit();
  }
  for (int c = tid; c < (BN / 16) * KG; c += NTH) {
    const int tl = c / KG, T = T0 + tl;
    ssa[c] = T < a.tiles ? a.ws[(size_t)T * KG + c % KG] : 0;
  }
  {
    const int sld = a.ld >> 7;
    for (int c = tid; c < BM * KG; c += NTH) {
      const int r = c / KG, j = c - r * KG, tok = t0 + r;
      ssb[r * KGP + j] = tok < a.M ? xs[(size_t)tok * sld + j] : 0;
    }
  }

  float acc[MI][NJ][4];
  [[maybe_unused]] float tot[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        acc[i][j][e] = 0.f;
        if constexpr (SPLIT) tot[i][j][e] = 0.f;
      }

  const int nks = KB / a.split;  // k32 blocks per split chain
  int left = nks, chain = 0;
  // fragment addresses inside a stage
  const int aoff = (wn * MI) * 1024 + lane * 16;  // + i·1024 + kb·512
  // ldmatrix: lane → matrix lane>>3 (0: tile j lo, 1: tile j hi, 2: tile j+1 lo, 3: tile j+1 hi), row lane&7
  const int lrow = wm * 64 + ((lane >> 4) << 3) + (lane & 7), lhi = (lane >> 3) & 1;
  const uint8_t* ssb_l = ssb + (wm * 64 + g) * KGP;
  const uint8_t* ssa_w = ssa + wn * MI * KG;

  for (int st = 0; st < nst; st++) {
    cp_wait<ST - 2>();
    __syncthreads();  // stage st landed for everyone; buffer (st−1) % ST is free
    if (st + ST - 1 < nst) load(st + ST - 1, (st + ST - 1) % ST);
    cp_commit();
    const uint8_t* sa = sm + (st % ST) * STAGE;
    const uint8_t* sb = sa + AST;
#pragma unroll
    for (int kb = 0; kb < 2; kb++) {
      const int kg = (st * 2 + kb) >> 2;  // k128 group
      uint4 A[MI];
#pragma unroll
      for (int i = 0; i < MI; i++) A[i] = *reinterpret_cast<const uint4*>(sa + aoff + i * 1024 + kb * 512);
      uint32_t B[NJ][2];
#pragma unroll
      for (int jj = 0; jj < NJ; jj += 2) {
        const int r = lrow + jj * 8, c = kb * 2 + lhi;
        ldsm_x4(B[jj][0], B[jj][1], B[jj + 1][0], B[jj + 1][1], sb + r * KS + ((c ^ ((r >> 1) & 3)) << 4));
      }
      uint32_t sfa[MI], sfb[NJ];
#pragma unroll
      for (int i = 0; i < MI; i++) sfa[i] = ssa_w[i * KG + kg];
#pragma unroll
      for (int j = 0; j < NJ; j++) sfb[j] = ssb_l[j * 8 * KGP + kg];
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int i = 0; i < MI; i++)
          mma_mx(acc[i][j], A[i].x, A[i].y, A[i].z, A[i].w, B[j][0], B[j][1], sfa[i], sfb[j]);
      if constexpr (SPLIT) {
        if (--left == 0) {  // a split's chain ends: add it to the running sum in split order
#pragma unroll
          for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
              for (int e = 0; e < 4; e++) {
                tot[i][j][e] = chain ? tot[i][j][e] + acc[i][j][e] : acc[i][j][e];
                acc[i][j][e] = 0.f;
              }
          left = nks, chain++;
        }
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  // epilogue: D fragment (row g / g+8, token 2t / 2t+1) → Ps[token][row] → coalesced rows of y
  using E = typename std::conditional<F32, float, bf16>::type;
  constexpr int P = F32 ? BN + 4 : BN + 8;
  E* Ps = reinterpret_cast<E*>(sm);
#pragma unroll
  for (int i = 0; i < MI; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      const int rr = (wn * MI + i) * 16 + g, tt = wm * 64 + j * 8 + 2 * t;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float v = SPLIT ? tot[i][j][e] : acc[i][j][e];
        const int r = rr + (e >> 1) * 8, m = tt + (e & 1);
        if constexpr (F32) Ps[m * P + r] = v;
        else Ps[m * P + r] = __float2bfloat16_rn(v);
      }
    }
  __syncthreads();
  constexpr int V = 16 / sizeof(E), CH = BN / V;  // elements per 16 B, chunks per token row
  E* y = static_cast<E*>(a.y);
  for (int c = tid; c < BM * CH; c += NTH) {
    const int m = c / CH, ch = c % CH, tok = t0 + m, r = r0 + ch * V;
    if (tok >= a.M || r >= a.n) continue;
    const E* src = Ps + m * P + ch * V;
    E* dst = y + (size_t)tok * a.ldy + r;
    if (a.vec) {
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
#pragma unroll
      for (int e = 0; e < V; e++) dst[e] = src[e];
    }
  }
}

template <class C, bool F32, bool SPLIT>
void launch(const GemmLin& L, const Args& a, cudaStream_t s) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_pre<C, F32, SPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    C::smem(kMaxKG, F32)));
    attr = true;
  }
  Args b = a;
  b.NT = cdiv(L.n, C::BN);
  k_pre<C, F32, SPLIT><<<b.NT * b.MT, C::NTH, C::smem(L.k / 128, F32), s>>>(b);
  CUDA_CHECK(cudaGetLastError());
}

// measured at M = 4096 (k 1024 / 2048 / 4096): 64 × 128 tiles, 3 stages, 2 CTAs per SM 110 / 122 / 124–129 TFLOPS;
// 128 × 128, 4 stages, 1 CTA 97 / 109 / 116–117; 128 × 128, 2 stages, 2 CTAs 93 / 110 / 117–124
using Pick = Cfg<2, 3, 2>;

// can this path run? k ≤ 8192 (staged scales), a group of rows covers whole row tiles; at M ≤ 64 a weight with fewer
// than 48 row tiles (qkv: 24) fills too few SMs — the base kernel is 2 µs faster there (measured), so it keeps it
inline bool ok(const GemmLin& L, int M) {
  if (M <= 32 || L.k > kMaxKG * 128 || L.k % KS) return false;
  if (M <= 64 && cdiv(L.n, Pick::BN) < 48) return false;
  return L.groups == 1 || (L.n / L.groups) % Pick::BN == 0;
}

template <bool F32>
void forward(const GemmLin& L, const XAct& x, int M, void* y, int ldy, cudaStream_t s, long gx, long gs) {
  const size_t es = F32 ? 4 : 2;
  const bool vec = (ldy * es) % 16 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0;
  Args a{L.w, L.s, L.n, L.k, L.split, L.n / L.groups, L.npad / 16, x.q, x.s, x.ld, gx, gs, M, 0, cdiv(M, BM), y,
         ldy, vec};
  if (L.split > 1) launch<Pick, F32, true>(L, a, s);
  else launch<Pick, F32, false>(L, a, s);
}

}  // namespace pf

// tile — P1007 (e8_tile): the e8b GEMM for prefill (M ≥ 256), before pf; P1008 (e8_tile_epi): P1005's epilogues (σ,
// + e, the MXFP8 copy) and h ⊙ e → the next GEMM's FP8 activation (kEpiMulQ) in this kernel's store instead of a k_epi /
// k_prep launch.
//
// Bitwise contract — every output element is the base kernel's: the same packed weights and 16-row tiles, the same MMA
// instruction with the same operands (swap-AB: weight tile = A, 8 tokens = B, the 128-block scale and the token's
// group scale as UE8M0), the k32 blocks of each K split chained in ascending order into one fp32 accumulator from 0,
// the fixed splits of the upload (L.split) summed v = p0, v += p1, … in split order, the same bf16 / fp32 output
// rounding; the epilogues are ops::k_epi's / k_prep's expressions on the same bf16 values (σ, h + e, amax over the
// same 32 / 128 values, act_scale_e8, quant_e4m3). Only the schedule differs:
//   · CTA tile 128 weight rows × 128 tokens, 4 warps as 2 × 2 with a 64 × 64 warp tile (4 × 8 MMA tiles: each A
//     fragment used 8 times, each B fragment 4 times from registers), 2 CTAs per SM — half P1001's shared / L2 bytes
//     per MMA (Pico's prefill tile, DeepSeekV4.1-Flash-Pico kernels/prefill.cu, MIT: the idea, not its code);
//   · a K split of 2 as a thread-block cluster: CTA z of the cluster runs chain z of the same tile; the other rank
//     passes its half of the partial tile through L2 (the caller's workspace, discarded after use) to the owner warps,
//     which add in split order (p0 + p1; fp32 addition is commutative, so p0 + p_1 on either rank is the base's sum) —
//     no 128-register running sum, and twice the CTAs to fill the GPU at small M. (The code takes any S; split 4 stays
//     on P1001: its 3 partial quarter tiles a CTA through L2 cost more than the larger tile saves — qkv M = 1024
//     0.109 → 0.122 ms measured; DSMEM instead of L2 measured ~80 GB/s);
//   · both operands through a 3-stage cp.async pipeline, 64 k bytes a stage (weights 8 tiles × 2 k32 blocks as
//     packed, tokens [128][64 B] XOR-swizzled for ldmatrix); the scales as 32-bit words of four k128 groups, staged
//     per 512 k beside the pipeline and held in registers for those 8 stages;
//   · programmatic launch (P1003): the first weight stages are requested before griddepcontrol.wait, the
//     activation after it; grouped raster (8 token tiles sweep the weight tiles: activations reused from L2; P1022:
//     all token tiles as one group — gemm_e8.cuh rast_all); P1009 (late): the wait after the main loop instead — for
//     sibling GEMMs on one activation; P1024 (ILV): a stage's copies after the k32 steps' operand reads;
//   · epilogue per owner warp through shared memory, 16-byte coalesced stores, the P1008 op on the way out.

namespace tile {
namespace cg = cooperative_groups;

constexpr int BN = 128, BM = 128, KS = 64, ST = 3, NTH = 128;  // weight rows, tokens, k bytes a stage, stages, threads
constexpr int MI = 4, NJ = 8;                                   // warp tile: 4 m16 weight tiles × 8 n8 token tiles
constexpr int AST = BN * KS, BST = BM * KS, STAGE = AST + BST;  // 8 KB + 8 KB
constexpr int SCB = (BN / 16 + BM) * 4;                         // a 512-k block of scale words: 8 tiles + 128 tokens
constexpr int SMEM = ST * STAGE + SCB;                          // 48.5 KB: 2 CTAs per SM (≤ 50,176 B each)
constexpr int GM = 8;                                           // token tiles per raster group
constexpr int PW = 72;                                          // staged bf16 row of a warp's 64 weight rows (+8)
constexpr int kWarpPart = 32 * MI * NJ * 4;                     // floats of one warp's partial tile (16 KB)
static_assert(4 * 64 * PW * 2 + 2 * 2 * 64 * 4 <= SMEM, "epilogue staging");

struct Args {
  const uint8_t* w;
  const uint8_t* ws;
  int n, k, split, rows_per_group, tiles;  // tiles = npad / 16
  const uint8_t* xq;
  const uint8_t* xs;
  int ld;
  long gx, gs;
  int M, NT, MT;  // NT weight-row tiles of 128, MT token tiles of 128
  void* y;        // may be null with kEpiMulQ (only the FP8 copy is wanted)
  int ldy;
  int epi;        // F8Epi (P1008); kEpiBf16 without it
  const bf16* e;  // kEpiAdd: + e; kEpiMulQ: ⊙ e
  int lde;
  uint8_t* q;     // kEpiQ32 / kEpiMulQ: e4m3 [M][ldq], scales [M][ldq / group]
  uint8_t* qs;
  int ldq;
  bool vec, evec;  // y / e rows 16-byte aligned
  float* ws32;     // split > 1: the partials' exchange, ≥ ws_bytes()
  bool late;       // P1009: griddepcontrol.wait after the main loop instead of before the activation
  bool mqs;        // P1020 (kEpiMulQ, y null): e's block staged in shared memory, h ⊙ e formed in registers
  bool eas;        // P1021 (kEpiAdd, e rows 16-byte aligned): the same for h + e
  int gm;          // token tiles a raster group (GM; P1022: all of them)
};

// the token half's two warps (named barriers 1 / 2 by immediate: a barrier id in a register makes ptxas reserve all
// 16, one CTA per SM)
__device__ __forceinline__ void pair_sync(int wt) {
  if (wt == 0) asm volatile("bar.sync 1, 64;\n" ::: "memory");
  else asm volatile("bar.sync 2, 64;\n" ::: "memory");
}

// ILV (P1024): the stage's copies after each k32 step's operand reads (weights after the first, tokens after the
// second), the group committed at the stage's end — the operand reads no longer queue behind 8 copies a thread
template <bool F32, int S, bool ILV = false>
__global__ void __launch_bounds__(NTH, 2) k_tile(Args a) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp & 1, wt = warp >> 1;  // the warp's 64 weight rows / 64 tokens of the tile
  const int z = S > 1 ? int(blockIdx.x % S) : 0;
  const int tile = blockIdx.x / S;
  const int per = a.gm * a.NT, grp = tile / per, fm = grp * a.gm, gm = min(a.MT - fm, a.gm);
  const int rem = tile - grp * per, mt = fm + rem % gm, nt = rem / gm;
  const int T0 = nt * (BN / 16), r0 = nt * BN, t0 = mt * BM;
  const int KB = a.k >> 5, KG = a.k >> 7, sld = a.ld >> 7;
  const int nks = KB / S, kb0 = z * nks, nst = nks >> 1;  // this CTA's chain: k32 blocks kb0 … kb0 + nks − 1
  const int kgrp = r0 / a.rows_per_group;
  const uint8_t* xq = a.xq + kgrp * a.gx;
  const uint8_t* xs = a.xs + kgrp * a.gs;

  // copy assignments: weight chunk p = tid + 128·i (tile p >> 6, 16 B (p & 63) of its 1 KB), token chunk p = tid + 128·i
  // (token p >> 2, 16-B chunk p & 3, stored swizzled)
  const int atl = tid >> 6;  // + 2i
  const uint8_t* asrc = a.w + ((size_t)(T0 + atl) * KB + kb0) * 512 + (tid & 63) * 16;
  const size_t astep = (size_t)2 * KB * 512;
  const int brow = tid >> 2, bc = tid & 3;  // + 32i
  const uint8_t* bsrc = xq + (size_t)(t0 + brow) * a.ld + kb0 * 32 + bc * 16;
  const uint32_t bdst = brow * KS + ((bc ^ ((brow >> 1) & 3)) << 4);
  auto load_a = [&](int st, int buf) {
    uint8_t* sa = sm + buf * STAGE;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const bool ok = T0 + atl + 2 * i < a.tiles;
      cp16(sa + (tid + 128 * i) * 16, ok ? asrc + i * astep + st * 1024 : a.w, ok);
    }
  };
  auto load_b = [&](int st, int buf) {
    uint8_t* sb = sm + buf * STAGE + AST;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const bool ok = t0 + brow + 32 * i < a.M;
      cp16(sb + bdst + i * 32 * KS, ok ? bsrc + (size_t)i * 32 * a.ld + st * KS : a.xq, ok);
    }
  };
  // scales: 32-bit words of 4 k128 groups (chains start at multiples of 16 k32 blocks) — a 512-k block's words of the
  // 8 weight tiles and 128 tokens staged in shared memory (one buffer: each warp copies its words to registers at the
  // block's first stage, the next block's words are requested one stage later, landing ≥ 5 stages before use)
  const int kw0 = kb0 >> 4;
  uint32_t* sca = reinterpret_cast<uint32_t*>(sm + ST * STAGE);  // [8 tiles]
  uint32_t* scb = sca + BN / 16;                                  // [128 tokens]
  auto load_sa = [&](int kw) {
    if (tid < BN / 16) {
      const bool ok = T0 + tid < a.tiles;
      cp4(sca + tid, ok ? a.ws + (size_t)(T0 + tid) * KG + (kw0 + kw) * 4 : a.ws, ok);
    }
  };
  auto load_sb = [&](int kw) {
    const bool ok = t0 + tid < a.M;
    cp4(scb + tid, ok ? xs + (size_t)(t0 + tid) * sld + (kw0 + kw) * 4 : a.xs, ok);
  };
  uint32_t wa[MI], wb[NJ];

  // prologue: the weights' first stages and scales (constant) before griddepcontrol.wait, the activation after
#pragma unroll
  for (int s = 0; s < ST - 1; s++)
    if (s < nst) load_a(s, s);
  load_sa(0);
  if (!a.late) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  load_sb(0);
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    if (s < nst) load_b(s, s);
    cp_commit();
  }
  asm volatile("griddepcontrol.launch_dependents;\n" :::);

  float acc[MI][NJ][4];
#pragma unroll
  for (int i = 0; i < MI; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  const int aoff = (wr * MI) * 1024 + lane * 16;  // + i·1024 + kk·512
  // ldmatrix: lane → matrix lane >> 3 (0: tile j lo, 1: tile j hi, 2: tile j+1 lo, 3: tile j+1 hi), row lane & 7
  const int lrow = wt * 64 + ((lane >> 4) << 3) + (lane & 7), lhi = (lane >> 3) & 1;
  for (int st = 0; st < nst; st++) {
    cp_wait<ST - 2>();
    __syncthreads();  // stage st landed for everyone; buffer (st − 1) % ST is free
    if ((st & 7) == 0) {  // a new 512-k block: its scale words to registers
#pragma unroll
      for (int i = 0; i < MI; i++) wa[i] = sca[4 * wr + i];
#pragma unroll
      for (int j = 0; j < NJ; j++) wb[j] = scb[64 * wt + 8 * j + g];
    } else if ((st & 7) == 1 && st + 7 < nst) {  // every warp has its words: request the next block's
      load_sa((st >> 3) + 1), load_sb((st >> 3) + 1);
    }
    if constexpr (!ILV) {
      if (st + ST - 1 < nst) load_a(st + ST - 1, (st + ST - 1) % ST), load_b(st + ST - 1, (st + ST - 1) % ST);
      cp_commit();
    }
    const uint8_t* sa = sm + (st % ST) * STAGE;
    const uint8_t* sb = sa + AST;
    const int sh = 8 * ((st >> 1) & 3);  // this stage's k128 group within the word
    uint32_t sfa[MI], sfb[NJ];
#pragma unroll
    for (int i = 0; i < MI; i++) sfa[i] = (wa[i] >> sh) & 0xFFu;
#pragma unroll
    for (int j = 0; j < NJ; j++) sfb[j] = (wb[j] >> sh) & 0xFFu;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint4 A[MI];
#pragma unroll
      for (int i = 0; i < MI; i++) A[i] = *reinterpret_cast<const uint4*>(sa + aoff + i * 1024 + kk * 512);
      uint32_t B[NJ][2];
#pragma unroll
      for (int jj = 0; jj < NJ; jj += 2) {
        const int r = lrow + jj * 8, c = kk * 2 + lhi;
        ldsm_x4(B[jj][0], B[jj][1], B[jj + 1][0], B[jj + 1][1], sb + r * KS + ((c ^ ((r >> 1) & 3)) << 4));
      }
      if constexpr (ILV)
        if (st + ST - 1 < nst) {
          if (kk == 0) load_a(st + ST - 1, (st + ST - 1) % ST);
          else load_b(st + ST - 1, (st + ST - 1) % ST);
        }
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int i = 0; i < MI; i++)
          mma_mx(acc[i][j], A[i].x, A[i].y, A[i].z, A[i].w, B[j][0], B[j][1], sfa[i], sfb[j]);
    }
    if constexpr (ILV) cp_commit();
  }
  cp_wait<0>();
  __syncthreads();
  // P1009: a sibling GEMM on the previous one's activation (nothing of it read or written) ran its main loop under the
  // previous GEMM's last wave; it waits here, before its first write, so it cannot complete before its predecessor
  if (a.late) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // P1020 (mqs) / P1021 (eas): the epilogue's operand e (kEpiMulQ: ⊙, kEpiAdd: +) — an owner warp's 64 tokens × 64
  // rows of it copied into its own staging tile now (the pipeline is drained; the copies land under the split
  // exchange), instead of global loads in the epilogue's dependent passes
  const bool mqs = !F32 && a.mqs, eas = !F32 && a.eas;
  if ((mqs || eas) && (S == 1 || (S == 2 ? wt : warp) == z)) {
    bf16* Pe = reinterpret_cast<bf16*>(sm) + warp * 64 * PW;
    const int c = lane & 7, r = r0 + 64 * wr + 8 * c;
#pragma unroll
    for (int it = 0; it < 16; it++) {
      const int tl = 4 * it + (lane >> 3), m = t0 + 64 * wt + tl;
      const bool ok = r < a.n && m < a.M;
      cp16(Pe + tl * PW + 8 * c, ok ? a.e + (size_t)m * a.lde + r : a.e, ok);  // (zeros outside: v = 0)
    }
    cp_commit();
  }

  if constexpr (S > 1) {  // the cluster's chains → each owner warp: p0 + p1 + … in split order
    // owner of warp w's subtile: S = 2 — rank w >> 1 (token half), S = 4 — rank w. The other ranks' warps w write their
    // partials to the workspace (L2: [tile][warp w][slot][16 KB], slot = rank − (rank > owner)), one cluster barrier
    // (release / acquire at cluster scope), the owner reads them back and drops the lines from L2 (discard: no DRAM
    // write-back).
    const int orank = S == 2 ? wt : warp;
    const bool own = orank == z;
    float4* part = reinterpret_cast<float4*>(a.ws32) + ((size_t)tile * 4 + warp) * (S - 1) * (kWarpPart / 4) + lane;
    if (!own) {
      float4* d = part + (z < orank ? z : z - 1) * (kWarpPart / 4);
#pragma unroll
      for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
          __stcg(d + (i * NJ + j) * 32, make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
    }
    cg::this_cluster().sync();  // partials in L2
    if (!own) return;
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        const int o = (i * NJ + j) * 32;
        float* c = acc[i][j];
        float4 v[S - 1];
#pragma unroll
        for (int u = 0; u < S - 1; u++) v[u] = __ldcg(part + u * (kWarpPart / 4) + o);
        if (z > 0) {  // pre = p0 + … + p_{z−1} (slots 0 … z − 1), then pre + p_z
          float4 pre = v[0];
#pragma unroll
          for (int u = 1; u < S - 1; u++)
            if (u < z) pre.x += v[u].x, pre.y += v[u].y, pre.z += v[u].z, pre.w += v[u].w;
          c[0] = pre.x + c[0], c[1] = pre.y + c[1], c[2] = pre.z + c[2], c[3] = pre.w + c[3];
        }
#pragma unroll
        for (int u = 0; u < S - 1; u++)  // ranks after z: slots z … S − 2
          if (u >= z) c[0] += v[u].x, c[1] += v[u].y, c[2] += v[u].z, c[3] += v[u].w;
      }
    // the lines are dead: drop them from L2 without a write-back (128-B lines, 4 per lane per slot; read by other
    // lanes of the warp: __syncwarp orders those reads first)
    __syncwarp();
#pragma unroll
    for (int u = 0; u < S - 1; u++) {
      const char* base = reinterpret_cast<const char*>(part - lane + u * (kWarpPart / 4));
#pragma unroll
      for (int l = 0; l < 4; l++)
        asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(base + (lane * 4 + l) * 128) : "memory");
    }
  }

  // ---- epilogue: this warp's 64 rows × 64 tokens ----
  const int rw = r0 + 64 * wr, tw = t0 + 64 * wt;
  if constexpr (F32) {
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int r = rw + i * 16 + g + (e >> 1) * 8, m = tw + j * 8 + 2 * t + (e & 1);
          if (r < a.n && m < a.M) static_cast<float*>(a.y)[(size_t)m * a.ldy + r] = acc[i][j][e];
        }
    return;
  } else {
    bf16* Ps = reinterpret_cast<bf16*>(sm) + warp * 64 * PW;  // [64 tokens][PW]
    if (mqs || eas) {  // P1020 / P1021: v = bf16(h ⊙ e) / bf16(h + e) over the staged e, in place (each element read
      cp_wait<0>();    // and written by its own lane)
      __syncwarp();    // every lane's copies landed
#pragma unroll
      for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            bf16* p = Ps + (j * 8 + 2 * t + (e & 1)) * PW + i * 16 + g + (e >> 1) * 8;
            const float h = bf16r(acc[i][j][e]), ev = __bfloat162float(*p);
            *p = __float2bfloat16_rn(mqs ? h * ev : h + ev);
          }
    } else {
#pragma unroll
      for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const int rr = i * 16 + g, tt = j * 8 + 2 * t;
          Ps[tt * PW + rr] = __float2bfloat16_rn(acc[i][j][0]);
          Ps[(tt + 1) * PW + rr] = __float2bfloat16_rn(acc[i][j][1]);
          Ps[tt * PW + rr + 8] = __float2bfloat16_rn(acc[i][j][2]);
          Ps[(tt + 1) * PW + rr + 8] = __float2bfloat16_rn(acc[i][j][3]);
        }
    }
    __syncwarp();
    const int c = lane & 7, r = rw + 8 * c;  // lane: 8 consecutive rows (16 B) of token 4·it + (lane >> 3)
    const bool rok = r < a.n;
    float* am = reinterpret_cast<float*>(sm + 4 * 64 * PW * 2) + (wt * 2) * 64;  // kEpiMulQ: [wr][64 tokens] amax
    if (a.epi == kEpiMulQ) {  // pass 1: this warp's 64-row amax of bf16(h ⊙ e) per token, swapped with the partner
#pragma unroll 4
      for (int it = 0; it < 16; it++) {
        const int tl = 4 * it + (lane >> 3), m = tw + tl;
        const uint4 hv = *reinterpret_cast<const uint4*>(Ps + tl * PW + 8 * c);
        float mx = 0.f;
        if (mqs) {  // v staged (0 outside the rows / tokens)
          const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
          for (int u = 0; u < 4; u++) mx = fmaxf(mx, fmaxf(fabsf(bf16_lo(hw[u])), fabsf(bf16_hi(hw[u]))));
        } else if (m < a.M && rok) {
          const uint4 ev = *reinterpret_cast<const uint4*>(a.e + (size_t)m * a.lde + r);  // (evec checked on the host)
          const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w}, ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
          for (int u = 0; u < 4; u++)
            mx = fmaxf(mx, fmaxf(fabsf(bf16r(bf16_lo(hw[u]) * bf16_lo(ew[u]))),
                                 fabsf(bf16r(bf16_hi(hw[u]) * bf16_hi(ew[u])))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        if (c == 0) am[wr * 64 + tl] = mx;
      }
      pair_sync(wt);
    }
#pragma unroll 2
    for (int it = 0; it < 16; it++) {
      const int tl = 4 * it + (lane >> 3), m = tw + tl;
      const bool ok = m < a.M && rok;
      uint4 hv = *reinterpret_cast<const uint4*>(Ps + tl * PW + 8 * c);
      if (a.epi == kEpiSigmoid) {
        bf16* h = reinterpret_cast<bf16*>(&hv);
#pragma unroll
        for (int u = 0; u < 8; u++) h[u] = ops::sigmoid_bf16(h[u]);
      } else if (a.epi == kEpiAdd && !eas) {  // (P1021: added in the staging)
        uint4 ev = make_uint4(0, 0, 0, 0);
        if (ok) {
          if (a.evec) {
            ev = *reinterpret_cast<const uint4*>(a.e + (size_t)m * a.lde + r);
          } else {
            bf16* ep = reinterpret_cast<bf16*>(&ev);
#pragma unroll
            for (int u = 0; u < 8; u++) ep[u] = a.e[(size_t)m * a.lde + r + u];
          }
        }
        bf16* h = reinterpret_cast<bf16*>(&hv);
        const bf16* ep = reinterpret_cast<const bf16*>(&ev);
#pragma unroll
        for (int u = 0; u < 8; u++) h[u] = __float2bfloat16_rn(__bfloat162float(h[u]) + __bfloat162float(ep[u]));
      } else if (a.epi == kEpiQ32) {  // h stays; its MXFP8 copy: amax over the 32 rows of lanes 4k … 4k + 3
        const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
        float f[8], mx = 0.f;
#pragma unroll
        for (int u = 0; u < 4; u++) f[2 * u] = bf16_lo(hw[u]), f[2 * u + 1] = bf16_hi(hw[u]);
#pragma unroll
        for (int u = 0; u < 8; u++) mx = fmaxf(mx, fabsf(f[u]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const uint32_t ex = act_scale_e8(mx, 1e-10f);
        uint32_t qw[2] = {0, 0};
#pragma unroll
        for (int u = 0; u < 8; u++) qw[u >> 2] |= quant_e4m3(f[u], ex) << (8 * (u & 3));
        if (ok) {
          *reinterpret_cast<uint2*>(a.q + (size_t)m * a.ldq + r) = make_uint2(qw[0], qw[1]);
          if ((c & 3) == 0) a.qs[(size_t)m * (a.ldq / 32) + r / 32] = uint8_t(ex);
        }
      } else if (a.epi == kEpiMulQ) {  // v = bf16(h ⊙ e), quantized over the 128 rows of the warp pair
        float f[8];
        if (ok) {
          const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
          if (mqs) {  // (v staged)
#pragma unroll
            for (int u = 0; u < 4; u++) f[2 * u] = bf16_lo(hw[u]), f[2 * u + 1] = bf16_hi(hw[u]);
          } else {
            const uint4 ev = *reinterpret_cast<const uint4*>(a.e + (size_t)m * a.lde + r);
            const uint32_t ew[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
            for (int u = 0; u < 4; u++)
              f[2 * u] = bf16r(bf16_lo(hw[u]) * bf16_lo(ew[u])),
              f[2 * u + 1] = bf16r(bf16_hi(hw[u]) * bf16_hi(ew[u]));
          }
          const uint32_t ex = act_scale_e8(fmaxf(am[tl], am[64 + tl]), 1e-10f);
          uint32_t qw[2] = {0, 0};
#pragma unroll
          for (int u = 0; u < 8; u++) qw[u >> 2] |= quant_e4m3(f[u], ex) << (8 * (u & 3));
          *reinterpret_cast<uint2*>(a.q + (size_t)m * a.ldq + r) = make_uint2(qw[0], qw[1]);
          if (wr == 0 && c == 0) a.qs[(size_t)m * (a.ldq / 128) + r / 128] = uint8_t(ex);
        }
        if (!a.y) continue;
      }
      if (!ok) continue;
      bf16* dst = static_cast<bf16*>(a.y) + (size_t)m * a.ldy + r;
      if (a.vec) {
        *reinterpret_cast<uint4*>(dst) = hv;
      } else {
        const bf16* h = reinterpret_cast<const bf16*>(&hv);
#pragma unroll
        for (int u = 0; u < 8; u++) dst[u] = h[u];
      }
    }
  }
}

template <bool F32, int S, bool ILV = false>
void launch(const Args& a, cudaStream_t s, bool pdl) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_tile<F32, S, ILV>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(a.NT * a.MT * S));
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = S, at[na].val.clusterDim.y = 1, at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {  // P1003: may start while the previous kernel runs (waits in the kernel)
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_tile<F32, S, ILV>, a));
}

// workspace bytes for the split partials: (split − 1) × tiles × 64 KB — within ws_part(L, M) (= split × M × n × 4) when
// M and n fill their 128-tiles closely enough (checked)
inline size_t ws_bytes(const GemmLin& L, int M) {
  return L.split > 1 ? (size_t)(L.split - 1) * cdiv(L.n, BN) * cdiv(M, BM) * (BN * BM * 4) : 0;
}
// can this path run (L, M, activation, workspace)? M ≥ 256; split 1 or 2 with chains of whole 512-k words; a group
// of rows covers whole 128-row tiles; 16-byte activation rows and 4-byte scale words; split > 1: the workspace
inline bool ok(const GemmLin& L, int M, const XAct& x, long gx, long gs, const float* ws) {
  if (M < 256 || L.k % 512 || L.split > 2 || (L.k / 32 / L.split) % 16) return false;
  if (L.split > 1 && (!ws || reinterpret_cast<uintptr_t>(ws) % 128 || ws_bytes(L, M) > ws_part(L, M))) return false;
  if (L.groups > 1 && (L.n / L.groups) % BN) return false;
  if (x.ld % 512 || reinterpret_cast<uintptr_t>(x.q) % 16 || reinterpret_cast<uintptr_t>(x.s) % 4) return false;
  return gx % 16 == 0 && gs % 4 == 0;
}
// a plain GEMM (no P1008 epilogue / P1009 chain to keep) takes P1007 unless split 2 with K ≤ 1024 below 2048 rows: 8 stages
// a chain leave the L2 exchange too large a share (shared down 4096 × 1024: M = 512 / 1024 0.057 / 0.100 ms on P1001,
// 0.059 / 0.104 on P1007; M = 2048 / 4096 0.215 / 0.426 → 0.206 / 0.405)
inline bool prefer(const GemmLin& L, int M) { return !(L.split == 2 && L.k <= 1024 && M < 2048); }
// with P1008's epilogue op (bf16 out): kEpiQ32 needs n % 32, kEpiMulQ n % 128 (the 128-row group in one CTA), the
// ⊙ operand's rows 16-byte aligned. (gemm_e8.cuh takes kEpiMulQ only at M ≥ 2048: wo_a → o_proj measured 0.326 / 0.561
// → 0.346 / 0.585 ms at M = 512 / 1024 against P1007 + P1005's k_prep, 1.135 / 2.235 → 1.111 / 2.135 at 2048 / 4096 —
// the epilogue's e read by global loads in two dependent passes; P1020 stages e in shared memory and takes M ≥ 256.)
inline bool epi_ok(const GemmLin& L, int epi, const bf16* e, int lde) {
  if (epi == kEpiQ32) return L.n % 32 == 0;
  if (epi == kEpiMulQ)
    return L.n % 128 == 0 && reinterpret_cast<uintptr_t>(e) % 16 == 0 && (lde * 2) % 16 == 0;
  return epi == kEpiBf16 || epi == kEpiSigmoid || epi == kEpiAdd;
}

template <bool F32>
void forward(const GemmLin& L, const XAct& x, int M, void* y, int ldy, float* ws, cudaStream_t s, long gx, long gs,
             bool pdl, const GemmOut* o = nullptr, bool late = false, bool mulq = false, bool eadd = false,
             bool rall = false, bool ilv = false) {  // rall: P1022, ilv: P1024 (split 1)
  const size_t es = F32 ? 4 : 2;
  Args a{};
  a.w = L.w, a.ws = L.s, a.n = L.n, a.k = L.k, a.split = L.split, a.rows_per_group = L.n / L.groups;
  a.tiles = L.npad / 16, a.xq = x.q, a.xs = x.s, a.ld = x.ld, a.gx = gx, a.gs = gs, a.M = M;
  a.NT = cdiv(L.n, BN), a.MT = cdiv(M, BM), a.y = y, a.ldy = ldy, a.ws32 = ws, a.late = late;
  a.gm = rall ? a.MT : GM;  // P1022: one raster group (each weight tile read once from DRAM)
  a.vec = y && (ldy * es) % 16 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0;
  if (o && o->epi != kEpiBf16) {
    a.epi = o->epi, a.e = o->e, a.lde = o->lde, a.q = o->q, a.qs = static_cast<uint8_t*>(o->qs);
    a.ldq = o->ldq ? o->ldq : o->ldy;
    a.evec = o->e && reinterpret_cast<uintptr_t>(o->e) % 16 == 0 && (o->lde * 2) % 16 == 0;
    a.mqs = mulq && !F32 && a.epi == kEpiMulQ && !y;  // P1020 (the staging tile holds v, not h: no y beside it)
    a.eas = eadd && !F32 && a.epi == kEpiAdd && a.evec;  // P1021
  }
  if (L.split == 2) launch<F32, 2>(a, s, pdl);
  else if (ilv) launch<F32, 1, true>(a, s, pdl);
  else launch<F32, 1>(a, s, pdl);
}

}  // namespace tile

// seq — P1010 (e8_seq): the e8b GEMM for prefill (M ≥ 256) on weights uploaded with a K split (2 or 4), before
// tile / pf: a 128-row weight tile per CTA whose warps run the
// splits' chains one after the other over K in ascending order, the running sum in registers (P1001's scheme on P1007's
// tile mechanics) — no thread-block cluster, no workspace, no partial tiles through L2. P1005's epilogues (σ, + e, the
// MXFP8 copy) in its store as P1008 does in P1007's.
//
// Bitwise contract — every output element is the base kernel's: the same packed weights and 16-row tiles, the same MMA
// instruction with the same operands (swap-AB: weight tile = A, 8 tokens = B, the 128-block scale and the token's
// group scale as UE8M0), the k32 blocks of each K split (L.split, fixed at upload) chained in ascending order into one
// fp32 accumulator from 0, the splits summed v = p0, v += p1, … in split order (here: tot = p0 when chain 0 ends,
// tot += p_z when chain z ends — the same additions), the same bf16 / fp32 output rounding; the epilogues are
// ops::k_epi's expressions on the same bf16 values (P1008's code). Only the schedule differs:
//   · CTA tile 128 weight rows × BM tokens; warps 2 (rows) × WT (tokens), warp tile 64 × 32 (4 × 4 MMA tiles: each A
//     fragment used 4 times, each B fragment 4 times) — acc and the running sum (64 + 64 fp32) fit beside the
//     fragments, which a 64 × 64 warp tile's could not; configs (cfg_of, measured): C6 128 × 128 (8 warps, 1 CTA / SM,
//     P1007's L2 bytes per MMA) with 128-k stages for the long chains of split 4, C3 128 × 64 (4 warps, 2 CTAs / SM)
//     with 64-k stages for the short chains of split 2 (K ≤ 2048); the others stay selectable for tests;
//   · both operands through an ST-stage cp.async pipeline of KS k bytes (P1007's layouts: weights 8 tiles × KS / 32 k32
//     blocks as packed, tokens [BM][KS] XOR-swizzled for ldmatrix), scale words of 4 k128 groups staged per 512 k;
//   · programmatic launch (P1003): weights' first stages before griddepcontrol.wait, the activation after it (P1009's
//     late wait after the main loop for sibling GEMMs: no workspace, so any number of them chain); grouped raster.
// P1011 (e8_act_epi; kEpiActQ on a gate/up weight [gate n/2 ‖ up n/2], e.g. ERNIE's shared expert): a CTA computes
// the gate rows (warp row 0) and the up rows (warp row 1) of the same 64 columns; v = bf16(act(bf16 gate, bf16 up)) with
// k_prep's expression (the model's gated activation), the 128-column amax per token over the CTA pair of a 2-CTA
// cluster (each CTA's 64-column amax through DSMEM; max is order-free), act_scale_e8 / quant_e4m3 as the act quant —
// the down's FP8 activation, no bf16 gate/up.

namespace seq {
namespace cg = cooperative_groups;

constexpr int BN = 128, MI = 4, NJ = 4;  // weight rows; warp tile 4 m16 × 4 n8 tiles
constexpr int GM = 8;                     // token tiles per raster group
constexpr int PW = 72;                             // staged bf16 row of a warp's 64 weight rows (+8)

// WT warps along the tokens, ST stages of KS k bytes (64: 2 k32 blocks, 128: 4), MINB CTAs an SM
template <int WT_, int ST_, int MINB_, int KS_ = 64>
struct Cfg {
  static constexpr int WT = WT_, ST = ST_, MINB = MINB_, KS = KS_, KK = KS / 32;
  static constexpr int NW = 2 * WT, NTH = 32 * NW, BM = 32 * WT;  // warps, threads, tokens of the tile
  static constexpr int AST = BN * KS, BST = BM * KS, STAGE = AST + BST;
  static constexpr int SPB = 512 / KS;  // stages a 512-k block of scale words
  static constexpr int SCB = (BN / 16 + BM) * 4;  // a 512-k block of scale words: 8 tiles + BM tokens
  static constexpr int SMEM = ST * STAGE + SCB;
  static_assert(NW * 32 * PW * 2 <= ST * STAGE, "epilogue staging");
  static_assert((8 * KS) % NTH == 0 && (BM * KK * 2) % NTH == 0 && KS <= NTH && ST <= SPB, "copy split");
  __device__ static int swz(int r) { return KS == 64 ? (r >> 1) & 3 : r & 7; }  // the token rows' 16-B chunk XOR
};
// 0: 128 × 128, 4 stages, 1 CTA / SM · 1: 128 × 128, 6 stages · 2: 128 × 64, 3 stages, 2 CTAs / SM · 3: 128 × 64, 4 stages
// · 4: 128 × 128, 3 stages, persistent (one CTA an SM over the tiles, the epilogue staged in its own region)
// · 5: 128 × 64, 2 stages of 128 k, 2 CTAs / SM · 6: 128 × 128, 3 stages of 128 k, 1 CTA / SM
using C0 = Cfg<4, 4, 1>;
using C1 = Cfg<4, 6, 1>;
using C2 = Cfg<2, 3, 2>;
using C3 = Cfg<2, 4, 2>;
using C4 = Cfg<4, 3, 1>;
using C5 = Cfg<2, 2, 2, 128>;
using C6 = Cfg<4, 3, 1, 128>;
static_assert(C1::SMEM <= 101376 && C3::SMEM <= 50176 && C4::SMEM + C4::NW * 32 * PW * 2 <= 101376, "shared memory");
static_assert(C5::SMEM <= 50176 && C6::SMEM <= 101376, "shared memory");

// the gate (warp row 0) and up (row 1) warps of token quarter wt (P1011): named barriers 1–4 by immediate
__device__ __forceinline__ void pair_bar(int wt) {
  if (wt == 0) asm volatile("bar.sync 1, 64;\n" ::: "memory");
  else if (wt == 1) asm volatile("bar.sync 2, 64;\n" ::: "memory");
  else if (wt == 2) asm volatile("bar.sync 3, 64;\n" ::: "memory");
  else asm volatile("bar.sync 4, 64;\n" ::: "memory");
}

struct Args {
  const uint8_t* w;
  const uint8_t* ws;
  int n, k, split, rows_per_group, tiles;  // tiles = npad / 16
  const uint8_t* xq;
  const uint8_t* xs;
  int ld;
  long gx, gs;
  int M, NT, MT;  // NT weight-row tiles of 128, MT token tiles of BM
  void* y;
  int ldy;
  int epi;        // F8Epi (kEpiBf16, kEpiSigmoid, kEpiAdd, kEpiQ32)
  const bf16* e;  // kEpiAdd: + e
  int lde;
  uint8_t* q;     // kEpiQ32: e4m3 [M][ldq], scales [M][ldq / 32]
  uint8_t* qs;
  int ldq;
  bool vec, evec;  // y / e rows 16-byte aligned
  bool late;       // P1009: griddepcontrol.wait after the main loop instead of before the activation
  bool actq;       // P1011 kEpiActQ: rows [0, n/2) gate, [n/2, n) up; NT = blocks of 64 activation columns, CTA pairs
};

// PER (persistent): gridDim.x ≤ the tiles; a CTA takes tiles blockIdx.x, + gridDim.x, … and issues the next tile's
// pipeline fill (weights, scales, activation) right after its main loop, under the epilogue (staged in its own region)
// ILV (P1024): the stage's copies after each k32 step's operand reads (weights after the first, tokens after the
// second), the group committed at the stage's end (tile's ILV)
template <class C, bool F32, bool PER, bool ILV = false>
__global__ void __launch_bounds__(C::NTH, C::MINB) k_seq(Args a) {
  constexpr int NTH = C::NTH, BM = C::BM, ST = C::ST, STAGE = C::STAGE, KS = C::KS, KK = C::KK, AST = C::AST;
  constexpr int SPB = C::SPB, CPR = KS / 16;                   // stages a scale block; 16-B chunks a token row
  constexpr int AN = 8 * KS / NTH, BNC = BM * CPR / NTH;       // 16-B copies a thread and stage: weights, tokens
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wr = warp & 1, wt = warp >> 1;  // the warp's 64 weight rows / 32 tokens of the tile
  const int KB = a.k >> 5, KG = a.k >> 7, sld = a.ld >> 7;
  const int nst = KB / KK, sch = (KB / a.split) / KK;  // stages; stages a chain
  const int ntile = a.NT * a.MT;
  int tile = blockIdx.x;
  // the loads' tile (the next one's from the end of a main loop on): the 16-row weight tiles of warp row 0 from Tg, of
  // warp row 1 from Tu (Tg + 4; P1011: the up rows of the same columns), first token t0
  int Tg, Tu, t0;
  const uint8_t *xq, *xs;
  auto at_tile = [&](int tl, int& r0_, int& t0_) {  // r0_: first weight row (P1011: first activation column)
    const int h = a.actq ? tl & 1 : 0, pr = a.actq ? tl >> 1 : tl, NTp = a.actq ? a.NT >> 1 : a.NT;
    const int per = GM * NTp, grp = pr / per, fm = grp * GM, gm = min(a.MT - fm, GM);
    const int rem = pr - grp * per, mt = fm + rem % gm, np = rem / gm;
    r0_ = a.actq ? (2 * np + h) * 64 : np * BN, t0_ = mt * BM;
  };
  auto set_tile = [&](int tl) {
    int r0_;
    at_tile(tl, r0_, t0);
    Tg = r0_ / 16, Tu = a.actq ? (a.n / 2 + r0_) / 16 : Tg + 4;
    const int kgrp = r0_ / a.rows_per_group;
    xq = a.xq + kgrp * a.gx, xs = a.xs + kgrp * a.gs;
  };
  auto gtile = [&](int tl) { return tl < 4 ? Tg + tl : Tu + tl - 4; };  // the CTA's weight tile tl (0–7)
  set_tile(tile);

  // copy assignments: weight chunk p = tid + NTH·i (tile p / KS, 16 B (p % KS) of its KS·16 bytes: KK k32 blocks as
  // packed), token chunk p = tid + NTH·i (token p / CPR, 16-B chunk p % CPR, stored swizzled)
  const int atl = tid / KS;  // + (NTH / KS)·i
  const size_t astep = (size_t)(NTH / KS) * KB * 512;
  const int brow = tid / CPR, bc = tid % CPR;  // + (NTH / CPR)·i
  const uint32_t bdst = brow * KS + ((bc ^ C::swz(brow)) << 4);
  auto load_a = [&](int st, int buf) {
    uint8_t* sa = sm + buf * STAGE;
#pragma unroll
    for (int i = 0; i < AN; i++) {
      const int T = gtile(atl + (NTH / KS) * i);
      const bool ok = T < a.tiles;
      cp16(sa + (tid + NTH * i) * 16, ok ? a.w + ((size_t)T * KB * 32 + st * KS + tid % KS) * 16 : a.w, ok);
    }
  };
  auto load_b = [&](int st, int buf) {
    uint8_t* sb = sm + buf * STAGE + AST;
    const uint8_t* bsrc = xq + (size_t)(t0 + brow) * a.ld + bc * 16;
#pragma unroll
    for (int i = 0; i < BNC; i++) {
      const bool ok = t0 + brow + (NTH / CPR) * i < a.M;
      cp16(sb + bdst + i * (NTH / CPR) * KS, ok ? bsrc + (size_t)i * (NTH / CPR) * a.ld + st * KS : a.xq, ok);
    }
  };
  // scales: 32-bit words of 4 k128 groups — a 512-k block's words of the 8 weight tiles and BM tokens in shared memory
  // (one buffer: each warp copies its words to registers at the block's first stage, the next block's words are
  // requested one stage later, landing ≥ 8 − ST + 1 stages before use)
  uint32_t* sca = reinterpret_cast<uint32_t*>(sm + ST * STAGE);  // [8 tiles]
  uint32_t* scb = sca + BN / 16;                                  // [BM tokens]
  auto load_sa = [&](int kw) {
    if (tid < BN / 16) {
      const int T = gtile(tid);
      const bool ok = T < a.tiles;
      cp4(sca + tid, ok ? a.ws + (size_t)T * KG + kw * 4 : a.ws, ok);
    }
  };
  auto load_sb = [&](int kw) {
    if (tid < BM) {
      const bool ok = t0 + tid < a.M;
      cp4(scb + tid, ok ? xs + (size_t)(t0 + tid) * sld + kw * 4 : a.xs, ok);
    }
  };
  uint32_t wa[MI], wb[NJ];

  // prologue: the weights' first stages and scales (constant) before griddepcontrol.wait, the activation after
#pragma unroll
  for (int s = 0; s < ST - 1; s++)
    if (s < nst) load_a(s, s);
  load_sa(0);
  if (!a.late) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  load_sb(0);
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    if (s < nst) load_b(s, s);
    cp_commit();
  }
  asm volatile("griddepcontrol.launch_dependents;\n" :::);

  const int aoff = (wr * MI) * (KS * 16) + lane * 16;  // + i·KS·16 + kk·512
  // ldmatrix: lane → matrix lane >> 3 (0: tile j lo, 1: tile j hi, 2: tile j+1 lo, 3: tile j+1 hi), row lane & 7
  const int lrow = wt * 32 + ((lane >> 4) << 3) + (lane & 7), lhi = (lane >> 3) & 1;
  bool first = true;
  for (;;) {
    float acc[MI][NJ][4], tot[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
      for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f, tot[i][j][e] = 0.f;
    int left = sch, chain = 0;
    for (int st = 0; st < nst; st++) {
      cp_wait<ST - 2>();
      __syncthreads();  // stage st landed for everyone; buffer (st − 1) % ST is free
      if (st % SPB == 0) {  // a new 512-k block: its scale words to registers
#pragma unroll
        for (int i = 0; i < MI; i++) wa[i] = sca[4 * wr + i];
#pragma unroll
        for (int j = 0; j < NJ; j++) wb[j] = scb[32 * wt + 8 * j + g];
      } else if (st % SPB == 1 && st + SPB - 1 < nst) {  // every warp has its words: request the next block's
        load_sa(st / SPB + 1), load_sb(st / SPB + 1);
      }
      if constexpr (!ILV) {
        if (st + ST - 1 < nst) load_a(st + ST - 1, (st + ST - 1) % ST), load_b(st + ST - 1, (st + ST - 1) % ST);
        cp_commit();
      }
      const uint8_t* sa = sm + (st % ST) * STAGE;
      const uint8_t* sb = sa + AST;
      const int sh = 8 * ((st * KS / 128) & 3);  // this stage's k128 group within the word (KS = 64: 2 stages a group)
      uint32_t sfa[MI], sfb[NJ];
#pragma unroll
      for (int i = 0; i < MI; i++) sfa[i] = (wa[i] >> sh) & 0xFFu;
#pragma unroll
      for (int j = 0; j < NJ; j++) sfb[j] = (wb[j] >> sh) & 0xFFu;
#pragma unroll
      for (int kk = 0; kk < KK; kk++) {
        uint4 A[MI];
#pragma unroll
        for (int i = 0; i < MI; i++) A[i] = *reinterpret_cast<const uint4*>(sa + aoff + i * (KS * 16) + kk * 512);
        uint32_t B[NJ][2];
#pragma unroll
        for (int jj = 0; jj < NJ; jj += 2) {
          const int r = lrow + jj * 8, c = kk * 2 + lhi;
          ldsm_x4(B[jj][0], B[jj][1], B[jj + 1][0], B[jj + 1][1], sb + r * KS + ((c ^ C::swz(r)) << 4));
        }
        if constexpr (ILV)
          if (kk < 2 && st + ST - 1 < nst) {
            if (kk == 0) load_a(st + ST - 1, (st + ST - 1) % ST);
            else load_b(st + ST - 1, (st + ST - 1) % ST);
          }
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int i = 0; i < MI; i++)
            mma_mx(acc[i][j], A[i].x, A[i].y, A[i].z, A[i].w, B[j][0], B[j][1], sfa[i], sfb[j]);
      }
      if constexpr (ILV) cp_commit();
      if (--left == 0) {  // a split's chain ends: into the running sum in split order (v = p0, v += p1, …)
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
              tot[i][j][e] = chain ? tot[i][j][e] + acc[i][j][e] : acc[i][j][e];
              acc[i][j][e] = 0.f;
            }
        left = sch, chain++;
      }
    }
    cp_wait<0>();
    __syncthreads();  // every warp is past the pipeline and the scale words: both free
    if (a.late && first) asm volatile("griddepcontrol.wait;\n" ::: "memory");  // P1009 (see tile)
    first = false;
    int r0, tc;  // this tile's first weight row / token
    at_tile(tile, r0, tc);
    const int next = PER ? tile + int(gridDim.x) : ntile;
    if (next < ntile) {  // PER: the next tile's fill under this epilogue
      set_tile(next);
#pragma unroll
      for (int s = 0; s < ST - 1; s++)
        if (s < nst) load_a(s, s);
      load_sa(0), load_sb(0);
#pragma unroll
      for (int s = 0; s < ST - 1; s++) {
        if (s < nst) load_b(s, s);
        cp_commit();
      }
    }

    // ---- epilogue: this warp's 64 rows × 32 tokens ----
    const int rw = r0 + 64 * wr, tw = tc + 32 * wt;
    if constexpr (F32) {
#pragma unroll
      for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const int r = rw + i * 16 + g + (e >> 1) * 8, m = tw + j * 8 + 2 * t + (e & 1);
            if (r < a.n && m < a.M) static_cast<float*>(a.y)[(size_t)m * a.ldy + r] = tot[i][j][e];
          }
    } else {
      // [32 tokens][PW]: PER in its own region (the pipeline is filling), else over the drained pipeline
      bf16* Ps = reinterpret_cast<bf16*>(sm + (PER ? ST * STAGE + C::SCB : 0)) + warp * 32 * PW;
#pragma unroll
      for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const int rr = i * 16 + g, tt = j * 8 + 2 * t;
          Ps[tt * PW + rr] = __float2bfloat16_rn(tot[i][j][0]);
          Ps[(tt + 1) * PW + rr] = __float2bfloat16_rn(tot[i][j][1]);
          Ps[tt * PW + rr + 8] = __float2bfloat16_rn(tot[i][j][2]);
          Ps[(tt + 1) * PW + rr + 8] = __float2bfloat16_rn(tot[i][j][3]);
        }
      __syncwarp();
      if (a.actq) {  // P1011 kEpiActQ: v = bf16(act(gate, up)) (k_prep's), its FP8 copy over 128 columns
        // warp row 0 holds the gate, row 1 the up values of the same 64 columns: the pair splits the 32 tokens; each
        // CTA's 64-column amax per token, the cluster partner's (the other 64 columns of the group) through DSMEM
        float* am = reinterpret_cast<float*>(sm + C::SMEM + (PER ? C::NW * 32 * PW * 2 : 0));  // [BM tokens]
        pair_bar(wt);
        const bf16* Pg = reinterpret_cast<const bf16*>(sm + (PER ? ST * STAGE + C::SCB : 0)) + (2 * wt) * 32 * PW;
        const bf16* Pu = Pg + 32 * PW;
        const int c = lane & 7;
        float v[4][8];
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int tl = 16 * wr + 4 * it + (lane >> 3);
          const uint4 gv = *reinterpret_cast<const uint4*>(Pg + tl * PW + 8 * c);
          const uint4 uv = *reinterpret_cast<const uint4*>(Pu + tl * PW + 8 * c);
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w}, uw[4] = {uv.x, uv.y, uv.z, uv.w};
          float mx = 0.f;
#pragma unroll
          for (int u = 0; u < 4; u++) {
            v[it][2 * u] = bf16r(GemmHooks::act(bf16_lo(gw[u]), bf16_lo(uw[u])));
            v[it][2 * u + 1] = bf16r(GemmHooks::act(bf16_hi(gw[u]), bf16_hi(uw[u])));
          }
#pragma unroll
          for (int u = 0; u < 8; u++) mx = fmaxf(mx, fabsf(v[it][u]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
          if (c == 0) am[32 * wt + tl] = mx;
        }
        cg::cluster_group cl = cg::this_cluster();
        cl.sync();  // both CTAs' amax written
        const float* pam = cl.map_shared_rank(am, int(cl.block_rank()) ^ 1);
#pragma unroll
        for (int it = 0; it < 4; it++) {
          const int tl = 16 * wr + 4 * it + (lane >> 3), m = tw + tl;
          const uint32_t ex = act_scale_e8(fmaxf(am[32 * wt + tl], pam[32 * wt + tl]), 1e-10f);
          uint32_t qw[2] = {0, 0};
#pragma unroll
          for (int u = 0; u < 8; u++) qw[u >> 2] |= quant_e4m3(v[it][u], ex) << (8 * (u & 3));
          if (m < a.M) {
            *reinterpret_cast<uint2*>(a.q + (size_t)m * a.ldq + r0 + 8 * c) = make_uint2(qw[0], qw[1]);
            if (c == 0 && (r0 & 64) == 0) a.qs[(size_t)m * (a.ldq / 128) + r0 / 128] = uint8_t(ex);
          }
        }
        cl.sync();  // the partner has read this CTA's amax
        if (next >= ntile) return;
        tile = next;
        continue;
      }
      const int c = lane & 7, r = rw + 8 * c;  // lane: 8 consecutive rows (16 B) of token 4·it + (lane >> 3)
      const bool rok = r < a.n;
#pragma unroll 2
      for (int it = 0; it < 8; it++) {
        const int tl = 4 * it + (lane >> 3), m = tw + tl;
        const bool ok = m < a.M && rok;
        uint4 hv = *reinterpret_cast<const uint4*>(Ps + tl * PW + 8 * c);
        if (a.epi == kEpiSigmoid) {
          bf16* h = reinterpret_cast<bf16*>(&hv);
#pragma unroll
          for (int u = 0; u < 8; u++) h[u] = ops::sigmoid_bf16(h[u]);
        } else if (a.epi == kEpiAdd) {
          uint4 ev = make_uint4(0, 0, 0, 0);
          if (ok) {
            if (a.evec) {
              ev = *reinterpret_cast<const uint4*>(a.e + (size_t)m * a.lde + r);
            } else {
              bf16* ep = reinterpret_cast<bf16*>(&ev);
#pragma unroll
              for (int u = 0; u < 8; u++) ep[u] = a.e[(size_t)m * a.lde + r + u];
            }
          }
          bf16* h = reinterpret_cast<bf16*>(&hv);
          const bf16* ep = reinterpret_cast<const bf16*>(&ev);
#pragma unroll
          for (int u = 0; u < 8; u++) h[u] = __float2bfloat16_rn(__bfloat162float(h[u]) + __bfloat162float(ep[u]));
        } else if (a.epi == kEpiQ32) {  // h stays; its MXFP8 copy: amax over the 32 rows of lanes 4k … 4k + 3
          const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
          float f[8], mx = 0.f;
#pragma unroll
          for (int u = 0; u < 4; u++) f[2 * u] = bf16_lo(hw[u]), f[2 * u + 1] = bf16_hi(hw[u]);
#pragma unroll
          for (int u = 0; u < 8; u++) mx = fmaxf(mx, fabsf(f[u]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const uint32_t ex = act_scale_e8(mx, 1e-10f);
          uint32_t qw[2] = {0, 0};
#pragma unroll
          for (int u = 0; u < 8; u++) qw[u >> 2] |= quant_e4m3(f[u], ex) << (8 * (u & 3));
          if (ok) {
            *reinterpret_cast<uint2*>(a.q + (size_t)m * a.ldq + r) = make_uint2(qw[0], qw[1]);
            if ((c & 3) == 0) a.qs[(size_t)m * (a.ldq / 32) + r / 32] = uint8_t(ex);
          }
        }
        if (!ok) continue;
        bf16* dst = static_cast<bf16*>(a.y) + (size_t)m * a.ldy + r;
        if (a.vec) {
          *reinterpret_cast<uint4*>(dst) = hv;
        } else {
          const bf16* h = reinterpret_cast<const bf16*>(&hv);
#pragma unroll
          for (int u = 0; u < 8; u++) dst[u] = h[u];
        }
      }
      __syncwarp();  // PER: every lane's staged reads done before the next tile's writes
    }
    if (next >= ntile) return;
    tile = next;
  }
}

inline int sm_count() {
  static int n = 0;
  if (!n) {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  }
  return n;
}

template <class C, bool F32, bool PER, bool ILV = false>
void launch(Args a, cudaStream_t s, bool pdl) {
  constexpr int smem = C::SMEM + (PER ? C::NW * 32 * PW * 2 : 0) + C::BM * 4;  // + P1011's amax
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_seq<C, F32, PER, ILV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  a.MT = cdiv(a.M, C::BM);
  const int nt = a.NT * a.MT;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(PER ? std::min(nt, sm_count() * C::MINB) : nt));
  cfg.blockDim = dim3(C::NTH);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (a.actq) {  // P1011: the two CTAs of a 128-column group
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = 2, at[na].val.clusterDim.y = 1, at[na].val.clusterDim.z = 1;
    na++;
  }
  if (pdl) {  // P1003 (waits in the kernel)
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_seq<C, F32, PER, ILV>, a));
}

int g_cfg = -1;  // tests (gemm_test_e8): −1 the measured choice (cfg_of), else the config 0–4 for every shape

// can this path run (L, M, activation)? M ≥ 256; a K split (2 or 4) whose chains are whole stages; k a multiple of 512
// (scale words); a group of rows covers whole 128-row tiles; 16-byte activation rows and 4-byte scale words
inline bool ok(const GemmLin& L, int M, const XAct& x, long gx, long gs) {
  if (M < 256 || L.k % 512 || L.split < 2 || (L.k / 32 / L.split) % 4) return false;  // chains of whole stages
  if (L.groups > 1 && (L.n / L.groups) % BN) return false;
  if (x.ld % 512 || reinterpret_cast<uintptr_t>(x.q) % 16 || reinterpret_cast<uintptr_t>(x.s) % 4) return false;
  return gx % 16 == 0 && gs % 4 == 0;
}
// which config takes the shape (−1: none, P1007 / P1001 keep it) — measured at the 8192-row chunk's call sites
// (test_gemm.py --sites, isolated ms, current → this): split 4 → C6 (128 × 128, 128-k stages; q_down + kv M = 1024
// 0.109 → 0.100, fc1 + MXFP8 0.180 → 0.150, shared gate/up M = 2048 0.290 → 0.279 against P1001 — C3 0.106 / 0.152 /
// 0.284); split 2 with chains ≤ 1024 → C3 (128 × 64, 2 CTAs / SM; gate σ ×2 M = 1024 0.255 → 0.205, fc2 + shared
// 0.225 → 0.212, shared down alone M = 2048 0.166 → 0.154 against P1007's clusters — C6 0.209 / 0.179 / 0.167);
// split 2 with longer chains stays on P1007 (wo_a ×2 M = 1024 0.515 → 0.551 / 0.621 on C6 / C3), and so does a weight
// with a partial 128-row tile on P1001 (DSA q_a + kv_a, 1600 rows: M = 1024 0.139 → 0.143)
inline int cfg_of(const GemmLin& L, int M) {
  if (g_cfg >= 0) return g_cfg;
  (void)M;
  if (L.n % BN) return -1;
  if (L.split >= 4) return 6;
  return L.k / L.split <= 1024 ? 3 : -1;
}
inline bool epi_ok(const GemmLin& L, int epi, bool act_epi) {
  if (epi == kEpiQ32) return L.n % 32 == 0;
  if (epi == kEpiActQ) return act_epi && L.groups == 1 && L.n % 256 == 0;
  return epi == kEpiBf16 || epi == kEpiSigmoid || epi == kEpiAdd;
}

template <bool F32>
void forward(const GemmLin& L, const XAct& x, int M, void* y, int ldy, cudaStream_t s, long gx, long gs, bool pdl,
             const GemmOut* o = nullptr, bool late = false, int cfg = -1,
             bool ilv = false) {  // cfg: P900's pick, −1 cfg_of; ilv: P1024 (C3)
  const size_t es = F32 ? 4 : 2;
  const int c = cfg >= 0 ? cfg : cfg_of(L, M);
  Args a{};
  a.w = L.w, a.ws = L.s, a.n = L.n, a.k = L.k, a.split = L.split, a.rows_per_group = L.n / L.groups;
  a.tiles = L.npad / 16, a.xq = x.q, a.xs = x.s, a.ld = x.ld, a.gx = gx, a.gs = gs, a.M = M;
  a.NT = cdiv(L.n, BN), a.y = y, a.ldy = ldy, a.late = late;
  a.vec = y && (ldy * es) % 16 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0;
  if (o && o->epi != kEpiBf16) {
    a.epi = o->epi, a.e = o->e, a.lde = o->lde, a.q = o->q, a.qs = static_cast<uint8_t*>(o->qs);
    a.ldq = o->ldq ? o->ldq : o->ldy;
    a.evec = o->e && reinterpret_cast<uintptr_t>(o->e) % 16 == 0 && (o->lde * 2) % 16 == 0;
  }
  if (a.epi == kEpiActQ) {  // P1011: 64 activation columns (gate + up rows) a CTA, a 2-CTA cluster a 128-column group
    a.actq = true, a.NT = L.n / 2 / 64;
    if (F32) qlog::fail("gemm", "kEpiActQ has no fp32 output");
    switch (c) {  // (not the persistent config)
      case 0: return launch<C0, F32, false>(a, s, pdl);
      case 1: return launch<C1, F32, false>(a, s, pdl);
      case 2: return launch<C2, F32, false>(a, s, pdl);
      case 5: return launch<C5, F32, false>(a, s, pdl);
      case 6: return launch<C6, F32, false>(a, s, pdl);
      default: return launch<C3, F32, false>(a, s, pdl);
    }
  }
  switch (c) {
    case 1: return launch<C1, F32, false>(a, s, pdl);
    case 2: return launch<C2, F32, false>(a, s, pdl);
    case 3: return ilv ? launch<C3, F32, false, true>(a, s, pdl) : launch<C3, F32, false>(a, s, pdl);
    case 4: return launch<C4, F32, true>(a, s, pdl);
    case 5: return launch<C5, F32, false>(a, s, pdl);
    case 6: return launch<C6, F32, false>(a, s, pdl);
    default: return launch<C0, F32, false>(a, s, pdl);
  }
}

}  // namespace seq
}  // namespace ge8
}  // namespace PLUS_NS
