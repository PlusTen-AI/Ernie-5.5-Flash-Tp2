// gemm_pf.cuh — the prefill-kind kernel of the GEMM skeleton (gemm.h), any format policy P (gemm_fmt.cuh). Included
// by gemm_impl.cuh. Ported from ERNIE f8 P1001 / P1007–P1009 / P1010 / P1011 (128-row weight tiles of 64 × 32 warp tiles, a
// 3-stage cp.async pipeline of both operands, weights before griddepcontrol.wait, the late wait of chained GEMMs,
// grouped raster, epilogues in the store, the SwiGLU + next quantization in the gate/up store) and generalized by the
// policy; the 256 × 64 tile holds 128 SwiGLU features so the next quantization's 128-group is CTA-local (no cluster).
//
// Arithmetic (gemm.h, prefill kind): every output element is one chain over all K, no K split — mxfp8_a8: the k32
// blocks in ascending k straight into acc from 0; fp8b: 128-k groups in ascending k, a group's 4 k32 blocks from 0 into
// the stage accumulator, P::promote into acc. The tile, the raster, the chunk and the other rows change nothing:
// deterministic and chunk-size invariant (and equal to the dec kind where L.split == 1). FOLD (e8b: the prefill fold of
// the dec kind's splits): the chain restarts from 0 at every split boundary (Part::fold splits of K / fold), the chains
// summed in split order tot = p0, tot += p1 … in registers — the dec kind's bits.
//
// CTA = BN weight rows × BM tokens, warps (BN / 64) × (BM / (8·NJ)), warp tile 64 × 8·NJ (4 m16 × NJ n8 MMA tiles:
// each A fragment used NJ times, each B fragment 4 times); stages of KS k (KS / 32 k32 blocks): weights [BN/16 tiles]
// [KS/32 blocks][512 B] as packed (+ mxfp8_a8 scales [tile][KS/32][16 B], fp8b / e8b group scales [tile] 4 bytes),
// activation [BM][xrow] (+ its scales [BM] 4 bytes of the stage's group).
#pragma once

namespace PLUS_NS {
namespace gpf {
using namespace gk;

constexpr int GM = 8;   // token tiles a raster group

template <class P, int BN_, int BM_, int ST_, int KS_, int NJ_, int EPP_ = 1>
struct Cfg {
  static constexpr int BN = BN_, BM = BM_, ST = ST_, KS = KS_, NJ = NJ_, KK = KS / 32, EPP = EPP_;
  static constexpr int WR = BN / 64, WC = BM / (8 * NJ), NW = WR * WC, NTH = NW * 32;
  static constexpr int RB = P::xrow(KS);
  static constexpr int TS = KK * 512;                        // a tile's weights a stage
  static constexpr int WB = BN / 16 * TS;                    // weights a stage
  static constexpr int SK = P::kSGroup && KK < 4 ? 4 : KK;   // k32 blocks of scales a tile a stage (kSGroup: groups)
  static constexpr int WSB = BN / 16 * SK * P::WSB;          // mxfp8_a8 scales a stage
  static constexpr int WGB = P::kActQ && P::WSB == 0 ? BN / 16 * 4 : 0;  // fp8b / e8b weight group scales
  static constexpr int XB = BM * RB, XSB = P::kActQ ? BM * 4 : 0;
  static constexpr int STAGE = WB + WSB + WGB + XB + XSB;
  static constexpr int ES = BN + 4;  // epilogue tile row (fp32)
  static constexpr int EB = BM / EPP * ES * 4;  // epilogue pass bytes
  static constexpr int SMEM = ST * STAGE > EB ? ST * STAGE : EB;
  static_assert(STAGE % 16 == 0 && SMEM <= 99 * 1024 && WR * 64 == BN && WC * 8 * NJ == BM, "tile");
};

struct Part {
  const uint8_t* w;
  const uint8_t* ws;
  int n, npad, glu, nt0, ntiles;  // nt0: first tile of the launch's tile space
  int fold;                       // FOLD kernels: K's split chains summed in split order (1: one chain)
  int epi;
  void* y;
  int ldy;
  const bf16* e;
  int lde;
  uint8_t* q;
  void* qs;  // kEpiGluQ scales (P::Act::store): fp8b fp32 [M][ldq / 128], mxfp8_a8 ue8m0 [M][ldq / 32], e8b words
  int ldq;
};
struct Args {
  Part p[kGemmMaxParts];
  int np, k, M, ntiles, mtiles;
  const uint8_t* x;  // e4m3 rows, row stride ldx bytes
  long ldx;
  const float* xs;  // activation scales, 4 bytes a token a 128-k group (fp8b fp32, mxfp8_a8 4 × ue8m0, e8b): [M][ldxs]
  int ldxs;
  float lim;
};

// the epilogue of a CTA's tile (both prefill kernels): acc of warp (wrow, wcol) → E[token][row] fp32 in shared
// memory (aliasing the pipeline: the caller has drained it) in EPP passes of EP tokens, then the store with the op
template <class P, class C>
__device__ __forceinline__ void pf_store(const Args& a, const Part& P_, const float (&acc)[4][C::NJ][4], uint8_t* sm,
                                         int nl, int row0, int tok0) {
  constexpr int BN = C::BN, BM = C::BM, NJ = C::NJ;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp / C::WC, wcol = warp - wrow * C::WC;
  constexpr int EP = BM / C::EPP;
  float* E = reinterpret_cast<float*>(sm);
  const int nf = P_.glu ? BN / 2 : BN;  // output features of the tile
  const int f0 = P_.glu ? nl * (BN / 2) : row0;
  const int nout = P_.glu ? P_.n / 2 : P_.n;
#pragma unroll 1
  for (int pass = 0; pass < C::EPP; pass++) {
    if (pass) __syncthreads();  // the previous pass's readers are done
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
      for (int nj = 0; nj < NJ; nj++) {
        const int r = wrow * 64 + mi * 16 + g, m = wcol * 8 * NJ + nj * 8 + 2 * t - pass * EP;
        if (m < 0 || m >= EP) continue;  // (EP is a multiple of 8: m, m + 1 in the same pass)
        E[m * C::ES + r] = acc[mi][nj][0];
        E[(m + 1) * C::ES + r] = acc[mi][nj][1];
        E[m * C::ES + r + 8] = acc[mi][nj][2];
        E[(m + 1) * C::ES + r + 8] = acc[mi][nj][3];
      }
    __syncthreads();
    const int tb = tok0 + pass * EP;  // the pass's first token
    // kEpiGluQ (where the tile holds whole quantization groups: fp8b / e8b 256-row tiles, mxfp8_a8 any): a warp a
    // token, lane i holds features F·i … F·i + F − 1 of the tile's BN / 2
    using A = typename P::Act;
    constexpr int F = BN / 2 / 32, G = A::G, LG = G / F;  // quantization group, lanes a group
    constexpr bool kGluQ = P::kActQ && F >= 1 && F <= 4 && LG >= 1 && LG <= 32;
    if (kGluQ && P_.epi == kEpiGluQ) {
      for (int m = warp; m < EP; m += C::NW) {
        const int tok = tb + m;
        if (tok >= a.M) break;
        float v[F], am = A::kM0;
#pragma unroll
        for (int i = 0; i < F; i++) {
          const int j = F * lane + i, bj = j >> 5, jj = j & 31;
          v[i] = swiglu(bf16r(E[m * C::ES + bj * 64 + jj]), bf16r(E[m * C::ES + bj * 64 + 32 + jj]), a.lim);
          am = fmaxf(am, fabsf(v[i]));
        }
#pragma unroll
        for (int o = LG / 2; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        uint32_t q = 0;
        const int f = f0 + F * lane;
        const typename A::S sc = A::scale(am);
#pragma unroll
        for (int i = 0; i < F; i++) q |= A::q(v[i], sc) << (8 * i);
        if (lane % LG == 0) A::store(P_.qs, (size_t)tok, P_.ldq, f, sc);
        uint8_t* qp = P_.q + (size_t)tok * P_.ldq + f;
        if constexpr (F == 4) *reinterpret_cast<uint32_t*>(qp) = q;
        else if constexpr (F == 2) *reinterpret_cast<uint16_t*>(qp) = uint16_t(q);
        else *qp = uint8_t(q);
      }
      continue;
    }
    for (int c = tid; c < EP * (nf / 8); c += C::NTH) {
      const int m = c / (nf / 8), j8 = (c - m * (nf / 8)) * 8, tok = tb + m, f = f0 + j8;
      if (tok >= a.M || f >= nout) continue;
      float v[8];
      if (P_.glu) {
        const int bj = j8 >> 5, jj = j8 & 31;
#pragma unroll
        for (int i = 0; i < 8; i++)
          v[i] = swiglu(bf16r(E[m * C::ES + bj * 64 + jj + i]), bf16r(E[m * C::ES + bj * 64 + 32 + jj + i]), a.lim);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = E[m * C::ES + j8 + i];
      }
      if (P_.epi == kEpiF32) {
        float4* yp = reinterpret_cast<float4*>(reinterpret_cast<float*>(P_.y) + (size_t)tok * P_.ldy + f);
        yp[0] = make_float4(v[0], v[1], v[2], v[3]);
        yp[1] = make_float4(v[4], v[5], v[6], v[7]);
        continue;
      }
      if (P_.epi == kEpiAdd) {
        const uint4 eu = *reinterpret_cast<const uint4*>(P_.e + (size_t)tok * P_.lde + f);
        const uint32_t ew[4] = {eu.x, eu.y, eu.z, eu.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          v[2 * i] = __fadd_rn(bf16r(v[2 * i]), __uint_as_float(ew[i] << 16));
          v[2 * i + 1] = __fadd_rn(bf16r(v[2 * i + 1]), __uint_as_float(ew[i] & 0xffff0000u));
        }
      }
      uint32_t o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        __nv_bfloat162 hb = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
        o[i] = *reinterpret_cast<uint32_t*>(&hb);
      }
      *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(P_.y) + (size_t)tok * P_.ldy + f) =
          make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}

template <class P, int BN, int BM, int ST, int KS, int NJ, int EPP, bool LATE, bool FOLD = false>
__global__ void __launch_bounds__(Cfg<P, BN, BM, ST, KS, NJ, EPP>::NTH, 1) k_pf(Args a) {
  using C = Cfg<P, BN, BM, ST, KS, NJ, EPP>;
  static_assert(!FOLD || !P::kStage, "FOLD: chains straight into acc");
  constexpr int KK = C::KK, TS = C::TS;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp / C::WC, wcol = warp - wrow * C::WC;
  // grouped raster: GM token tiles × every weight tile, weight tiles slow, token tiles fast inside a group
  const int per = GM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * GM, gsz = min(GM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, ntg = rem / gsz;
  Part P_ = a.p[0];
#pragma unroll
  for (int i = 1; i < kGemmMaxParts; i++)
    if (i < a.np && ntg >= a.p[i].nt0) P_ = a.p[i];
  const int nl = ntg - P_.nt0, row0 = nl * BN, tok0 = mt * BM;
  const int KB = a.k >> 5, KG = a.k >> 7, nst = a.k / KS, tiles16 = P_.npad >> 4;

  auto stage = [&](int buf) { return sm + buf * C::STAGE; };
  auto load_w = [&](int s, int buf) {
    uint8_t* d = stage(buf);
    for (int c = tid; c < BN / 16 * (TS / 16); c += C::NTH) {  // TS bytes a tile a stage, contiguous when packed
      const int tl = c / (TS / 16), cc = c % (TS / 16), T = (row0 >> 4) + tl;
      const bool ok = T < tiles16;
      cp16(d + tl * TS + cc * 16, P_.w + ((size_t)(ok ? T : 0) * KB + s * KK) * 512 + cc * 16, ok);
    }
    if constexpr (P::WSB > 0) {  // the stage's blocks (kSGroup: its whole 128-k group, from the group's first block)
      const int kb0 = P::kSGroup ? s * KS / 128 * 4 : s * KK;
      for (int c = tid; c < BN / 16 * C::SK; c += C::NTH) {
        const int tl = c / C::SK, j = c % C::SK, T = (row0 >> 4) + tl;
        const bool ok = T < tiles16;
        cp16(d + C::WB + c * 16, P_.ws + ((size_t)(ok ? T : 0) * KB + kb0 + j) * 16, ok);
      }
    } else {
      for (int c = tid; c < BN / 16; c += C::NTH) {
        const int T = (row0 >> 4) + c;
        const bool ok = T < tiles16;
        cp4(d + C::WB + c * 4, reinterpret_cast<const float*>(P_.ws) + (size_t)(ok ? T : 0) * KG + s * KS / 128, ok);
      }
    }
  };
  auto load_x = [&](int s, int buf) {
    uint8_t* d = stage(buf) + C::WB + C::WSB + C::WGB;
    constexpr int CH = KS * P::XE / 16;
    for (int c = tid; c < BM * CH; c += C::NTH) {
      const int r = c / CH, ch = c - r * CH, tok = tok0 + r;
      const bool ok = tok < a.M;
      cp16(d + r * C::RB + P::xchunk(r, ch, C::RB) * 16,
           a.x + (size_t)(ok ? tok : 0) * a.ldx + (size_t)s * KS * P::XE + ch * 16, ok);
    }
    if constexpr (P::kActQ) {
      for (int r = tid; r < BM; r += C::NTH) {
        const int tok = tok0 + r;
        const bool ok = tok < a.M;
        cp4(d + C::XB + r * 4, a.xs + (size_t)(ok ? tok : 0) * a.ldxs + s * KS / 128, ok);
      }
    }
  };

  // prologue: the first stages' weights before the wait, the activation after it (LATE: before it too)
#pragma unroll
  for (int i = 0; i < ST - 1; i++)
    if (i < nst) load_w(i, i);
  if constexpr (!LATE) pdl_wait();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nst) load_x(i, i);
    cp_commit();
  }


  float acc[4][NJ][4], sa[4][NJ][4];
  [[maybe_unused]] float tot[4][NJ][4];  // FOLD: the split chains' sum
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = sa[i][j][e] = 0.f;
  [[maybe_unused]] const int spf = FOLD ? nst / P_.fold : nst;  // stages a split chain

  for (int s = 0; s < nst; s++) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (s + ST - 1 < nst) {
      load_w(s + ST - 1, (s + ST - 1) % ST);
      load_x(s + ST - 1, (s + ST - 1) % ST);
    }
    cp_commit();
    const uint8_t* W = stage(s % ST);
    const uint8_t* X = W + C::WB + C::WSB + C::WGB;
#pragma unroll
    for (int kb = 0; kb < KK; kb++) {
      typename P::BF B[NJ];
#pragma unroll
      for (int nj = 0; nj < NJ; nj++)
        B[nj] = P::b_frag(X, wcol * 8 * NJ + nj * 8 + g, C::RB, kb, t, X + C::XB, (s % (128 / KS)) * KK + kb);
#pragma unroll
      for (int mi = 0; mi < 4; mi++) {
        const int tl = wrow * 4 + mi;
        const uint4 wv = *reinterpret_cast<const uint4*>(W + tl * TS + kb * 512 + lane * 16);
        uint32_t sc = 0;
        if constexpr (P::WSB > 0) sc = P::wsc(W + C::WB + tl * C::SK * 16, P::kSGroup ? (s * KK) % 4 + kb : kb);
        else if constexpr (P::kWsc) sc = P::wsc(W + C::WB + tl * 4, 0);  // e8b: the stage's group word
        const typename P::AF A = P::a_frag(wv, sc);
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) P::mma(P::kStage ? sa[mi][nj] : acc[mi][nj], A, B[nj]);
      }
    }
    if (P::kStage && (s + 1) % (128 / KS) == 0) {  // a 128-k group ends: promote
#pragma unroll
      for (int mi = 0; mi < 4; mi++) {
        float sw = 0.f;
        if constexpr (P::kActQ) sw = reinterpret_cast<const float*>(W + C::WB)[wrow * 4 + mi];
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
          float s0 = 1.f, s1 = 1.f;
          if constexpr (P::kActQ) {
            const float* as = reinterpret_cast<const float*>(X + C::XB) + wcol * 8 * NJ + nj * 8 + 2 * t;
            s0 = P::pscale(sw, as[0]), s1 = P::pscale(sw, as[1]);
          }
          P::promote(acc[mi][nj][0], sa[mi][nj][0], s0);
          P::promote(acc[mi][nj][1], sa[mi][nj][1], s1);
          P::promote(acc[mi][nj][2], sa[mi][nj][2], s0);
          P::promote(acc[mi][nj][3], sa[mi][nj][3], s1);
          sa[mi][nj][0] = sa[mi][nj][1] = sa[mi][nj][2] = sa[mi][nj][3] = 0.f;
        }
      }
    }
    if constexpr (FOLD) {
      if ((s + 1) % spf == 0) {  // split chain (s + 1) / spf − 1 ends: tot = p0, then tot += p_z; the next from 0
        const bool first = s + 1 == spf;
#pragma unroll
        for (int mi = 0; mi < 4; mi++)
#pragma unroll
          for (int nj = 0; nj < NJ; nj++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
              tot[mi][nj][e] = first ? acc[mi][nj][e] : __fadd_rn(tot[mi][nj][e], acc[mi][nj][e]);
              acc[mi][nj][e] = 0.f;
            }
      }
    }
  }

  // epilogue: E[token][row] fp32 (aliases the pipeline) in EPP passes of EP tokens, the store with the epilogue
  cp_wait<0>();
  __syncthreads();
  if constexpr (LATE) pdl_wait();
  if constexpr (FOLD) pf_store<P, C>(a, P_, tot, sm, nl, row0, tok0);
  else pf_store<P, C>(a, P_, acc, sm, nl, row0, tok0);
}

// ---- P1101 gemm_pf_mx2: MXFP8 W8A8 prefill in ERNIE P1007's inner-loop form ----------------------------------------
// The base's tile (128 weight rows × 128 tokens, 4 warps as 2 × 2 of 64 × 64: 4 m16 × 8 n8 MMA tiles a warp, each A
// fragment used 8 times, each B fragment 4 times), its chains and its epilogue (pf_store), scheduled as P1007:
//   · 3 cp.async stages of 64 k (8 KB weights as packed + 8 KB activation rows swizzled), 48 KB: 2 CTAs an SM; each
//     thread's 4 + 4 16-byte copies a stage from pointers fixed at entry (no per-stage index math);
//   · the scales in registers a 128-k group at a time, read one group ahead from global memory: a lane's weight-scale
//     word (its row g + 8·(lane & 1), 4 k32 blocks: gemm_make's [tile][group][row][block]) for its 4 m16 tiles, its
//     activation-scale word (its token g's 4 ue8m0 of the group) for its 8 n8 tiles; a block's byte by shift;
//   · A as one 16-byte shared load a tile a block (gemm_make packs the MMA's a0 … a3), B as one 8-byte load a token
//     tile a block (the slot permutation puts a lane's k 8t … 8t+7 together; ldmatrix's 4t-granular rows cannot carry
//     it, so B stays the base's conflict-free 8-byte loads — the same shared wavefronts).
// Every output element: k32 blocks in ascending k from 0 into acc, the same operands and scales a block as the base
// (fmt_mxfp8_a8): the same bits; deterministic, chunk invariant.
namespace pmx {
constexpr int BN = 128, BM = 128, KS = 64, ST = 3, NJ = 8, NTH = 128;
using C = Cfg<fmt_mxfp8_a8, BN, BM, ST, KS, NJ, 2>;  // warps, epilogue (C's own stage layout is the base kernel's)
constexpr int AST = BN * KS, STAGE = AST + BM * KS;  // 8 KB weights + 8 KB activation
constexpr int SMEM = ST * STAGE > C::EB ? ST * STAGE : C::EB;
static_assert(C::NTH == NTH && C::WC == 2 && SMEM <= 50176, "P1101 tile");
}  // namespace pmx

template <bool LATE>
__global__ void __launch_bounds__(pmx::NTH, 2) k_pfmx(Args a) {
  using P = fmt_mxfp8_a8;
  using namespace pmx;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp >> 1, wcol = warp & 1;
  const int per = GM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * GM, gsz = min(GM, a.mtiles - gm0);
  const int mt = gm0 + rem % gsz, ntg = rem / gsz;
  Part P_ = a.p[0];
#pragma unroll
  for (int i = 1; i < kGemmMaxParts; i++)
    if (i < a.np && ntg >= a.p[i].nt0) P_ = a.p[i];
  const int nl = ntg - P_.nt0, row0 = nl * BN, tok0 = mt * BM, T0 = row0 >> 4;
  const int KB = a.k >> 5, KG = a.k >> 7, nst = a.k / KS, tiles16 = P_.npad >> 4;

  // copies: weight chunk tid + 128 i = tile (tid >> 6) + 2i, 16 B (tid & 63) of its 1 KB a stage; activation chunk
  // tid + 128 i = token (tid >> 2) + 32 i, 16-B chunk tid & 3 (swizzled as P::xchunk: the same for every i)
  const int atl = tid >> 6, brow = tid >> 2, bc = tid & 3;
  const uint8_t* asrc = P_.w + (size_t)(T0 + atl) * KB * 512 + (tid & 63) * 16;
  const size_t astep = (size_t)2 * KB * 512;
  const uint8_t* bsrc = a.x + (size_t)(tok0 + brow) * a.ldx + bc * 16;
  const uint32_t bdst = AST + brow * KS + (P::xchunk(brow, bc, KS) << 4);
  auto load_w = [&](int s, int buf) {
    uint8_t* d = sm + buf * STAGE + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const bool ok = T0 + atl + 2 * i < tiles16;
      cp16(d + i * 2048, ok ? asrc + i * astep + s * 1024 : P_.w, ok);
    }
  };
  auto load_x = [&](int s, int buf) {
    uint8_t* d = sm + buf * STAGE + bdst;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const bool ok = tok0 + brow + 32 * i < a.M;
      cp16(d + i * 32 * KS, ok ? bsrc + (size_t)i * 32 * a.ldx + s * KS : a.x, ok);
    }
  };
  // scale words of group G: weights (4 m16 tiles, row g + 8·(lane & 1)), activation (8 tokens g of the n8 tiles)
  const uint8_t* wsp = P_.ws + (size_t)(T0 + wrow * 4) * KB * 16 + (g + 8 * (lane & 1)) * 4;
  const uint32_t* xsp = reinterpret_cast<const uint32_t*>(a.xs) + (size_t)(tok0 + wcol * 64 + g) * a.ldxs;
  auto ld_ws = [&](int G, uint32_t (&w)[4]) {
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
      w[mi] = T0 + wrow * 4 + mi < tiles16
                  ? __ldg(reinterpret_cast<const uint32_t*>(wsp + (size_t)mi * KB * 16 + G * 64))
                  : 0u;
  };
  auto ld_xs = [&](int G, uint32_t (&x)[NJ]) {
#pragma unroll
    for (int nj = 0; nj < NJ; nj++)
      x[nj] = tok0 + wcol * 64 + nj * 8 + g < a.M ? __ldg(xsp + (size_t)nj * 8 * a.ldxs + G) : 0u;
  };

  uint32_t wA[4], wB[4], xA[NJ], xB[NJ];
  // prologue: the first stages' weights and the first group's weight scales before the wait, the activation after it
#pragma unroll
  for (int i = 0; i < ST - 1; i++)
    if (i < nst) load_w(i, i);
  ld_ws(0, wA);
  if constexpr (!LATE) pdl_wait();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nst) load_x(i, i);
    cp_commit();
  }
  ld_xs(0, xA);

  float acc[4][NJ][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

  int rd = 0;  // the buffer of stage s (s % ST)
  // stage s: k32 blocks 2s, 2s + 1 = blocks kq0, kq0 + 1 of their group, scales from (ws, xs)
  auto stage = [&](int s, const uint32_t (&ws)[4], const uint32_t (&xs)[NJ], int kq0) {
    cp_wait<ST - 2>();
    __syncthreads();  // stage s landed for everyone; buffer (s − 1) % ST is free
    if (s + ST - 1 < nst) {
      const int wb = rd == 0 ? ST - 1 : rd - 1;
      load_w(s + ST - 1, wb);
      load_x(s + ST - 1, wb);
    }
    cp_commit();
    const uint8_t* W = sm + rd * STAGE + wrow * 4 * 1024 + lane * 16;
    const uint8_t* X = sm + rd * STAGE + AST;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const int sh = 8 * (kq0 + kk);
      uint32_t B[NJ][2], sb[NJ];
#pragma unroll
      for (int nj = 0; nj < NJ; nj++) {
        const int r = wcol * 64 + nj * 8 + g;
        const uint2 v =
            *reinterpret_cast<const uint2*>(X + r * KS + (P::xchunk(r, kk * 2 + (t >> 1), KS) << 4) + (t & 1) * 8);
        B[nj][0] = v.x, B[nj][1] = v.y, sb[nj] = (xs[nj] >> sh) & 0xffu;
      }
#pragma unroll
      for (int mi = 0; mi < 4; mi++) {
        const uint4 A = *reinterpret_cast<const uint4*>(W + mi * 1024 + kk * 512);
        const uint32_t sa = (ws[mi] >> sh) & 0xffu;
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) mma_mx(acc[mi][nj], A.x, A.y, A.z, A.w, B[nj][0], B[nj][1], sa, sb[nj]);
      }
    }
    rd = rd == ST - 1 ? 0 : rd + 1;
  };
  for (int G = 0; G < KG; G += 2) {  // two groups a turn: the scale registers alternate without copies
    if (G + 1 < KG) ld_ws(G + 1, wB), ld_xs(G + 1, xB);
    stage(2 * G, wA, xA, 0);
    stage(2 * G + 1, wA, xA, 2);
    if (G + 1 < KG) {
      if (G + 2 < KG) ld_ws(G + 2, wA), ld_xs(G + 2, xA);
      stage(2 * G + 2, wB, xB, 0);
      stage(2 * G + 3, wB, xB, 2);
    }
  }

  cp_wait<0>();
  __syncthreads();
  if constexpr (LATE) pdl_wait();
  pf_store<P, C>(a, P_, acc, sm, nl, row0, tok0);
}

}  // namespace gpf
}  // namespace PLUS_NS
