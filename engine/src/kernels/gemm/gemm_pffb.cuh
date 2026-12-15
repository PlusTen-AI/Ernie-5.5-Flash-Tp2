// gemm_pffb.cuh — P1016 gemm_pf_fb2: the FP8-block W8A8 prefill GEMM (fmt_fp8b, gemm.h) in P1101's form (gemm_pf.cuh
// k_pfmx: 64-k cp.async stages from pointers fixed at entry, one 16-byte A load a tile a k32 block, the scales in
// registers, the base's epilogue pf_store). Included by gemm_impl.cuh after gemm_pf.cuh.
//
// Arithmetic (gemm.h prefill kind, the base k_pf with fmt_fp8b): every output element is the chain over its 128-k
// groups in ascending k — a group's 4 k32 blocks ascending into a stage accumulator from 0 (the first MMA with C = 0:
// mma_e4m3_z), then acc = fma(stage, sw · sa, acc) (P::pscale, P::promote: sw the weight tile's group scale, sa the
// token's). The same operands, chains and promotions as the base: the same bits; deterministic, chunk invariant.
// Activation rows staged unpadded, 64 B a stage, 16-B chunk c of row r at c ^ ((r >> 1) & 3) (fmt_fp8b_sw's 64-B rule:
// the 4-byte B reads of rows g = 0 … 7, t = 0 … 3 hit 32 distinct banks).
//
// Two tiles (gemm_impl.cuh pf_cfg chooses by shape; the bits are the same). kEpiGluQ (shared gate/up) stays on P1014's
// 256 × 64 (these forms at 256 rows measured slower, removed).
//   k_pffa  (cfg 10) 128 weight rows × 64 tokens, 2 × 2 warps of 64 × 32 (4 m16 × 4 n8), the full stage accumulator
//           (64 + 64 registers), 4 stages of 64 k (48 KB: 2 CTAs an SM), the promotion at the end of every second stage.
//   k_pffb  (cfg 12, q_b) 128 × 128 tokens, 2 × 2 warps of 64 × 64 (4 m16 × 8 n8: A used 8 times, B 4 times — P1101's
//           warp tile). Its full stage accumulator would need 128 + 128 registers, so a warp runs a 128-k group in 4
//           quarters (2 m16 × 4 n8 each: stage 32 registers), each quarter the group's 4 k32 blocks from 0 then its
//           promotion — the group stays resident: 3 buffers of 64 k (48 KB: 2 CTAs an SM), group G in stages 2G (F) and
//           2G + 1 (S); stage 2G + 2 issued at the group's start (into the buffer group G − 1 released), stage 2G + 3
//           into F's buffer once every warp's last quarter has left F (a quarter of a group ahead of its use). The
//           group's fp32 scales (8 weight tiles, 128 tokens) in shared memory beside the buffers (one value a thread,
//           read a group ahead into a register, stored after the group-start barrier, visible after q0's mid-group
//           barrier — before any promotion).
#pragma once

namespace PLUS_NS {
namespace gpf {

namespace pfb {
constexpr int KS = 64;  // k a stage (2 k32 blocks); activation rows 64 B
__device__ __forceinline__ int xsw(int r) { return (r >> 1) & 3; }
}  // namespace pfb

// the raster and the part of a CTA (as k_pf)
__device__ __forceinline__ void pfb_tile(const Args& a, int& mt, Part& P_, int& nl) {
  const int per = GM * a.ntiles, grp = blockIdx.x / per, rem = blockIdx.x - grp * per;
  const int gm0 = grp * GM, gsz = min(GM, a.mtiles - gm0);
  mt = gm0 + rem % gsz;
  const int ntg = rem / gsz;
  P_ = a.p[0];
#pragma unroll
  for (int i = 1; i < kGemmMaxParts; i++)
    if (i < a.np && ntg >= a.p[i].nt0) P_ = a.p[i];
  nl = ntg - P_.nt0;
}

// ---- cfg 10: 128 × 64, warps of 64 × 32, the full stage accumulator ------------------------------------------------
struct PfaCfg {
  static constexpr int WR = 2, BN = 64 * WR, BM = 64, NJ = 4, NTH = 64 * WR, ST = 4;
  static constexpr int WB = BN * pfb::KS, STAGE = WB + BM * pfb::KS;  // weights (BN/16 tiles × 1 KB) + activation
  using C = Cfg<fmt_fp8b, BN, BM, ST, pfb::KS, NJ, 1>;                 // warps, epilogue (pf_store)
  static constexpr int SMEM = ST * STAGE > C::EB ? ST * STAGE : C::EB;
  static_assert(C::NTH == NTH && C::WC == 2 && SMEM <= kSmemHalf, "pffa tile (2 CTAs an SM)");
};

template <bool LATE>
__global__ void __launch_bounds__(PfaCfg::NTH, 2) k_pffa(Args a) {
  using P = fmt_fp8b;
  using K = PfaCfg;
  constexpr int WR = K::WR, BN = K::BN, BM = K::BM, NJ = K::NJ, NTH = K::NTH, ST = K::ST, STAGE = K::STAGE, WB = K::WB;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp >> 1, wcol = warp & 1;
  int mt, nl;
  Part P_;
  pfb_tile(a, mt, P_, nl);
  const int row0 = nl * BN, tok0 = mt * BM, T0 = row0 >> 4;
  const int KB = a.k >> 5, KG = a.k >> 7, nst = a.k / pfb::KS, tiles16 = P_.npad >> 4;

  // copies: weight chunk tid + NTH·i (i < 4) = tile (tid >> 6) + WR·i, 16 B (tid & 63) of its 1 KB a stage;
  // activation chunk tid + NTH·i (i < XI) = token (tid >> 2) + (NTH / 4)·i, 16-B chunk tid & 3 (the same swizzle ∀ i)
  constexpr int XI = BM * 4 / NTH, XR = NTH / 4;
  const int atl = tid >> 6, brow = tid >> 2, bc = tid & 3;
  const uint8_t* asrc = P_.w + (size_t)(T0 + atl) * KB * 512 + (tid & 63) * 16;
  const size_t astep = (size_t)WR * KB * 512;
  const uint8_t* bsrc = a.x + (size_t)(tok0 + brow) * a.ldx + bc * 16;
  const uint32_t bdst = WB + brow * pfb::KS + ((bc ^ pfb::xsw(brow)) << 4);
  auto load_w = [&](int s, int buf) {
    uint8_t* d = sm + buf * STAGE + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const bool ok = T0 + atl + WR * i < tiles16;
      cp16(d + i * NTH * 16, ok ? asrc + i * astep + s * 1024 : P_.w, ok);
    }
  };
  auto load_x = [&](int s, int buf) {
    uint8_t* d = sm + buf * STAGE + bdst;
#pragma unroll
    for (int i = 0; i < XI; i++) {
      const bool ok = tok0 + brow + XR * i < a.M;
      cp16(d + i * XR * pfb::KS, ok ? bsrc + (size_t)i * XR * a.ldx + s * pfb::KS : a.x, ok);
    }
  };
  // scales of group G: weights (the warp's 4 m16 tiles), activation (tokens 2t, 2t + 1 of the lane's n8 tiles)
  const float* wsp = reinterpret_cast<const float*>(P_.ws) + (size_t)(T0 + wrow * 4) * KG;
  const int xt0 = tok0 + wcol * 8 * NJ + 2 * t;
  auto ld_sw = [&](int G, float (&w)[4]) {
#pragma unroll
    for (int mi = 0; mi < 4; mi++) w[mi] = T0 + wrow * 4 + mi < tiles16 ? __ldg(wsp + (size_t)mi * KG + G) : 0.f;
  };
  auto ld_sx = [&](int G, float (&x)[NJ][2]) {
#pragma unroll
    for (int nj = 0; nj < NJ; nj++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int tok = xt0 + nj * 8 + e;
        x[nj][e] = tok < a.M ? __ldg(a.xs + (size_t)tok * a.ldxs + G) : 0.f;
      }
  };

  float cw[4], nw[4], cx[NJ][2], nx[NJ][2];
  // prologue: the first stages' weights and group 0's weight scales before the wait, the activation after it
#pragma unroll
  for (int i = 0; i < ST - 1; i++)
    if (i < nst) load_w(i, i);
  ld_sw(0, cw);
  if constexpr (!LATE) pdl_wait();
  pdl_launch();
#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nst) load_x(i, i);
    cp_commit();
  }
  ld_sx(0, cx);

  float acc[4][NJ][4], sa[4][NJ][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

  // the lane's B byte offsets in a token row (rows wcol·32 + nj·8 + g: swizzle (g >> 1) & 3) for k32 block kk of a
  // stage: b0 = k 4t … (chunk 2kk), b1 = k 16 + 4t … (chunk 2kk + 1)
  const int sx0 = pfb::xsw(g);
  const int ob00 = ((0 ^ sx0) << 4) + 4 * t, ob01 = ((1 ^ sx0) << 4) + 4 * t;
  const int ob10 = ((2 ^ sx0) << 4) + 4 * t, ob11 = ((3 ^ sx0) << 4) + 4 * t;
  int rd = 0;
  for (int G = 0; G < KG; G++) {
    if (G + 1 < KG) ld_sw(G + 1, nw), ld_sx(G + 1, nx);
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int s = 2 * G + h;
      cp_wait<ST - 2>();
      __syncthreads();  // stage s landed for everyone; buffer (s − 1) % ST is free
      if (s + ST - 1 < nst) {
        const int wb = rd == 0 ? ST - 1 : rd - 1;
        load_w(s + ST - 1, wb);
        load_x(s + ST - 1, wb);
      }
      cp_commit();
      const uint8_t* W = sm + rd * STAGE + wrow * 4 * 1024 + lane * 16;
      const uint8_t* X = sm + rd * STAGE + WB + (wcol * 8 * NJ + g) * pfb::KS;
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        uint32_t B[NJ][2];
#pragma unroll
        for (int nj = 0; nj < NJ; nj++) {
          B[nj][0] = *reinterpret_cast<const uint32_t*>(X + nj * 8 * pfb::KS + (kk ? ob10 : ob00));
          B[nj][1] = *reinterpret_cast<const uint32_t*>(X + nj * 8 * pfb::KS + (kk ? ob11 : ob01));
        }
#pragma unroll
        for (int mi = 0; mi < 4; mi++) {
          const uint4 A = *reinterpret_cast<const uint4*>(W + mi * 1024 + kk * 512);
#pragma unroll
          for (int nj = 0; nj < NJ; nj++) {
            if (h == 0 && kk == 0) mma_e4m3_z(sa[mi][nj], A.x, A.y, A.z, A.w, B[nj][0], B[nj][1]);
            else mma_e4m3(sa[mi][nj], A.x, A.y, A.z, A.w, B[nj][0], B[nj][1]);
          }
        }
      }
      rd = rd == ST - 1 ? 0 : rd + 1;
    }
    // the group ends: promote (the base's pscale / promote, its element order)
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
      for (int nj = 0; nj < NJ; nj++) {
        const float s0 = P::pscale(cw[mi], cx[nj][0]), s1 = P::pscale(cw[mi], cx[nj][1]);
        P::promote(acc[mi][nj][0], sa[mi][nj][0], s0);
        P::promote(acc[mi][nj][1], sa[mi][nj][1], s1);
        P::promote(acc[mi][nj][2], sa[mi][nj][2], s0);
        P::promote(acc[mi][nj][3], sa[mi][nj][3], s1);
      }
#pragma unroll
    for (int mi = 0; mi < 4; mi++) cw[mi] = nw[mi];
#pragma unroll
    for (int nj = 0; nj < NJ; nj++) cx[nj][0] = nx[nj][0], cx[nj][1] = nx[nj][1];
  }

  cp_wait<0>();
  __syncthreads();
  if constexpr (LATE) pdl_wait();
  pf_store<P, typename K::C>(a, P_, acc, sm, nl, row0, tok0);
}

// ---- cfg 12: 128 × 128, warps of 64 × 64 in quarters, the group resident -------------------------------------------
struct PfbCfg {
  static constexpr int WR = 2, BN = 64 * WR, BM = 128, NJ = 8, NTH = 64 * WR, ST = 3;
  static constexpr int WB = BN * pfb::KS, STAGE = WB + BM * pfb::KS;
  static constexpr int SC = ST * STAGE, SCN = BN / 16 + BM;  // the group's scales: [weight tiles][tokens] fp32
  using C = Cfg<fmt_fp8b, BN, BM, ST, pfb::KS, NJ, 2>;
  static constexpr int SMEM = SC + SCN * 4 > C::EB ? SC + SCN * 4 : C::EB;
  static_assert(C::NTH == NTH && C::WC == 2 && SMEM <= kSmemHalf, "pffb tile (2 CTAs an SM)");
};

template <bool LATE>
__global__ void __launch_bounds__(PfbCfg::NTH, 2) k_pffb(Args a) {
  using P = fmt_fp8b;
  using K = PfbCfg;
  constexpr int WR = K::WR, BN = K::BN, BM = K::BM, NJ = K::NJ, NTH = K::NTH, STAGE = K::STAGE, WB = K::WB;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wrow = warp >> 1, wcol = warp & 1;
  int mt, nl;
  Part P_;
  pfb_tile(a, mt, P_, nl);
  const int row0 = nl * BN, tok0 = mt * BM, T0 = row0 >> 4;
  const int KB = a.k >> 5, KG = a.k >> 7, nst = a.k / pfb::KS, tiles16 = P_.npad >> 4;

  constexpr int XI = BM * 4 / NTH, XR = NTH / 4;
  const int atl = tid >> 6, brow = tid >> 2, bc = tid & 3;
  const uint8_t* asrc = P_.w + (size_t)(T0 + atl) * KB * 512 + (tid & 63) * 16;
  const size_t astep = (size_t)WR * KB * 512;
  const uint8_t* bsrc = a.x + (size_t)(tok0 + brow) * a.ldx + bc * 16;
  const uint32_t bdst = WB + brow * pfb::KS + ((bc ^ pfb::xsw(brow)) << 4);
  auto load_w = [&](int s, int buf) {
    uint8_t* d = sm + buf * STAGE + tid * 16;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const bool ok = T0 + atl + WR * i < tiles16;
      cp16(d + i * NTH * 16, ok ? asrc + i * astep + s * 1024 : P_.w, ok);
    }
  };
  auto load_x = [&](int s, int buf) {
    uint8_t* d = sm + buf * STAGE + bdst;
#pragma unroll
    for (int i = 0; i < XI; i++) {
      const bool ok = tok0 + brow + XR * i < a.M;
      cp16(d + i * XR * pfb::KS, ok ? bsrc + (size_t)i * XR * a.ldx + s * pfb::KS : a.x, ok);
    }
  };
  // a stage into its ring buffer s % 3, or nothing past the last (the commit group is issued either way)
  auto issue = [&](int s) {
    if (s < nst) {
      const int buf = s % 3;
      load_w(s, buf);
      load_x(s, buf);
    }
    cp_commit();
  };
  // the group's scales: thread tid < BM loads token tok0 + tid's, thread wi = tid (NTH = BM) or tid − BM (NTH > BM)
  // < BN / 16 weight tile T0 + wi's — one group ahead, kept in a register until the group's start
  float* scs = reinterpret_cast<float*>(sm + K::SC);
  const int wi = NTH > BM ? tid - BM : tid;
  const bool xi = tid < BM, wii = wi >= 0 && wi < BN / 16;
  const float* xsrc = a.xs + (size_t)(tok0 + tid) * a.ldxs;
  const float* wsrc = reinterpret_cast<const float*>(P_.ws) + (size_t)(T0 + wi) * KG;
  const bool xok = xi && tok0 + tid < a.M, wok = wii && T0 + wi < tiles16;
  float rx = 0.f, rw = 0.f;

  // prologue: stages 0 and 1 (group 0); weights (and group 0's weight scale) before the wait, the activation after it
  if (0 < nst) load_w(0, 0);
  if (1 < nst) load_w(1, 1);
  if (wok) rw = __ldg(wsrc);
  if constexpr (!LATE) pdl_wait();
  pdl_launch();
  if (0 < nst) load_x(0, 0);
  cp_commit();
  if (1 < nst) load_x(1, 1);
  cp_commit();
  if (xok) rx = __ldg(xsrc);

  float acc[4][NJ][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;

  const int sx0 = pfb::xsw(g);
  const int ob00 = ((0 ^ sx0) << 4) + 4 * t, ob01 = ((1 ^ sx0) << 4) + 4 * t;
  const int ob10 = ((2 ^ sx0) << 4) + 4 * t, ob11 = ((3 ^ sx0) << 4) + 4 * t;
  const int xrow = (wcol * 8 * NJ + g) * pfb::KS;  // the lane's first B row in a stage's activation
  for (int G = 0; G < KG; G++) {
    // group start: stage 2G landed (2G + 1 may still be in flight); every warp left group G − 1 → its S buffer
    // ((2G − 1) % 3 = (2G + 2) % 3) takes stage 2G + 2
    cp_wait<1>();
    __syncthreads();
    issue(2 * G + 2);
    if (xi) scs[BN / 16 + tid] = rx;  // group G's scales (read after q0's mid barrier), then group G + 1's in flight
    if (wii) scs[wi] = rw;
    if (G + 1 < KG) {
      if (xok) rx = __ldg(xsrc + G + 1);
      if (wok) rw = __ldg(wsrc + G + 1);
    }
    const uint8_t* F = sm + ((2 * G) % 3) * STAGE;
    const uint8_t* S = sm + ((2 * G + 1) % 3) * STAGE;
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int mp = q >> 1, nh = q & 1;
      float sa[2][4][4];
#pragma unroll
      for (int kb = 0; kb < 4; kb++) {
        if (q == 0 && kb == 2) {  // stage 2G + 1 landed (2G + 2 may be in flight)
          cp_wait<1>();
          __syncthreads();
        }
        if (q == 3 && kb == 2) {  // every warp left F: it takes stage 2G + 3
          __syncthreads();
          issue(2 * G + 3);
        }
        const int kk = kb & 1;
        const uint8_t* St = kb < 2 ? F : S;
        const uint8_t* X = St + WB + xrow + nh * 4 * 8 * pfb::KS;
        const uint8_t* W = St + (wrow * 4 + 2 * mp) * 1024 + kk * 512 + lane * 16;
        uint32_t B[4][2];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          B[j][0] = *reinterpret_cast<const uint32_t*>(X + j * 8 * pfb::KS + (kk ? ob10 : ob00));
          B[j][1] = *reinterpret_cast<const uint32_t*>(X + j * 8 * pfb::KS + (kk ? ob11 : ob01));
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const uint4 A = *reinterpret_cast<const uint4*>(W + i * 1024);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            if (kb == 0) mma_e4m3_z(sa[i][j], A.x, A.y, A.z, A.w, B[j][0], B[j][1]);
            else mma_e4m3(sa[i][j], A.x, A.y, A.z, A.w, B[j][0], B[j][1]);
          }
        }
      }
      // promote with the group's scales: weight tiles 2mp, 2mp + 1 of the warp, tokens 2t, 2t + 1 of n8 tiles 4nh + j
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const float sw = scs[wrow * 4 + 2 * mp + i];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float* d = acc[2 * mp + i][4 * nh + j];
          const float2 sx = *reinterpret_cast<const float2*>(scs + BN / 16 + wcol * 8 * NJ + (4 * nh + j) * 8 + 2 * t);
          const float s0 = P::pscale(sw, sx.x), s1 = P::pscale(sw, sx.y);
          P::promote(d[0], sa[i][j][0], s0);
          P::promote(d[1], sa[i][j][1], s1);
          P::promote(d[2], sa[i][j][2], s0);
          P::promote(d[3], sa[i][j][3], s1);
        }
      }
    }
  }

  cp_wait<0>();
  __syncthreads();
  if constexpr (LATE) pdl_wait();
  pf_store<P, typename K::C>(a, P_, acc, sm, nl, row0, tok0);
}

}  // namespace gpf
}  // namespace PLUS_NS
