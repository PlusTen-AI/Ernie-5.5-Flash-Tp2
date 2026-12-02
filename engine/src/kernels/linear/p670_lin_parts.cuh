// p670_lin_parts.cuh — P670 lin_split_pf: the large-M path (M > 128) for bf16 linears with K splits the base prefill
// kernels do not take (split > 5: the base runs them as 64-row passes of the decode kernel — e.g. small gate
// projections with K 4096 split 8: 1.7 ms a call at 8192 rows, ~0.2 % of the MMA rate), and for several same-input
// Lins as one launch (lin_forward_parts: e.g. a block's small projections of one x — the input read once). Included by
// linear.cu inside its anonymous namespace (Fmt, mma, cp_commit / cp_wait, big::cpz).
//
// Bitwise contract: every output equals lin_kernel's (the decode kernel) for its own Lin. The parts' 16-row weight
// tiles are laid side by side (part q's tiles from t0[q]); each MMA is the decode kernel's instruction with identical
// operands (swap-AB, the same k → slot permutation, k16 step 0 then 1 of every k32 block), each K split s is its own
// chain over its k32 blocks [s·kb_split, (s + 1)·kb_split) ascending into an fp32 accumulator from 0, and the split
// partials are summed in the decode cluster's order — v = P0, v += P1, …, v += P(S−1) — here in registers: at the first
// block of split s ≥ 1 the running sum takes the finished chain (s = 1: v = P0; then v += P(s−1)) and the accumulator
// restarts from 0; the last chain is added at the end. The same bf16 round of v. MMA columns (activation rows) are
// independent: rows never mix, so the CTA tile, the raster and the part layout change no value.
// Tile: WN·32 weight rows × 128 activation rows (warp: 32 × 64), 3 cp.async stages of 2 k32 blocks (big:: layout).
#pragma once

namespace p670 {

constexpr int kParts = 4, kKbs = 2;

struct Part {
  const uint8_t* w;  // the part's packed bf16 weights (tile, k32 block)
  bf16* y;           // [M][ldy]
  int ldy, n, t0;    // output row stride, valid rows, first tile in the concatenated tile space
};
struct Args {
  Part p[kParts];
  int np;
  const bf16* x;  // [M][K], shared by the parts
  int M, K, KB, kb_split, tiles, MT, NT;  // tiles: concatenated 16-row tiles (Σ npad / 16)
};

template <int WN, int ST>
struct Cfg {
  static constexpr int TB = Fmt<WMat::BF16>::TB, WM = 2;
  static constexpr int BN = WN * 32, BM = WM * 64, NTH = WN * WM * 32, TILES = BN / 16;
  static constexpr int WST = TILES * kKbs * TB, XST = BM * kKbs * 64, STAGE = WST + XST;
  static constexpr int PB = BN + 8;
  static constexpr int SMEM = std::max(ST * STAGE, BM * PB * 2);
};

__device__ __forceinline__ int part_of(const Args& a, int T) {
  int q = 0;
#pragma unroll
  for (int i = 1; i < kParts; i++)
    if (i < a.np && T >= a.p[i].t0) q = i;
  return q;
}

template <int WN, int ST, bool FOLD>
__global__ void __launch_bounds__(WN * 64, 1) kernel(Args a) {
  using C = Cfg<WN, ST>;
  constexpr int TB = C::TB;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wn = warp % WN, wm = warp / WN;
  constexpr int GM = 8;  // grouped raster (big::kernel): GM activation tiles share the sweep over the weight tiles
  const int per = GM * a.NT, grp = blockIdx.x / per, fm = grp * GM, gm = min(a.MT - fm, GM);
  const int rem = blockIdx.x - grp * per, mt = fm + rem % gm, nt = rem / gm;
  const int T0 = nt * C::TILES, m0 = mt * C::BM, nch = a.KB / kKbs;

  auto load = [&](int c, int buf) {
    uint8_t* st = sm + buf * C::STAGE;
    const int kb = c * kKbs;
    constexpr int PT = kKbs * TB / 16;
#pragma unroll
    for (int p = tid; p < C::WST / 16; p += C::NTH) {
      const int T = T0 + p / PT;
      const bool ok = T < a.tiles;
      const int q = part_of(a, ok ? T : 0);
      const int Tl = ok ? T - a.p[q].t0 : 0;
      big::cpz(st + p * 16, a.p[q].w + (size_t(Tl) * a.KB + kb) * TB + (p % PT) * 16, ok);
    }
#pragma unroll
    for (int p = tid; p < C::BM * kKbs * 4; p += C::NTH) {
      const int r = p / (kKbs * 4), qq = p % (kKbs * 4), kbl = qq >> 2, ch = qq & 3, m = m0 + r;
      const bf16* src = a.x + size_t(min(m, a.M - 1)) * a.K + (kb + kbl) * 32 + ch * 8;
      big::cpz(st + C::WST + ((kbl * C::BM + r) * 4 + ch) * 16, src, m < a.M);
    }
  };

  float acc[2][8][4];
  [[maybe_unused]] float sum[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
  for (int i = 0; i < ST - 1; i++) {
    if (i < nch) load(i, i);
    cp_commit();
  }
  for (int c = 0; c < nch; c++) {
    cp_wait<ST - 2>();
    __syncthreads();
    if (c + ST - 1 < nch) load(c + ST - 1, (c + ST - 1) % ST);
    cp_commit();
    if constexpr (FOLD) {
      const int kb = c * kKbs;
      if (kb > 0 && kb % a.kb_split == 0) {  // split kb / kb_split starts: the finished chain into the running sum
        const bool first = kb == a.kb_split;
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
              sum[i][j][e] = first ? acc[i][j][e] : sum[i][j][e] + acc[i][j][e];
              acc[i][j][e] = 0.f;
            }
      }
    }
    const uint8_t* st = sm + (c % ST) * C::STAGE;
#pragma unroll
    for (int kbl = 0; kbl < kKbs; kbl++) {
      uint32_t A0[2][4], A1[2][4];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const uint8_t* b = st + ((wn * 2 + i) * kKbs + kbl) * TB;
        const uint4 u = *reinterpret_cast<const uint4*>(b + lane * 16), v = *reinterpret_cast<const uint4*>(b + 512 + lane * 16);
        A0[i][0] = u.x, A0[i][1] = v.x, A0[i][2] = u.y, A0[i][3] = v.y;
        A1[i][0] = u.z, A1[i][1] = v.z, A1[i][2] = u.w, A1[i][3] = v.w;
      }
      uint4 xv[8];
#pragma unroll
      for (int j = 0; j < 8; j++)
        xv[j] = *reinterpret_cast<const uint4*>(st + C::WST + ((kbl * C::BM + wm * 64 + j * 8 + g) * 4 + t) * 16);
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) mma(acc[i][j], A0[i], xv[j].x, xv[j].y);  // k16 step 0
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) mma(acc[i][j], A1[i], xv[j].z, xv[j].w);  // then step 1
    }
  }
  cp_wait<0>();
  __syncthreads();

  // epilogue: v (the last chain added to the running sum) → bf16 → smem [act row][w row] → each part's rows
  bf16* Ps = reinterpret_cast<bf16*>(sm);
  constexpr int P = C::PB, V = 8;
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        if constexpr (FOLD) v[e] = sum[i][j][e] + acc[i][j][e];
        else v[e] = acc[i][j][e];
      }
      const int wr = wn * 32 + i * 16 + g, ar = wm * 64 + j * 8 + 2 * t;
      Ps[ar * P + wr] = __float2bfloat16_rn(v[0]), Ps[(ar + 1) * P + wr] = __float2bfloat16_rn(v[1]);
      Ps[ar * P + wr + 8] = __float2bfloat16_rn(v[2]), Ps[(ar + 1) * P + wr + 8] = __float2bfloat16_rn(v[3]);
    }
  __syncthreads();
  for (int p = tid; p < C::BM * (C::BN / V); p += C::NTH) {
    const int r = p / (C::BN / V), q8 = p % (C::BN / V), m = m0 + r, row = (T0 * 16) + q8 * V;
    if (m >= a.M || row >= a.tiles * 16) continue;
    const Part& pt = a.p[part_of(a, row / 16)];
    const int n = row - pt.t0 * 16;  // (parts start at 64-row tiles: an 8-row piece never straddles two)
    if (n >= pt.n) continue;
    const bf16* src = Ps + r * P + q8 * V;
    bf16* dst = pt.y + size_t(m) * pt.ldy + n;
    if (n + V <= pt.n && pt.ldy % 8 == 0 && (reinterpret_cast<uintptr_t>(pt.y) & 15) == 0) {
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
      for (int e = 0; e < V && n + e < pt.n; e++) dst[e] = src[e];
    }
  }
}

template <int WN, int ST, bool FOLD>
void set_smem1() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<WN, ST, FOLD>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<WN, ST>::SMEM));
}
void init() {
  set_smem1<2, 3, false>(), set_smem1<2, 3, true>(), set_smem1<4, 3, false>(), set_smem1<4, 3, true>();
}

// may these Lins (one input) run here at M rows? bf16 copies, the same K and split, ≤ kParts, M > 128
inline bool takes(const Lin* const* Ls, int n, int M) {
  if (n < 1 || n > kParts || M <= 2 * kDecodeRows) return false;
  for (int i = 0; i < n; i++) {
    const Lin& L = *Ls[i];
    if (L.fmt != WMat::BF16 || !L.w || L.k != Ls[0]->k || L.split != Ls[0]->split || L.k % (32 * kKbs) ||
        (L.k / 32 / L.split) % kKbs)
      return false;
  }
  return true;
}

void forward(const Lin* const* Ls, int n, const bf16* x, bf16* const* ys, const int* ldy, int M, cudaStream_t s) {
  Args a{};
  a.np = n, a.x = x, a.M = M, a.K = Ls[0]->k, a.KB = Ls[0]->k / 32, a.kb_split = a.KB / Ls[0]->split;
  int tiles = 0;
  for (int i = 0; i < n; i++) {
    a.p[i] = Part{static_cast<const uint8_t*>(Ls[i]->w), ys[i], ldy[i], Ls[i]->n, tiles};
    tiles += Ls[i]->npad / 16;
  }
  a.tiles = tiles;
  const bool fold = Ls[0]->split > 1;
  auto go = [&](auto wn) {
    constexpr int WN = decltype(wn)::value;
    using C = Cfg<WN, 3>;
    a.MT = cdiv(M, C::BM), a.NT = cdiv(tiles, C::TILES);
    if (fold) kernel<WN, 3, true><<<a.MT * a.NT, C::NTH, C::SMEM, s>>>(a);
    else kernel<WN, 3, false><<<a.MT * a.NT, C::NTH, C::SMEM, s>>>(a);
    CUDA_CHECK(cudaGetLastError());
  };
  // 128 weight rows a CTA when the tiles fill them, else 64 (no padded tiles: e.g. 20 tiles)
  if (tiles % 8 == 0) go(std::integral_constant<int, 4>{});
  else go(std::integral_constant<int, 2>{});
}

}  // namespace p670
