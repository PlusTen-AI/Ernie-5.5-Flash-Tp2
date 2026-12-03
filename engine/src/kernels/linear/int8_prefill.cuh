// int8_prefill.cuh — the large-M path (M > 64) of a Lin's INT8 copy (kInt8Both / kInt8Only, int8_copy.cuh): a tiled
// tensor-core GEMM over the same packed INT8 copy (and its fp16 scales), so prefill steps read the INT8 copy too without
// 64-row passes of the decode kernel. Not a patch (the INT8 copy is a model setting). Included by linear.cu inside its
// anonymous namespace (mma, cp_commit / cp_wait, i8::cvt4, big::cpz).
//
// Bitwise contract (as p098_lin12_prefill.cuh for the 12-bit copy): every output equals lin_kernel's (format kInt8).
// Each MMA is the decode kernel's instruction with identical operands — the int8 bytes turned into the same exact bf16
// operands (i8::cvt4: A0 = k16 step 0, A1 = step 1, the same slots), swap-AB (weight rows on the MMA M side, activation
// rows on N), the same k → slot permutation — and the same chain: per k32 group an fp32 MMA chain from 0 (step 0, then
// step 1), then acc = fma(chain, float(scale), acc) (scale of row g for C slots c0 c1, of row g+8 for c2 c3) over the
// groups in ascending k. K-split shapes (split8 > 1, e.g. 512-row k / v projections) run each split's groups into an
// accumulator from 0 and sum the partials in the decode cluster's order v = P0, v += P1, … in registers (as p670): at
// the first block of split s ≥ 1 the running sum takes the finished accumulator (s = 1: v = P0; then v += P(s−1)) and the
// accumulator restarts from 0; the last one is added at the end. The same bf16 round (or fp32 store) of v. MMA columns
// (activation rows) are independent: the tile, raster and schedule change no value.
// Schedule: a CTA = 4 warps × 32 weight rows (2 m16 tiles each) × all BM activation rows; one k32 block per stage
// (weights 4 KB, scales 256 B, activations BM × 64 B), ST − 1 blocks in flight (cp.async); per block each warp converts
// its two tiles once, then runs the activation n8 tiles in batches of JB (the batch's group chains in registers: step 0
// for the batch, step 1, then the scaled adds — the chains' MMAs are JB · 2 apart).
#pragma once

namespace i8p {

using big::cpz;

struct Args {
  const uint8_t* w;  // INT8 copy: 512 B per (16-row tile, k32 block)
  const uint8_t* s;  // its fp16 scales: 32 B per (tile, block)
  const bf16* x;     // [M, K]
  void* y;           // [M, N]
  int M, N, K, KB, kb_split, tiles;  // tiles = npad / 16
  int MT, NT;                        // CTA tiles along activation rows / weight rows
};

template <int BM_, int ST_, int MINB_, int JB_>
struct Cfg {
  static constexpr int BN = 128, BM = BM_, ST = ST_, MINB = MINB_, JB = JB_, WN = 4;
  static constexpr int TB = i8::TB, SB = i8::SB, MI = 2, NJ = BM / 8, NTH = WN * 32, TILES = BN / 16;
  static constexpr int WST = TILES * TB, SST = TILES * SB, XST = BM * 64, STAGE = WST + SST + XST, PIPE = ST * STAGE;
  static_assert(NJ % JB == 0, "batches");
  template <bool F32> static constexpr int pitch() { return F32 ? BN + 4 : BN + 8; }  // epilogue row (elements)
  // epilogue passes: the tile's activation rows staged in NP slices when they do not fit the pipeline buffers
  template <bool F32> static constexpr int passes() {
    int np = 1;
    while (BM / np > 8 && (BM / np) * pitch<F32>() * (F32 ? 4 : 2) > PIPE) np *= 2;
    return np;
  }
  template <bool F32> static constexpr int smem() {
    return std::max(PIPE, (BM / passes<F32>()) * pitch<F32>() * (F32 ? 4 : 2));
  }
};
// Row: 128 × 128 activation rows, 2 CTAs / SM · Small: 128 × 64, 3 CTAs / SM · Deep: 128 × 64, 5 stages, 2 CTAs / SM ·
// Fold (K-split shapes — small N): 128 × 32, 3 CTAs / SM (the running split sum in registers too; at 64 rows it spills)
using Row = Cfg<128, 3, 2, 4>;
using Small = Cfg<64, 3, 3, 4>;
using Deep = Cfg<64, 5, 2, 4>;
using Fold = Cfg<32, 4, 3, 4>;

// mma with a zero C operand: the group chain's first step (the decode kernel's p = 0, then mma(p, …))
__device__ __forceinline__ void mma0(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}

template <class C, bool F32, bool FOLD>
__global__ void __launch_bounds__(C::NTH, C::MINB) kernel(Args a) {
  constexpr int TB = C::TB, SB = C::SB, MI = C::MI, NJ = C::NJ, JB = C::JB, ST = C::ST;
  extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, wn = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // grouped raster: GM activation tiles share the sweep over all weight tiles (their activations stay in L2)
  constexpr int GM = 8;
  const int per = GM * a.NT, grp = blockIdx.x / per, fm = grp * GM, gm = min(a.MT - fm, GM);
  const int rem = blockIdx.x - grp * per, mt = fm + rem % gm, nt = rem / gm;
  const int T0 = nt * C::TILES, m0 = mt * C::BM, KB = a.KB;

  auto load = [&](int kb, int buf) {  // k32 block kb → stage buffer buf: weights [tile][512 B], scales [tile][32 B], x [row][64 B]
    uint8_t* st = sm + buf * C::STAGE;
    constexpr int PT = TB / 16;
#pragma unroll
    for (int p = tid; p < C::WST / 16; p += C::NTH) {
      const int T = T0 + p / PT;
      const bool ok = T < a.tiles;
      cpz(st + p * 16, a.w + (size_t(ok ? T : 0) * KB + kb) * TB + (p % PT) * 16, ok);
    }
    if (tid < C::SST / 16) {  // two 16-B pieces per tile
      const int T = T0 + tid / 2;
      const bool ok = T < a.tiles;
      cpz(st + C::WST + tid * 16, a.s + (size_t(ok ? T : 0) * KB + kb) * SB + (tid & 1) * 16, ok);
    }
#pragma unroll
    for (int p = tid; p < C::BM * 4; p += C::NTH) {
      const int r = p >> 2, ch = p & 3, m = m0 + r;
      const bf16* src = a.x + size_t(min(m, a.M - 1)) * a.K + kb * 32 + ch * 8;
      cpz(st + C::WST + C::SST + p * 16, src, m < a.M);
    }
  };

  // fragment offsets inside a stage (conflict-free: a warp reads 512 contiguous bytes per 16-B load)
  const int aoff = (wn * MI) * TB + lane * 16;          // + i·TB: weight tile wn·MI + i (row g ‖ row g+8)
  const int soff = C::WST + (wn * MI) * SB + 4 * g;     // + i·SB: fp16 scales of rows g, g+8
  const int boff = C::WST + C::SST + (g * 4 + t) * 16;  // + j·512: activation row 8j+g, k 8t..8t+7

  float acc[MI][NJ][4];
  [[maybe_unused]] float sum[FOLD ? MI : 1][FOLD ? NJ : 1][4];
#pragma unroll
  for (int i = 0; i < MI; i++)
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    if (s < KB) load(s, s);
    cp_commit();
  }
  for (int kb = 0; kb < KB; kb++) {
    cp_wait<ST - 2>();  // block kb has landed
    __syncthreads();    // and every warp is done with block kb − 1: its buffer takes block kb + ST − 1
    if (kb + ST - 1 < KB) load(kb + ST - 1, (kb + ST - 1) % ST);
    cp_commit();
    if constexpr (FOLD) {
      if (kb > 0 && kb % a.kb_split == 0) {  // split kb / kb_split starts: the finished accumulator into the running sum
        const bool first = kb == a.kb_split;
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
          for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
              sum[i][j][e] = first ? acc[i][j][e] : sum[i][j][e] + acc[i][j][e];
              acc[i][j][e] = 0.f;
            }
      }
    }
    const uint8_t* st = sm + (kb % ST) * C::STAGE;
    uint32_t A0[MI][4], A1[MI][4];
    float2 sc[MI];
#pragma unroll
    for (int i = 0; i < MI; i++) {  // lin_kernel's kInt8 operands
      const uint4 w = *reinterpret_cast<const uint4*>(st + aoff + i * TB);  // row g ‖ row g+8
      const uint32_t sv = *reinterpret_cast<const uint32_t*>(st + soff + i * SB);
      sc[i] = __half22float2(*reinterpret_cast<const __half2*>(&sv));
      i8::cvt4(w.x, A0[i][0], A0[i][2]);
      i8::cvt4(w.z, A0[i][1], A0[i][3]);
      i8::cvt4(w.y, A1[i][0], A1[i][2]);
      i8::cvt4(w.w, A1[i][1], A1[i][3]);
    }
#pragma unroll
    for (int j0 = 0; j0 < NJ; j0 += JB) {
      uint4 B[JB];
#pragma unroll
      for (int jj = 0; jj < JB; jj++) B[jj] = *reinterpret_cast<const uint4*>(st + boff + (j0 + jj) * 512);
      float p[MI][JB][4];
#pragma unroll
      for (int jj = 0; jj < JB; jj++)
#pragma unroll
        for (int i = 0; i < MI; i++) mma0(p[i][jj], A0[i], B[jj].x, B[jj].y);  // the group's chain: k16 step 0 from 0
#pragma unroll
      for (int jj = 0; jj < JB; jj++)
#pragma unroll
        for (int i = 0; i < MI; i++) mma(p[i][jj], A1[i], B[jj].z, B[jj].w);  // then step 1
#pragma unroll
      for (int jj = 0; jj < JB; jj++)
#pragma unroll
        for (int i = 0; i < MI; i++) {  // scaled into the accumulator (C rows g: c0 c1, g+8: c2 c3)
          acc[i][j0 + jj][0] = fmaf(p[i][jj][0], sc[i].x, acc[i][j0 + jj][0]);
          acc[i][j0 + jj][1] = fmaf(p[i][jj][1], sc[i].x, acc[i][j0 + jj][1]);
          acc[i][j0 + jj][2] = fmaf(p[i][jj][2], sc[i].y, acc[i][j0 + jj][2]);
          acc[i][j0 + jj][3] = fmaf(p[i][jj][3], sc[i].y, acc[i][j0 + jj][3]);
        }
    }
  }
  cp_wait<0>();
  __syncthreads();

  // epilogue: v (FOLD: the running sum + the last split) → smem [act row][w row] (NP slices of RP activation rows),
  // then 16-B coalesced stores. C fragment: c0 (w-row g, act-row 2t) c1 (g, 2t+1) c2 (g+8, 2t) c3 (g+8, 2t+1).
  using E = typename std::conditional<F32, float, bf16>::type;
  constexpr int P = C::template pitch<F32>(), NP = C::template passes<F32>(), RP = C::BM / NP;
  constexpr int V = 16 / sizeof(E);
  E* Ps = reinterpret_cast<E*>(sm);
  E* y = static_cast<E*>(a.y);
  const int n0 = nt * C::BN;
  const bool vec = a.N % V == 0;
#pragma unroll
  for (int pass = 0; pass < NP; pass++) {
#pragma unroll
    for (int j = 0; j < NJ; j++) {
      const int r8 = j * 8;  // first activation row of n8 tile j in the CTA tile
      if (r8 / RP != pass) continue;
#pragma unroll
      for (int i = 0; i < MI; i++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          if constexpr (FOLD) v[e] = sum[i][j][e] + acc[i][j][e];
          else v[e] = acc[i][j][e];
        }
        const int wr = (wn * MI + i) * 16 + g, ar = r8 - pass * RP + 2 * t;
        if constexpr (F32) {
          Ps[ar * P + wr] = v[0], Ps[(ar + 1) * P + wr] = v[1];
          Ps[ar * P + wr + 8] = v[2], Ps[(ar + 1) * P + wr + 8] = v[3];
        } else {
          Ps[ar * P + wr] = __float2bfloat16_rn(v[0]), Ps[(ar + 1) * P + wr] = __float2bfloat16_rn(v[1]);
          Ps[ar * P + wr + 8] = __float2bfloat16_rn(v[2]), Ps[(ar + 1) * P + wr + 8] = __float2bfloat16_rn(v[3]);
        }
      }
    }
    __syncthreads();
    for (int p = tid; p < RP * (C::BN / V); p += C::NTH) {
      const int r = p / (C::BN / V), q = p % (C::BN / V), m = m0 + pass * RP + r, n = n0 + q * V;
      if (m >= a.M || n >= a.N) continue;
      const E* src = Ps + r * P + q * V;
      E* dst = y + size_t(m) * a.N + n;
      if (vec) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      } else {
        for (int e = 0; e < V && n + e < a.N; e++) dst[e] = src[e];
      }
    }
    if (pass + 1 < NP) __syncthreads();
  }
}

template <class C, bool F32, bool FOLD>
void set_smem1() {
  CUDA_CHECK(cudaFuncSetAttribute(kernel<C, F32, FOLD>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::template smem<F32>()));
}
template <bool F32>
void set_smem() {
  set_smem1<Row, F32, false>(), set_smem1<Small, F32, false>(), set_smem1<Deep, F32, false>(), set_smem1<Fold, F32, true>();
}
void init() { set_smem<false>(), set_smem<true>(); }

int g_force = -1;  // tests: -1 = pick(), 0 = Row, 1 = Small, 2 = Deep (split-1 shapes; K-split shapes: Fold)

// CTAs at M (the M ≤ 128 test of forward_q8: fewer than one per SM → 64-row decode passes instead)
inline int ctas(const Lin& L, int M) { return cdiv(M, L.split8 > 1 ? Fold::BM : Small::BM) * cdiv(L.npad, Small::BN); }

// tile of a split-1 shape — scheduling only, the tile never changes a value. GB10, ms (median of 5) at M 4096 / 8192,
// K4608→N7552: Row 3.74 / 7.36 · Small 3.76 / 7.36 · Deep 3.89 / 7.77 (bf16 copy, P004: 3.31 / 6.43); K3072→N4608: Row
// 1.52 / 3.01 · Small 1.51 / 3.01 · Deep 1.60 / 3.18 — Row above 128 rows, Small up to it (more CTAs)
inline int pick(const Lin& L, int M) {
  if (g_force >= 0) return g_force;
  (void)L;
  return M <= 2 * kDecodeRows ? 1 : 0;
}

template <class C, bool F32, bool FOLD>
void launch(const Lin& L, const bf16* x, void* y, int M, cudaStream_t s) {
  Args a{L.q8, L.q8s, x, y, M, L.n, L.k, L.k / 32, L.k / 32 / L.split8, L.npad / 16, cdiv(M, C::BM), cdiv(L.npad, C::BN)};
  kernel<C, F32, FOLD><<<a.MT * a.NT, C::NTH, C::template smem<F32>(), s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

template <bool F32>
void forward(const Lin& L, const bf16* x, void* y, int M, cudaStream_t s) {
  if (L.split8 > 1) return launch<Fold, F32, true>(L, x, y, M, s);
  switch (pick(L, M)) {
    case 0: return launch<Row, F32, false>(L, x, y, M, s);
    case 2: return launch<Deep, F32, false>(L, x, y, M, s);
    default: return launch<Small, F32, false>(L, x, y, M, s);
  }
}

}  // namespace i8p
