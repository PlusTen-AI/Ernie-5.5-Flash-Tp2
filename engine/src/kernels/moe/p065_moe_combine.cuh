// p065_moe_combine.cuh — P2702 moe_combine: the routed experts of a prefill call (M > 64 rows) without the per-pair
// fp32 y round trip and with the routing plan in one launch; included by moe.cu after P2701 (its layouts and its up
// kernel k_mm37<true> unchanged).
//   plan : plan() — two small launches (moe_common plan_count / plan_place, from this patch's k_plan65a / b) build what
//          k_plan ×2 + k_scan + k_tiles37 built (cnt / off / act / nact / prow / pidx, an expert's pairs in (row, slot)
//          order, and P2701's tile list), plus pair → row·10 + slot.
//   down : k_dn65 — P2701's down tile (256 latent rows × ≤ 64 pairs of one expert, the same MMA chain per output) with
//          the combine in its epilogue. part[row] = Σ_slot w·y in slot order is a chain per (row, 64 latent dims):
//          a pair's y is applied by the lane that finds the chain at its slot (the running fp32 sum kept in an
//          L2-resident buffer), otherwise parked (written to the base's y buffer) and applied by whichever owner
//          reaches that slot — lock-free (one atomic state word per chain: next slot ‖ parked mask), nobody waits;
//          the 10th application writes the output. CTAs take the tiles latent-block-major (2 256-row blocks a
//          pass, an expert's tiles in id order inside a pass), so a pass's running sums stay in L2.
// Bitwise the base: every y is P2701's MMA chain; every row's sum is the base k_combine's FFMA chain
// a = fma(w0, y0, 0), a = fma(wk, yk, a) for k = 1 … 9 in slot order, rounded once (bf16) at the end.
namespace p065 {

using p037::kNP;
using p037::kSmem;
constexpr int kYS = 68;  // staged y row stride (floats): conflict-free stores from the MMA layout, aligned float4 reads

// ordered-chain primitives: kernels/moe_common/sync.cuh
using moe_common::atom_cas;
using moe_common::atom_or;
using moe_common::ld_acquire;
using moe_common::ldcg4;
using moe_common::ldcg4p;
using moe_common::pol_last;
using moe_common::st_rlx;
using moe_common::stcg4;
using moe_common::stcg4p;

// ------------------------------------------------------------------------------------------------------------ plan
// Two small launches over kPC chunks of the P ids (pair i = row·10 + slot), moe_common's counting sort: a: each CTA
// counts its chunk per expert. b: each CTA derives its chunk's base inside every expert and the expert offsets, then
// places its chunk, so an expert's pairs come out in pair-index ((row, slot)) order, exactly the base's plan. CTA 0
// also writes cnt / off / act / nact and P2701's tile list (PlanOut).
constexpr int kPC = 64;

struct PlanOut {  // the base plan's records (cnt, off, act, nact, prow, pidx), P2701's tiles, pair → row·10 + slot
  int *cnt, *off, *act, *nact, *prow, *pidx, *pfl;
  int2* tiles;
  int* ntiles;
  __device__ __forceinline__ void expert(int e, int c, int oc, int nt, int on, int oa) const {
    cnt[e] = c, off[e] = oc;
    if (c > 0) act[oa] = e;
    for (int j = 0; j < nt; j++) tiles[on + j] = make_int2(e, j * kNP);
  }
  __device__ __forceinline__ void total(int np, int nt, int na) const { off[kExperts] = np, *ntiles = nt, *nact = na; }
  __device__ __forceinline__ void pair(int p, int i) const { prow[p] = i / kTopK, pfl[p] = i, pidx[i] = p; }
};
inline void plan(MoeScratch* S, const int* ids, int P, cudaStream_t s) {
  moe_common::plan_count<kExperts, kPC, false><<<kPC, 256, 0, s>>>(ids, P, S->phist);
  moe_common::plan_place<kExperts, kNP, kPC, false><<<kPC, kExperts, 0, s>>>(
      ids, P, S->phist, PlanOut{S->cnt, S->off, S->act, S->nact, S->prow, S->pidx, S->pfl, S->tiles, S->ntiles});
}

// ------------------------------------------------------------------------------------------------------------ chain
// One lane, pair p (y: its 64 values of latent dims col … col+63, in shared memory). Chain state (row, by, rq):
// bits 0–3 the next slot to apply, bit 8 + j slot j parked. Applying = a = fma(w, y, a) into the running sum.
__device__ __forceinline__ void put8(float* o, const float* a) {
  *reinterpret_cast<float4*>(o) = make_float4(a[0], a[1], a[2], a[3]);
  *reinterpret_cast<float4*>(o + 4) = make_float4(a[4], a[5], a[6], a[7]);
}
__device__ __forceinline__ void put8(bf16* o, const float* a) {
  *reinterpret_cast<uint4*>(o) =
      make_uint4(gk::pack_bf16x2(a[0], a[1]), gk::pack_bf16x2(a[2], a[3]), gk::pack_bf16x2(a[4], a[5]), gk::pack_bf16x2(a[6], a[7]));
}

template <class OutT>
__device__ __forceinline__ void chain(int p, int col, uint32_t* sp, const float* y, const int* __restrict__ pfl,
                                      const int* __restrict__ pidx, const float* __restrict__ wts, float* run,
                                      float* park, OutT* part, int ld) {
  const int fl = pfl[p], row = fl / kTopK, k = fl % kTopK;
  uint32_t s = ld_acquire(sp);
  bool own = (s & 15u) == uint32_t(k);
  if (!own) {  // park, then tell the chain; if it reached k meanwhile (its owner let go at k), it is ours after all
    float* pk = park + (size_t)p * kLatent + col;
#pragma unroll
    for (int m = 0; m < 16; m++) stcg4(pk + 4 * m, *reinterpret_cast<const float4*>(y + 4 * m));
    own = (atom_or(sp, 1u << (8 + k)) & 15u) == uint32_t(k);
  }
  if (!own) return;
  const uint64_t pl = pol_last();
  float a[64];
  float* rp = run + (size_t)row * kLatent + col;
  {
    const float wk = wts[fl];
    if (k == 0) {
#pragma unroll
      for (int m = 0; m < 64; m++) a[m] = __fmaf_rn(wk, y[m], 0.f);
    } else {
#pragma unroll
      for (int m = 0; m < 16; m++) {
        const float4 v = ldcg4p(rp + 4 * m, pl);
        a[4 * m] = __fmaf_rn(wk, y[4 * m], v.x), a[4 * m + 1] = __fmaf_rn(wk, y[4 * m + 1], v.y);
        a[4 * m + 2] = __fmaf_rn(wk, y[4 * m + 2], v.z), a[4 * m + 3] = __fmaf_rn(wk, y[4 * m + 3], v.w);
      }
    }
  }
  int j = k + 1;
  for (;;) {
    s = ld_acquire(sp);
    while (j < kTopK && (s >> (8 + j) & 1u)) {  // parked successors, in slot order
      const float wj = wts[row * kTopK + j];
      const float* pk = park + (size_t)pidx[row * kTopK + j] * kLatent + col;
#pragma unroll
      for (int m = 0; m < 16; m++) {
        const float4 v = ldcg4(pk + 4 * m);
        a[4 * m] = __fmaf_rn(wj, v.x, a[4 * m]), a[4 * m + 1] = __fmaf_rn(wj, v.y, a[4 * m + 1]);
        a[4 * m + 2] = __fmaf_rn(wj, v.z, a[4 * m + 2]), a[4 * m + 3] = __fmaf_rn(wj, v.w, a[4 * m + 3]);
      }
      j++;
    }
    if (j == kTopK) {  // the row's sum is complete: write it, reset the chain for the next call
      OutT* o = part + (size_t)row * ld + col;
#pragma unroll
      for (int m = 0; m < 8; m++) put8(o + 8 * m, a + 8 * m);
      st_rlx(sp, 0u);
      return;
    }
#pragma unroll
    for (int m = 0; m < 16; m++) stcg4p(rp + 4 * m, make_float4(a[4 * m], a[4 * m + 1], a[4 * m + 2], a[4 * m + 3]), pl);
    if (atom_cas(sp, s, (s & ~15u) | uint32_t(j)) == s) return;  // let go at j (fails only if a slot got parked)
  }
}

// ------------------------------------------------------------------------------------------------------------ down
// grid: tiles × 8 latent blocks, CTA t → pass t / (tiles·BPP), inside it tile-major (expert id order), BPP blocks.
template <int BPP, class OutT, bool CS>
__global__ void __launch_bounds__(256, 2) k_dn65(const uint2* __restrict__ W, const uint8_t* __restrict__ WS,
                                                 const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                 const int* __restrict__ off, const int2* __restrict__ tiles,
                                                 const int* __restrict__ ntiles, const int* __restrict__ pfl,
                                                 const int* __restrict__ pidx, const float* __restrict__ wts,
                                                 float* run, float* park, uint32_t* cst, OutT* part, int ld) {
  constexpr int kKC = p037::kKC, kST = p037::kST, kXS = p037::kXS, kSS = p037::kSS, kWB = p037::kWB,
                kWSB = p037::kWSB, kStageB = p037::kStageB;
  constexpr int KB = kDnKB, XROW = kInterR, SROW = XROW / 32, NS = KB / kKC;
  const int ntl = *ntiles, t = blockIdx.x;
  if (t >= ntl * 8) return;
  const int per = ntl * BPP, pass = t / per, rr = t - pass * per;
  const int2 tile = tiles[rr / BPP];
  const int by = pass * BPP + rr % BPP;
  const int e = tile.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int p0 = off[e], np = off[e + 1] - p0;
  const int rq = warp >> 1, ph = warp & 1;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sxs = smem + kST * kStageB;
  const uint2* wbase = W + (size_t)e * kDnWords + (size_t)(16 * by) * KB * 32;
  const uint8_t* wsbase = CS ? WS + (size_t)e * kDnCs + (size_t)(16 * by) * kDnCT
                             : WS + (size_t)e * kDnScales + (size_t)(16 * by) * KB * 16;
  const int rho = g + 8 * (lane & 1);
  const int q0 = tile.y, nq = min(kNP, np - q0);
  const int my_q = tid >> 2, my_c = tid & 3;
  const bool my_ok = my_q < nq;
  const uint8_t* my_x = xq + (size_t)(my_ok ? p0 + q0 + my_q : 0) * XROW;
  auto load = [&](int st, int buf) {
    uint8_t* sw = smem + buf * kStageB;
    const int kb0 = st * kKC;
#pragma unroll
    for (int i = tid; i < kWB / 16; i += 256) {
      const int tl = i / (kKC * 16), pc = i % (kKC * 16);
      gk::cp16(sw + i * 16, reinterpret_cast<const uint8_t*>(wbase + ((size_t)tl * KB + kb0) * 32) + pc * 16, true);
    }
    if constexpr (CS) {  // P1200: tile tid's offset words of steps kb0, kb0 + 1
      if (tid < 16) p037::cp_async8(sw + kWB + tid * 8, wsbase + (size_t)tid * kDnCT + 16 + kb0 * 4);
    } else if (tid < kWSB / 16) {
      const int tl = tid / kKC, pc = tid % kKC;
      gk::cp16(sw + kWB + tid * 16, wsbase + ((size_t)tl * KB + kb0 + pc) * 16, true);
    }
    if (kKC * 32 / 16 == 4 || my_c < kKC * 2)
      gk::cp16(sw + kWB + kWSB + my_q * kXS + my_c * 16, my_x + kb0 * 32 + my_c * 16, my_ok);
  };
  for (int i = tid; i < kNP * (SROW / 4); i += 256) {
    const int q = i / (SROW / 4), c4 = i % (SROW / 4);
    const bool ok = q < nq;
    p037::cp_async4(sxs + q * kSS + c4 * 4, xs + (size_t)(ok ? p0 + q0 + q : 0) * SROW + c4 * 4, ok);
  }
  if (CS && tid < 16) gk::cp16(smem + p037::kBaseOff + tid * 16, wsbase + (size_t)tid * kDnCT, true);
  uint32_t bse[4] = {0, 0, 0, 0};
#pragma unroll
  for (int s = 0; s < kST - 1; s++) {
    load(s, s);
    gk::cp_commit();
  }
  float acc[4][4][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int b = 0; b < 4; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  const int ntv = min(4, max(0, (nq - 32 * ph + 7) / 8));
#pragma unroll 1
  for (int st = 0; st < NS; st++) {
    gk::cp_wait<kST - 2>();
    __syncthreads();
    if constexpr (CS) {
      if (st == 0) {
#pragma unroll
        for (int mt = 0; mt < 4; mt++) bse[mt] = smem[p037::kBaseOff + (4 * rq + mt) * 16 + rho];
      }
    }
    if (st + kST - 1 < NS) load(st + kST - 1, (st + kST - 1) % kST);
    gk::cp_commit();
    const uint8_t* sw = smem + (st % kST) * kStageB;
    const uint8_t* sx = sw + kWB + kWSB;
#pragma unroll
    for (int kbl = 0; kbl < kKC; kbl++) {
      const int kb = st * kKC + kbl;
      uint32_t A[4][4], sa[4];
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        const int tl = 4 * rq + mt;
        const uint2 w = *reinterpret_cast<const uint2*>(sw + ((tl * kKC + kbl) * 32 + lane) * 8);
        A[mt][0] = gk::e2m1x4_expand(w.x & 0xFFFF), A[mt][1] = gk::e2m1x4_expand(w.x >> 16);
        A[mt][2] = gk::e2m1x4_expand(w.y & 0xFFFF), A[mt][3] = gk::e2m1x4_expand(w.y >> 16);
        if constexpr (CS)
          sa[mt] = cs_d(*reinterpret_cast<const uint32_t*>(sw + kWB + tl * 8 + kbl * 4), rho) + bse[mt];
        else
          sa[mt] = sw[kWB + (tl * kKC + kbl) * 16 + g + 8 * (lane & 1)];
      }
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        if (nt < ntv) {
          const int q = 32 * ph + 8 * nt + g;
          const uint8_t* p = sx + q * kXS + kbl * 32 + 4 * tq;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(p), b1 = *reinterpret_cast<const uint32_t*>(p + 16);
          const uint32_t sb = sxs[q * kSS + kb];
#pragma unroll
          for (int mt = 0; mt < 4; mt++)
            gk::mma_e2m1_e4m3(acc[mt][nt], A[mt][0], A[mt][1], A[mt][2], A[mt][3], b0, b1, sa[mt], sb);
        }
      }
    }
  }
  gk::cp_wait<0>();
  __syncthreads();  // the stages are free: stage y per warp (16 pairs × 64 dims at a time) and run the chains
  float* ysw = reinterpret_cast<float*>(smem) + warp * 16 * kYS;
  const int col = 256 * by + 64 * rq;
#pragma unroll
  for (int hh = 0; hh < 2; hh++) {
    __syncwarp();
#pragma unroll
    for (int n2 = 0; n2 < 2; n2++)
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int i = 0; i < 4; i++)
          ysw[(8 * n2 + 2 * tq + (i & 1)) * kYS + 16 * mt + g + (i < 2 ? 0 : 8)] = acc[mt][2 * hh + n2][i];
    __syncwarp();
    const int q = 32 * ph + 16 * hh + lane;
    if (lane < 16 && q < nq) {
      const int p = p0 + q0 + q;
      const int row = pfl[p] / kTopK;
      chain<OutT>(p, col, cst + ((size_t)row * 8 + by) * 4 + rq, ysw + lane * kYS, pfl, pidx, wts, run, park, part,
                  ld);
    }
  }
}

template <bool CS, class OutT>
void run(const MoeExperts* E, MoeScratch* S, const uint8_t* xq, const uint8_t* xs, const int* ids, const float* w,
         int M, OutT* part, int ld, cudaStream_t s) {
  constexpr int BPP = 2;  // 256-row latent blocks a pass: 4 passes (h read 4×), running sums of a pass 8.4 MB at 4096 rows
  constexpr int sm = p037::smem_of<CS>();
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(p037::k_mm37<true, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    CUDA_CHECK(cudaFuncSetAttribute(k_dn65<BPP, OutT, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm));
    return true;
  }();
  (void)attr;
  const int P = M * kTopK;
  const int bound = cdiv(P, kNP) + std::min(P, kExperts);
  plan(S, ids, P, s);
  CUDA_CHECK(cudaGetLastError());
  p037::k_mm37<true, CS><<<dim3(8, bound), 256, sm, s>>>(E->up, CS ? E->upc : E->ups, xq, xs, S->off, S->tiles,
                                                          S->ntiles, S->prow, S->hq, S->hs, nullptr);
  CUDA_CHECK(cudaGetLastError());
  k_dn65<BPP, OutT, CS><<<bound * 8, 256, sm, s>>>(E->dn, CS ? E->dnc : E->dns, S->hq, S->hs, S->off, S->tiles,
                                                    S->ntiles, S->pfl, S->pidx, w, S->run, S->y, S->cst, part, ld);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace p065
