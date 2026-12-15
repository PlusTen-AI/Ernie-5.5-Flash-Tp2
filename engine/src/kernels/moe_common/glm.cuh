// glm.cuh — moe_common: the format-free parts of the GLM MoE kernels (header only; MODEL: GLM-5.3-Flash — 288 experts,
// hidden 4096 — and GLM-5.3 — 256 experts, hidden 6144), instantiated by the model's kernels/moe .cu with its shapes.
// Moved token for token from the two models' moe.cu, where the same code stood with the shape constants spelled out:
//   DecPlanT, dec_plan, dec_tail   kDec's routing tail items (4 rows each: the model's routing function, the rows'
//                                  expert masks) and the plan one warp builds after the last of them — experts by id,
//                                  rows ascending, row groups of GR, combine slots = the row's experts in id order
//   k_pf_topk                      kPrefill's routing (a warp a row) and the 64-row block expert masks
//   k_pf_scan, k_pf_scan_rng, k_pf_place   the prefill plan from the block masks: an expert's rows in earlier blocks
//                                  (bbase), its first pair, tiles of TP pairs in expert order; P2727's tiles of a range of
//                                  blocks; a pair's row, combine slot and weight
//   k_pack_router, k_pf_router, k_pf_router2   the bf16 router as mma A fragments [E / 16 tiles][H / 16 k-steps][32
//                                  lanes] and the prefill router: CTA = 32 rows × all experts, two expert tiles a warp,
//                                  rows through a 2-stage cp.async ring of 128 k, per part one chain of 8 k-steps from 0
//                                  added in part order (the kDec router items' fold); P2602: 64-row CTAs with the
//                                  model's x quantization of the stage's rows fused in
//   ChainA4                        the down tiles' combine-chain policy (chain.cuh chain16, a model's chain32): y parked
//                                  as bf16, a row's combine slots, out = bf16(routed) (+ shared, one bf16 add)
// Shapes (template parameters): E experts (a multiple of 32: E / 32 a lane in the plans, E / 16 router tiles, one
// thread an expert in the scans), K slots a row, H hidden (H / 128 router parts), DecMax decode rows, GR expert row
// group, TP pairs a prefill tile. The model's policy stays the model's: Route (its routing function: score, bias,
// weight rule — GLM-5.3 IEEE sigmoid and divide, GLM-5.3-Flash its fast forms), Q (the x quantization of its expert
// format: MXFP4 / NVFP4), Stamp (its tests' timestamps), and its args / sync structs (read by member name: a.M, a.P,
// a.S->msk, …).
// Why not plan.cuh (the counting-sort plan ERNIE / HY4 / Ergo / Inkling take): this decode plan is one warp inside the
// persistent kDec launch, built from the tail items' row masks, not two launches over the ids; the prefill plan keeps
// the per-64-row-block bases bbase [block][E], which k_pf_place and P2727's range tiles (k_pf_scan_rng) read again and
// plan.cuh's chunk counts [PC][E] do not give. Each expert's pairs would come out in the same row order, but in other
// launches — a different kernel, not a move.
#pragma once
#include <cstdint>

#include "core/common.h"
#include "kernels/moe_common/sync.cuh"

namespace PLUS_NS {
namespace moe_common {
namespace glm {

// ---- device helpers --------------------------------------------------------------------------------------------------
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(void* s, const void* g, bool pred = true) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(s)), "l"(g), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t (&d)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
// D += A · B, m16n8k16 bf16 × bf16 → fp32
__device__ __forceinline__ void mma(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint2 pack_bf16x4(float4 v) {
  const uint32_t lo = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.x))) |
                      uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.y))) << 16;
  const uint32_t hi = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.z))) |
                      uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(v.w))) << 16;
  return make_uint2(lo, hi);
}
__device__ __forceinline__ float4 unpack_bf16x4(uint2 u) {
  return make_float4(bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y));
}

// no timestamps (the model's tests may stamp the tail and the plan: stamp(a, k) at the points dec_tail names)
struct NoStamp {
  template <class A>
  __device__ __forceinline__ void operator()(const A&, int) const {}
};

// ---- kDec: the plan (one warp, after every tail item) ------------------------------------------------------------------
template <int E, int DecMax, int K, int GR>
struct DecPlanT {
  int ngrp, npair, ndist, pad;
  int4 grp[E + DecMax * K / GR];  // (expert, first pair, rows, -)
  int prow[DecMax * K];           // row of a pair (pairs by expert id, rows ascending)
  int rpair[DecMax * K];          // [row][combine slot] → pair (combine slots: the row's experts in id order)
  int ids[DecMax * K];            // [row][slot] expert
  float wts[DecMax * K];          // [row][slot] weight (routing slots: argmax rounds)
  float cw[DecMax * K];           // [row][combine slot] weight
  int eoff[E];                    // first pair of an expert (plan scratch)
};

// a: the launch's args — a.M rows, a.P the plan (DecPlanT), a.S->msk [E][DecMax / 32] the tail items' expert row masks
// (zeroed here for the next call), a.S->plan_ready (released). stamp(a, 1) by lane 0 just before the release.
template <int E, int DecMax, int K, int GR, class A, class Stamp>
__device__ void dec_plan(const A& a, int lane, Stamp stamp) {
  static_assert(E % 32 == 0 && DecMax % 32 == 0, "E / 32 experts a lane, row masks of 32");
  constexpr int LJ = E / 32;
  __threadfence();
  const int M = a.M, NW = (M + 31) >> 5;
  auto* P = a.P;
  unsigned m[LJ][DecMax / 32];
  int cnt[LJ], sd = 0, sc = 0, sg = 0;
#pragma unroll
  for (int i = 0; i < LJ; i++) {  // lane owns experts LJ·lane … LJ·lane + LJ − 1 (id order across lanes)
    const int e = LJ * lane + i;
    cnt[i] = 0;
#pragma unroll
    for (int w = 0; w < DecMax / 32; w++) {
      m[i][w] = w < NW ? __ldcg(&a.S->msk[e][w]) : 0u;
      cnt[i] += __popc(m[i][w]);
    }
    sd += cnt[i] > 0;
    sc += cnt[i];
    sg += (cnt[i] + GR - 1) / GR;
  }
  int id = sd, ic = sc, ig = sg;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int xd = __shfl_up_sync(~0u, id, o), xc = __shfl_up_sync(~0u, ic, o), xg = __shfl_up_sync(~0u, ig, o);
    if (lane >= o) { id += xd; ic += xc; ig += xg; }
  }
  int pb = ic - sc, gb = ig - sg;
#pragma unroll
  for (int i = 0; i < LJ; i++) {
    const int e = LJ * lane + i;
    P->eoff[e] = pb;
    if (cnt[i]) {
      for (int g = 0; g * GR < cnt[i]; g++) P->grp[gb + g] = make_int4(e, pb + GR * g, min(GR, cnt[i] - GR * g), 0);
      int k = pb;
#pragma unroll
      for (int w = 0; w < DecMax / 32; w++)
        for (unsigned b = m[i][w]; b; b &= b - 1) P->prow[k++] = 32 * w + __ffs(b) - 1;
    }
    pb += cnt[i];
    gb += (cnt[i] + GR - 1) / GR;
  }
  __syncwarp();
  for (int idx = lane; idx < M * K; idx += 32) {  // combine slot (the expert's rank by id in the row) → pair
    const int row = idx / K, e = __ldcg(&P->ids[idx]);
    int rank = 0, pos = 0;
#pragma unroll
    for (int w = 0; w < DecMax / 32; w++)
      if (w < (row >> 5)) rank += __popc(__ldcg(&a.S->msk[e][w]));
    rank += __popc(__ldcg(&a.S->msk[e][row >> 5]) & ((1u << (row & 31)) - 1u));
#pragma unroll
    for (int j = 0; j < K; j++) pos += __ldcg(&P->ids[row * K + j]) < e;
    P->rpair[row * K + pos] = __ldcg(&P->eoff[e]) + rank;
    P->cw[row * K + pos] = __ldcg(&P->wts[idx]);
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < LJ; i++)
#pragma unroll
    for (int w = 0; w < DecMax / 32; w++)
      if (w < NW) a.S->msk[LJ * lane + i][w] = 0u;
  if (lane == 31) {
    P->ngrp = ig;
    P->npair = ic;
    P->ndist = id;
  }
  __threadfence();
  __syncwarp();
  if (lane == 0) {
    stamp(a, 1);
    atomicExch(&a.S->plan_ready, 1u);
  }
}

// tail item ti: rows 4·ti … 4·ti + 3, once the router items of their row group (RG rows, RT tiles) are done — route
// (the model's routing function: lane k < K gets slot k's (id, w)) → a.P->ids / wts (+ a.ids_out / a.w_out), the
// expert row masks; the last tail item (a.S->taildone ticket) builds the plan. stamp(a, 6) / (a, 7): tail item 0 started
// / routed (lane 0), stamp(a, 5): the last one before the plan.
template <int E, int DecMax, int K, int GR, int RG, int RT, class A, class Route, class Stamp>
__device__ __forceinline__ void dec_tail(const A& a, int ti, int lane, int ntail, Route route, Stamp stamp) {
  const int M = a.M, r0 = 4 * ti;
  wait_ge(&a.S->rgdone[r0 / RG], RT, lane);
  __threadfence();
  if (ti == 0 && lane == 0) stamp(a, 6);
  for (int row = r0; row < min(r0 + 4, M); row++) {
    int id;
    float w;
    route(a.logits + size_t(row) * E, a.bias, lane, id, w);
    if (lane < K) {
      a.P->ids[row * K + lane] = id;
      a.P->wts[row * K + lane] = w;
      if (a.ids_out) a.ids_out[row * K + lane] = id;
      if (a.w_out) a.w_out[row * K + lane] = w;
      atomicOr(&a.S->msk[id][row >> 5], 1u << (row & 31));
    }
  }
  if (ti == 0 && lane == 0) stamp(a, 7);
  if (ticket(&a.S->taildone, lane) == unsigned(ntail - 1)) {
    if (lane == 0) stamp(a, 5);
    dec_plan<E, DecMax, K, GR>(a, lane, stamp);
  }
}

// ---- kPrefill: routing and the plan ----------------------------------------------------------------------------------
// top-K per row (warp per row, Route) → ids / wts [M][K] (+ ids_out / w_out), per 64-row block expert row masks bmsk
template <int E, int K, class Route>
__global__ void __launch_bounds__(256) k_pf_topk(const float* __restrict__ logits, const float* __restrict__ bias, int M,
                                                 int* ids, float* wts, unsigned long long* bmsk, int* ids_out,
                                                 float* w_out) {
  const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= M) return;
  int id;
  float w;
  Route()(logits + size_t(row) * E, bias, lane, id, w);
  if (lane < K) {
    ids[row * K + lane] = id;
    wts[row * K + lane] = w;
    if (ids_out) ids_out[row * K + lane] = id;
    if (w_out) w_out[row * K + lane] = w;
    atomicOr(&bmsk[size_t(row >> 6) * E + id], 1ull << (row & 63));
  }
}

// one CTA of E threads, thread e = expert e: rows of e in earlier blocks, pairs of e, first pair; tiles of TP pairs
// (expert order); meta[0] tiles, meta[1] experts used
template <int E, int TP>
__global__ void __launch_bounds__(E) k_pf_scan(const unsigned long long* __restrict__ bmsk, int nblk, int* bbase,
                                               int* eoff, int4* tiles, int* meta) {
  constexpr int NWp = E / 32;
  __shared__ int ws[NWp][3];
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  int cnt = 0;
  for (int b0 = 0; b0 < nblk; b0 += 16) {
    int c[16];
#pragma unroll
    for (int j = 0; j < 16; j++) c[j] = b0 + j < nblk ? __popcll(__ldg(bmsk + size_t(b0 + j) * E + e)) : 0;
#pragma unroll
    for (int j = 0; j < 16; j++)
      if (b0 + j < nblk) {
        bbase[(b0 + j) * E + e] = cnt;
        cnt += c[j];
      }
  }
  const int nt = (cnt + TP - 1) / TP, used = cnt > 0;
  int ic = cnt, it = nt, iu = used;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int xc = __shfl_up_sync(~0u, ic, o), xt = __shfl_up_sync(~0u, it, o), xu = __shfl_up_sync(~0u, iu, o);
    if (lane >= o) { ic += xc; it += xt; iu += xu; }
  }
  if (lane == 31) { ws[w][0] = ic; ws[w][1] = it; ws[w][2] = iu; }
  __syncthreads();
  int pc = ic - cnt, pt = it - nt;
  for (int i = 0; i < w; i++) { pc += ws[i][0]; pt += ws[i][1]; }
  eoff[e] = pc;
  for (int j = 0; j < nt; j++) tiles[pt + j] = make_int4(e, pc + TP * j, min(TP, cnt - TP * j), 0);
  if (e == E - 1) {
    int tt = 0, uu = 0;
    for (int i = 0; i < NWp; i++) { tt += ws[i][1]; uu += ws[i][2]; }
    meta[0] = tt;
    meta[1] = uu;
  }
}

// P2727: the down tiles (TP pairs) of the rows of the 64-row blocks [b0, b1) only — a row sweep of the pass. An expert's
// pairs ascend with the row, so its pairs of those rows are eoff[e] + bbase[b0][e] … (k_pf_scan's prefix counts); one
// CTA, thread e = expert e, tiles in expert order; meta[0] = tiles
template <int E, int TP>
__global__ void __launch_bounds__(E) k_pf_scan_rng(const unsigned long long* __restrict__ bmsk, int b0, int b1,
                                                   const int* __restrict__ bbase, const int* __restrict__ eoff,
                                                   int4* tiles, int* meta) {
  constexpr int NWp = E / 32;
  __shared__ int ws[NWp];
  const int e = threadIdx.x, lane = e & 31, w = e >> 5;
  int cnt = 0;
  for (int b = b0; b < b1; b++) cnt += __popcll(__ldg(bmsk + size_t(b) * E + e));
  const int nt = (cnt + TP - 1) / TP, first = __ldg(eoff + e) + __ldg(bbase + size_t(b0) * E + e);
  int it = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int xt = __shfl_up_sync(~0u, it, o);
    if (lane >= o) it += xt;
  }
  if (lane == 31) ws[w] = it;
  __syncthreads();
  int pt = it - nt;
  for (int i = 0; i < w; i++) pt += ws[i];
  for (int j = 0; j < nt; j++) tiles[pt + j] = make_int4(e, first + TP * j, min(TP, cnt - TP * j), 0);
  if (e == E - 1) {
    int tt = 0;
    for (int i = 0; i < NWp; i++) tt += ws[i];
    meta[0] = tt;
  }
}

// a pair (row, slot) → its place: prow [pair] = row, rpair [row][combine slot] = pair, pslot [pair] = combine slot,
// cw [row][combine slot] = its weight (the combine slot: the expert's rank by id among the row's K)
template <int E, int K>
__global__ void k_pf_place(const int* __restrict__ ids, const unsigned long long* __restrict__ bmsk,
                           const int* __restrict__ bbase, const int* __restrict__ eoff, const float* __restrict__ w,
                           int M, int* prow, int* rpair, int* pslot, float* cw) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * K) return;
  const int row = i / K, e = ids[i], b = row >> 6;
  const int pair = eoff[e] + bbase[b * E + e] + __popcll(bmsk[size_t(b) * E + e] & ((1ull << (row & 63)) - 1ull));
  int pos = 0;  // combine slot: the expert's rank by id among the row's K
#pragma unroll
  for (int j = 0; j < K; j++) pos += ids[row * K + j] < e;
  prow[pair] = row;
  rpair[row * K + pos] = pair;
  pslot[pair] = pos;
  cw[row * K + pos] = w[i];
}

// ---- the router --------------------------------------------------------------------------------------------------------
// router bf16 [E][H] → A fragments rt[tile][ks][lane] = {(r, 2q), (r+8, 2q), (r, 2q+8), (r+8, 2q+8)} pairs
template <int E, int H>
__global__ void k_pack_router(const bf16* __restrict__ w, uint4* rt) {
  constexpr int kRT = E / 16;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kRT * (H / 16) * 32) return;
  const int lane = i & 31, ks = (i >> 5) % (H / 16), t = i / (32 * (H / 16)), r = lane >> 2, q = lane & 3;
  const uint32_t* row0 = reinterpret_cast<const uint32_t*>(w + size_t(16 * t + r) * H + 16 * ks + 2 * q);
  const uint32_t* row8 = reinterpret_cast<const uint32_t*>(w + size_t(16 * t + r + 8) * H + 16 * ks + 2 * q);
  rt[i] = make_uint4(row0[0], row8[0], row0[4], row8[4]);
}

// router: CTA = 32 rows × all E experts, E / 32 warps × 2 expert tiles × 4 n8; the rows through a 2-stage cp.async ring
// of 128 k (one part a stage); per part one chain of 8 k-steps from zero, added in part order — the kDec fold.
constexpr int kPrRows = 32, kPrXS = 272;  // rows a CTA, row stride in a stage (256 B + 16: ldmatrix conflict-free)
constexpr int kPr2Rows = 64;              // P2602: rows a CTA
template <int E, int H>
__global__ void __launch_bounds__(E) k_pf_router(const uint4* __restrict__ rt, const bf16* __restrict__ x, int ldx,
                                                 int M, float* logits) {
  static_assert(E % 32 == 0 && H % 128 == 0, "two expert tiles a warp, parts of 128 k");
  constexpr int kRP = H / 128, kRKS = 8, kPrT = E;  // parts, k-steps a part, threads
  __shared__ __align__(128) uint8_t sx[2][kPrRows * kPrXS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
  const int r0 = kPrRows * blockIdx.x, nrow = min(kPrRows, M - r0);
  auto load = [&](int c) {  // rows × 128 k of part c: 32 × 16 pieces of 16 B
    for (int i = tid; i < kPrRows * 16; i += kPrT) {
      const int rr = i >> 4, pc = i & 15;
      const bool ok = rr < nrow;
      cp16(&sx[c & 1][rr * kPrXS + pc * 16], x + size_t(r0 + (ok ? rr : 0)) * ldx + 128 * c + 8 * pc, ok);
    }
  };
  const uint4* A0 = rt + size_t(2 * warp) * (H / 16) * 32 + lane;
  const uint4* A1 = A0 + size_t(H / 16) * 32;
  float tot[2][4][4] = {};
  load(0);
  cp_commit();
  // lane's ldmatrix row: n8 pair (n8 2np + (lane >> 4)), row lane & 7, k half (lane >> 3) & 1
  const int lr = 8 * (lane >> 4) + (lane & 7), lk = 8 * ((lane >> 3) & 1);
#pragma unroll 1
  for (int c = 0; c < kRP; c++) {
    if (c + 1 < kRP) load(c + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    float acc[2][4][4] = {};
    const uint32_t sb = smem_u32(&sx[c & 1][0]);
#pragma unroll
    for (int j = 0; j < kRKS; j++) {
      const int ks = c * kRKS + j;
      const uint4 a0 = __ldg(A0 + ks * 32), a1 = __ldg(A1 + ks * 32);
#pragma unroll
      for (int np = 0; np < 2; np++) {
        uint32_t b[4];  // n8 2np: (k lo, k hi), n8 2np+1: (k lo, k hi)
        ldsm4(b, sb + uint32_t((16 * np + lr) * kPrXS + (16 * j + lk) * 2));
#pragma unroll
        for (int h = 0; h < 2; h++) {
          mma(acc[0][2 * np + h], a0.x, a0.y, a0.z, a0.w, b[2 * h], b[2 * h + 1]);
          mma(acc[1][2 * np + h], a1.x, a1.y, a1.z, a1.w, b[2 * h], b[2 * h + 1]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int n = 0; n < 4; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) tot[t][n][i] = __fadd_rn(tot[t][n][i], acc[t][n][i]);
    __syncthreads();  // the stage is refilled next round
  }
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int row = 8 * n + 2 * q + (i & 1), e = 16 * (2 * warp + t) + r + 8 * (i >> 1);
        if (row < nrow) logits[size_t(r0 + row) * E + e] = tot[t][n][i];
      }
}

// no x quantization (k_pf_router2 as the router alone)
struct NoQuant {
  __device__ __forceinline__ void operator()(const uint8_t*, int, int, int, int) const {}
};
// P2602: router CTA = 64 rows (2E threads: E / 32 pairs of expert tiles × 2 row halves; the router fragments read by
// two warps, the second from L1 — half the L2 → SM router traffic of k_pf_router) with the x quantization of the
// stage's rows fused in: q(stage, tid, c, r0, nrow) right after the stage has landed (the stage: 64 rows × 128 k of part
// c at kPrXS bytes a row; the model's format, e.g. one thread a 32-group or a 16-k block) — the same chains, fold and
// quantization: same bits. Dynamic shared memory 2 · kPr2Rows · kPrXS.
template <int E, int H, class Q>
__global__ void __launch_bounds__(2 * E) k_pf_router2(const uint4* __restrict__ rt, const bf16* __restrict__ x, int ldx,
                                                      int M, float* logits, Q qx) {
  static_assert(E % 32 == 0 && H % 128 == 0, "two expert tiles a warp, parts of 128 k");
  constexpr int kRP = H / 128, kRKS = 8, kPr2T = 2 * E, kTP = E / 32;  // parts, k-steps a part, threads, tile pairs
  extern __shared__ __align__(128) uint8_t sxd[];
  uint8_t(*sx)[kPr2Rows * kPrXS] = reinterpret_cast<uint8_t(*)[kPr2Rows * kPrXS]>(sxd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
  const int tp = warp % kTP, rh = warp / kTP;
  const int r0 = kPr2Rows * blockIdx.x, nrow = min(kPr2Rows, M - r0);
  auto load = [&](int c) {  // rows × 128 k of part c: 64 × 16 pieces of 16 B
    for (int i = tid; i < kPr2Rows * 16; i += kPr2T) {
      const int rr = i >> 4, pc = i & 15;
      const bool ok = rr < nrow;
      cp16(&sx[c & 1][rr * kPrXS + pc * 16], x + size_t(r0 + (ok ? rr : 0)) * ldx + 128 * c + 8 * pc, ok);
    }
  };
  const uint4* A0 = rt + size_t(2 * tp) * (H / 16) * 32 + lane;
  const uint4* A1 = A0 + size_t(H / 16) * 32;
  float tot[2][4][4] = {};
  load(0);
  cp_commit();
  const int lr = 8 * (lane >> 4) + (lane & 7), lk = 8 * ((lane >> 3) & 1);
#pragma unroll 1
  for (int c = 0; c < kRP; c++) {
    if (c + 1 < kRP) load(c + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    qx(&sx[c & 1][0], tid, c, r0, nrow);
    float acc[2][4][4] = {};
    const uint32_t sb = smem_u32(&sx[c & 1][0]);
#pragma unroll
    for (int j = 0; j < kRKS; j++) {
      const int ks = c * kRKS + j;
      const uint4 a0 = __ldg(A0 + ks * 32), a1 = __ldg(A1 + ks * 32);
#pragma unroll
      for (int np = 0; np < 2; np++) {
        uint32_t b[4];
        ldsm4(b, sb + uint32_t((32 * rh + 16 * np + lr) * kPrXS + (16 * j + lk) * 2));
#pragma unroll
        for (int h = 0; h < 2; h++) {
          mma(acc[0][2 * np + h], a0.x, a0.y, a0.z, a0.w, b[2 * h], b[2 * h + 1]);
          mma(acc[1][2 * np + h], a1.x, a1.y, a1.z, a1.w, b[2 * h], b[2 * h + 1]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int n = 0; n < 4; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) tot[t][n][i] = __fadd_rn(tot[t][n][i], acc[t][n][i]);
    __syncthreads();  // the stage is refilled next round
  }
#pragma unroll
  for (int t = 0; t < 2; t++)
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int row = 32 * rh + 8 * n + 2 * q + (i & 1), e = 16 * (2 * tp + t) + r + 8 * (i >> 1);
        if (row < nrow) logits[size_t(r0 + row) * E + e] = tot[t][n][i];
      }
}

// ---- the down tiles' combine chains (moe_common chain.cuh chain16; GLM-5.3's chain32 / chain_rows) -------------------
// park bf16 (y is bf16-exact), a row's combine slots = its experts by id (rpair → pair, wts = the combine-slot weights),
// out = bf16(routed) (+ shared, one bf16 add); pcnt: tests count the parked (pair, block)s (GLM-5.3's MD 128 kernels)
template <int H, int K>
struct ChainA4 {
  bf16* park;
  const int* rpair;
  const float* wts;
  bf16* out;
  const bf16* shared;
  int ldo;
  unsigned* pcnt = nullptr;
  __device__ __forceinline__ int key(int p, int, int) const { return p; }  // a pair's park rows: by pair
  __device__ __forceinline__ float* sum(float* run, int row, int c) const { return run + size_t(row) * H + c; }
  __device__ __forceinline__ void park_put(int p, int c, float4 v) const {
    *reinterpret_cast<uint2*>(park + size_t(p) * H + c) = pack_bf16x4(v);
  }
  __device__ __forceinline__ float4 park_get(int p, int c) const {
    return unpack_bf16x4(__ldcg(reinterpret_cast<const uint2*>(park + size_t(p) * H + c)));
  }
  __device__ __forceinline__ void next(int row, int k, int& p, float& w) const {
    p = __ldcg(rpair + row * K + k), w = __ldg(wts + row * K + k);
  }
  __device__ __forceinline__ void put(int row, int c, float4 y) const {
    uint2 o = pack_bf16x4(y);
    if (shared) {
      const float4 r = unpack_bf16x4(o);
      const float4 sh = unpack_bf16x4(*reinterpret_cast<const uint2*>(shared + size_t(row) * ldo + c));
      o = pack_bf16x4(make_float4(r.x + sh.x, r.y + sh.y, r.z + sh.z, r.w + sh.w));
    }
    *reinterpret_cast<uint2*>(out + size_t(row) * ldo + c) = o;
  }
};

}  // namespace glm
}  // namespace moe_common
}  // namespace PLUS_NS
