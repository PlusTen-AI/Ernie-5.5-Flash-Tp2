// p190_moe_fused_mid.cuh — P2705 moe_fused64: P2703 moe_fused's one persistent launch for 33 ≤ M ≤ 64 rows (DSpark
// verify / draft steps of 5–8 sequences: 40–64 rows) instead of the base's seven launches (moe_route, act_quant,
// k_plan ×2, k_scan, run_experts<16>, k_combine). Included by moe.cu after p066_moe_fused.cuh (its route_row, loads,
// gbar; P2700's Sel, sel_slot, ld_na64, PDL helpers).
//
// P2703's M > 8 path with room for 64 rows: the ring stages hold 64 pairs' B rows (2 × 18 KB a warp group, 2 groups:
// 72 KB dynamic + ~19 KB static, 1 CTA an SM), the up / down items take ≤ 8 n8 tiles of pairs, an expert's rows are a
// 64-bit mask (two words), each thread builds the union from ⌈640 / 256⌉ = 3 pair indices (P2700's sel_build takes 2),
// and the union slots are bounded by the 512 experts. Everything else is P2703's code: the same items in the same
// ticket order, the same quantization of the latent rows, the same MMA chains per pair (an MMA column is one pair's
// chain whatever the other columns hold), the same SiTU / MXFP8 of h and the same combine (Σ_slot w·y, slot order).
// Bitwise P2703 / the base at every M it takes (test_moe.py --fused64 compares them over 33 … 64 rows).
#pragma once

namespace p190 {

constexpr int kMaxM = 64, kMaxP = kMaxM * kTopK, kS = p066::kS;
constexpr int kMaxU = kMaxP < kExperts ? kMaxP : kExperts;  // union slots (distinct experts of a call)
constexpr int kMW = kMaxM / 32;                             // 32-bit words of an expert's row mask
constexpr int kNT = 256;                                    // threads a CTA (2 warp groups)
constexpr int kNJ = (kMaxP + kNT - 1) / kNT;                // pair indices a thread builds the union from
constexpr int kBlk = p066::kBlk, kRS = p066::kRS;
constexpr int kRing = kMaxM * kRS + kMaxM * 16;             // one ring stage: B rows + their scales (16 B a pair)
constexpr int kGroupSmem = 2 * kRing;
constexpr int kGroups = 2;
constexpr int kSmem = kGroups * kGroupSmem;                 // dynamic shared memory
static_assert(2 * 32 * kMaxM * 4 <= kRing, "the up epilogue's g / u exchange fits ring stage 0");
static_assert(kSmem + 20 * 1024 <= 101376, "dynamic + static shared memory");

struct Cnt {           // scratch counters (zero between calls; dcnt holds 4 KB)
  int tick, exit, qdone;
  int up[kMaxU];       // per union slot: finished up items (32 = done)
  int blk[kBlk];       // per latent block: finished down items
};
static_assert(sizeof(Cnt) <= 4096, "dcnt holds 4 KB");

// P2700's sel_build for P ≤ kNJ · blockDim pairs: ids of pairs tid + j · blockDim in id[j] (−1 past P)
__device__ __forceinline__ void sel_build(p035::Sel& S, const int* __restrict__ ids, int P, int (&id)[kNJ]) {
  const int tid = threadIdx.x;
  if (tid < 16) S.mask[tid] = 0;
#pragma unroll
  for (int j = 0; j < kNJ; j++) {
    const int i = tid + j * blockDim.x;
    id[j] = i < P ? ids[i] : -1;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kNJ; j++)
    if (id[j] >= 0) atomicOr(&S.mask[id[j] >> 5], 1u << (id[j] & 31));
  __syncthreads();
  if (tid < 32) {
    const int c = tid < 16 ? __popc(S.mask[tid]) : 0;
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < 16) S.pre[tid] = incl - c;
    if (tid == 31) S.n = incl;
  }
  __syncthreads();
}

// CS: P1200's scale form (as P2703's CS)
template <class OutT, bool CS>
__global__ void __launch_bounds__(kNT, 1) k_fused190(
    const uint2* __restrict__ Wu, const uint8_t* __restrict__ WSu, const uint2* __restrict__ Wd,
    const uint8_t* __restrict__ WSd, const float* __restrict__ lg, const float* __restrict__ bias,
    const float* __restrict__ scale, const bf16* __restrict__ lat, int ldl, const uint8_t* __restrict__ lq,
    const uint8_t* __restrict__ ls, int M, int* ids_out, float* w_out, uint8_t* xq, uint8_t* xs, uint8_t* hq,
    uint8_t* hs, float* y, Cnt* cn, OutT* part, int ld) {
  constexpr int kWarps = 4 * kGroups, NT = kMaxM / 8;
  __shared__ float sa[kWarps][16];
  __shared__ int s_id[kMaxP];
  __shared__ float s_w[kMaxP];
  __shared__ p035::Sel S;
  __shared__ int s_e[kMaxU], s_np[kMaxU], s_poff[kMaxU], s_plist[kMaxP];
  __shared__ uint32_t s_rows[kMaxU][kMW];
  __shared__ int s_t[kGroups], s_last[kGroups];
  __shared__ int s_r[kGroups][kMaxM];  // an up item's latent rows (pair / 10)
  extern __shared__ __align__(16) uint8_t dsm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wg = warp >> 2, w4 = warp & 3, gt = tid & 127;
  const int P = M * kTopK;
  uint8_t* ring = dsm + wg * kGroupSmem;

  p035::pdl_wait();  // logits (router GEMM) and latent (fc1) complete
  // ---- routing: warp w routes rows w, w + kWarps, …
  for (int m = warp; m < M; m += kWarps) {
    p066::route_row(lg, bias, scale, m, lane, sa[warp], s_id + m * kTopK, s_w + m * kTopK);
    __syncwarp();
  }
  for (int i = tid; i < kMaxU * kMW; i += blockDim.x) (&s_rows[0][0])[i] = 0;
  __syncthreads();
  if (blockIdx.x == 0)
    for (int i = tid; i < P; i += blockDim.x) ids_out[i] = s_id[i], w_out[i] = s_w[i];
  // ---- the union of the experts (ascending id) and each one's pairs in row order (compact lists)
  int id2[kNJ];
  sel_build(S, s_id, P, id2);
  int slot2[kNJ];
#pragma unroll
  for (int j = 0; j < kNJ; j++)
    if (id2[j] >= 0) {
      const int i = tid + j * blockDim.x, m = i / kTopK;
      slot2[j] = p035::sel_slot(S, id2[j]);
      atomicOr(&s_rows[slot2[j]][m >> 5], 1u << (m & 31));
      s_e[slot2[j]] = id2[j];
    }
  __syncthreads();
  const int ne = S.n;
  if (warp == 0) {  // pair offsets: exclusive scan of the experts' row counts
    int base = 0;
    for (int u0 = 0; u0 < ne; u0 += 32) {
      const int u = u0 + lane;
      int c = 0;
      if (u < ne)
#pragma unroll
        for (int k = 0; k < kMW; k++) c += __popc(s_rows[u][k]);
      int incl = c;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += v;
      }
      if (u < ne) s_np[u] = c, s_poff[u] = base + incl - c;
      base += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kNJ; j++)
    if (id2[j] >= 0) {
      const int i = tid + j * blockDim.x, m = i / kTopK, u = slot2[j], mw = m >> 5;
      int below = __popc(s_rows[u][mw] & ((1u << (m & 31)) - 1u));  // the expert's rows before m
#pragma unroll
      for (int k = 0; k < kMW; k++)
        if (k < mw) below += __popc(s_rows[u][k]);
      s_plist[s_poff[u] + below] = i;
    }
  __syncthreads();
  p035::pdl_trigger();
  const int q_end = lq ? 0 : M, n_up = ne * 32, u_end = q_end + n_up, n_all = q_end + 2 * n_up;
  const uint8_t* xqr = lq ? lq : xq;  // where the up items read the quantized latent
  const uint8_t* xsr_ = lq ? ls : xs;

  // Item tk → this warp's weight tile (words / scales): up item u·32 + c → tile c·4 + w4 of expert u; down item
  // u·32 + b → latent tile 4b + w4 of expert u.
  auto wptr = [&](int tk, const uint2*& wt, const uint8_t*& wst) {
    if (tk < u_end) {
      const int r = tk - q_end, e = s_e[r >> 5], c = r & 31;
      wt = Wu + (size_t)e * kUpWords + ((size_t)(c * 4 + w4) * kUpKB) * 32 + lane;
      if constexpr (CS) wst = WSu + (size_t)e * kUpCs + (size_t)(c * 4 + w4) * kUpCT;
      else wst = WSu + (size_t)e * kUpScales + ((size_t)(c * 4 + w4) * kUpKB) * 16;
    } else {
      const int r = tk - u_end, e = s_e[r >> 5], T = 4 * (r & 31) + w4;
      wt = Wd + (size_t)e * kDnWords + ((size_t)T * kDnKB) * 32 + lane;
      if constexpr (CS) wst = WSd + (size_t)e * kDnCs + (size_t)T * kDnCT;
      else wst = WSd + (size_t)e * kDnScales + ((size_t)T * kDnKB) * 16;
    }
  };
  uint2 wf[2][kS];
  // weight scales (P2703): a stage's 8 k32 steps × 16 rows = 128 contiguous bytes, one 32-bit load a lane; CS: 32 B of
  // offset words, one byte a lane, + the item's row base (P2703's CS)
  static_assert(kS == 8, "one 128-byte scale load a stage");
  uint32_t sf[2];
  uint32_t bse = 0, bnx = 0;
  const int s_src = 2 * (lane & 1) + (lane >> 4), s_sh = 8 * (g & 3), rho = g + 8 * (lane & 1);
  auto sfa = [&](uint32_t raw, int i) {
    if constexpr (CS) return ((__shfl_sync(0xffffffffu, raw, 4 * i + s_src) >> (2 * (g & 3))) & 3u) + bse;
    else return (__shfl_sync(0xffffffffu, raw, 4 * i + s_src) >> s_sh) & 0xFFu;
  };
  auto ldw = [&](const uint2* wt, const uint8_t* wst, int st, uint2 (&bw)[kS], uint32_t& s) {
#pragma unroll
    for (int i = 0; i < kS; i++) bw[i] = p035::ld_na64(wt + (size_t)(st * kS + i) * 32);
    if constexpr (CS) s = p035::ld_na8(wst + 16 + st * kS * 4 + lane);
    else s = p066::ld_na32(wst + (size_t)st * kS * 16 + 4 * lane);
  };
  auto ldb = [&](const uint8_t* wst) -> uint32_t {
    if constexpr (CS) return p035::ld_nc8(wst + rho);
    else return 0u;
  };

  // one ring stage of the B rows: pair j's k32 steps [st·kS, +kS) (256 B) and the 16 scale bytes holding them
  auto fill = [&](int buf, const uint8_t* src, int rowb, const uint8_t* ssrc, int srowb, const int* rows, int np,
                  int st) {
    uint8_t* rb = ring + buf * kRing;
    for (int i = gt; i < np * 17; i += 128) {
      const int j = i / 17, c = i % 17, r = rows[j];
      if (c < 16) gk::cp16(rb + j * kRS + c * 16, src + (size_t)r * rowb + st * (kS * 32) + c * 16, true);
      else gk::cp16(rb + kMaxM * kRS + j * 16, ssrc + (size_t)r * srowb + ((st * kS) & ~15), true);
    }
    gk::cp_commit();
  };
  auto mma_stage = [&](int buf, int st, float (&acc)[NT][4], int ntv) {
    const uint8_t* rb = ring + buf * kRing;
    const uint8_t* sb = rb + kMaxM * kRS + ((st * kS) & 15);
#pragma unroll
    for (int i = 0; i < kS; i++) {
      const uint2 w = wf[st & 1][i];
      const uint32_t sa_ = sfa(sf[st & 1], i);
      const uint32_t a0 = gk::e2m1x4_expand(w.x & 0xFFFF), a1 = gk::e2m1x4_expand(w.x >> 16);
      const uint32_t a2 = gk::e2m1x4_expand(w.y & 0xFFFF), a3 = gk::e2m1x4_expand(w.y >> 16);
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
        if (nt < ntv) {
          const int j = 8 * nt + g;
          const uint8_t* p = rb + j * kRS + i * 32 + 4 * t;
          gk::mma_e2m1_e4m3(acc[nt], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(p),
                        *reinterpret_cast<const uint32_t*>(p + 16), sa_, sb[j * 16 + i]);
        }
    }
  };
  auto lead_wait = [&](const int* c, uint32_t target) {
    if (w4 == 0 && lane == 0)
      while (p066::ld_acquire(c) < target) __nanosleep(32);
    p066::gbar(wg);
  };

  if (w4 == 0 && lane == 0) s_t[wg] = atomicAdd(&cn->tick, 1);
  p066::gbar(wg);
  int tk = s_t[wg];
  p066::gbar(wg);  // read by all before next() rewrites it
  const uint2* wt = nullptr;
  const uint8_t* wst = nullptr;
  if (tk >= q_end && tk < n_all) {
    wptr(tk, wt, wst);
    ldw(wt, wst, 0, wf[0], sf[0]);
    bse = ldb(wst);
  }
  while (tk < n_all) {
    int nxt = 0;
    if (w4 == 0 && lane == 0) nxt = atomicAdd(&cn->tick, 1);  // used at the item's last stage (no stall here)
    int tn = n_all;
    const uint2* nwt = nullptr;
    const uint8_t* nwst = nullptr;
    auto next = [&] {  // at the last stage: publish the next ticket, start its first weight stage
      if (w4 == 0 && lane == 0) s_t[wg] = nxt;
      p066::gbar(wg);
      tn = s_t[wg];
      if (tn >= q_end && tn < n_all) {
        wptr(tn, nwt, nwst);
        ldw(nwt, nwst, 0, wf[0], sf[0]);
        bnx = ldb(nwst);
      }
    };
    if (tk < q_end) {
      // ---------------------------------------------------------------- latent row tk as MXFP8 (act_quant's arithmetic)
      if (gt < kLatent / 32) {
        const uint4* src = reinterpret_cast<const uint4*>(lat + (size_t)tk * ldl + gt * 32);
        float f[32];
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const uint4 u = src[q];
          const uint32_t uv[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
          for (int i = 0; i < 4; i++) f[8 * q + 2 * i] = gk::bf16_lo(uv[i]), f[8 * q + 2 * i + 1] = gk::bf16_hi(uv[i]);
        }
        float mx = 0.f;
#pragma unroll
        for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(f[i]));
        const uint32_t ex = gk::act_scale_e8(mx, 1e-10f);
        uint32_t o[8];
#pragma unroll
        for (int i = 0; i < 8; i++)
          o[i] = gk::quant_e4m3(f[4 * i], ex) | gk::quant_e4m3(f[4 * i + 1], ex) << 8 | gk::quant_e4m3(f[4 * i + 2], ex) << 16 |
                 gk::quant_e4m3(f[4 * i + 3], ex) << 24;
        uint4* d = reinterpret_cast<uint4*>(xq + (size_t)tk * kLatent + gt * 32);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]), d[1] = make_uint4(o[4], o[5], o[6], o[7]);
        xs[tk * (kLatent / 32) + gt] = uint8_t(ex);
      }
      __threadfence();
      next();
      if (w4 == 0 && lane == 0) atomicAdd(&cn->qdone, 1);
    } else if (tk < u_end) {
      // ---------------------------------------------------------------- up item: expert u, inter dims [32c, +32)
      const int r = tk - q_end, u = r >> 5, c = r & 31, np = s_np[u], ntv = (np + 7) >> 3;
      const int* pl = s_plist + s_poff[u];
      constexpr int GS = kMaxM;  // g / u exchange row stride
      float acc[NT][4] = {};
      constexpr int NS = kUpKB / kS;
      if (q_end) lead_wait(&cn->qdone, uint32_t(M));
      for (int j = gt; j < np; j += 128) s_r[wg][j] = pl[j] / kTopK;
      p066::gbar(wg);
      fill(0, xqr, kLatent, xsr_, kLatent / 32, s_r[wg], np, 0);
#pragma unroll
      for (int st = 0; st < NS; st++) {
        gk::cp_wait<0>();
        p066::gbar(wg);
        if (st + 1 < NS) {
          fill((st + 1) & 1, xqr, kLatent, xsr_, kLatent / 32, s_r[wg], np, st + 1);
          ldw(wt, wst, st + 1, wf[(st + 1) & 1], sf[(st + 1) & 1]);
        } else {
          next();
        }
        mma_stage(st & 1, st, acc, ntv);
      }
      // gate (warps 0, 1) / up (2, 3) of dims 16·(w4 & 1) + g / + 8, pairs 8nt + 2t, +1 → [2][32][GS] floats in ring
      // stage 0 (free: last read at stage NS − 2, before this stage's barrier)
      float* gu = reinterpret_cast<float*>(ring);
      float* dst = gu + (w4 >> 1) * 32 * GS;
      const int ra = 16 * (w4 & 1) + g;
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
        if (nt < ntv) {
          const int q = 8 * nt + 2 * t;
          dst[ra * GS + q] = acc[nt][0], dst[ra * GS + q + 1] = acc[nt][1];
          dst[(ra + 8) * GS + q] = acc[nt][2], dst[(ra + 8) * GS + q + 1] = acc[nt][3];
        }
      p066::gbar(wg);
      for (int j = w4; j < np; j += 4) {
        const float h = situ(gu[lane * GS + j], gu[32 * GS + lane * GS + j]);
        const uint32_t ex = gk::act_scale_e8(gk::warp_max(fabsf(h)), 1e-10f);
        const size_t p = (size_t)pl[j];
        hq[p * kInterR + 32 * c + lane] = uint8_t(gk::quant_e4m3(h, ex));
        if (lane == 0) hs[p * (kInterR / 32) + c] = uint8_t(ex);
      }
      __threadfence();
      p066::gbar(wg);
      if (w4 == 0 && lane == 0) atomicAdd(&cn->up[u], 1);
    } else {
      // ---------------------------------------------------------------- down item: expert u, latent rows [64b, +64)
      const int r = tk - u_end, u = r >> 5, b = r & 31, np = s_np[u], ntv = (np + 7) >> 3, T = 4 * b + w4;
      const int* pl = s_plist + s_poff[u];
      lead_wait(&cn->up[u], 32u);
      float acc[NT][4] = {};
      constexpr int NS = kDnKB / kS;
      fill(0, hq, kInterR, hs, kInterR / 32, pl, np, 0);
#pragma unroll
      for (int st = 0; st < NS; st++) {
        gk::cp_wait<0>();
        p066::gbar(wg);
        if (st + 1 < NS) {
          fill((st + 1) & 1, hq, kInterR, hs, kInterR / 32, pl, np, st + 1);
          ldw(wt, wst, st + 1, wf[(st + 1) & 1], sf[(st + 1) & 1]);
        } else {
          next();
        }
        mma_stage(st & 1, st, acc, ntv);
      }
      // y rows 16T + g / + 8 (latent), pairs 8nt + 2t, +1
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
        if (nt < ntv)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int j = 8 * nt + 2 * t + (i & 1);
            if (j < np) y[(size_t)pl[j] * kLatent + 16 * T + g + (i < 2 ? 0 : 8)] = acc[nt][i];
          }
      __threadfence();
      p066::gbar(wg);
      if (w4 == 0 && lane == 0) s_last[wg] = atomicAdd(&cn->blk[b], 1) == ne - 1;
      p066::gbar(wg);
      if (s_last[wg]) {  // every expert's y of block b is in: combine it (k_combine's expression, slot order)
        __threadfence();
        for (int i = gt; i < M * 64; i += 128) {
          const int m = i >> 6, col = 64 * b + (i & 63);
          float a = 0.f;
#pragma unroll
          for (int k = 0; k < kTopK; k++)
            a = __fmaf_rn(s_w[m * kTopK + k], p066::ld_cgf(y + (size_t)(m * kTopK + k) * kLatent + col), a);
          put_out(part + (size_t)m * ld + col, a);
        }
      }
    }
    tk = tn, wt = nwt, wst = nwst, bse = bnx;
  }
  // ---- the last CTA out resets the counters
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&cn->exit, 1) == int(gridDim.x) - 1) {
      __threadfence();
      for (int i = 0; i < ne; i++) cn->up[i] = 0;
      for (int i = 0; i < kBlk; i++) cn->blk[i] = 0;
      cn->tick = 0, cn->qdone = 0, cn->exit = 0;
      __threadfence();
    }
  }
}

template <class OutT, bool CS>
void run(const MoeExperts* E, MoeScratch* S, const float* lg, const float* bias, const float* scale, const bf16* lat,
         int ldl, const uint8_t* lq, const uint8_t* ls, int M, int* ids, float* w, OutT* part, int ld, cudaStream_t s) {
  if (M < 1 || M > kMaxM) qlog::fail("moe", "moe_fused64: M %d", M);
  static const int grid = [] {
    int dev = 0, sms = 0, occ = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaFuncSetAttribute(k_fused190<OutT, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_fused190<OutT, CS>, kNT, kSmem));
    return sms * std::max(1, occ);
  }();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNT);
  cfg.dynamicSmemBytes = kSmem;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_fused190<OutT, CS>, E->up, (const uint8_t*)(CS ? E->upc : E->ups), E->dn,
                                (const uint8_t*)(CS ? E->dnc : E->dns), lg, bias, scale, lat, ldl, lq, ls, M, ids, w,
                                S->dlat, S->dlat + kMaxM * kLatent, S->hq, S->hs, S->y, reinterpret_cast<Cnt*>(S->dcnt),
                                part, ld));
}

}  // namespace p190
