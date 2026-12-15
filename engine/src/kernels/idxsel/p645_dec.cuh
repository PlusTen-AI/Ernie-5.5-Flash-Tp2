// p645_dec.cuh — P2112 idx_dec_hist (with P2109, where P2108 runs: decode kind, from 12288 local entries): the score
// pass also counts each row's 11-bit key prefixes (okey >> 21: P2109's first level) in shared memory (16-bit counts,
// ≤ 65280 entries a CTA) and adds them to a per-row global histogram (zeroed by k_hzero before), so k_dsel starts from
// it instead of reading the row's keys once more; k_dsel's passes then load 4 uint4 a thread ahead.
// The pass is the form it was measured in (a dropped variant's): the counts need shared memory beside the staged rows,
// so tiles of ≤ 8 rows (CTA x = tile, y = entry range: one range's tiles side by side, a 16-row block reads its key
// blocks from DRAM once) and the keys brought in by bulk copies — a producer warp copies the CTA's whole key blocks
// (8448 B) into a ring of 4 or 8 buffers (full / empty mbarriers), 8 consumer warps take MMA A fragments from it
// (16-byte halves swapped on odd g: conflict-free); queries and head weights staged as P2108. Included by score.cuh
// after p640 (P2109's k_dsel: idxsel.cuh).
//
// Same operands, chains, terms, head-sum tree and keys as k_score / k_sq (bitwise); the histogram counts the keys
// P2109's first pass counts (exact integers) → the same lists. Bulk copies vs plain loads measured 11-30 (GLM-5.3-Flash):
// the same stream rate (one row @1M: 0.13 ms for 17.3 MB, ~95 % of DRAM counting the dirty L2 lines the test's flush
// leaves).
//
// P2122 idx_hist_cpa (k_sqb<R, PDL, true>; score.cuh score_hist picks it): no bulk copy. A consumer warp reads one half
// of a key block (its 32 entries: 4096 B of keys + their 128 B of scales) and no other warp reads that half, so the warp
// itself brings that half of the block np later into the same place, as 16-byte cp.async pieces (lane l: pieces l,
// l + 32, …), right after it took its fragments; its lanes' copies arrive on the half's own mbarrier (count 32:
// full[s] the first half, empty[s] the second), which the same warp waits on when it comes back to the buffer. The
// producer warp only brings the first np blocks (under the staging) — after them no warp polls a barrier, and a
// refill starts the moment its half is free. The same bytes in the same ring places before they are read: the same
// keys and counts. Why: on sm_121 the bulk copy is a driver routine (__cuda_syscall_cp_async_bulk_unicast) and the
// first launch of a kernel that has it raises the context's per-thread stack limit to about 16 KB — 1.0 GiB of
// device memory a rank; this form links none. (One form for both GLM indexers since 12-14: GLM-5.3's own P2122, a
// producer warp copying whole blocks by cp.async pieces, measured +2.2 … +3.6 % at 1M against this form's +0.5 … +2.3 %
// in GLM-5.3-Flash's unit.sqb of 12-12.)
// kPieces (GLM-5.3's P2122 form until 12-14, back for its tiles where it is the faster one — the model's P2123): the
// producer warp brings every key block as 528 16-byte cp.async pieces (lane l: pieces l, l + 32, …), its lanes' copies
// arriving on the block's full mbarrier (count 32), and refills a buffer once both consumer warps have left it (empty,
// count 2) — the same bytes in the same ring places: the same keys and counts. kByTile: one of the two cp.async forms
// a CTA, by R's rule (pieces_of below), in one body with a CTA-uniform branch: which form is faster follows the
// context (device-side: a decode graph is captured at the bound), and this body runs either form within 0.7 % of its
// own kernel (unit.stack 12-15; the two forms' bodies side by side in one kernel, inlined or not, ran the refill form
// 3 … 15 % slower).
#pragma once

namespace PLUS_NS {
namespace idxsel {
namespace {
namespace p645 {

constexpr int kW = 8, kCT = 32 * kW, kNT = kCT + 32;  // 8 consumer warps + a producer warp
constexpr int kRound = 32 * kW;                       // 256 entries a round = 4 blocks
constexpr int kTR = 8;                                // tile rows
constexpr int kNPMax = 8;                             // ring blocks at most
constexpr int kBins = 2048;                           // 11-bit key prefixes
constexpr int kHRow = kBins * 2;                      // shared histogram bytes a row (16-bit counts)
constexpr size_t kSmemMax = 100352;                   // dynamic shared memory: 99 KiB opt-in − 1 KiB (static)
// k_sqb's ways of bringing the key blocks (F): the bulk-copy base, P2122's consumer refill, the producer warp's cp.async
// pieces, one of the two cp.async forms a CTA (kByTile)
enum : int { kBulk = 0, kRefill = 1, kPieces = 2, kByTile = 3 };
static_assert(kSmemMax - size_t(kTR) * (4224 + kHRow) >= 4 * size_t(kKeyBlock), "≥ 4 ring blocks at 8 rows");
static_assert(kCT == p640::kNT, "p640::stage strides by 256 threads");

__device__ __forceinline__ uint32_t sa(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sa(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sa(b)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t par) {
  asm volatile(
      "{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\n"
      "bra LAB_WAIT;\nDONE:\n}\n" ::"r"(sa(b)),
      "r"(par)
      : "memory");
}
__device__ __forceinline__ void bulk(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(sa(dst)),
               "l"(src), "r"(bytes), "r"(sa(b))
               : "memory");
}
// P2122: a run of BYTES global → shared by a warp — lane l its 16-byte pieces l, l + 32, … (cp.async)
template <int BYTES>
__device__ __forceinline__ void cp_run(uint8_t* dst, const uint8_t* src, int lane) {
  static_assert(BYTES % 16 == 0, "16-byte pieces");
  constexpr int kPieces = BYTES / 16;
#pragma unroll
  for (int i = 0; i < (kPieces + 31) / 32; i++) {
    const int p = lane + 32 * i;
    if (p < kPieces) p640::cp16(dst + 16 * p, src + 16 * p);
  }
}
// half h of a key block: the keys of its 32 entries, then their scales
constexpr int kHalfKeys = kBlkEnt / 2 * kKeyBytes, kHalfScl = kBlkEnt / 2 * 4;  // 4096, 128
static_assert(kKeyBlock == 2 * (kHalfKeys + kHalfScl) && kHalfKeys % 16 == 0 && kHalfScl % 16 == 0, "block halves");
__device__ __forceinline__ void cp_half(uint8_t* dst, const uint8_t* src, int h, int lane) {
  cp_run<kHalfKeys>(dst + h * kHalfKeys, src + h * kHalfKeys, lane);
  cp_run<kHalfScl>(dst + 2 * kHalfKeys + h * kHalfScl, src + 2 * kHalfKeys + h * kHalfScl, lane);
}
// kPieces: a whole key block (8448 B, both halves) by the warp
__device__ __forceinline__ void cp_block(uint8_t* dst, const uint8_t* src, int lane) { cp_run<kKeyBlock>(dst, src, lane); }
// the lane's arrive on b once its copies so far have landed (no pending count: b is initialized to a warp's 32 lanes)
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(sa(b)) : "memory");
}

// P2112: the rows' global histograms [rows][2048] to zero before the score pass adds to them
template <bool PDL = false>
__global__ void __launch_bounds__(256) k_hzero(int* __restrict__ gh) {
  enter<PDL>();
  int4* o = reinterpret_cast<int4*>(gh + (size_t)blockIdx.x * kBins);
  o[threadIdx.x] = make_int4(0, 0, 0, 0);
  o[threadIdx.x + 256] = make_int4(0, 0, 0, 0);
}

// the CTA's form: kPieces (true) or kRefill (false); kByTile asks R::sqb_pieces(tile rows, the tile's local entries
// (its last row's), entries a CTA, CTAs along the entries) — the model's rule, from its measured shapes
template <class R, int F>
__device__ __forceinline__ bool pieces_of(int tn, int imax, int ppc) {
  if constexpr (F == kPieces) return true;
  else if constexpr (F == kByTile) return R::sqb_pieces(tn, imax, ppc, int(gridDim.y));
  else return false;
}

// okeys Lk [rows][ldl] and the rows' prefix counts added to gh [rows][2048]. np ring blocks (4 or 8: a multiple of the
// 4 blocks a round), ppc entries a CTA (a multiple of 256, ≤ 65280: 16-bit counts). F: the form (kBulk … kByTile, the
// head comment).
template <class R, bool PDL = false, int F = kBulk>
__global__ void __launch_bounds__(kNT, 1) k_sqb(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                const Seq* __restrict__ seqs, int B, int r0, int nrows, Keys c,
                                                int ppc, int np, uint32_t* __restrict__ Lk, int ldl,
                                                int* __restrict__ gh) {
  extern __shared__ __align__(128) uint8_t smq[];
  __shared__ int sul[kTR];
  __shared__ __align__(8) uint64_t full[kNPMax], empty[kNPMax];
  enter<PDL>();
  int t = blockIdx.x, si = -1, tr0 = 0, tn = 0;
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kTR - 1) / kTR : 0;
    if (t < nt) {
      si = i, tr0 = a + kTR * t, tn = min(kTR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;  // CTA-uniform
  const Seq q = seqs[si];
  const int imax = row_local<R>(q.pos0 + tr0 + tn - 1 - q.row0, c.rank, c.nrank);
  const int ib = blockIdx.y * ppc, ie = min(imax, ib + ppc);
  if (ib >= imax) return;  // CTA-uniform
  const int npg = (ie - ib + 63) >> 6;  // the range's key blocks (ib is block-aligned)
  uint8_t* const ring = smq;
  uint8_t* const qs = smq + (size_t)np * kKeyBlock;
  uint32_t* const hs = reinterpret_cast<uint32_t*>(qs + (size_t)tn * p640::kStage);  // [tn][1024] 16-bit pairs
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const uint8_t* const src = c.keys + ((size_t)q.slot * c.slot_blocks + (ib >> 6)) * kKeyBlock;
  constexpr bool CPA = F != kBulk;
  const bool pc = pieces_of<R, F>(tn, imax, ppc);  // CTA-uniform

  if (w == kW) {  // producer: barriers, the first np blocks
    if (lane == 0) {
      for (int s = 0; s < np; s++) mb_init(&full[s], CPA ? 32 : 1), mb_init(&empty[s], CPA && !pc ? 32 : 2);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      if constexpr (!CPA)
        for (int k = 0; k < min(np, npg); k++) {
          mb_expect(&full[k], kKeyBlock);
          bulk(ring + (size_t)k * kKeyBlock, src + (size_t)k * kKeyBlock, kKeyBlock, &full[k]);
        }
    }
    __syncwarp();
    if constexpr (CPA) {  // (a block's arrives before the next block's copies: each barrier completes with its own block)
      if (pc)
        for (int k = 0; k < min(np, npg); k++)
          cp_block(ring + (size_t)k * kKeyBlock, src + (size_t)k * kKeyBlock, lane), cp_arrive(&full[k]);
      else
        for (int k = 0; k < min(np, npg); k++) {
          cp_half(ring + (size_t)k * kKeyBlock, src + (size_t)k * kKeyBlock, 0, lane);
          cp_half(ring + (size_t)k * kKeyBlock, src + (size_t)k * kKeyBlock, 1, lane);
          cp_arrive(&full[k]), cp_arrive(&empty[k]);
        }
    }
  } else {
    if (tid < tn) sul[tid] = row_local<R>(q.pos0 + tr0 + tid - q.row0, c.rank, c.nrank);
    p640::stage(qs, q8, wq, tr0, tn);
    p640::cp_commit();
    for (int i = tid; i < tn * (kBins / 2); i += kCT) hs[i] = 0;
    p640::cp_wait<0>();
  }
  __syncthreads();

  if (w == kW) {  // producer: the rest, each into the buffer its block − np freed
    if constexpr (!CPA) {  // (CPA: the consumers bring the rest themselves)
      if (lane == 0)
        for (int k = np; k < npg; k++) {
          const int s = k % np;
          mb_wait(&empty[s], uint32_t((k / np) - 1) & 1u);
          mb_expect(&full[s], kKeyBlock);
          bulk(ring + (size_t)s * kKeyBlock, src + (size_t)k * kKeyBlock, kKeyBlock, &full[s]);
        }
      __syncwarp();
    } else if (pc) {  // kPieces: the rest by the producer warp, each block once both consumer warps left its buffer
      for (int k = np; k < npg; k++) {
        const int s = k % np;
        mb_wait(&empty[s], uint32_t((k / np) - 1) & 1u);
        cp_block(ring + (size_t)s * kKeyBlock, src + (size_t)k * kKeyBlock, lane), cp_arrive(&full[s]);
      }
    }
  } else {
    const int g = lane >> 2, t4 = lane & 3, odd = t4 & 1, hi = t4 >> 1, sw = g & 1;
    const unsigned lt = (1u << lane) - 1;
    (void)lt;
    for (int rb = ib, j = 0; rb < ie; rb += kRound, j++) {
      const int i0 = rb + 32 * w, k = 4 * j + (w >> 1);
      const bool live = i0 < ie;  // warp-uniform (entries [i0, i0 + 32) of block k)
      uint32_t ka[2][8], kb[2][8];
      float sown = 0.f;
      int gown = 0;
      const int iown = i0 + 16 * hi + g + 8 * odd;
      if (k < npg) {  // warp-uniform
        const int s = k % np;
        uint64_t* const mine = CPA && !pc && (w & 1) ? &empty[s] : &full[s];  // refill: this warp's half of buffer s
        mb_wait(mine, uint32_t(k / np) & 1u);
        if (live) {
          const uint8_t* pg = ring + (size_t)s * kKeyBlock;
          const float* scl = reinterpret_cast<const float*>(pg + kBlkEnt * kKeyBytes);
#pragma unroll
          for (int u = 0; u < 2; u++) {
            const int pa = 32 * (w & 1) + 16 * u + g, pb = pa + 8;  // entries in the block
            const uint8_t* ra = pg + pa * kKeyBytes + 32 * t4;
            const uint8_t* rbp = pg + pb * kKeyBytes + 32 * t4;
            const uint4 a0 = *reinterpret_cast<const uint4*>(ra + (sw << 4));
            const uint4 a1 = *reinterpret_cast<const uint4*>(ra + ((sw ^ 1) << 4));
            const uint4 b0 = *reinterpret_cast<const uint4*>(rbp + (sw << 4));
            const uint4 b1 = *reinterpret_cast<const uint4*>(rbp + ((sw ^ 1) << 4));
            const uint4 v0 = sw ? a1 : a0, v1 = sw ? a0 : a1, v2 = sw ? b1 : b0, v3 = sw ? b0 : b1;
            ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
            ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
            kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
            kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
            if (u == hi) {
              sown = scl[odd ? pb : pa];
              gown = global<R>(i0 + 16 * u + g + 8 * odd, c.rank, c.nrank);
            }
          }
        }
        __syncwarp();
        if (CPA && !pc) {  // refill: this warp's half of block k + np into the place it has just read
          if (k + np < npg) {
            cp_half(ring + (size_t)s * kKeyBlock, src + (size_t)(k + np) * kKeyBlock, w & 1, lane);
            cp_arrive(mine);
          }
        } else if (lane == 0) {
          mb_arrive(&empty[s]);
        }
      }
      if (!live) continue;  // warp-uniform
      int rs = 0;  // rows ascend in bound: skip those that see none of the warp's entries
      while (rs < tn && sul[rs] <= i0) rs++;
      if (rs >= tn) continue;

      auto ldx = [&](int rr, int jh, uint4 (&x)[4]) {
        const uint8_t* ha = qs + rr * p640::kStage + (16 * jh + g) * 128;
        const uint8_t* hb = ha + 8 * 128;
        x[0] = *reinterpret_cast<const uint4*>(ha + (((2 * t4) ^ sw) << 4));
        x[1] = *reinterpret_cast<const uint4*>(ha + (((2 * t4 + 1) ^ sw) << 4));
        x[2] = *reinterpret_cast<const uint4*>(hb + (((2 * t4) ^ sw) << 4));
        x[3] = *reinterpret_cast<const uint4*>(hb + (((2 * t4 + 1) ^ sw) << 4));
      };
      auto ldw = [&](int rr, int jh, float2 (&wv)[2]) {
        const float* wr = reinterpret_cast<const float*>(qs + rr * p640::kStage + p640::kQRow) + 16 * jh;
        wv[0] = *reinterpret_cast<const float2*>(wr + 2 * t4);
        wv[1] = *reinterpret_cast<const float2*>(wr + 8 + 2 * t4);
      };
      auto mma = [&](const uint4 (&x)[4], float (&d)[2][2][4]) {
        const uint32_t b0[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
        const uint32_t b1[8] = {x[2].x, x[2].y, x[2].z, x[2].w, x[3].x, x[3].y, x[3].z, x[3].w};
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
          for (int h = 0; h < 2; h++)
#pragma unroll
            for (int kq = 0; kq < 4; kq++) d[u][h][kq] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; kk++)
#pragma unroll
          for (int u = 0; u < 2; u++) {
            mma_e4m3(d[u][0], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b0[2 * kk],
                     b0[2 * kk + 1]);
            mma_e4m3(d[u][1], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b1[2 * kk],
                     b1[2 * kk + 1]);
          }
      };
      auto half_sum = [&](const float (&d)[2][2][4], const float2 (&wv)[2]) {
        float P[4];
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const float e0 = __fadd_rn(__fmul_rn(wv[0].x, fmaxf(d[u][0][2 * h], 0.f)),
                                       __fmul_rn(wv[1].x, fmaxf(d[u][1][2 * h], 0.f)));
            const float e1 = __fadd_rn(__fmul_rn(wv[0].y, fmaxf(d[u][0][2 * h + 1], 0.f)),
                                       __fmul_rn(wv[1].y, fmaxf(d[u][1][2 * h + 1], 0.f)));
            P[2 * u + h] = __fadd_rn(e0, e1);
          }
        const float r0v = __shfl_xor_sync(kFull, odd ? P[0] : P[1], 1);
        const float r1v = __shfl_xor_sync(kFull, odd ? P[2] : P[3], 1);
        const float q0 = __fadd_rn(odd ? P[1] : P[0], r0v), q1 = __fadd_rn(odd ? P[3] : P[2], r1v);
        const float rv = __shfl_xor_sync(kFull, hi ? q0 : q1, 2);
        return __fadd_rn(hi ? q1 : q0, rv);
      };
      auto finish = [&](int rr, float T0v, float T1v) {
        const int r = tr0 + rr;
        const float v = __fmul_rn(__fadd_rn(T0v, T1v), sown);
        if (iown < sul[rr]) {
          const uint32_t kv = okey(v);
          Lk[(size_t)(r - r0) * ldl + iown] = kv;
          atomicAdd(hs + rr * (kBins / 2) + (kv >> 22), 1u << ((kv >> 17) & 16u));
        }
      };
      uint4 x[4];
      float2 w0[2], w1[2];
      float d0[2][2][4], d1[2][2][4];
      ldx(rs, 0, x), ldw(rs, 0, w0);
      mma(x, d0);
      for (int rr = rs; rr < tn; rr++) {
        ldx(rr, 1, x), ldw(rr, 1, w1);
        mma(x, d1);  // half 1 of row rr
        const float T0v = half_sum(d0, w0);
        if (rr + 1 < tn) {  // half 0 of row rr + 1 (warp-uniform)
          ldx(rr + 1, 0, x), ldw(rr + 1, 0, w0);
          mma(x, d0);
        }
        finish(rr, T0v, half_sum(d1, w1));
      }
    }
  }
  {  // the CTA's counts → the rows' histograms (non-zero bins only)
    __syncthreads();
    for (int i = tid; i < tn * (kBins / 2); i += kNT) {
      const uint32_t v = hs[i];
      if (v) {
        const int rr = i / (kBins / 2), b = 2 * (i - rr * (kBins / 2));
        int* o = gh + (size_t)(tr0 + rr - r0) * kBins + b;
        if (v & 0xffffu) atomicAdd(o, int(v & 0xffffu));
        if (v >> 16) atomicAdd(o + 1, int(v >> 16));
      }
    }
  }
}

}  // namespace p645
}  // namespace
}  // namespace idxsel
}  // namespace PLUS_NS
