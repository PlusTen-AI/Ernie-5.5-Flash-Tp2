// idxsel.h — the sparse-attention indexer's selection, shared by the models whose indexer picks pools of tokens (GLM
// indexer: 4-token pools, top 512; Hy4 IndexPool: 4-token groups, top 511): from the order keys of a row's scores to
// its exact top-K pools as per-rank lists, then the rank merge into the row's token list. Format-free: the kernels read
// only order keys (okey of the fp32 score) and pool indices — the score kernels that write them (e4m3 pools: the
// models') stay in the model folder. Device code (kernels, launch helpers): idxsel.cuh. Unit test: tests/test_idxsel.py.
//
// The rule — one total order (core/split.h topk_key): key64 = okey(score) << 32 | ~g, okey = the order-preserving bits
// of the fp32 score with −0 as +0; higher score first, then the lower pool g. Keys are unique, so a row's top K is one
// set whatever the chunking, the rank split, the path or the order candidates arrive in; lists are sorted by g.
//
// The paths (each row the same set; the model picks one by step kind and size, its patches):
//   dense     fp32 scores → k_sel0 (top K of each 8192-pool chunk, radix on key64) → merge tree k_merge (8 lists a
//             block) → this rank's list
//   prefix    (GLM P2109 / P2112) okeys at the local index → k_dsel: exact counts of 11-bit key prefixes (11, 11, 10 bits
//             while the threshold prefix has more than a cap of members), the members ranked by the radix → the list
//   sampled   (Hy4 P2114, GLM's sampled bound) okeys of a page-strided sample → k_t0 / k_t0s: T0 ≤ the row's K-th key64
//             (the sample's K-th, or its threshold prefix's lower edge); the model's score kernel appends (okey, g)
//             ≥ T0; k_csel / k_csels: the exact top K of those candidates → the list
//   merge     the ranks' lists (rank order) → k_merge<final> / k_merge2 (≤ 2 ranks): the global top K by key64, then
//             each selected pool's tokens in pool order, then the tail tokens 4U … p, then −1 (and the count)
// A list: kList entries, the K used sorted by g, unused entries g = INT_MAX (key 0); its count by the rule (below).
//
// The rule's constants — the model's (its indexer header defines a struct with these members):
//   kTop       K: pools a row selects at most (≤ kList; < kList when kCountLast)
//   kPool      tokens a pool (4)
//   kLd        the final token list's row stride (int32)
//   kOwnTail   true: the row's own pool is always a tail (U = p / kPool complete pools scored; Hy4), false: only the
//              open pool (U = (p + 1) / kPool; GLM)
//   kCountLast true: a list's count in entry kList − 1's key (Hy4), false: the entries before the first unused (GLM)
//   kDense     true: a row with U ≤ kTop scores nothing (local count 0) and its final list is every token 0 … p (GLM)
//   kCount     true: the final merge writes the row's token count
// Position split of the pools (both models): 64-pool pages dealt round the ranks — pool g on rank (g >> 6) % nrank at
// local index ((g >> 6) / nrank) · 64 + (g & 63) (= core/split.h PosSplit{nrank, rank, 64}, in shifts).
// Rank merge: the lists are sorted by g (the token order), not by key, so the merge places each selected entry by its
// g among the other lists' selected ones (per-list prefix + lower bound) — core/split.h merged_rank's counterpart for
// lists sorted by position; the selection itself is the radix threshold on key64 over the union.
#pragma once
#include <climits>

#include "core/common.h"

namespace PLUS_NS {
namespace idxsel {

constexpr int kList = 512;   // entries of a candidate list (one a thread of the 512-thread kernels)
constexpr int kPage = 64;    // pools a page: the ranks' interleave unit
constexpr int kC0 = 8192;    // dense path: local pools a level-0 chunk
constexpr int kFan = 8;      // lists a merge block takes

// One sequence's rows in a step: rows row0 … row0 + n − 1 at positions pos0 … pos0 + n − 1 (its context before the
// step: pos0 tokens).
struct Seq {
  int slot, pos0, row0, n;
};
// A candidate: the order key of its fp32 score (okey) and its global pool index.
struct Cand {
  uint32_t key;
  int g;
};

// ---- position split of the pools ---------------------------------------------------------------------------------
__host__ __device__ inline int owner(int g, int nrank) { return (g >> 6) % nrank; }
__host__ __device__ inline int local(int g, int nrank) { return (((g >> 6) / nrank) << 6) | (g & 63); }
__host__ __device__ inline int global(int lg, int rank, int nrank) {
  return ((((lg >> 6) * nrank) + rank) << 6) | (lg & 63);
}
// pools g < U owned by `rank`
__host__ __device__ inline int local_count(int U, int rank, int nrank) {
  const int P = U >> 6, rem = U & 63;
  return 64 * (P > rank ? (P - rank + nrank - 1) / nrank : 0) + (P % nrank == rank ? rem : 0);
}

// ---- the rule's row quantities -----------------------------------------------------------------------------------
// U: the complete pools of a row at position p that are scored (the rest, 4U … p, is its tail)
template <class R>
__host__ __device__ inline int pools(int p) {
  return p < 0 ? 0 : (R::kOwnTail ? p : p + 1) / R::kPool;
}
// the pools this rank scores for a row at position p
template <class R>
__host__ __device__ inline int row_local(int p, int rank, int nrank) {
  const int U = pools<R>(p);
  return R::kDense && U <= R::kTop ? 0 : local_count(U, rank, nrank);
}

// ---- the sampled bound's index maps (Hy4 P2114; GLM's sampled path) -------------------------------------------------
// the sample: pools of local pages lp ≡ 0 (mod st), at sample index j = (lp / st) · 64 + (lg & 63)
__host__ __device__ inline int sample_count(int ul, int st) {  // sampled pools below local count ul
  const int fp = ul >> 6, rem = ul & 63;
  return 64 * ((fp + st - 1) / st) + (fp % st == 0 ? rem : 0);
}
__host__ __device__ __forceinline__ int sample_lg(int j, int st) { return ((j >> 6) * st) << 6 | (j & 63); }
// GLM P2110: the pools outside the sample (local pages ≢ 0 mod st, st ≥ 2) below local count ul, and the j-th of them
__host__ __device__ inline int ns_count(int ul, int st) { return ul - sample_count(ul, st); }
__host__ __device__ __forceinline__ int ns_lg(int j, int st) {
  const int p = j >> 6, s1 = st - 1;
  return (((p / s1) * st + 1 + p % s1) << 6) | (j & 63);
}
// sample page stride (measured on Hy4 at 128K … 512K, 4096 rows): the least pow2 ≥ 4 with a sample of ≤ 132 pages,
// ≥ 16 above 34K local pools
inline int sample_stride(int nmax) {
  const int pages = (nmax + 63) >> 6;
  int st = nmax > 34816 ? 16 : 4;
  while ((pages + st - 1) / st > 132) st <<= 1;
  return st;
}

}  // namespace idxsel
}  // namespace PLUS_NS
