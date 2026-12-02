// tune.h — P900 tune: the model's table of same-bit schedule picks per shape (engine/src/model/tune_table.h, written by
// tools/tune.py on one GPU with random weights; the build reads it here). Every candidate of a family differs only in
// tiles, CTAs or warps — the chains and the fold stay — so a pick keeps the rule's bits (tune.py checks each candidate
// bitwise against the rule in the same run, and writes a row only where one beat the rule). Where the table has no row,
// and with the patch off, the family's rule decides (the hand-written choice). Families, their key and their picks:
//   kLinDec  0  linear M ≤ 64 (p114_lin_pair.cuh warps_of): warps a CTA 1 · 2 · 4 · key fmt_of(first), Σ n, k
//   kLinPf   1  linear M > 64 tile (P004 pick: fmt BF16 / MXFP8, P098 pick: fmt 3 = the 12-bit copy): 0 = 128 × 128,
//               1 = 128 × 64 · key per Lin
//   kGemmDec 2  format GEMM dec kind (gemm_impl.cuh): token tile MT 8 · 16 · 32 · 64 · key fmt, Σ n of the launch, k,
//               epi of its first weight
//   kGemmPf  3  format GEMM prefill kind: tile config (gemm_impl.cuh pf_cfg's numbers) · key per weight (n, k, epi)
//   kGemmE8  4  e8b one ungrouped weight on a quantized activation (gemm_e8.cuh forward): the kernel — 10 dec, 21 / 22 /
//               23 mid at 32 / 64 / 128 token rows, 30 + c seq config c, 40 tile, 50 pf · key n, k, epi (bf16 / fp32)
// No row matches a shape the model does not declare; rows are found by a scan at the call (graphs keep the result).
#pragma once

namespace PLUS_NS::tune {

enum Fam : int { kLinDec = 0, kLinPf = 1, kGemmDec = 2, kGemmPf = 3, kGemmE8 = 4 };
struct Row {
  int fam, fmt, n, k, epi, lo, hi, pick;  // rows lo … hi
};

#define PLUS_TUNE_CALL(...)
#define PLUS_TUNE(fam, fmt, n, k, epi, lo, hi, pick) Row{fam, fmt, n, k, epi, lo, hi, pick},
inline constexpr Row kRows[] = {
#if __has_include("model/tune_table.h")
#include "model/tune_table.h"
#endif
    Row{-1, 0, 0, 0, 0, 0, 0, -1}};
#undef PLUS_TUNE
#undef PLUS_TUNE_CALL

inline int g_force[5] = {-1, -1, -1, -1, -1};  // tools/tune.py: ≥ 0 that pick for every call of the family, −2 the rule

// the pick for a call, −1 = the rule's; on = the caller's P900 switch
inline int pick(int fam, int fmt, int n, int k, int epi, int M, bool on) {
  if (g_force[fam] != -1) return g_force[fam] < 0 ? -1 : g_force[fam];
  if (!on) return -1;
  for (const Row& r : kRows)
    if (r.fam == fam && r.fmt == fmt && r.n == n && r.k == k && r.epi == epi && r.lo <= M && M <= r.hi) return r.pick;
  return -1;
}

}  // namespace PLUS_NS::tune
