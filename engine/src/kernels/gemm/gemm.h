// gemm.h — the format GEMM library: y[M, n] = x[M, k] · Wᵀ for the checkpoint formats that run W8A8 on block-scaled
// FP8 tensor cores. One skeleton (gemm_dec.cuh: decode + mid, gemm_pf.cuh / gemm_pffb.cuh: prefill) × format policies
// (gemm_fmt.cuh: the weight word → MMA operand, the MMA kind, the 128-k group promotion) × activation rules
// (gemm_act.cuh) × split rules (gemm_pack.h); every regime, hook and schedule is the skeleton's. A model picks a format
// per weight (gemm_upload / gemm_make) and sets its SwiGLU clamp and schedule switches (gemm_model, below). Header only:
// the model's kernels/gemm/gemm.cu includes gemm_impl.cuh once and defines gemm_model(). bf16 weights (and weight-only
// MXFP8) stay in kernels/linear.
//
// Formats:
//   kGemmMxfp8A8: MXFP8 as labelled (e4m3 [n, k] · ue8m0 per [1, 32]), W8A8: the activation quantized to MXFP8 (ActMx:
//                upstream vLLM _mxfp8_e4m3_quantize_torch), m16n8k32 kind::mxf8f6f4.block_scale with both ue8m0 scales
//                in hardware, fp32 accumulate. (GLM: KDA q/k/v/o, dense gate/up/down, lm_head, MTP / vision MXFP8.)
//   kGemmFp8b  : FP8 block 128 × 128 with fp32 scales (e4m3 [n, k] · fp32 per [128, 128]), W8A8 as the official
//                FP8_PB_WO path (modelopt.py resolve: kFp8Static128BlockSym × kFp8Dynamic128Sym, QuantFP8 use_ue8m0 =
//                False): the activation per token per 128-k group (ActF32); per 128-k group the unit-scale m16n8k32 e4m3
//                MMA chain from 0 (4 MMAs), then acc = fma(stage, sw · sa, acc) — b12x block_fp8 (dense:
//                _accumulate_block_fp8_stage, gemv: acc + d · (rhs_scale · lhs_scale)). Scales that are not powers of two
//                in general (GLM: DSA q_a/kv_a/q_b/o, shared expert gate/up/down).
//   kGemmFp8e8 : FP8 block 128 × 128 whose fp32 scales are all powers of two (checked at upload), W8A8 with the
//                activation's UE8M0 groups (ActE8: 2^ceil(log2(amax / 448)) per token per 128-k group): both scales as
//                ue8m0 in hardware, the k32 blocks straight into one fp32 accumulator — ERNIE's FP8-block arithmetic
//                (models/ernie-5.5-flash kernels/gemm/fp8.cu: the same operands, slot order, chains, 256-k split units
//                and split sums; its own kernels add its fused ops). Compiled in when the model's TU defines
//                PLUS_GEMM_E8 before gemm_impl.cuh.
//
// One arithmetic rule a regime, fixed by (format, n, k) alone (deterministic, batch-invariant):
//   · weight rows are the MMA's A side (16-row tiles, packed at upload), tokens the B side (n8 tiles);
//   · mxfp8_a8 / e8b: the k32 blocks in ascending k chained straight into one fp32 accumulator from 0;
//     fp8b: a 128-k group = 4 k32 blocks in ascending k, its MMA chain into a stage accumulator from 0, then
//     acc = fma(stage, sw·sa, acc) — groups in ascending k;
//   · dec kind (decode ≤ 16, mid 17–128, any M of a verify / draft step): the chain over K split z's range (L.split,
//     from the shape at upload by the format's split rule, never from M), the S partials summed v = p0, v += p1 … in
//     split order (thread-block cluster through distributed shared memory). Decode and mid are one kernel with
//     different token tiles: a row's bits never depend on M, the kernel or the other rows.
//   · prefill kind (chunks > 128 rows; the caller's flag, never inferred from M): fp8b / mxfp8_a8 one chain over all K
//     (no split) — its own order, deterministic and chunk-size invariant; equal to the dec bits where L.split == 1.
//     e8b: the dec kind's chains and split sums (v = p0, v += p1 … in registers, ERNIE's rule) — prefill = dec bits.
//   · output rounding and epilogues at the store (both kinds): bf16(v) | fp32 v | bf16(bf16(v) + e) | SwiGLU with the
//     official clamp (SiluAndMulWithClamp: g = min(h_g, L), u = clamp(h_u, ±L), bf16(bf16(g / (1 + expf(−g))) · u),
//     h = bf16(v); L = gemm_model().glu_limit) | the same SwiGLU quantized as the next GEMM's activation in the weight's
//     own format (gemm_act_quant's arithmetic).
//
// Kernel ladder (docs/ladder.md):
// Family: format GEMM  Formats: MXFP8 W8A8, FP8 block W8A8 (fp32 / UE8M0 scales)  Regimes: decode ≤16 | mid 17–128 |
// prefill >128 | (long ctx: n/a)
// - One entry per regime with a step-kind flag from the model (dec / prefill); M picks tiles only inside a kind. [gemm()]
// - Floor per regime from tools/floor.py (bytes, FLOPs); stop within 20–25 %.
// - Bits: decode + mid = base chains and fold order (rows alone == batched); prefill owns its order (ref gate).
// - Hooks: PDL entry (launch_dependents early, weights before griddepcontrol.wait), deep loads (8 k32 blocks a warp
//   in registers), widest lane load (16 B a lane a k32 block, packed at upload), K split with fixed fold (cluster),
//   multi-matrix entry for same input (≤ 3 weights, one grid), prologue (act quant in the CTA at M ≤ 8) and
//   epilogue (round, add, SwiGLU, next quant) slots, graph-capturable (no host sync, no allocation in a call),
//   side-stream safe (state only in the caller's GemmWs, one per stream).
// - Mid: weights from DRAM once across row tiles (a weight block's token tiles are adjacent CTAs). One rule: MT 32 at
//   ≤ 64 rows, 64 above.
// - Prefill: 128×128 / 128×64 / 256×64 tiles, 2–4-stage cp.async pipelines, grouped raster, group chaining (chain =
//   true: the activation before griddepcontrol.wait, the wait before the store), lanes-friendly (no collectives);
//   MXFP8 W8A8 in ERNIE P1007's inner-loop form (gemm_model().pf_mx2), fp8b in its form (pf_fb2).
// - Tests: common engine/tests/test_gemmlib.py (random weights: rows alone == batched, prefill chunk invariance, e8b
//   dec == prefill, ms a regime); a model's own (GLM engine/tests/test_gemm.py: its shapes vs torch).
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"

namespace PLUS_NS {

enum GemmFmt : int { kGemmFp8b = 2, kGemmMxfp8A8 = 3, kGemmFp8e8 = 4 };
enum GemmKind : int { kGemmDec = 0, kGemmPrefill = 1 };  // the step's kind: verify / draft / decode vs prompt chunk
enum GemmEpi : int {
  kEpiBf16 = 0,  // y bf16 [M, n] = bf16(v)
  kEpiF32 = 1,   // y fp32 [M, n] = v (logits)
  kEpiAdd = 2,   // y bf16 [M, n] = bf16(bf16(v) + e)
  kEpiGlu = 3,   // glu weight: y bf16 [M, n/2] = SwiGLU(gate, up) with the clamp
  kEpiGluQ = 4,  // glu weight: the same SwiGLU quantized as the next GEMM's activation in the weight's own format:
                 // e4m3 q [M, n/2] + qs (4 bytes a token a 128-k group: fp8b fp32 [M, n/256], mxfp8_a8 ue8m0 [M, n/64],
                 // e8b ue8m0 × 4 [M, n/256] words)
};

constexpr int kGemmMaxDecRows = 128;  // a dec-kind launch covers ≤ 128 rows (more: passes of 128, same bits)
constexpr int kGemmMaxParts = 3;      // weights on one activation in one launch

// What the model sets: its SwiGLU clamp (config swiglu_limit; +inf: none) and its schedule switches (its patches; every
// one keeps the bits). The model's kernels/gemm/gemm.cu defines gemm_model(); every call reads it.
struct GemmModel {
  float glu_limit = __builtin_huge_valf();
  bool gluq_dec = true;  // dec kind kEpiGluQ: the last CTA of each quantization group quantizes the SwiGLU rows (GLM P1015)
                         // — else a gemm_act_quant launch after the GEMM
  bool pf_mx2 = true;    // mxfp8_a8 prefill M > 512: ERNIE P1007's inner-loop form (GLM P1101)
  bool pf_fb = true;     // fp8b prefill M > 512: 2 stages of 128 k, rows swizzled (GLM P1014)
  bool pf_fb2 = true;    // fp8b prefill M > 512, not kEpiGluQ: P1101's form (GLM P1016; before pf_fb)
};
GemmModel gemm_model();

// One weight on this rank, packed for the kernels (both kinds read the same copy):
//   w: [npad/16][k/32][512 B] — 16-row tile T, k32 block kb, lane (g = lane>>2, t = lane&3) 16 B (gemm_pack.h):
//      mxfp8_a8 (kPackMx): a0 … a3 = row 16T+g k 32kb+8t … +3 | row 16T+g+8 same | row 16T+g k 32kb+8t+4 … +7 |
//             row 16T+g+8 same (the slot permutation, in the MMA's register order)
//      fp8b / e8b (kPackNat): row 16T+g k 4t … | row 16T+g+8 k 4t … | row 16T+g k 16+4t … | row 16T+g+8 k 16+4t …
//             (the m16n8k32 A fragment a0 … a3)
//   s: mxfp8_a8 [npad/16][k/128][16 rows][4 k32 blocks] ue8m0 (a lane's row, 4 blocks: one 32-bit word; still 16 B a
//      tile a k32 block, a tile's scales contiguous from any 128-k boundary);
//      fp8b [npad/16][k/128] fp32 (the tile's 128-row block scale; a tile never straddles a block);
//      e8b  [npad/16][k/128] 4-byte words (the block scale's ue8m0 in all four bytes)
//   glu: n = 2d rows [gate d ‖ up d] packed per 64-row block b as gate rows 32b … 32b+31 then up rows 32b … 32b+31
//        (so a decode CTA's block, a prefill tile, holds both halves of its output features)
struct GemmLin {
  int fmt = 0, n = 0, k = 0, npad = 0, split = 1, glu = 0;
  uint8_t* w = nullptr;
  uint8_t* s = nullptr;
};

// From host bytes: w e4m3 [n, k] row-major; s mxfp8_a8 ue8m0 [n, k/32], fp8b / e8b fp32 per part: parts (row counts
// summing to n, each a multiple of 128 but the last) with scales [cdiv(part, 128), k/128] (a fused q_a ‖ kv_a: two
// parts). glu: rows [gate n/2 ‖ up n/2] (parts as given). split 0: from the shape (the format's split rule).
GemmLin gemm_make(int fmt, int n, int k, const uint8_t* w, const std::vector<const void*>& s,
                  const std::vector<int>& parts, int glu = 0, int split = 0);
// This rank's slices of `names` ("…weight"; "…weight_scale" or "…weight_scale_inv" beside each: U8 → MXFP8 W8A8, F32 →
// FP8 block: kGemmFp8b, or `fp8` = kGemmFp8e8 for a checkpoint whose block scales are powers of two), concatenated along
// n in the given order; glu: names = {gate, up}.
GemmLin gemm_upload(const Weights& W, const std::vector<std::string>& names, int glu = 0, int fp8 = kGemmFp8b);
void gemm_free(GemmLin& L);

// The activation of a call: bf16 x [M, ldx] (quantized by the call), or an already quantized one — q e4m3 [M, ldq] with
// qs 4 bytes a token a 128-k group (fp8b fp32 [M, ldq / 128], mxfp8_a8 ue8m0 [M, ldq / 32], e8b ue8m0 × 4 words
// [M, ldq / 128]; e.g. a kEpiGluQ output, or GLM's V-space merge rows). ldqs: the scale rows' stride in 4-byte words
// when not ldq / 128 (a row [q k bytes | qs k / 32 bytes] in one buffer: ldq = ldqs · 4 = its row bytes, qs = q + k;
// ldq % 16 == 0).
struct GemmAct {
  const bf16* x = nullptr;
  int ldx = 0;
  const uint8_t* q = nullptr;
  const void* qs = nullptr;
  int ldq = 0;
  int ldqs = 0;  // 0: ldq / 128
};
struct GemmOut {
  const GemmLin* L = nullptr;
  void* y = nullptr;  // bf16 / fp32 [M, ldy] (unused for kEpiGluQ)
  int ldy = 0;
  int epi = kEpiBf16;
  const bf16* e = nullptr;  // kEpiAdd: [M, lde]
  int lde = 0;
  uint8_t* q = nullptr;  // kEpiGluQ: e4m3 [M, ldq], qs as GemmAct's
  void* qs = nullptr;
  int ldq = 0;
};

// Per-stream scratch, reserved at load whatever the call mix (a call never allocates): the activation quantization of
// up to max_rows × max_k and the SwiGLU rows of a dec-kind kEpiGluQ (≤ 128 rows × max_d).
struct GemmWs {
  uint8_t* q = nullptr;
  void* qs = nullptr;  // 4 bytes a token a 128-k group
  bf16* h = nullptr;
  int max_rows = 0, max_k = 0, max_d = 0;
  int* cnt = nullptr;  // gluq_dec: dec-kind kEpiGluQ group tickets [16][cntld] (zero between calls)
  int cntld = 0;
};
GemmWs gemm_ws_alloc(int max_rows, int max_k, int max_d);
void gemm_ws_free(GemmWs& ws);

// outs[0 … n): weights of one format and one k on the same activation; one launch where the kind's kernel takes them
// together (dec: their splits divide the largest; prefill: one tile config), else one launch each — same bits.
// chain: the previous kernel on stream s is a gemm() on the same activation that does not write it (prefill kind:
// this launch's activation loads may start before griddepcontrol.wait, the wait moves before the store).
void gemm(int kind, const GemmOut* outs, int n, const GemmAct& a, int M, GemmWs& ws, cudaStream_t s,
          bool chain = false);
inline void gemm(int kind, const GemmOut& o, const GemmAct& a, int M, GemmWs& ws, cudaStream_t s, bool chain = false) {
  gemm(kind, &o, 1, a, M, ws, s, chain);
}
// Activation quantization of format fmt: x bf16 [M, k] (ldx) → q e4m3 [M, ldq] + qs (k % 128 == 0, ldq % 128 == 0), the
// format's rule (gemm_act.cuh) — fp8b ActF32, qs fp32 [M, ldq / 128]; mxfp8_a8 ActMx, qs ue8m0 [M, ldq / 32]; e8b
// ActE8, qs words [M, ldq / 128]. PDL launch.
void gemm_act_quant(int fmt, const bf16* x, int ldx, int M, int k, uint8_t* q, int ldq, void* qs, cudaStream_t s);

// tests
const char* gemm_path(int kind, const GemmLin& L, int M, int epi);  // which kernel / tile a call takes
int gemm_test_pf_cfg(int cfg);  // force a prefill tile config (−1: the rule); returns the previous one

}  // namespace PLUS_NS
