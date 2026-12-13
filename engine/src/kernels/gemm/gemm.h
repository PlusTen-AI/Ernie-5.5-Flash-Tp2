// gemm.h — the format GEMM library: y[M, n] = x[M, k] · Wᵀ for the checkpoint formats that run W8A8 on block-scaled
// FP8 tensor cores. fp8b / mxfp8_a8: one skeleton (gemm_dec.cuh: decode + mid, gemm_pf.cuh / gemm_pffb.cuh: prefill) ×
// format policies (gemm_fmt.cuh: the weight word → MMA operand, the MMA kind, the 128-k group promotion) × activation
// rules (gemm_act.cuh) × split rules (gemm_pack.h). e8b: its own schedules of one arithmetic chosen by M
// (gemm_e8*.cuh) with fused prologue / epilogue ops and the model's hook policy for its own ops (gemm_e8_ops.cuh). A
// model picks a format per weight (gemm_upload / gemm_make) and sets its SwiGLU clamp and schedule switches (gemm_model,
// below). Header only: the model's kernels/gemm/gemm.cu includes gemm_impl.cuh once and defines gemm_model() — with
// PLUS_GEMM_FB 0 / PLUS_GEMM_E8 1 for the formats it builds (default fp8b + mxfp8_a8) and, for e8b ops of its own,
// PLUS_GEMM_HOOKS 1 with its struct GemmHooks first. bf16 weights (and weight-only MXFP8) stay in kernels/linear.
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
//   kGemmFp8e8 : FP8 block 128 × 128 whose fp32 scales are all powers of two (checked at upload; stored as UE8M0
//                bytes), W8A8 with the activation's UE8M0 groups (ActE8: 2^ceil(log2(amax / 448)) per token per 128-k
//                group, scales as bytes): both scales as ue8m0 in hardware, the k32 blocks straight into one fp32
//                accumulator — ERNIE's FP8-block linears (DeepSeek's UE8M0 FP8). Its schedules (gemm_e8.cuh): the
//                base kernel, dec (M ≤ 32) / mid (17 … 128) with the weights streamed to registers and the K splits
//                summed in a cluster, pf (64 × 128 tiles), tile (128 × 128, split 2 as a cluster) and seq (the split
//                chains in K order in one CTA) for prefill — chosen by M with the measured rules and the switches
//                gemm_model().e8_*; its fused ops (GemmPro, the e8b epilogues, GemmAux) and grouped weights (wo_a).
//                Compiled in when the model's TU defines PLUS_GEMM_E8 1 before gemm_impl.cuh.
//   kGemmMx4A8 : (compiled in when the model's TU defines PLUS_GEMM_MX4 1 before gemm_impl.cuh; a format not built
//                fails at upload) MXFP4 weights (e2m1 codes, one ue8m0 scale a row a 32-k group, no global scale — compressed-tensors
//                `mxfp4-pack-quantized`: `weight_packed` U8 [n, k/2] with the even k in the low nibble + `weight_scale`
//                U8 [n, k/32]) with FP8 activations per token per 128-k group, fp32 scales (ActF32 — the checkpoint's
//                input_activations: 8-bit float, group 128, dynamic; the same rule as kGemmFp8b's), W4A8: m16n8k32
//                kind::mxf8f6f4.block_scale e2m1 × e4m3 with the weight's ue8m0 scale in hardware and a unit
//                activation scale; per 128-k group the chain into a stage accumulator from 0 (4 MMAs), then
//                acc = fma(stage, sa, acc) — fp8b's skeleton and schedules with the weight scale moved into the
//                instruction. The codes are kept one a byte (bits 5:2, the instruction's e2m1 operand) in the
//                skeleton's 16-B lane words: the same 4-bit codes, 1 B a weight on the device. (GLM-5.3's RedHat
//                pack: the dense MLPs of layers 0–2. Routed experts stay packed 4-bit: kernels/expert
//                fmt_mxfp4_a8.cuh, the same arithmetic.)
//
// One arithmetic rule a regime, fixed by (format, n, k) alone (deterministic, batch-invariant):
//   · weight rows are the MMA's A side (16-row tiles, packed at upload), tokens the B side (n8 tiles);
//   · mxfp8_a8 / e8b: the k32 blocks in ascending k chained straight into one fp32 accumulator from 0;
//     fp8b: a 128-k group = 4 k32 blocks in ascending k, its MMA chain into a stage accumulator from 0, then
//     acc = fma(stage, sw·sa, acc) — groups in ascending k; mx4_a8: the same with acc = fma(stage, sa, acc);
//   · dec kind (decode ≤ 16, mid 17–128, any M of a verify / draft step): the chain over K split z's range (L.split,
//     from the shape at upload by the format's split rule, never from M), the S partials summed v = p0, v += p1 … in
//     split order (thread-block cluster through distributed shared memory). Decode and mid are one kernel with
//     different token tiles: a row's bits never depend on M, the kernel or the other rows.
//   · prefill kind (chunks > 128 rows; the caller's flag, never inferred from M): fp8b / mxfp8_a8 one chain over all K
//     (no split) — its own order, deterministic and chunk-size invariant; equal to the dec bits where L.split == 1.
//   · e8b: the kind is not read — every schedule runs the split chains and sums (v = p0, v += p1 … in split order),
//     so the bits are one rule whatever M; the schedule follows M (gemm_e8.cuh).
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

enum GemmFmt : int { kGemmFp8b = 2, kGemmMxfp8A8 = 3, kGemmFp8e8 = 4, kGemmMx4A8 = 5 };
enum GemmKind : int { kGemmDec = 0, kGemmPrefill = 1 };  // the step's kind: verify / draft / decode vs prompt chunk
enum GemmEpi : int {
  kEpiBf16 = 0,  // y bf16 [M, n] = bf16(v)
  kEpiF32 = 1,   // y fp32 [M, n] = v (logits)
  kEpiAdd = 2,   // y bf16 [M, n] = bf16(bf16(v) + e)
  kEpiGlu = 3,   // glu weight (fp8b / mxfp8_a8): y bf16 [M, n/2] = SwiGLU(gate, up) with the clamp
  kEpiGluQ = 4,  // glu weight (fp8b / mxfp8_a8): the same SwiGLU quantized as the next GEMM's activation in the weight's
                 // own format: e4m3 q [M, n/2] + qs (4 bytes a token a 128-k group: fp8b fp32 [M, n/256], mxfp8_a8
                 // ue8m0 [M, n/64])
  // e8b (gemm_e8_ops.cuh; h = bf16(v)):
  kEpiSigmoid = 5,  // y = bf16(σ(h))
  kEpiQ32 = 6,      // y = h, and h quantized by the UE8M0 rule at G 32 (an MXFP8 activation: ERNIE's MoE latent) into q
                    // e4m3 [M, ldy] / qs UE8M0 bytes [M, ldy / 32] (ldq 0 or ldy)
  kEpiMulQ = 7,     // bf16(h ⊙ e) quantized as the next GEMM's activation (G 128) into q [M, ldq] / qs [M, ldq / 128]
                    // (y = h only when given; M ≥ 2048 on tile's store, P1020 e8_mulq ≥ 256 — gemm_epi_in_store)
  kEpiActQ = 8,     // gate/up weight [gate n/2 ‖ up n/2]: bf16(act(gate, up)) (the model's gated activation, GemmHooks)
                    // quantized as the next GEMM's activation (G 128) into q [M, n/2] / qs; no y (seq's store only)
};
// e8b: an op on the activation before its quantization (GemmAct::pro, gemm_e8_ops.cuh) — the bytes the act quant would
// write from the op's own kernel's bf16 output
enum GemmPro : int {
  kProNone = 0,
  kProNorm = 1,  // bf16(norm(x, rs, w[c])): the model's RMSNorm over the k columns (its rs reduction, GemmHooks), w = pw [k]
  kProMul = 2,   // bf16(x ⊙ e): e = pw [M, k] (row stride pld)
  kProAct = 3,   // bf16(act(x[:, c], x[:, k + c])): the model's gated activation of a [gate k ‖ up k] row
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
  bool tune = true;      // P900 tune: the dec token tile and the prefill tile config from the model's table (core/tune.h)
  // e8b schedules (gemm_e8*.cuh; ERNIE's patches; off: the next schedule down, at the bottom the base kernel)
  bool e8_dec = true;       // P1000: M ≤ 32 weights streamed to registers, K splits summed in a cluster
  bool e8_pf = true;        // P1001: M > 32 64 × 128 tiles, the split chains in one CTA
  bool e8_fuse_act = true;  // P1002: M ≤ 8 a bf16 activation quantized in the dec CTAs (gemm_act_in_cta)
  bool e8_pdl = true;       // P1003: programmatic launches
  bool e8_multi = true;     // P1004: weights on one activation in one dec / mid launch
  bool e8_ops = true;       // P1005: the fused ops (gemm_ops_ok)
  bool e8_pf_next = true;   // P1006: dec / mid prefetch a warp's next 8 weight blocks into L2 after the wait
  bool e8_tile = true;      // P1007: M ≥ 256 128 × 128 tiles, split 2 as a 2-CTA cluster
  bool e8_tile_epi = true;  // P1008: the epilogue ops in tile's / seq's store
  bool e8_chain = true;     // P1009: siblings on one activation wait after their main loop (with e8_pdl)
  bool e8_seq = true;       // P1010: M ≥ 256 with a K split: the split chains in K order in the same warps
  bool e8_act_epi = true;   // P1011: kEpiActQ in seq's store
  bool e8_mid = true;       // P1012: 33 … 128 rows (dec's kernel, 32 / 64-row token tiles)
  bool e8_mid32 = true;     // P1013: mid from 17 rows (the shapes dec cannot stage)
  bool e8_mulq = false;     // P1020: kEpiMulQ (y null) with e staged in shared memory, on tile's store from 256 rows
  bool e8_eadd = false;     // P1021: kEpiAdd in tile's store with e staged in shared memory
  bool e8_rast = false;     // P1022: tile (split 1) at M ≥ 512 with K ≤ 1024 and an activation ≤ 8 MB: the tiles
                            // rastered as one group of all token tiles (each weight tile read from DRAM once)
  bool e8_ilv = false;      // P1024: same shapes: seq C3, and tile (split 1) with an epilogue op, issue a stage's copies
                            // after each k32 step's operand reads (weights after the first, tokens after the second)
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
//   glu: n = 2d rows [gate d ‖ up d] packed per 64-row block b as gate rows 32b … 32b+31 then up rows 32b … 32b+31
//        (so a decode CTA's block, a prefill tile, holds both halves of its output features)
//      e8b  [npad/16][k/128] UE8M0 bytes
//      mx4_a8: w as fp8b's (kPackNat) with each byte an e2m1 code in bits 5:2; s as mxfp8_a8's ue8m0 layout
//   groups (e8b): block-diagonal over `groups` equal row groups — group j's rows read activation block j (GemmAct gx /
//        gs; ERNIE's wo_a)
struct GemmLin {
  int fmt = 0, n = 0, k = 0, npad = 0, split = 1, glu = 0, groups = 1;
  uint8_t* w = nullptr;
  uint8_t* s = nullptr;
};

// From host bytes: w e4m3 [n, k] row-major (mx4_a8: e2m1 codes one a byte, bits 5:2); s mxfp8_a8 / mx4_a8 ue8m0
// [n, k/32], fp8b / e8b fp32 per part: parts (row counts
// summing to n, each a multiple of 128 but the last) with scales [cdiv(part, 128), k/128] (a fused q_a ‖ kv_a: two
// parts). glu: rows [gate n/2 ‖ up n/2] (parts as given). split 0: from the shape (the format's split rule: fp8b /
// mxfp8_a8 ≤ 8, e8b ≤ 16). groups (e8b): GemmLin::groups.
GemmLin gemm_make(int fmt, int n, int k, const uint8_t* w, const std::vector<const void*>& s,
                  const std::vector<int>& parts, int glu = 0, int split = 0, int groups = 1);
// This rank's slices of `names` ("…weight"; "…weight_scale" or "…weight_scale_inv" beside each: U8 → MXFP8 W8A8, F32 →
// FP8 block: kGemmFp8b, or `fp8` = kGemmFp8e8 for a checkpoint whose block scales are powers of two; a BF16 block scale
// (compressed-tensors `float-quantized` block weights: `weight_scale` in the model dtype) is the same multiplier,
// widened to fp32 exactly), concatenated along n in the given order; glu: names = {gate, up}. A name "…weight_packed"
// (U8 [n, k/2] e2m1 pairs, "…weight_scale" U8 [n, k/32] beside it) → kGemmMx4A8.
GemmLin gemm_upload(const Weights& W, const std::vector<std::string>& names, int glu = 0, int fp8 = kGemmFp8b,
                    int groups = 1);
void gemm_free(GemmLin& L);

// The activation of a call: bf16 x [M, ldx] (quantized by the call), or an already quantized one — q e4m3 [M, ldq] with
// qs (fp8b fp32 [M, ldq / 128], mxfp8_a8 ue8m0 [M, ldq / 32] — 4 bytes a token a 128-k group —, e8b UE8M0 bytes
// [M, ldq / 128]; e.g. a kEpiGluQ output, or GLM's V-space merge rows). ldqs (fp8b / mxfp8_a8): the scale rows' stride
// in 4-byte words when not ldq / 128 (a row [q k bytes | qs k / 32 bytes] in one buffer: ldq = ldqs · 4 = its row
// bytes, qs = q + k; ldq % 16 == 0). q set: the quantized one is read (x ignored).
// e8b with x: pro (GemmPro) an op on x first (pw / pld its operand); xq / xqs / ldxq where x (or the op's result) is
// quantized when the call does not do it in the CTA (the caller's buffers: a later call may read them; else the
// GemmWs). gx / gs: a grouped weight's activation block j at q + j·gx bytes, its scales qs + j·gs bytes.
struct GemmAct {
  const bf16* x = nullptr;
  int ldx = 0;
  const uint8_t* q = nullptr;
  const void* qs = nullptr;
  int ldq = 0;
  int ldqs = 0;  // 0: ldq / 128
  int pro = kProNone;
  const bf16* pw = nullptr;
  int pld = 0;
  uint8_t* xq = nullptr;
  uint8_t* xqs = nullptr;
  int ldxq = 0;
  long gx = 0, gs = 0;
};
inline GemmAct gemm_aq(const uint8_t* q, const void* qs, int ldq) {  // an already quantized activation
  GemmAct a;
  a.q = q, a.qs = qs, a.ldq = ldq;
  return a;
}
// e8b: x (after op pro on it: pw, pld) quantized into xq / xqs (row stride ldxq) or in the CTA
inline GemmAct gemm_ax(const bf16* x, int ldx, uint8_t* xq, uint8_t* xqs, int ldxq, int pro = kProNone,
                       const bf16* pw = nullptr, int pld = 0) {
  GemmAct a;
  a.x = x, a.ldx = ldx, a.xq = xq, a.xqs = xqs, a.ldxq = ldxq, a.pro = pro, a.pw = pw, a.pld = pld;
  return a;
}
struct GemmOut {
  const GemmLin* L = nullptr;
  void* y = nullptr;  // bf16 / fp32 [M, ldy] (unused for kEpiGluQ / kEpiActQ)
  int ldy = 0;
  int epi = kEpiBf16;
  const bf16* e = nullptr;  // kEpiAdd, kEpiMulQ: [M, lde]
  int lde = 0;
  uint8_t* q = nullptr;  // kEpiGluQ, kEpiQ32, kEpiMulQ, kEpiActQ: e4m3 [M, ldq], qs as GemmAct's
  void* qs = nullptr;
  int ldq = 0;  // (e8b: 0 = ldy)
};
// e8b: a side op of the model's (GemmHooks::aux_rows; ERNIE: the kv RMSNorm y [M, n] = bf16(norm(x)) with weight w)
// in the same launch as the call's GEMMs (M ≤ 8: an extra unit of the dec launch) or as its activation op's
struct GemmAux {
  const bf16* x = nullptr;
  int ldx = 0;
  const bf16* w = nullptr;
  int n = 0;
  bf16* y = nullptr;
  int ldy = 0;
};

// Per-stream scratch, reserved at load whatever the call mix (a call never allocates): the activation quantization of
// up to max_rows × max_k, the SwiGLU rows of a dec-kind kEpiGluQ (≤ 128 rows × max_d), e8b's split partials (part:
// ≥ gemm_ws_part of every call; 128-byte aligned).
struct GemmWs {
  uint8_t* q = nullptr;
  void* qs = nullptr;  // 4 bytes a token a 128-k group
  bf16* h = nullptr;
  int max_rows = 0, max_k = 0, max_d = 0;
  int* cnt = nullptr;  // gluq_dec: dec-kind kEpiGluQ group tickets [16][cntld] (zero between calls)
  int cntld = 0;
  float* part = nullptr;
  size_t part_bytes = 0;
};
GemmWs gemm_ws_alloc(int max_rows, int max_k, int max_d, size_t part_bytes = 0);
void gemm_ws_free(GemmWs& ws);
size_t gemm_ws_part(const GemmLin& L, int M);  // e8b: the GemmWs::part bytes a call of M rows on L may use

// outs[0 … n): weights of one format and one k on the same activation; one launch where the kind's kernel takes them
// together (dec: their splits divide the largest; prefill: one tile config), else one launch each — same bits.
// chain: the previous kernel on stream s is a gemm() on the same activation that does not write it (prefill kind:
// this launch's activation loads may start before griddepcontrol.wait, the wait moves before the store; e8b: not read
// — its sibling chains are within one call, P1009). aux (e8b): the side op.
void gemm(int kind, const GemmOut* outs, int n, const GemmAct& a, int M, GemmWs& ws, cudaStream_t s,
          bool chain = false, const GemmAux* aux = nullptr);
inline void gemm(int kind, const GemmOut& o, const GemmAct& a, int M, GemmWs& ws, cudaStream_t s, bool chain = false,
                 const GemmAux* aux = nullptr) {
  gemm(kind, &o, 1, a, M, ws, s, chain, aux);
}
// Activation quantization of format fmt: x bf16 [M, k] (ldx) → q e4m3 [M, ldq] + qs (k % 128 == 0, ldq % 128 == 0), the
// format's rule (gemm_act.cuh) — fp8b / mx4_a8 ActF32, qs fp32 [M, ldq / 128]; mxfp8_a8 ActMx, qs ue8m0 [M, ldq / 32] (PDL
// launch); e8b ActE8, qs UE8M0 bytes [M, ldq / 128] (= gemm_act_quant_e8 at G 128).
void gemm_act_quant(int fmt, const bf16* x, int ldx, int M, int k, uint8_t* q, int ldq, void* qs, cudaStream_t s);
// The UE8M0 rule (ActE8) at G 128 or 32 (an MXFP8 activation by the same rule: ERNIE's MoE latent): q e4m3 [M, ldq],
// qs UE8M0 bytes [M, ldq / G] (built with PLUS_GEMM_E8)
void gemm_act_quant_e8(const bf16* x, int ldx, int M, int k, int G, uint8_t* q, int ldq, uint8_t* qs, cudaStream_t s);
// e8b questions a caller asks before it shapes a call (gemm_model()'s switches):
bool gemm_ops_ok(int M);      // may it use GemmAct::pro, the e8b epilogue ops and GemmAux at M rows (P1005)?
bool gemm_act_in_cta(int M);  // is a bf16 activation of M rows quantized in the CTAs (P1002) — else quantize it first
bool gemm_epi_in_store(const GemmLin& L, int M, int epi, const GemmWs& ws);  // epilogue epi in the GEMM's store (P1008)
                                                                              // (kEpiMulQ, kEpiActQ: only there)

// tests
const char* gemm_path(int kind, const GemmLin& L, int M, int epi);  // which kernel / tile a call takes (e8b: "P1000" …)
int gemm_test_pf_cfg(int cfg);  // force a prefill tile config (−1: the rule); returns the previous one
enum GemmTestE8 : int { kTestE8Seq = 0, kTestE8Mid = 1, kTestE8Pfn = 2 };
int gemm_test_e8(int what, int v);  // e8b: seq's config 0–6 (−1: the rule), mid's token tile 32 / 64 / 128 (0: the rule),
                                    // dec / mid's L2 prefetch depth (k32 blocks); returns the previous value

}  // namespace PLUS_NS
