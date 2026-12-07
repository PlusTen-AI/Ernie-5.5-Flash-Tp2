// linear.h — y[M,N] = x[M,K] · Wᵀ. M ≤ 64 (decode): skinny GEMM, weights streamed once per call. 64 < M ≤ 8192
// (prefill): tiled tensor-core GEMM over the same packed weights (linear_prefill.cuh) whose every output is bitwise the
// decode kernel's (same MMA operands, chain and split order) — the switch at M = 64 changes no value. Patch P004
// gemm_tune (p004_gemm_tune.cuh) replaces the prefill tiles of split-1 shapes with faster ones, same bits. Patch P670
// lin_split_pf (p670_lin_parts.cuh) runs the K-split shapes the base prefill kernel does not take (split > 5, before: 64-row
// passes of the decode kernel) as one tiled launch whose split sums are folded in registers in split order, same bits.
// Formats: MXFP8 (W8A16: bf16 activations, weights dequantized exactly e4m3·2^(s−127), fp32 accumulate) and bf16.
// Note: a checkpoint layer labelled MXFP8 is W8A8 (activations MXFP8 too, docs/new-engine.md §1) — this W8A16 path
// widens it; a new engine runs such layers on a W8A8 format kernel (kernels/gemm) and keeps this one for bf16 weights
// (and the 12-bit copies), or for a weight-only (W8A16) label.
// Patch P013 lin_pack12 (p013_pack12.cuh): a bf16 Lin may also hold a lossless 12-bit copy (pack12 at upload) that the
// decode kernel reads instead (M ≤ 64, same MMA operands → same bits, 25 % fewer bytes); M > 64 reads the bf16 copy.
// Patches P771 lm12_only / P098 lin12_prefill (p098_lin12_prefill.cuh): a Lin uploaded with kPack12Only keeps only the
// 12-bit copy (no bf16 copy: L.w == nullptr) and every M reads it — M ≤ 64 the decode kernel, M > 64 a tiled prefill
// kernel that unpacks the same bf16 operands in registers (same MMAs, chains and split sums → every output bitwise the
// bf16 copy's). With P098 on, a Lin that has both copies also takes that prefill kernel at M > 64.
// INT8 weight-only copy (W8A16, a model setting, not a patch; int8_copy.cuh): a bf16 Lin uploaded with kInt8Both is also
// quantized at load on the GPU — per row, groups of 32 consecutive k: scale = fp16(amax / 127) (rn), q = clamp(rint(w /
// float(scale)), ±127) (half to even), amax 0 (or a scale that rounds to 0) → scale 0, q 0 — and the decode kernel reads
// that copy at M ≤ 64: per group an fp32 MMA chain of x·q from 0 (two k16 steps), then acc = fma(chain, float(scale),
// acc) over the groups in ascending k, K splits (fixed per shape) summed in order. kInt8Only keeps only the INT8 copy
// (L.w == nullptr). Which copy a call reads is its LinCopy argument: kInt8 the INT8 copy at every M, kBf16 the bf16
// values (bf16 copy, or its lossless 12-bit copy — same bits) at every M, kAuto (default) the INT8 copy when there is no
// bf16 one or at M ≤ 64, else the bf16 copy. An engine with two copies passes the copy of the step kind (decode-kind
// kInt8, prefill-kind kBf16), never kAuto: kAuto ties the copy to M. The INT8 copy at M > 64: a tiled GEMM
// (int8_prefill.cuh) whose every output row is bitwise the decode kernel's (same operands, group chains, scaled adds
// and split sums). K must be a multiple of 128.
// Several checkpoint tensors can be fused along N at upload (vLLM's local output order):
//   e.g. qkv = q_proj ‖ k_proj ‖ v_proj   ·  gate_up = gate_proj ‖ up_proj   (MODEL: the fusions this model uses)
// Contract (all kernels in this engine): deterministic and batch-invariant — a row's result never depends on M or on
// the other rows (fixed reduction order, no float atomics).
#pragma once
#include <string>
#include <vector>

#include "core/common.h"
#include "core/weights.h"

namespace PLUS_NS {

constexpr int kMaxRows = 8192;   // M limit of lin_forward
constexpr int kDecodeRows = 64;  // M ≤ this: skinny decode kernel; above: tiled prefill GEMM (same per-row arithmetic)

struct Lin {
  int fmt = WMat::BF16;  // WMat::BF16 | WMat::MXFP8 | WMat::NVFP4 (lin_make_nvfp4, decode only)
  int n = 0, k = 0;
  void* w = nullptr;      // device, kernel layout (owned); null for a 12-bit-only Lin (kPack12Only)
  uint8_t* s = nullptr;   // device scales, kernel layout (MXFP8)
  int npad = 0;           // n rounded up to the 64-row CTA tile (zero rows)
  int split = 1;          // K splits (fixed per shape at upload, summed in fixed order; never depends on M)
  float gs = 1.f;         // NVFP4: global scale · 2^8
  // P013 lin_pack12 (bf16 only): 12-bit copy for the decode kernel, layout in p013_pack12.cuh; null when not built
  uint8_t* pk = nullptr;       // device: 768 B per (16-row tile, k32 block)
  uint8_t* pk_base = nullptr;  // device: per row exponent window base, npad bytes
  uint32_t* pk_xo = nullptr;   // device: per tile first exception [npad/16 + 1]
  uint32_t* pk_x = nullptr;    // device: exceptions (kb, lane, slot, exact high byte), sorted per tile
  int pk_nx = 0;               // exceptions in pk_x
  bool dec12 = false;          // the 12-bit copy is for decode only — M > 64 reads the bf16 copy (not P098); set at load
  // INT8 copy (kInt8Both / kInt8Only); null when not built. Per (16-row tile T, k32 block kb), as MXFP8: 512 B, lane (g,t)
  // at lane·16 = [row 16T+g, k 32kb+8t … +7 | row 16T+g+8, same k]; scales 32 B, fp16 of row 16T+g at 4g, of row
  // 16T+g+8 at 4g+2.
  uint8_t* q8 = nullptr;   // device: npad · k bytes
  uint8_t* q8s = nullptr;  // device: npad / 16 · k / 32 · 32 bytes
  int split8 = 1;          // K splits of the INT8 copy (from the shape, like split)
};

// second-copy modes of lin_upload / lin_make (bf16 only): no 12-bit copy · both copies (P013) · the 12-bit copy only (P771 /
// P098: the bf16 copy is never uploaded; every M reads the 12-bit one) · INT8 copy + bf16 copy (decode / prefill) · the
// INT8 copy only (every M)
enum : int { kPack12None = 0, kPack12Both = 1, kPack12Only = 2, kInt8Both = 3, kInt8Only = 4 };
// the copy a lin_forward call reads (a Lin with an INT8 copy): the INT8 copy · the bf16 values (bf16 or 12-bit copy) ·
// automatic (the INT8 copy at M ≤ 64 or when it is the only one, else bf16). A copy the Lin does not have fails.
enum class LinCopy : int { kAuto = 0, kBf16 = 1, kInt8 = 2 };
// Upload this rank's slices of `names` (weights; for MXFP8 the matching `<name>_scale` = `...weight_scale` is used),
// concatenated along N in the given order. pack12 (bf16 only): also build the P013 12-bit copy (checked bit-exact) or
// the INT8 copy (quantized per row, so fusions along N are unchanged).
Lin lin_upload(const Weights& W, const std::vector<std::string>& names, int pack12 = kPack12None);
// Same from host row-major bytes: w [n,k] (e4m3 or bf16), s [n,k/32] ue8m0 (MXFP8). split 0 = chosen from the shape.
Lin lin_make(int fmt, int n, int k, const uint8_t* w, const uint8_t* s, int split = 0, int pack12 = kPack12None);
// Tests: the P013 copy unpacked on the device to bf16 [n, k] row-major (same unpacking as the decode kernel).
void lin_pack12_unpack(const Lin& L, bf16* out, cudaStream_t s);
// NVFP4 copy of a bf16 [n, k] matrix (quantized here; k % 256 == 0), for draft-only weights: decode kernel only (M ≤ 64).
Lin lin_make_nvfp4(int n, int k, const bf16* w);
// The same Lin from NVFP4 already quantized (modelopt's stored form: codes [n][k / 2], element 2j the low nibble of
// byte j; e4m3 scales [n][k / 16]; global scale g — w = e2m1 · e4m3 · g); host pointers. Decode kernel only (M ≤ 64).
Lin lin_load_nvfp4(int n, int k, const uint8_t* codes, const uint8_t* scales, float g);
void lin_free(Lin& L);

// x [M, k] bf16 row-major, 16-byte aligned; M ≤ kMaxRows. No workspace or global state (split-K partials are reduced
// inside a thread-block cluster), so calls may run concurrently on any streams.
// c: the copy (LinCopy; a Lin without an INT8 copy reads its one copy whatever c, except kInt8 → fail).
void lin_forward(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s, LinCopy c = LinCopy::kAuto);  // y bf16 [M, n]
void lin_forward_f32(const Lin& L, const bf16* x, float* y, int M, cudaStream_t s,
                     LinCopy c = LinCopy::kAuto);  // y fp32 [M, n] (logits)
// = lin_forward(…, LinCopy::kInt8): the INT8 copy at any M. M > 64 the tiled INT8 GEMM — every row's bits as at M ≤ 64.
void lin_forward_q8(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s);
void lin_forward_q8_f32(const Lin& L, const bf16* x, float* y, int M, cudaStream_t s);
// P114 lin_pair: two Lins on the same x (same K and split, e.g. P700's column halves) as one launch when the patch is
// on and the shapes allow (M ≤ 32, P772 lin_small64: ≤ 64; one wave); otherwise lin_forward_f32(A), then
// lin_forward_f32(B). Same bits.
void lin_forward_f32_pair(const Lin& A, const Lin& B, const bf16* x, float* ya, float* yb, int M, cudaStream_t s);

// Several Lins (same K and split; bf16 outputs y_i [M, n_i]) on inputs x_i, e.g. the same-input small projections:
// one launch where a variant covers the shape — P671 lin_parts (M ≤ 32: P114's kernel, each part its own x), P670
// lin_split_pf (M > 128, one x shared: the tiled K-split kernel) — else lin_forward for each. Same bits as the latter.
void lin_forward_parts(const Lin* const* Ls, const bf16* const* xs, bf16* const* ys, int n, int M, cudaStream_t s);

// Tests only: force the P004 gemm_tune tile (-1 = automatic, 0 = 128×128, 1 = 128×64); applies while the patch is on.
void lin_p004_tile(int t);
// Tests only: force the P098 prefill tile (-1 = automatic, 0 = 128×128, 1 = 128×64).
void lin_p098_tile(int t);
// Tests only: force the INT8 copy's prefill tile (-1 = automatic, 0 = 128×128, 1 = 128×64, 2 = 128×64 deep; split-1 shapes).
void lin_q8_tile(int t);
// Tests only: P114 / P115 warps a CTA (0 = automatic; 1, 2, 4 forced — same bits).
void lin_p114_warps(int w);

}  // namespace PLUS_NS
