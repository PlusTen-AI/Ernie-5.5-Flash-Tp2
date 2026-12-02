// mhc.h — ERNIE's manifold-constrained hyper-connections (docs/model.md "mHC") with the numerics of vLLM-ERNIE's fused
// post + pre path (vllm_ernie/models/ernie5_5/mhc.py mhc_fused_post_pre_tilelang → vLLM mhc_fused_tilelang + the ERNIE
// big-fuse kernel), used for every M (batch-invariant: one fixed fp32 order, no TF32 path). Residual R [M, 4, H] bf16.
// The kernels are the common mHC library (kernels/mhc/mhc_lib.cuh: the arithmetic and the schedules) under ERNIE's
// policy below; this engine's own: the dispatch (mhc.cu), the last post alone and hc_head.
//
// post (one sublayer's output `out`, the previous pre's post / comb; comb[i][j] = comb[4i + j]):
//   r_j  = fma(c[3][j], R_3, fma(c[2][j], R_2, fma(c[1][j], R_1, fma(c[0][j], R_0, post_j · out))))     fp32
//   R'_j = bf16(r_j)                                                                                   (stored)
// pre (of the next sublayer) on the UNROUNDED r: with x_q = r_j[h] at q = 4h + j (h-major), fp32 fn on CUDA cores,
//   64 chunks c of 256 q (h ∈ [64c, 64c+64), all 4 streams); chunk partial P_c[n] = sequential fmaf from 0 over its q
//   of fn[n][j·H+h]·x_q (n < 24) and x_q·x_q (n = 24, Σr²); y[n] = P_0[n], then y[n] += P_c[n] for c = 1 … 63.
//   mixes = y[0:24] · 1/(sqrt(y[24]/16384) + 1e-6)   (ERNIE's RMS factor)
//   pre = σ(mixes[0:4]·s0 + b) + 1e-6 · post = 2σ(mixes[4:8]·s1 + b) · comb = softmax_row(mixes[8:24]·s2 + b) + 1e-6,
//   comb /= colsum + 1e-6, 19× { /= rowsum + 1e-6; /= colsum + 1e-6 }   (IEEE divisions)
//   input = RMSNorm_w(bf16(Σ_j pre_j R'_j))   on the stored bf16 R' (the sublayer's input / post-attention norm), eps
//   1e-6, Σ_j as fma(pre_3, R'_3, fma(pre_2, R'_2, fma(pre_0, R'_0, pre_1 · R'_1))) (the contraction nvcc gave
//   ((p0·x0 + p1·x1) + p2·x2) + p3·x3 in the engine's own kernels before the library)
// Layer 0's first pre (R = [e, e, e, e] from embed4): fn_b[n][h] = ((fn[n][h] + fn[n][H+h]) + fn[n][2H+h]) + fn[n][3H+h]
//   (vLLM-ERNIE finalize_mhc_broadcast_weights), y and Σe² over h in 64 chunks of 64 h (same chunk rule), mixes =
//   y · 1/(sqrt(Σe²/4096) + 1e-6); the rest as above with R'_j = e (e read from R's stream 0).
// The last layer's post alone (mhc_post) uses the post expression above; hc_head is unchanged.
//
// Schedules (mhc.cu; every one bitwise the base): base one CTA per row. P2405 mhc_verify (M ≤ 32) and P2406 mhc_verify64
// (33 … 64, with P2405): the library's chunk_rows, one block of rows a chunk CTA. P2400 mhc_dec (M ≤ 16; P2404
// mhc_rows_pdl: its row kernel lets the next launch early) and P2401 mhc_big (M > 16): chunk_rows over blocks of 16 rows.
// P2403 mhc_prefill (post + pre, M ≥ 256): the library's pf with 2 row blocks a CTA. P2402 mhc_fuse (M ≥ 256): pf with one
// row block a CTA; the layer-0 pre: pf2 with 4 row blocks a CTA (the library's ticket-warp form).
// mix: kept in the interface (scratch), not used by these kernels.
#pragma once
#include <string>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/mhc/mhc_policy.h"

namespace e55 {

// the mHC library's policy (kernels/mhc/mhc_policy.h)
struct MhcPolicy {
  static constexpr bool kFnF32 = true;  // mapping_proj fp32
  static constexpr mhclib::Factor kFactor = mhclib::Factor::inv_sqrt_eps;
  static constexpr float kFactorEps = 1e-6f, kHcEps = 1e-6f, kNormEps = kEps, kPostMult = 2.0f;
  static constexpr int kSinkhorn = 20;
  static constexpr mhclib::Col kCol = mhclib::Col::fma01;
  static constexpr bool kEmbedFromR = true;  // embed4 writes R = [e, e, e, e] before layer 0's pre
};

struct MhcW {
  float* fnq = nullptr;     // device fp32 [4096 h][24][4 j]: fn[n][j·4096 + h] (the library's quads)
  float* fnb = nullptr;     // device fp32 [1024][24][4]: the broadcast mixer (layer 0's attention pre only)
  float* sb = nullptr;      // device [27]: base[24], scale[3]
  bf16* normw = nullptr;    // device [4096] the fused RMSNorm's weight
};
// prefix: "model.layers.N.self_attention_hyper_connection." / "...mlp_hyper_connection."; norm: the RMSNorm weight.
// Layer 0's attention mixer also gets fnb.
MhcW mhc_upload(const Weights& W, const std::string& prefix, const std::string& norm);
void mhc_free(MhcW& m);

struct HcHead {
  float* fn = nullptr;  // device [4, 16384] fp32
  float* sb = nullptr;  // device [5]: base[4], scale
};
HcHead hc_head_upload(const Weights& W, const std::string& prefix = "model.mhc_contract.");  // or the draft's

// Shapes: R bf16 [M, 4, 4096]; out bf16 [M, 4096]; post fp32 [M, 4]; comb fp32 [M, 16]; inp bf16 [M, 4096];
// mix fp32 scratch [M, 72]. M ≤ 8192 a call (the library's workspace; calls on one stream).
// Layer 0's first pre: R = [e, e, e, e] (embed4) → post, comb, inp (broadcast mixer; m must be layer 0's attention).
void mhc_pre_embed(const MhcW& m, const bf16* R, int M, float* mix, float* post, float* comb, bf16* inp, cudaStream_t s);
// The post of one sublayer and the pre of the next (every boundary but the first and the last): R ← R' in place;
// post / comb are read (this post) and then overwritten (the next pre); inp = the next sublayer's input.
void mhc_post_pre(const MhcW& m, const bf16* out, bf16* R, int M, float* mix, float* post, float* comb, bf16* inp,
                  cudaStream_t s);
// A pre on a stored residual (x_q = the bf16 R itself) — vLLM-ERNIE's unfused mhc_pre; not used by the step.
void mhc_pre(const MhcW& m, const bf16* R, int M, float* mix, float* post, float* comb, bf16* inp, cudaStream_t s);
// The last layer's post alone (before hc_head): Rout = R' (Rout may be R)
void mhc_post(const bf16* out, const bf16* R, const float* post, const float* comb, int M, bf16* Rout, cudaStream_t s);
// rows[r] of R → h bf16 [R, 4096] (rows: device int [n])
void hc_head(const HcHead& h, const bf16* R, const int* rows, int n, bf16* out, cudaStream_t s);
// Tests only: rows a chunk-partial warp chain (0 = from M; 1, 2, 4, 8 forced — same bits)
void mhc_p164_rows(int r);

}  // namespace e55
