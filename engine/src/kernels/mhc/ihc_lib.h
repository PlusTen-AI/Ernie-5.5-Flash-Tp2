// ihc_lib.h — identity hyper-connections (iHC: 4 residual streams, mixers of pre 4 + post 4, no comb), the host-safe
// part of the hyper-connection library's iHC skeleton (kernels/mhc; kernels: ihc_lib.cuh). Numerics of vLLM's fused
// boundary (vllm/csrc/hy_v4_ihc_kernels.cu: round_before_norm = false for the sublayer pres, true for the head).
//
// Policy (the model defines PLUS_NS::IhcPolicy before including this header): kHidden D (a stream's width; Q = 4·D,
// a multiple of 256 with 256-q slices inside one stream), kEps (the statistics' and the norm's ε). Residual R [T, 4, D] bf16.
// One fp32 order for every T (batch-invariant; vLLM itself differs between its ≤ 48-token and prefill paths):
//   F = R.flatten (q = j·D + h), kSlices = Q/256 slices (slice s: stream s/(D/256), h from 256·(s%(D/256))); in slice s lane l
//   owns q = 256s + 8l + v (v = 0..7): chain c = fmaf(F_q, w_q, c) from 0 over v, then the warp's xor fold (16, 8, 4, 2,
//   1) → slice partial P_s; stat = P_0, then stat += P_s for s = 1 … kSlices − 1 (in order). The same for Σ F² (fmaf(F, F)).
//   rstd   = rsqrtf(ΣF² / Q + kEps)
//   pre_j  = 1 / (1 + expf(−fmaf(mix_j · rstd, scale0, base_j))) + 1e-6                       j = 0..3
//   post_j = 2 · (1 / (1 + expf(−fmaf(mix_{4+j} · rstd, scale1, base_{4+j})))) + 1e-6
//   a[h]   = fmaf(pre_3, R_3, fmaf(pre_2, R_2, fmaf(pre_1, R_1, fmaf(pre_0, R_0, 0))))          fp32, not rounded
//   inp    = bf16((a · rnorm) · w),  rnorm = rsqrtf(Σa² / D + kEps),  Σa²: per-row reduction below
// head (model.hc_head; 4 mixers, one scale): pre_j as above with scale0 = hc_head_scale; a = Σ_j (pre_j · R_j) as plain
//   multiply + add (no FMA, vLLM round_before_norm = true), a ← bf16(a), then h = bf16((a · rnorm) · w_norm).
// post: R'_j[h] = bf16(fmaf(post_j, y[h], R_j[h])) — the statistics of the next pre read the rounded R'.
// Per-row reduction of D (Σa², the norms): 384 threads, thread i owns h = 8i + v: chain from 0 over v (fmaf), warp
//   xor fold, then the 12 warp sums in order (w0 + w1 + … + w11).
#pragma once
#include <cstddef>

#include "core/common.h"

namespace PLUS_NS::ihclib {

using P = ::PLUS_NS::IhcPolicy;
constexpr int kHidden = P::kHidden;
constexpr int kQ = 4 * kHidden;        // the flattened residual row
constexpr int kSliceQ = 256;           // q a slice (one warp, 8 a lane)
constexpr int kSlices = kQ / kSliceQ;  // 48 at D 3072
constexpr float kEps = P::kEps;
static_assert(kHidden % kSliceQ == 0 && kHidden == 384 * 8, "slices inside one stream; per-row reduction 384 × 8");

struct IhcW {
  float* fn = nullptr;    // device fp32 [nm, Q] (hc_fn / hc_head_fn as stored)
  float* sb = nullptr;    // device fp32 [nm + 2]: base[nm], scale0, scale1 (head: scale1 unused)
  bf16* normw = nullptr;  // device bf16 [D]: the norm after the gated reduction
  int nm = 8;             // 8 (sublayer pre) or 4 (head)
};
// workspace floats at T tokens (slice partials [kSlices][T][nm + 1])
inline size_t ws_floats(int T) { return size_t(kSlices) * T * 9; }

}  // namespace PLUS_NS::ihclib
