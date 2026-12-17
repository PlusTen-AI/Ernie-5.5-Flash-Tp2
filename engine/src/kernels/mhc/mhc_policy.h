// mhc_policy.h — the mHC library's policy contract (host-safe: no device code). A model's kernels/mhc/mhc.h includes
// it and defines `PLUS_NS::MhcPolicy`; its kernels/mhc/mhc.cu includes the kernels (mhc_lib.cuh) and dispatches.
//
// The hyper-connection library (kernels/mhc) has three skeletons, each with its policy: mHC (mhc_lib.cuh, this file),
// iHC (ihc_lib.h / ihc_lib.cuh: identity HC, pre + post mixers, no comb) and gated HC (hc_lib.h / hc_lib.cuh: a rank-r
// LoRA gate with injection logits).
// One skeleton (mhc_lib.cuh) serves every mixer of the DeepSeek-V4 / vLLM mHC form (ERNIE 5.5, GLM-5.3): the same
// layouts, chains and fold orders; what differs between the models' official code is a policy below. 4 streams, 24
// mixer rows (pre 4, post 4, comb 16); the hidden size is the policy's (kHidden below, 4096 when not named) —
// static_asserts in mhc_lib.cuh (Shp).
//
// A policy is a struct of constexpr members:
//   kFnF32       fn storage: true = fp32, false = bf16 (both in quads [h][24][4]: the 4 streams of one dim h); the
//                layer-0 broadcast fn (Σ over the streams) is fp32 either way
//   kFactor      the mixer's RMS factor f from y = Σx² over the D inputs (D = 16384; layer 0: 4096), kFactorEps its ε
//   kHcEps       pre + ε, the softmax + ε, the Sinkhorn sums' ε
//   kNormEps     the fused RMSNorm's ε (the collapse)
//   kPostMult    post = σ(·) · kPostMult
//   kSinkhorn    Sinkhorn iterations (colnorm, then kSinkhorn − 1 × {rownorm, colnorm})
//   kCol         the collapse chain's first two terms (below)
//   kEmbedFromR  layer-0 pre: true = e read from R's stream 0 (the model wrote R = [e, e, e, e]; R not written),
//                false = e read from `in` [M][H] and R = [e, e, e, e] written by the pre
// Optional members (absent = the default; mhc_lib.cuh hidden_of / pre_prev_of / norm_rounded_of):
//   kHidden      H, a stream's width: 4096 (default; ERNIE 5.5, GLM-5.3) or another multiple of 512 (DeepSeek-V4.1 5120)
//   kPrePrev     false (default): the collapse weights R' with this mixer's pre. true (DeepSeek-V4.1, model.py 983–996):
//                with the previous mixer's pre (Args::pre_in; layer 0: the identity), this mixer's pre to Args::pre_out
//   kNormRounded false (default): the collapse's RMS statistic over ol² (vLLM's fused op). true (DeepSeek-V4.1): over
//                bf16(ol)² (its RMSNorm reads the bf16 hc_pre output)
#pragma once

namespace PLUS_NS::mhclib {

enum class Factor : int {
  rsqrt_eps,     // f = rsqrtf(y / D + ε)                 (GLM: vLLM big_fuse, ε = rms_norm_eps)
  inv_sqrt_eps,  // f = 1 / (√(y / D) + ε)  IEEE √ and ÷  (ERNIE: vLLM-ERNIE's mhc_pre, ε = 1e-6)
};

// the collapse of one dim, ol = Σ_i pre_i · R'_i; both end v = fma(pre_2, R'_2, v), ol = fma(pre_3, R'_3, v)
enum class Col : int {
  mul0,   // v = fma(pre_1, R'_1, pre_0 · R'_0)   (GLM: tilelang's ol += pre · x)
  fma01,  // v = fma(pre_0, R'_0, pre_1 · R'_1)   (ERNIE: nvcc's contraction of ((p0·x0 + p1·x1) + p2·x2) + p3·x3)
};

}  // namespace PLUS_NS::mhclib
