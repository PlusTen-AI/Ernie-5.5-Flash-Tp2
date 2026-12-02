// hc_lib.h — gated hyper-connections (HC: S residual streams mixed through a rank-r LoRA gate, with injection logits),
// the host-safe part of the hyper-connection library's HC skeleton (kernels/mhc; kernels and math: hc_lib.cuh).
// Policy (the model defines PLUS_NS::HcPolicy before including this header): kHidden H (a stream), kStreams S, kRank r
// (the down projection: r LoRA rows + S injection rows), kEps (the grouped RMSNorm's ε), kMaxRows (rows a call;
// workspaces are allocated once for it).
#pragma once
#include "core/common.h"

namespace PLUS_NS::hclib {

using P = ::PLUS_NS::HcPolicy;
constexpr int kHidden = P::kHidden, kStreams = P::kStreams, kHcRank = P::kRank, kHcDown = kHcRank + kStreams;
constexpr int kHcMaxRows = P::kMaxRows;
constexpr float kEps = P::kEps;
static_assert(kStreams == 4 && kHcRank == 320 && kHidden == 2560, "the kernels' tile, chunk and lane maps (one shape)");

struct HcW {
  const float* norm = nullptr;   // [S·H] hc_norm weight as fp32
  const void* down = nullptr;    // [r (+ S inject), S·H] bf16, kernel layout
  const void* up = nullptr;      // [S·H, r] bf16, kernel layout
  bool inject = true;            // false for the final mixer
  const void* pk = nullptr;      // P2415 hc_pack12: lossless 12-bit copy of down (lora rows) and up for the decode kernels
};

}  // namespace PLUS_NS::hclib
