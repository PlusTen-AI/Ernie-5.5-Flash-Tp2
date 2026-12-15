// common.h — shared types and constants of the engine (GB10, sm_121a, TP=2); the model's own: model/consts.h (end of
// this file). Math: docs/model.md.
// Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace PLUS_NS {

using bf16 = __nv_bfloat16;

// ---- model constants: model/consts.h (included at the end of this file) ------------------------------------------

// ---- number formats (device) -------------------------------------------------------------------------------------
__host__ __device__ inline float e4m3_to_float(uint8_t b) {
#ifdef __CUDA_ARCH__
  __nv_fp8_e4m3 x;
  x.__x = b;
  return float(x);
#else
  int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v = (e == 0) ? (m / 8.f) * (1.f / 64.f) : (1.f + m / 8.f) * float(1 << e) / 128.f;  // bias 7
  if (e == 15 && m == 7) v = __builtin_nanf("");
  return s ? -v : v;
#endif
}
__host__ __device__ inline float ue8m0_to_float(uint8_t s) {  // 2^(s-127)
#ifdef __CUDA_ARCH__
  return __int_as_float(s == 0 ? 0x00400000 : (int(s) << 23));
#else
  union { uint32_t u; float f; } c;
  c.u = s == 0 ? 0x00400000u : (uint32_t(s) << 23);
  return c.f;
#endif
}

// ---- GB10 (sm_121a) shared memory (queried 12-10: 101,376 B a block, 102,400 B an SM, 1 KiB reserved a CTA) --------
constexpr int kSmemBlock = 101376;      // a block at most (99 KiB: dynamic after the opt-in + static)
constexpr int kSmemHalf = 50176;        // a block at most with two CTAs an SM: (102,400 − 2 · 1,024) / 2
constexpr int kSmemDefault = 48 * 1024;  // dynamic shared memory without the opt-in (CUDA's default limit)

// ---- small helpers -----------------------------------------------------------------------------------------------
__host__ __device__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

// A bf16 / fp8 weight matrix resident on one rank (kernels/linear).
struct WMat {
  enum Fmt : int { BF16 = 0, MXFP8 = 1, NVFP4 = 2 } fmt = BF16;
  int n = 0, k = 0;              // logical rows (outputs) × cols (inputs) on this rank
  const void* w = nullptr;       // bf16 [n,k] | e4m3 [n,k] | packed e2m1 [n,k/2]
  const uint8_t* s = nullptr;    // MXFP8: ue8m0 [n,k/32] | NVFP4: e4m3 [n,k/16]
  float g = 1.f;                 // NVFP4 global scale (weight_scale_2)
};

}  // namespace PLUS_NS

// MODEL: model/consts.h (optional; included here, after the types above, so every engine source sees it): the model's
// part of this header in namespace PLUS_NS — config.json's numbers the kernels and the step assembly need (checked
// against the config at load), the checkpoint's weight formats (one comment line each: which tensors, which format,
// which MMA, the format-imposed rounding points — docs/model.md) and their number formats / matrix descriptors, e.g.
//   constexpr int kHidden = …, kLayers = …, kVocab = …, kVocabHalf = kVocab / 2;
//   constexpr int kBos = …, kEos = …;
//   constexpr float kEps = …;
//   inline bool is_<layer kind>(int i) { … }
//   struct <Fmt>Mat { int in, out; const uint16_t* packed; const half* scales; };  // this rank's slice of a linear
#if __has_include("model/consts.h")
#include "model/consts.h"
#endif
