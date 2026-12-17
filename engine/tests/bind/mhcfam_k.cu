// mhcfam_k.cu — the mHC library (kernels/mhc/mhc_lib.cuh) under fixed policies of each engine shape, for
// engine/tests/lib_check.py (family mhc: every schedule bit for bit against a pinned common) and test_mhc.py --fam
// (the official op in torch + every schedule == the base). No model folder is read: the policies are written here with
// the values of the engines' kernels/mhc/mhc.h (12-16). Binding: tests/bind/mhcfam.cpp; the calls: mhclib_impl.h.
//   0 e55    ERNIE 5.5's form:      H 4096, fn fp32, 1/(√(y/D) + 1e-6), norm ε 1e-6, collapse fma01, layer-0 e from R
//   1 g53    GLM-5.3's form:        H 4096, fn bf16, rsqrt(y/D + 1e-5), norm ε 1e-5, collapse mul0, layer-0 e from `in`
//   2 dsv41  DeepSeek-V4.1's form:  H 5120, fn fp32, rsqrt(y/D + 1e-20), norm ε 1e-20, collapse mul0, layer-0 e from
//            `in`, pre from the previous mixer (kPrePrev), the norm's statistic of bf16(ol) (kNormRounded) — only with
//            a library that has the shape as a policy member
// All: hc ε 1e-6, post × 2, Sinkhorn 20.
#include "kernels/mhc/mhc_lib.cuh"
#include "mhclib_impl.h"

namespace mhct {
namespace ml = PLUS_NS::mhclib;
struct E55 {
  static constexpr bool kFnF32 = true;
  static constexpr ml::Factor kFactor = ml::Factor::inv_sqrt_eps;
  static constexpr float kFactorEps = 1e-6f, kHcEps = 1e-6f, kNormEps = 1e-6f, kPostMult = 2.0f;
  static constexpr int kSinkhorn = 20;
  static constexpr ml::Col kCol = ml::Col::fma01;
  static constexpr bool kEmbedFromR = true;
};
struct G53 {
  static constexpr bool kFnF32 = false;
  static constexpr ml::Factor kFactor = ml::Factor::rsqrt_eps;
  static constexpr float kFactorEps = 1e-5f, kHcEps = 1e-6f, kNormEps = 1e-5f, kPostMult = 2.0f;
  static constexpr int kSinkhorn = 20;
  static constexpr ml::Col kCol = ml::Col::mul0;
  static constexpr bool kEmbedFromR = false;
};
struct DSV41 {
  static constexpr int kHidden = 5120;
  static constexpr bool kFnF32 = true;
  static constexpr ml::Factor kFactor = ml::Factor::rsqrt_eps;
  static constexpr float kFactorEps = 1e-20f, kHcEps = 1e-6f, kNormEps = 1e-20f, kPostMult = 2.0f;
  static constexpr int kSinkhorn = 20;
  static constexpr ml::Col kCol = ml::Col::mul0;
  static constexpr bool kEmbedFromR = false;
  static constexpr bool kPrePrev = true;
  static constexpr bool kNormRounded = true;
};
}  // namespace mhct

#ifdef PLUS_MHCLIB_SHAPES
MHCT_API(mhct::E55, mhct::G53, mhct::DSV41)
#else
MHCT_API(mhct::E55, mhct::G53)
#endif
