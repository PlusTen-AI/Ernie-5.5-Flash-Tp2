// math.cuh — the number rules the latent-attention engines differ in, as policies (kernels/latent):
//   exp        ExpE: expf (ERNIE, HY4: natural-base scores, scale 1/√d)  ·  Exp2: ex2.approx.ftz (GLM: base-2 scores,
//              the scale carries log2 e)                                    — a skeleton's template argument (Pol::Exp)
//   fold       the left fold of chunk partials (HY4, GLM): m = max(mA, mB); a = e^(mA − m), b = e^(mB − m);
//              l = lA·a + lB·b; o = oA·a + oB·b; an empty side (m = −inf) passes the other through. Explicit _rn: no
//              contraction, so every kernel (and both fold orders) gives the same bits.
//   final      with the per-head sink (ERNIE, HY4): M = max(m, sink); o = (o·e^(m − M)) / (l·e^(m − M) + e^(sink − M));
//              no keys: 0. GLM has no sink: o / l (its own hooks).
//   div_rn     a / b correctly rounded without __fdiv_rn's slow-path CALL (GLM's setmaxnreg kernels).
// The flat chunk merge (ERNIE: max over all chunks, then the weighted sums in chunk order) is flat.cuh's; the rank
// merges of normalized partials (o / l with a log2-sum-exp: GLM) are core/split.h's lse_weights / lse_mix.
#pragma once
#include <math.h>

#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace latent {

// 2^x (ex2.approx.ftz): 2^−inf = +0
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

// (operator(): the functor core/split.h's lse_weights takes; a host build — split.h's host-side tests — gets the C
// library's function, not these bits)
struct ExpE {  // natural exp (libdevice expf)
  __device__ __forceinline__ static float ex(float x) { return expf(x); }
  __host__ __device__ __forceinline__ float operator()(float x) const { return expf(x); }
};
struct Exp2 {  // base 2 (ex2.approx.ftz)
  __device__ __forceinline__ static float ex(float x) { return ex2(x); }
  __host__ __device__ __forceinline__ float operator()(float x) const {
#ifdef __CUDA_ARCH__
    return ex2(x);
#else
    return exp2f(x);
#endif
  }
};

// fold of state A (mA, lA) with partial B (mB, lB): mode 0 o = oA·fa + oB·fb, 1 o = oB (A empty), 2 o = oA (B empty)
struct Fold {
  float fa, fb;
  int mode;
};
template <class E>
__device__ __forceinline__ Fold fold_ml(float& mA, float& lA, float mB, float lB) {
  if (mB == -INFINITY) return {0.f, 0.f, 2};
  if (mA == -INFINITY) {
    mA = mB, lA = lB;
    return {0.f, 1.f, 1};
  }
  const float m = fmaxf(mA, mB);
  const float a = E::ex(__fsub_rn(mA, m)), b = E::ex(__fsub_rn(mB, m));
  lA = __fadd_rn(__fmul_rn(lA, a), __fmul_rn(lB, b));
  mA = m;
  return {a, b, 0};
}
__device__ __forceinline__ float fold_o(float oA, float oB, Fold f) {
  return f.mode == 0 ? __fadd_rn(__fmul_rn(oA, f.fa), __fmul_rn(oB, f.fb)) : f.mode == 1 ? oB : oA;
}

// final with the sink: o_out = (o · a) / den; a = −1 marks "no keys" (output 0)
template <class E>
__device__ __forceinline__ void final_ml(float m, float l, float sink, float& a, float& den) {
  if (m == -INFINITY) {
    a = -1.f, den = 1.f;
    return;
  }
  const float M = fmaxf(m, sink);
  a = E::ex(__fsub_rn(m, M));
  den = __fadd_rn(__fmul_rn(l, a), E::ex(__fsub_rn(sink, M)));
}
__device__ __forceinline__ float final_o(float o, float a, float den) {
  return a < 0.f ? 0.f : __fdiv_rn(__fmul_rn(o, a), den);
}

// a / b correctly rounded without __fdiv_rn's slow-path subroutine (a CALL makes ptxas ignore setmaxnreg): the FFMA
// sequence of its fast path (rcp, one reciprocal refinement, two quotient corrections), whose result is IEEE RN for
// the operands it is taken with — the callers' b is normal in [2^-100, 2^100] and a finite; |a| < 2^-100 (o of a
// cancelling head, or 0) is scaled by 2^100 first (exact; the result scaled back exactly unless it is subnormal)
__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(b));
  r = __fmaf_rn(__fmaf_rn(-b, r, 1.f), r, r);
  const bool tiny = fabsf(a) < 0x1p-100f;
  const float x = tiny ? __fmul_rn(a, 0x1p100f) : a;
  float q = __fmaf_rn(x, r, 0.f);
  q = __fmaf_rn(r, __fmaf_rn(-b, q, x), q);
  q = __fmaf_rn(r, __fmaf_rn(-b, q, x), q);
  return tiny ? __fmul_rn(q, 0x1p-100f) : q;
}

}  // namespace latent
}  // namespace PLUS_NS
