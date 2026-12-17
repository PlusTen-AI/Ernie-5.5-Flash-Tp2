// gumbel.cuh — P811 spec_gumbel's noise and draw rule (sample.h "Gumbel draws"; core/spec.h Spec::gumbel), as inline
// functions of the device code (sample.cu's p811_gumbel.cuh, a drafter's own kernels) and of host references (compile
// with -ffp-contract=off: every product / sum rounded where written).
//
// The draw of a logits row x at temperature T > 0 (the official DeepSeek-V4.1 sample(): probs / Exp(1) noise, argmax —
// the Gumbel-max form, here with a noise that is a function of the request's seed, the drawn token's position and the
// token id only):
//   U_v  = philox(seed, ctr, v, kTag)                       64 bits (Philox4x32-10 as sample.cu: key (lo, hi seed),
//                                                           counter (lo, hi ctr, v, tag 2))
//   d_v  = fl((U_v << 1) | 1) · 2^-65                       ∈ [2^-65, 1/2]: the low 63 bits as an odd 64-bit integer
//                                                           rounded to fp32 (round to nearest), × 2^-65 exact
//   E_v  = U_v ≥ 2^63 ? −log1p(−d_v) : −ln d_v              fp32, the libm / CUDA accurate functions (u = 1 − d_v or d_v:
//                                                           E ~ Exp(1) with fp32's relative step 2^-24 at both ends)
//   g_v  = −log2(E_v)                                       fp32 (a standard Gumbel noise in log2 units)
// Why d in floating point: a token of probability ratio r to the row's best wins only with E_v ≲ r. A fixed-point u
// (23 bits: E ≥ 2^-24 in steps of 2^-23) never draws tokens with r ≲ 2^-24 and draws those up to r ~ 2^-20 at the wrong
// rate — the rest mass of a row was drawn 35 % short (test_sample.py p811 dist T 1.0: chi-square p 1e-42). With d's
// 24 significant bits E reaches 2^-65 (r ≥ 2^-65 drawn at its rate; below, a mass ≤ V·2^-65).
//   c    = fl(log2(e) / T)                                  sample.h's temp_scale, IEEE division
//   s_v  = fl(fl(x_v · c) + g_v)                            the score (no row maximum: a vocabulary part scores alone)
//   token = argmax over the kept tokens of s_v, equal s → the lower id
// P(token = v) = softmax(x / T)_v over the kept set, to within the fp32 rounding of s (a relative 2^-23 of a score:
// ≤ ~|x·c|·2^-23 nats of a token's log-probability). Greedy (T ≤ 0 or NaN) and degenerate rows (the row maximum +inf or
// NaN, or every logit −inf — sample.h's W = 0) take sample_rows' argmax (the first maximum, NaN counted as the maximum).
// The noise of a (seed, position, id) never depends on the row, the batch, the rows around it or the vocabulary split.
// Why: a drafter that draws its token for position p with the same noise (its own logits, the same seed / ctr) draws
// the target's token whenever the two rows agree enough (a Gumbel coupling: P(same) ≥ Σ_v min(p_v, q_v) / (2 − Σ min)
// — near Σ min for close rows), so a round accepts "the target's draw equals the draft" — every emitted token is the
// target's own draw at its position: plain decoding's tokens, at any temperature, whatever the drafts or their count.
// Host and device logf / log1pf / log2f may differ in the last ulps: a host reference agrees with the device's token
// except where two scores are within a few ulps (tests count those).
#pragma once
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define PLUS_GB_HD __host__ __device__ __forceinline__
#else
#define PLUS_GB_HD inline
#endif

namespace PLUS_NS {
namespace gumbel {

constexpr uint32_t kTag = 2;  // the Philox tag of the noise (sample_rows 0, spec_accept 1)

PLUS_GB_HD uint32_t mulhi(uint32_t a, uint32_t b) { return uint32_t((uint64_t(a) * uint64_t(b)) >> 32); }

// Philox4x32-10 (sample.cu's philox, written for host and device): out0 | out1 << 32
PLUS_GB_HD uint64_t philox(uint64_t seed, uint64_t ctr, uint32_t j, uint32_t tag) {
  uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
  uint32_t c0 = uint32_t(ctr), c1 = uint32_t(ctr >> 32), c2 = j, c3 = tag;
  for (int r = 0; r < 10; r++) {
    const uint32_t h0 = mulhi(0xD2511F53u, c0), l0 = 0xD2511F53u * c0;
    const uint32_t h1 = mulhi(0xCD9E8D57u, c2), l1 = 0xCD9E8D57u * c2;
    c0 = h1 ^ c1 ^ k0, c1 = l1, c2 = h0 ^ c3 ^ k1, c3 = l0;
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return uint64_t(c1) << 32 | c0;
}

// d = fl((U << 1) | 1) · 2^-65 ∈ [2^-65, 1/2] (the conversion rounds to nearest on host and device)
PLUS_GB_HD float half_uniform(uint64_t U) {
#if defined(__CUDA_ARCH__)
  return __ull2float_rn((U << 1) | 1ull) * 0x1p-65f;
#else
  return float((U << 1) | 1ull) * 0x1p-65f;
#endif
}

// g_v = −log2(E_v), E_v = −log1p(−d) (top bit set) or −ln d
PLUS_GB_HD float noise(uint64_t seed, uint64_t ctr, int v) {
  const uint64_t U = philox(seed, ctr, uint32_t(v), kTag);
  const float d = half_uniform(U);
  const float e = (U >> 63) ? -log1pf(-d) : -logf(d);
  return -log2f(e);
}

// c = fl(log2(e) / T) (T > 0)
PLUS_GB_HD float scale(float t) { return 1.44269504088896341f / t; }

PLUS_GB_HD float score(float x, float c, float g) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(__fmul_rn(x, c), g);
#else
  volatile float p = x * c;  // (no contraction on the host either)
  return p + g;
#endif
}

// the argmax order (sample_rows' greedy rule, torch.argmax): a above b — NaN counts as the maximum, equal → lower id
PLUS_GB_HD bool above(float a, int ia, float b, int ib) {
  const bool na = a != a, nb = b != b;
  if (na || nb) return na && (!nb || ia < ib);
  return a > b || (a == b && ia < ib);
}

}  // namespace gumbel

// One row's (or a vocabulary part's) candidates for the draw: the best score among the kept tokens (gs, gid; gid −1:
// none kept) and the argmax (ax, aid) — the draw is gid unless the row is greedy or degenerate (ax not finite: then aid).
// 16 bytes (a row gather piece).
struct GumbelRec {
  float gs;
  int gid;
  float ax;
  int aid;
};

}  // namespace PLUS_NS
