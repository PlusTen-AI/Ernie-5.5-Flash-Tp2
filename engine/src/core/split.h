// split.h — the N-way rules a model needs when its attention keys are split by position over `world` ranks (header
// only, host and device; no model uses world > 2 yet — tests/test_split.cpp checks them, tests/test_comm.cu on the GPU):
//
//   PosSplit     which rank holds position p's cache row and where: blocks of `block` positions dealt round the ranks
//                (block b on rank b % world), a rank's blocks packed in order. world 2, block 256 = GLM's MLA split
//                ((t >> 8) & 1 owns, ((t >> 9) << 8) | (t & 255) the local row).
//   lse_*        merging the ranks' partial attention (o_r normalised over this rank's keys, L_r = its log2-sum-exp):
//                L = max_r L_r, w_r = ex2(L_r − L), den = ((w_0 + w_1) + w_2) + …, o = (((o_0·w_0 + o_1·w_1) + o_2·w_2)
//                + …) / den — rank order, no fused multiply-add, so every rank gets the same bits; world 2 = GLM's
//                k_merge / k_merge_v (a·w0 + b·w1 over w0 + w1). ex2 is the model's (its exp2 is part of its numerics).
//   topk_key     a selection key with one total order for indexer candidates: higher score first, then lower position
//                — the union of the ranks' candidate lists has one top k whatever order they arrive in.
//   merged_rank  a candidate's place in the merge of N lists, each sorted by topk_key descending (keys unique): its
//                index in its own list + the entries of the other lists with a larger key (binary search) — every
//                entry independently, so a kernel places all N·K entries in parallel and keeps those with rank < k.
#pragma once
#include <math.h>

#include <cstdint>

#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define SP_HD __host__ __device__ __forceinline__
#else  // a host-only test without CUDA (tests/test_split.cpp on a machine without the toolkit)
#define SP_HD inline
#endif

namespace PLUS_NS {

struct PosSplit {
  int world = 1, rank = 0, block = 1;  // block: positions in a run on one rank (a power of two is not required)
  SP_HD int owner(long long p) const { return int((p / block) % world); }
  SP_HD bool own(long long p) const { return owner(p) == rank; }
  // this rank's row of position p (p must be its own): its (p / block / world)-th block, the same offset in it
  SP_HD long long local(long long p) const { return (p / block / world) * block + p % block; }
  // the position of this rank's row r (local's inverse)
  SP_HD long long global(long long r) const { return ((r / block) * world + rank) * block + r % block; }
  // this rank's rows for positions [0, n)
  SP_HD long long rows(long long n) const {
    const long long full = n / (block * (long long)world), rest = n - full * block * world;
    const long long mine = rest - (long long)rank * block;
    return full * block + (mine <= 0 ? 0 : mine < block ? mine : block);
  }
};

// float arithmetic as written (device: round-to-nearest intrinsics, never contracted; host: build with
// -ffp-contract=off so a host reference has the same bits)
SP_HD float sp_add(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}
SP_HD float sp_sub(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}
SP_HD float sp_mul(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}
SP_HD float sp_div(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}

// the weights of N partial results (rank order) → den; den 0 (and every w 0) when no rank had a key (every L −inf)
template <int N>
SP_HD float lse_max(const float (&L)[N]) {
  float m = L[0];
#pragma unroll
  for (int r = 1; r < N; r++) m = fmaxf(m, L[r]);
  return m;
}
template <int N, class Ex2>
SP_HD float lse_weights(const float (&L)[N], float (&w)[N], Ex2 ex2) {
  const float m = lse_max(L);
  if (m == -INFINITY) {
#pragma unroll
    for (int r = 0; r < N; r++) w[r] = 0.f;
    return 0.f;
  }
#pragma unroll
  for (int r = 0; r < N; r++) w[r] = ex2(sp_sub(L[r], m));
  float den = w[0];
#pragma unroll
  for (int r = 1; r < N; r++) den = sp_add(den, w[r]);
  return den;
}
// one output element from the ranks' values a (rank order); 0 when den is 0
template <int N>
SP_HD float lse_mix(const float (&a)[N], const float (&w)[N], float den) {
  if (den == 0.f) return 0.f;
  float x = sp_mul(a[0], w[0]);
#pragma unroll
  for (int r = 1; r < N; r++) x = sp_add(x, sp_mul(a[r], w[r]));
  return sp_div(x, den);
}
// the merged log2-sum-exp (for a further merge): max + log2(den), −inf when empty. log2 is the caller's (as ex2).
template <int N, class Log2>
SP_HD float lse_total(const float (&L)[N], float den, Log2 log2) {
  return den == 0.f ? -INFINITY : sp_add(lse_max(L), log2(den));
}

// higher score first, then the lower position: key = order-preserving score bits << 32 | ~position (−0 = +0)
SP_HD uint64_t topk_key(float score, int pos) {
  union { float f; uint32_t u; } v{score == 0.f ? 0.f : score};
  const uint32_t o = (v.u & 0x80000000u) ? ~v.u : (v.u | 0x80000000u);
  return (uint64_t(o) << 32) | uint32_t(~uint32_t(pos));
}

// place of entry i of list l in the merge of N lists (list j: keys[j·ld …], cnt[j] entries, each descending, every key
// unique): i + Σ_{j ≠ l} #{keys of j > key}
SP_HD int merged_rank(const uint64_t* keys, long long ld, const int* cnt, int N, int l, int i) {
  const uint64_t k = keys[l * ld + i];
  int r = i;
  for (int j = 0; j < N; j++) {
    if (j == l) continue;
    const uint64_t* a = keys + j * ld;
    int lo = 0, hi = cnt[j];  // first index whose key is < k (the list is descending)
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (a[mid] > k) lo = mid + 1;
      else hi = mid;
    }
    r += lo;
  }
  return r;
}

}  // namespace PLUS_NS
