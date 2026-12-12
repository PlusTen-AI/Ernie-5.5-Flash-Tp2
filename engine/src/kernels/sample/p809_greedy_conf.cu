// p809_greedy_conf.cu — P809 spec_greedy (core/spec.h SpecRule): a greedy draft's confidence (contract: sample.h
// greedy_conf_rows). Per greedy row r (temp[r] not > 0) of logits [R, V], with t = token[r] (sample_rows' argmax):
//   w_v = ⌊fl(exp(x_v − x_t)) · 2^32⌋  (x_v ≤ x_t; a term that is not ≤ 0 — a NaN — weighs 0),  W = Σ_v w_v  (uint64)
//   prob[r] = fl(2^32 / max(W, 2^32))  — softmax(x)[t] at temperature 1, in (0, 1]
// The sum is an integer sum, so the value does not depend on how the threads split the row: every rank gets the same
// float from the same gathered row (the drafter's stopping rule must end at the same draft on every rank). Nothing
// here changes a token: the value is the rule's input only. One CTA of 1024 threads a row (the row is in L2 —
// sample_rows has just read it); rows with temp[r] > 0 leave at once, their prob untouched.
#include <cstdint>

#include "core/log.h"
#include "kernels/sample/sample.h"

namespace PLUS_NS {

namespace {

using u64 = unsigned long long;
constexpr int kConfT = 1024;

__device__ __forceinline__ u64 conf_w(float d) { return d <= 0.f ? u64(expf(d) * 4294967296.f) : 0ull; }

__global__ void __launch_bounds__(kConfT) k_greedy_conf(const float* logits, int V, const float* temp, const int* token,
                                                        float* prob) {
  const int r = blockIdx.x;
  if (temp[r] > 0.f) return;
  const int t = token[r];
  const float4* x = reinterpret_cast<const float4*>(logits + size_t(r) * V);
  const float m = t >= 0 && t < V ? __ldg(logits + size_t(r) * V + t) : 0.f;
  u64 w = 0;
  for (int i = threadIdx.x; i < V / 4; i += kConfT) {
    const float4 v = __ldg(x + i);
    w += conf_w(v.x - m) + conf_w(v.y - m) + conf_w(v.z - m) + conf_w(v.w - m);
  }
  for (int o = 16; o; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
  __shared__ u64 sw[kConfT / 32];
  if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = w;
  __syncthreads();
  if (threadIdx.x == 0) {
    u64 W = 0;
    for (int i = 0; i < kConfT / 32; i++) W += sw[i];
    const u64 one = 1ull << 32;
    prob[r] = float(double(one) / double(W > one ? W : one));
  }
}

}  // namespace

void greedy_conf_rows(const float* logits, int R, int V, const float* temp, const int* token, float* prob,
                      cudaStream_t s) {
  if (R <= 0) return;
  if (V <= 0 || V % 4 || reinterpret_cast<uintptr_t>(logits) % 16)
    qlog::fail("sample", "greedy_conf_rows: V %d (multiple of 4), rows 16-B aligned", V);
  k_greedy_conf<<<R, kConfT, 0, s>>>(logits, V, temp, token, prob);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
