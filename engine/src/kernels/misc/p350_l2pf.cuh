// p350_l2pf.cuh — P350 l2pf: a paced L2 prefetch of weight ranges (included by misc.cu; contract: misc.h l2_prefetch).
// After Pico / TensorFold's measurement on GB10: bulk prefetches issued all at once are mostly dropped (~half read back
// from L2), the same bytes paced as one block's waves of 128 × 8 KiB at ~230 GB/s come back 99–100% from L2. Issued
// on a side stream while the step waits on a collective, so DRAM works in the window. It reads into L2 only and
// writes nothing: every kernel's bits are unchanged.
#pragma once

namespace PLUS_NS {
namespace {

constexpr int kPfThreads = 128;
constexpr long long kPfChunk = 8 << 10;

__device__ __forceinline__ unsigned long long pf_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// one block: after delay_ns, wave w (128 chunks, one a thread) issued at t0 + w · wave_ns; the ranges in order, each
// cut to whole 16-byte units, each starting on a chunk of its own
__global__ void __launch_bounds__(kPfThreads) k_l2pf(L2pfList a, long long delay_ns, long long wave_ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (delay_ns > 0) {
    const unsigned long long t0 = pf_now();
    while (pf_now() - t0 < (unsigned long long)delay_ns) __nanosleep(500);
  }
  long long end[kL2pfMax];
  long long total = 0;
  for (int r = 0; r < a.n; r++) {
    total += (long long)(a.bytes[r] / 16 * 16 + kPfChunk - 1) / kPfChunk;
    end[r] = total;
  }
  const unsigned long long t0 = pf_now();
  int r = 0;
  long long w = 0;
  for (long long c0 = 0; c0 < total; c0 += kPfThreads, w++) {
    if (wave_ns > 0) {
      if (threadIdx.x == 0)
        while (pf_now() - t0 < (unsigned long long)(w * wave_ns)) __nanosleep(256);
      __syncthreads();
    }
    const long long c = c0 + threadIdx.x;
    if (c >= total) continue;
    while (c >= end[r]) r++;
    const long long off = (c - (r ? end[r - 1] : 0)) * kPfChunk;
    const long long left = (long long)(a.bytes[r] / 16 * 16) - off;
    const unsigned size = unsigned(left < kPfChunk ? left : kPfChunk);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.ptr[r] + off), "r"(size) : "memory");
  }
#endif
}

}  // namespace

void l2_prefetch(const L2Range* rs, int n, size_t budget, long long delay_ns, double gbps, cudaStream_t s) {
  L2pfList a{};
  for (int i = 0; i < n && a.n < kL2pfMax && budget >= 16; i++) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(rs[i].p), q = (p + 15) & ~uintptr_t(15);
    if (!rs[i].p || rs[i].bytes <= q - p + 16) continue;
    const size_t take = std::min(rs[i].bytes - (q - p), budget) / 16 * 16;
    a.ptr[a.n] = reinterpret_cast<const char*>(q);
    a.bytes[a.n] = take;
    a.n++;
    budget -= take;
  }
  if (a.n == 0) return;
  const long long wave_ns = gbps > 0 ? (long long)(kPfThreads * double(kPfChunk) / gbps) : 0;
  k_l2pf<<<1, kPfThreads, 0, s>>>(a, delay_ns, wave_ns);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
