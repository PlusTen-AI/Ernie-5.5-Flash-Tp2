// misc.h — small glue kernels of the step assembly (model/): elementwise ops at the reference's rounding points
// (tools/ref/<model>_ref.py), row gathers and the draft / verify helper rows. Each output element is one fixed
// chain of operations on its own inputs (no reductions): deterministic and batch-invariant.
#pragma once
#include "core/common.h"

namespace PLUS_NS {

// out[i] = bf16(bf16(silu(g[i])) · u[i]), silu(x) = x / (1 + expf(−x)) in fp32 (vLLM SiluAndMul, no clamp)
void silu_mul(const bf16* g, const bf16* u, size_t n, bf16* out, cudaStream_t s);
// out[i] = bf16(a[i] + b[i]) (fp32 add, one rounding)
void add_bf16(const bf16* a, const bf16* b, size_t n, bf16* out, cudaStream_t s);
// rows m < M of x (stride ldx elements): x[m][i] = bf16(x[m][i] + bf16(g[i] · f[m][i])) — e.g. a drafter's gated fusion
void gate_add(bf16* x, long ldx, const bf16* g, const bf16* f, long ldf, int M, int n, cudaStream_t s);
// fp32 ⇄ bf16
void bf16_to_f32(const bf16* a, size_t n, float* out, cudaStream_t s);
void f32_to_bf16(const float* a, size_t n, bf16* out, cudaStream_t s);
void f32_round_bf16(float* a, size_t n, cudaStream_t s);  // a[i] = fp32(bf16(a[i])) in place
// dst row i (dst + i·dst_ld bytes) = src row rows[i] (src + rows[i]·src_ld bytes), width bytes (multiples of 4,
// 4-byte aligned); rows: device [n]
void gather_rows(const void* src, long src_ld, const int* rows, int n, void* dst, long dst_ld, int width,
                 cudaStream_t s);
// q [n][V]: row i = −inf everywhere but 0 at tok[i] (the one-hot draft distribution of a greedy draft at any
// temperature / truncation); tok: device [n]
void onehot_rows(float* q, int V, const int* tok, int n, cudaStream_t s);
// MODEL: the model's own glue kernels (e.g. its drafter's row lists) go here or in its own kernel family.

// P350 l2pf: the ranges' bytes (in order, up to budget bytes in all; each cut to whole 16-byte units from its first
// 16-byte-aligned byte) touched into L2 by one block's paced 8 KiB bulk prefetches (p350_l2pf.cuh): after delay_ns,
// at gbps GB/s (0: all at once). Writes nothing.
constexpr int kL2pfMax = 16;
struct L2Range {
  const void* p;
  size_t bytes;
};
struct L2pfList {
  const char* ptr[kL2pfMax];
  unsigned long long bytes[kL2pfMax];
  int n;
};
void l2_prefetch(const L2Range* rs, int n, size_t budget, long long delay_ns, double gbps, cudaStream_t s);

}  // namespace PLUS_NS
