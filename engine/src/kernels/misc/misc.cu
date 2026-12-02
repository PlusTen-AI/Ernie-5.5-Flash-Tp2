// misc.cu — glue kernels of the step assembly (contract: misc.h).
#include <cmath>

#include "core/log.h"
#include "kernels/misc/misc.h"
#include "kernels/misc/p380_pdl.cuh"  // P380 dec_pdl

namespace PLUS_NS {
namespace {

constexpr int kT = 256;
inline int blocks(size_t n) { return int(std::min<size_t>((n + kT - 1) / kT, size_t(1) << 20)); }

__global__ void k_silu_mul(const bf16* __restrict__ g, const bf16* __restrict__ u, size_t n, bf16* __restrict__ o) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const float x = __bfloat162float(g[i]);
    const float sl = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(x, __fadd_rn(1.f, expf(-x)))));
    o[i] = __float2bfloat16_rn(__fmul_rn(sl, __bfloat162float(u[i])));
  }
}
__global__ void k_add(const bf16* __restrict__ a, const bf16* __restrict__ b, size_t n, bf16* __restrict__ o) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    o[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(a[i]), __bfloat162float(b[i])));
}
__global__ void k_gate_add(bf16* x, long ldx, const bf16* __restrict__ g, const bf16* __restrict__ f, long ldf, int n) {
  const int m = blockIdx.y;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float gf = __bfloat162float(__float2bfloat16_rn(
        __fmul_rn(__bfloat162float(g[i]), __bfloat162float(f[size_t(m) * ldf + i]))));
    bf16& d = x[size_t(m) * ldx + i];
    d = __float2bfloat16_rn(__fadd_rn(__bfloat162float(d), gf));
  }
}
__global__ void k_b2f(const bf16* __restrict__ a, size_t n, float* __restrict__ o) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    o[i] = __bfloat162float(a[i]);
}
__global__ void k_f2b(const float* __restrict__ a, size_t n, bf16* __restrict__ o) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    o[i] = __float2bfloat16_rn(a[i]);
}
__global__ void k_fround(float* a, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    a[i] = __bfloat162float(__float2bfloat16_rn(a[i]));
}
template <bool PDL = false>  // (P380)
__global__ void k_gather(const uint32_t* __restrict__ src, long sld, const int* __restrict__ rows, uint32_t* dst,
                         long dld, int w) {
  if constexpr (PDL) p380::enter();
  const int i = blockIdx.x;
  const uint32_t* s = src + size_t(rows[i]) * sld;
  uint32_t* d = dst + size_t(i) * dld;
  for (int k = threadIdx.x; k < w; k += blockDim.x) d[k] = s[k];
}
__global__ void k_onehot(float* q, int V, const int* __restrict__ tok) {
  const int i = blockIdx.y, t = tok[i];
  float* r = q + size_t(i) * V;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += gridDim.x * blockDim.x)
    r[v] = v == t ? 0.f : -INFINITY;
}
}  // namespace

void silu_mul(const bf16* g, const bf16* u, size_t n, bf16* out, cudaStream_t s) {
  if (!n) return;
  k_silu_mul<<<blocks(n), kT, 0, s>>>(g, u, n, out);
  CUDA_CHECK(cudaGetLastError());
}
void add_bf16(const bf16* a, const bf16* b, size_t n, bf16* out, cudaStream_t s) {
  if (!n) return;
  k_add<<<blocks(n), kT, 0, s>>>(a, b, n, out);
  CUDA_CHECK(cudaGetLastError());
}
void gate_add(bf16* x, long ldx, const bf16* g, const bf16* f, long ldf, int M, int n, cudaStream_t s) {
  if (M <= 0) return;
  k_gate_add<<<dim3(cdiv(n, kT), M), kT, 0, s>>>(x, ldx, g, f, ldf, n);
  CUDA_CHECK(cudaGetLastError());
}
void bf16_to_f32(const bf16* a, size_t n, float* out, cudaStream_t s) {
  if (!n) return;
  k_b2f<<<blocks(n), kT, 0, s>>>(a, n, out);
  CUDA_CHECK(cudaGetLastError());
}
void f32_to_bf16(const float* a, size_t n, bf16* out, cudaStream_t s) {
  if (!n) return;
  k_f2b<<<blocks(n), kT, 0, s>>>(a, n, out);
  CUDA_CHECK(cudaGetLastError());
}
void f32_round_bf16(float* a, size_t n, cudaStream_t s) {
  if (!n) return;
  k_fround<<<blocks(n), kT, 0, s>>>(a, n);
  CUDA_CHECK(cudaGetLastError());
}
void gather_rows(const void* src, long src_ld, const int* rows, int n, void* dst, long dst_ld, int width,
                 cudaStream_t s) {
  if (n <= 0) return;
  if (width % 4 || src_ld % 4 || dst_ld % 4) qlog::fail("misc", "gather_rows: %d / %ld / %ld B not words", width,
                                                       src_ld, dst_ld);
  if (p380::on(n))  // P380
    p380::launch(k_gather<true>, dim3(n), dim3(128), 0, s, static_cast<const uint32_t*>(src), src_ld / 4, rows,
                 static_cast<uint32_t*>(dst), dst_ld / 4, width / 4);
  else
    k_gather<<<n, 128, 0, s>>>(static_cast<const uint32_t*>(src), src_ld / 4, rows, static_cast<uint32_t*>(dst),
                               dst_ld / 4, width / 4);
  CUDA_CHECK(cudaGetLastError());
}
void onehot_rows(float* q, int V, const int* tok, int n, cudaStream_t s) {
  if (n <= 0) return;
  k_onehot<<<dim3(cdiv(V, 4 * kT), n), kT, 0, s>>>(q, V, tok);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS

#include "kernels/misc/p350_l2pf.cuh"
