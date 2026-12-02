// mhc.cu — mHC pre / post / head (contract and the exact arithmetic: mhc.h). Pre, post + pre and the layer-0 pre are
// the common library's schedules (kernels/mhc/mhc_lib.cuh) under ERNIE's policy, chosen here by M and the patch
// switches (P2400 mhc_dec, P2401 mhc_big, P2402 mhc_fuse, P2403 mhc_prefill, P2404 mhc_rows_pdl, P2405 mhc_verify, P2406
// mhc_verify64 — every one the base's bits); the last post alone (k_post) and hc_head (k_head) are this engine's.
#include "kernels/mhc/mhc.h"

#include <cmath>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "kernels/gemm/gemm_act.cuh"
#include "kernels/mhc/mhc_lib.cuh"
#include "model/patches.h"

namespace e55 {

namespace {
namespace lib = mhclib;
using P = MhcPolicy;
constexpr int kMaxRows = 8192;  // rows a call (the engine's row limit, kernels/linear kMaxRows): the workspace
constexpr int kVerifyM = 32, kVerify64M = 64, kDecM = 16, kFuseM = 256;  // P2405 / P2406 / P2400 limits, P2402 / P2403 from

std::vector<float> f32(const Weights& W, const std::string& n) {
  auto b = W.slice(n);
  std::vector<float> v(b.size() / 4);
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
float* upload(const std::vector<float>& v) {
  float* d;
  CUDA_CHECK(cudaMalloc(&d, v.size() * 4));
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  return d;
}
}  // namespace

MhcW mhc_upload(const Weights& W, const std::string& prefix, const std::string& norm) {
  lib::reserve<P>(kMaxRows);
  auto fn = f32(W, prefix + "mapping_proj.weight");  // stored [16384, 24] (in = j·4096 + h, out)
  if (fn.size() != size_t(kHcDim) * kHcMix) qlog::fail("mhc", "%smapping_proj shape", prefix.c_str());
  const float scale[3] = {f32(W, prefix + "alpha_pre")[0], f32(W, prefix + "alpha_post")[0], f32(W, prefix + "alpha_res")[0]};
  const auto base = f32(W, prefix + "bias");
  const auto nw = W.slice(norm);
  if (base.size() < size_t(kHcMix) || nw.size() < size_t(kHidden) * 2) qlog::fail("mhc", "%sbias / norm shape", prefix.c_str());
  const bool broadcast = prefix.rfind("model.layers.0.self_attention", 0) == 0;  // layer 0's first pre: Σ_j fn
  const auto x = lib::upload<P>([&](int n, int q) { return fn[size_t(q) * kHcMix + n]; }, base.data(), scale,
                                reinterpret_cast<const uint16_t*>(nw.data()), broadcast);
  return MhcW{static_cast<float*>(x.fnq), x.fnb, x.sb, x.nw};
}

void mhc_free(MhcW& m) {
  cudaFree(m.fnq), cudaFree(m.fnb), cudaFree(m.sb), cudaFree(m.normw);
  m = MhcW{};
}

HcHead hc_head_upload(const Weights& W, const std::string& prefix) {
  HcHead h;
  auto fn = f32(W, prefix + "hc_head_fn");  // [16384, 4]
  std::vector<float> t(size_t(4) * kHcDim);
  for (int o = 0; o < 4; o++)
    for (int i = 0; i < kHcDim; i++) t[(size_t)o * kHcDim + i] = fn[(size_t)i * 4 + o];
  h.fn = upload(t);
  std::vector<float> sb(5);
  auto base = f32(W, prefix + "hc_head_base");
  std::memcpy(sb.data(), base.data(), 16);
  sb[4] = f32(W, prefix + "hc_head_scale")[0];
  h.sb = upload(sb);
  return h;
}

namespace {
__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.0f, 1.0f + expf(-x)); }

template <int NT>
__device__ float block_sum(float v, float* red) {
  v = gk::warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  if (w == 0) {
    v = l < NT / 32 ? red[l] : 0.f;
    v = gk::warp_sum(v);
    if (l == 0) red[0] = v;
  }
  __syncthreads();
  return red[0];
}

// last post alone: one block of 256 threads per row; thread: 16 dims of every stream (reads before writes: Ro may be R)
__global__ void __launch_bounds__(256) k_post(const bf16* __restrict__ out, const bf16* R, const float* __restrict__ post,
                                              const float* __restrict__ comb, bf16* Ro) {
  const int row = blockIdx.x, tid = threadIdx.x;
  float c[16], p[4];
#pragma unroll
  for (int i = 0; i < 16; i++) c[i] = comb[(size_t)row * 16 + i];
#pragma unroll
  for (int i = 0; i < 4; i++) p[i] = post[(size_t)row * 4 + i];
#pragma unroll
  for (int c8 = 0; c8 < 2; c8++) {
    const int h0 = tid * 16 + c8 * 8;
    float xi[4][8], o[8];
#pragma unroll
    for (int j = 0; j < 4; j++) lib::unpack8(*reinterpret_cast<const uint4*>(R + (size_t)row * kHcDim + j * kHidden + h0), xi[j]);
    lib::unpack8(*reinterpret_cast<const uint4*>(out + (size_t)row * kHidden + h0), o);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t wv[4];
#pragma unroll
      for (int k = 0; k < 8; k += 2)
        wv[k / 2] = gk::pack_bf16x2(lib::post1(c, p, j, xi[0][k], xi[1][k], xi[2][k], xi[3][k], o[k]),
                                lib::post1(c, p, j, xi[0][k + 1], xi[1][k + 1], xi[2][k + 1], xi[3][k + 1], o[k + 1]));
      *reinterpret_cast<uint4*>(Ro + (size_t)row * kHcDim + j * kHidden + h0) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
    }
  }
}

__global__ void __launch_bounds__(256) k_head(const float* __restrict__ fn, const float* __restrict__ sb,
                                              const bf16* __restrict__ R, const int* __restrict__ rows, bf16* out) {
  const int row = rows[blockIdx.x], tid = threadIdx.x;
  __shared__ float red[8], pre_s[4];
  const bf16* r = R + (size_t)row * kHcDim;
  float ss = 0.f, mx[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = tid; i < kHcDim; i += 256) {
    const float v = __bfloat162float(r[i]);
    ss += v * v;
#pragma unroll
    for (int o = 0; o < 4; o++) mx[o] += v * fn[(size_t)o * kHcDim + i];
  }
  ss = block_sum<256>(ss, red);
  for (int o = 0; o < 4; o++) {
    const float v = block_sum<256>(mx[o], red);
    if (tid == 0) pre_s[o] = v;
    __syncthreads();
  }
  if (tid == 0) {
    const float f = rsqrtf(__fdiv_rn(ss, float(kHcDim)) + kEps);
    for (int o = 0; o < 4; o++) pre_s[o] = sigm(pre_s[o] * f * sb[4] + sb[o]) + kEps;
  }
  __syncthreads();
  for (int h = tid; h < kHidden; h += 256) {
    float v = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) v += pre_s[j] * __bfloat162float(r[j * kHidden + h]);
    out[(size_t)blockIdx.x * kHidden + h] = __float2bfloat16_rn(v);
  }
}

// MODE 0: pre on R · 1: post + pre (R ← R') · 2: layer 0's broadcast pre (e = R's stream 0)
template <int MODE>
void run(const MhcW& m, bf16* R, const bf16* out, int M, float* post, float* comb, bf16* inp, cudaStream_t s) {
  if (M <= 0) return;
  const void* w = MODE == 2 ? static_cast<const void*>(m.fnb) : static_cast<const void*>(m.fnq);
  if (!w) qlog::fail("mhc", "broadcast pre on a mixer without fn_b (only layer 0's attention mixer has one)");
  const lib::Args a = lib::make_args(w, m.sb, m.normw, out, R, 0, M, post, comb, inp);
  if (M <= kVerifyM && patch::on(patch::mhc_verify)) return lib::chunk_rows<P, MODE>(a, lib::kDecRB, true, s);  // P2405
  if (M <= kVerify64M && patch::on(patch::mhc_verify) && patch::on(patch::mhc_verify64))
    return lib::chunk_rows<P, MODE>(a, lib::kDecRB, true, s);  // P2406
  if (M <= kDecM && patch::on(patch::mhc_dec))
    return lib::chunk_rows<P, MODE>(a, lib::kPfRB, patch::on(patch::mhc_rows_pdl), s);  // P2400 (P2404)
  if constexpr (MODE == 1)
    if (M >= kFuseM && patch::on(patch::mhc_prefill)) return lib::pf<P, MODE>(a, 2, s);  // P2403
  if (M >= kFuseM && patch::on(patch::mhc_fuse)) {  // P2402 (the layer-0 pre: pf2, 4 row blocks a CTA)
    if constexpr (MODE == 2) return lib::pf2<P, MODE>(a, 4, false, s);
    else return lib::pf<P, MODE>(a, 1, s);
  }
  if (M > kDecM && patch::on(patch::mhc_big)) return lib::chunk_rows<P, MODE>(a, lib::kPfRB, false, s);  // P2401
  lib::base<P, MODE>(a, s);
}
}  // namespace

void mhc_pre(const MhcW& m, const bf16* R, int M, float* mix, float* post, float* comb, bf16* inp, cudaStream_t s) {
  (void)mix;
  run<0>(m, const_cast<bf16*>(R), nullptr, M, post, comb, inp, s);
}

void mhc_post_pre(const MhcW& m, const bf16* out, bf16* R, int M, float* mix, float* post, float* comb, bf16* inp,
                  cudaStream_t s) {
  (void)mix;
  run<1>(m, R, out, M, post, comb, inp, s);
}

void mhc_pre_embed(const MhcW& m, const bf16* R, int M, float* mix, float* post, float* comb, bf16* inp, cudaStream_t s) {
  (void)mix;
  run<2>(m, const_cast<bf16*>(R), nullptr, M, post, comb, inp, s);
}

void mhc_post(const bf16* out, const bf16* R, const float* post, const float* comb, int M, bf16* Rout, cudaStream_t s) {
  if (M <= 0) return;
  k_post<<<M, 256, 0, s>>>(out, R, post, comb, Rout);
  CUDA_CHECK(cudaGetLastError());
}

void mhc_p164_rows(int r) { mhclib::g_rows_force = r; }

void hc_head(const HcHead& h, const bf16* R, const int* rows, int n, bf16* out, cudaStream_t s) {
  if (n <= 0) return;
  k_head<<<n, 256, 0, s>>>(h.fn, h.sb, R, rows, out);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace e55
