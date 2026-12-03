// Binding for tools/tune.py (P900): the linear library (kernels/linear) from host bytes, a call as a model makes it —
// one Lin, a P114 pair (two, fp32 out), P671 / P670 parts (more, bf16 out) — with a family's pick forced
// (core/tune.h g_force), and ms per call (CUDA events around back-to-back calls rotating over weight copies). The format
// GEMM library is tune.py's through tests/bind/gemmlib.cpp.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "core/tune.h"
#include "kernels/linear/linear.h"

namespace {
using namespace PLUS_NS;
std::vector<Lin> g_lin;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// w uint8 [n, row bytes] (cpu: bf16 or e4m3), s uint8 [n, k/32] (MXFP8) or empty; split 0: the shape's
int make(int fmt, torch::Tensor w, torch::Tensor s, int k, int split, int pack12) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kUInt8 && w.dim() == 2);
  w = w.contiguous(), s = s.contiguous();
  g_lin.push_back(lin_make(fmt, int(w.size(0)), k, w.data_ptr<uint8_t>(), s.numel() ? s.data_ptr<uint8_t>() : nullptr,
                           split, pack12));
  return int(g_lin.size()) - 1;
}
// w bf16 [n, k] (cpu) → its NVFP4 copy (lin_make_nvfp4: draft weights, decode kernel only)
int make_nvfp4(torch::Tensor w) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kBFloat16 && w.dim() == 2);
  w = w.contiguous();
  g_lin.push_back(lin_make_nvfp4(int(w.size(0)), int(w.size(1)), reinterpret_cast<const bf16*>(w.data_ptr())));
  return int(g_lin.size()) - 1;
}
std::vector<int64_t> info(int h) {
  const Lin& L = g_lin.at(h);
  return {L.n, L.k, L.split, L.npad, L.w ? 1 : 0, L.pk ? 1 : 0};
}
void force(int fam, int v) { tune::g_force[fam] = v; }

void call(const std::vector<int64_t>& hs, const bf16* x, const std::vector<void*>& ys, int M, bool f32, cudaStream_t s) {
  const int n = int(hs.size());
  if (n == 1) {
    if (f32) lin_forward_f32(g_lin.at(hs[0]), x, static_cast<float*>(ys[0]), M, s);
    else lin_forward(g_lin.at(hs[0]), x, static_cast<bf16*>(ys[0]), M, s);
    return;
  }
#if __has_include("kernels/linear/p114_lin_pair.cuh")  // a linear with P114 / P671 (a tree whose linear.h has them)
  TORCH_CHECK(n <= 4);
  if (f32 && n == 2) {
    lin_forward_f32_pair(g_lin.at(hs[0]), g_lin.at(hs[1]), x, static_cast<float*>(ys[0]), static_cast<float*>(ys[1]), M, s);
    return;
  }
  TORCH_CHECK(!f32, "parts: bf16 outputs");
  const Lin* Ls[4];
  const bf16* xs[4];
  bf16* yb[4];
  for (int i = 0; i < n; i++) Ls[i] = &g_lin.at(hs[i]), xs[i] = x, yb[i] = static_cast<bf16*>(ys[i]);
  lin_forward_parts(Ls, xs, yb, n, M, s);
#else
  TORCH_CHECK(false, "this linear has one-Lin calls only");
#endif
}
std::vector<torch::Tensor> outs(const std::vector<int64_t>& hs, const torch::Tensor& x, int M, bool f32) {
  std::vector<torch::Tensor> y;
  for (auto h : hs) y.push_back(torch::empty({M, g_lin.at(h).n}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16)));
  return y;
}
std::vector<void*> ptrs(std::vector<torch::Tensor>& y) {
  std::vector<void*> p;
  for (auto& t : y) p.push_back(t.data_ptr());
  return p;
}

// x bf16 [≥ M, k] (cuda); every output byte 0xFF before the call
std::vector<torch::Tensor> run(std::vector<int64_t> hs, torch::Tensor x, int M, bool f32) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = outs(hs, x, M, f32);
  for (auto& t : y) C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  call(hs, reinterpret_cast<const bf16*>(x.data_ptr()), ptrs(y), M, f32, cur());
  return y;
}

// the INT8 copy at any M (lin_forward_q8 / _f32; a tree whose linear has it)
torch::Tensor run_q8(int64_t h, torch::Tensor x, int M, bool f32) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  auto y = outs({h}, x, M, f32)[0];
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
#if __has_include("kernels/linear/int8_copy.cuh")
  if (f32) lin_forward_q8_f32(g_lin.at(h), xp, y.data_ptr<float>(), M, cur());
  else lin_forward_q8(g_lin.at(h), xp, static_cast<bf16*>(y.data_ptr()), M, cur());
#else
  TORCH_CHECK(false, "this linear has no INT8 copy");
#endif
  return y;
}

// tests: the INT8 copy's prefill tile forced (lin_q8_tile: -1 = automatic; a tree whose linear has it)
void q8_tile(int t) {
#if __has_include("kernels/linear/int8_prefill.cuh")
  lin_q8_tile(t);
#else
  (void)t;
  TORCH_CHECK(false, "this linear has no INT8 prefill tiles");
#endif
}

// ms per call: `iters` back-to-back calls between two events, call i on weight copy group i % groups (cold weights
// when the groups exceed L2)
double bench(std::vector<std::vector<int64_t>> groups, torch::Tensor x, int M, bool f32, int iters) {
  auto st = cur();
  auto y = outs(groups.at(0), x, M, f32);
  const auto yp = ptrs(y);
  const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
  const int ng = int(groups.size());
  for (int i = 0; i < std::max(ng, 3); i++) call(groups[i % ng], xp, yp, M, f32, st);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) call(groups[(i + 1) % ng], xp, yp, M, f32, st);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("make_nvfp4", &make_nvfp4);
  m.def("info", &info);
  m.def("force", &force);
  m.def("run", &run);
  m.def("run_q8", &run_q8);
  m.def("q8_tile", &q8_tile);
  m.def("bench", &bench);
}
