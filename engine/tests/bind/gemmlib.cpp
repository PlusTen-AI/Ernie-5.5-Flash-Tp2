// Test binding for the format GEMM library (src/kernels/gemm, gemm.h; built by tests/bind/gemmlib_inst.cu): make from
// host bytes, the activation quantization, a call (dec / prefill kind, ≤ 3 weights on one activation, any epilogue),
// the path a call takes, the model switches, a P900 pick forced (tools/tune.py), and ms per call (CUDA events around
// back-to-back calls; cold: rotating over weight copies that exceed L2 several times).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "core/tune.h"
#include "kernels/gemm/gemm.h"

namespace PLUS_NS {
extern GemmModel g_test_model;
}

namespace {
using namespace PLUS_NS;
std::vector<GemmLin> g_lin;
GemmWs g_ws;

GemmWs& ws() {
  if (!g_ws.q) g_ws = gemm_ws_alloc(8192, 16384, 8192, size_t(256) << 20);  // (e8b split partials)
  return g_ws;
}
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// w uint8 [n, k] (cpu, e4m3 bytes); s: mxfp8_a8 one uint8 [n, k/32], fp8b / e8b one fp32 [cdiv(part,128), k/128] a part
int make(int fmt, torch::Tensor w, std::vector<torch::Tensor> s, std::vector<int64_t> parts, int glu, int split) {
  TORCH_CHECK(w.device().is_cpu() && w.dtype() == torch::kUInt8 && w.dim() == 2);
  w = w.contiguous();
  std::vector<const void*> sp;
  for (auto& t : s) {
    TORCH_CHECK(t.device().is_cpu());
    t = t.contiguous();
    sp.push_back(t.data_ptr());
  }
  std::vector<int> pp(parts.begin(), parts.end());
  g_lin.push_back(gemm_make(fmt, int(w.size(0)), int(w.size(1)), w.data_ptr<uint8_t>(), sp, pp, glu, split));
  return int(g_lin.size()) - 1;
}
void release(int h) { gemm_free(g_lin.at(h)); }
std::vector<int64_t> info(int h) {
  const auto& L = g_lin.at(h);
  return {L.fmt, L.n, L.k, L.npad, L.split, L.glu};
}
std::string path(int kind, int h, int M, int epi) { return gemm_path(kind, g_lin.at(h), M, epi); }
void set_model(double glu_limit, bool gluq_dec, bool pf_mx2, bool pf_fb, bool pf_fb2) {
  GemmModel& m = g_test_model;
  m.glu_limit = float(glu_limit), m.gluq_dec = gluq_dec, m.pf_mx2 = pf_mx2, m.pf_fb = pf_fb, m.pf_fb2 = pf_fb2;
}

// (q uint8 [M, k], qs: fp8b fp32 [M, k/128], mxfp8_a8 uint8 [M, k/32], e8b uint8 [M, k/128])
std::vector<torch::Tensor> act_quant(torch::Tensor x, int fmt) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
  x = x.contiguous();
  const int M = int(x.size(0)), k = int(x.size(1));
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8));
  auto qs = fmt == kGemmFp8b     ? torch::empty({M, k / 128}, x.options().dtype(torch::kFloat32))
            : fmt == kGemmFp8e8 ? torch::empty({M, k / 128}, x.options().dtype(torch::kUInt8))
                                : torch::empty({M, k / 32}, x.options().dtype(torch::kUInt8));
  gemm_act_quant(fmt, reinterpret_cast<const bf16*>(x.data_ptr()), k, M, k, q.data_ptr<uint8_t>(), k, qs.data_ptr(),
                 cur());
  return {q, qs};
}

struct Call {
  std::vector<GemmOut> outs;
  std::vector<torch::Tensor> keep;  // outputs: y per weight; kEpiGluQ: q, qs
  GemmAct a;
};
// outputs per weight: kEpiF32 fp32 [M, n]; kEpiBf16 / kEpiAdd bf16 [M, n]; kEpiGlu bf16 [M, n/2]; kEpiGluQ q, qs (as
// act_quant's); q / qs given: the activation already quantized (rows q.size(1) bytes apart)
Call build(const std::vector<int64_t>& hs, const std::vector<int64_t>& epis, torch::Tensor x,
           c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs, c10::optional<torch::Tensor> e, int M,
           const std::vector<GemmLin>* lins = nullptr) {
  Call c;
  auto opt = x.options();
  for (size_t i = 0; i < hs.size(); i++) {
    const GemmLin& L = lins ? (*lins)[i] : g_lin.at(hs[i]);
    GemmOut o;
    o.L = &L, o.epi = int(epis[i]);
    if (o.epi == kEpiGluQ) {
      const int d = L.n / 2;
      auto tq = torch::empty({M, d}, opt.dtype(torch::kUInt8));
      auto ts = L.fmt == kGemmFp8b ? torch::empty({M, d / 128}, opt.dtype(torch::kFloat32))
                                   : torch::empty({M, d / 32}, opt.dtype(torch::kUInt8));
      o.q = tq.data_ptr<uint8_t>(), o.qs = ts.data_ptr(), o.ldq = d;
      c.keep.push_back(tq), c.keep.push_back(ts);
    } else {
      const int64_t w = o.epi == kEpiGlu ? L.n / 2 : L.n;
      auto ty = torch::empty({M, w}, opt.dtype(o.epi == kEpiF32 ? torch::kFloat32 : torch::kBFloat16));
      o.y = ty.data_ptr(), o.ldy = int(w);
      c.keep.push_back(ty);
      if (o.epi == kEpiAdd) {
        TORCH_CHECK(e.has_value());
        o.e = reinterpret_cast<const bf16*>(e->data_ptr()), o.lde = int(e->size(1));
      }
    }
    c.outs.push_back(o);
  }
  c.a.x = reinterpret_cast<const bf16*>(x.data_ptr()), c.a.ldx = int(x.size(1));
  if (q.has_value()) c.a.q = q->data_ptr<uint8_t>(), c.a.qs = qs->data_ptr(), c.a.ldq = int(q->size(1));
  return c;
}

// every output byte 0xFF before the call (a row or tile the call misses shows)
std::vector<torch::Tensor> run(int kind, std::vector<int64_t> hs, std::vector<int64_t> epis, torch::Tensor x, int M,
                               c10::optional<torch::Tensor> q, c10::optional<torch::Tensor> qs,
                               c10::optional<torch::Tensor> e) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  Call c = build(hs, epis, x, q, qs, e, M);
  for (auto& t : c.keep) C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  gemm(kind, c.outs.data(), int(c.outs.size()), c.a, M, ws(), cur(), false);
  return c.keep;
}

// ms per call: `iters` back-to-back calls between two events (each waits at griddepcontrol.wait, the next one's weights
// stream under its tail); cold: weight copies rotated (≥ 256 MB)
double bench(int kind, std::vector<int64_t> hs, std::vector<int64_t> epis, torch::Tensor x, int M, int iters, bool cold) {
  auto st = cur();
  size_t bytes = 0;
  for (auto h : hs) bytes += size_t(g_lin.at(h).npad) * g_lin.at(h).k;
  const int nc = cold ? int(std::min<size_t>(64, std::max<size_t>(1, (256u << 20) / bytes + 1))) : 1;
  std::vector<std::vector<GemmLin>> cp(nc);
  for (int c = 0; c < nc; c++)
    for (auto h : hs) {
      GemmLin L = g_lin.at(h);
      if (c > 0) {
        const GemmLin& o = g_lin.at(h);
        const size_t wb = size_t(o.npad / 16) * (o.k / 32) * 512;
        const size_t sb = o.fmt == kGemmMxfp8A8 ? size_t(o.npad / 16) * (o.k / 32) * 16
                                                : size_t(o.npad / 16) * (o.k / 128) * (o.fmt == kGemmFp8e8 ? 1 : 4);
        C10_CUDA_CHECK(cudaMalloc(&L.w, wb));
        C10_CUDA_CHECK(cudaMalloc(&L.s, sb));
        C10_CUDA_CHECK(cudaMemcpy(L.w, o.w, wb, cudaMemcpyDeviceToDevice));
        C10_CUDA_CHECK(cudaMemcpy(L.s, o.s, sb, cudaMemcpyDeviceToDevice));
      }
      cp[c].push_back(L);
    }
  std::vector<Call> calls;
  for (int c = 0; c < nc; c++) calls.push_back(build(hs, epis, x, c10::nullopt, c10::nullopt, c10::nullopt, M, &cp[c]));
  auto one = [&](int i) {
    Call& c = calls[i % nc];
    gemm(kind, c.outs.data(), int(c.outs.size()), c.a, M, ws(), st);
  };
  for (int i = 0; i < std::max(nc, 3); i++) one(i);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) one(i + 1);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  for (int c = 1; c < nc; c++)
    for (auto& L : cp[c]) cudaFree(L.w), cudaFree(L.s);
  return ms / iters;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("make", &make);
  m.def("release", &release);
  m.def("info", &info);
  m.def("path", &path);
  m.def("set_model", &set_model);
  m.def("act_quant", &act_quant);
  m.def("run", &run, py::arg("kind"), py::arg("hs"), py::arg("epis"), py::arg("x"), py::arg("M"),
        py::arg("q") = py::none(), py::arg("qs") = py::none(), py::arg("e") = py::none());
  m.def("bench", &bench, py::arg("kind"), py::arg("hs"), py::arg("epis"), py::arg("x"), py::arg("M"), py::arg("iters"),
        py::arg("cold"));
  m.def("test_pf_cfg", &gemm_test_pf_cfg);
  m.def("tune_force", [](int fam, int v) { tune::g_force[fam] = v; });  // tools/tune.py (P900)
}
