// Test binding for the iHC skeleton of the hyper-connection library (kernels/mhc/ihc_lib.cuh; kernels:
// tests/bind/ihclib_k.cu), for engine/tests/lib_check.py: random mixers, residual and sublayer rows in, the updated
// residual and every output out (outputs and the workspace poisoned 0xFF before each call; R is a copy).
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <vector>

namespace ihct {
int hidden();
size_t ws_floats(int T);
void run(int sched, int nm, float* fn, float* sb, __nv_bfloat16* normw, __nv_bfloat16* R, const __nv_bfloat16* y,
         const __nv_bfloat16* zw, __nv_bfloat16* yout, const float* post_in, int T, float* ws, float* post_out,
         __nv_bfloat16* out, cudaStream_t s);
void post(int sched, __nv_bfloat16* R, const __nv_bfloat16* y, const float* p, int T, cudaStream_t s);
}  // namespace ihct

namespace {
using B = __nv_bfloat16;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
torch::Tensor poison(torch::Tensor t) {
  C10_CUDA_CHECK(cudaMemsetAsync(t.data_ptr(), 0xFF, t.numel() * t.element_size(), cur()));
  return t;
}
void chk(const torch::Tensor& t, at::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == d, "tensor: cuda, contiguous, dtype");
}
B* bp(const torch::Tensor& t) { return t.numel() ? reinterpret_cast<B*>(t.data_ptr()) : nullptr; }
float* fp(const torch::Tensor& t) { return t.numel() ? t.data_ptr<float>() : nullptr; }

// fn fp32 [nm, 4D], sb fp32 [nm + 2], normw bf16 [D], R bf16 [T, 4, D], y bf16 [T, D] (or empty: no post step; sched 3:
// z), zw bf16 [D] (sched 3) or empty, post_in fp32 [T, 4] (with y) → [R', post_out fp32 [T, 4] (nm 8), out bf16 [T, D],
// yout bf16 [T, D] (sched 3)]
std::vector<torch::Tensor> run(int sched, int nm, torch::Tensor fn, torch::Tensor sb, torch::Tensor normw,
                               torch::Tensor R, torch::Tensor y, torch::Tensor zw, torch::Tensor post_in) {
  const int D = ihct::hidden(), T = int(R.size(0));
  chk(fn, torch::kFloat32), chk(sb, torch::kFloat32), chk(normw, torch::kBFloat16), chk(R, torch::kBFloat16);
  TORCH_CHECK(fn.numel() == int64_t(nm) * 4 * D && sb.numel() == nm + 2 && normw.numel() == D && R.numel() ==
              int64_t(T) * 4 * D, "shapes");
  TORCH_CHECK((sched == 3) == (zw.numel() > 0) && (y.numel() > 0) == (post_in.numel() > 0), "y / post_in / zw");
  auto Rc = R.clone();
  auto ws = poison(torch::empty({int64_t(ihct::ws_floats(T))}, fn.options()));
  auto po = nm == 8 ? poison(torch::empty({T, 4}, fn.options())) : torch::empty({0}, fn.options());
  auto out = poison(torch::empty({T, D}, R.options()));
  auto yo = sched == 3 ? poison(torch::empty({T, D}, R.options())) : torch::empty({0}, R.options());
  ihct::run(sched, nm, fn.data_ptr<float>(), sb.data_ptr<float>(), bp(normw), bp(Rc), bp(y), bp(zw), bp(yo),
            fp(post_in), T, ws.data_ptr<float>(), fp(po), bp(out), cur());
  return {Rc, po, out, yo};
}

// R bf16 [T, 4, D], y bf16 [T, D], p fp32 [T, 4] → R'
torch::Tensor post(int sched, torch::Tensor R, torch::Tensor y, torch::Tensor p) {
  chk(R, torch::kBFloat16), chk(y, torch::kBFloat16), chk(p, torch::kFloat32);
  auto Rc = R.clone();
  ihct::post(sched, bp(Rc), bp(y), p.data_ptr<float>(), int(R.size(0)), cur());
  return Rc;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hidden", &ihct::hidden);
  m.def("run", &run);
  m.def("post", &post);
}
