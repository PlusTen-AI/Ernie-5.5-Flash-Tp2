// Test binding for the mHC library (engine/src/kernels/mhc/mhc_lib.cuh) under this engine's policy: mixers from host
// tensors, every schedule by name on copies of the inputs (also on row ranges of the same buffers), workspace
// poisoning, CUDA-event timing over a rotation of mixers. The kernels: tests/bind/mhclib_k.cu.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

namespace mhct {
std::vector<double> policy();
int upload(const float* fn, const float* base, const float* scale, const uint16_t* nw, bool broadcast);
void reserve(int rows);
void rows_force(int r);
void cpa(bool on);
float* ws();
size_t ws_bytes();
void run(int s, int mode, int arg, int flags, int h, const void* in, void* R, int r0, int M, float* post, float* comb,
         void* inp, cudaStream_t st);
}  // namespace mhct

namespace {
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// fn fp32 [24, 16384] (values exact in the policy's fn type), base fp32 [24], scale fp32 [3], nw bf16 [4096]
int upload(torch::Tensor fn, torch::Tensor base, torch::Tensor scale, torch::Tensor nw, bool broadcast) {
  fn = fn.contiguous().cpu().to(torch::kFloat32), base = base.contiguous().cpu().to(torch::kFloat32);
  scale = scale.contiguous().cpu().to(torch::kFloat32), nw = nw.contiguous().cpu();
  TORCH_CHECK(fn.numel() == 24 * 16384 && base.numel() == 24 && scale.numel() == 3, "fn [24, 16384], base [24], scale [3]");
  TORCH_CHECK(nw.scalar_type() == torch::kBFloat16 && nw.numel() == 4096, "nw bf16 [4096]");
  return mhct::upload(fn.data_ptr<float>(), base.data_ptr<float>(), scale.data_ptr<float>(),
                      reinterpret_cast<const uint16_t*>(nw.data_ptr()), broadcast);
}

void poison() { cudaMemsetAsync(mhct::ws(), 0xff, mhct::ws_bytes(), cur()); }  // NaN partials

// each (r0, n) of `ranges` in turn on copies of the inputs (rows outside every range keep the inputs / −1); in [M, 4096]
// (mode 1 / 3: the sublayer output, mode 2: e), R [M, 16384]; returns R', post, comb, inp
std::vector<torch::Tensor> run(int s, int mode, int arg, int flags, int h, torch::Tensor in, torch::Tensor R,
                               torch::Tensor post, torch::Tensor comb, const std::vector<int>& ranges) {
  const int M = int(R.size(0));
  auto Ro = R.clone(), po = post.clone(), co = comb.clone();
  auto inp = torch::full({M, 4096}, -1.0, R.options());
  for (size_t i = 0; i + 1 < ranges.size(); i += 2)
    mhct::run(s, mode, arg, flags, h, in.data_ptr(), Ro.data_ptr(), ranges[i], ranges[i + 1], po.data_ptr<float>(),
              co.data_ptr<float>(), inp.data_ptr(), cur());
  return {Ro, po, co, inp};
}

// µs per call of each rep (a rep = one call per handle, in order; inputs restored before each rep, outside the timing)
std::vector<double> bench(int s, int mode, int arg, int flags, const std::vector<int>& hs, torch::Tensor in,
                          torch::Tensor R, torch::Tensor post, torch::Tensor comb, int reps) {
  const int M = int(R.size(0));
  auto st = cur();
  auto inp = torch::empty({M, 4096}, R.options());
  auto Rs = R.clone(), ps = post.clone(), cs = comb.clone();
  auto call = [&](int h) {
    mhct::run(s, mode, arg, flags, h, in.data_ptr(), Rs.data_ptr(), 0, M, ps.data_ptr<float>(), cs.data_ptr<float>(),
              inp.data_ptr(), st);
  };
  for (int h : hs) call(h);  // warm-up
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  std::vector<double> r;
  for (int i = 0; i < reps; i++) {
    Rs.copy_(R), ps.copy_(post), cs.copy_(comb);
    cudaEventRecord(e0, st);
    for (int h : hs) call(h);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    r.push_back(ms * 1000.0 / hs.size());
  }
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return r;
}

std::vector<int64_t> device() {
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  return {p.multiProcessorCount, p.l2CacheSize};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("policy", &mhct::policy);
  m.def("upload", &upload);
  m.def("reserve", &mhct::reserve);
  m.def("rows_force", &mhct::rows_force);
  m.def("cpa", &mhct::cpa);  // the schedules' cpa forms on / off (P2417 mhc_fn_cpa)
  m.def("poison", &poison);
  m.def("run", &run);
  m.def("bench", &bench);
  m.def("device", &device);
}
