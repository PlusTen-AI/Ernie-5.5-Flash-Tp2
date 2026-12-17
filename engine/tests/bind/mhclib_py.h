// mhclib_py.h — the torch module of the mHC test bindings (tests/bind/mhclib.cpp: the engine's policy; mhcfam.cpp:
// lib_check's fixed policies): mixers from host tensors, every schedule by name on copies of the inputs (also on row
// ranges of the same buffers), workspace poisoning, CUDA-event timing over a rotation of mixers, the tail and the stream
// mean. The kernels: tests/bind/mhclib_k.cu / mhcfam_k.cu (calls: mhclib_impl.h).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

namespace mhct {
int policies();
bool has_tail();
std::vector<double> policy(int p);
int upload(int p, const float* fn, const float* base, const float* scale, const uint16_t* nw, bool broadcast);
void reserve(int rows);
void rows_force(int r);
void cpa(bool on);
float* ws();
size_t ws_bytes();
void run(int s, int mode, int arg, int flags, int h, const void* in, void* R, int r0, int M, float* post, float* comb,
         void* inp, const float* pre_in, float* pre_out, cudaStream_t st);
void tail(int h, void* R, const void* in, const float* post, const float* comb, const float* pre, void* inp, void* ol,
          int M, cudaStream_t st);
void smean(int p, const void* R, int M, void* out, int ldo, cudaStream_t st);
}  // namespace mhct

namespace {
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
int hid(int p) { return int(mhct::policy(p).at(9)); }
std::vector<int> g_pol;  // handle → policy
template <class T>
T* ptr(const torch::Tensor& t) { return t.numel() ? t.data_ptr<T>() : nullptr; }
void* vptr(const torch::Tensor& t) { return t.numel() ? t.data_ptr() : nullptr; }

// p: the policy; fn fp32 [24, 4H] (values exact in the policy's fn type), base fp32 [24], scale fp32 [3], nw bf16 [H]
int upload(int p, torch::Tensor fn, torch::Tensor base, torch::Tensor scale, torch::Tensor nw, bool broadcast) {
  const int H = hid(p);
  fn = fn.contiguous().cpu().to(torch::kFloat32), base = base.contiguous().cpu().to(torch::kFloat32);
  scale = scale.contiguous().cpu().to(torch::kFloat32), nw = nw.contiguous().cpu();
  TORCH_CHECK(fn.numel() == int64_t(24) * 4 * H && base.numel() == 24 && scale.numel() == 3, "fn [24, 4H], base [24], scale [3]");
  TORCH_CHECK(nw.scalar_type() == torch::kBFloat16 && nw.numel() == H, "nw bf16 [H]");
  const int h = mhct::upload(p, fn.data_ptr<float>(), base.data_ptr<float>(), scale.data_ptr<float>(),
                             reinterpret_cast<const uint16_t*>(nw.data_ptr()), broadcast);
  g_pol.resize(h + 1), g_pol[h] = p;
  return h;
}

void poison() { cudaMemsetAsync(mhct::ws(), 0xff, mhct::ws_bytes(), cur()); }  // NaN partials

// each (r0, n) of `ranges` in turn on copies of the inputs (rows outside every range keep the inputs / −1); in [M, H]
// (mode 1 / 3: the sublayer output, mode 2: e), R [M, 4H], pre_in [M, 4] (kPrePrev; else empty); returns R', post,
// comb, inp, pre_out (kPrePrev: [M, 4], −1 outside the ranges; else empty)
std::vector<torch::Tensor> run(int s, int mode, int arg, int flags, int h, torch::Tensor in, torch::Tensor R,
                               torch::Tensor post, torch::Tensor comb, torch::Tensor pre_in,
                               const std::vector<int>& ranges) {
  const int M = int(R.size(0)), H = hid(g_pol.at(h));
  auto Ro = R.clone(), po = post.clone(), co = comb.clone();
  auto inp = torch::full({M, H}, -1.0, R.options());
  auto pro = pre_in.numel() ? torch::full({M, 4}, -1.0, post.options()) : torch::empty({0}, post.options());
  for (size_t i = 0; i + 1 < ranges.size(); i += 2)
    mhct::run(s, mode, arg, flags, h, vptr(in), Ro.data_ptr(), ranges[i], ranges[i + 1], po.data_ptr<float>(),
              co.data_ptr<float>(), inp.data_ptr(), ptr<float>(pre_in), ptr<float>(pro), cur());
  return {Ro, po, co, inp, pro};
}

// run() on all rows with pre_in and pre_out one buffer (a copy of pre_in, returned as pre_out)
std::vector<torch::Tensor> run_inplace(int s, int mode, int arg, int flags, int h, torch::Tensor in, torch::Tensor R,
                                       torch::Tensor post, torch::Tensor comb, torch::Tensor pre) {
  const int M = int(R.size(0)), H = hid(g_pol.at(h));
  auto Ro = R.clone(), po = post.clone(), co = comb.clone(), buf = pre.clone();
  auto inp = torch::full({M, H}, -1.0, R.options());
  mhct::run(s, mode, arg, flags, h, vptr(in), Ro.data_ptr(), 0, M, po.data_ptr<float>(), co.data_ptr<float>(),
            inp.data_ptr(), buf.data_ptr<float>(), buf.data_ptr<float>(), cur());
  return {Ro, po, co, inp, buf};
}

// the tail on a copy of R: in (empty: no post), pre (empty: post alone); returns R', inp, ol (with_ol)
std::vector<torch::Tensor> tail(int h, torch::Tensor in, torch::Tensor R, torch::Tensor post, torch::Tensor comb,
                                torch::Tensor pre, bool with_ol) {
  const int M = int(R.size(0)), H = hid(g_pol.at(h));
  auto Ro = R.clone();
  auto inp = torch::full({M, H}, -1.0, R.options());
  auto ol = with_ol ? torch::full({M, H}, -1.0, R.options()) : torch::empty({0}, R.options());
  mhct::tail(h, Ro.data_ptr(), vptr(in), ptr<float>(post), ptr<float>(comb), ptr<float>(pre),
             pre.numel() ? inp.data_ptr() : nullptr, vptr(ol), M, cur());
  return {Ro, inp, ol};
}

// out [M, ldo] (−1 outside [off, off + H)): the stream mean of R [M, 4H] written at column off
torch::Tensor smean(int p, torch::Tensor R, int ldo, int off) {
  const int M = int(R.size(0));
  auto out = torch::full({M, ldo}, -1.0, R.options());
  mhct::smean(p, R.data_ptr(), M, static_cast<at::BFloat16*>(out.data_ptr()) + off, ldo, cur());
  return out;
}

// µs per call of each rep (a rep = one call per handle, in order; inputs restored before each rep, outside the timing)
std::vector<double> bench(int s, int mode, int arg, int flags, const std::vector<int>& hs, torch::Tensor in,
                          torch::Tensor R, torch::Tensor post, torch::Tensor comb, torch::Tensor pre_in, int reps) {
  const int M = int(R.size(0)), H = hid(g_pol.at(hs.at(0)));
  auto st = cur();
  auto inp = torch::empty({M, H}, R.options());
  auto Rs = R.clone(), ps = post.clone(), cs = comb.clone();
  auto pro = pre_in.numel() ? torch::empty({M, 4}, post.options()) : torch::empty({0}, post.options());
  auto call = [&](int h) {
    mhct::run(s, mode, arg, flags, h, vptr(in), Rs.data_ptr(), 0, M, ps.data_ptr<float>(), cs.data_ptr<float>(),
              inp.data_ptr(), ptr<float>(pre_in), ptr<float>(pro), st);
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
  m.def("policies", &mhct::policies);
  m.def("has_tail", &mhct::has_tail);  // the library has tail / stream_mean and shape-policy members
  m.def("policy", &mhct::policy);
  m.def("upload", &upload);
  m.def("reserve", &mhct::reserve);
  m.def("rows_force", &mhct::rows_force);
  m.def("cpa", &mhct::cpa);  // the schedules' cpa forms on / off (P2417 mhc_fn_cpa)
  m.def("poison", &poison);
  m.def("run", &run);
  m.def("run_inplace", &run_inplace);
  m.def("tail", &tail);
  m.def("smean", &smean);
  m.def("bench", &bench);
  m.def("device", &device);
}
