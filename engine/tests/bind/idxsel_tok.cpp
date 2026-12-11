// Test binding for kernels/idxsel's wide-list rule (tests/test_idxsel.py rule 2; kernels: tests/bind/idxsel_tok_k.cu):
// each selection path on caller-owned tensors. Lists: int32 [rows, 2048, 2] (key bits, g); seqs: int32 [B, 4]
// (slot, pos0, row0, n).
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <vector>

namespace PLUS_NS {
int tok_list();
int tok_ld();
int tok_fan();
int tok_cap();
void tok_dense(const float* L, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int nch, void* la,
               void* lb, void* out, cudaStream_t s);
void tok_dsel(const uint32_t* Lk, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int cap,
              const int* gh, void* out, cudaStream_t s);
void tok_t0(bool prefix, const uint32_t* Lk, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int st,
            uint64_t* T0, int* cnt, uint32_t* ck, int* cg, long ld, int app, cudaStream_t s);
void tok_csel(bool prefix, const uint32_t* ck, const int* cg, long ld, const int* cnt, const void* seqs, int B,
              int rows, int rank, int nrank, void* out, cudaStream_t s);
void tok_merge(const void* cand, int nrank, const void* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s);
}  // namespace PLUS_NS

namespace {
namespace n = PLUS_NS;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
void chk(const torch::Tensor& t, at::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == d, "tensor: cuda, contiguous, dtype");
}
torch::Tensor lists(int rows, const torch::Tensor& like) {
  return torch::empty({rows, n::tok_list(), 2}, like.options().dtype(torch::kInt32));
}

// L fp32 [rows, ldl] → lists
torch::Tensor dense(torch::Tensor L, torch::Tensor seqs, int rank, int nrank, int nch) {
  chk(L, torch::kFloat32), chk(seqs, torch::kInt32);
  const int rows = int(L.size(0)), F = n::tok_fan();
  auto la = torch::empty({rows, nch, n::tok_list(), 2}, L.options().dtype(torch::kInt32));
  auto lb = torch::empty({rows, (nch + F - 1) / F, n::tok_list(), 2}, L.options().dtype(torch::kInt32));
  auto out = lists(rows, L);
  n::tok_dense(L.data_ptr<float>(), int(L.size(1)), seqs.data_ptr(), int(seqs.size(0)), rows, rank, nrank, nch,
               la.data_ptr(), lb.data_ptr(), out.data_ptr(), st());
  return out;
}
// Lk int32 [rows, ldl] (okey bits) → lists; gh int32 [rows, 2048] or empty
torch::Tensor dsel(torch::Tensor Lk, torch::Tensor seqs, int rank, int nrank, int cap, torch::Tensor gh) {
  chk(Lk, torch::kInt32), chk(seqs, torch::kInt32);
  const int rows = int(Lk.size(0));
  auto out = lists(rows, Lk);
  n::tok_dsel(reinterpret_cast<const uint32_t*>(Lk.data_ptr()), int(Lk.size(1)), seqs.data_ptr(), int(seqs.size(0)),
              rows, rank, nrank, cap, gh.numel() ? gh.data_ptr<int>() : nullptr, out.data_ptr(), st());
  return out;
}
// sample keys Lk int32 [rows, ldl] → [T0 int64 [rows], cnt int32 [rows]]; ck / cg int32 [rows, ld] filled when app
std::vector<torch::Tensor> t0(bool prefix, torch::Tensor Lk, torch::Tensor seqs, int rank, int nrank, int st_,
                              torch::Tensor ck, torch::Tensor cg, int app) {
  chk(Lk, torch::kInt32), chk(seqs, torch::kInt32), chk(ck, torch::kInt32), chk(cg, torch::kInt32);
  const int rows = int(Lk.size(0));
  auto T0 = torch::empty({rows}, Lk.options().dtype(torch::kInt64));
  auto cnt = torch::empty({rows}, Lk.options());
  n::tok_t0(prefix, reinterpret_cast<const uint32_t*>(Lk.data_ptr()), int(Lk.size(1)), seqs.data_ptr(),
            int(seqs.size(0)), rows, rank, nrank, st_, reinterpret_cast<uint64_t*>(T0.data_ptr()), cnt.data_ptr<int>(),
            reinterpret_cast<uint32_t*>(ck.data_ptr()), cg.data_ptr<int>(), long(ck.size(1)), app, st());
  return {T0, cnt};
}
// candidates ck / cg int32 [rows, ld], cnt int32 [rows] → lists
torch::Tensor csel(bool prefix, torch::Tensor ck, torch::Tensor cg, torch::Tensor cnt, torch::Tensor seqs, int rank,
                   int nrank) {
  chk(ck, torch::kInt32), chk(cg, torch::kInt32), chk(cnt, torch::kInt32), chk(seqs, torch::kInt32);
  const int rows = int(ck.size(0));
  auto out = lists(rows, ck);
  n::tok_csel(prefix, reinterpret_cast<const uint32_t*>(ck.data_ptr()), cg.data_ptr<int>(), long(ck.size(1)),
              cnt.data_ptr<int>(), seqs.data_ptr(), int(seqs.size(0)), rows, rank, nrank, out.data_ptr(), st());
  return out;
}
// cand int32 [nrank, M, 2048, 2] (or empty: every row dense, M = rows) → [idx int32 [M, 2048], cnt int32 [M]]
std::vector<torch::Tensor> merge(torch::Tensor cand, int M, torch::Tensor seqs) {
  chk(seqs, torch::kInt32);
  const bool none = cand.numel() == 0;
  if (!none) chk(cand, torch::kInt32);
  const int nrank = none ? 4 : int(cand.size(0));
  auto idx = torch::full({M, n::tok_ld()}, -7, seqs.options());
  auto cnt = torch::full({M}, -7, seqs.options());
  n::tok_merge(none ? nullptr : cand.data_ptr(), nrank, seqs.data_ptr(), int(seqs.size(0)), M, idx.data_ptr<int>(),
               cnt.data_ptr<int>(), st());
  return {idx, cnt};
}
int cap() { return n::tok_cap(); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dense", &dense);
  m.def("dsel", &dsel);
  m.def("t0", &t0);
  m.def("csel", &csel);
  m.def("merge", &merge);
  m.def("cap", &cap);
}
