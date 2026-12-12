// Test binding for kernels/lp (lp.h): the row reduction kernel and the host merge on given logits, the vocabulary cut
// in `world` parts as an engine's ranks hold it — each part's records written where the engine's row gather would put
// them ([n][world], rank order), then the merge. No collective, no weights (tests/test_lp.py).
#include <torch/extension.h>

#include <tuple>
#include <vector>

#include "kernels/lp/lp.h"

namespace {
using namespace PLUS_NS;

// lg fp32 [n, V] (cuda), V a multiple of world; targets [n] (−1: none); top ≤ kLpTop → (lp, rank, ids, lps)
std::tuple<std::vector<double>, std::vector<int>, std::vector<int>, std::vector<double>> lp_parts(
    torch::Tensor lg, int world, const std::vector<int>& tgt, int top) {
  TORCH_CHECK(lg.is_cuda() && lg.dtype() == torch::kFloat32 && lg.dim() == 2 && world >= 1);
  lg = lg.contiguous();
  const int n = int(lg.size(0)), V = int(lg.size(1)), part = V / world;
  TORCH_CHECK(part * world == V && int(tgt.size()) == n);
  LpRec* rec = nullptr;
  int* dt = nullptr;
  CUDA_CHECK(cudaMalloc(&rec, size_t(n) * world * sizeof(LpRec)));
  CUDA_CHECK(cudaMalloc(&dt, size_t(n) * 4));
  CUDA_CHECK(cudaMemcpy(dt, tgt.data(), size_t(n) * 4, cudaMemcpyHostToDevice));
  float* tile = nullptr;
  CUDA_CHECK(cudaMalloc(&tile, size_t(kLpTile) * part * 4));
  const float* L = lg.data_ptr<float>();
  for (int r = 0; r < world; r++)  // rank r's pass: its head = columns [r · part, (r + 1) · part), its records at [i][r]
    lp_tiles([&](int r0, int m, float* y, cudaStream_t s) {
      CUDA_CHECK(cudaMemcpy2DAsync(y, size_t(part) * 4, L + size_t(r0) * V + size_t(r) * part, size_t(V) * 4,
                                   size_t(part) * 4, m, cudaMemcpyDeviceToDevice, s));
    }, 0, n, tile, part, dt, r * part, top, rec + r, world, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(tile));
  std::vector<LpRec> h(size_t(n) * world);
  CUDA_CHECK(cudaMemcpy(h.data(), rec, h.size() * sizeof(LpRec), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(rec));
  CUDA_CHECK(cudaFree(dt));
  LpOut o = lp_merge(h.data(), n, world, tgt, top);
  return {o.lp, o.rank, o.ids, o.lps};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lp_parts", &lp_parts);
  m.attr("TOP") = kLpTop;
  m.attr("TILE") = kLpTile;
}
