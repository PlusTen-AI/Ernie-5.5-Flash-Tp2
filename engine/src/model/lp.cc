// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): ERNIE 5.5's hook on the common pass (kernels/lp/lp.h).
// The head is head()'s (model.cc), over every row instead of the logit rows: the 4 streams' contraction (hc_head) of
// R_ — after a step that ran the SP table a row is right on its owner only, so the tile's rows are taken from their
// owners as head() takes the logit rows (sp_rows: one row gather) — the final norm, lm_head through kernels/linear
// (fp32), multimax; this rank's vocabulary half. Its own head rows [kLpTile][4096] and row lists (hbuf_ holds
// logit_rows rows only). After a step that trimmed its last layer (P4102) the rows below its first kept row get that
// layer first (model.cc trim_finish).
#include "core/log.h"
#include "kernels/glue/glue.h"
#include "model/layer.h"
#include "model/model.h"

namespace e55 {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_)
    qlog::fail("lp", "rows %d … %zu of the last step's %d", row0, row0 + targets.size(), M_);
  if (row0 < trim_k0_) trim_finish();  // P4102: the last layer of the rows the step left out first
  if (!lp_) {
    lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
    void* p = nullptr;  // [2][kLpTile] int32 (the tile's rows, their owners), then [kLpTile][kHidden] bf16
    CUDA_CHECK(cudaMalloc(&p, size_t(kLpTile) * 8 + size_t(kLpTile) * kHidden * 2));
    lp_buf_ = std::shared_ptr<void>(p, [](void* q) { cudaFree(q); });
  }
  return lp_->run([this](int r0, int n, float* y, cudaStream_t) {
    int* d = static_cast<int*>(lp_buf_.get());
    bf16* hb = reinterpret_cast<bf16*>(d + 2 * kLpTile);
    std::vector<int> ix(2 * kLpTile, 0);
    for (int i = 0; i < n; i++) ix[i] = r0 + i, ix[kLpTile + i] = lp_sp_ ? owner(r0 + i) : 0;
    CUDA_CHECK(cudaMemcpyAsync(d, ix.data(), ix.size() * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));  // (ix)
    hc_head(head_, R_, d, n, hb, s_);
    if (lp_sp_) sp_rows(hb, kHidden * 2, kHidden * 2, d + kLpTile, n);
    rmsnorm(hb, kHidden, final_norm_, n, kHidden, t2_, kHidden, s_);
    lin_forward_f32(lm_, t2_, y, n, s_);
    multimax(y, n, kVocabHalf, kVocabHalf, mm_, s_);
  }, row0, targets, top, s_);
}

}  // namespace e55
