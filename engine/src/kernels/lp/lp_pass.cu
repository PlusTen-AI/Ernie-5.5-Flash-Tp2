// lp_pass.cu — kernels/lp/lp.h's Lp: the model's head over ≤ kLpTile rows at a time into one fp32 tile, each tile
// reduced to records (lp.cu), one row gather of the records a call (Comm::all_gather_rows), the merge on the host.
#include <algorithm>

#include "core/log.h"
#include "kernels/lp/lp.h"

namespace PLUS_NS {

namespace {
template <class T>
T* dnew(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return static_cast<T*>(p);
}
}  // namespace

Lp::Lp(Comm& comm, int vocab, int part, int off) : comm_(comm), vocab_(vocab), part_(part), off_(off) {
  if (part < 1 || off < 0 || off + part > vocab || part * comm.world() != vocab || off != comm.rank() * part)
    qlog::fail("lp", "vocabulary %d: rank %d of %d holds [%d, %d)", vocab, comm.rank(), comm.world(), off, off + part);
  tile_ = dnew<float>(size_t(kLpTile) * part);
}

Lp::~Lp() {
  for (void* p : {(void*)tile_, (void*)rec_, (void*)all_, (void*)tgt_})
    if (p) cudaFree(p);
}

void Lp::grow(int n) {
  if (n <= cap_) return;
  for (void* p : {(void*)rec_, (void*)all_, (void*)tgt_})
    if (p) cudaFree(p);
  cap_ = std::max(n, 1024);
  rec_ = dnew<LpRec>(cap_), all_ = dnew<LpRec>(size_t(cap_) * comm_.world()), tgt_ = dnew<int>(cap_);
}

LpOut Lp::run(const LpHead& head, int row0, const std::vector<int>& tgt, int top, cudaStream_t s) {
  const int n = int(tgt.size()), W = comm_.world();
  if (n < 1 || row0 < 0 || top < 0 || top > kLpTop) qlog::fail("lp", "%d rows from %d, top %d (≤ %d)", n, row0, top, kLpTop);
  for (int g : tgt)
    if (g < -1 || g >= vocab_) qlog::fail("lp", "target %d of vocabulary %d", g, vocab_);
  CUDA_CHECK(cudaStreamSynchronize(s));  // (the buffers below may be remade: nothing of an earlier call in flight)
  grow(n);
  CUDA_CHECK(cudaMemcpyAsync(tgt_, tgt.data(), size_t(n) * 4, cudaMemcpyHostToDevice, s));
  lp_tiles(head, row0, n, tile_, part_, tgt_, off_, top, rec_, 1, s);
  const long long rb = sizeof(LpRec);
  const AgPiece pc{rec_, all_, rb, rb * W, 0, rb, int(rb)};
  comm_.all_gather_rows(&pc, 1, n, s);
  std::vector<LpRec> h(size_t(n) * W);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), all_, h.size() * sizeof(LpRec), cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return lp_merge(h.data(), n, W, tgt, top);
}

}  // namespace PLUS_NS
