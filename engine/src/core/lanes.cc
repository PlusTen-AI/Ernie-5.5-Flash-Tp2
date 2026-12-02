// lanes.cc — prefill lanes and their sequence-parallel gathers (contract: lanes.h).
#include "core/lanes.h"

namespace PLUS_NS {

void Lanes::plan(int M, int want, int align) {
  b.clear();
  const int w = (M / want + align - 1) / align * align;
  for (int o = 0; o < M; o += w) b.push_back(o);
  b.push_back(M);
  if (b.size() < 3) b.clear();
}

bool Lanes::even(int world) const {
  for (int k = 0; k < n(); k++)
    if (rows(k) % world && !(odd_last && k == n() - 1)) return false;
  return true;
}

int ag_flat_async(Comm& c, const void* send, void* recv, size_t bytes, cudaStream_t s) {
  size_t w = bytes;
  int m = 1;
  while (w > (size_t(1) << 20) && w % 32 == 0) w /= 2, m *= 2;
  const AgPiece q{send, recv, (long long)w, (long long)w, 0, (long long)bytes, int(w)};
  return c.all_gather_rows_async(&q, 1, m, s);
}

int sp_gather(Comm& c, const Lanes& L, int k, int rank, std::initializer_list<std::pair<void*, int>> parts,
              cudaStream_t s) {
  AgPiece pc[kAgMaxPieces];
  int np = 0;
  const int h = L.part(k, c.world());
  for (const auto& [buf, w] : parts) {
    uint8_t* b = static_cast<uint8_t*>(buf) + size_t(L.off(k)) * w;
    pc[np++] = AgPiece{b + size_t(rank) * h * w, b, w, w, 0, (long long)h * w, w};
  }
  return c.all_gather_rows_async(pc, np, h, s);
}

}  // namespace PLUS_NS
