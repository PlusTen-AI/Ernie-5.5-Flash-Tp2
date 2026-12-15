// lanes.cc — prefill lanes: the lane bounds (contract: lanes.h).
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

}  // namespace PLUS_NS
