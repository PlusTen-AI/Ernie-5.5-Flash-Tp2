// lanes.h — a prefill chunk of one sequence in lanes: consecutive row ranges, each run as the sub-step a later chunk
// would be (its rows write their cache entries before the next lane attends), so a lane's collectives (asynchronous
// tickets on the comm stream, joined only where their rows are read) run under the other lanes' compute. Sequence
// parallel (SP): a replicated per-row projection computed by each rank for its part (rows / world) of every lane's
// rows, the parts all-gathered in place (the owner's bytes: the same rows on every rank). The model keeps the per-layer
// phase order; this holds only the lane bounds and the gathers. World 2: a part is a half.
#pragma once
#include <cuda_runtime.h>

#include <initializer_list>
#include <utility>
#include <vector>

#include "core/comm.h"

namespace PLUS_NS {

struct Lanes {
  std::vector<int> b;  // bounds [0 … n] (empty: no lanes)
  // the last lane may have rows not a multiple of world: parts of ⌈rows / world⌉, the last rank's part running past the
  // step into scratch rows (the model's buffers hold them; computed, never read) — false: every lane splits evenly
  bool odd_last = false;
  // lanes of ⌈M / want⌉ rows rounded up to a multiple of align; fewer than 2 lanes → none
  void plan(int M, int want, int align);
  void clear() { b.clear(); }
  bool empty() const { return b.empty(); }
  int n() const { return b.empty() ? 0 : int(b.size()) - 1; }
  int off(int k) const { return b[k]; }
  int rows(int k) const { return b[k + 1] - b[k]; }
  int part(int k, int world = 2) const { return (rows(k) + world - 1) / world; }  // a rank's SP rows of lane k
  int half(int k) const { return part(k, 2); }
  // this rank's first SP row
  size_t own(int k, int rank, int world = 2) const { return size_t(b[k]) + size_t(rank) * part(k, world); }
  bool even(int world = 2) const;  // every lane splits in world equal parts (odd_last: but the last one)
};

// all-gather of a flat block of `bytes` per rank (as rows of ≤ 1 MiB), asynchronous: its ticket
int ag_flat_async(Comm& c, const void* send, void* recv, size_t bytes, cudaStream_t s);
// SP parts of lane k: per (buffer, bytes a row) rank r's rows own(k, r, w) … + part(k, w) − 1 all-gathered in place
// (w = c.world())
int sp_gather(Comm& c, const Lanes& L, int k, int rank, std::initializer_list<std::pair<void*, int>> parts,
              cudaStream_t s);

}  // namespace PLUS_NS
