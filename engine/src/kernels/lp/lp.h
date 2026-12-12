// lp.h — prompt log-probabilities: the head's log-softmax over rows a step already computed, without ever holding a
// rows × vocabulary array (iface call prompt_lp, docs/iface.md §1.2: /v1/completions echo + logprobs, prompt_logprobs).
// The head is split by vocabulary over the ranks (world parts in rank order); a rank runs ITS head — the model's own
// call, the kernels and the stored format its decode path's logits use — over ≤ kLpTile rows at a time into one fp32
// tile [kLpTile][part], and a kernel reduces each row of the tile to a record (LpRec): the part's maximum, Σ exp(x −
// max), the target token's logit when the part holds it, the part's top tokens. One row gather a call (the engine's
// own all-gather: Comm::all_gather_rows — world 2 the pair's, world > 2 the ring's) puts every rank's records side by
// side on every rank; the merge runs on the host in double, ranks in rank order:
//   M = max_r m_r · S = Σ_r s_r · exp(m_r − M) · lse = M + ln S · lp(token) = logit − lse
//   top: the parts' lists merged by (logit descending, id ascending) — a fixed total order, ties to the lower id
// Deterministic and batch-invariant: a row's record depends on its own logits only (each thread sums its strided
// elements in index order into a double, the 256 thread sums are added in thread order; the maxima are a total order),
// so the result does not depend on the tile, the chunk or what else the engine ran. Nothing here is on a serving path
// of a request that does not ask: no patch, no buffer before the first call (Lp makes its tile and records then).
//
// A model's hook (its engine's prompt_lp): which rows of its last step are final-norm rows, its head call over them,
// its vocabulary part —
//   lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabPart, rank * kVocabPart);            // (at the first call)
//   return lp_->run([this](int r0, int n, float* y, cudaStream_t s) { <head of rows r0 … r0 + n − 1 → y> }, row0,
//                   targets, top, s_);
// and its binding: lpb::def(m, …) (engine/tests/bind/lp_bind.h). Tests: engine/tests/test_lp.py — the kernel and the
// merge on random logits (vocabulary splits 1, 2 and 4) against torch.log_softmax, no weights; --engine: a loaded
// engine's hook against its step's own logits.
#pragma once
#include <functional>
#include <vector>

#include "core/comm.h"
#include "core/common.h"

namespace PLUS_NS {

constexpr int kLpTop = 20;    // top tokens a row at most (vLLM's max_logprobs default)
constexpr int kLpTile = 128;  // rows a head call (a dec-kind launch's most in kernels/gemm; any head takes ≤ 128)

// One row's part on one rank; 16-byte multiples (a row-gather piece).
struct LpRec {
  float m;            // the part's maximum logit
  float tl;           // the target's logit when the part holds its id, else NaN
  double s;           // Σ exp(x − m) over the part
  float v[kLpTop];    // the part's top logits by (value descending, id ascending); the first max(top, 1) are set
  int id[kLpTop];     // their vocabulary ids (−1: none)
};
static_assert(sizeof(LpRec) == 16 + 8 * kLpTop && sizeof(LpRec) % 16 == 0, "LpRec: a 16-byte multiple");

// rows [rows] of logits lg (fp32, row stride ld floats, n columns = the vocabulary ids id0 … id0 + n − 1) → out[r ·
// ostride]: tgt[r] the row's target id (−1 / outside the part: tl = NaN; tgt null: none), top ≤ kLpTop
void lp_rows(const float* lg, long ld, int n, int rows, const int* tgt, int id0, int top, LpRec* out, int ostride,
             cudaStream_t s);

struct LpOut {
  std::vector<double> lp;   // [n] the target's log-probability (NaN: no target, or a NaN logit)
  std::vector<int> rank;    // [n] the target's rank (1 = the most likely) when it is among the top max(top, 1), else 0
  std::vector<int> ids;     // [n · top] the top tokens, most likely first
  std::vector<double> lps;  // [n · top] their log-probabilities
};
// rec [n][world] (each row's records in rank order) → the rows' results (host, double)
LpOut lp_merge(const LpRec* rec, int n, int world, const std::vector<int>& tgt, int top);

// this rank's logits of the last step's rows [row0, row0 + n), n ≤ kLpTile: fp32 [n][part] at y (row stride part)
using LpHead = std::function<void(int row0, int n, float* y, cudaStream_t s)>;
// One rank's pass: rows [row0, row0 + n) in tiles of kLpTile — head into tile [kLpTile][part], then lp_rows of the tile
// (ids id0 … id0 + part − 1) → out[i · ostride], i = 0 … n − 1 (tgt: device [n], or null)
void lp_tiles(const LpHead& head, int row0, int n, float* tile, int part, const int* tgt, int id0, int top, LpRec* out,
              int ostride, cudaStream_t s);

class Lp {
 public:
  // this rank holds the vocabulary ids [off, off + part) of vocab; the ranks' parts in rank order cover it
  Lp(Comm& comm, int vocab, int part, int off);
  ~Lp();
  Lp(const Lp&) = delete;
  Lp& operator=(const Lp&) = delete;
  // targets[i]: the token whose log-probability row row0 + i gives (−1: none); top ≤ kLpTop tokens a row. Every rank
  // makes the call (one row gather on s); returns after s is synchronized.
  LpOut run(const LpHead& head, int row0, const std::vector<int>& targets, int top, cudaStream_t s);
  int vocab() const { return vocab_; }

 private:
  Comm& comm_;
  int vocab_, part_, off_;
  float* tile_ = nullptr;   // [kLpTile][part]
  LpRec *rec_ = nullptr, *all_ = nullptr;  // [cap] this rank's · [cap][world]
  int* tgt_ = nullptr;      // [cap]
  int cap_ = 0;
  void grow(int n);
};

}  // namespace PLUS_NS
