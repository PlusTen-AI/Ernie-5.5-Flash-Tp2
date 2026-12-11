// Test kernels for kernels/idxsel's wide-list rule (tests/test_idxsel.py, rule 2 — GLM-5.3's: the top 2048 single
// tokens, lists of 2048, 256-token pages, 4 ranks, dense short rows, the count) on caller-owned device buffers. A binding
// of its own: lib_check builds the base revision's library with this tree's tests/bind/idxsel.cpp + idxsel_k.cu, and a
// base without kList / kPage / kPool 1 could not compile this rule.
#include "kernels/idxsel/idxsel.cuh"

namespace PLUS_NS {
namespace {
struct RuleTok {
  static constexpr int kTop = 2048, kPool = 1, kLd = 2048, kList = 2048, kPage = 256;
  static constexpr bool kOwnTail = false, kCountLast = false, kDense = true, kCount = true;
};
using R = RuleTok;
using idxsel::Cand;
using idxsel::Seq;
}  // namespace

int tok_list() { return idxsel::list_len<R>(); }
int tok_ld() { return R::kLd; }
int tok_fan() { return idxsel::fan_of<R>(); }
int tok_cap() { return idxsel::dsel_cap<R>(); }
// dense path (k_sel0 + k_mergew tree): fp32 scores L [rows][ldl] → out [rows][2048]; la / lb: the tree's lists
void tok_dense(const float* L, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int nch, void* la,
               void* lb, void* out, cudaStream_t s) {
  idxsel::select_dense<R>(L, ldl, (const Seq*)seqs, B, 0, rows, rank, nrank, nch, (Cand*)la, (Cand*)lb, (Cand*)out,
                          false, s);
}
// prefix levels (k_dsel; gh: the first level's counts [rows][2048] given, or null)
void tok_dsel(const uint32_t* Lk, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int cap,
              const int* gh, void* out, cudaStream_t s) {
  if (gh)
    idxsel::k_dsel<R, false, true><<<rows, idxsel::kDselThreads, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank, nrank,
                                                                         (Cand*)out, cap, gh);
  else
    idxsel::k_dsel<R><<<rows, idxsel::kDselThreads, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank, nrank, (Cand*)out,
                                                            cap, nullptr);
}
// sampled bound's T0 (prefix: k_t0s, else k_t0) from the sample keys Lk [rows][ldl]; app: the sample's keys ≥ T0
// appended to ck / cg [rows][ld] (cnt)
void tok_t0(bool prefix, const uint32_t* Lk, int ldl, const void* seqs, int B, int rows, int rank, int nrank, int st,
            uint64_t* T0, int* cnt, uint32_t* ck, int* cg, long ld, int app, cudaStream_t s) {
  if (prefix)
    idxsel::k_t0s<R><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank, nrank, st, T0, cnt, ck,
                                                          cg, ld, app);
  else
    idxsel::k_t0<R><<<rows, 256, 0, s>>>(Lk, ldl, (const Seq*)seqs, B, 0, rank, nrank, st, T0, cnt, ck, cg, ld, app);
}
// the candidates' top K (prefix: k_csels, else k_csel) → out [rows][2048]
void tok_csel(bool prefix, const uint32_t* ck, const int* cg, long ld, const int* cnt, const void* seqs, int B,
              int rows, int rank, int nrank, void* out, cudaStream_t s) {
  if (prefix)
    idxsel::k_csels<R><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, ld, cnt, (const Seq*)seqs, B, 0, rank, nrank,
                                                            (Cand*)out);
  else
    idxsel::k_csel<R><<<rows, 256, 0, s>>>(ck, cg, ld, cnt, (const Seq*)seqs, B, 0, rank, nrank, (Cand*)out);
}
// the final merge (k_mergew<final>): cand [nrank][M][2048] (null: every row dense) → idx [M][2048], cnt [M]
void tok_merge(const void* cand, int nrank, const void* seqs, int B, int M, int* idx, int* cnt, cudaStream_t s) {
  idxsel::merge_final<R>((const Cand*)cand, nrank, (const Seq*)seqs, B, M, idx, cnt, false, s);
}

}  // namespace PLUS_NS
