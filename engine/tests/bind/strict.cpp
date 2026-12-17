// strict.cpp — engine/tests/test_strict.py: P807 strict_think (kernels/sample strict_rows / strict_chain, core/spec's
// first / round with a stand-in target) and P019 sparse_logits at world 4 (sample_cands per vocabulary quarter,
// sample_rows_sparse / spec_accept_sparse on 4 records) against the full-row kernels; P811 spec_gumbel's coupled rounds
// (spec_round_gumbel, gumbel_draw, spec_first_gumbel); µs of each call (CUDA graphs of
// back-to-back calls, best of reps).
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <vector>

#include "core/log.h"
#include "core/spec.h"
#include "kernels/sample/sample.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

using OptT = c10::optional<torch::Tensor>;
cudaStream_t st() { return at::cuda::getCurrentCUDAStream(); }
const uint64_t* u64p(const torch::Tensor& t) { return reinterpret_cast<const uint64_t*>(t.data_ptr<int64_t>()); }
SparseCand* cp(const torch::Tensor& t) { return reinterpret_cast<SparseCand*>(t.data_ptr<int>()); }
void dev(const torch::Tensor& t, torch::ScalarType ty, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == ty, name, ": contiguous CUDA tensor of its type");
}
const float* fp(const OptT& t) { return t ? t->data_ptr<float>() : nullptr; }
void sync() { CUDA_CHECK(cudaStreamSynchronize(st())); }

// ---- P807 kernels ---------------------------------------------------------------------------------------------------
// x [R, Vb] f32 in place (ids off … off + Vb − 1), mode [R] i32, ids [n] i32
void strict_rows_t(torch::Tensor x, int64_t off, torch::Tensor mode, torch::Tensor ids, int64_t close) {
  dev(x, torch::kFloat32, "x"), dev(mode, torch::kInt32, "mode"), dev(ids, torch::kInt32, "ids");
  strict_rows(x.data_ptr<float>(), int(x.size(1)), int(off), int(x.size(1)), int(x.size(0)), mode.data_ptr<int>(),
              ids.data_ptr<int>(), int(ids.numel()), int(close), st());
  sync();
}
// x [N, Vb] f32 in place: rows b·stride + row; prev [B], flag [B] (in place)
void strict_chain_t(torch::Tensor x, int64_t stride, int64_t row, int64_t off, torch::Tensor prev, torch::Tensor flag,
                    torch::Tensor ids, int64_t close) {
  dev(x, torch::kFloat32, "x"), dev(prev, torch::kInt32, "prev"), dev(flag, torch::kInt32, "flag");
  strict_chain(x.data_ptr<float>(), int(stride), int(row), int(x.size(1)), int(off), int(prev.numel()),
               prev.data_ptr<int>(), flag.data_ptr<int>(), ids.data_ptr<int>(), int(ids.numel()), int(close), st());
  sync();
}

// ---- the full-row kernels and P019 at world W ------------------------------------------------------------------------
std::vector<torch::Tensor> sample_t(torch::Tensor lg, torch::Tensor temp, torch::Tensor topk, torch::Tensor topp,
                                    OptT minp, torch::Tensor seed, torch::Tensor ctr) {
  const int R = int(lg.size(0)), V = int(lg.size(1));
  auto tok = torch::empty({R}, temp.options().dtype(torch::kInt32)), prob = torch::empty({R}, temp.options());
  sample_rows(lg.data_ptr<float>(), R, V, temp.data_ptr<float>(), topk.data_ptr<int>(), topp.data_ptr<float>(), fp(minp),
              u64p(seed), u64p(ctr), tok.data_ptr<int>(), prob.data_ptr<float>(), st());
  sync();
  return {tok, prob};
}
std::vector<torch::Tensor> accept_t(torch::Tensor pl, torch::Tensor ps, torch::Tensor ql, torch::Tensor qs,
                                    torch::Tensor dr, torch::Tensor temp, torch::Tensor topk, torch::Tensor topp,
                                    OptT minp, OptT qminp, torch::Tensor seed, torch::Tensor ctr) {
  const int B = int(temp.numel()), V = int(pl.size(1));
  auto o = temp.options().dtype(torch::kInt32);
  auto na = torch::empty({B}, o), nx = torch::empty({B}, o);
  spec_accept(pl.data_ptr<float>(), ps.data_ptr<int>(), ql.data_ptr<float>(), qs.data_ptr<int>(), dr.data_ptr<int>(), B, V,
              temp.data_ptr<float>(), topk.data_ptr<int>(), topp.data_ptr<float>(), fp(minp), fp(qminp), u64p(seed),
              u64p(ctr), na.data_ptr<int>(), nx.data_ptr<int>(), st());
  sync();
  return {na, nx};
}
// part [R, Vh] → records [R, kSparseRec, 2] i32
torch::Tensor cands_t(torch::Tensor part, int64_t off, bool ninf_ok) {
  dev(part, torch::kFloat32, "part");
  auto out = torch::empty({part.size(0), kSparseRec, 2}, part.options().dtype(torch::kInt32));
  sample_cands(part.data_ptr<float>(), int(part.size(0)), int(part.size(1)), int(off), cp(out), st(), ninf_ok);
  sync();
  return out;
}
// recs [W, ld, kSparseRec, 2]
std::vector<torch::Tensor> sample_sparse_t(torch::Tensor recs, int64_t V, torch::Tensor temp, torch::Tensor topk,
                                           torch::Tensor topp, OptT minp, torch::Tensor seed, torch::Tensor ctr) {
  dev(recs, torch::kInt32, "recs");
  const int R = int(temp.numel());
  auto tok = torch::empty({R}, temp.options().dtype(torch::kInt32)), prob = torch::empty({R}, temp.options());
  sample_rows_sparse(cp(recs), int(recs.size(0)), int(recs.size(1)), R, int(V), temp.data_ptr<float>(),
                     topk.data_ptr<int>(), topp.data_ptr<float>(), fp(minp), u64p(seed), u64p(ctr), tok.data_ptr<int>(),
                     prob.data_ptr<float>(), st());
  sync();
  return {tok, prob};
}
std::vector<torch::Tensor> accept_sparse_t(torch::Tensor pc, torch::Tensor ps, torch::Tensor qc, torch::Tensor qs,
                                           torch::Tensor dr, int64_t V, torch::Tensor temp, torch::Tensor topk,
                                           torch::Tensor topp, OptT minp, OptT qminp, torch::Tensor seed,
                                           torch::Tensor ctr) {
  dev(pc, torch::kInt32, "pc"), dev(qc, torch::kInt32, "qc");
  TORCH_CHECK(pc.size(0) == qc.size(0), "records of the same world");
  const int B = int(temp.numel());
  auto o = temp.options().dtype(torch::kInt32);
  auto na = torch::empty({B}, o), nx = torch::empty({B}, o);
  spec_accept_sparse(cp(pc), int(pc.size(0)), int(pc.size(1)), ps.data_ptr<int>(), cp(qc), int(qc.size(1)),
                     qs.data_ptr<int>(), dr.data_ptr<int>(), B, int(V), temp.data_ptr<float>(), topk.data_ptr<int>(),
                     topp.data_ptr<float>(), fp(minp), fp(qminp), u64p(seed), u64p(ctr), na.data_ptr<int>(),
                     nx.data_ptr<int>(), st());
  sync();
  return {na, nx};
}

std::vector<int> host_ids(const torch::Tensor& ids) {  // (a CUDA tensor: copied to the host)
  auto h = ids.to(torch::kCPU, torch::kInt32).contiguous();
  return std::vector<int>(h.data_ptr<int>(), h.data_ptr<int>() + h.numel());
}

// ---- core/spec with a stand-in target --------------------------------------------------------------------------------
// A round over B sequences: seq b in slot[b] whose prompt's last token was pend[b] (strict_step LAST, then
// strict_step DECODE of pre[b] tokens — the inputs before `last`), last[b], drafts dr[b] (greedy drafts); the target's
// verify returns logits lg [M, V] (copied for every call: the round masks the copy). strict: strict_set(open, close,
// ids). Returns [the emitted tokens of each sequence (flat, with counts), the verified rows after the round's masks,
// the states after].
std::vector<torch::Tensor> spec_round_t(bool strict, int64_t open, int64_t close, torch::Tensor ids,
                                        std::vector<int64_t> slot, std::vector<int64_t> pend,
                                        std::vector<std::vector<int64_t>> pre, std::vector<int64_t> last,
                                        std::vector<std::vector<int64_t>> drafts, torch::Tensor lg, double temp,
                                        int64_t top_k, double top_p, int64_t seed) {
  const int B = int(slot.size()), V = int(lg.size(1)), M = int(lg.size(0));
  Spec sp(8, 64, 8, V, st());
  if (strict) sp.strict_set(int(open), int(close), host_ids(ids));
  auto buf = torch::empty_like(lg);
  std::vector<SpecSeq> q(B);
  std::vector<SpecSeq*> v;
  for (int b = 0; b < B; b++) {
    sp.strict_step(kLast, {int(pend[b])}, {int(slot[b])}, {0, 1});
    for (int64_t t : pre[b]) sp.strict_step(kDecode, {int(t)}, {int(slot[b])}, {0, 1});
    q[b].slot = int(slot[b]), q[b].pos = 100 + 20 * b, q[b].last = int(last[b]), q[b].src_ok = true;
    q[b].temp = float(temp), q[b].top_k = int(top_k), q[b].top_p = float(top_p), q[b].seed = uint64_t(seed + b);
    for (int64_t d : drafts[b]) q[b].drafts.push_back(int(d));
    v.push_back(&q[b]);
  }
  SpecTarget tg;
  tg.reserve = [](const std::vector<int>&, const std::vector<long>&) {};
  tg.verify = [&](const std::vector<int>& in, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&,
                  bool) -> const float* {
    TORCH_CHECK(int(in.size()) == M, "verify rows ", in.size(), " ≠ ", M);
    buf.copy_(lg);
    return buf.data_ptr<float>();
  };
  tg.commit = [](const std::vector<SpecSeq*>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&) {};
  tg.draft = [](const std::vector<SpecSeq*>&) {};
  const auto out = sp.round(tg, v, false, false, 0.f);
  sync();
  std::vector<int> flat, cnt, sts;
  for (int b = 0; b < B; b++) {
    cnt.push_back(int(out[b].size()));
    flat.insert(flat.end(), out[b].begin(), out[b].end());
    sts.push_back(sp.strict.state(int(slot[b])));
  }
  auto ti = torch::dtype(torch::kInt32);
  return {torch::tensor(flat, ti), torch::tensor(cnt, ti), buf, torch::tensor(sts, ti)};
}

// Spec::first on a row after a LAST step whose last token is pend (and DECODE rows pre): [token, the row after it]
std::vector<torch::Tensor> spec_first_t(bool strict, int64_t open, int64_t close, torch::Tensor ids, int64_t pend,
                                        std::vector<int64_t> pre, torch::Tensor row, double temp, int64_t seed) {
  const int V = int(row.numel());
  Spec sp(8, 64, 8, V, st());
  if (strict) sp.strict_set(int(open), int(close), host_ids(ids));
  sp.strict_step(kLast, {int(pend)}, {2}, {0, 1});
  for (int64_t t : pre) sp.strict_step(kDecode, {int(t)}, {2}, {0, 1});
  SpecSeq q;
  q.slot = 2, q.pos = 77, q.temp = float(temp), q.seed = uint64_t(seed);
  auto r = row.clone();
  const int tok = sp.first(q, r.data_ptr<float>());
  sync();
  return {torch::tensor({tok}, torch::dtype(torch::kInt32)), r};
}

// P811 spec_gumbel: a round of B sequences (no strict) with Spec::gumbel on — lg [M, V] the verify rows; sequence b at
// pos 100 + 20 b, seed seed + b, its temp / top_k / top_p → (emitted flat, counts); gumbel_draw: sample_rows_gumbel on
// rows lg with per-row temp / top_k / top_p / seed / ctr (the direct draws the round must reproduce); first with gumbel
std::vector<torch::Tensor> spec_round_gumbel(std::vector<int64_t> last, std::vector<std::vector<int64_t>> drafts,
                                             torch::Tensor lg, std::vector<double> temp, std::vector<int64_t> top_k,
                                             std::vector<double> top_p, int64_t seed) {
  const int B = int(last.size()), V = int(lg.size(1)), M = int(lg.size(0));
  Spec sp(8, 64, 8, V, st());
  sp.gumbel = true;
  auto buf = torch::empty_like(lg);
  std::vector<SpecSeq> q(B);
  std::vector<SpecSeq*> v;
  for (int b = 0; b < B; b++) {
    q[b].slot = b, q[b].pos = 100 + 20 * b, q[b].last = int(last[b]), q[b].src_ok = true;
    q[b].temp = float(temp[b]), q[b].top_k = int(top_k[b]), q[b].top_p = float(top_p[b]), q[b].seed = uint64_t(seed + b);
    for (int64_t d : drafts[b]) q[b].drafts.push_back(int(d));
    v.push_back(&q[b]);
  }
  SpecTarget tg;
  tg.reserve = [](const std::vector<int>&, const std::vector<long>&) {};
  tg.verify = [&](const std::vector<int>& in, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&,
                  bool) -> const float* {
    TORCH_CHECK(int(in.size()) == M, "verify rows ", in.size(), " ≠ ", M);
    buf.copy_(lg);
    return buf.data_ptr<float>();
  };
  tg.commit = [](const std::vector<SpecSeq*>&, const std::vector<int>&, const std::vector<int>&, const std::vector<int>&) {};
  tg.draft = [](const std::vector<SpecSeq*>&) {};
  const auto out = sp.round(tg, v, false, false, 0.f);
  sync();
  std::vector<int> flat, cnt;
  for (int b = 0; b < B; b++) cnt.push_back(int(out[b].size())), flat.insert(flat.end(), out[b].begin(), out[b].end());
  auto ti = torch::dtype(torch::kInt32);
  return {torch::tensor(flat, ti), torch::tensor(cnt, ti)};
}
torch::Tensor gumbel_draw(torch::Tensor lg, torch::Tensor temp, torch::Tensor top_k, torch::Tensor top_p, torch::Tensor seed,
                          torch::Tensor ctr, bool trunc) {
  const int R = int(lg.size(0)), V = int(lg.size(1));
  auto tok = torch::empty({R}, lg.options().dtype(torch::kInt32));
  auto ws = torch::empty({int64_t(gumbel_ws_bytes(R))}, lg.options().dtype(torch::kUInt8));
  sample_rows_gumbel(lg.data_ptr<float>(), R, V, temp.data_ptr<float>(), top_k.data_ptr<int>(), top_p.data_ptr<float>(),
                     nullptr, u64p(seed), u64p(ctr), tok.data_ptr<int>(), trunc, ws.data_ptr(), st());
  sync();
  return tok;
}
int64_t spec_first_gumbel(torch::Tensor row, double temp, int64_t seed, int64_t pos) {
  Spec sp(8, 64, 8, int(row.numel()), st());
  sp.gumbel = true;
  SpecSeq q;
  q.slot = 1, q.pos = int(pos), q.temp = float(temp), q.seed = uint64_t(seed);
  auto r = row.clone();
  const int tok = sp.first(q, r.data_ptr<float>());
  sync();
  return tok;
}

// ---- timing ---------------------------------------------------------------------------------------------------------
// µs a call: `iters` calls captured in one graph, replayed `reps` times, the best replay / iters (one call first,
// outside the capture: one-time device queries)
double time_calls(const std::function<void(cudaStream_t)>& f, int iters = 20, int reps = 9) {
  cudaStream_t s = st();
  f(s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaStream_t cs;
  CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < iters; i++) f(cs);
  CUDA_CHECK(cudaStreamEndCapture(cs, &g));
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  cudaGraphDestroy(g);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  float best = 1e30f;
  for (int r = 0; r < reps; r++) {
    CUDA_CHECK(cudaEventRecord(e0, cs));
    CUDA_CHECK(cudaGraphLaunch(ge, cs));
    CUDA_CHECK(cudaEventRecord(e1, cs));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    best = std::min(best, ms);
  }
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  cudaGraphExecDestroy(ge);
  cudaStreamDestroy(cs);
  return 1e3 * double(best) / iters;
}

double t_cands(torch::Tensor part, int64_t off, bool ninf_ok) {
  auto out = torch::empty({part.size(0), kSparseRec, 2}, part.options().dtype(torch::kInt32));
  return time_calls([&](cudaStream_t s) {
    sample_cands(part.data_ptr<float>(), int(part.size(0)), int(part.size(1)), int(off), cp(out), s, ninf_ok);
  });
}
double t_sample_sparse(torch::Tensor recs, int64_t V, torch::Tensor temp, torch::Tensor topk, torch::Tensor topp,
                       torch::Tensor seed, torch::Tensor ctr) {
  const int R = int(temp.numel());
  auto tok = torch::empty({R}, temp.options().dtype(torch::kInt32)), prob = torch::empty({R}, temp.options());
  return time_calls([&](cudaStream_t s) {
    sample_rows_sparse(cp(recs), int(recs.size(0)), int(recs.size(1)), R, int(V), temp.data_ptr<float>(),
                       topk.data_ptr<int>(), topp.data_ptr<float>(), nullptr, u64p(seed), u64p(ctr), tok.data_ptr<int>(),
                       prob.data_ptr<float>(), s);
  });
}
double t_sample(torch::Tensor lg, torch::Tensor temp, torch::Tensor topk, torch::Tensor topp, torch::Tensor seed,
                torch::Tensor ctr) {
  const int R = int(lg.size(0));
  auto tok = torch::empty({R}, temp.options().dtype(torch::kInt32)), prob = torch::empty({R}, temp.options());
  return time_calls([&](cudaStream_t s) {
    sample_rows(lg.data_ptr<float>(), R, int(lg.size(1)), temp.data_ptr<float>(), topk.data_ptr<int>(),
                topp.data_ptr<float>(), nullptr, u64p(seed), u64p(ctr), tok.data_ptr<int>(), prob.data_ptr<float>(), s);
  });
}
double t_accept(torch::Tensor pl, torch::Tensor ps, torch::Tensor ql, torch::Tensor qs, torch::Tensor dr,
                torch::Tensor temp, torch::Tensor topk, torch::Tensor topp, torch::Tensor seed, torch::Tensor ctr) {
  const int B = int(temp.numel());
  auto o = temp.options().dtype(torch::kInt32);
  auto na = torch::empty({B}, o), nx = torch::empty({B}, o);
  return time_calls([&](cudaStream_t s) {
    spec_accept(pl.data_ptr<float>(), ps.data_ptr<int>(), ql.data_ptr<float>(), qs.data_ptr<int>(), dr.data_ptr<int>(),
                B, int(pl.size(1)), temp.data_ptr<float>(), topk.data_ptr<int>(), topp.data_ptr<float>(), nullptr, nullptr,
                u64p(seed), u64p(ctr), na.data_ptr<int>(), nx.data_ptr<int>(), s);
  });
}
double t_accept_sparse(torch::Tensor pc, torch::Tensor ps, torch::Tensor qc, torch::Tensor qs, torch::Tensor dr,
                       int64_t V, torch::Tensor temp, torch::Tensor topk, torch::Tensor topp, torch::Tensor seed,
                       torch::Tensor ctr) {
  const int B = int(temp.numel());
  auto o = temp.options().dtype(torch::kInt32);
  auto na = torch::empty({B}, o), nx = torch::empty({B}, o);
  return time_calls([&](cudaStream_t s) {
    spec_accept_sparse(cp(pc), int(pc.size(0)), int(pc.size(1)), ps.data_ptr<int>(), cp(qc), int(qc.size(1)),
                       qs.data_ptr<int>(), dr.data_ptr<int>(), B, int(V), temp.data_ptr<float>(), topk.data_ptr<int>(),
                       topp.data_ptr<float>(), nullptr, nullptr, u64p(seed), u64p(ctr), na.data_ptr<int>(),
                       nx.data_ptr<int>(), s);
  });
}
double t_strict_rows(torch::Tensor x, torch::Tensor mode, torch::Tensor ids, int64_t close) {
  return time_calls([&](cudaStream_t s) {
    strict_rows(x.data_ptr<float>(), int(x.size(1)), 0, int(x.size(1)), int(x.size(0)), mode.data_ptr<int>(),
                ids.data_ptr<int>(), int(ids.numel()), int(close), s);
  });
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("strict_rows", &strict_rows_t);
  m.def("strict_chain", &strict_chain_t);
  m.def("sample", &sample_t);
  m.def("accept", &accept_t);
  m.def("cands", &cands_t);
  m.def("sample_sparse", &sample_sparse_t);
  m.def("accept_sparse", &accept_sparse_t);
  m.def("spec_round", &spec_round_t);
  m.def("spec_first", &spec_first_t);
  m.def("spec_round_gumbel", &spec_round_gumbel);
  m.def("gumbel_draw", &gumbel_draw);
  m.def("spec_first_gumbel", &spec_first_gumbel);
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
  m.def("t_cands", &t_cands);
  m.def("t_sample_sparse", &t_sample_sparse);
  m.def("t_sample", &t_sample);
  m.def("t_accept", &t_accept);
  m.def("t_accept_sparse", &t_accept_sparse);
  m.def("t_strict_rows", &t_strict_rows);
}
