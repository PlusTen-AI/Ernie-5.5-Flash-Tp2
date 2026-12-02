// spec.cc — speculative rounds: verify, accept, commit, next drafts (contract: spec.h).
#include "core/spec.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "core/log.h"
#include "core/names.h"
#include "core/step.h"          // parse_list
#include "kernels/misc/misc.h"  // onehot_rows

namespace PLUS_NS {

namespace {
// zeroed device array. The memset runs on the legacy stream, which does not order with the engine's non-blocking
// streams: wait for it, so work issued later (qs_alloc's first use: the drafter's q rows) never races the zeroing.
template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}
}  // namespace

Spec::Spec(int slots, int rows, int ndraft, int vocab, cudaStream_t s)
    : S_(slots), LR_(rows), ND_(ndraft), V_(vocab), s_(s) {
  const int LR = LR_;
  q_ = dmalloc<float>(size_t(LR) * V_);
  a_temp_ = dmalloc<float>(LR), a_topp_ = dmalloc<float>(LR), a_minp_ = dmalloc<float>(LR);
  s_prob_ = dmalloc<float>(LR), a_topk_ = dmalloc<int>(LR), a_next_ = dmalloc<int>(LR);
  a_nacc_ = dmalloc<int>(LR), a_pst_ = dmalloc<int>(LR + 1), a_qst_ = dmalloc<int>(LR + 1);
  a_dr_ = dmalloc<int>(LR), a_ntok_ = dmalloc<int>(LR), a_seed_ = dmalloc<uint64_t>(LR);
  a_ctr_ = dmalloc<uint64_t>(LR), a_pen_ = dmalloc<PenSeq>(LR);
  qd.assign(S_, QDraw{});
  for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
  if (const char* e = std::getenv(PLUS_ENV("SPEC_TH")); e && *e) {  // P684's thresholds t2, t3, … (rule.th[2 …])
    double t[kSpecRuleMax - 1];
    for (int i = 0; i < kSpecRuleMax - 1; i++) t[i] = rule.th[i + 2];
    parse_list(e, t, kSpecRuleMax - 1);
    for (int i = 0; i < kSpecRuleMax - 1; i++) rule.th[i + 2] = float(t[i]);
  }
}

Spec::~Spec() {
  for (void* p : std::initializer_list<void*>{q_, a_temp_, a_topp_, a_minp_, s_prob_, a_topk_, a_next_, a_nacc_, a_pst_,
                                              a_qst_, a_dr_, a_ntok_, a_seed_, a_ctr_, a_pen_, qs})
    if (p) cudaFree(p);
  for (auto e : ev_) cudaEventDestroy(e);
}

void Spec::qs_alloc() {
  if (!qs) qs = dmalloc<float>(size_t(S_) * ND_ * V_);
}

void Spec::time_round(int B, int M) {
  CUDA_CHECK(cudaEventRecord(ev_[4], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  float ms[4];
  for (int i = 0; i < 4; i++) CUDA_CHECK(cudaEventElapsedTime(&ms[i], ev_[i], ev_[i + 1]));
  stats.ms_verify += ms[0], stats.ms_accept += ms[1], stats.ms_commit += ms[2], stats.ms_draft += ms[3];
  stats.rounds++, stats.seqs += B, stats.rows += M;
}

int Spec::first(SpecSeq& q, float* row) {
  if (q.penal()) {
    PenSeq ps{q.pen, q.rep, q.freq, q.pres};
    const int st[2] = {0, 1};
    CUDA_CHECK(cudaMemcpyAsync(a_pen_, &ps, sizeof ps, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_pst_, st, 8, cudaMemcpyHostToDevice, s_));
    penalize_rows(row, V_, 0, V_, V_, 1, a_pst_, nullptr, nullptr, 1, a_pen_, s_);
  }
  const float t = q.temp, tp = q.top_p, mp = q.min_p;
  const uint64_t sd = q.seed, ct = uint64_t(q.pos);
  CUDA_CHECK(cudaMemcpyAsync(a_temp_, &t, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topp_, &tp, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_minp_, &mp, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topk_, &q.top_k, 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_seed_, &sd, 8, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_ctr_, &ct, 8, cudaMemcpyHostToDevice, s_));
  sample_rows(row, 1, V_, a_temp_, a_topk_, a_topp_, a_minp_, a_seed_, a_ctr_, a_next_, s_prob_, s_);
  int tok = 0;
  CUDA_CHECK(cudaMemcpyAsync(&tok, a_next_, 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  q.last = tok;
  return tok;
}

std::vector<std::vector<int>> Spec::round(const SpecTarget& tg, const std::vector<SpecSeq*>& seqs, bool draft_next,
                                          bool gon, float gate) {
  const int B = int(seqs.size()), V = V_;
  if (B < 1 || B > S_) qlog::fail("spec", "round: %d sequences", B);
  std::vector<int> ids, pos, slot, ss{0}, qst{0}, dr, kv(B), p0(B), nr(B);
  std::vector<float> tmp, tpp, mpp;
  std::vector<int> tpk;
  std::vector<uint64_t> sd, ct;
  std::vector<PenSeq> pen(B);
  std::vector<long> end(B);
  bool sampled = false, penal = false, anyq = false;
  std::vector<char> qp(B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    int k = q.src_ok ? int(q.drafts.size()) : 0;
    // prob drafts drawn from q are verified with that q — all of them: a verify length chosen from their content (a
    // cap at a drafted end token) would bias them; the cap then cuts the emitted tokens only (below), which is lossless.
    // (P684's stopping rule already chose how many there are while drafting: spec.h SpecRule.)
    // Drawn with other parameters than the round's (a changed sequence): none verified.
    const QDraw& w = qd[q.slot];
    qp[b] = k > 0 && w.prob;
    if (qp[b] && !(w.t == q.temp && w.tp == q.top_p && w.mp == q.min_p && w.tk == q.top_k)) k = 0, qp[b] = false;
    anyq |= bool(qp[b]);
    if (q.cap > 0 && !qp[b]) k = std::min(k, q.cap - 1);
    // the gate: conf_j depends on the drafts before j only — the choice for d_s never looks at d_s (a stopping time
    // of the drafts), so it stays exact for drawn drafts. Host fp32 on the same confidences: every rank the same k.
    if (gon && k > 0 && q.conf.size() >= size_t(k)) {
      float pr = 1.f;
      int g = 0;
      while (g < k && (pr *= 1.f / (1.f + std::exp(-q.conf[g]))) >= gate) g++;
      k = g;
    }
    kv[b] = k, p0[b] = q.pos, nr[b] = k + 1;
    for (int j = 0; j <= k; j++) ids.push_back(j ? q.drafts[j - 1] : q.last), pos.push_back(q.pos + j);
    for (int j = 0; j < k; j++) dr.push_back(q.drafts[j]);
    slot.push_back(q.slot);
    ss.push_back(int(ids.size()));
    qst.push_back(int(dr.size()));
    end[b] = q.pos + k + 1;
    tmp.push_back(q.temp), tpp.push_back(q.top_p), mpp.push_back(q.min_p), tpk.push_back(q.top_k);
    sd.push_back(q.seed), ct.push_back(uint64_t(q.pos));
    pen[b] = PenSeq{q.penal() ? q.pen : PenSeen{nullptr, nullptr, nullptr}, q.rep, q.freq, q.pres};
    sampled |= q.temp > 0.f;
    penal |= q.penal();
  }
  const int M = int(ids.size()), ND = int(dr.size());
  if (M > LR_) qlog::fail("spec", "verify of %d rows > %d rows", M, LR_);
  tg.reserve(slot, end);  // (throws: the round did not happen)
  CUDA_CHECK(cudaEventRecord(ev_[0], s_));
  if (penal) {  // the round's `last` counts as generated before its rows are penalised
    std::vector<int> lasts(B);
    for (int b = 0; b < B; b++) lasts[b] = seqs[b]->last;
    CUDA_CHECK(cudaMemcpyAsync(a_pen_, pen.data(), B * sizeof(PenSeq), cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_next_, lasts.data(), B * 4, cudaMemcpyHostToDevice, s_));
    penalty_add(a_pen_, B, nullptr, nullptr, nullptr, a_next_, V, s_);
  }
  float* lg = const_cast<float*>(tg.verify(ids, pos, slot, ss, false));
  CUDA_CHECK(cudaEventRecord(ev_[1], s_));
  CUDA_CHECK(cudaMemcpyAsync(a_pst_, ss.data(), (B + 1) * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_qst_, qst.data(), (B + 1) * 4, cudaMemcpyHostToDevice, s_));
  if (ND) CUDA_CHECK(cudaMemcpyAsync(a_dr_, dr.data(), ND * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_temp_, tmp.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topp_, tpp.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_minp_, mpp.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topk_, tpk.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_seed_, sd.data(), B * 8, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_ctr_, ct.data(), B * 8, cudaMemcpyHostToDevice, s_));
  if (penal) penalize_rows(lg, V, 0, V, V, M, a_pst_, a_qst_, a_dr_, B, a_pen_, s_);
  const float* qrows = q_;
  if (sampled && ND && !anyq) {
    onehot_rows(q_, V, a_dr_, ND, s_);  // greedy drafts: q one-hot at the draft
  } else if (sampled && ND) {  // prob drafts: their own rows (one sequence: in place), one-hot for greedy drafts
    const size_t QB = size_t(ND_) * V;
    if (B == 1) qrows = qs + size_t(seqs[0]->slot) * QB;
    else
      for (int b = 0; b < B; b++) {
        if (!kv[b]) continue;
        float* dst = q_ + size_t(qst[b]) * V;
        if (qp[b])
          CUDA_CHECK(cudaMemcpyAsync(dst, qs + size_t(seqs[b]->slot) * QB, size_t(kv[b]) * V * 4,
                                     cudaMemcpyDeviceToDevice, s_));
        else
          onehot_rows(dst, V, a_dr_ + qst[b], kv[b], s_);
      }
  }
  // (prob drafts: q_min_p = the sequences' min_p, the drafts' draws; a one-hot row stays itself under any truncation)
  spec_accept(lg, a_pst_, qrows, a_qst_, a_dr_, B, V, a_temp_, a_topk_, a_topp_, a_minp_, anyq ? a_minp_ : nullptr,
              a_seed_, a_ctr_, a_nacc_, a_next_, s_);
  std::vector<int> nacc(B), next(B);
  CUDA_CHECK(cudaMemcpyAsync(nacc.data(), a_nacc_, B * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaMemcpyAsync(next.data(), a_next_, B * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaEventRecord(ev_[2], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  std::vector<std::vector<int>> out(B);
  std::vector<int> keep(B), ntok(B);
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    if (nacc[b] < 0 || nacc[b] > kv[b]) qlog::fail("spec", "spec_accept: n_acc %d of %d drafts", nacc[b], kv[b]);
    std::vector<int> t(q.drafts.begin(), q.drafts.begin() + nacc[b]);
    t.push_back(next[b]);
    const int kp = q.cap > 0 ? std::min<int>(q.cap, int(t.size())) : int(t.size());
    t.resize(kp);
    keep[b] = kp, ntok[b] = kp - 1;
    out[b] = t;
    stats.verified += kv[b], stats.accepted += nacc[b], stats.emitted += kp;
  }
  verified = kv;
  if (tg.emitted)
    for (const auto& t : out) tg.emitted(t);
  tg.commit(seqs, p0, nr, keep);
  if (penal) {  // the kept drafts count now; the last emitted token counts with its round
    CUDA_CHECK(cudaMemcpyAsync(a_ntok_, ntok.data(), B * 4, cudaMemcpyHostToDevice, s_));
    penalty_add(a_pen_, B, a_dr_, a_qst_, a_ntok_, nullptr, V, s_);
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *seqs[b];
    q.pos += keep[b];
    q.last = out[b].back();
    q.drafts.clear(), q.conf.clear(), q.qp.clear();
    q.src_ok = true;
  }
  CUDA_CHECK(cudaEventRecord(ev_[3], s_));
  if (draft_next) tg.draft(seqs);
  time_round(B, M);
  return out;
}

// One sequence's round whose drafts are the caller's c_1 … c_k: one target step over [last, c_1 … c_k], every row
// drawn as plain decoding draws that position (sample_rows, the drawn token's position as the Philox counter,
// penalties with the row's copied tokens before it as extras), c_i kept while row i − 1's draw equals it — the tokens
// of plain decoding itself.
std::vector<int> Spec::copy(const SpecTarget& tg, SpecSeq& q, const std::vector<int>& copy, int follow,
                            bool draft_next) {
  const int k = int(copy.size()), M = k + 1, V = V_;
  if (k < 1 || M > LR_ || k > kPenMaxX)
    qlog::fail("spec", "copy round: %d copied tokens (1 … %d)", k, std::min(LR_ - 1, kPenMaxX));
  if (q.cap > 0 && k > q.cap - 1) qlog::fail("spec", "copy round: %d copied tokens, cap %d", k, q.cap);
  std::vector<int> ids(M), pos(M);
  ids[0] = q.last;
  for (int i = 0; i < M; i++) pos[i] = q.pos + i;
  for (int i = 0; i < k; i++) ids[i + 1] = copy[i];
  tg.reserve({q.slot}, {long(q.pos) + M});  // (throws: the round did not happen)
  CUDA_CHECK(cudaEventRecord(ev_[0], s_));
  const bool pen = q.penal();
  if (pen) {
    const PenSeq ps{q.pen, q.rep, q.freq, q.pres};
    CUDA_CHECK(cudaMemcpyAsync(a_pen_, &ps, sizeof ps, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_next_, &q.last, 4, cudaMemcpyHostToDevice, s_));
    penalty_add(a_pen_, 1, nullptr, nullptr, nullptr, a_next_, V, s_);
  }
  float* lg = const_cast<float*>(tg.verify(ids, pos, {q.slot}, {0, M}, true));
  CUDA_CHECK(cudaEventRecord(ev_[1], s_));
  std::vector<float> tmp(M, q.temp), tpp(M, q.top_p), mpp(M, q.min_p);
  std::vector<int> tpk(M, q.top_k), drawn(M);
  std::vector<uint64_t> sd(M, q.seed), ct(M);
  for (int i = 0; i < M; i++) ct[i] = uint64_t(q.pos) + 1 + i;  // row i draws position q.pos + 1 + i
  CUDA_CHECK(cudaMemcpyAsync(a_temp_, tmp.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topp_, tpp.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_minp_, mpp.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_topk_, tpk.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_seed_, sd.data(), M * 8, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(a_ctr_, ct.data(), M * 8, cudaMemcpyHostToDevice, s_));
  if (pen) {
    const int st[2] = {0, M}, qst[2] = {0, k};
    CUDA_CHECK(cudaMemcpyAsync(a_pst_, st, 8, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_qst_, qst, 8, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(a_dr_, copy.data(), k * 4, cudaMemcpyHostToDevice, s_));
    penalize_rows(lg, V, 0, V, V, M, a_pst_, a_qst_, a_dr_, 1, a_pen_, s_);
  }
  sample_rows(lg, M, V, a_temp_, a_topk_, a_topp_, a_minp_, a_seed_, a_ctr_, a_next_, s_prob_, s_);
  CUDA_CHECK(cudaMemcpyAsync(drawn.data(), a_next_, M * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaEventRecord(ev_[2], s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  int nacc = 0;
  while (nacc < k && drawn[nacc] == copy[nacc]) nacc++;
  std::vector<int> t(copy.begin(), copy.begin() + nacc);
  t.push_back(drawn[nacc]);
  const int kp = q.cap > 0 ? std::min<int>(q.cap, int(t.size())) : int(t.size());
  t.resize(kp);
  stats.verified += k, stats.accepted += nacc, stats.emitted += kp;
  verified.assign(1, k);
  if (tg.emitted) tg.emitted(t);
  tg.commit({&q}, {q.pos}, {M}, {kp});
  if (pen && kp > 1) {
    const int nt = kp - 1;
    CUDA_CHECK(cudaMemcpyAsync(a_ntok_, &nt, 4, cudaMemcpyHostToDevice, s_));
    penalty_add(a_pen_, 1, a_dr_, a_qst_, a_ntok_, nullptr, V, s_);
  }
  q.pos += kp;
  q.last = t.back();
  q.drafts.clear(), q.conf.clear(), q.qp.clear();
  q.src_ok = true;
  CUDA_CHECK(cudaEventRecord(ev_[3], s_));
  const bool on = follow >= 0 && nacc == k && kp == M && t.back() == follow;  // the copy goes on: no drafts
  if (draft_next && !on) tg.draft({&q});
  time_round(1, M);
  return t;
}

}  // namespace PLUS_NS
