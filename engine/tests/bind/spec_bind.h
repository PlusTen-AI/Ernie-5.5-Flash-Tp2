// spec_bind.h — the glue every model binding (tests/bind/engine.cpp) had copied around the iface 1 sampling and
// speculative calls (docs/iface.md §1.2): logit rows out, penalty state per slot (pen_begin / pen_add, run()'s DECODE
// rows), a sequence's settings (seq_of), the slots' sequences and caps (spec_round), spec_copy's row clamp, the
// optional older seed streams, and the sampling state of the bindings whose run() draws with kernels/sample directly
// (Samp). Each binding keeps its own engine calls, GIL handling and m.def lines; nothing here takes or releases the GIL
// or changes a token: the bits are the ones each binding made before.
#pragma once
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

#include "core/iface.h"
#include "core/log.h"
#include "core/spec.h"
#include "kernels/sample/sample.h"

namespace PLUS_NS {
namespace spb {

// logit rows [R][V] (device) → a new CUDA fp32 tensor, the copy on the engine's stream and waited for
inline torch::Tensor rows_out(const float* lg, int R, int V, cudaStream_t s) {
  auto out = torch::empty({int64_t(R), int64_t(V)}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  if (R) CUDA_CHECK(cudaMemcpyAsync(out.data_ptr(), lg, size_t(R) * V * 4, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return out;
}

// ---- penalties (kernels/sample: PenSeen per slot) ------------------------------------------------------------------
// Per slot its seen-token state (cnt == nullptr until the slot's first begin), one token upload buffer (grown, never
// shrunk) and one one-sequence penalty_add argument block, both kept from init to close: adding tokens allocates,
// frees and waits for nothing (stream order only — every reader of the counts runs on the same stream).
struct Pens {
  std::vector<PenSeen> slot;
  int V = 0;
  int* tok = nullptr;    // [tok_cap] the uploaded tokens (begin's prompt, add's tokens)
  size_t tok_cap = 0;
  char* arg = nullptr;   // one PenSeq at 0, its token starts [2] at kTs
  static constexpr size_t kTs = 64, kArg = 128;
  static_assert(sizeof(PenSeq) <= kTs, "PenSeq outgrew the argument block");

  void init(int slots, int vocab) {
    V = vocab;
    slot.assign(slots, PenSeen{nullptr, nullptr, nullptr});
    CUDA_CHECK(cudaMalloc(&arg, kArg));
  }
  void free_all() {  // (the caller waited for the stream)
    for (auto& p : slot)
      if (p.cnt) cudaFree(p.cnt), cudaFree(p.ids), cudaFree(p.n);
    slot.clear();
    if (tok) cudaFree(tok);
    if (arg) cudaFree(arg);
    tok = nullptr, tok_cap = 0, arg = nullptr;
  }
  // t on the device (stream s): the upload buffer, grown to max(|t|, 4096) when it is short (cudaFree waits for the
  // device: no earlier reader is cut off)
  const int* put(const std::vector<int>& t, cudaStream_t s) {
    if (t.size() > tok_cap) {
      if (tok) CUDA_CHECK(cudaFree(tok));
      tok_cap = std::max<size_t>(t.size(), 4096);
      CUDA_CHECK(cudaMalloc(&tok, tok_cap * sizeof(int)));
    }
    if (!t.empty()) CUDA_CHECK(cudaMemcpyAsync(tok, t.data(), t.size() * 4, cudaMemcpyHostToDevice, s));
    return tok;
  }
  // pen_begin: the slot's state made at its first use, emptied, the prompt's tokens marked (then waited for)
  void begin(int sl, const std::vector<int>& prompt, cudaStream_t s) {
    PenSeen& p = slot.at(sl);
    if (!p.cnt) {
      CUDA_CHECK(cudaMalloc(&p.cnt, size_t(V) * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(&p.ids, size_t(V) * sizeof(int)));
      CUDA_CHECK(cudaMalloc(&p.n, sizeof(int)));
    }
    penalty_reset(p, V, s);
    put(prompt, s);
    if (!prompt.empty()) penalty_prompt(p, tok, int(prompt.size()), V, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
  }
  // the counts of toks (≥ 1) added to p as generated tokens — queued on s (the host values are staged by the copy)
  void tokens(const PenSeen& p, const std::vector<int>& toks, cudaStream_t s) {
    put(toks, s);
    const PenSeq one{p, 1.f, 0.f, 0.f};
    const int ts[2] = {0, int(toks.size())};
    CUDA_CHECK(cudaMemcpyAsync(arg, &one, sizeof one, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(arg + kTs, ts, sizeof ts, cudaMemcpyHostToDevice, s));
    penalty_add(reinterpret_cast<const PenSeq*>(arg), 1, tok, reinterpret_cast<const int*>(arg + kTs), nullptr, nullptr,
                V, s);
  }
  // pen_add: generated tokens the server put in itself (none before the slot's pen_begin)
  void add(int sl, const std::vector<int>& toks, cudaStream_t s) {
    const PenSeen& p = slot.at(sl);
    if (!p.cnt || toks.empty()) return;
    tokens(p, toks, s);
  }
};

// ---- a sequence's settings (core/spec SpecSeq) -----------------------------------------------------------------------
inline bool penalised(double rep, double freq, double pres) { return rep != 1.0 || freq != 0.0 || pres != 0.0; }
// the slot's settings (pos 0: the caller sets it); a penalised sequence needs the slot's pen_begin (else fail, tag where)
inline SpecSeq seq_of(const Pens& pens, int slot, double temp, int64_t seed, int top_k, double top_p, double min_p,
                      double rep, double freq, double pres, const char* where) {
  SpecSeq q;
  q.slot = slot, q.temp = float(temp), q.seed = uint64_t(seed), q.top_k = top_k, q.top_p = float(top_p);
  q.min_p = float(min_p), q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
  if (penalised(rep, freq, pres)) {
    if (!pens.slot.at(slot).cnt) qlog::fail(where, "slot %d: penalties without pen_begin", slot);
    q.pen = pens.slot[slot];
  }
  return q;
}
// run()'s sequences (core/spec first draws): seq_of each, pos = its ctr (the new token's position)
inline std::vector<SpecSeq> run_seqs(const Pens& pens, const std::vector<int>& slot, const std::vector<double>& temp,
                                     const std::vector<int>& top_k, const std::vector<double>& top_p,
                                     const std::vector<double>& min_p, const std::vector<int64_t>& seed,
                                     const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                                     const std::vector<double>& freq, const std::vector<double>& pres,
                                     const char* where) {
  std::vector<SpecSeq> q;
  for (size_t b = 0; b < slot.size(); b++) {
    q.push_back(seq_of(pens, slot[b], temp[b], seed[b], top_k[b], top_p[b], min_p[b], rep[b], freq[b], pres[b], where));
    q.back().pos = int(ctr[b]);
  }
  return q;
}
// run(DECODE): each penalised sequence's row (its last: the token drawn before) counts as a generated token — before
// the step, so the draw after it sees it
inline void run_counts(Pens& pens, int kind, const std::vector<SpecSeq>& q, const std::vector<int>& ids,
                       const std::vector<int>& ss, cudaStream_t s) {
  if (kind != kDecode) return;
  for (size_t b = 0; b < q.size(); b++)
    if (q[b].penal()) pens.tokens(q[b].pen, {ids[ss[b + 1] - 1]}, s);
}

// ---- the slots' sequences ------------------------------------------------------------------------------------------
inline std::vector<SpecSeq*> seqs_of(std::map<int, SpecSeq>& sq, const std::vector<int>& slots) {
  std::vector<SpecSeq*> v;
  for (int s : slots) {
    auto it = sq.find(s);
    if (it == sq.end()) qlog::fail("spec", "slot %d has no speculative sequence (spec_begin)", s);
    v.push_back(&it->second);
  }
  return v;
}
// spec_round's caps (caps[i]: the most tokens sequence i emits this round, 0 none). kCapsSet: every sequence's cap
// from caps (empty: 0 — no cap), as the round's own; kCapsKeep: empty keeps each sequence's cap from before (spec_cap,
// an earlier round), else one a slot (another count fails)
enum CapRule { kCapsSet, kCapsKeep };
inline std::vector<SpecSeq*> round_seqs(std::map<int, SpecSeq>& sq, const std::vector<int>& slots,
                                        const std::vector<int>& caps, CapRule rule) {
  auto v = seqs_of(sq, slots);
  if (rule == kCapsSet) {
    for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps.empty() ? 0 : caps.at(i);
  } else if (!caps.empty()) {
    if (caps.size() != slots.size()) qlog::fail("spec", "spec_round: %zu caps for %zu slots", caps.size(), slots.size());
    for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps[i];
  }
  return v;
}
// spec_copy's copied tokens: ≤ rows − 1 (a sequence's rows a decode-kind step), ≤ cap − 1 (cap > 0), the verify rows
// inside the context (pos + k ≤ ctx − 2) — for the bindings that clamp (the others give Spec::copy the whole copy)
inline std::vector<int> copy_rows(const std::vector<int>& copy, int rows, int cap, long ctx, int pos) {
  int k = std::min<int>(int(copy.size()), rows - 1);
  if (cap > 0) k = std::min(k, cap - 1);
  k = std::max(0, std::min<int>(k, int(ctx) - 2 - pos));
  return std::vector<int>(copy.begin(), copy.begin() + k);
}

// ---- seed streams ----------------------------------------------------------------------------------------------------
// core/spec's first-draw and accept keys of the engines whose earlier releases keyed them apart (Spec::xr_first /
// xr_acc; the others keep 0: the request's seed itself)
constexpr uint64_t kSeedAcc = 0x9E3779B97F4A7C15ull, kSeedFirst = 0xD1B54A32D192ED03ull;
inline void keyed_streams(Spec& sp) { sp.xr_first = kSeedFirst, sp.xr_acc = kSeedAcc; }

// ---- run() with kernels/sample directly (no core/spec first draw) ---------------------------------------------------
// A step's B sequences, one row each (rows 0 … B − 1): penalties, temperature, min_p, top-k, top-p, key (seed, ctr).
struct Samp {
  int cap = 0;  // sequences a call
  float *temp = nullptr, *top_p = nullptr, *min_p = nullptr, *prob = nullptr;
  int *top_k = nullptr, *tok = nullptr, *start = nullptr;  // start [cap + 1]: 0, 1, …, cap
  uint64_t *seed = nullptr, *ctr = nullptr;
  PenSeq* seqs = nullptr;
  // P811 spec_gumbel (core/spec.h Spec::gumbel — the binding sets both alike): draw() by sample_rows_gumbel (ws: its
  // workspace, made at init when on; trunc: put()'s rows hold a truncated one)
  bool gumbel = false, trunc = false;
  void* gws = nullptr;

  void init(int n) {
    cap = n;
    CUDA_CHECK(cudaMalloc(&temp, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&top_p, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&min_p, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&prob, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&top_k, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&tok, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&start, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&seed, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&ctr, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&seqs, n * sizeof(PenSeq)));
    std::vector<int> st(n + 1);
    for (int i = 0; i <= n; i++) st[i] = i;
    CUDA_CHECK(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
    if (gumbel) CUDA_CHECK(cudaMalloc(&gws, gumbel_ws_bytes(n)));
  }
  void free_all() {
    for (void* p : {(void*)temp, (void*)top_p, (void*)min_p, (void*)prob, (void*)top_k, (void*)tok, (void*)start,
                    (void*)seed, (void*)ctr, (void*)seqs, gws})
      if (p) cudaFree(p);
    *this = Samp{};
  }
  // the B sequences' settings to the device (stream s); a penalised one needs its slot's pen_begin (else fail "run") →
  // whether any is penalised (then seqs [B] is written too)
  bool put(const Pens& pens, const std::vector<int>& slot, const std::vector<double>& t_, const std::vector<int>& k_,
           const std::vector<double>& p_, const std::vector<double>& m_, const std::vector<int64_t>& seed_,
           const std::vector<int64_t>& ctr_, const std::vector<double>& rep, const std::vector<double>& freq,
           const std::vector<double>& pres, cudaStream_t s) {
    const int B = int(slot.size());
    std::vector<float> t(B), tp(B), mp(B);
    std::vector<uint64_t> sd(B), ct(B);
    std::vector<PenSeq> pq(B);
    bool pen = false;
    trunc = false;
    for (int b = 0; b < B; b++) {
      t[b] = float(t_[b]), tp[b] = float(p_[b]), mp[b] = float(m_[b]);
      trunc |= t[b] > 0.f && ((k_[b] > 0 && k_[b] < (1 << 20)) || tp[b] < 1.f || mp[b] > 0.f);  // (conservative: the cut pass runs)
      sd[b] = uint64_t(seed_[b]), ct[b] = uint64_t(ctr_[b]);
      const bool on = penalised(rep[b], freq[b], pres[b]);
      if (on && !pens.slot.at(slot[b]).cnt) qlog::fail("run", "slot %d: penalties without pen_begin", slot[b]);
      pq[b] = PenSeq{on ? pens.slot[slot[b]] : PenSeen{nullptr, nullptr, nullptr}, float(rep[b]), float(freq[b]),
                     float(pres[b])};
      pen |= on;
    }
    CUDA_CHECK(cudaMemcpyAsync(temp, t.data(), B * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(top_p, tp.data(), B * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(min_p, mp.data(), B * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(top_k, k_.data(), B * 4, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(seed, sd.data(), B * 8, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(ctr, ct.data(), B * 8, cudaMemcpyHostToDevice, s));
    if (pen) CUDA_CHECK(cudaMemcpyAsync(seqs, pq.data(), B * sizeof(PenSeq), cudaMemcpyHostToDevice, s));
    return pen;
  }
  // full rows lg [B][V] (after put): penalised in place (pen), drawn, the drawn tokens counted (pen) → the tokens (host;
  // waited for)
  std::vector<int> draw(float* lg, int B, int V, bool pen, cudaStream_t s) {
    if (pen) penalize_rows(lg, V, 0, V, V, B, start, nullptr, nullptr, B, seqs, s);
    if (gumbel) sample_rows_gumbel(lg, B, V, temp, top_k, top_p, min_p, seed, ctr, tok, trunc, gws, s);  // P811
    else sample_rows(lg, B, V, temp, top_k, top_p, min_p, seed, ctr, tok, prob, s);
    return counted(B, V, pen, s);
  }
  // after a draw into tok: the drawn tokens counted (pen) → the tokens (host; waited for)
  std::vector<int> counted(int B, int V, bool pen, cudaStream_t s) {
    if (pen) penalty_add(seqs, B, tok, start, nullptr, nullptr, V, s);
    std::vector<int> out(B);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), tok, B * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return out;
  }
};

}  // namespace spb
}  // namespace PLUS_NS
