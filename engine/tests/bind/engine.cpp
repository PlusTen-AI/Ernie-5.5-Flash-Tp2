// Binding of the whole engine (engine/src) to the fixed engine interface, iface 1 (docs/iface.md: init(cfg) → facts,
// fill / step / run by kind, draft_init, spec_*, shared checkpoint buffers, the pool's books), plus the ERNIE tests'
// own calls (draft_at, spec_depth / spec_gate / spec_cap, spec_commit / spec_logits, taps, …). Built by the server and
// the tests (tests/ext.py, family "engine": every source under src/). Every rank makes the same calls (the server
// mirrors rank 0's to rank 1, positional arguments only); the tokens rank 0 returns are the ones the server uses.
//
// Kind → kernels (iface 1 §1.3; core/step_kind.h): PROMPT, LAST, INJECT → the prefill kernels (a prompt's last row too,
// 1 row included: the 2026-11-28 prefill rule, P2014 — chunk- and checkpoint-invariant; several sequences in one fill or
// LAST step, server.prefill_pack: each row the bits it gets alone); DECODE, VERIFY → the decode kernels (a verify step
// of any size keeps the decode bits).
//
// What ERNIE 0.7.0's own scheduler did around the engine and the common server does not, kept here in the same order
// (every rank alike), so the engine sees the calls 0.7.0 made:
//   - DSpark depth: an anchor at position p drafts max(1, min(block, ctx − p)) rows (spec_begin; after a round or a
//     copy round whose next block would pass the context's end, the next drafts are made after it at that depth;
//     spec_draft near the end) — block, the verify gate and P805's cost tables come from draft_init's args
//     (server/model.py draft_args); the tables go in after kv_pool_init's warm-up and pool (0.7.0's order).
//   - spec_last: the new last token's drafts are drawn again at once (0.7.0's _redraft).
// The round loop is core/spec's Spec (g_spec) on the engine's target (reserve, verify, commit, drafts, verify lengths);
// checkpoints and the pool's books are core/cache's (Engine::cache_), one to one.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "core/iface.h"
#include "core/log.h"
#include "kernels/dspark/dspark.h"
#include "kernels/sample/sample.h"
#include "model/model.h"
#include "model/patches.h"
#include "iface_bind.h"
#include "lp_bind.h"

namespace {
std::unique_ptr<e55::Engine> g_e;
std::unique_ptr<e55::Spec> g_spec;  // the round loop (draft_init / dspark_init)
e55::SpecTarget g_tg;

// ---- sampling state --------------------------------------------------------------------------------------------
struct Samp {
  int cap = 0;  // sequences per call
  float *temp = nullptr, *top_p = nullptr, *min_p = nullptr, *prob = nullptr;
  int *top_k = nullptr, *tok = nullptr, *start = nullptr, *ids = nullptr;
  uint64_t *seed = nullptr, *ctr = nullptr;
  e55::PenSeq* seqs = nullptr;
  int ids_cap = 0;
};
Samp g_s;
std::vector<e55::PenSeen> g_pen;  // per slot; cnt == nullptr until the slot's first pen_begin

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

void samp_init(int cap) {
  g_s.cap = cap;
  g_s.temp = dalloc<float>(cap), g_s.top_p = dalloc<float>(cap), g_s.min_p = dalloc<float>(cap);
  g_s.prob = dalloc<float>(cap);
  g_s.top_k = dalloc<int>(cap), g_s.tok = dalloc<int>(cap), g_s.start = dalloc<int>(cap + 1);
  g_s.seed = dalloc<uint64_t>(cap), g_s.ctr = dalloc<uint64_t>(cap);
  g_s.seqs = dalloc<e55::PenSeq>(cap);
  std::vector<int> st(cap + 1);
  for (int i = 0; i <= cap; i++) st[i] = i;
  CUDA_CHECK(cudaMemcpy(g_s.start, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
}
void samp_free() {
  for (void* p : {(void*)g_s.temp, (void*)g_s.top_p, (void*)g_s.min_p, (void*)g_s.prob, (void*)g_s.top_k,
                  (void*)g_s.tok, (void*)g_s.start, (void*)g_s.ids, (void*)g_s.seed, (void*)g_s.ctr, (void*)g_s.seqs})
    cudaFree(p);
  for (auto& p : g_pen) cudaFree(p.cnt), cudaFree(p.ids), cudaFree(p.n);
  g_pen.clear();
  g_s = Samp{};
}
// device copy of host ids (grows)
const int* dev_ids(const std::vector<int>& v, cudaStream_t s) {
  if (int(v.size()) > g_s.ids_cap) {
    cudaFree(g_s.ids);
    g_s.ids_cap = std::max<int>(v.size(), 4096);
    g_s.ids = dalloc<int>(g_s.ids_cap);
  }
  CUDA_CHECK(cudaMemcpyAsync(g_s.ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice, s));
  return g_s.ids;
}

// ---- calls -----------------------------------------------------------------------------------------------------
// P125 warm_up: a prefill chunk at this position too (DSA rows with ≥ 65,536 candidates take P2100's select, whose
// workspace grows with the rows per pass)
constexpr int kWarmLong = 65536;
// pool_warm (P125 kv_pool, the server): the pool starts with only the warm-up's room (kv_pool_init sizes it after the
// warm-up); false: every slot's ctx positions, as the per-slot caches were (tests)
void init_(const std::string& model, const std::string& table, int rank, const std::string& head_ip, int slots, int ctx,
           int max_rows, int logit_rows, int port, bool pool_warm) {
  e55::EngineCfg c;
  c.model_dir = model, c.table = table, c.rank = rank, c.head_ip = head_ip, c.slots = slots, c.ctx = ctx;
  c.max_rows = max_rows, c.logit_rows = std::max(logit_rows, slots), c.port = port;
  if (pool_warm) {  // warm_up(): slot 0's rows (the others' fewer); with ctx past kWarmLong, its long chunk
    c.pool_tokens = c.max_rows + 2 * c.logit_rows + 128;
    if (ctx > kWarmLong + c.max_rows) c.pool_tokens = std::max(c.pool_tokens, (kWarmLong + c.max_rows + 64) / slots + 1);
  }
  g_e = std::make_unique<e55::Engine>(c);
  samp_init(c.logit_rows);
  g_pen.assign(slots, e55::PenSeen{nullptr, nullptr, nullptr});
}
void engine_close() {
  if (g_e) cudaStreamSynchronize(g_e->stream());
  samp_free();
  g_tg = e55::SpecTarget{};
  g_spec.reset();
  g_e.reset();
}

// prefill: the step's kind (core/step_kind.h) — true for a prompt chunk (the prompt's last chunk, a forced-token
// injection), false (default) for decode rows; the caller says it, the engine never infers it from M
torch::Tensor step_(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows, bool prefill) {
  const float* lg = g_e->step(ids, pos, slot, seq_start, all_logits, rows, true, prefill);
  const int R = g_e->logit_rows_last();
  auto out = torch::empty({R, e55::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  cudaMemcpyAsync(out.data_ptr<float>(), lg, size_t(R) * e55::kVocab * 4, cudaMemcpyDeviceToDevice, g_e->stream());
  cudaStreamSynchronize(g_e->stream());
  return out;
}

// A step that only fills caches (a prompt chunk before its last): the logits of its last rows are not used. Always
// prefill kind (core/step_kind.h).
void fill_(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
           const std::vector<int>& seq_start) {
  g_e->step(ids, pos, slot, seq_start, false, {}, true, true);
}

// A step, then one token per sequence from its last row. Per sequence b: temp (0 = greedy), top_k (0 = off), top_p,
// min_p, seed and ctr (Philox counter: the caller passes the new token's position, so a token never depends on
// batching), penalties (rep, freq, pres; (1, 0, 0) = off — a penalised sequence needs pen_begin first, its sampled
// token is counted here). prefill: the step's kind, as step() (the prompt's last chunk: true; decode: false).
// Returns the tokens (host).
std::vector<int> run_(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                      const std::vector<int>& seq_start, const std::vector<double>& temp, const std::vector<int>& top_k,
                      const std::vector<double>& top_p, const std::vector<double>& min_p,
                      const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                      const std::vector<double>& freq, const std::vector<double>& pres, bool prefill) {
  const int B = int(slot.size());
  if (B > g_s.cap) qlog::fail("run", "%d sequences > %d", B, g_s.cap);
  cudaStream_t s = g_e->stream();
  // P800 sparse_wire: when every sequence's settings allow it (sparse_ok), sample from both vocab halves' top-64
  // records instead of all-gathered full rows — the same tokens; the halves are penalised in place first
  bool sp = e55::patch::on(e55::patch::sparse_wire);
  for (int b = 0; b < B && sp; b++) sp = e55::sparse_ok(float(temp[b]), top_k[b], float(top_p[b]), e55::kVocab);
  float* lg = const_cast<float*>(g_e->step(ids, pos, slot, seq_start, false, {}, !sp, prefill));
  std::vector<float> t(B), tp(B), mp(B);
  std::vector<uint64_t> sd(B), ct(B);
  std::vector<e55::PenSeq> pq(B);
  bool pen = false;
  for (int b = 0; b < B; b++) {
    t[b] = float(temp[b]), tp[b] = float(top_p[b]), mp[b] = float(min_p[b]);
    sd[b] = uint64_t(seed[b]), ct[b] = uint64_t(ctr[b]);
    const bool on = rep[b] != 1.0 || freq[b] != 0.0 || pres[b] != 0.0;
    if (on && !g_pen.at(slot[b]).cnt) qlog::fail("run", "slot %d: penalties without pen_begin", slot[b]);
    pq[b] = e55::PenSeq{on ? g_pen[slot[b]] : e55::PenSeen{nullptr, nullptr, nullptr}, float(rep[b]), float(freq[b]),
                        float(pres[b])};
    pen |= on;
  }
  CUDA_CHECK(cudaMemcpyAsync(g_s.temp, t.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.top_p, tp.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.min_p, mp.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.top_k, top_k.data(), B * 4, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.seed, sd.data(), B * 8, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(g_s.ctr, ct.data(), B * 8, cudaMemcpyHostToDevice, s));
  if (pen) {
    CUDA_CHECK(cudaMemcpyAsync(g_s.seqs, pq.data(), B * sizeof(e55::PenSeq), cudaMemcpyHostToDevice, s));
    if (sp)  // this rank's half (ids rank·Vh …): the same values as on the full rows
      e55::penalize_rows(lg, e55::kVocabHalf, g_e->rank() * e55::kVocabHalf, e55::kVocabHalf, e55::kVocab, B, g_s.start,
                         nullptr, nullptr, B, g_s.seqs, s);
    else
      e55::penalize_rows(lg, e55::kVocab, 0, e55::kVocab, e55::kVocab, B, g_s.start, nullptr, nullptr, B, g_s.seqs, s);
  }
  std::vector<int> out(B);
  if (sp) {
    e55::sample_rows_sparse(g_e->sparse_cands(), B, B, e55::kVocab, g_s.temp, g_s.top_k, g_s.top_p, g_s.min_p,
                            g_s.seed, g_s.ctr, g_s.tok, g_s.prob, s);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), g_s.tok, B * 4, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    // kSparseDense: a NaN / inf in a half — the full rows (both ranks hold the same records: the same decision)
    if (std::find(out.begin(), out.end(), e55::kSparseDense) == out.end()) {
      if (pen) e55::penalty_add(g_s.seqs, B, g_s.tok, g_s.start, nullptr, nullptr, e55::kVocab, s);  // before the next step
      return out;
    }
    lg = const_cast<float*>(g_e->gather_logits());
  }
  e55::sample_rows(lg, B, e55::kVocab, g_s.temp, g_s.top_k, g_s.top_p, g_s.min_p, g_s.seed, g_s.ctr, g_s.tok,
                   g_s.prob, s);
  if (pen) e55::penalty_add(g_s.seqs, B, g_s.tok, g_s.start, nullptr, nullptr, e55::kVocab, s);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), g_s.tok, B * 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return out;
}

// Penalty state of a slot: the prompt's tokens marked, no generated tokens yet (the slot's request is penalised).
void pen_begin(int slot, const std::vector<int>& prompt) {
  auto& p = g_pen.at(slot);
  if (!p.cnt) p = e55::PenSeen{dalloc<uint32_t>(e55::kVocab), dalloc<int>(e55::kVocab), dalloc<int>(1)};
  cudaStream_t s = g_e->stream();
  e55::penalty_reset(p, e55::kVocab, s);
  if (!prompt.empty()) e55::penalty_prompt(p, dev_ids(prompt, s), int(prompt.size()), e55::kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
}
// Generated tokens the server put in itself (a forced </think>, tool_choice's forced call start) count as generated.
void pen_add(int slot, const std::vector<int>& toks) {
  auto& p = g_pen.at(slot);
  if (!p.cnt || toks.empty()) return;
  cudaStream_t s = g_e->stream();
  e55::PenSeq q{p, 1.f, 0.f, 0.f};
  e55::PenSeq* dq = dalloc<e55::PenSeq>(1);
  int* st = dalloc<int>(2);
  const int h[2] = {0, int(toks.size())};
  CUDA_CHECK(cudaMemcpyAsync(dq, &q, sizeof q, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(st, h, 8, cudaMemcpyHostToDevice, s));
  e55::penalty_add(dq, 1, dev_ids(toks, s), st, nullptr, nullptr, e55::kVocab, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaFree(dq), cudaFree(st);
}

// ---- DSpark speculative decoding (model/dspark.cc; core/spec.h SpecSeq, Spec) -----------------------------------
// The server's calls (iface 1): draft_init once after init; per request: (pen_begin if penalised), the prompt through
// fill / step, spec_begin (first token from the last step's logits row, then drafts), then spec_round over the slots
// decoding together (returns each slot's emitted tokens), spec_copy rounds, spec_last; reset as before. Tests also set
// spec_depth / spec_gate / spec_cap directly. Every rank makes the same calls (the drafts and accept decisions are the
// same bits on both).
std::map<int, e55::SpecSeq> g_sq;  // per slot

// the draft and the round loop on its target (the drafter's sampled q rows: g_spec->qs)
void dspark_init() {
  g_e->dspark_init();
  if (g_spec) return;
  g_spec = std::make_unique<e55::Spec>(g_e->cfg().slots, g_e->cfg().logit_rows, e55::kDspMaxN, e55::kVocab,
                                       g_e->stream());
  g_spec->qs_alloc();
  g_e->spec = g_spec.get();
  g_tg = g_e->target();
}

// iface 1 draft_init's args (server/model.py draft_args — 0.7.0's scheduler settings): block (drafts a round, 1 … 15),
// gate (P803: > 0 the confidence gate, < 0 P805's cost choice, 0 off), cost / round_cost / rmax (P805's tables; empty:
// none). The tables wait for kv_pool_init's warm-up and pool (0.7.0 set them in the scheduler, after both).
int g_block = 0;
double g_gate = 0.0;
std::vector<float> g_cost, g_rcost;
int g_rmax = 0;
bool g_tables = false;  // tables still to put in (spec_round_cost: a collective, both ranks at the same call)
void tables_in() {
  if (!g_tables) return;
  g_tables = false;
  g_e->spec_round_cost(g_rcost, g_rmax);
  g_e->spec_cost(g_cost);
}
// the drafts an anchor at position p makes: the block, fewer near the slot's end (0.7.0 scheduler _depth)
int depth_at(long p) { return int(std::max<long>(1, std::min<long>(g_block, long(g_e->cfg().ctx) - p))); }
std::vector<e55::SpecSeq*> seqs_of(const std::vector<int>& slots) {
  std::vector<e55::SpecSeq*> v;
  for (int s : slots) {
    auto it = g_sq.find(s);
    if (it == g_sq.end()) qlog::fail("spec", "slot %d has no speculative sequence (spec_begin)", s);
    v.push_back(&it->second);
  }
  return v;
}
// lrow: the row of this sequence in the last step's logits; depth: its drafts; gate: P803's verify gate (model.h)
int spec_begin_(int slot, int depth, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p,
                double rep, double freq, double pres, double gate, bool draft) {
  e55::SpecSeq q;
  q.slot = slot, q.temp = float(temp), q.seed = uint64_t(seed), q.top_k = top_k;
  q.top_p = float(top_p), q.min_p = float(min_p), q.rep = float(rep), q.freq = float(freq), q.pres = float(pres);
  if (rep != 1.0 || freq != 0.0 || pres != 0.0) {
    if (!g_pen.at(slot).cnt) qlog::fail("spec", "slot %d: penalties without pen_begin", slot);
    q.pen = g_pen[slot];
  }
  g_e->set_depth(slot, depth), g_e->set_gate(slot, float(gate));
  g_sq[slot] = q;
  e55::SpecSeq& r = g_sq[slot];
  int R = 0;
  float* row = const_cast<float*>(g_e->spec_logits(&R));  // the last step's rows (Spec::first may penalise in place)
  if (lrow < 0 || lrow >= R) qlog::fail("spec", "spec_begin: logits row %d of %d", lrow, R);
  r.pos = g_e->history(slot);  // (the first token's position: its Philox counter)
  const int tok = g_spec->first(r, row + size_t(lrow) * e55::kVocab);
  if (draft) g_e->spec_draft({&r});
  return tok;
}
// caps (optional, one per slot): the most tokens each sequence may emit this round (as spec_cap; kept for later rounds)
std::vector<std::vector<int>> spec_round_(const std::vector<int>& slots, bool draft_next,
                                          const std::vector<int>& caps) {
  auto v = seqs_of(slots);
  if (!caps.empty()) {
    if (caps.size() != slots.size()) qlog::fail("spec", "spec_round: %zu caps for %zu slots", caps.size(), slots.size());
    for (size_t i = 0; i < v.size(); i++) v[i]->cap = caps[i];
  }
  return g_spec->round(g_tg, v, draft_next, false, 0.f);  // (the verify lengths: the target's, P803 / P804 / P805)
}
// P168 copy rounds (server/copy.py): slot's round verifying `copy` in place of its drafts, at most cap tokens (0: no
// cap; kept for later rounds as spec_round's caps) → the emitted tokens. follow ≥ 0: the token after `copy` in the
// source — when every copied token and then it come out, no DSpark drafts are made (spec_drafts empty: the caller
// copies again or calls spec_draft before a DSpark round)
std::vector<int> spec_copy_(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  if (!e55::patch::on(e55::patch::copy_draft)) qlog::fail("spec", "spec_copy with P168 copy_draft off");
  auto v = seqs_of({slot});
  v[0]->cap = cap;
  return g_spec->copy(g_tg, *v[0], copy, follow, draft_next);
}
void spec_commit(const std::vector<int>& keep) { g_e->spec_commit(keep); }
torch::Tensor spec_logits() {
  int R = 0;
  const float* lg = g_e->spec_logits(&R);
  auto out = torch::empty({R, e55::kVocab}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  cudaMemcpyAsync(out.data_ptr<float>(), lg, size_t(R) * e55::kVocab * 4, cudaMemcpyDeviceToDevice, g_e->stream());
  cudaStreamSynchronize(g_e->stream());
  return out;
}
// (ms_verify without the draft's context rows, ms_ctx: those — the model's split of Spec's ms_verify)
std::map<std::string, double> spec_stats(bool reset) {
  if (!g_spec) return {};
  const e55::SpecStats s = g_spec->stats;
  if (reset) g_spec->stats = e55::SpecStats{};
  const double ctx = g_e->ms_ctx(reset);
  return {{"ms_verify", s.ms_verify - ctx}, {"ms_ctx", ctx}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit},
          {"ms_draft", s.ms_draft}, {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)}, {"rows", double(s.rows)},
          {"verified", double(s.verified)}, {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
}
void dspark_ctx(int slot, torch::Tensor aux, const std::vector<int>& pos) {
  TORCH_CHECK(aux.is_cuda() && aux.dtype() == torch::kBFloat16 && aux.is_contiguous() && aux.dim() == 2 &&
              aux.size(0) == int64_t(pos.size()) && aux.size(1) == e55::kDspAux, "aux: cuda bf16 [K, 12288]");
  cudaDeviceSynchronize();
  g_e->dspark_ctx(slot, reinterpret_cast<const e55::bf16*>(aux.data_ptr()), pos);
}
std::pair<std::vector<double>, long> expert_take() {
  long n = 0;
  auto v = g_e->expert_take(&n);
  return {v, n};
}

void sync_mode(int m) { e55::set_sync_mode(m); }
void sync_device() {  // the queued GPU work done (server.prefill_marks)
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) qlog::fail("engine", "sync: %s", cudaGetErrorString(e));
}
// (stage, model.cc line, ms, count) since the last call (sync mode 2)
std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : e55::prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}
void reset(int slot) {  // (the engine drops the slot's checkpoints with its caches)
  g_sq.erase(slot);
  g_e->reset(slot);
}
int history(int slot) { return g_e->history(slot); }
// ---- P125 kv_pool -----------------------------------------------------------------------------------------------
// warm_up: the server's paths once each before the pool takes the room left, so whatever they allocate lazily (kernel
// modules, NCCL / RDMA connections, the kernels' own workspaces, penalty state, id buffers) comes out of that room now,
// not out of the reserve later: (ctx past 65,536 + max_rows: a prefill chunk at position 65,536 on zero caches —
// P2100's long-context select), a 100-row step, a prefill chunk (max_rows rows), decode through run() greedy with
// penalties (P800's sparse sampling) and sampled (full rows), a logit_rows-row all-logits step, every slot decoding
// together, and with DSpark a greedy and a sampled round over every slot. Every slot is reset at the end. Same calls on
// every rank (the server mirrors kv_pool_init).
void warm_up() {
  const e55::EngineCfg& c = g_e->cfg();
  const int S = c.slots, LR = c.logit_rows, R = std::max(1, std::min(c.max_rows, c.ctx - 2 * LR - 64));
  auto ids = [](int n, int o) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = 1000 + int((long(o + i) * 7919) % 90000);
    return v;
  };
  auto seq = [](int a, int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = a + i;
    return v;
  };
  for (int s = 0; s < S; s++) reset(s), pen_begin(s, {});
  dev_ids(std::vector<int>(std::max(c.ctx, 4096)), g_e->stream());  // pen_begin's prompt copies (≤ ctx ids)
  if (c.ctx > kWarmLong + c.max_rows) {  // first, on caches still all zero (finite inputs; the output is dropped)
    g_e->set_history(0, kWarmLong);
    fill_(ids(c.max_rows, 0), seq(kWarmLong, c.max_rows), {0}, {0, c.max_rows});
    reset(0);
  }
  const int m = std::min(100, R);
  fill_(ids(m, 0), seq(0, m), {0}, {0, m});
  reset(0);
  fill_(ids(R, 0), seq(0, R), {0}, {0, R});
  int p = R;
  int t = run_({ids(1, p)[0]}, {p}, {0}, {0, 1}, {0.0}, {0}, {1.0}, {0.0}, {1}, {p + 1}, {1.1}, {0.0}, {0.0}, false)[0];
  p++;
  t = run_({t}, {p}, {0}, {0, 1}, {1.0}, {0}, {1.0}, {0.0}, {2}, {p + 1}, {1.0}, {0.0}, {0.0}, false)[0];
  p++;
  const int v = std::min(LR, R);
  g_e->step(ids(v, p), seq(p, v), {0}, {0, v}, true);  // (decode kind: the verify-size kernels, ≤ logit_rows rows)
  p += v;
  std::vector<int> tk(S), ps(S), sl(S), st(S + 1);
  for (int s = 0; s < S; s++) tk[s] = 1000 + s, ps[s] = s ? 0 : p, sl[s] = s, st[s + 1] = s + 1;
  g_e->step(tk, ps, sl, st, false);  // (gathered rows: spec_begin samples its first token from them; decode kind: it
                                     // mixes slot 0's next row with the other slots' first rows)
  if (g_e->dspark() && LR >= 2 * S) {  // (a round verifies 1 + depth rows a sequence)
    const int depth = std::min(15, LR / S - 1);
    for (int s = 0; s < S; s++) spec_begin_(s, depth, 0.0, s + 1, s, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, true);
    std::vector<int> all(S);
    for (int s = 0; s < S; s++) all[s] = s;
    spec_round_(all, true, {});
    for (int s = 0; s < S; s++) g_sq.at(s).temp = 0.8f;
    spec_round_(all, false, {});
  }
  for (int s = 0; s < S; s++) reset(s);
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
}
// both ranks: (warm: warm_up() first) then the pool to the room left (Engine::kv_pool_init) → its chunks (0: P125 off)
size_t kv_pool_init(double reserve_gib, double max_gib, bool warm) {
  if (!g_e->kv_pool()) return 0;
  if (warm) warm_up();
  const size_t n = g_e->kv_pool_init(reserve_gib, max_gib);
  tables_in();  // P805's tables (0.7.0: the scheduler's, after the pool)
  return n;
}

// ---- iface 1 calls (docs/iface.md §1.2) -------------------------------------------------------------------------
bool kind_prefill(int kind) {  // the kind table at the top
  return kind == e55::kPrompt || kind == e55::kLast || kind == e55::kInject;
}
py::dict init(const py::dict& cfg) {
  const e55::ifb::Cfg c = e55::ifb::read_cfg(cfg);  // (cfg.draft: DSpark is made by draft_init; links: world 2 only)
  if (c.world != 2) qlog::fail("engine", "world %d: this engine is built for 2 ranks (server/model.py WORLDS)", c.world);
  {
    py::gil_scoped_release nogil;
    init_(c.model, c.table, c.rank, c.head_ip, c.slots, int(c.ctx), c.max_rows, c.logit_rows, c.port, c.pool);
  }
  // verify rows of one sequence: a copy round's (decode.copy_rows ≤ 64; a DSpark round's ≤ 16); drafts: DSpark's most
  return e55::ifb::facts(c.world, e55::kVocab, 64, 15);
}
void fill(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& seq_start, const std::vector<int>& nxt) {
  (void)nxt;  // (the draft's context rows are written by the step itself)
  e55::ifb::check_kind(kind, e55::ifb::kFillKinds, "fill");
  fill_(ids, pos, slot, seq_start);
}
// *opt* server.checkpoint_inside: fill of one sequence that also saves its state at `at` (rounded down to the HCA
// groups, inside its rows) into checkpoint buffer id → the position saved, or −1 (buffer id empty — also when the fill
// throws, e.g. KV pool full: the server's books count it free)
long fill_ckpt(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
               const std::vector<int>& seq_start, const std::vector<int>& nxt, long at, int id) {
  (void)nxt;
  e55::ifb::check_kind(kind, e55::ifb::kFillKinds, "fill_ckpt");
  g_e->ckpt_inside(slot.size() == 1 ? slot[0] : -1, at, id);
  try {
    fill_(ids, pos, slot, seq_start);
  } catch (...) {
    g_e->ckpt_drop(id);
    throw;
  }
  return g_e->ckpt_inside_done();
}
torch::Tensor step(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows) {
  e55::ifb::check_kind(kind, e55::ifb::kStepKinds, "step");
  return step_(ids, pos, slot, seq_start, all_logits, rows, kind_prefill(kind));
}
std::vector<int> run(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& seq_start, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p,
                     const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                     const std::vector<double>& freq, const std::vector<double>& pres) {
  e55::ifb::check_kind(kind, e55::ifb::kRunKinds, "run");
  return run_(ids, pos, slot, seq_start, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres, kind_prefill(kind));
}
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (kind != "dspark") qlog::fail("engine", "drafter %s (this engine: dspark)", kind.c_str());
  g_block = args.contains("block") ? args["block"].cast<int>() : 7;
  if (g_block < 1 || g_block > 15) qlog::fail("engine", "draft block %d (1 … 15)", g_block);
  g_gate = args.contains("gate") ? args["gate"].cast<double>() : 0.0;
  g_cost = args.contains("cost") ? args["cost"].cast<std::vector<float>>() : std::vector<float>{};
  g_rcost = args.contains("round_cost") ? args["round_cost"].cast<std::vector<float>>() : std::vector<float>{};
  g_rmax = args.contains("rmax") ? args["rmax"].cast<int>() : 0;
  g_tables = !g_rcost.empty() || !g_cost.empty();
  {
    py::gil_scoped_release nogil;
    dspark_init();
    if (!g_e->kv_pool()) tables_in();  // (no kv_pool_init will come)
  }
  py::dict f;
  f["drafts"] = g_block;
  return f;
}
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  tables_in();
  return spec_begin_(slot, depth_at(g_e->history(slot)), temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres,
                     g_gate, draft);
}
// near a slot's end (the next block would pass ctx) the anchor drafts fewer rows (0.7.0: a copy that went on made no
// drafts, its first ones from here)
void spec_draft(const std::vector<int>& slots) {
  auto v = seqs_of(slots);
  for (auto* q : v)
    if (long(q->pos) + g_block > g_e->cfg().ctx) g_e->set_depth(q->slot, depth_at(q->pos));
  g_e->spec_draft(v);
}
// caps[i] (≥ 1): sequence i emits at most caps[i] tokens. When every sequence's next block stays inside the context
// the round drafts the next round itself; else after it, each at its new anchor's depth (0.7.0's room rule)
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = seqs_of(slots);
  const long ctx = g_e->cfg().ctx;
  std::vector<long> p(v.size());
  bool room = true;
  for (size_t i = 0; i < v.size(); i++) {
    p[i] = v[i]->pos;
    const long c = i < caps.size() ? caps[i] : v[i]->cap > 0 ? v[i]->cap : g_block + 1;
    room = room && p[i] + c + g_block <= ctx;
  }
  auto outs = spec_round_(slots, draft_next && room, caps);
  if (draft_next && !room) {
    for (size_t i = 0; i < v.size(); i++) g_e->set_depth(v[i]->slot, depth_at(p[i] + long(outs[i].size())));
    g_e->spec_draft(v);
  }
  return outs;
}
std::vector<int> spec_copy(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  auto v = seqs_of({slot});
  const long p = v[0]->pos, k = long(copy.size());
  const bool room = p + k + 1 + g_block <= g_e->cfg().ctx;
  auto toks = spec_copy_(slot, copy, cap, follow, draft_next && room);
  const bool go = follow >= 0 && long(toks.size()) == k + 1 && toks.back() == follow;
  if (draft_next && !room && !go) {
    g_e->set_depth(slot, depth_at(p + long(toks.size())));
    g_e->spec_draft(v);
  }
  return toks;
}
// *opt* decode.copy_shared (P168 copy drafts in shared rounds): spec_round with copies[i] (not empty) verified in place
// of sequence i's drafts — under the round's accept as a greedy draft (a one-hot q: greedy sequences keep plain
// decoding's tokens, sampled ones its distribution), no confidences (the verify-length rule takes them whole,
// ≤ cap − 1); the round drafts every sequence's next drafts as spec_round does
std::vector<std::vector<int>> spec_round_copy(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps,
                                              const std::vector<std::vector<int>>& copies) {
  if (!e55::patch::on(e55::patch::copy_draft)) qlog::fail("spec", "spec_round_copy with P168 copy_draft off");
  if (copies.size() != slots.size()) qlog::fail("spec", "spec_round_copy: %zu copies for %zu slots", copies.size(), slots.size());
  auto v = seqs_of(slots);
  long rows = 0;
  for (size_t i = 0; i < v.size(); i++) {
    e55::SpecSeq& q = *v[i];
    if (!copies[i].empty()) {
      if (g_spec->gm_on(q.slot)) qlog::fail("spec", "spec_round_copy: slot %d is constrained (P808)", q.slot);
      if (i < caps.size() && caps[i] > 0 && int(copies[i].size()) > caps[i] - 1)
        qlog::fail("spec", "spec_round_copy: %zu copied tokens, cap %d", copies[i].size(), caps[i]);
      q.drafts = copies[i], q.conf.clear(), q.qp.clear(), q.src_ok = true;
      g_spec->qd.at(q.slot) = e55::Spec::QDraw{};  // (one-hot q: not drawn)
    }
    rows += 1 + long(q.drafts.size());
  }
  if (rows > g_e->cfg().logit_rows) qlog::fail("spec", "spec_round_copy: %ld rows > logit_rows %d", rows, g_e->cfg().logit_rows);
  if (!caps.empty()) return spec_round(slots, draft_next, caps);
  std::vector<int> c(v.size());  // (no caps — tests: each sequence's rows, so the room rule sees a copy's)
  for (size_t i = 0; i < v.size(); i++) c[i] = copies[i].empty() ? g_block + 1 : int(copies[i].size()) + 1;
  auto out = spec_round(slots, draft_next, c);
  for (auto* q : v) q->cap = 0;  // (these caps were the rows only: later rounds uncapped, as before)
  return out;
}
// the server put tok in place of the last token: the drafts are drawn again from it (0.7.0's _redraft)
void spec_last(int slot, int tok) {
  auto v = seqs_of({slot});
  v[0]->last = tok;
  g_e->spec_draft(v);
}

// P146 checkpoints (core/cache.h): a restored or shared slot's speculative sequence starts again
long ckpt_restore(int slot, int id) {
  g_sq.erase(slot);
  return g_e->ckpt_restore(slot, id);
}
long ckpt_share(int dst, int id) {
  g_sq.erase(dst);
  return g_e->ckpt_share(dst, id);
}

void set_taps(const std::vector<int>& rows) { g_e->set_taps(rows); }
// (resid [Ln, n, 4, 4096], attn [Ln, n, 4096], ffn [Ln, n, 4096], route [Ln, n, 10]) copies of the listed layers
// (empty: all 43)
std::vector<torch::Tensor> taps(int n, const std::vector<int>& layers) {
  cudaStreamSynchronize(g_e->stream());
  std::vector<int> ls = layers;
  if (ls.empty())
    for (int i = 0; i < e55::kLayers; i++) ls.push_back(i);
  const long Ln = long(ls.size());
  auto bf = torch::dtype(torch::kBFloat16).device(torch::kCUDA);
  auto r = torch::empty({Ln, n, 4, e55::kHidden}, bf), a = torch::empty({Ln, n, e55::kHidden}, bf);
  auto f = torch::empty({Ln, n, e55::kHidden}, bf);
  auto rt = torch::empty({Ln, n, 10}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  auto f32 = torch::dtype(torch::kFloat32).device(torch::kCUDA);
  auto m = torch::empty({Ln, n, 4, e55::kHidden}, bf), po = torch::empty({Ln, n, 4}, f32), cb = torch::empty({Ln, n, 16}, f32);
  const size_t R = size_t(n) * 4 * e55::kHidden, H = size_t(n) * e55::kHidden, K = size_t(n) * 10;
  for (long j = 0; j < Ln; j++) {
    const size_t L = size_t(ls[j]);
    cudaMemcpy((e55::bf16*)r.data_ptr() + j * R, g_e->tap_resid() + L * R, R * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy((e55::bf16*)a.data_ptr() + j * H, g_e->tap_attn() + L * H, H * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy((e55::bf16*)f.data_ptr() + j * H, g_e->tap_ffn() + L * H, H * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy(rt.data_ptr<int>() + j * K, g_e->tap_route() + L * K, K * 4, cudaMemcpyDeviceToDevice);
    cudaMemcpy((e55::bf16*)m.data_ptr() + j * R, g_e->tap_mid() + L * R, R * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy(po.data_ptr<float>() + j * n * 4, g_e->tap_post() + L * n * 4, size_t(n) * 16, cudaMemcpyDeviceToDevice);
    cudaMemcpy(cb.data_ptr<float>() + j * n * 16, g_e->tap_comb() + L * n * 16, size_t(n) * 64, cudaMemcpyDeviceToDevice);
  }
  // resid, attn, ffn, route, then the mid-layer state: residual after the attention post, the FFN pre's post / comb
  return {r, a, f, rt, m, po, cb};
}
}  // namespace

// Engine work runs without the GIL (arguments are converted before, results after), so the server's HTTP threads keep
// reading bodies and streaming while a step, a prompt chunk or the load is in flight. Nothing here calls into Python
// (init / draft_init read their dicts first, then let it go). Arguments are positional (the command link forwards no
// keywords); the defaults below are the tests'.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using nogil = py::call_guard<py::gil_scoped_release>;
  using VI = std::vector<int>;
  // ---- iface 1 (docs/iface.md §1.2) ----
  m.def("init", &init, py::arg("cfg"));
  m.def("close", &engine_close, nogil());
  m.def("fill", &fill, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("nxt") = VI{}, nogil());
  m.def("step", &step, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"),
        py::arg("all_logits"), py::arg("rows") = VI{}, nogil());
  m.def("fill_ckpt", &fill_ckpt, nogil());  // *opt* server.checkpoint_inside
  m.def("run", &run, nogil());
  m.def("reset", &reset, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  PLUS_NS::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return g_e->prompt_lp(row0, t, top); });
  m.def("draft_init", &draft_init, py::arg("kind"), py::arg("args"));
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow"),
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true, nogil());
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = VI{}, nogil());
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true, nogil());
  m.def("spec_round_copy", &spec_round_copy, py::arg("slots"), py::arg("draft_next"), py::arg("caps"), py::arg("copies"),
        nogil());
  m.def("spec_draft", &spec_draft, nogil());
  m.def("spec_last", &spec_last, py::arg("slot"), py::arg("token"), nogil());
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });
  m.def("spec_verified", []() { return g_spec ? g_spec->verified : std::vector<int>{}; });
  m.def("spec_stats", &spec_stats, py::arg("reset") = true);
  // P146 prefix_ckpt: n buffers all slots share (ids); save / restore / share / drop change state (every rank: the
  // server mirrors them)
  m.def("ckpt_on", []() { return g_e->ckpt_on(); });
  m.def("ckpt_init", [](int n) { g_e->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int slot, int id) { return g_e->ckpt_save(slot, id); }, nogil());
  m.def("ckpt_restore", &ckpt_restore, nogil());
  m.def("ckpt_share", &ckpt_share, nogil());
  m.def("ckpt_drop", [](int id) { g_e->ckpt_drop(id); }, nogil());
  m.def("ckpt_need", [](long pos) { return g_e->ckpt_need(pos); });
  m.def("ckpt_chunks", [](int id) { return g_e->ckpt_chunks(id); });
  m.def("ckpt_pos", [](int id) { return g_e->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return g_e->ckpt_slot(id); });
  // P125 kv_pool: the pool (every rank, the server mirrors it) and its books (rank 0's reads, not mirrored)
  m.def("kv_pool_init", &kv_pool_init, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = true,
        nogil());
  m.def("kv_on", []() { return g_e->kv_pool(); });
  m.def("kv_total", []() { return g_e->kv_total(); });
  m.def("kv_free", []() { return g_e->kv_free(); });
  m.def("kv_need", [](long tokens) { return g_e->kv_need(tokens); });
  m.def("kv_held", [](int slot) { return g_e->kv_held(slot); });
  m.def("kv_sole", [](int slot) { return g_e->kv_sole(slot); });
  m.def("kv_shared", [](long q) { return g_e->kv_shared(q); });
  m.def("kv_copies", [](long q) { return g_e->kv_copies(q); });
  m.def("mem_free", []() { return g_e->mem_free_gib(); }, nogil());  // [rank0, rank1] MemFree GiB (collective)
  m.def("history", &history);
  m.def("set_history", [](int s, int n) { g_e->set_history(s, n); });
  m.def("patch", [](const std::string& n, bool on) { e55::patch::set(n, on); });  // tests: A / B in one process
  m.def("patch_on", [](const std::string& n) { return e55::patch::on(n); });
  m.def("sync", &sync_device);
  m.def("sync_mode", &sync_mode);
  m.def("prof", &prof);
  m.def("set_taps", &set_taps);
  m.def("taps", &taps, py::arg("n"), py::arg("layers") = VI{});
  m.def("spec_logits", &spec_logits, nogil());
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });
  // ---- the ERNIE tests' own calls ----
  m.def("dspark_init", &dspark_init, nogil());  // (draft_init without its args: tests)
  // test: greedy drafts at anchor (last, pos) of slot (its context rows written), depth rows (0: draft_init's block,
  // fewer near the slot's end — step_prof's drafting line) → (drafts, conf)
  m.def("draft_at", [](int s, int last, int pos, int depth) {
    e55::SpecSeq q;
    q.slot = s, q.last = last, q.pos = pos;
    g_e->set_depth(s, depth > 0 ? depth : depth_at(pos));
    g_e->spec_draft({&q});
    return std::make_pair(q.drafts, q.conf);
  }, py::arg("slot"), py::arg("last"), py::arg("pos"), py::arg("depth") = 0, nogil());
  m.def("spec_depth", [](int s, int d) { g_e->set_depth(s, d); }, py::arg("slot"), py::arg("depth"));
  m.def("spec_gate", [](int s, double g) { g_e->set_gate(s, float(g)); }, py::arg("slot"), py::arg("gate"));
  m.def("spec_cap", [](int s, int c) { g_sq.at(s).cap = c; }, py::arg("slot"), py::arg("cap"));
  m.def("spec_cost", [](const std::vector<float>& ms) { g_e->spec_cost(ms); });
  // P805: the round cost table [B][rmax + 1] (ms; empty: off) — a collective
  m.def("spec_round_cost", [](const std::vector<float>& ms, int rmax) { g_e->spec_round_cost(ms, rmax); },
        py::arg("ms"), py::arg("rmax"));
  m.def("spec_commit", &spec_commit, nogil());
  m.def("dspark_ctx", &dspark_ctx);
  m.def("ckpt_held", [](int s) { return g_e->ckpt_held(s); });
  m.def("expert_count", [](bool on) { g_e->expert_count(on); });
  m.def("expert_take", &expert_take);
}
