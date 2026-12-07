// step.cc — side streams, L2 prefetch windows, the step-graph cache, step inputs (contract: step.h).
#include "core/step.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "core/stage.h"

namespace PLUS_NS {

// ---- side streams ------------------------------------------------------------------------------------------------
void Sides::init(cudaStream_t main, int nevents) {
  main_ = main;
  CUDA_CHECK(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&cut_, cudaEventDisableTiming));
  ev_.assign(nevents, nullptr);
  for (auto& e : ev_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
}
void Sides::destroy() {
  for (cudaEvent_t e : ev_)
    if (e) cudaEventDestroy(e);
  ev_.clear();
  for (cudaEvent_t e : {fork_, cut_})
    if (e) cudaEventDestroy(e);
  fork_ = cut_ = nullptr;
}
void Sides::fork(cudaStream_t t) {
  CUDA_CHECK(cudaEventRecord(fork_, main_));
  CUDA_CHECK(cudaStreamWaitEvent(t, fork_, 0));
}
void Sides::mark(cudaStream_t t, int k) { CUDA_CHECK(cudaEventRecord(ev_.at(k), t)); }
void Sides::wait(int k) { CUDA_CHECK(cudaStreamWaitEvent(main_, ev_.at(k), 0)); }
void Sides::cut(cudaStream_t t) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  CUDA_CHECK(cudaStreamIsCapturing(t, &st));
  if (st == cudaStreamCaptureStatusActive) CUDA_CHECK(cudaEventRecordWithFlags(cut_, t, cudaEventRecordExternal));
}

// ---- L2 prefetch ----------------------------------------------------------------------------------------------------
void L2Prefetch::init(Sides* sd, cudaStream_t side, std::vector<double> defaults) {
  sd_ = sd, side_ = side, cfg_ = std::move(defaults);
  CUDA_CHECK(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
}
void L2Prefetch::destroy() {
  if (done_) cudaEventDestroy(done_);
  done_ = nullptr;
}
void L2Prefetch::configure(const char* e) {
  if (!e || env_ == e) return;
  env_ = e;
  parse_list(env_, cfg_.data(), int(cfg_.size()));
}
void L2Prefetch::issue(const L2Range* r, int n, int w) {
  const size_t nw = cfg_.size() - 2;
  sd_->fork(side_);
  l2_prefetch(r, n, size_t(cfg_[w] * double(1 << 20)), (long long)(cfg_[nw] * 1e3), cfg_[nw + 1], side_);
  CUDA_CHECK(cudaEventRecord(done_, side_));
  out_ = true;
}
void L2Prefetch::join() {
  if (!out_) return;
  CUDA_CHECK(cudaStreamWaitEvent(sd_->main(), done_, 0));
  out_ = false;
}

// ---- step-graph cache -----------------------------------------------------------------------------------------------
void GraphCache::clear() {
  for (auto& g : g_) {
    for (cudaGraphExec_t x : g.exec)
      if (x) cudaGraphExecDestroy(x);
    g.exec.clear(), g.made = false, g.calls = 0, g.nodes = 0;
  }
  if (!frozen_) g_.clear();
}
size_t GraphCache::held() const {
  return size_t(std::count_if(g_.begin(), g_.end(), [](const Ent& g) { return g.made; }));
}
size_t GraphCache::nodes() const {
  size_t n = 0;
  for (const Ent& g : g_) n += g.nodes;
  return n;
}

size_t GraphCache::run(const std::vector<long>& key, int nparts, size_t cap, cudaStream_t s,
                       const std::function<void()>& eager, const std::function<void(int)>& part) {
  auto it = std::find_if(g_.begin(), g_.end(), [&](const Ent& g) { return g.key == key; });
  if (it == g_.end() && frozen_) {  // outside the frozen set: eagerly, not kept
    out_++;
    eager();
    return 0;
  }
  if (it == g_.end()) {  // first time: eagerly
    if (g_.size() >= cap) {
      auto lru = std::min_element(g_.begin(), g_.end(), [](const Ent& a, const Ent& b) { return a.used < b.used; });
      for (cudaGraphExec_t x : lru->exec) CUDA_CHECK(cudaGraphExecDestroy(x));  // (a launch in flight completes first)
      g_.erase(lru);
    }
    g_.push_back(Ent{key, {}, ++tick_, false});
    eager();
    return 0;
  }
  it->used = ++tick_;
  size_t nodes = 0;
  GraphCalls& gc = graph_calls();
  const bool fresh = !it->made;  // (the launch below runs the calls the capture counted)
  if (!it->made) {
    const auto t0 = std::chrono::steady_clock::now();
    const unsigned long long c0 = gc.issued ? gc.issued() : 0;
    for (int p = 0; p < nparts; p++) {
      cudaGraph_t g = nullptr;
      cudaGraphExec_t x = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      part(p);
      CUDA_CHECK(cudaStreamEndCapture(s, &g));
      CUDA_CHECK(cudaGraphInstantiate(&x, g, 0));
      size_t n = 0;
      CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
      CUDA_CHECK(cudaGraphDestroy(g));
      nodes += n;
      it->exec.push_back(x);
    }
    it->made = true, it->nodes = nodes;
    it->calls = gc.issued ? gc.issued() - c0 : 0;
    ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    all_ms_ += ms_, made_++;
  }
  if (!fresh && it->calls && gc.replayed) gc.replayed(it->calls);  // P708 (before the launch: host order = GPU order)
  for (cudaGraphExec_t x : it->exec) CUDA_CHECK(cudaGraphLaunch(x, s));
  return nodes;
}

std::vector<int> parse_cuts(const std::string& t, int n) {
  std::vector<int> c;
  for (size_t i = 0; i <= t.size();) {
    const size_t j = std::min(t.find(',', i), t.size());
    const int L = j > i ? std::atoi(t.substr(i, j - i).c_str()) : 0;
    if (L > (c.empty() ? 0 : c.back()) && L < n) c.push_back(L);
    i = j + 1;
  }
  return c;
}

void parse_list(const std::string& s, double* v, int n, const char* sep) {
  std::string t(s);
  for (char& ch : t)
    if (std::strchr(sep, ch)) ch = ',';
  size_t i = 0;
  for (int k = 0; k < n && i <= t.size(); k++) {
    const size_t j = std::min(t.find(',', i), t.size());
    if (j > i) v[k] = std::atof(t.substr(i, j - i).c_str());
    i = j + 1;
  }
}

// ---- step inputs ----------------------------------------------------------------------------------------------------
void StepInputs::init(const std::vector<size_t>& bytes) {
  size_t o = 0;
  off_.clear();
  for (size_t n : bytes) off_.push_back(o), o += (n + 15) & ~size_t(15);
  CUDA_CHECK(cudaMalloc(&d_, std::max<size_t>(o, 1)));
  CUDA_CHECK(cudaMemset(d_, 0, std::max<size_t>(o, 1)));
  for (auto& h : h_) CUDA_CHECK(cudaHostAlloc(&h, o, cudaHostAllocDefault));
  for (auto& e : ev_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
}
void StepInputs::destroy() {
  if (d_) cudaFree(d_);
  for (auto* h : h_)
    if (h) cudaFreeHost(h);
  for (cudaEvent_t e : ev_)
    if (e) cudaEventDestroy(e);
  d_ = nullptr, h_[0] = h_[1] = nullptr, ev_[0] = ev_[1] = nullptr;
}
void StepInputs::send(const Up* u, int n, cudaStream_t s) {
  for (int i = 0; i < n; i++)
    if (u[i].n) CUDA_CHECK(cudaMemcpyAsync(u[i].d, u[i].h, u[i].n, cudaMemcpyHostToDevice, s));
}
void StepInputs::send_pinned(const Up* u, int n, size_t end, cudaStream_t s) {
  const int k = k_;
  k_ ^= 1;
  CUDA_CHECK(cudaEventSynchronize(ev_[k]));  // (that buffer's previous copy: two steps ago)
  for (int i = 0; i < n; i++)
    if (u[i].n) std::memcpy(h_[k] + (static_cast<uint8_t*>(u[i].d) - d_), u[i].h, u[i].n);
  CUDA_CHECK(cudaMemcpyAsync(d_, h_[k], end, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaEventRecord(ev_[k], s));
}

bool decode_path(int M, bool dec_kind, int small_rows, bool conc, int conc_rows) {
  return (M <= small_rows || (conc && dec_kind && M <= conc_rows)) && !sync_mode();
}

}  // namespace PLUS_NS
