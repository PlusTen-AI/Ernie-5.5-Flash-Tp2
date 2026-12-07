// step.h — the model-independent scheduling of a step: side streams (fork / mark / wait / cut), paced L2 prefetches in
// collective windows, the step-graph cache (captured by parts, least recently used out), the step's host inputs as
// one pinned copy, and the decode-path rule. The model decides WHAT runs where (which pieces go on which side stream,
// which weights a window prefetches, the graph key); these pieces only do the stream / graph mechanics, so they never
// change a kernel, an operand or a stream's launch order.
#pragma once
#include <cuda_runtime.h>

#include <functional>
#include <string>
#include <vector>

#include "core/comm.h"
#include "kernels/misc/misc.h"  // L2Range, l2_prefetch

namespace PLUS_NS {

// ---- side streams ------------------------------------------------------------------------------------------------
// Work off the main chain: fork(t) — t waits for what main queued so far; mark(t, k) — event k at t's end; wait(k) —
// main waits for event k; join(t, k) = mark + wait. Each event is waited for before it is recorded again (the caller's
// order). cut(t): in a stream capture only, an external event-record node (not a kernel) as t's last node before its
// mark — the programmatic-dependent launch that follows the join on main then takes an ordinary edge from the side
// work instead of a second programmatic edge (two programmatic in-edges let a kernel read unfinished rows in some
// replays). Each cut delays its join ~10 µs: use it only where a programmatic launch is joined. Eager: nothing.
class Sides {
 public:
  void init(cudaStream_t main, int nevents);
  void destroy();
  cudaStream_t main() const { return main_; }
  void fork(cudaStream_t t);
  void mark(cudaStream_t t, int k);
  void wait(int k);
  void join(cudaStream_t t, int k) { mark(t, k), wait(k); }
  void cut(cudaStream_t t);

 private:
  cudaStream_t main_ = nullptr;
  cudaEvent_t fork_ = nullptr, cut_ = nullptr;
  std::vector<cudaEvent_t> ev_;
};

// ---- paced L2 prefetch in collective windows ------------------------------------------------------------------------
// Called on main right before a collective (DRAM idles while it runs): the side stream forks there and prefetches, in
// paced waves, the weight ranges the model names for that window, up to the window's budget — loads into L2 only.
// main joins the side stream once (join()) at the end of the forward or of a graph part. Budgets: nwin windows (MiB),
// then the delay (µs) and the rate (GB/s); configure() reads "w0,…[,delay[,GB/s]]" when the string changed.
class L2Prefetch {
 public:
  void init(Sides* sd, cudaStream_t side, std::vector<double> defaults);  // defaults: nwin budgets, delay, GB/s
  void destroy();
  bool on = false;                     // this step prefetches
  void configure(const char* env);     // (null / unchanged: as before)
  const std::string& env() const { return env_; }
  double budget(int w) const { return cfg_[w]; }
  void issue(const L2Range* r, int n, int w);
  void join();                         // main waits for the prefetches queued since the last join (if any)

 private:
  Sides* sd_ = nullptr;
  cudaStream_t side_ = nullptr;
  cudaEvent_t done_ = nullptr;
  bool out_ = false;
  std::vector<double> cfg_;
  std::string env_;
};

// ---- step-graph cache ---------------------------------------------------------------------------------------------
// One CUDA graph per key (the model's step shape and switches): the first call of a key runs eager() (one-time kernel
// setups happen outside a capture), the second captures the work as nparts graphs (part(p) queues part p on s) and
// launches them back to back; later calls replay.
// Launching a ~2000-node graph holds the GPU idle until it returns; in parts only the first part's launch is exposed.
// At most cap entries are kept (least recently used out). run() returns the nodes it captured (0: eager or replay).
// P708 rdma_replay_seq: the transport calls each graph holds (counted at its capture through graph_calls().issued,
// core/comm.h) are reported at every later launch (graph_calls().replayed) — the transport's host count stays the
// device's.
// A bounded set (optional — a model turns it on; off: the LRU above): freeze(true) — from then on a key the cache does
// not hold runs eagerly and is not kept (never captured), the keys it holds stay (a held key seen only once captures
// on its next use, as before); clear() then destroys the graphs but keeps the keys (each captured again at its next
// use). A model runs its serving shapes twice before its KV pool takes the room left, then freezes: no graph memory
// after start, whatever shapes come.
class GraphCache {
 public:
  ~GraphCache() {
    frozen_ = false;
    clear();
  }
  void clear();  // every graph destroyed (frozen: the keys kept)
  size_t run(const std::vector<long>& key, int nparts, size_t cap, cudaStream_t s, const std::function<void()>& eager,
             const std::function<void(int)>& part);
  long made() const { return made_; }      // graphs captured so far
  double last_ms() const { return ms_; }   // capture + instantiate time of the last capture
  double all_ms() const { return all_ms_; }
  void freeze(bool on) { frozen_ = on; }
  bool frozen() const { return frozen_; }
  size_t keys() const { return g_.size(); }  // keys held
  size_t held() const;                       // … of them with graphs
  size_t nodes() const;                      // nodes of the graphs held
  long outside() const { return out_; }      // runs of keys outside the frozen set (eager)

 private:
  struct Ent {
    std::vector<long> key;
    std::vector<cudaGraphExec_t> exec;  // the parts in launch order
    long used = 0;
    bool made = false;  // false: seen once (ran eagerly)
    unsigned long long calls = 0;  // P708: transport calls captured in its parts
    size_t nodes = 0;
  };
  std::vector<Ent> g_;
  long tick_ = 0, made_ = 0, out_ = 0;
  double ms_ = 0, all_ms_ = 0;
  bool frozen_ = false;
};
// cut points of a graph in parts: "a,b,…" (increasing, 0 < x < n; others dropped)
std::vector<int> parse_cuts(const std::string& s, int n);
// "a,b,…" → v[0 … n − 1] (empty fields keep v's value); sep: the separators accepted
void parse_list(const std::string& s, double* v, int n, const char* sep = ",");

// ---- the step's host inputs ---------------------------------------------------------------------------------------
// One device block holding the step's small input arrays at fixed (16-byte aligned) offsets. A graph step sends them
// as one copy from pinned memory (two buffers, alternating; each reused only after its previous copy ended, so a
// replayed graph never reads host memory); an eager step copies each array from its vector.
class StepInputs {
 public:
  struct Up {
    void* d;
    const void* h;
    size_t n;
  };
  void init(const std::vector<size_t>& bytes);  // the arrays' sizes, in block order
  void destroy();
  uint8_t* at(int i) const { return d_ + off_.at(i); }
  uint8_t* base() const { return d_; }
  void send(const Up* u, int n, cudaStream_t s);                    // each array from its host vector
  void send_pinned(const Up* u, int n, size_t end, cudaStream_t s);  // one copy of bytes [0, end)

 private:
  uint8_t* d_ = nullptr;
  uint8_t* h_[2] = {nullptr, nullptr};
  cudaEvent_t ev_[2] = {nullptr, nullptr};
  int k_ = 0;
  std::vector<size_t> off_;
};

// ---- decode path --------------------------------------------------------------------------------------------------
// A step takes the decode path's scheduling (side streams, the step graph, prefetches) when it has at most small_rows
// rows, or — concurrent rows — when it is decode-kind (a verify, or one row a sequence; never a prefill chunk) and has
// at most conc_rows; never while stages synchronize (they time the main stream alone).
bool decode_path(int M, bool dec_kind, int small_rows, bool conc, int conc_rows);

}  // namespace PLUS_NS
