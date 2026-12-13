// program.h — the layer program: the model declares, per layer kind, its ops in the reference's order (the eager order:
// it defines the bits), each with what it reads and writes, its row rule, the collective after it and the weights it
// reads. The frame derives from that table the scheduling earlier engines wired by hand in model.cc — side streams,
// L2 prefetch windows, graph parts, prefill lanes, sequence parallel, concurrent rows — as a plan of host actions. A
// plan never changes a kernel or an operand: it only moves the same calls onto other streams, row ranges or issue
// slots, where every dependency the table names is kept (so each derived scheduling is bitwise the eager plan, given
// kernels that are deterministic and row-wise — a row's result never depends on the other rows of the call).
//
// Buffers (Program::buf): logical ids for what ops read and write — activations ([rows][row_bytes], row-indexed), caches
// and states (row_bytes 0: one whole; `persist`: outlives the step, never split by rows), per-layer instances
// (`per_layer`: the cache of layer L is not that of layer L + 1). Two calls conflict when one writes what the other
// reads or writes (on intersecting rows). Name disjoint regions as different buffers (e.g. a ring's step rows and its
// older rows) — the analysis is exactly as precise as the names.
//
// Row rules (POp::rows):
//   kRep    replicated per row: both ranks compute the same bytes for every row, each row from its own rows — may run
//           on this rank's half of each lane and be all-gathered (sequence parallel)
//   kHeads  this rank's heads / groups for every row, row-wise (any row range is the same call per row)
//   kCols   this rank's column / K slice: a partial, summed by the collective after it (an all-reduce)
//   kWhole  one call over all rows of the step (experts reading their weights once a chunk, the head over the logit
//           rows): a barrier for the lanes — up to POp::whole_rows rows (a kernel's call limit); above, lane by lane
// causal: the op reads earlier rows of the step too (attention, a shift) — a lane's call waits for every earlier lane.
//
// Passes (PMode; each is a patch of the caller, the eager plan the base):
//   sides  (decode / verify) an op marked `side` runs on a side stream: forked right after the last call it depends on
//          (RAW / WAR / WAW on the named buffers; not before its layer's start unless `early`), joined right before the
//          first later call that conflicts with it, at the latest at its graph part's end; a join (or a fork onto a
//          stream whose last node is a kernel) before a programmatic launch takes a Sides::cut. Ops with a collective
//          stay on main (collectives keep one issue order on both ranks).
//   l2pf   (decode / verify) before each collective on main: L2Prefetch::issue of the weights read next — the ops
//          after it up to the second collective after it (side ops that fork after it included), inside its part (no
//          window into the next part: its end would wait for it), at most kL2pfMax ranges, the window's budget
//          (PColl::window) cutting the bytes.
//   cuts   graph parts cut before the given layers (GraphCache parts): each part ends with every side stream joined and
//          the prefetches joined.
//   lanes  (one prefill sequence) the table cut into segments at every collective (the op's, and the SP gathers below)
//          and at every kWhole op; a segment runs lane by lane (each lane a sub-step: the model's launch sees
//          PCtx::lane), every collective asynchronous (a ticket), joined only before the first call that touches its
//          rows; kWhole ops once over all rows. `defer` = n: the last n lanes' calls of the op after the next kWhole
//          op (where nothing up to it reads what they write); `seg_end`: a segment also ends after the op (every
//          lane's exchange-free work before the first lane joins an exchange). `hoist`: the op (its collective with it)
//          runs lane by lane right before the run of kWhole ops before it, where nothing from there up to it conflicts
//          with it — e.g. a later layer's lookup and its all-reduce under an FFN front (the decode / eager plans keep its place).
//          `by_lane` (a patch id): a row-wise kWhole op runs lane by lane while the patch is on, its collective after
//          each lane's call. PColl::xchg (a patch id; with sp): a gather issued lane by lane whose written buffers only
//          SP ops read is an exchange — each rank receives the other ranks' pieces of its own SP rows of the lane only
//          (the bytes the gather puts in those rows).
//   sp     (lanes, TP2, even lanes — Lanes::odd_last: the last one may be odd) kRep ops with `sp` run on this rank's half of each lane (Lanes::own); what a
//          non-SP call then reads is all-gathered in place (one gather per run of SP ops, ≤ kAgMaxPieces buffers,
//          ending a segment); a bf16 all-reduce whose result only SP ops read becomes a reduce-scatter (rank r's half
//          gets the all-reduce's bytes). `own_first`: a row-wise non-SP op reading a gathered buffer runs on this
//          rank's rows first, then — after the join — on the peer's.
// Concurrent rows (P530): decode_path() (step.h) picks the decode plan for decode-kind steps up to its rows; an op's
// side placement also needs M ≤ its side_rows (its side-stream workspace).
//
// Collectives go through PComm (CommP = Comm; tests use a one-GPU stand-in). In sync mode (stage.h) a plan has no side
// streams, prefetches or graph parts (its lanes stay: the rows each call takes) and each call is a chk_stage named
// after its op (stage.h chk_op: lines kStageProg + the op's table index): step_prof by op name.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/comm.h"
#include "core/lanes.h"
#include "core/step.h"

namespace PLUS_NS {

// ---- the collectives a plan issues ---------------------------------------------------------------------------------
// async: the call queued after s's work so far on the transport's stream, a ticket returned (−1: it ran on s) that
// join(ticket, s) makes s wait for; plain: done when s reaches it. n in elements (reduce_scatter: elements a half).
class PComm {
 public:
  virtual ~PComm() = default;
  virtual int rank() const = 0;
  virtual int world() const = 0;
  virtual int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool async) = 0;
  virtual int reduce_scatter(bf16* buf, size_t n, cudaStream_t s, bool async) = 0;
  virtual int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) = 0;
  // PColl::xchg: gather_rows' rows [M] in world parts (Lanes::part) — each rank receives the other ranks' pieces of its
  // own part's rows only (Comm::exchange_rows). A stand-in without it: the gather (every row — a superset)
  virtual int exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) {
    return gather_rows(p, np, M, s, async);
  }
  virtual void join(int ticket, cudaStream_t s) = 0;
  // XX_OP_TRACE (measurement, dev): a point of stream s in the collectives' trace (Comm::mark, XX_COMM_TRACE) — a
  // stand-in without one ignores it
  virtual void mark(const char* what, int i, cudaStream_t s) { (void)what, (void)i, (void)s; }
};
class CommP final : public PComm {  // the engine's: Comm (P075 tickets, P261 reduce-scatter, P076 row gathers)
 public:
  explicit CommP(Comm& c) : c_(c) {}
  int rank() const override { return c_.rank(); }
  int world() const override { return c_.world(); }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool async) override;
  int reduce_scatter(bf16* buf, size_t n, cudaStream_t s, bool async) override;
  int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) override;
  int exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) override;
  void join(int t, cudaStream_t s) override { c_.join(t, s); }
  void mark(const char* what, int i, cudaStream_t s) override { c_.mark(what, i, s); }

 private:
  Comm& c_;
};

// ---- an op ----------------------------------------------------------------------------------------------------------
// What a launch sees: the stream (sid 0 main, 1 … side streams: a workspace per sid), the layer (−1 pre ops, nlayers
// post ops), the rows [r0, r0 + n) of the step this call covers (eager: 0, M), the lane (−1: none; else the lane's
// sub-step view the model built for it), this rank.
struct PCtx {
  cudaStream_t s;
  int sid, layer, r0, n, lane, rank;
};
enum class Rows : uint8_t { kRep, kHeads, kCols, kWhole };
struct PColl {
  enum Kind : uint8_t { kNone, kAllReduce, kGather, kCustom } kind = kNone;
  int buf = -1;      // kAllReduce: in place over the call's rows of this buffer (bf16, or fp32 with f32)
  bool f32 = false;
  int window = 0;    // L2Prefetch budget index of the prefetch issued before it
  std::vector<int> reads, writes;  // kGather / kCustom: the buffers it reads / writes (on the call's rows)
  std::function<int(const PCtx&, AgPiece*)> pieces;          // kGather: the call's pieces (≤ kAgMaxPieces), rows n
  std::function<int(const PCtx&, PComm&, bool async)> custom;  // kCustom: issues it on ctx.s → ticket (−1: ran on s)
  // decode plans: the collective is issued (and prefetched for) only while this returns true when the plan is built
  // (plans are keyed by the patch state; null: always) — e.g. a gather whose bytes another op's collective carries
  std::function<bool()> on;
  // kGather, lanes + sp: a patch id (patches.def; 0: none). While it is on, the gather — issued lane by lane — is an
  // exchange (PComm::exchange_rows) when every later read of the buffers it writes, until they are written again, is
  // by an SP op (the reduce-scatter rule's scan): a rank then holds the other ranks' pieces of its own SP rows only
  int xchg = 0;
};
struct POp {
  std::string name;
  std::function<void(const PCtx&)> run;  // null: the collective alone
  std::vector<int> reads, writes;
  Rows rows = Rows::kRep;
  bool causal = false;
  PColl coll;
  std::function<void(int layer, std::vector<L2Range>&)> weights;  // the weight ranges it reads (prefetch, floor table)
  // decode / verify side streams
  bool side = false;    // may run off the main chain
  int side_rows = 0;    // … only up to this many rows (0: any)
  bool early = false;   // … forked as early as its inputs allow, past its layer's start (into an earlier part too)
  int stream = 0;       // side stream wanted (0: the first free)
  int gate = 0;         // a patch id (patches.def) its side placement also needs (0: none)
  std::function<bool(int M)> pdl;  // its first launch at M rows is a programmatic dependent (cuts before joins)
  // prefill lanes
  bool sp = true;          // kRep: sequence parallel allowed
  bool own_first = false;  // a row-wise non-SP op: this rank's rows before the gather's join
  int defer = 0;           // the last `defer` lanes after the next kWhole op
  bool seg_end = false;    // its segment ends after it (every lane runs it before the next op's first lane)
  int whole_rows = 0;      // kWhole: one call only up to this many rows (0: any); a larger step runs it lane by lane
  std::function<int()> whole_rows_at;  // kWhole: when set, read in its place as a plan is built (plans are keyed by the
                                       // patch state: a model's patch may move the limit; unset: whole_rows)
  bool hoist = false;      // before the run of kWhole ops before it (lanes only)
  bool coll_lanes = false; // kWhole with a kGather / kCustom collective: issued lane by lane like P673's all-reduces
                           // (its pieces called with each lane's rows; off: one call over the step)
  int by_lane = 0;         // kWhole, row-wise (a row range is the same call per row): a patch id (0: none) — while it
                           // is on the lanes plan runs the op lane by lane (as above whole_rows), its collective after
                           // each lane's call
};

struct PMode {
  bool sides = false, l2pf = false, sp = false;
  int nside = 3;                 // side streams used (≤ Program::kMaxSides)
  std::vector<int> cuts;         // graph parts: their first layers (increasing, 0 < L < nlayers)
  const Lanes* lanes = nullptr;  // prefill lanes (null / empty: none)
  // prefill lanes: the wavefront order (program.cc build_lanes) — lane k runs `wave` segments behind lane k − 1 between
  // two kWhole calls, a kWhole op's lane collectives staggered; 0 (the default): the phase-major order. The same calls
  // and bits either way (only independent lanes' calls move). A model sets it from its own patch (common code reads no
  // patch name for it)
  int wave = 0;
};

// ---- the program ----------------------------------------------------------------------------------------------------
class Program {
 public:
  static constexpr int kMaxSides = 6, kEvents = 64;
  struct Plan;
  Program();
  ~Program();
  Program(const Program&) = delete;
  Program& operator=(const Program&) = delete;

  // the table (before the first plan)
  int buf(const std::string& name, void* p, long row_bytes, bool persist = false, bool per_layer = false);
  void set_buf(int b, void* p);  // a buffer moved (plans keep ids, not pointers)
  void set_row(int b, long row_bytes);  // its rows re-typed between steps (the bytes a row its collectives move; > 0)
  int kind(const std::string& name, std::vector<POp> ops);
  void pre(std::vector<POp> ops);   // step start (embedding …), layer −1
  void post(std::vector<POp> ops);  // step end (head …), layer nlayers
  void layers(const std::vector<int>& kinds);
  int nlayers() const { return int(layer_kind_.size()); }

  // streams: main, nside side streams (created here), one L2 prefetch stream (L2Prefetch defaults: window budgets MiB,
  // delay µs, GB/s); comm: the collectives (not owned)
  void init(PComm* comm, cudaStream_t main, std::vector<double> l2pf_defaults);
  void destroy();
  cudaStream_t main() const { return main_; }
  cudaStream_t side(int sid) const { return sid ? side_[sid - 1] : main_; }
  L2Prefetch& l2() { return l2_; }

  // the plan of a step of M rows (cached by M, mode, lanes, cuts, rank; sync mode: no side streams, prefetches or parts)
  const Plan& plan(int M, const PMode& m);
  int parts(const Plan& p) const;
  long key(const Plan& p) const;  // for a graph key
  void exec(const Plan& p, int part = -1);  // part −1: every part in order
  // the plan through a graph cache (decode / verify; key: the caller's shape + key(p)), else eager exec
  void run(const Plan& p, GraphCache* g, std::vector<long> key, size_t cap);

  // reading the table / a plan
  std::string table() const;               // TSV per op instance: layer, kind, op, rows, coll, weight bytes (floor.py)
  std::string describe(const Plan& p) const;  // the plan's actions, one a line
  struct Count { int runs, side_runs, forks, waits, cuts, colls, async, joins, gathers, rs, prefetch, parts, xchg; };
  Count count(const Plan& p) const;
  // graph cut layers: XX_GRAPH_SPLIT "a,b,…" if set, else parts of first, first·grow, … layers
  std::vector<int> auto_cuts(int first = 2, double grow = 3.0) const;

 private:
  struct Buf {
    std::string name;
    void* p;
    long row;
    bool persist, per_layer;
  };
  struct Inst;
  std::vector<Buf> bufs_;
  std::vector<std::string> kind_name_;
  std::vector<std::vector<POp>> kinds_;
  std::vector<POp> pre_, post_;
  std::vector<int> layer_kind_;
  std::vector<Inst> insts_;
  std::vector<int> layer_first_;  // [nlayers + 2]: first instance of pre (0), layer L (L + 1), post (nlayers + 1)
  std::vector<std::unique_ptr<Plan>> plans_;
  PComm* comm_ = nullptr;
  cudaStream_t main_ = nullptr;
  cudaStream_t side_[kMaxSides] = {};
  cudaStream_t pf_ = nullptr;
  Sides sides_;
  L2Prefetch l2_;
  bool init_ = false;

  void flatten();
  int bkey(int b, int layer) const;
  bool conflict(int a, int b) const;
  std::unique_ptr<Plan> build_dec(int M, const PMode& m);
  std::unique_ptr<Plan> build_lanes(int M, const PMode& m);
};

}  // namespace PLUS_NS
