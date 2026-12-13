// comm.h — TP collectives of `world` ranks (iface 1: Topo, core/transport.h) over the CX7 links: rank 0 is the head.
// World 2: rank 0 listens on <head_ip>:<port>, the other rank connects and receives the NCCL unique id. NCCL then
// runs over RoCE (NCCL_IB_HCA / NCCL_IB_GID_INDEX / NCCL_SOCKET_IFNAME from the environment, set by the launcher).
// All-reduces (bf16 and fp32) go over the Transport when P001 rdma_ar is on (RdmaAR, dual-rail RDMA WRITE,
// kernels/comm/rdma_ar.h; its own QPs, bootstrap on port + 1), else NCCL; all-gathers too with P076 rdma_gather.
// World 2: the same sums (one commutative add) and the same bytes, so the patches change no bits.
// World > 2 (a ring A0 → B1 → … → A0 with cables between neighbours only): no NCCL — it cannot connect ranks without a
// cable between them. Every collective goes over the ring (make_ring_transport, kernels/comm/ring.h: P001 must be on, a
// start without it stops; P001 / P076 switched off later are ignored), barrier and the flat gathers included; what
// the ring does not take (unaligned or too wide gathers, reduce-scatter parts not a multiple of 16 bytes) goes through
// scratch copies / the all-reduce — the same bytes and sums. Bootstrap: a rendezvous with rank 0 (rank 0 listens on
// every address at <port>, a worker connects to its <head_ip> — the head's address it reaches), then the ring's own
// with the neighbours on their cables (port + 1). Sums: fp32 in rank order, one rounding (core/transport.h).
//
// P075 ar_lanes — asynchronous collectives: *_async issues the collective on the comm stream (highest priority, so its
// short kernels get SMs as soon as compute CTAs retire) after the work queued on s so far and returns a ticket;
// join(ticket, s) makes s wait for it (before anything reads the result or writes the buffer). While tickets are
// outstanding, a plain collective also runs on the comm stream (then s waits for it): collectives keep their issue
// order on the GPU — the transport takes one call at a time — and both ranks must issue the same calls in the same
// order. With the patch off, *_async runs the plain collective on s and returns −1 (join(−1) does nothing).
//
// P261 sp_resid — reduce_scatter_bf16: buf [world·n] bf16 (world partials of rows split in world parts): rank r's part
// [r·n, (r+1)·n) ends as the all-reduce would leave it (world 2: the same bf16(float(a) + float(b)) of the same two
// values — RDMA: rdma_ar's add with the peer's half as the source; NCCL: an all-reduce of every part). World 2: the
// peer's half is left as sent (this rank's partial); world > 2: the other parts are unspecified.
//
// P707 zc_a2a — zero-copy puts (rdma_ar.h): zc_alloc gives NIC-registered activation memory (nullptr without the RDMA
// transport or if either rank cannot register it: then the caller keeps cudaMalloc memory); put / put_async move byte
// ranges of it straight into the peer's (ZcPut: dst as this rank's address of the same place) — the call's bytes land
// where the equivalent all-gather would place them, with no staging copies. zc_ok: the transport can take these
// ranges now (both ranks decide alike: same patches, same regions).
//
// P710 sp_xchg — exchange_rows: all_gather_rows' pieces over rows [M] cut in world parts of ⌈M / world⌉ rows (the
// rows a rank owns under sequence parallel: Lanes::part) — a rank receives the other ranks' pieces of its own part's
// rows only: those rows end as the all-gather leaves them, its other rows are not written. World > 2: the ring's
// reduce-scatter post, placed (kernels/comm/ring.h: a third of the gather's bytes on a link); world 2, or pieces the
// ring's gather would not take as they are: the all-gather itself (every row — a superset). No patch is read here:
// a caller picks the call (core/program PColl::xchg).
//
// P714 comm2 — two channels (Comm(…, channels 2), world > 2; the model's patch picks it): a second ring (its own
// region, QPs, sequence numbers, proxy core and comm stream; staging min(8 MiB, the first's), XX_RING2_STAGING_MB) carries
// every gather (all_gather_rows, exchange_rows, the flat all-gathers, all_to_all) while the first carries the reduces
// (all-reduce, reduce-scatter, all_reduce_add_norm, barrier): a gather never waits in the FIFO behind an unrelated
// reduce, and the second ring's P709 rails are the mirror of the first's (kernels/comm/ring.h) — the two RDMA functions
// one ring leaves idle carry it. Every call's bytes and sums are as with one ring (the add order of a reduce is its
// ring's, unchanged); calls of one channel keep their issue order; between channels the caller orders by joins (the
// frame joins a ticket before any call that touches its rows). Each channel's grids within 24 blocks.
//
// P716 rows_rdma — rows_rdma(true): all_gather_rows (and exchange_rows / all_to_all at world 2, which take its path) over
// the RDMA transport even with P076 off, the flat all-gathers staying on NCCL — for an engine that keeps P076 off (Qwen:
// NCCL's flat gathers and channels) but sends its prefill lanes' SP row gathers over RDMA. The same bytes. The caller's
// patch picks it (core reads no patch for it); every rank alike, set between calls. Default off: nothing changes.
//
// XX_COMM_TRACE=<label> (measurement; read at every async issue, so a test switches it per window): a wall-time
// timeline of the asynchronous collectives from timing events, no synchronization added — per call when s reaches it,
// when the comm stream takes it and when it ends, per join the time s waits; mark() adds a point of s. Written at close
// to XX_COMM_TRACE_FILE.rank<r> (TSV; events pre-created at start when that is set).
//
// XX_COMM_CALLS=<path> (diagnostics, read at start): every collective call as one line of <path>.rank<r>, written as
// it is issued (line-buffered: complete up to a hang) — call number, kind (A F R G E X H Z, T all_to_all, N
// all_reduce_add_norm; lowercase asynchronous),
// bytes, "c" while the stream is being captured (a graph's replays are not lines), the caller (symbol + offset, else
// module + offset). Every rank must write the same lines but for the callers' addresses: diff the ranks' files to find
// a call one rank issues and another does not (a collective sized or skipped by a rank-local value).
#pragma once
#include <cuda_runtime.h>
#include <nccl.h>

#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/transport.h"        // AgPiece, ZcPut, Topo, Transport (iface 1)
#include "kernels/comm/rdma_ar.h"  // RdmaAR (world 2)

namespace PLUS_NS {

// P708 rdma_replay_seq (kernels/comm/rdma_ar.h): the world-2 transport's call count for the graph cache (core/step.h
// GraphCache: a graph's calls counted at its capture, every later launch reported). Set by Comm while its RDMA
// transport exists; empty: nothing counted. (Header-only: a build with this header but not comm.cc links.)
struct GraphCalls {
  std::function<unsigned long long()> issued;        // the transport's calls issued so far
  std::function<void(unsigned long long)> replayed;  // a launch ran this many of them
};
inline GraphCalls& graph_calls() {
  static GraphCalls g;
  return g;
}

class Comm {
 public:
  // staging: P079 ar_staging's size — bf16 elements of one transport call with the patch on (its pinned staging; larger
  // calls are split in calls of this size), e.g. the model's largest all-reduce; 0: 32 MiB. Off: 8 MiB.
  // XX_RDMA_STAGING_MB overrides either
  // channels (P714, world > 2; the caller's patch — core reads no patch for it): 2 = a second ring for the gathers
  // (comm.h above); 1: one ring, as before
  explicit Comm(const Topo& t, size_t staging = 0, int channels = 1);
  Comm(int rank, const std::string& head_ip, int port, size_t staging = 0);  // world 2 (Topo{2, rank, head_ip, port})
  ~Comm();
  int rank() const { return rank_; }
  int world() const { return world_; }
  void all_reduce_bf16(bf16* buf, size_t n, cudaStream_t s);                     // in place, sum
  void reduce_scatter_bf16(bf16* buf, size_t n, cudaStream_t s);                 // P261 (above): n per part
  void all_gather_bf16(const bf16* send, bf16* recv, size_t n_per_rank, cudaStream_t s);
  void all_reduce_f32(float* buf, size_t n, cudaStream_t s);
  void all_gather_f32(const float* send, float* recv, size_t n_per_rank, cudaStream_t s);  // recv = [rank0 | … ]
  // rows [M] of np ≤ kAgMaxPieces pieces (AgPiece, core/transport.h: rank r's part of row m lands at dst + m·dst_ld +
  // off + r·stride on every rank; 16-byte aligned). RDMA with P076, else NCCL (packed through a scratch buffer).
  void all_gather_rows(const AgPiece* p, int np, int M, cudaStream_t s);
  void exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s);  // P710 (above)
  // The head-keyed exchange (core/transport.h A2aPiece, ≤ kA2aMaxPieces pieces, 16-byte aligned): rank k receives
  // every rank's part k of rows [M]. World > 2: the ring's (kernels/comm/ring.h; any M — large calls in pipelined
  // pieces); world 2: the peer's part as a row gather + this rank's own part copied. Bytes moved unchanged
  void all_to_all(const A2aPiece* p, int np, int M, cudaStream_t s);
  // The all-reduce of a.part fused with the residual add and the RMSNorm (core/transport.h ArNorm: the same bits as
  // all_reduce_f32 / _bf16 of the partials followed by add_rmsnorm). a.part null: posted (the producer wrote this rank's
  // rows at post_dst's at(); stream-ordered, no asynchronous ticket outstanding — else the call stops). World > 2: the
  // ring's one kernel; world 2: the all-reduce on a copy, then add_rmsnorm (no posted form)
  void all_reduce_add_norm(const ArNorm& a, cudaStream_t s);
  bool post_dst(PostDst* d) const;  // posted partials possible now (the ring) → *d
  void barrier(cudaStream_t s);

  // P075 (above)
  int all_reduce_bf16_async(bf16* buf, size_t n, cudaStream_t s);
  int all_reduce_f32_async(float* buf, size_t n, cudaStream_t s);
  int reduce_scatter_bf16_async(bf16* buf, size_t n, cudaStream_t s);
  int all_gather_rows_async(const AgPiece* p, int np, int M, cudaStream_t s);  // (RDMA: rdma_ar's bg path)
  int exchange_rows_async(const AgPiece* p, int np, int M, cudaStream_t s);    // P710
  int all_to_all_async(const A2aPiece* p, int np, int M, cudaStream_t s);     // (bg: few CTAs beside compute)
  int all_reduce_add_norm_async(const ArNorm& a, cudaStream_t s);             // a.part not null
  // P707 (above)
  void* zc_alloc(size_t bytes);
  bool zc_ok(const ZcPut* p, int np) const;
  bool zc_ready() const;  // puts possible now (RDMA, a region, the stream-memop path)
  void put(const ZcPut* p, int np, cudaStream_t s);
  int put_async(const ZcPut* p, int np, cudaStream_t s);
  void join(int ticket, cudaStream_t s);
  void mark(const char* what, int i, cudaStream_t s);  // XX_COMM_TRACE (above); `what` a string literal
  bool rdma() const { return bool(rd_); }
  Transport* transport() const { return rd_.get(); }
  int channels() const { return rd2_ ? 2 : 1; }  // P714
  void route(int n);  // P714 tests (every rank alike, nothing outstanding): 1 = every call on channel 0 (as one ring), 2 = gathers on 1
  void rows_rdma(bool on) { rows_rdma_ = on; }  // P716 (above)
  RdmaAR* rdma_ar() const { return dynamic_cast<RdmaAR*>(rd_.get()); }  // tests (tuning; world 2)

 private:
  static constexpr int kTickets = 64;
  // plain: on s, or via the channel's comm stream (ch: P714's channel, 0 = the reduces' and every call with one ring)
  void issue(cudaStream_t s, const std::function<void(cudaStream_t)>& f, char kind = '?', size_t bytes = 0, int ch = 0);
  int issue_async(cudaStream_t s, const std::function<void(cudaStream_t)>& f, char kind = '?', size_t bytes = 0,
                  int ch = 0);
  Transport* gx() const { return route_ == 2 && rd2_ ? rd2_.get() : rd_.get(); }  // the gathers' transport (P714)
  int gch() const { return route_ == 2 && rd2_ ? 1 : 0; }                           // the gathers' channel
  void ar_bf16(bf16* buf, size_t n, cudaStream_t s);
  void ar_f32(float* buf, size_t n, cudaStream_t s);
  void rs_bf16(bf16* buf, size_t n, cudaStream_t s);
  void ag_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool bg = false);
  void xg_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool bg);  // P710: the ring's exchange, else ag_rows
  void a2a(const A2aPiece* p, int np, int M, cudaStream_t s, bool bg);
  void ar_norm(const ArNorm& a, cudaStream_t s);
  void ag_flat(const void* send, void* recv, size_t bytes, ncclDataType_t t, size_t n, cudaStream_t s);
  void ring_gather(const AgPiece* p, int np, int M, cudaStream_t s, bool bg);  // world > 2 (comm.cc)
  void rendezvous(const std::string& head_ip, int port);                        // world > 2 bootstrap
  bool use_rdma() const;
  int rank_, world_ = 2;
  ncclComm_t nc_ = nullptr;
  std::unique_ptr<Transport> rd_;  // world 2: RdmaAR; world > 2: the ring
  std::unique_ptr<Transport> rd2_;  // P714: the gathers' ring (channel 1; null: one ring)
  cudaStream_t cs_ = nullptr;
  cudaStream_t cs2_ = nullptr;      // P714: channel 1's comm stream
  int route_ = 1;                   // P714: 2 = gathers on channel 1
  bool rows_rdma_ = false;          // P716
  cudaEvent_t ready_ = nullptr, done_[kTickets] = {};
  bool open_[kTickets] = {};
  int next_ = 0, n_open_ = 0;
  int tch_[kTickets] = {}, n_ch_[2] = {};  // a ticket's channel, the tickets outstanding a channel (P714)
  void* scratch_ = nullptr;  // NCCL all_gather_rows: [world][M·W] packed rows (world > 2: ring_gather's)
  size_t scratch_bytes_ = 0;
  std::vector<void*> scratch_old_;  // outgrown scratch buffers, freed at close: a captured graph keeps its address
  void* scratch(size_t need);       // scratch_ of at least need bytes (grown, never freed while open)
  // XX_COMM_TRACE (above): records {kind (A all-reduce, F fp32 all-reduce, R reduce-scatter, G gather, E row exchange
  // (bytes: the gather's it stands for), Z put; J join; M mark),
  // label, bytes / ticket / mark number, events}
  struct Trace {
    char kind;
    int label;         // tr_labels_ index
    const char* what;  // marks
    long long v;
    int e[3];          // tr_pool_ indices (−1: none)
  };
  const char* trace_on();
  int tr_ev(cudaStream_t s);
  void trace_write();
  std::vector<cudaEvent_t> tr_pool_;
  std::vector<Trace> tr_;
  std::vector<std::string> tr_labels_;
  int tr_next_ = 0, tr_rec_[kTickets] = {};
  // XX_COMM_CALLS (above)
  std::FILE* ct_ = nullptr;
  unsigned long long ct_n_ = 0;
  void ct(char kind, size_t bytes, const void* site, cudaStream_t s);
};

}  // namespace PLUS_NS
