#include "core/comm.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/log.h"
#include "core/names.h"
#include "kernels/comm/rdma_ar.h"
#include "kernels/comm/ring.h"  // add_rmsnorm (all_reduce_add_norm's world-2 form)
#include "model/patches.h"

#define NCCL_CHECK(x)                                                                       \
  do {                                                                                      \
    ncclResult_t r_ = (x);                                                                  \
    if (r_ != ncclSuccess) qlog::fail("nccl", "%s · %s:%d", ncclGetErrorString(r_), __FILE__, __LINE__); \
  } while (0)

namespace PLUS_NS {

// ---- iface 1 transport helpers (core/transport.h) ----------------------------------------------------------------
bool parse_links(const std::string& s, Topo& t, std::string* err) {
  auto bad = [&](const std::string& why) {
    if (err) *err = "links \"" + s + "\": " + why;
    return false;
  };
  t.next.rails.clear(), t.prev.rails.clear();
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(';', i);
    if (j == std::string::npos) j = s.size();
    const std::string part = s.substr(i, j - i);
    i = j + 1;
    if (part.empty()) continue;
    const size_t eq = part.find('=');
    if (eq == std::string::npos) return bad("no '=' in " + part);
    const std::string side = part.substr(0, eq);
    Neighbor* n = side == "next" ? &t.next : side == "prev" ? &t.prev : nullptr;
    if (!n) return bad("side " + side + " (next | prev)");
    std::string rails = part.substr(eq + 1);
    size_t a = 0;
    while (a <= rails.size()) {
      size_t b = rails.find('+', a);
      if (b == std::string::npos) b = rails.size();
      std::vector<std::string> f;
      for (size_t c = a, d; c <= b; c = d + 1) {
        d = rails.find('/', c);
        if (d == std::string::npos || d > b) d = b;
        f.push_back(rails.substr(c, d - c));
      }
      if (f.size() < 3 || f.size() > 4 || f[0].empty() || f[1].empty() || f[2].empty())
        return bad("rail " + rails.substr(a, b - a) + " (<hca>/<ip>/<peer_ip>[/<gid>])");
      Rail r;
      r.hca = f[0], r.ip = f[1], r.peer_ip = f[2];
      r.gid_index = f.size() == 4 ? std::atoi(f[3].c_str()) : -1;
      n->rails.push_back(r);
      a = b + 1;
    }
  }
  if (t.world > 2) t.next.rank = t.next_rank(), t.prev.rank = t.prev_rank();
  return true;
}
// the ring (world > 2) is kernels/comm/ring*.cu; this stand-in links the common layer before it exists
__attribute__((weak)) std::unique_ptr<Transport> make_ring_transport(const Topo& t, size_t max_elems, int channel,
                                                                     int channels) {
  (void)max_elems, (void)channel, (void)channels;
  qlog::fail("comm", "world %d: no ring transport in this build (kernels/comm/ring*.cu)", t.world);
  return nullptr;
}
__attribute__((weak)) void add_rmsnorm(const ArNorm& a, cudaStream_t s) {  // (kernels/comm/ring.cu's)
  (void)a, (void)s;
  qlog::fail("comm", "add_rmsnorm: not in this build (kernels/comm/ring.cu)");
}

static size_t ag_bytes(const AgPiece* p, int np, int M) {  // (XX_COMM_TRACE: what a gather sends)
  size_t w = 0;
  for (int j = 0; j < np; j++) w += size_t(p[j].width);
  return w * size_t(std::max(M, 0));
}
static void send_all(int fd, const void* p, size_t n) {
  const char* c = static_cast<const char*>(p);
  while (n) {
    ssize_t k = ::send(fd, c, n, 0);
    if (k <= 0) qlog::fail("comm", "bootstrap send failed");
    c += k, n -= k;
  }
}
static void recv_all(int fd, void* p, size_t n) {
  char* c = static_cast<char*>(p);
  while (n) {
    ssize_t k = ::recv(fd, c, n, 0);
    if (k <= 0) qlog::fail("comm", "bootstrap receive failed");
    c += k, n -= k;
  }
}
// how long a bootstrap waits for the other side (a rank may still be compiling or loading): XX_BOOT_TIMEOUT_S, 900 s —
// the head for every rank's check-in, a worker for the head to listen (the same limit on both sides: a head that
// recompiles while the worker's build is cached must not outlast the worker's retries)
static int boot_wait_s() {
  const char* bt = std::getenv(PLUS_ENV("BOOT_TIMEOUT_S"));
  return bt ? std::max(1, std::atoi(bt)) : 900;
}
// a worker's connection to the head: retried every 100 ms until boot_wait_s() has passed
static int connect_head(const sockaddr_in& a, const std::string& head_ip, int port) {
  const int wait_s = boot_wait_s();
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(wait_s);
  for (;;) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (connect(fd, (const sockaddr*)&a, sizeof a) == 0) return fd;
    close(fd);
    if (std::chrono::steady_clock::now() >= end) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  qlog::fail("comm", "cannot reach the head %s:%d (%d s, " PLUS_ENV("BOOT_TIMEOUT_S") ")", head_ip.c_str(), port, wait_s);
}

// world > 2 (no NCCL id to hand out): every rank checks in with rank 0, which answers once all world − 1 have — the
// ranks then start the ring's own bootstrap (neighbours only) together, so its limit (XX_RING_BOOT_S) never has to
// cover another rank's compile or load. Rank 0 listens on every address (a worker reaches the head on whichever
// address it has a route to: XX_HEAD_IP is per rank there), waits XX_BOOT_TIMEOUT_S (900 s) like world 2; a worker
// retries for as long (boot_wait_s). A rank number twice, or another world, stops the start.
void Comm::rendezvous(const std::string& head_ip, int port) {
  struct Hi { uint32_t magic, world, rank; };
  constexpr uint32_t kMagic = 0x504c5553;  // "PLUS"
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (rank_ == 0) {
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, world_)) qlog::fail("comm", "cannot listen on port %d", port);
    const int wait_s = boot_wait_s();
    std::vector<int> fd(size_t(world_), -1);
    for (int k = 1; k < world_; k++) {
      pollfd pf{ls, POLLIN, 0};
      int pr;
      do pr = poll(&pf, 1, wait_s * 1000);
      while (pr < 0 && errno == EINTR);
      if (pr != 1)
        qlog::fail("comm", "%d of %d ranks did not check in on port %d within %d s (" PLUS_ENV("BOOT_TIMEOUT_S") ")",
                   world_ - k, world_ - 1, port, wait_s);
      const int c = accept(ls, nullptr, nullptr);
      Hi h{};
      recv_all(c, &h, sizeof h);
      if (h.magic != kMagic || int(h.world) != world_ || int(h.rank) < 1 || int(h.rank) >= world_ || fd[h.rank] >= 0)
        qlog::fail("comm", "rendezvous: a rank checked in as rank %u of world %u (this is world %d)", h.rank, h.world,
                   world_);
      fd[h.rank] = c;
    }
    close(ls);
    const Hi go{kMagic, uint32_t(world_), 0};
    for (int r = 1; r < world_; r++) send_all(fd[r], &go, sizeof go), close(fd[r]);
    return;
  }
  if (inet_pton(AF_INET, head_ip.c_str(), &a.sin_addr) != 1) qlog::fail("comm", "bad address: %s", head_ip.c_str());
  const int fd = connect_head(a, head_ip, port);  // the head may start later (e.g. still compiling)
  const Hi me{kMagic, uint32_t(world_), uint32_t(rank_)};
  send_all(fd, &me, sizeof me);
  Hi go{};
  recv_all(fd, &go, sizeof go);  // after every rank checked in (rank 0 may wait up to its limit)
  if (go.magic != kMagic || int(go.world) != world_) qlog::fail("comm", "rendezvous: the head answered for another world");
  close(fd);
}

static Topo topo2(int rank, const std::string& head_ip, int port) {
  Topo t;
  t.world = 2, t.rank = rank, t.head_ip = head_ip, t.port = port;
  return t;
}
Comm::Comm(int rank, const std::string& head_ip, int port, size_t staging)
    : Comm(topo2(rank, head_ip, port), staging) {}

Comm::Comm(const Topo& t, size_t staging, int channels) : rank_(t.rank), world_(t.world) {
  const int rank = t.rank, port = t.port;
  const std::string& head_ip = t.head_ip;
  if (world_ < 2 || rank < 0 || rank >= world_) qlog::fail("comm", "rank %d of world %d", rank, world_);
  if (head_ip.empty()) qlog::fail("comm", "no head address (EngineCfg.head_ip; tests: " PLUS_ENV("HEAD_IP") ")");
  // world > 2: no NCCL (a ring has no path between ranks across it, so NCCL cannot connect them) — the ring is every
  // collective's transport (P001 rdma_ar must be on), and the bootstrap is a plain rendezvous (rendezvous())
  if (world_ > 2 && !patch::on(patch::rdma_ar))
    qlog::fail("comm", "world %d needs P001 rdma_ar (the ring transport; there is no NCCL beyond 2 ranks)", world_);
  auto t0 = std::chrono::steady_clock::now();
  double ms = 0;
  if (world_ > 2) {
    rendezvous(head_ip, port);
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    qlog::ok("comm", "rank%d · TP%d · no NCCL (the ring) · rendezvous %s:%d · %.0f ms", rank, world_,
             rank ? head_ip.c_str() : "*", port, ms);
  } else {  // world 2: NCCL (as before)
  ncclUniqueId id;
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, head_ip.c_str(), &a.sin_addr) != 1) qlog::fail("comm", "bad address: %s", head_ip.c_str());
  if (rank == 0) {
    NCCL_CHECK(ncclGetUniqueId(&id));
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, world_)) qlog::fail("comm", "cannot listen on %s:%d", head_ip.c_str(), port);
    // the other ranks may still be compiling or loading: wait up to XX_BOOT_TIMEOUT_S (default 900 s) for each, then
    // stop instead of waiting forever for a rank that died before it connected
    const int wait_s = boot_wait_s();
    for (int k = 1; k < world_; k++) {
      pollfd pf{ls, POLLIN, 0};
      int pr;
      do pr = poll(&pf, 1, wait_s * 1000);
      while (pr < 0 && errno == EINTR);
      if (pr != 1)
        qlog::fail("comm", "%d of %d ranks did not connect to %s:%d within %d s (" PLUS_ENV("BOOT_TIMEOUT_S") ")",
                   world_ - k, world_ - 1, head_ip.c_str(), port, wait_s);
      int fd = accept(ls, nullptr, nullptr);
      send_all(fd, &id, sizeof id);
      close(fd);
    }
    close(ls);
  } else {
    const int fd = connect_head(a, head_ip, port);  // the head may start later (e.g. still compiling)
    recv_all(fd, &id, sizeof id);
    close(fd);
  }
  // NCCL carries only small calls while P001 rdma_ar is on (the all-reduces and row gathers go over RDMA; NCCL: the
  // start's small gathers, an odd-sized all-gather). Its default 64 channels, connected at init, take ~2 GiB a rank
  // (pinned host 1.15, device 0.4, heap 0.35 — measured 12-03 on Inkling, NCCL 2.30, two rails); 2 channels ~0.6 GiB.
  // Two ranks' sums (a + b) are the same whatever the channels. A NCCL_MAX_NCHANNELS already set wins.
  // Only when P076 rdma_gather is on too: an engine that keeps its all-gathers on NCCL (Qwen: P076 off) keeps NCCL's
  // default channels (its gathers' speed unchanged).
  if (patch::on(patch::rdma_ar) && patch::on(patch::rdma_gather)) setenv("NCCL_MAX_NCHANNELS", "2", 0);
  NCCL_CHECK(ncclCommInitRank(&nc_, world_, id, rank));
  ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  qlog::ok("comm", "rank%d · NCCL TP%d · %s:%d · %.0f ms", rank, world_, head_ip.c_str(), port, ms);
  }
  {  // P075's comm stream at the highest priority, events for its tickets
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi));
    if (world_ > 2 && channels >= 2) CUDA_CHECK(cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi));  // P714
    CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    for (auto& e : done_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  }
  std::fill(tr_rec_, tr_rec_ + kTickets, -1);
  if (const char* f = std::getenv(PLUS_ENV("COMM_CALLS"))) {  // XX_COMM_CALLS (comm.h)
    const std::string path = std::string(f) + ".rank" + std::to_string(rank_);
    if ((ct_ = std::fopen(path.c_str(), "w"))) setvbuf(ct_, nullptr, _IOLBF, 0);
    else qlog::warn("comm", "%s: cannot write — no call trace", path.c_str());
  }
  if (std::getenv(PLUS_ENV("COMM_TRACE_FILE"))) {  // XX_COMM_TRACE: the timing events up front (none created while traced)
    const char* n = std::getenv(PLUS_ENV("COMM_TRACE_EVENTS"));
    tr_pool_.resize(size_t(std::max(1024, n ? std::atoi(n) : 32768)));
    for (auto& e : tr_pool_) CUDA_CHECK(cudaEventCreate(&e));
  }
  if (patch::on(patch::rdma_ar) || std::getenv(PLUS_ENV("RDMA_INIT"))) {  // XX_RDMA_INIT=1: tests switch P001 per call
    // (world > 2: the ring, always — checked above)
    // staging per call (pinned, 4 buffers; larger calls are split in calls of this size, the pipeline draining at each
    // boundary): 8 MiB, or with P079 ar_staging the caller's `staging` elements (0: 32 MiB) — a 4096-row chunk's lane
    // all-reduces (e.g. two 32 MiB activations) in one call each; XX_RDMA_STAGING_MB overrides
    const char* st = std::getenv(PLUS_ENV("RDMA_STAGING_MB"));
    const size_t elems = st ? size_t(std::max(1, std::atoi(st))) << 19
                         : !patch::on(patch::ar_staging) ? size_t(8) << 19
                         : staging                       ? staging
                                                         : size_t(32) << 19;
    t0 = std::chrono::steady_clock::now();
    if (world_ == 2) {
      auto* r = new RdmaAR(rank, head_ip, port + 1, elems);
      rd_.reset(r);
      // P708: graph launches (core/step.h GraphCache) report the calls they replay — counted whatever the patch's state,
      // used only while it is on (kernels/comm/rdma_ar.h)
      graph_calls() = GraphCalls{[r] { return r->calls(); }, [r](unsigned long long k) { r->replayed(k); }};
    } else {
      Topo tt = t;
      const char* lk = std::getenv(PLUS_ENV("LINKS"));  // tests: the rails when the binding had none (cfg.links)
      std::string err;
      if (tt.next.rails.empty() && lk && !parse_links(lk, tt, &err)) qlog::fail("comm", "%s", err.c_str());
      const int nch = cs2_ ? 2 : 1;
      rd_ = make_ring_transport(tt, elems, 0, nch);
      if (nch == 2) {  // P714: the gathers' ring — its own region, QPs and proxy; bootstrap on port + 17 (+ 1 its own)
        const char* s2 = std::getenv(PLUS_ENV("RING2_STAGING_MB"));
        const size_t e2 = s2 ? size_t(std::max(1, std::atoi(s2))) << 19 : std::min(elems, size_t(8) << 19);
        Topo t2 = tt;
        t2.port += 16;
        rd2_ = make_ring_transport(t2, e2, 1, nch);
        route_ = 2;
      }
    }
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    qlog::ok("rdma", "rank%d · %s · all-reduce over %d rail%s · %.0f ms", rank, rd_->name(), rd_->rails(),
             rd_->rails() > 1 ? "s" : "", ms);
  }
}

Comm::~Comm() {
  if (cs_) cudaStreamSynchronize(cs_);
  if (cs2_) cudaStreamSynchronize(cs2_);
  if (ct_) std::fclose(ct_);
  trace_write();
  for (auto& e : tr_pool_) cudaEventDestroy(e);
  if (world_ == 2 && rd_) graph_calls() = GraphCalls{};  // (P708)
  rd2_.reset();  // (P714: every rank in this order — each ring's destructor meets its neighbours)
  rd_.reset();
  if (nc_) ncclCommDestroy(nc_);
  for (auto& e : done_)
    if (e) cudaEventDestroy(e);
  if (ready_) cudaEventDestroy(ready_);
  if (cs_) cudaStreamDestroy(cs_);
  if (cs2_) cudaStreamDestroy(cs2_);
  cudaFree(scratch_);
  for (void* p : scratch_old_) cudaFree(p);
}

// a step graph captured with an all-gather through scratch_ keeps that address: a bigger need takes a new buffer and
// keeps the old one until close (freeing it left such a graph writing freed memory on its next replay: P076 off, a
// 6-row verify graph replayed after a 12-row call had grown the scratch — illegal memory access)
void* Comm::scratch(size_t need) {
  if (need > scratch_bytes_) {
    const size_t n = std::max(need, 2 * scratch_bytes_);
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n));
    if (scratch_) scratch_old_.push_back(scratch_);
    scratch_ = p, scratch_bytes_ = n;
  }
  return scratch_;
}

// the transport of every collective, chosen per call (tests switch P001 in-process; the RDMA queue pairs exist only
// when the patch was on at start)
bool Comm::use_rdma() const { return rd_ && (world_ > 2 || patch::on(patch::rdma_ar)); }  // world > 2: no NCCL

void Comm::ar_bf16(bf16* buf, size_t n, cudaStream_t s) {
  if (use_rdma()) return rd_->all_reduce_bf16(buf, n, s);
  NCCL_CHECK(ncclAllReduce(buf, buf, n, ncclBfloat16, ncclSum, nc_, s));
}
void Comm::ar_f32(float* buf, size_t n, cudaStream_t s) {
  if (use_rdma()) return rd_->all_reduce_f32(buf, n, s);
  NCCL_CHECK(ncclAllReduce(buf, buf, n, ncclFloat32, ncclSum, nc_, s));
}
void Comm::rs_bf16(bf16* buf, size_t n, cudaStream_t s) {  // P261: NCCL — the all-reduce itself (same bits)
  if (world_ > 2 && ((2 * n) % 16 || reinterpret_cast<uintptr_t>(buf) % 16))  // the ring's reduce-scatter takes
    return rd_->all_reduce_bf16(buf, size_t(world_) * n, s);  // 16-byte parts: else the all-reduce (same sums)
  if (use_rdma()) return rd_->reduce_scatter_bf16(buf, n, s);
  NCCL_CHECK(ncclAllReduce(buf, buf, size_t(world_) * n, ncclBfloat16, ncclSum, nc_, s));
}
void Comm::ag_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool bg) {
  if (M <= 0) return;
  if (world_ > 2) return ring_gather(p, np, M, s, bg);
  if (use_rdma() && (patch::on(patch::rdma_gather) || rows_rdma_)) return rd_->all_gather(p, np, M, s, bg);  // P716
  // NCCL: this rank's pieces packed as rows of W bytes into scratch[rank], all-gather, then both parts placed
  if (np < 1 || np > kAgMaxPieces) qlog::fail("comm", "all_gather_rows: %d pieces", np);
  size_t W = 0;
  for (int j = 0; j < np; j++) W += size_t(p[j].width);
  char* sc = static_cast<char*>(scratch(size_t(world_) * W * size_t(M)));
  const size_t part = W * size_t(M);
  for (int j = 0, pre = 0; j < np; j++) {
    const AgPiece& q = p[j];
    CUDA_CHECK(cudaMemcpy2DAsync(sc + rank_ * part + pre, W, q.src, q.src_ld, q.width, M, cudaMemcpyDeviceToDevice, s));
    pre += q.width;
  }
  NCCL_CHECK(ncclAllGather(sc + rank_ * part, sc, part, ncclUint8, nc_, s));
  for (int j = 0, pre = 0; j < np; j++) {
    const AgPiece& q = p[j];
    for (int r = 0; r < world_; r++)
      CUDA_CHECK(cudaMemcpy2DAsync(static_cast<char*>(q.dst) + q.off + r * q.stride, q.dst_ld, sc + r * part + pre, W,
                                   q.width, M, cudaMemcpyDeviceToDevice, s));
    pre += q.width;
  }
}
// world > 2 (no NCCL): the ring's gather when every address, stride, offset and width is a multiple of 16 and a row
// fits its staging; else through scratch — this rank's pieces packed as rows of Wp = W rounded up to 16 bytes, those
// rows gathered (in column chunks the staging holds), then every rank's part copied to its places. The same bytes.
void Comm::ring_gather(const AgPiece* p, int np, int M, cudaStream_t s, bool bg) {
  if (np < 1 || np > kAgMaxPieces) qlog::fail("comm", "all_gather_rows: %d pieces", np);
  uint64_t bits = 0;
  size_t W = 0;
  for (int j = 0; j < np; j++) {
    const AgPiece& q = p[j];
    bits |= reinterpret_cast<uintptr_t>(q.src) | reinterpret_cast<uintptr_t>(q.dst) | uint64_t(q.src_ld) |
            uint64_t(q.dst_ld) | uint64_t(q.off) | uint64_t(q.stride) | uint64_t(q.width);
    W += size_t(p[j].width);
  }
  Transport* tx = gx();  // (P714: the gathers' ring when there is one)
  const size_t cap = tx->max_elems() * 2;  // bytes of one call's contribution
  if (!(bits & 15) && W <= cap) return tx->all_gather(p, np, M, s, bg);
  const size_t Wp = (W + 15) & ~size_t(15), part = Wp * size_t(M);
  char* own = static_cast<char*>(scratch(part * size_t(world_ + 1)));  // [own rows][world × rows of world · Wp]
  char* all = own + part;  // row m: rank r's Wp bytes at m · world · Wp + r · Wp
  for (int j = 0, pre = 0; j < np; j++) {
    const AgPiece& q = p[j];
    CUDA_CHECK(cudaMemcpy2DAsync(own + pre, Wp, q.src, q.src_ld, q.width, M, cudaMemcpyDeviceToDevice, s));
    pre += q.width;
  }
  const size_t cw = std::min(Wp, cap & ~size_t(15));
  for (size_t c0 = 0; c0 < Wp; c0 += cw) {
    const AgPiece g{own + c0, all + c0, (long long)Wp, (long long)(size_t(world_) * Wp), 0, (long long)Wp,
                    int(std::min(cw, Wp - c0))};
    tx->all_gather(&g, 1, M, s, bg);
  }
  for (int j = 0, pre = 0; j < np; j++) {
    const AgPiece& q = p[j];
    for (int r = 0; r < world_; r++)
      CUDA_CHECK(cudaMemcpy2DAsync(static_cast<char*>(q.dst) + q.off + r * q.stride, q.dst_ld, all + r * Wp + pre,
                                   size_t(world_) * Wp, q.width, M, cudaMemcpyDeviceToDevice, s));
    pre += q.width;
  }
}
// P710 exchange_rows (comm.h): the ring's row exchange when it takes the pieces as they are (ring_gather's rule: every
// address, stride, offset and width a multiple of 16, a row within the staging); else — world 2, the scratch form —
// the all-gather of the same rows (every row complete: a superset of the rows a rank reads)
void Comm::xg_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool bg) {
  if (M <= 0) return;
  if (world_ > 2 && np >= 1 && np <= kAgMaxPieces) {
    uint64_t bits = 0;
    size_t W = 0;
    for (int j = 0; j < np; j++) {
      const AgPiece& q = p[j];
      bits |= reinterpret_cast<uintptr_t>(q.src) | reinterpret_cast<uintptr_t>(q.dst) | uint64_t(q.src_ld) |
              uint64_t(q.dst_ld) | uint64_t(q.off) | uint64_t(q.stride) | uint64_t(q.width);
      W += size_t(q.width);
    }
    if (!(bits & 15) && W <= gx()->max_elems() * 2) return gx()->exchange_rows(p, np, M, s, bg);
  }
  ag_rows(p, np, M, s, bg);
}
// all_to_all (comm.h): world > 2 the transport's (the ring); world 2 — the peer's part of every row gathered (each rank
// sends its part for the other, which lands at dst + r·dst_k on both ranks: the own slot then holds the part sent),
// then this rank's own part copied into its slot (not in place: its own part must not be in its slot already)
void Comm::a2a(const A2aPiece* p, int np, int M, cudaStream_t s, bool bg) {
  if (M <= 0) return;
  if (np < 1 || np > kA2aMaxPieces) qlog::fail("comm", "all_to_all: %d pieces", np);
  if (world_ > 2) {
    if (!rd_ || !gx()->has_all_to_all()) qlog::fail("comm", "all_to_all: world %d without a transport that has it", world_);
    return gx()->all_to_all(p, np, M, s, bg);
  }
  const int pr = 1 - rank_;
  AgPiece g[kA2aMaxPieces];
  for (int j = 0; j < np; j++) {
    const A2aPiece& q = p[j];
    if (q.src_ld == q.dst_ld &&
        static_cast<const char*>(q.src) + rank_ * q.src_k == static_cast<const char*>(q.dst) + rank_ * q.dst_k)
      qlog::fail("comm", "all_to_all at world 2: piece %d's own part in place (not supported)", j);
    g[j] = AgPiece{static_cast<const char*>(q.src) + pr * q.src_k, q.dst, q.src_ld, q.dst_ld, 0, q.dst_k, q.width};
  }
  ag_rows(g, np, M, s, bg);
  for (int j = 0; j < np; j++) {
    const A2aPiece& q = p[j];
    CUDA_CHECK(cudaMemcpy2DAsync(static_cast<char*>(q.dst) + rank_ * q.dst_k, q.dst_ld,
                                 static_cast<const char*>(q.src) + rank_ * q.src_k, q.src_ld, q.width, M,
                                 cudaMemcpyDeviceToDevice, s));
  }
}
// all_reduce_add_norm (comm.h): world > 2 the ring's kernel; world 2 — the partial rows copied, all-reduced there, then
// add_rmsnorm on the sum (the same bits: the sum's rounding is the all-reduce's)
void Comm::ar_norm(const ArNorm& a, cudaStream_t s) {
  if (a.M <= 0) return;
  if (world_ > 2) {
    if (!rd_ || !rd_->has_add_norm())
      qlog::fail("comm", "all_reduce_add_norm: world %d without a transport that has it", world_);
    return rd_->all_reduce_add_norm(a, s);
  }
  if (!a.part) qlog::fail("comm", "all_reduce_add_norm: no posted partials at world 2");
  const size_t E = a.f32 ? 4 : 2, rowb = size_t(a.H) * E, n = size_t(a.M) * size_t(a.H);
  char* buf = static_cast<char*>(scratch(size_t(a.M) * rowb));
  CUDA_CHECK(cudaMemcpy2DAsync(buf, rowb, a.part, size_t(a.ld_part) * E, rowb, a.M, cudaMemcpyDeviceToDevice, s));
  if (a.f32) ar_f32(reinterpret_cast<float*>(buf), n, s);
  else ar_bf16(reinterpret_cast<bf16*>(buf), n, s);
  ArNorm b = a;
  b.part = buf, b.ld_part = a.H;
  add_rmsnorm(b, s);
}
// recv = [rank0 | … | rank world − 1] of `bytes` each: over RDMA as rows (≤ 1 MiB each when it divides evenly; 16-byte aligned, or
// 8 for ≤ 16 KiB), else NCCL
void Comm::ag_flat(const void* send, void* recv, size_t bytes, ncclDataType_t t, size_t n, cudaStream_t s) {
  const uint64_t al = reinterpret_cast<uintptr_t>(send) | reinterpret_cast<uintptr_t>(recv) | bytes;
  if (use_rdma() && (world_ > 2 || patch::on(patch::rdma_gather)) && (!(al & 15) || (!(al & 7) && bytes <= (16 << 10)))) {
    size_t w = bytes;
    int M = 1;
    while (w > (size_t(1) << 20) && w % 32 == 0) w /= 2, M *= 2;
    if (w <= gx()->max_elems() * 2 && w < (size_t(1) << 31)) {
      AgPiece q{send, recv, (long long)w, (long long)w, 0, (long long)bytes, int(w)};
      return world_ > 2 ? ring_gather(&q, 1, M, s, false) : rd_->all_gather(&q, 1, M, s, false);
    }
  }
  if (world_ > 2) {  // (bytes not a multiple of 8, or > 2 GiB a row: scratch rows)
    if (bytes >= (size_t(1) << 31)) qlog::fail("comm", "all_gather: %zu bytes a rank (world > 2: < 2 GiB)", bytes);
    const AgPiece q{send, recv, (long long)bytes, (long long)bytes, 0, (long long)bytes, int(bytes)};
    return ring_gather(&q, 1, 1, s, false);
  }
  NCCL_CHECK(ncclAllGather(send, recv, n, t, nc_, s));
}

// P075: a plain collective runs on s unless asynchronous ones of its channel are outstanding (then through that
// channel's comm stream, s waits). One channel (the default): the channel is 0 for every call — as before
void Comm::issue(cudaStream_t s, const std::function<void(cudaStream_t)>& f, char kind, size_t bytes, int ch) {
  if (!n_ch_[ch]) return f(s);
  join(issue_async(s, f, kind, bytes, ch), s);
}
int Comm::issue_async(cudaStream_t s, const std::function<void(cudaStream_t)>& f, char kind, size_t bytes, int ch) {
  if (!n_open_ && !patch::on(patch::ar_lanes)) {  // patch off: the plain collective on s
    f(s);
    return -1;
  }
  if (!tr_pool_.empty() && std::getenv(PLUS_ENV("COMM_SKIP")))  // tests (with XX_COMM_TRACE_FILE): timing without the
    return -1;                                             // asynchronous transfers — results garbage
  const int t = next_;
  if (open_[t]) qlog::fail("comm", "%d collectives outstanding (join them)", kTickets);
  next_ = (next_ + 1) % kTickets;
  tr_rec_[t] = -1;
  const char* tl = trace_on();  // XX_COMM_TRACE: s reaches the call · the comm stream takes it · it ends
  Trace r{kind, 0, nullptr, (long long)bytes, {-1, -1, -1}};
  if (tl && tr_next_ + 3 <= int(tr_pool_.size())) {
    if (tr_labels_.empty() || tr_labels_.back() != tl) tr_labels_.push_back(tl);
    r.label = int(tr_labels_.size()) - 1, r.e[0] = tr_ev(s);
  }
  cudaStream_t cs = ch ? cs2_ : cs_;
  CUDA_CHECK(cudaEventRecord(ready_, s));
  CUDA_CHECK(cudaStreamWaitEvent(cs, ready_, 0));
  if (r.e[0] >= 0) r.e[1] = tr_ev(cs);
  f(cs);
  CUDA_CHECK(cudaEventRecord(done_[t], cs));
  if (r.e[0] >= 0) r.e[2] = tr_ev(cs), tr_rec_[t] = int(tr_.size()), tr_.push_back(r);
  open_[t] = true, n_open_++, tch_[t] = ch, n_ch_[ch]++;
  return t;
}
void Comm::join(int t, cudaStream_t s) {
  if (t < 0) return;
  if (t >= kTickets || !open_[t]) qlog::fail("comm", "join: ticket %d is not outstanding", t);
  const int rec = tr_rec_[t];
  Trace j{'J', rec >= 0 ? tr_[rec].label : 0, nullptr, rec, {-1, -1, -1}};
  if (rec >= 0 && tr_next_ + 2 <= int(tr_pool_.size())) j.e[0] = tr_ev(s);  // XX_COMM_TRACE: s's wait
  CUDA_CHECK(cudaStreamWaitEvent(s, done_[t], 0));
  if (j.e[0] >= 0) j.e[1] = tr_ev(s), tr_.push_back(j);
  tr_rec_[t] = -1;
  open_[t] = false, n_open_--, n_ch_[tch_[t]]--;
}
// P714 (comm.h)
void Comm::route(int n) {
  if (n_open_) qlog::fail("comm", "route: %d collectives outstanding (join them first)", n_open_);
  route_ = n == 2 && rd2_ ? 2 : 1;
}

// ---- XX_COMM_TRACE (comm.h) --------------------------------------------------------------------------------------
const char* Comm::trace_on() {
  if (tr_pool_.empty()) return nullptr;
  const char* e = std::getenv(PLUS_ENV("COMM_TRACE"));
  return e && *e ? e : nullptr;
}
int Comm::tr_ev(cudaStream_t s) {
  if (tr_next_ >= int(tr_pool_.size())) return -1;
  CUDA_CHECK(cudaEventRecord(tr_pool_[tr_next_], s));
  return tr_next_++;
}
void Comm::mark(const char* what, int i, cudaStream_t s) {
  const char* tl = trace_on();
  if (!tl || tr_next_ + 1 > int(tr_pool_.size())) return;
  if (tr_labels_.empty() || tr_labels_.back() != tl) tr_labels_.push_back(tl);
  tr_.push_back(Trace{'M', int(tr_labels_.size()) - 1, what, i, {tr_ev(s), -1, -1}});
}
// kind · label · what · v (bytes; a join: its call's record; a mark: its number) · ms of the events from the first
void Comm::trace_write() {
  const char* f = std::getenv(PLUS_ENV("COMM_TRACE_FILE"));
  if (!f || tr_.empty()) return;
  cudaDeviceSynchronize();
  const std::string path = std::string(f) + ".rank" + std::to_string(rank_);
  FILE* o = std::fopen(path.c_str(), "w");
  if (!o) return qlog::warn("comm", "trace: cannot write %s", path.c_str());
  auto ms = [&](int e) {
    float x = -1;
    if (e >= 0 && cudaEventElapsedTime(&x, tr_pool_[0], tr_pool_[e]) != cudaSuccess) x = -1;
    return x;
  };
  for (const Trace& r : tr_)
    std::fprintf(o, "%c\t%s\t%s\t%lld\t%.4f\t%.4f\t%.4f\n", r.kind, tr_labels_.at(r.label).c_str(),
                 r.what ? r.what : "-", r.v, ms(r.e[0]), ms(r.e[1]), ms(r.e[2]));
  std::fclose(o);
  qlog::ok("comm", "trace · %zu records → %s", tr_.size(), path.c_str());
}

// XX_COMM_CALLS (comm.h): one line a call, the caller named by dladdr (an exported symbol, else the module's offset)
void Comm::ct(char kind, size_t bytes, const void* site, cudaStream_t s) {
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cs) != cudaSuccess) cs = cudaStreamCaptureStatusNone;
  char where[512] = "?";
  Dl_info di{};
  if (dladdr(site, &di) && di.dli_fname) {
    const char* m = std::strrchr(di.dli_fname, '/');
    if (di.dli_sname && di.dli_saddr)
      std::snprintf(where, sizeof where, "%s+0x%lx", di.dli_sname,
                    long(static_cast<const char*>(site) - static_cast<const char*>(di.dli_saddr)));
    else
      std::snprintf(where, sizeof where, "%s+0x%lx", m ? m + 1 : di.dli_fname,
                    long(static_cast<const char*>(site) - static_cast<const char*>(di.dli_fbase)));
  }
  std::fprintf(ct_, "%llu %c %zu%s %s\n", ++ct_n_, kind, bytes, cs != cudaStreamCaptureStatusNone ? " c" : "", where);
}
#define CT(k, b) \
  if (ct_) ct(k, b, __builtin_return_address(0), s)

void Comm::all_reduce_bf16(bf16* buf, size_t n, cudaStream_t s) {
  CT('A', 2 * n);
  issue(s, [=](cudaStream_t x) { ar_bf16(buf, n, x); }, 'A', 2 * n);
}
void Comm::all_reduce_f32(float* buf, size_t n, cudaStream_t s) {
  CT('F', 4 * n);
  issue(s, [=](cudaStream_t x) { ar_f32(buf, n, x); }, 'F', 4 * n);
}
void Comm::reduce_scatter_bf16(bf16* buf, size_t n, cudaStream_t s) {
  CT('R', 2 * n);
  issue(s, [=](cudaStream_t x) { rs_bf16(buf, n, x); }, 'R', 2 * n);
}
void Comm::all_gather_bf16(const bf16* send, bf16* recv, size_t n, cudaStream_t s) {
  CT('H', 2 * n);
  issue(s, [=](cudaStream_t x) { ag_flat(send, recv, n * 2, ncclBfloat16, n, x); }, '?', 0, gch());
}
void Comm::all_gather_f32(const float* send, float* recv, size_t n, cudaStream_t s) {
  CT('X', 4 * n);
  issue(s, [=](cudaStream_t x) { ag_flat(send, recv, n * 4, ncclFloat32, n, x); }, '?', 0, gch());
}
void Comm::all_gather_rows(const AgPiece* p, int np, int M, cudaStream_t s) {
  CT('G', ag_bytes(p, np, M));
  std::vector<AgPiece> v(p, p + np);
  issue(s, [=](cudaStream_t x) { ag_rows(v.data(), np, M, x); }, 'G', ag_bytes(p, np, M), gch());
}
int Comm::all_reduce_bf16_async(bf16* buf, size_t n, cudaStream_t s) {
  CT('a', 2 * n);
  return issue_async(s, [=](cudaStream_t x) { ar_bf16(buf, n, x); }, 'A', 2 * n);
}
int Comm::all_reduce_f32_async(float* buf, size_t n, cudaStream_t s) {
  CT('f', 4 * n);
  return issue_async(s, [=](cudaStream_t x) { ar_f32(buf, n, x); }, 'F', 4 * n);
}
int Comm::reduce_scatter_bf16_async(bf16* buf, size_t n, cudaStream_t s) {
  CT('r', 2 * n);
  return issue_async(s, [=](cudaStream_t x) { rs_bf16(buf, n, x); }, 'R', 2 * n);
}
int Comm::all_gather_rows_async(const AgPiece* p, int np, int M, cudaStream_t s) {
  CT('g', ag_bytes(p, np, M));
  std::vector<AgPiece> v(p, p + np);
  return issue_async(s, [=](cudaStream_t x) { ag_rows(v.data(), np, M, x, true); }, 'G', ag_bytes(p, np, M), gch());
}
// P710 (comm.h); the trace's and the call list's bytes: those of the gather it stands for
void Comm::exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s) {
  CT('E', ag_bytes(p, np, M));
  std::vector<AgPiece> v(p, p + np);
  issue(s, [=](cudaStream_t x) { xg_rows(v.data(), np, M, x, false); }, 'E', ag_bytes(p, np, M), gch());
}
int Comm::exchange_rows_async(const AgPiece* p, int np, int M, cudaStream_t s) {
  CT('e', ag_bytes(p, np, M));
  std::vector<AgPiece> v(p, p + np);
  return issue_async(s, [=](cudaStream_t x) { xg_rows(v.data(), np, M, x, true); }, 'E', ag_bytes(p, np, M), gch());
}
// all_to_all / all_reduce_add_norm (comm.h); the trace's and the call list's bytes: this rank's contribution
static size_t a2a_bytes(const A2aPiece* p, int np, int M, int world) {
  size_t w = 0;
  for (int j = 0; j < np; j++) w += size_t(p[j].width);
  return w * size_t(std::max(M, 0)) * size_t(world);
}
static size_t arn_bytes(const ArNorm& a) { return size_t(std::max(a.M, 0)) * size_t(a.H) * (a.f32 ? 4 : 2); }
void Comm::all_to_all(const A2aPiece* p, int np, int M, cudaStream_t s) {
  CT('T', a2a_bytes(p, np, M, world_));
  std::vector<A2aPiece> v(p, p + np);
  issue(s, [=](cudaStream_t x) { a2a(v.data(), np, M, x, false); }, 'T', a2a_bytes(p, np, M, world_), gch());
}
int Comm::all_to_all_async(const A2aPiece* p, int np, int M, cudaStream_t s) {
  CT('t', a2a_bytes(p, np, M, world_));
  std::vector<A2aPiece> v(p, p + np);
  return issue_async(s, [=](cudaStream_t x) { a2a(v.data(), np, M, x, true); }, 'T', a2a_bytes(p, np, M, world_),
                     gch());
}
void Comm::all_reduce_add_norm(const ArNorm& a, cudaStream_t s) {
  CT('N', arn_bytes(a));
  // posted: the producer computed the send buffer from the transport's call count on s — nothing may run between
  if (!a.part && n_ch_[0])  // (P714: the gathers' channel's tickets do not move this channel's count)
    qlog::fail("comm", "all_reduce_add_norm posted while %d asynchronous collectives are outstanding (join them first)",
               n_ch_[0]);
  issue(s, [=](cudaStream_t x) { ar_norm(a, x); }, 'N', arn_bytes(a));
}
bool Comm::post_dst(PostDst* d) const { return world_ > 2 && rd_ && rd_->post_dst(d); }

// P707 (comm.h)
void* Comm::zc_alloc(size_t bytes) { return rd_ ? rd_->zc_alloc(bytes) : nullptr; }
bool Comm::zc_ok(const ZcPut* p, int np) const { return use_rdma() && rd_->put_ok(p, np); }
bool Comm::zc_ready() const { return use_rdma() && rd_->put_ready(); }
static size_t put_bytes(const ZcPut* p, int np) {
  size_t b = 0;
  for (int j = 0; j < np; j++) b += p[j].bytes;
  return b;
}
void Comm::put(const ZcPut* p, int np, cudaStream_t s) {
  CT('Z', put_bytes(p, np));
  std::vector<ZcPut> v(p, p + np);
  issue(s, [=](cudaStream_t x) { rd_->put(v.data(), np, x); }, 'Z', put_bytes(p, np));
}
int Comm::put_async(const ZcPut* p, int np, cudaStream_t s) {
  CT('z', put_bytes(p, np));
  std::vector<ZcPut> v(p, p + np);
  return issue_async(s, [=](cudaStream_t x) { rd_->put(v.data(), np, x); }, 'Z', put_bytes(p, np));
}

void Comm::barrier(cudaStream_t s) {
  static float* d = nullptr;
  if (!d) CUDA_CHECK(cudaMalloc(&d, sizeof(float)));
  all_reduce_f32(d, 1, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  if (cs2_) CUDA_CHECK(cudaStreamSynchronize(cs2_));  // (P714: the gathers' channel too — as one FIFO did)
}

}  // namespace PLUS_NS
