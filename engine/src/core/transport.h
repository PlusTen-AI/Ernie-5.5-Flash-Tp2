// transport.h — iface 1: the N-rank collective transport behind core/comm (Comm). Contract: docs/iface.md §4.
//
// Comm (core/comm.h) picks per call between NCCL and a Transport (P001 rdma_ar on: the Transport). The Transport is
//   world == 2  PairRdma = RdmaAR (kernels/comm/rdma_ar.h): the pair's two CX7 rails, the code of every engine so far
//   world  > 2  RingRdma (kernels/comm/ring*.{h,cu}): the ring A0 → B1 → C2 → D3 → A0, each neighbour over its two
//               rails, the rank across the ring reached through a neighbour (relay)
// picked by Comm(const Topo&) (core/comm.cc) from the Topo below.
//
// Rules every implementation keeps (the engine and the server rely on them):
//   - every rank issues the same calls in the same order; one Transport's calls are ordered on the GPU (one in flight
//     at a time, the caller's stream / comm-stream event chain); a call returns once it is enqueued on s
//   - no host callbacks, no host waits for the GPU: a call is CUDA-graph capturable once warmed (the first call of a
//     size may allocate / register; the engine warms every size it captures before the capture)
//   - sums are the same bits on every rank: fp32 adds in rank order ((x0 + x1) + x2) + …, one rounding at the end
//     (bf16: bf16(fp32 sum); world 2: bf16(float(a) + float(b)), today's bits — the add is commutative)
//   - gathers and puts move bytes unchanged (no arithmetic); buffers 16-byte aligned (AgPiece below)
//   - the destructor runs after the GPU work that uses the transport has finished (Comm syncs its streams first)
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/log.h"

namespace PLUS_NS {

// one piece of a row-wise all-gather (bytes; width, strides, offsets and addresses multiples of 16)
struct AgPiece {
  const void* src;   // this rank's part: rows at src + m·src_ld
  void* dst;         // full rows at dst + m·dst_ld; rank r's part at + off + r·stride (every rank, r = 0 … world − 1)
  long long src_ld, dst_ld, off, stride;
  int width;
};
constexpr int kAgMaxPieces = 5;

// P707: one byte range of a put — src: GPU-readable bytes of this rank (in zc_alloc memory: sent from there; else staged
// by the copy engine); dst = where it lands on the receiving rank, given as this rank's address of the same place (the
// same offset in the same-numbered region); to = the receiving rank (−1: world 2's only peer)
struct ZcPut {
  const void* src;
  const void* dst;
  size_t bytes;
  int to = -1;
};

// one CX7 rail to a neighbour: this node's RDMA device and address on that cable, the neighbour's address on it
struct Rail {
  std::string hca;     // e.g. rocep1s0f0 (rail 0, PCI domain 0000) · roceP2p1s0f0 (rail 1, domain 0002)
  int gid_index = -1;  // −1: the RoCE v2 IPv4 GID of `ip` found on the device (XX_RDMA_GID_INDEX overrides)
  std::string ip;      // this node's address on the cable (IPv4)
  std::string peer_ip; // the neighbour's address on the same cable
};
struct Neighbor {
  int rank = -1;           // its rank (ring order)
  std::vector<Rail> rails; // rail 0, rail 1 (the same rail order on both ends)
};

// who talks to whom. Rank order = cluster.nodes order (A0 B1 C2 D3); pairs (0, 1) (2, 3) share a pair cable; the ring
// is r → r + 1 → … → r mod world. world 2: next == prev (the pair's cable; RdmaAR reads its rails from XX_RDMA_HCA /
// NCCL_IB_HCA as before and needs no rails here). The binding fills it from init(cfg): world, rank, head_ip, port and,
// for world > 2, cfg["links"] (docs/iface.md §1.2; parse_links below).
struct Topo {
  int world = 2, rank = 0;
  std::string head_ip;  // TCP bootstrap: rank 0 listens on head_ip:port (NCCL id), the transport on port + 1
  int port = 0;
  Neighbor next, prev;
  int mate() const { return rank ^ 1; }       // the other rank of this rank's pair
  bool pair_rank(int r) const { return (r ^ 1) == rank; }
  int next_rank() const { return (rank + 1) % world; }
  int prev_rank() const { return (rank + world - 1) % world; }
};

// cfg["links"] as one string (the binding passes it through; tests set XX_LINKS): "next=<hca>/<ip>/<peer_ip>[/<gid>]
// +<hca>/<ip>/<peer_ip>…;prev=…" — rails in order, '+' between rails. Empty → no rails (world 2). Defined in comm.cc.
bool parse_links(const std::string& s, Topo& t, std::string* err);

class Transport {
 public:
  virtual ~Transport() = default;
  virtual const char* name() const = 0;  // "pair" · "ring"
  virtual int world() const = 0;
  virtual int rank() const = 0;
  virtual int rails() const = 0;          // rails per neighbour
  virtual size_t max_elems() const = 0;   // bf16 elements of one call (larger calls are split by the caller)

  // in place, sum over every rank (rules above), stream-ordered
  virtual void all_reduce_bf16(bf16* buf, size_t n, cudaStream_t s) = 0;
  virtual void all_reduce_f32(float* buf, size_t n, cudaStream_t s) = 0;
  // P261: buf [world·n] bf16 (world partials of rows split in world parts); rank r's part [r·n, (r+1)·n) ends as the
  // all-reduce leaves it (the same sum, the same bits). The other parts: world 2 — this rank's partial, unchanged;
  // world > 2 — unspecified (a caller reads only its own part).
  virtual void reduce_scatter_bf16(bf16* buf, size_t n, cudaStream_t s) = 0;
  // P076: rows [M] of np ≤ kAgMaxPieces pieces: rank r's piece j of row m (from its src) lands at dst + m·dst_ld + off +
  // r·stride on every rank (the own part copied too). bg: issued under compute (P261 lanes) — no CTAs spinning on SMs
  // while the NIC moves large data
  virtual void all_gather(const AgPiece* p, int np, int M, cudaStream_t s, bool bg) = 0;
  // P710 row exchange (optional: this default is the all-gather, a superset). all_gather's rows [M] in world parts of
  // h = ⌈M / world⌉ rows, part k = rows [k·h, (k + 1)·h) ∩ [0, M) (core/lanes.h Lanes::part: the rows rank k owns): a
  // rank's pieces of part k's rows go to rank k only. Afterwards rank k's own part holds every rank's pieces at their
  // all_gather places (its own copied there too when src is another place); its other rows are not written. The same
  // bytes in those rows as all_gather(p, np, M, …) — no arithmetic.
  virtual void exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool bg) { all_gather(p, np, M, s, bg); }

  // P707 zero-copy puts (optional: a transport without them returns nullptr / false, and the engine keeps gathers).
  // zc_alloc: every rank, the same sizes in the same order (nullptr on all if any fails); freed by the destructor.
  virtual void* zc_alloc(size_t bytes) { (void)bytes; return nullptr; }
  virtual bool put_ready() const { return false; }
  virtual bool put_ok(const ZcPut* p, int np) const { (void)p, (void)np; return false; }
  // every rank, the same piece sizes, in call order like the collectives; a rank's puts to `to` land before `to`'s
  // stream passes this call
  virtual void put(const ZcPut* p, int np, cudaStream_t s) {
    (void)p, (void)np, (void)s;
    qlog::fail("comm", "%s transport: no zero-copy puts (put_ready() was false)", name());
  }
};

// The ring (world > 2): defined by kernels/comm/ring*.cu. comm.cc has a weak stand-in that stops with "no ring transport
// in this build", so the common layer links before the ring exists. max_elems: bf16 elements of one call's staging.
std::unique_ptr<Transport> make_ring_transport(const Topo& t, size_t max_elems);

}  // namespace PLUS_NS
