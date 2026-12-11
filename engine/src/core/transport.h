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

// all_to_all (the head-keyed exchange): one piece of every row (bytes; width, strides and addresses multiples of 16).
// This rank's rows for rank k at src + k·src_k + m·src_ld land on rank k at dst + r·dst_k + m·dst_ld (r = this rank,
// on rank k's own dst); this rank's own part (k = r) is copied src → dst too, unless it is already there
struct A2aPiece {
  const void* src;
  void* dst;
  long long src_ld, src_k, dst_ld, dst_k;
  int width;
};
constexpr int kA2aMaxPieces = 4;

// all_reduce_add_norm (an all-reduce fused with the residual add and the next RMSNorm) — one descriptor for the fused
// call and for the plain add + norm (add_rmsnorm, kernels/comm/ring.h), so both give the same bits. Rows m < M of H
// elements (H a multiple of 256, ≤ 8192), leading dimensions in elements (y8: bytes):
//   S  = Σ_k part_k in rank order, fp32 adds ((p0 + p1) + p2) + …; bf16 partials (f32 false): S rounded to bf16 once
//        (all_reduce_bf16's bits), fp32 partials: S kept fp32 (all_reduce_f32's) — add_rmsnorm: S = part itself
//   h  = bf16(float(res) + S)                                   → res_out (may be res; null: not written)
//   y  = by ArNorm::rule — kTwice (the default): bf16(float(bf16(h · rstd)) · float(w)), rstd = 1 / sqrt(ss / H + eps)
//        (IEEE div / sqrt); kOnce (vLLM's csrc/layernorm_kernels.cu rms_norm / fused_add_rms_norm, and its Triton
//        _rms_norm): bf16((h · rstd) · float(w)) in fp32, rstd = rsqrtf(ss / H + eps) (div.rn; rsqrt.approx as theirs),
//        ss = Σ h² in a fixed order: thread t of H / 8 sums its 8 columns [8t, 8t + 8) in order (fadd of fmul, no
//        FMA), a warp's 32 sums by an xor tree (16, 8, 4, 2, 1), the H / 256 warps' sums in warp order — per row,
//        whatever M (batch-invariant)
//   y8, ys (optional, null: none): y as the W8A8 operand of the next FP8-block GEMM — ActF32 (kernels/gemm/
//        gemm_act.cuh act_q8_group: e4m3 a 1 × 128 group, fp32 scale amax / 448): the bytes that GEMM's own
//        activation quantization writes from y
struct ArNorm {
  const void* part = nullptr;  // [M] rows at part + m·ld_part (fp32 or bf16 by f32); the fused call: null = posted
  long long ld_part = 0;       // (the producer wrote this rank's rows at post_dst().at(), H elements a row, packed);
                               // add_rmsnorm: null = no sum (h = res)
  bool f32 = true;
  const bf16* res = nullptr;   // the residual rows (required)
  long long ld_res = 0;
  bf16* res_out = nullptr;
  long long ld_res_out = 0;
  const bf16* w = nullptr;     // [H] the norm's weight
  float eps = 1e-5f;
  bf16* y = nullptr;           // the norm's output rows (required)
  long long ld_y = 0;
  uint8_t* y8 = nullptr;       // [M] rows of H e4m3 bytes (ld_y8 bytes apart)
  long long ld_y8 = 0;
  float* ys = nullptr;         // [M] rows of H / 128 fp32 scales (ld_ys floats apart)
  long long ld_ys = 0;
  int H = 0, M = 0;
  enum class Rule : unsigned char { kTwice = 0, kOnce = 1 };  // y's rounding rule (above); a model's rule, not a patch
  Rule rule = Rule::kTwice;
};

// all_reduce_add_norm with part = null (Pico's posted partials): where a producer kernel writes this rank's
// contribution to the transport's NEXT call — read on the GPU (the slot turns with every call, also in graph replays).
// The producer runs on the stream of the call, after the transport's previous call and before this one, with no other
// collective of this transport between them (no asynchronous ticket outstanding: Comm refuses the posted call then);
// at most cap bytes. Read at() after the producer's griddepcontrol.wait when it is a programmatic dependent.
struct PostDst {
  char* own = nullptr;                      // slot 0's own send buffer
  long long slot = 0;                       // bytes from one slot's own send buffer to the next
  long long cap = 0;                        // bytes a contribution may have
  int slots = 0;                            // buffer sets
  const unsigned long long* seq = nullptr;  // device: the transport's last finished call
  __host__ __device__ char* at() const {
    return own + ((*reinterpret_cast<const volatile unsigned long long*>(seq) + 1) % unsigned(slots)) * slot;
  }
};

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

  // The head-keyed exchange (optional; the ring: kernels/comm/ring.h): np ≤ kA2aMaxPieces pieces of rows [M] (A2aPiece
  // above) — rank k receives every rank's part k. Bytes moved, no arithmetic. bg: issued under compute (few CTAs).
  // Without it Comm does world 2 itself (the peer's part as a row gather + the own part's copy) and stops at world > 2
  virtual bool has_all_to_all() const { return false; }
  virtual void all_to_all(const A2aPiece* p, int np, int M, cudaStream_t s, bool bg) {
    (void)p, (void)np, (void)M, (void)s, (void)bg;
    qlog::fail("comm", "%s transport: no all_to_all", name());
  }
  // The all-reduce of a.part fused with the residual add and the RMSNorm (ArNorm above; optional: the ring). Without
  // it Comm runs the all-reduce on a copy and then add_rmsnorm (the same bits; no posted partials)
  virtual bool has_add_norm() const { return false; }
  virtual void all_reduce_add_norm(const ArNorm& a, cudaStream_t s) {
    (void)a, (void)s;
    qlog::fail("comm", "%s transport: no all_reduce_add_norm", name());
  }
  virtual bool post_dst(PostDst* d) const { (void)d; return false; }  // posted partials (ArNorm.part null) possible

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
// channel / channels: P714 (core/comm.h) — Comm's second ring for its gathers (kernels/comm/ring.h)
std::unique_ptr<Transport> make_ring_transport(const Topo& t, size_t max_elems, int channel = 0, int channels = 1);

}  // namespace PLUS_NS
