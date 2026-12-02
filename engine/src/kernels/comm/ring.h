// ring.h — RingRdma: the world > 2 Transport (core/transport.h, docs/iface.md §4) over the CX7 ring
// A0 → B1 → C2 → D3 → A0 (general N ≥ 3): each rank talks to its two neighbours only, over their rails (two per
// cable: one QP per rail and neighbour); a rank further round the ring is reached through the neighbours' CPU proxies
// (relay) — no IP routing, no NIC forwarding, nothing changed on the host.
//
// Design after Pico's four-box ring (DeepSeekV4.1-Flash-Pico ds41f-4xgx10-switchless engine/comm, docs/ring.md):
// every collective is an all-exchange — each rank's contribution reaches every other rank — then the consumer works
// on the N contributions in place, in rank order, so every rank computes the same bits:
//   all-reduce      fp32 adds in rank order ((c0 + c1) + c2) + …, one rounding at the end (bf16(fp32 sum); fp32 calls
//                   keep the fp32 sum). N = 2 would give today's bf16(float(a) + float(b)).
//   reduce-scatter  the same sums, only this rank's part written (the contribution is the whole [world·n] buffer)
//   all-gather      rank k's bytes placed at off + k·stride, unchanged
//
// Wire protocol (one host region per rank, same layout everywhere: remote address = peer base + the same offset):
//   - buffers: slot p = seq % 3 (kSlots), per slot one cap-byte buffer per origin rank (own = the send buffer), and
//     per slot, origin and part one 64-byte flag line; per slot one doorbell (GPU → proxy)
//   - a contribution of n bytes is two parts, P0 = [0, h) and P1 = [h, n), h = (n / 2) & ~63 (P0 empty below 128 B)
//   - receiver x gets origin o's part p from the side nearer to o: clockwise (through o + 1, …) when the clockwise
//     distance d = (x − o) mod N is below N − d, counter-clockwise when above, and when equal (the opposite rank of
//     an even ring) P1 clockwise and P0 counter-clockwise (half of it each way round)
//   - post: the GPU copies its contribution into its send buffer, then writes the doorbell {seq, n} (release, system
//     scope); the proxy writes both parts to both neighbours, each part followed by an 8-byte inline flag WRITE
//     {seq, n} on the same QP (RC: the flag lands after the data). The part a neighbour relays further goes first;
//     from kSplitFrom bytes the two parts go on the two rails at once
//   - relay: when a part from prev (clockwise) arrives that next needs, the proxy writes it on to next from where it
//     landed (and likewise from next to prev) — on the relay rail (the last one), with its flag after it
//   - consume: block 0 of the consuming kernel polls the 2·(N − 1) arrival flags and its own doorbell (a grid
//     barrier), then releases the other blocks through device memory; received bytes are read with ld.global.cv
//   - flow control without credits: a rank posts s only after it consumed s − 1, which needs every rank's s − 1, which
//     each posted after consuming s − 2: so a buffer of slot s % 3 is free on every rank when s arrives. The relay
//     sources are read by the NIC asynchronously: a relay of s in one direction is posted only after the relays of
//     s − 1 in the other direction completed (CQE) — before the upstream neighbour can overwrite the source with
//     s + 3, the origin must have consumed s + 2, which needs this rank's relay of s + 2 the other way, posted after
//     the relays of s + 1 (and so of s, same QP, in order) this way completed
//   - sequence numbers live in device memory (the last finished call; the consuming kernel's last block advances it),
//     so a captured graph's replays advance them by themselves (graph_seq is not needed); flags compare the low 32
//     bits of seq for equality (a slot holds s − 3 or s), the high 32 bits carry n
// Calls larger than the staging (max_elems) are split into several calls here.
//
// Settings (environment, XX_ = the engine's prefix): XX_RDMA_TIMEOUT_S=s — a GPU wait longer than s seconds traps
// (default 0: wait forever, as NCCL); XX_RING_BOOT_S (300) — the bootstrap's limit (a neighbour that never connects
// stops the rank, never an endless wait); XX_RING_CPU=n — the proxy's CPU (default: the highest-capacity CPU; −1 =
// unpinned); XX_RING_BLOCKS (32) — a call's grid cap (≤ 48: every block of a waiting kernel must be resident);
// XX_RDMA_GID_INDEX overrides the GID search of a rail with gid_index −1.
#pragma once
#include <cuda_runtime.h>

#include <memory>

#include "core/transport.h"

namespace PLUS_NS {

class RingRdma final : public Transport {
 public:
  // TCP bootstrap with the neighbours on the ring links: this rank listens on prev rail 0's address, port + 1 (port +
  // 1 + rank when both sides use one address — a one-node loopback test), and connects to next's. max_elems: bf16
  // elements of one call's contribution (the staging per origin and slot is twice that many bytes).
  RingRdma(const Topo& t, size_t max_elems);
  ~RingRdma() override;  // a barrier with every rank first: call after the GPU work that uses it has finished
  RingRdma(const RingRdma&) = delete;
  RingRdma& operator=(const RingRdma&) = delete;

  const char* name() const override { return "ring"; }
  int world() const override;
  int rank() const override;
  int rails() const override;
  size_t max_elems() const override;

  void all_reduce_bf16(bf16* buf, size_t n, cudaStream_t s) override;
  void all_reduce_f32(float* buf, size_t n, cudaStream_t s) override;
  void reduce_scatter_bf16(bf16* buf, size_t n, cudaStream_t s) override;
  void all_gather(const AgPiece* p, int np, int M, cudaStream_t s, bool bg) override;

  // tests: a host barrier over the bootstrap sockets (every rank), the proxy's counters {posted, relayed to next,
  // relayed to prev, relays held for the other direction, send-queue retries}
  void barrier();
  void stats(unsigned long long out[5]) const;
  int proxy_cpu() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> d_;
};

}  // namespace PLUS_NS
