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
//     so a captured graph's replays advance them by themselves; flags compare the low 32 bits of seq for equality (a
//     slot holds s − 3 or s), the high 32 bits carry n
// Calls larger than the staging (max_elems) are split into several calls here.
//
// P709 ring_bulk (N = 3 or 4; the base above stays as it is with the patch off). The same sums, the same bits:
//   - reduce-scatter posts (a post's high word carries kOpRS): slice k = [k·q, (k + 1)·q) of an n-byte post (q = n / N)
//     goes to rank k only — to a neighbour its slice (B) and its share of the opposite rank's slice (A, relayed on:
//     [h, q) through next, [0, h) through prev, h = split_at(q)); 0.5 n a link and direction instead of 1.5 n.
//     reduce_scatter_bf16 posts them; the owner sums its slice in rank order as before. A part longer than a piece
//     (XX_RING_BULK_KB / N) goes in pieces, one post each, pipelined as the all-reduce below (k_rsbulk: the next piece
//     copied while one travels, posted when every rank's previous piece has arrived, the sum under the next transfer)
//   - all-reduces from XX_RING_BULK_FROM bytes (default 224 KiB: where it overtakes the all-exchange; a multiple of 16·N,
//     16-byte aligned): one kernel,
//     chunks of XX_RING_BULK_KB (8192, ≤ the staging), each a reduce-scatter post and an all-exchange post of the
//     summed slices (0.875 n a link and direction); the owner writes its summed slice to out and to the next post's
//     send buffer; the next chunk's slices are copied while the all-gather travels and posted as soon as it arrived,
//     the copy-out runs under that reduce-scatter. A rank posts s + 2 after consuming s and seeing every rank's s + 1
//     arrive — the three buffer sets and the relay rule above hold for it (Pico's bulk all-reduce argument). Large
//     calls use XX_RING_BULK_BLOCKS (16) blocks, the copies under a transfer only XX_RING_BULK_COPY_BLOCKS (4) of them:
//     fewer DRAM requests beside the NIC's DMA (64 MiB: all 16 5.93 ms, 8 5.57, 4 5.32)
//   - rails by direction (kBal, after gr8's non-striped per-peer rails): every byte toward next — parts A and B and
//     the relays — on rail 0, toward prev on the last rail; each PCIe x4 function (rail) then carries one direction,
//     1.5 n of an all-exchange and 0.5 n of a reduce-scatter (base: rail 1 carried 2 n of every 3 n a node sends),
//     and a direction's relays stay on one QP (in order: the relay rule above counts their completions)
//
// P710 row exchange (exchange_rows, core/transport.h; N = 3 or 4 with P709 on — else the all-gather): an all-gather
// whose rows only their owners read. The rows are cut in N parts (part k = the rows rank k owns); the stream of a call
// = slice k the rows of part k, posted as P709's reduce-scatter post, so slice k reaches rank k only: 0.5 n a link and
// direction instead of 1.5 n, at N = 4 ¾ n copied in and ¾ n placed instead of n and 3 n. The consumer (k_xchg) places, for every
// other origin, the bytes of its own slice at the all-gather's places of its own rows — bytes moved, no sums. The
// post, its relays, flags and flow control are the reduce-scatter's (nothing new on the wire).
//
// Measured on the four-node ring A–D (test_comm --bench, graph replays; test_ring --large, eager): all-reduce bf16
// [1 / 8 / 32, 8192] 15.3 / 39.8 / 113 → 14.9 / 32.4 / 69.2 µs, [1 / 8 / 32, 16384] 20.8 / 66.2 / 203 → 19.6 / 48.3 /
// 110.4 µs, [4096, 8192] 64 MiB 12.71 → 5.32 ms (12.6 GB/s; the transfer alone 4.65 ms), [4096, 16384] 128 MiB 25.35
// → 11.71 ms (copies on all 16 blocks); reduce-scatter 32 MiB (8 MiB a part) 5.75 → 1.60 ms (one post a call 1.81),
// 16 MiB 2.81 → 0.78 ms. A node sends 1.75 n through two PCIe x4 functions (~13.6 GB/s each, gr8's
// ib_write_bw on the same cards: one 109 Gb/s, both 196): ~15.5 GB/s is the bound.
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
  void exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool bg) override;  // P710 (above)

  // tests: a host barrier over the bootstrap sockets (every rank), the proxy's counters {posted, relayed to next,
  // relayed to prev, relays held for the other direction, send-queue retries}
  void barrier();
  void stats(unsigned long long out[5]) const;
  int proxy_cpu() const;
  // tests (P709, every rank alike; ≥ 0 / > 0 to change): the bulk all-reduce's threshold (bytes), chunk KiB, blocks;
  // skip (≥ 0): 7 = the bulk kernel's copies and sums left out — the transfer and the protocol alone (results garbage)
  // copy_blocks (≥ 0): the blocks that do the copies under a transfer (0: all); rs_pipe (≥ 0): 0 = reduce-scatters as
  // one post a call (k_reduce), 1 = in pieces (k_rsbulk, the default)
  void tune(long long bulk_from, int bulk_kb, int bulk_blocks, int skip = -1, int copy_blocks = -1, int rs_pipe = -1);

  struct Impl;

 private:
  std::unique_ptr<Impl> d_;
};

}  // namespace PLUS_NS
