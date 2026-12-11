// ring.cu — RingRdma (contract in ring.h, core/transport.h): GPU kernels, the CPU proxy thread and the ibverbs setup.
// After Pico (DeepSeekV4.1-Flash-Pico, MIT, Copyright (c) 2026 Andy Shu; ds41f-4xgx10-switchless/engine/comm ring.cpp,
// ring_dev.cuh, collectives.cu): the all-exchange with neighbour relays, the three buffer sets and their flow control,
// the device-side sequence numbers and the grid publish / wait. Written anew for general N, the iface 1 Transport and
// this tree's conventions. P709 ring_bulk (ring.h) after Pico's reduce-scatter posts and bulk all-reduce
// (collectives.cu allreduce_bulk_kernel, ring.cpp direct_segs / relay_seg), with the next chunk's copy moved off the
// critical path; the relay rails balanced per direction after gr8's fabric (non-striped dual-rail balance).
#include "kernels/comm/ring.h"

#include <arpa/inet.h>
#include <cuda.h>  // driver types only (entry points taken at run time)
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/names.h"
#include "kernels/gemm/gemm_act.cuh"  // ActF32 (all_reduce_add_norm's optional FP8-block operand)
#include "model/patches.h"

namespace PLUS_NS {
namespace {

constexpr int kSlots = 3;           // buffer sets: call s uses set s % 3
constexpr int kMaxWorld = 16;       // block 0's first warp polls 2·(N − 1) flags + the own doorbell
constexpr int kMaxRails = 4;
constexpr int kLine = 64;           // one flag / doorbell per cache line
constexpr uint32_t kSplitFrom = 4096;  // contributions from this many bytes send their two parts on two rails at once
constexpr int kThreads = 1024;      // one 16-byte unit per thread up to 16 KiB in one block
constexpr int kMaxBlocks = 32;      // default grid cap (XX_RING_BLOCKS): a waiting kernel's blocks must all be resident
                                    // (GB10: one 1024-thread block per SM, 48 SMs)
constexpr int kSqDepth = 1024, kCqDepth = 4096, kSignalEvery = 128;
constexpr uint32_t kMagic = 0x474e4952;  // "RING"
// a post's high word (doorbell and flags; a relay takes it from the flag it forwards): its bytes | these bits (P709)
constexpr uint32_t kOpRS = 0x80000000u;  // reduce-scatter post: slice k of the n bytes (n / N each) for rank k only
constexpr uint32_t kBal = 0x40000000u;   // rails by direction: everything toward next on rail 0, toward prev on the
                                         // last (each PCIe function one direction's bytes, relays included)
constexpr uint32_t kBytes = 0x3fffffffu;

// ---- layout (byte offsets in the region; the same on every rank) ----------------------------------------------------
struct Layout {
  int world = 0;
  size_t cap = 0, flags = 0, posts = 0, total = 0;
  size_t data(int p, int o) const { return (size_t(p) * world + o) * cap; }
  size_t flag(int p, int o, int part) const { return flags + ((size_t(p) * world + o) * 2 + part) * kLine; }
  size_t post(int p) const { return posts + size_t(p) * kLine; }
};
Layout make_layout(int world, size_t cap) {
  Layout L;
  L.world = world;
  L.cap = (cap + 4095) & ~size_t(4095);
  L.flags = size_t(kSlots) * world * L.cap;
  L.posts = L.flags + size_t(kSlots) * world * 2 * kLine;
  L.total = L.posts + size_t(kSlots) * kLine;
  return L;
}

// a flag / doorbell word: low 32 bits the call's seq (compared for equality: a slot holds s − 3 or s), high 32 its bytes
// (| kOpRS / kBal)
__host__ __device__ __forceinline__ unsigned long long fword(unsigned long long s, uint32_t hi) {
  return (static_cast<unsigned long long>(hi) << 32) | uint32_t(s);
}
// the split of an n-byte contribution: P0 = [0, h), P1 = [h, n)
__host__ __device__ __forceinline__ uint32_t split_at(uint32_t n) { return (n / 2) & ~63u; }
// receiver at clockwise distance d (counter-clockwise N − d) from the origin gets part p clockwise / counter-clockwise
inline bool via_cw(int d, int N, int p) { return d < N - d || (d == N - d && p == 1); }
inline bool via_ccw(int d, int N, int p) { return d < N - d || (d == N - d && p == 0); }

// What `sender`'s post (high word hi) sends one neighbour: A, the part it relays on (sent first, flag index 1 toward
// next, 0 toward prev), then B (the other index). All-exchange: next relays P1 = [h, n), prev P0 = [0, h). Reduce-scatter
// (P709, N 3 or 4; slice k = [k·q, (k + 1)·q), q = n / N, for rank k): B = the neighbour's slice; A = its share of the
// opposite rank's slice (N = 4: [h, q) of it through next, [0, h) through prev, h = split_at(q); N = 3: empty). Every
// byte lands at its offset in the receiver's buffer of the origin.
struct Seg {
  uint32_t off, len;
};
inline void segs(int sender, int N, bool to_next, uint32_t hi, Seg& a, Seg& b) {
  const uint32_t n = hi & kBytes;
  if (hi & kOpRS) {
    const uint32_t q = n / uint32_t(N), h = split_at(q), opp = uint32_t((sender + 2) % N) * q;
    b = {uint32_t(to_next ? (sender + 1) % N : (sender + N - 1) % N) * q, q};
    a = N != 4 ? Seg{0, 0} : to_next ? Seg{opp + h, q - h} : Seg{opp, h};
  } else {
    const uint32_t h = split_at(n);
    a = to_next ? Seg{h, n - h} : Seg{0, h};
    b = to_next ? Seg{0, h} : Seg{h, n - h};
  }
}

// ---- device ----------------------------------------------------------------------------------------------------------
struct Chan {  // by value to every kernel
  char* base;                 // the region (GPU view = CPU view)
  int rank, world;
  size_t cap, flags, posts;
  unsigned long long* seq;    // device: [0] last finished call, [1] last call whose arrival block 0 has seen
  unsigned int* cnt;          // device: [0] blocks posted, [1] blocks finished
  long long timeout_ns;
};
__device__ __forceinline__ char* dbuf(const Chan& c, int p, int o) { return c.base + (size_t(p) * c.world + o) * c.cap; }
__device__ __forceinline__ unsigned long long* dflag(const Chan& c, int p, int o, int part) {
  return reinterpret_cast<unsigned long long*>(c.base + c.flags + ((size_t(p) * c.world + o) * 2 + part) * kLine);
}
__device__ __forceinline__ unsigned long long* dpost(const Chan& c, int p) {
  return reinterpret_cast<unsigned long long*>(c.base + c.posts + size_t(p) * kLine);
}
__device__ __forceinline__ unsigned long long ld_acq_sys(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acq_gpu(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_gpu(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// received bytes: never served from a line cached by an earlier call on the same buffer set
__device__ __forceinline__ uint4 ld_cv16(const char* p) { return __ldcv(reinterpret_cast<const uint4*>(p)); }

// the call about to run (every block reads the same value: the previous call's last block wrote it before this kernel)
__device__ __forceinline__ unsigned long long next_seq(const Chan& c) {
  return *reinterpret_cast<volatile unsigned long long*>(c.seq) + 1;
}

// every block, after writing its part of the send buffer: the last block to arrive rings the doorbell {s, n | bits}
__device__ __forceinline__ void post_grid(const Chan& c, unsigned long long s, uint32_t n) {
  __syncthreads();
  if (threadIdx.x == 0) {
    bool last = gridDim.x == 1;
    if (!last) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      last = atomicAdd(&c.cnt[0], 1u) == gridDim.x - 1;
      if (last) {
        c.cnt[0] = 0;
        asm volatile("fence.acq_rel.sys;" ::: "memory");
      }
    }
    if (last) st_rel_sys(dpost(c, int(s % kSlots)), fword(s, n));
  }
}

// every block: until the N − 1 other contributions to s are complete (2 flags each) — block 0's first warp polls them
// and the own doorbell (so no block passes before every block posted: a grid barrier), then releases the others
__device__ __forceinline__ void wait_all(const Chan& c, unsigned long long s) {
  const uint32_t want = uint32_t(s);
  const int p = int(s % kSlots), nw = 2 * (c.world - 1);
  if (blockIdx.x == 0) {
    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      const unsigned long long* f = nullptr;
      if (lane < nw) {
        const int k = lane >> 1;
        f = dflag(c, p, k < c.rank ? k : k + 1, lane & 1);
      } else if (lane == nw) {
        f = dpost(c, p);
      }
      bool ok = lane > nw;
      const unsigned long long t0 = c.timeout_ns ? gtimer() : 0;
      for (unsigned it = 0; !__all_sync(0xffffffffu, ok); it++) {
        if (!ok) ok = uint32_t(ld_acq_sys(f)) == want;
        if (c.timeout_ns && (it & 1023) == 1023 && (long long)(gtimer() - t0) > c.timeout_ns) {
          if (!ok) printf("[ring] rank %d GPU wait timeout · call %llu · flag %d (origin %d part %d) = %llu\n", c.rank, s,
                          lane, lane < nw ? ((lane >> 1) < c.rank ? (lane >> 1) : (lane >> 1) + 1) : c.rank, lane & 1,
                          ld_acq_sys(f));
          __trap();
        }
      }
    }
    __syncthreads();
    if (threadIdx.x == 0 && gridDim.x > 1) st_rel_gpu(&c.seq[1], s);
  } else {
    if (threadIdx.x == 0) {
      const unsigned long long t0 = c.timeout_ns ? gtimer() : 0;
      for (unsigned it = 0; ld_acq_gpu(&c.seq[1]) < s; it++)
        if (c.timeout_ns && (it & 1023) == 1023 && (long long)(gtimer() - t0) > c.timeout_ns) __trap();
    }
    __syncthreads();
  }
}

// every block, once it no longer reads the contributions: the last one advances the call count
__device__ __forceinline__ void finish_grid(const Chan& c, unsigned long long s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    if (gridDim.x == 1 || atomicAdd(&c.cnt[1], 1u) == gridDim.x - 1) {
      if (gridDim.x > 1) c.cnt[1] = 0;
      *reinterpret_cast<volatile unsigned long long*>(c.seq) = s;
    }
  }
}

// 16 bytes = 8 bf16 or 4 fp32; the sum of the N contributions' unit at byte offset off, in rank order, fp32 adds,
// rounded once (bf16) — the same expression on every rank. own (P709's bulk): this rank's contribution read there
// (device memory) instead of from its send buffer
template <bool F32>
__device__ __forceinline__ uint4 sum16(const Chan& c, int p, size_t off, const char* own = nullptr) {
  float a[8];
  constexpr int E = F32 ? 4 : 8;
  auto unit = [&](int k) {
    return own && k == c.rank ? *reinterpret_cast<const uint4*>(own) : ld_cv16(dbuf(c, p, k) + off);
  };
  {
    const uint4 v = unit(0);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if constexpr (F32) {
        a[j] = __uint_as_float(w[j]);
      } else {
        a[2 * j] = __uint_as_float(w[j] << 16), a[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
      }
    }
  }
  for (int k = 1; k < c.world; k++) {
    const uint4 v = unit(k);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if constexpr (F32) {
        a[j] = __fadd_rn(a[j], __uint_as_float(w[j]));
      } else {
        a[2 * j] = __fadd_rn(a[2 * j], __uint_as_float(w[j] << 16));
        a[2 * j + 1] = __fadd_rn(a[2 * j + 1], __uint_as_float(w[j] & 0xffff0000u));
      }
    }
  }
  uint32_t o[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    if constexpr (F32) {
      o[j] = __float_as_uint(a[j]);
    } else {
      const __nv_bfloat162 b = __floats2bfloat162_rn(a[2 * j], a[2 * j + 1]);
      memcpy(&o[j], &b, 4);
    }
  }
  (void)E;
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// 16-byte unit i of [p, p + n): the bytes as a uint4 (zero-filled past n; 2-byte granularity when not whole / aligned)
__device__ __forceinline__ uint4 load_unit(const char* p, size_t i, size_t n, bool vec) {
  const size_t b = 16 * i;
  if (vec && b + 16 <= n) return *reinterpret_cast<const uint4*>(p + b);
  uint16_t h[8] = {};
  for (int j = 0; j < 8 && b + 2 * j < n; j++) h[j] = reinterpret_cast<const uint16_t*>(p + b)[j];
  uint4 v;
  memcpy(&v, h, 16);
  return v;
}
__device__ __forceinline__ void store_unit(char* p, size_t i, size_t n, bool vec, uint4 v) {
  const size_t b = 16 * i;
  if (vec && b + 16 <= n) {
    *reinterpret_cast<uint4*>(p + b) = v;
    return;
  }
  uint16_t h[8];
  memcpy(h, &v, 16);
  for (int j = 0; j < 8 && b + 2 * j < n; j++) reinterpret_cast<uint16_t*>(p + b)[j] = h[j];
}

// all-reduce (P = 1: in [0, pb)) and reduce-scatter (P = world: part k = in + k·ld, pb bytes each; this rank sums part
// `rank`): copy the P parts into the send buffer (contiguous), post, wait, sum the summed range [so, so + sb) of the
// contributions in rank order into out. bits: the post's kOpRS / kBal (P709)
template <bool F32>
__global__ void __launch_bounds__(kThreads) k_reduce(Chan c, const char* in, size_t ld, uint32_t pb, int P, char* out,
                                                     uint32_t so, uint32_t sb, uint32_t bits) {
  const unsigned long long s = next_seq(c);
  const int p = int(s % kSlots);
  const size_t t0 = size_t(blockIdx.x) * kThreads + threadIdx.x, st = size_t(gridDim.x) * kThreads;
  const bool vin = ((reinterpret_cast<uintptr_t>(in) | (P > 1 ? ld : 0)) & 15) == 0;
  const bool vout = (reinterpret_cast<uintptr_t>(out) & 15) == 0;
  char* snd = dbuf(c, p, c.rank);
  const uint32_t nb = pb * uint32_t(P);
  if (P == 1) {
    for (size_t i = t0; i < (nb + 15) / 16; i += st)
      *reinterpret_cast<uint4*>(snd + 16 * i) = load_unit(in, i, nb, vin);
  } else {  // pb a multiple of 16 (checked by the host)
    const size_t up = pb / 16;
    for (size_t i = t0; i < size_t(nb) / 16; i += st) {
      const size_t k = i / up, j = i - k * up;
      *reinterpret_cast<uint4*>(snd + 16 * i) = load_unit(in + k * ld, j, pb, vin);
    }
  }
  post_grid(c, s, nb | bits);
  wait_all(c, s);
  for (size_t i = t0; i < (sb + 15) / 16; i += st) store_unit(out, i, sb, vout, sum16<F32>(c, p, so + 16 * i));
  finish_grid(c, s);
}

// P709 ring_bulk — all-reduce of nb bytes (a multiple of 16·N) in chunks of ≤ chunk bytes (a multiple of 16·N), each a
// reduce-scatter post (slice k of the chunk for rank k) and an all-exchange post of the summed slices: rank r sums its
// slice in rank order — fp32 adds, one rounding: k_reduce's bits — into out and into the next post's send buffer. The
// next chunk's slices are copied into their send buffer while the all-gather travels and posted as soon as it has
// arrived; the copy-out runs under that reduce-scatter. Posts s + 2 only after consuming s and seeing every rank's
// s + 1 (Pico's bulk rule: the three buffer sets hold it — ring.h). This rank's own slice is read from in (never
// copied); in == out allowed (each unit read before it is written, by the same thread or behind a wait_all).
template <bool F32>
__global__ void __launch_bounds__(kThreads) k_bulk(Chan c, const char* in, char* out, size_t nb, uint32_t chunk,
                                                   uint32_t bal, uint32_t skip, uint32_t cb) {  // skip: tests (tune)
  const unsigned long long s0 = next_seq(c);
  const size_t t0 = size_t(blockIdx.x) * kThreads + threadIdx.x, st = size_t(gridDim.x) * kThreads;
  // the copies run under a transfer: on the first cb blocks only (0: all) — fewer DRAM requests beside the NIC's
  const bool cp = !cb || blockIdx.x < cb;
  const size_t cst = (cb ? size_t(cb) : size_t(gridDim.x)) * kThreads;
  const int N = c.world, r = c.rank;
  const uint32_t C = uint32_t((nb + chunk - 1) / chunk);
  auto len = [&](uint32_t i) { return uint32_t(nb - size_t(i) * chunk < chunk ? nb - size_t(i) * chunk : chunk); };
  // the other ranks' slices of chunk i → the send buffer of s (all: every block — nothing in flight)
  auto copy = [&](uint32_t i, unsigned long long s, bool all) {
    if ((skip & 1) || !(all || cp)) return;
    const size_t cs = all ? st : cst;
    const size_t q = len(i) / uint32_t(N);
    const char* src = in + size_t(i) * chunk;
    char* snd = dbuf(c, int(s % kSlots), r);
    for (int k = 0; k < N; k++)
      if (k != r)
        for (size_t u = t0; u < q / 16; u += cs)
          *reinterpret_cast<uint4*>(snd + k * q + 16 * u) = *reinterpret_cast<const uint4*>(src + k * q + 16 * u);
  };
  auto reduce = [&](uint32_t i, unsigned long long s) {  // wait for s, sum this rank's slice, post it as s + 1
    const uint32_t q = len(i) / uint32_t(N);
    wait_all(c, s);
    const size_t off = size_t(r) * q;
    const char* own = in + size_t(i) * chunk + off;
    char* dst = out + size_t(i) * chunk + off;
    char* red = dbuf(c, int((s + 1) % kSlots), r);
    const int p = int(s % kSlots);
    for (size_t u = t0; u < ((skip & 2) ? 0 : q / 16); u += st) {
      const uint4 v = sum16<F32>(c, p, off + 16 * u, own + 16 * u);
      *reinterpret_cast<uint4*>(red + 16 * u) = v;
      *reinterpret_cast<uint4*>(dst + 16 * u) = v;
    }
    post_grid(c, s + 1, q | bal);
  };
  // the other ranks' summed slices of chunk i (post s) → out (all: every block — the last, nothing in flight)
  auto gather = [&](uint32_t i, unsigned long long s, bool all) {
    if ((skip & 4) || !(all || cp)) return;
    const size_t cs = all ? st : cst;
    const size_t q = len(i) / uint32_t(N);
    char* dst = out + size_t(i) * chunk;
    const int p = int(s % kSlots);
    for (int k = 0; k < N; k++)
      if (k != r) {
        const char* src = dbuf(c, p, k);
        for (size_t u = t0; u < q / 16; u += cs)
          *reinterpret_cast<uint4*>(dst + k * q + 16 * u) = ld_cv16(src + 16 * u);
      }
  };
  copy(0, s0, true);
  post_grid(c, s0, len(0) | kOpRS | bal);
  for (uint32_t i = 0; i < C; i++) {
    const unsigned long long s = s0 + 2ull * i;
    reduce(i, s);
    if (i + 1 < C) copy(i + 1, s + 2, false);  // (its buffer set held s − 1: every rank has it, wait_all(s) above)
    wait_all(c, s + 1);
    if (i + 1 < C) post_grid(c, s + 2, len(i + 1) | kOpRS | bal);
    gather(i, s + 1, i + 1 == C);
  }
  finish_grid(c, s0 + 2ull * C - 1);
}

// P709 — reduce-scatter in pieces: part k = in + k·ld (pb bytes each, k = 0 … N − 1), piece j = bytes [j·pc, …) of every
// part, one reduce-scatter post a piece (slice k = part k's piece, for rank k). Rank r sums its part's piece in rank order
// (k_reduce's sums; its own from in) into out. The next piece is copied while one travels and posted as soon as every
// rank's previous piece has arrived (s + 1 after seeing every rank's s and consuming s − 1: k_bulk's rule); the sum of
// piece j runs under piece j + 1's transfer. in == out's part allowed (each unit read before it is written, by its thread).
__global__ void __launch_bounds__(kThreads) k_rsbulk(Chan c, const char* in, size_t ld, size_t pb, char* out,
                                                     uint32_t pc, uint32_t bal, uint32_t cb) {
  const unsigned long long s0 = next_seq(c);
  const size_t t0 = size_t(blockIdx.x) * kThreads + threadIdx.x, st = size_t(gridDim.x) * kThreads;
  const bool cp = !cb || blockIdx.x < cb;  // (as k_bulk: copies under a transfer on the first cb blocks)
  const size_t cst = (cb ? size_t(cb) : size_t(gridDim.x)) * kThreads;
  const int N = c.world, r = c.rank;
  const uint32_t J = uint32_t((pb + pc - 1) / pc);
  auto len = [&](uint32_t j) { return uint32_t(pb - size_t(j) * pc < pc ? pb - size_t(j) * pc : pc); };
  auto copy = [&](uint32_t j, unsigned long long s, bool all) {  // the other parts' piece j → the send buffer of s
    if (!(all || cp)) return;
    const size_t cs = all ? st : cst, q = len(j);
    char* snd = dbuf(c, int(s % kSlots), r);
    for (int k = 0; k < N; k++)
      if (k != r)
        for (size_t u = t0; u < q / 16; u += cs)
          *reinterpret_cast<uint4*>(snd + k * q + 16 * u) =
              *reinterpret_cast<const uint4*>(in + k * ld + size_t(j) * pc + 16 * u);
  };
  copy(0, s0, true);
  post_grid(c, s0, uint32_t(N) * len(0) | kOpRS | bal);
  if (J > 1) copy(1, s0 + 1, false);  // (its buffer set held s0 − 2: every rank has it — they all posted s0 − 1)
  for (uint32_t j = 0; j < J; j++) {
    const unsigned long long s = s0 + j;
    wait_all(c, s);
    if (j + 1 < J) post_grid(c, s + 1, uint32_t(N) * len(j + 1) | kOpRS | bal);
    const size_t q = len(j), off = size_t(r) * q;
    const char* own = in + r * ld + size_t(j) * pc;
    char* dst = out + size_t(j) * pc;
    for (size_t u = t0; u < q / 16; u += st)
      *reinterpret_cast<uint4*>(dst + 16 * u) = sum16<false>(c, int(s % kSlots), off + 16 * u, own + 16 * u);
    if (j + 2 < J) copy(j + 2, s + 2, false);  // (its buffer set held s − 1: every rank has it, wait_all(s) above)
  }
  finish_grid(c, s0 + J - 1);
}

// all-gather: the pieces of a row as one byte stream (rows in order, pieces in order within a row; widths multiples of
// 16, so a 16-byte unit never straddles a piece)
struct GDesc {
  const char* src[kAgMaxPieces];
  char* dst[kAgMaxPieces];  // row 0's place of rank 0 (dst + m0·dst_ld + off)
  long long sld[kAgMaxPieces], dld[kAgMaxPieces], stride[kAgMaxPieces];
  int pre[kAgMaxPieces];    // stream offset of piece j in a row
  int W, np;
};
__device__ __forceinline__ void gmap(const GDesc& g, size_t b, const char*& src, char*& dst0, long long& stride) {
  const uint32_t bu = uint32_t(b), m = bu / uint32_t(g.W);  // (a call's stream < 4 GiB)
  const int r = int(bu - m * uint32_t(g.W));
  int j = 0;
#pragma unroll
  for (int q = 1; q < kAgMaxPieces; q++)
    if (q < g.np && r >= g.pre[q]) j = q;
  const int o = r - g.pre[j];
  src = g.src[j] + size_t(m) * g.sld[j] + o;
  dst0 = g.dst[j] + size_t(m) * g.dld[j] + o;
  stride = g.stride[j];
}
__global__ void __launch_bounds__(kThreads) k_gather(Chan c, GDesc g, uint32_t nb, uint32_t bits) {
  const unsigned long long s = next_seq(c);
  const int p = int(s % kSlots);
  const size_t t0 = size_t(blockIdx.x) * kThreads + threadIdx.x, st = size_t(gridDim.x) * kThreads;
  char* snd = dbuf(c, p, c.rank);
  for (size_t i = t0; i < nb / 16; i += st) {
    const char* sp;
    char* d0;
    long long sd;
    gmap(g, 16 * i, sp, d0, sd);
    const uint4 v = *reinterpret_cast<const uint4*>(sp);
    *reinterpret_cast<uint4*>(snd + 16 * i) = v;
    char* own = d0 + c.rank * sd;
    if (own != sp) *reinterpret_cast<uint4*>(own) = v;  // (in place: the own part is already there)
  }
  post_grid(c, s, nb | bits);
  wait_all(c, s);
  for (size_t i = t0; i < nb / 16; i += st) {
    const char* sp;
    char* d0;
    long long sd;
    gmap(g, 16 * i, sp, d0, sd);
    for (int k = 0; k < c.world; k++)
      if (k != c.rank) *reinterpret_cast<uint4*>(d0 + k * sd) = ld_cv16(dbuf(c, p, k) + 16 * i);
  }
  finish_grid(c, s);
}

// P710 — row exchange (ring.h): an all-gather's rows cut in N parts of `part` rows (part k: the rows rank k owns), this
// call rows [j0, j0 + rows) of every part (g's addresses start at row j0). The post's stream: slice k = those rows of
// part k (k_gather's stream of them: rows in order, pieces in order within a row), q = rows · W bytes a slice, posted
// as a reduce-scatter post — slice k reaches rank k only. Byte b of slice k is byte v = b + k · gap of the all-gather's
// stream from row j0 (gap = (part − rows) · W); bytes of rows past the caller's M (v ≥ live) are neither sent nor
// placed. This rank copies the other ranks' slices into its send buffer (own ≠ 0: also its pieces of its own part's
// rows to their places, when a piece's source is another place), posts, waits for every rank's post, then places every
// other rank's slice `rank` at that rank's places of its own rows — the bytes and the places k_gather gives those rows.
__global__ void __launch_bounds__(kThreads) k_xchg(Chan c, GDesc g, uint32_t q, uint32_t gap, uint32_t live,
                                                   uint32_t own, uint32_t bits) {
  const unsigned long long s = next_seq(c);
  const int p = int(s % kSlots), N = c.world, r = c.rank;
  const size_t t0 = size_t(blockIdx.x) * kThreads + threadIdx.x, st = size_t(gridDim.x) * kThreads;
  char* snd = dbuf(c, p, r);
  const uint32_t nb = q * uint32_t(N);
  for (size_t i = t0; i < nb / 16; i += st) {
    const uint32_t b = uint32_t(16 * i), k = b / q, v = b + k * gap;
    if (v >= live || (int(k) == r && !own)) continue;
    const char* sp;
    char* d0;
    long long sd;
    gmap(g, v, sp, d0, sd);
    const uint4 x = *reinterpret_cast<const uint4*>(sp);
    if (int(k) != r) *reinterpret_cast<uint4*>(snd + b) = x;
    else if (d0 + r * sd != sp) *reinterpret_cast<uint4*>(d0 + r * sd) = x;
  }
  post_grid(c, s, nb | bits);
  wait_all(c, s);
  const uint32_t b0 = uint32_t(r) * q, v0 = b0 + uint32_t(r) * gap;
  for (size_t i = t0; i < q / 16; i += st) {
    const uint32_t o = uint32_t(16 * i);
    if (v0 + o >= live) break;  // (rows past M: the rest of this thread's units too)
    const char* sp;
    char* d0;
    long long sd;
    gmap(g, v0 + o, sp, d0, sd);
    for (int k = 0; k < N; k++)
      if (k != r) *reinterpret_cast<uint4*>(d0 + k * sd) = ld_cv16(dbuf(c, p, k) + b0 + o);
  }
  finish_grid(c, s);
}

// ---- P715 ring_nap (ring.h): the large calls in three kinds of kernels ------------------------------------------------
// k_rsbulk and k_gather cut at their waits: the copies and the sums / placements are theirs (the same units, the same
// sum16), a wait is one warp (k_nap), so no grid sits on SMs while the NIC moves the bytes. Every kernel of a call reads
// the same next_seq — the call's first post s0 (the call's last kernel advances the count); nothing here waits for
// another block, so a grid need not be resident at once and its blocks may be of any size (the loops stride by
// blockDim). g_nap_from: the bytes a post from which a call takes this form (0: never — ring_nap()).
std::atomic<long long> g_nap_from{0};

// every block, after copying bytes that a LATER kernel's doorbell posts: its writes visible at system scope (the NIC)
__device__ __forceinline__ void nap_publish() {
  __syncthreads();
  if (threadIdx.x == 0) asm volatile("fence.acq_rel.sys;" ::: "memory");
}

// One warp: until the N − 1 other contributions to post s0 + j are complete (wait_all's 2·(N − 1) flags; this rank's
// own doorbell needs no poll — the kernel that rang it ended before this one: stream order), sleeping between polls;
// then, hi ≠ 0, the doorbell of post s0 + j + 1 {seq, hi} (its bytes were copied by an earlier kernel of the call).
__global__ void __launch_bounds__(32) k_nap(Chan c, uint32_t j, uint32_t hi) {
  const unsigned long long s = next_seq(c) + j;
  const uint32_t want = uint32_t(s);
  const int p = int(s % kSlots), nw = 2 * (c.world - 1), lane = threadIdx.x;
  const unsigned long long* f = nullptr;
  if (lane < nw) {
    const int k = lane >> 1;
    f = dflag(c, p, k < c.rank ? k : k + 1, lane & 1);
  }
  bool ok = lane >= nw;
  const unsigned long long t0 = c.timeout_ns ? gtimer() : 0;
  for (unsigned it = 0; !__all_sync(0xffffffffu, ok); it++) {
    if (!ok) ok = uint32_t(ld_acq_sys(f)) == want;
    __nanosleep(200);
    if (c.timeout_ns && (it & 1023) == 1023 && (long long)(gtimer() - t0) > c.timeout_ns) {
      if (!ok) printf("[ring] rank %d GPU wait timeout (nap) · call %llu · flag %d (origin %d part %d) = %llu\n", c.rank, s,
                      lane, (lane >> 1) < c.rank ? (lane >> 1) : (lane >> 1) + 1, lane & 1, ld_acq_sys(f));
      __trap();
    }
  }
  if (lane == 0 && hi) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    st_rel_sys(dpost(c, int((s + 1) % kSlots)), fword(s + 1, hi));
  }
}

// k_rsbulk's copy: the other parts' piece j (q bytes each, at j·pc of every part) → the send buffer of post s; thread
// unit t0, stride cs units
__device__ __forceinline__ void nap_rs_copy(const Chan& c, const char* in, size_t ld, uint32_t pc, uint32_t j,
                                            unsigned long long s, size_t q, size_t t0, size_t cs) {
  char* snd = dbuf(c, int(s % kSlots), c.rank);
  for (int k = 0; k < c.world; k++)
    if (k != c.rank)
      for (size_t u = t0; u < q / 16; u += cs)
        *reinterpret_cast<uint4*>(snd + k * q + 16 * u) =
            *reinterpret_cast<const uint4*>(in + k * ld + size_t(j) * pc + 16 * u);
}
// Reduce-scatter (k_rsbulk's parts and pieces: part k = in + k·ld, pb bytes each; piece j = bytes [j·pc, …) of every
// part, post s0 + j), phase A: piece 0 copied and posted; piece 1 copied (on the first cb blocks, 0: all — posted by
// the first k_nap once every rank's piece 0 has arrived).
__global__ void __launch_bounds__(kThreads) k_rs_a(Chan c, const char* in, size_t ld, size_t pb, uint32_t pc,
                                                   uint32_t bal, uint32_t cb) {
  const unsigned long long s0 = next_seq(c);
  const size_t T = blockDim.x, t0 = size_t(blockIdx.x) * T + threadIdx.x, st = size_t(gridDim.x) * T;
  const bool cp = !cb || blockIdx.x < cb;
  const size_t cst = (cb ? size_t(cb) : size_t(gridDim.x)) * T;
  const uint32_t J = uint32_t((pb + pc - 1) / pc);
  auto len = [&](uint32_t j) { return uint32_t(pb - size_t(j) * pc < pc ? pb - size_t(j) * pc : pc); };
  nap_rs_copy(c, in, ld, pc, 0, s0, len(0), t0, st);
  post_grid(c, s0, uint32_t(c.world) * len(0) | kOpRS | bal);
  if (J > 1) {  // (its buffer set held s0 − 2: every rank has it — they all posted s0 − 1)
    if (cp) nap_rs_copy(c, in, ld, pc, 1, s0 + 1, len(1), t0, cst);
    nap_publish();
  }
}
// … phase B of piece j, after the k_nap that saw every rank's post s0 + j (and rang s0 + j + 1): this rank's part of
// the piece summed in rank order into out (sum16: k_reduce's sums; its own from in — in == out's part allowed, each unit
// read before it is written, by its thread), under piece j + 1's transfer; then piece j + 2 copied (its buffer set held
// s0 + j − 1: every rank has it, the k_nap before this kernel). The last piece's kernel ends the call.
__global__ void __launch_bounds__(kThreads) k_rs_b(Chan c, const char* in, size_t ld, size_t pb, char* out, uint32_t pc,
                                                   uint32_t j, uint32_t cb) {
  const unsigned long long s = next_seq(c) + j;
  const size_t T = blockDim.x, t0 = size_t(blockIdx.x) * T + threadIdx.x, st = size_t(gridDim.x) * T;
  const bool cp = !cb || blockIdx.x < cb;
  const size_t cst = (cb ? size_t(cb) : size_t(gridDim.x)) * T;
  const int r = c.rank;
  const uint32_t J = uint32_t((pb + pc - 1) / pc);
  auto len = [&](uint32_t i) { return uint32_t(pb - size_t(i) * pc < pc ? pb - size_t(i) * pc : pc); };
  const size_t q = len(j), off = size_t(r) * q;
  const char* own = in + r * ld + size_t(j) * pc;
  char* dst = out + size_t(j) * pc;
  for (size_t u = t0; u < q / 16; u += st)
    *reinterpret_cast<uint4*>(dst + 16 * u) = sum16<false>(c, int(s % kSlots), off + 16 * u, own + 16 * u);
  if (j + 2 < J) {
    if (cp) nap_rs_copy(c, in, ld, pc, j + 2, s + 2, len(j + 2), t0, cst);
    nap_publish();
  }
  if (j + 1 == J) finish_grid(c, s);
}
// All-gather (k_gather's stream), phase A: this rank's pieces → the send buffer (and its own places), post …
__global__ void __launch_bounds__(kThreads) k_g_a(Chan c, GDesc g, uint32_t nb, uint32_t bits) {
  const unsigned long long s = next_seq(c);
  const size_t T = blockDim.x, t0 = size_t(blockIdx.x) * T + threadIdx.x, st = size_t(gridDim.x) * T;
  char* snd = dbuf(c, int(s % kSlots), c.rank);
  for (size_t i = t0; i < nb / 16; i += st) {
    const char* sp;
    char* d0;
    long long sd;
    gmap(g, 16 * i, sp, d0, sd);
    const uint4 v = *reinterpret_cast<const uint4*>(sp);
    *reinterpret_cast<uint4*>(snd + 16 * i) = v;
    char* own = d0 + c.rank * sd;
    if (own != sp) *reinterpret_cast<uint4*>(own) = v;  // (in place: the own part is already there)
  }
  post_grid(c, s, nb | bits);
}
// … phase B, after the k_nap that saw every rank's post: the other ranks' bytes placed; ends the call.
__global__ void __launch_bounds__(kThreads) k_g_b(Chan c, GDesc g, uint32_t nb) {
  const unsigned long long s = next_seq(c);
  const int p = int(s % kSlots);
  const size_t T = blockDim.x, t0 = size_t(blockIdx.x) * T + threadIdx.x, st = size_t(gridDim.x) * T;
  for (size_t i = t0; i < nb / 16; i += st) {
    const char* sp;
    char* d0;
    long long sd;
    gmap(g, 16 * i, sp, d0, sd);
    for (int k = 0; k < c.world; k++)
      if (k != c.rank) *reinterpret_cast<uint4*>(d0 + k * sd) = ld_cv16(dbuf(c, p, k) + 16 * i);
  }
  finish_grid(c, s);
}

// ---- all_to_all (core/transport.h A2aPiece): the head-keyed exchange ---------------------------------------------------
// Rank r's stream for peer k: rows m < M in order, pieces in order within a row (W bytes a row; widths multiples of 16,
// so a 16-byte unit never straddles a piece) — byte b of it is src[j] + k·sk[j] + m·sld[j] + o and lands on rank k at
// dst[j] + r·dk[j] + m·dld[j] + o (k's own dst). A post j carries bytes [j·pc, j·pc + len_j) of every peer's stream,
// slice k = peer k's at k·len_j: P709's reduce-scatter post (bits kOpRS | kBal: slice k reaches rank k only) or, without
// it, an all-exchange post (every rank gets every slice; each reads its own). k_rsbulk's pipeline (ring.h P709): the
// next piece copied while one travels, posted as soon as every rank's previous piece has arrived, the placement of piece
// j under piece j + 1's transfer. own: this rank's own stream copied src → dst too (not in place), piece by piece.
struct ADesc {
  const char* src[kA2aMaxPieces];
  char* dst[kA2aMaxPieces];
  long long sld[kA2aMaxPieces], sk[kA2aMaxPieces], dld[kA2aMaxPieces], dk[kA2aMaxPieces];
  int pre[kA2aMaxPieces];  // stream offset of piece j in a row
  int W, np;
};
__device__ __forceinline__ void amap(const ADesc& g, uint32_t b, int& j, uint32_t& m, int& o) {
  m = b / uint32_t(g.W);
  const int r = int(b - m * uint32_t(g.W));
  j = 0;
#pragma unroll
  for (int q = 1; q < kA2aMaxPieces; q++)
    if (q < g.np && r >= g.pre[q]) j = q;
  o = r - g.pre[j];
}
__device__ __forceinline__ const char* asrc(const ADesc& g, int k, uint32_t b) {
  int j, o;
  uint32_t m;
  amap(g, b, j, m, o);
  return g.src[j] + k * g.sk[j] + size_t(m) * g.sld[j] + o;
}
__device__ __forceinline__ char* adst(const ADesc& g, int k, uint32_t b) {
  int j, o;
  uint32_t m;
  amap(g, b, j, m, o);
  return g.dst[j] + k * g.dk[j] + size_t(m) * g.dld[j] + o;
}
__global__ void __launch_bounds__(kThreads) k_a2a(Chan c, ADesc g, uint32_t L, uint32_t pc, uint32_t bits, uint32_t cb,
                                                  uint32_t own) {
  const unsigned long long s0 = next_seq(c);
  const size_t t0 = size_t(blockIdx.x) * kThreads + threadIdx.x, st = size_t(gridDim.x) * kThreads;
  const bool cp = !cb || blockIdx.x < cb;  // (k_rsbulk: copies under a transfer on the first cb blocks)
  const size_t cst = (cb ? size_t(cb) : size_t(gridDim.x)) * kThreads;
  const int N = c.world, r = c.rank;
  const uint32_t J = (L + pc - 1) / pc;
  auto len = [&](uint32_t j) { return L - j * pc < pc ? L - j * pc : pc; };
  auto copy = [&](uint32_t j, unsigned long long s, bool all) {  // every peer's piece j → the send buffer of s
    if (!(all || cp)) return;
    const size_t cs = all ? st : cst;
    const uint32_t q = len(j), b0 = j * pc;
    char* snd = dbuf(c, int(s % kSlots), r);
    for (int k = 0; k < N; k++) {
      if (k == r && !own) continue;
      for (size_t u = t0; u < q / 16; u += cs) {
        const uint32_t b = b0 + uint32_t(16 * u);
        const uint4 x = *reinterpret_cast<const uint4*>(asrc(g, k, b));
        if (k != r) *reinterpret_cast<uint4*>(snd + size_t(k) * q + 16 * u) = x;
        else *reinterpret_cast<uint4*>(adst(g, r, b)) = x;
      }
    }
  };
  copy(0, s0, true);
  post_grid(c, s0, uint32_t(N) * len(0) | bits);
  if (J > 1) copy(1, s0 + 1, false);  // (its buffer set held s0 − 2: every rank has it — they all posted s0 − 1)
  for (uint32_t j = 0; j < J; j++) {
    const unsigned long long s = s0 + j;
    wait_all(c, s);
    if (j + 1 < J) post_grid(c, s + 1, uint32_t(N) * len(j + 1) | bits);
    const uint32_t q = len(j), b0 = j * pc;
    const int p = int(s % kSlots);
    for (int k = 0; k < N; k++)
      if (k != r) {
        const char* rcv = dbuf(c, p, k) + size_t(r) * q;
        for (size_t u = t0; u < q / 16; u += st)
          *reinterpret_cast<uint4*>(adst(g, k, b0 + uint32_t(16 * u))) = ld_cv16(rcv + 16 * u);
      }
    if (j + 2 < J) copy(j + 2, s + 2, false);  // (its buffer set held s − 1: every rank has it, wait_all(s) above)
  }
  finish_grid(c, s0 + J - 1);
}

// ---- all_reduce_add_norm (core/transport.h ArNorm) ------------------------------------------------------------------
// One block a row, H / 8 threads (thread t: columns [8t, 8t + 8)); the norm's statistic in ArNorm's order. AN = the
// descriptor as kernel arguments (host pointers checked 16-byte aligned with 16-byte row strides).
struct AN {
  const char* part;
  long long ld_part;  // bytes
  const bf16* res;
  long long ld_res;
  bf16* res_out;
  long long ld_res_out;
  const bf16* w;
  bf16* y;
  long long ld_y;
  uint8_t* y8;
  long long ld_y8;
  float* ys;
  long long ld_ys;
  float eps;
  int H, M;
  int once;  // ArNorm::Rule::kOnce
};
constexpr int kNormMaxWarps = 32;  // H ≤ 8192: ≤ 1024 threads a row
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t bf_bits(float f) { return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f))); }
__device__ __forceinline__ float bf_round(float f) { return __uint_as_float(bf_bits(f) << 16); }
__device__ __forceinline__ void unpack8(uint4 v, float (&x)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int j = 0; j < 4; j++) x[2 * j] = bf_lo(w[j]), x[2 * j + 1] = bf_hi(w[j]);
}
__device__ __forceinline__ uint4 pack8(const float (&x)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; j++) w[j] = bf_bits(x[2 * j]) | bf_bits(x[2 * j + 1]) << 16;
  return make_uint4(w[0], w[1], w[2], w[3]);
}
// 8 values of S (this thread's columns) from a 16-byte (bf16) or 32-byte (fp32) unit at p
template <bool F32>
__device__ __forceinline__ void load_s(const char* p, bool cv, float (&v)[8]) {
  if constexpr (F32) {
    const uint4 a = cv ? ld_cv16(p) : *reinterpret_cast<const uint4*>(p);
    const uint4 b = cv ? ld_cv16(p + 16) : *reinterpret_cast<const uint4*>(p + 16);
    v[0] = __uint_as_float(a.x), v[1] = __uint_as_float(a.y), v[2] = __uint_as_float(a.z), v[3] = __uint_as_float(a.w);
    v[4] = __uint_as_float(b.x), v[5] = __uint_as_float(b.y), v[6] = __uint_as_float(b.z), v[7] = __uint_as_float(b.w);
  } else {
    unpack8(cv ? ld_cv16(p) : *reinterpret_cast<const uint4*>(p), v);
  }
}
// the norm of row m from S (this thread's 8 values; bf16 S already rounded; null: no sum, h = res exactly): h →
// res_out, y → y, y8 / ys; the record (h ‖ y ‖ y8 ‖ ys, the bulk form's all-gather row) to rec when given. Every
// thread of the block calls it (shared sums).
__device__ __forceinline__ void norm_row(const AN& a, int m, const float* S, char* rec, int rec_y8, int rec_ys,
                                         float* sh) {
  const int t = threadIdx.x, c0 = 8 * t, nw = blockDim.x >> 5;
  float h[8], y[8];
  unpack8(*reinterpret_cast<const uint4*>(a.res + size_t(m) * a.ld_res + c0), h);
  if (S) {
#pragma unroll
    for (int j = 0; j < 8; j++) h[j] = bf_round(__fadd_rn(h[j], S[j]));
  }
  const uint4 hp = pack8(h);
  if (a.res_out) *reinterpret_cast<uint4*>(a.res_out + size_t(m) * a.ld_res_out + c0) = hp;
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) ss = __fadd_rn(ss, __fmul_rn(h[j], h[j]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
  if ((t & 31) == 0) sh[t >> 5] = ss;
  __syncthreads();
  if (t == 0) {
    float tot = sh[0];
    for (int i = 1; i < nw; i++) tot = __fadd_rn(tot, sh[i]);
    const float v = __fadd_rn(__fdiv_rn(tot, float(a.H)), a.eps);
    sh[kNormMaxWarps] = a.once ? rsqrtf(v) : __fdiv_rn(1.f, __fsqrt_rn(v));
  }
  __syncthreads();
  const float rstd = sh[kNormMaxWarps];
  {
    float wv[8];
    unpack8(*reinterpret_cast<const uint4*>(a.w + c0), wv);
    if (a.once) {
#pragma unroll
      for (int j = 0; j < 8; j++) y[j] = bf_round(__fmul_rn(__fmul_rn(h[j], rstd), wv[j]));
    } else {
#pragma unroll
      for (int j = 0; j < 8; j++) y[j] = bf_round(__fmul_rn(bf_round(__fmul_rn(h[j], rstd)), wv[j]));
    }
  }
  const uint4 yp = pack8(y);
  *reinterpret_cast<uint4*>(a.y + size_t(m) * a.ld_y + c0) = yp;
  if (rec) *reinterpret_cast<uint4*>(rec + 2 * c0) = hp, *reinterpret_cast<uint4*>(rec + 2 * size_t(a.H) + 2 * c0) = yp;
  if (a.y8) {
    uint8_t* q = a.y8 + size_t(m) * a.ld_y8;
    float* qs = a.ys + size_t(m) * a.ld_ys;
    gk::act_q8_group<8>(y, q + c0, qs + (c0 >> 7));
    if (rec) {  // (read back by the lanes that wrote them: its 8 bytes, the group's scale by the group's first lane)
      *reinterpret_cast<uint2*>(rec + rec_y8 + c0) = *reinterpret_cast<const uint2*>(q + c0);
      if ((t & 15) == 0) *reinterpret_cast<float*>(rec + rec_ys + 4 * (c0 >> 7)) = qs[c0 >> 7];
    }
  }
  __syncthreads();  // (sh reused by the next row)
}

// The all-exchange form: this rank's rows (from a.part, or posted: already in the send buffer) as one post of
// nb = M · H · elt bytes, every rank's contributions summed in rank order for every row, then the norm. Row-wise: block
// b takes rows b, b + G, …
template <bool F32>
__global__ void __launch_bounds__(1024) k_arnorm(Chan c, AN a, uint32_t nb, uint32_t bits) {
  __shared__ float sh[kNormMaxWarps + 1];
  const unsigned long long s = next_seq(c);
  const int p = int(s % kSlots);
  constexpr int E = F32 ? 4 : 2;
  const size_t rowb = size_t(a.H) * E;
  char* snd = dbuf(c, p, c.rank);
  if (a.part) {  // copy-in (16-byte units, rows packed)
    const size_t ur = rowb / 16, n = size_t(a.M) * ur, t0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t i = t0; i < n; i += size_t(gridDim.x) * blockDim.x) {
      const size_t m = i / ur, u = i - m * ur;
      *reinterpret_cast<uint4*>(snd + 16 * i) = *reinterpret_cast<const uint4*>(a.part + m * a.ld_part + 16 * u);
    }
  }
  post_grid(c, s, nb | bits);
  wait_all(c, s);
  const int c0 = 8 * threadIdx.x;
  for (int m = blockIdx.x; m < a.M; m += gridDim.x) {
    const size_t off = size_t(m) * rowb + size_t(c0) * E;
    float S[8];
    load_s<F32>(dbuf(c, p, 0) + off, true, S);
    for (int k = 1; k < c.world; k++) {
      float v[8];
      load_s<F32>(dbuf(c, p, k) + off, true, v);
#pragma unroll
      for (int j = 0; j < 8; j++) S[j] = __fadd_rn(S[j], v[j]);
    }
    if constexpr (!F32) {
#pragma unroll
      for (int j = 0; j < 8; j++) S[j] = bf_round(S[j]);
    }
    norm_row(a, m, S, nullptr, 0, 0, sh);
  }
  finish_grid(c, s);
}

// The bulk form (P709's shape, from bulk_from bytes): rows padded to N · R (R = ⌈M / N⌉), slice k = rows [k·R, k·R + R)
// as a reduce-scatter post (q = R · H · elt bytes a slice); rank r sums its rows in rank order (its own from a.part, or
// posted from its send buffer), adds and norms them, writes them and their record (h ‖ y [‖ y8 ‖ ys], rb bytes) into
// the next post's send buffer, posts that as an all-exchange, then places every other rank's records. The same bits a
// row as k_arnorm. Rows past M: summed (garbage, never read) and not written.
template <bool F32>
__global__ void __launch_bounds__(1024) k_arnorm_bulk(Chan c, AN a, int R, uint32_t rb, int rec_y8, int rec_ys,
                                                      uint32_t bal) {
  __shared__ float sh[kNormMaxWarps + 1];
  const unsigned long long s0 = next_seq(c);
  const int N = c.world, r = c.rank, p0 = int(s0 % kSlots), p1 = int((s0 + 1) % kSlots);
  constexpr int E = F32 ? 4 : 2;
  const size_t rowb = size_t(a.H) * E, q = size_t(R) * rowb;
  const size_t t0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x, st = size_t(gridDim.x) * blockDim.x;
  char* snd = dbuf(c, p0, r);
  if (a.part) {  // the other ranks' slices (rows < M) → the send buffer; this rank's own read from a.part below
    const size_t ur = rowb / 16, n = size_t(a.M) * ur;
    for (size_t i = t0; i < n; i += st) {
      const size_t m = i / ur, u = i - m * ur;
      if (int(m / R) != r)
        *reinterpret_cast<uint4*>(snd + 16 * i) = *reinterpret_cast<const uint4*>(a.part + m * a.ld_part + 16 * u);
    }
  }
  post_grid(c, s0, uint32_t(N * q) | kOpRS | bal);
  wait_all(c, s0);
  char* red = dbuf(c, p1, r);
  const int c0 = 8 * threadIdx.x;
  for (int i = blockIdx.x; i < R; i += gridDim.x) {
    const int m = r * R + i;
    if (m >= a.M) break;  // (uniform in the block)
    const size_t off = size_t(m) * rowb + size_t(c0) * E;  // (= r·q + i·rowb + c0·E)
    const char* own = a.part ? a.part + size_t(m) * a.ld_part + size_t(c0) * E : snd + off;
    const bool own_cv = !a.part;  // (posted: the send buffer)
    float S[8];
    load_s<F32>(r == 0 ? own : dbuf(c, p0, 0) + off, r != 0 || own_cv, S);
    for (int k = 1; k < N; k++) {
      float v[8];
      load_s<F32>(k == r ? own : dbuf(c, p0, k) + off, k != r || own_cv, v);
#pragma unroll
      for (int j = 0; j < 8; j++) S[j] = __fadd_rn(S[j], v[j]);
    }
    if constexpr (!F32) {
#pragma unroll
      for (int j = 0; j < 8; j++) S[j] = bf_round(S[j]);
    }
    norm_row(a, m, S, red + size_t(i) * rb, rec_y8, rec_ys, sh);
  }
  post_grid(c, s0 + 1, uint32_t(size_t(R) * rb) | bal);
  wait_all(c, s0 + 1);
  // every other rank's records → its rows' places (16-byte units of a record: h, y, y8, ys in that order)
  const uint32_t uh = uint32_t(a.H) / 8, uy8 = uint32_t(a.H) / 16, uys = uint32_t(a.H) / 512;  // units a field
  const uint32_t ur = rb / 16;
  for (int k = 0; k < N; k++) {
    if (k == r) continue;
    const char* rcv = dbuf(c, p1, k);
    const int mk = k * R, rows = min(R, a.M - mk);
    if (rows <= 0) continue;
    for (size_t i = t0; i < size_t(rows) * ur; i += st) {
      const uint32_t row = uint32_t(i / ur), u = uint32_t(i - size_t(row) * ur);
      const uint4 x = ld_cv16(rcv + size_t(row) * rb + 16 * size_t(u));
      const int m = mk + int(row);
      if (u < uh) {
        if (a.res_out) *reinterpret_cast<uint4*>(a.res_out + size_t(m) * a.ld_res_out + 8 * u) = x;
      } else if (u < 2 * uh) {
        *reinterpret_cast<uint4*>(a.y + size_t(m) * a.ld_y + 8 * (u - uh)) = x;
      } else if (a.y8 && u < 2 * uh + uy8) {
        *reinterpret_cast<uint4*>(a.y8 + size_t(m) * a.ld_y8 + 16 * (u - 2 * uh)) = x;
      } else if (a.y8 && u < 2 * uh + uy8 + uys) {
        *reinterpret_cast<uint4*>(a.ys + size_t(m) * a.ld_ys + 4 * (u - 2 * uh - uy8)) = x;
      }
    }
  }
  finish_grid(c, s0 + 1);
}

// add_rmsnorm (ring.h): S from a.part (fp32, or bf16 — already a bf16 value); none: h = res exactly
template <bool F32>
__global__ void __launch_bounds__(1024) k_addnorm(AN a) {
  __shared__ float sh[kNormMaxWarps + 1];
  constexpr int E = F32 ? 4 : 2;
  const int c0 = 8 * threadIdx.x;
  for (int m = blockIdx.x; m < a.M; m += gridDim.x) {
    float S[8];
    if (a.part) load_s<F32>(a.part + size_t(m) * a.ld_part + size_t(c0) * E, false, S);
    norm_row(a, m, a.part ? S : nullptr, nullptr, 0, 0, sh);
  }
}

// ---- host helpers ----------------------------------------------------------------------------------------------------
int env_int(const char* k, int def) {
  const char* e = std::getenv(k);
  return (e && *e) ? std::atoi(e) : def;
}
void* drv(const char* n) {
  void* f = nullptr;
  cudaDriverEntryPointQueryResult q;
  if (cudaGetDriverEntryPointByVersion(n, &f, 12000, cudaEnableDefault, &q) != cudaSuccess ||
      q != cudaDriverEntryPointSuccess)
    return nullptr;
  return f;
}
using clk = std::chrono::steady_clock;

void send_all(int fd, const void* p, size_t n) {
  const char* c = static_cast<const char*>(p);
  while (n) {
    const ssize_t k = ::send(fd, c, n, MSG_NOSIGNAL);
    if (k <= 0) qlog::fail("ring", "bootstrap send failed: %s (a neighbour stopped?)", strerror(errno));
    c += k, n -= size_t(k);
  }
}
void recv_all(int fd, void* p, size_t n) {
  char* c = static_cast<char*>(p);
  while (n) {
    const ssize_t k = ::recv(fd, c, n, 0);
    if (k <= 0)
      qlog::fail("ring", "bootstrap receive failed: %s (a neighbour stopped, or no answer within the time limit)",
                 k == 0 ? "connection closed" : strerror(errno));
    c += k, n -= size_t(k);
  }
}
sockaddr_in addr(const std::string& ip, int port) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(uint16_t(port));
  if (inet_pton(AF_INET, ip.c_str(), &a.sin_addr) != 1) qlog::fail("ring", "bad IPv4 address: %s", ip.c_str());
  return a;
}
void sock_opts(int fd, int limit_s) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  timeval tv{limit_s, 0};  // a neighbour that never answers ends the wait (barriers, the exchange)
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}

std::string gid_ip(const uint8_t* g) {
  char s[INET6_ADDRSTRLEN] = "?";
  static const uint8_t v4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  if (!std::memcmp(g, v4, 12)) inet_ntop(AF_INET, g + 12, s, sizeof s);
  else inet_ntop(AF_INET6, g, s, sizeof s);
  return s;
}

// proxy CPU: XX_RING_CPU (−1: unpinned), else the highest-capacity CPU (GB10: X925 over A725), ties by higher index.
// A second channel (P714): XX_RING_CPU2, else the same rule without channel 0's CPU (two busy-polling proxies never
// share a core)
int pick_cpu(int channel = 0) {
  const int c = env_int(channel ? PLUS_ENV("RING_CPU2") : PLUS_ENV("RING_CPU"), -2);
  if (c != -2) return c;
  const int avoid = channel ? pick_cpu(0) : -1;
  int best = -1, cap_best = -1;
  const long n = sysconf(_SC_NPROCESSORS_CONF);
  for (int i = 0; i < n; i++) {
    int cap = 0;
    char path[96];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
    if (FILE* f = std::fopen(path, "r")) {
      if (std::fscanf(f, "%d", &cap) != 1) cap = 0;
      std::fclose(f);
    }
    if (i != avoid && cap >= cap_best) cap_best = cap, best = i;
  }
  return best;
}

struct Qp {  // one RC queue pair to one neighbour on one rail, the region registered on its device
  std::string hca, ip, peer_ip;
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  int gidx = -1;
  ibv_gid gid{};
  ibv_mtu mtu = IBV_MTU_1024;
  uint32_t psn = 0, max_inline = 0, peer_rkey = 0;
  uint64_t peer_base = 0;
  int unsig = 0;
};

struct Wire {  // bootstrap exchange with one neighbour: this rank's QPs facing it
  uint32_t magic, rank, world, rails;
  uint64_t cap, base;
  struct { uint32_t qpn, psn, rkey, mtu; uint8_t gid[16]; } r[kMaxRails];
};

enum : uint64_t { kWrPlain = 0, kWrRelayNext = 1, kWrRelayPrev = 2 };
inline uint64_t wr_id(uint64_t kind, uint64_t s) { return (kind << 56) | (s & ((1ull << 56) - 1)); }

inline uint64_t load_acq(const unsigned long long* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
// before the NIC reads what the GPU or another NIC wrote: the flag load above is an acquire; this orders it against
// the doorbell for observers in the outer shareable domain (the NIC's DMA)
inline void io_fence() {
#if defined(__aarch64__)
  asm volatile("dmb osh" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}
inline void relax() {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

// up to four WQEs on one QP: data WRITEs and 8-byte inline flag WRITEs (flag values held here until the post)
struct Chain {
  ibv_send_wr wr[4];
  ibv_sge sg[4];
  unsigned long long val[4];
  int n = 0;
  void write(const Qp& q, const char* local, uint32_t len, uint64_t remote_off) {
    if (!len) return;  // (mlx5 reads a zero length as 2 GiB)
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = reinterpret_cast<uint64_t>(local), s.length = len, s.lkey = q.mr->lkey;
    w.opcode = IBV_WR_RDMA_WRITE, w.sg_list = &s, w.num_sge = 1;
    w.send_flags = len <= q.max_inline ? IBV_SEND_INLINE : 0;
    w.wr.rdma.remote_addr = q.peer_base + remote_off, w.wr.rdma.rkey = q.peer_rkey;
    n++;
  }
  void flag(const Qp& q, unsigned long long v, uint64_t remote_off) {
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    val[n] = v;
    w = ibv_send_wr{};
    s.addr = reinterpret_cast<uint64_t>(&val[n]), s.length = 8, s.lkey = q.mr->lkey;
    w.opcode = IBV_WR_RDMA_WRITE, w.sg_list = &s, w.num_sge = 1, w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = q.peer_base + remote_off, w.wr.rdma.rkey = q.peer_rkey;
    n++;
  }
};

}  // namespace

// ---- RingRdma --------------------------------------------------------------------------------------------------------
struct RingRdma::Impl {
  int rank = 0, world = 0, nr = 0, next = 0, prev = 0, cpu = -1, boot_s = 300, max_blocks = kMaxBlocks;
  int channel = 0, flip = 0;  // P714: this ring's channel; flip: its kBal rails mirrored (bal_rail)
  // P709: the bulk all-reduce from bulk_from bytes (multiples of 16·N), chunks of bulk_chunk bytes, ≤ bulk_blocks
  // blocks a large call; bulk_ok: a world the reduce-scatter post takes (3, 4)
  size_t bulk_from = size_t(224) << 10, bulk_chunk = size_t(8) << 20;
  int bulk_blocks = 16, bulk_copy_blocks = 4;  // (copy blocks: 0 = all — XX_RING_BULK_COPY_BLOCKS)
  bool bulk_ok = false, rs_pipe = true;  // (rs_pipe: reduce-scatters of more than a piece in pieces — k_rsbulk)
  uint32_t bulk_skip = 0;  // tests (tune): k_bulk without its copy-in (1), sums (2), copy-out (4) — the transfer alone
  // P715 (ring.h): the three-kernel form's copy / sum grids — nap_blocks × 1024 threads in blocks of nap_threads
  int nap_blocks = 16, nap_threads = kThreads;
  Layout L;
  char* host = nullptr;  // the region (cuMemCreate on the host NUMA node: GPU and CPU at one address)
  size_t region_size = 0;
  CUmemGenericAllocationHandle region_h = 0;
  Qp q[2][kMaxRails];  // [0] facing next, [1] facing prev
  int fd_next = -1, fd_prev = -1;
  Chan ch{};
  unsigned long long* d_seq = nullptr;
  unsigned int* d_cnt = nullptr;
  std::thread th;
  std::atomic<bool> stop{false};
  // relays per direction (0: arrived from prev, on to next — clockwise; 1: from next, on to prev): (origin, part) in
  // the order they arrive, the same for every call
  std::vector<std::pair<int, int>> relay[2];
  // proxy state (proxy thread only; stats read racily)
  unsigned long long next_post = 1, rseq[2] = {1, 1}, done[2] = {0, 0};
  size_t ridx[2] = {0, 0};
  std::atomic<unsigned long long> st_posted{0}, st_relayed[2], st_held{0}, st_retry{0};

  unsigned long long* hflag(int p, int o, int part) { return reinterpret_cast<unsigned long long*>(host + L.flag(p, o, part)); }
  unsigned long long* hpost(int p) { return reinterpret_cast<unsigned long long*>(host + L.post(p)); }

  int poll(Qp& Q) {
    ibv_wc wc[16];
    const int n = ibv_poll_cq(Q.cq, 16, wc);
    if (n < 0) qlog::fail("ring", "%s CQ poll failed", Q.hca.c_str());
    for (int i = 0; i < n; i++) {
      if (wc[i].status != IBV_WC_SUCCESS)
        qlog::fail("ring", "rank %d · %s RDMA WRITE failed: %s (wr %llx)", rank, Q.hca.c_str(), ibv_wc_status_str(wc[i].status),
                   (unsigned long long)wc[i].wr_id);
      const uint64_t kind = wc[i].wr_id >> 56, s = wc[i].wr_id & ((1ull << 56) - 1);
      if (kind == kWrRelayNext) done[0] = std::max<unsigned long long>(done[0], s);
      if (kind == kWrRelayPrev) done[1] = std::max<unsigned long long>(done[1], s);
    }
    return n;
  }
  // a chain on Q; its last WQE signalled when asked (relays) or every kSignalEvery WQEs (frees the send queue)
  void post(Qp& Q, Chain& c, bool sig, uint64_t id) {
    if (!c.n) return;
    for (int i = 0; i + 1 < c.n; i++) c.wr[i].next = &c.wr[i + 1];
    c.wr[c.n - 1].next = nullptr;
    Q.unsig += c.n;
    if (sig || Q.unsig >= kSignalEvery) {
      c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
      c.wr[c.n - 1].wr_id = sig ? id : wr_id(kWrPlain, 0);
      Q.unsig = 0;
    }
    ibv_send_wr* w = c.wr;
    for (;;) {
      ibv_send_wr* bad = nullptr;
      const int e = ibv_post_send(Q.qp, w, &bad);
      if (!e) return;
      if (e != ENOMEM) qlog::fail("ring", "rank %d · %s post_send failed: %s", rank, Q.hca.c_str(), strerror(e));
      st_retry.fetch_add(1, std::memory_order_relaxed);
      poll(Q);
      w = bad;  // resume at the first request not taken
    }
  }

  // this rank's post s (high word hi: n bytes | bits) to both neighbours (segs): per neighbour the part A it relays
  // further first (flag index 1 toward next, 0 toward prev), then B, each followed by its flag; from kSplitFrom bytes A
  // on rail 0 and B on rail 1 at once. kBal (P709): all of it toward next on rail 0, toward prev on the last rail
  // (bal_rail; a second channel — Comm's gathers, P714 — the mirror: toward next the last rail, toward prev rail 0)
  int bal_rail(int D) const { return (D == 0) != (flip != 0) ? 0 : nr - 1; }
  void post_direct(unsigned long long s, uint32_t hi) {
    const int p = int(s % kSlots);
    const uint32_t n = hi & kBytes;
    const char* mine = host + L.data(p, rank);
    for (int D = 0; D < 2; D++) {
      Seg sa, sb;
      segs(rank, world, D == 0, hi, sa, sb);
      const int fa = D == 0 ? 1 : 0, fb = 1 - fa;
      if (hi & kBal) {
        Qp& Q = q[D][bal_rail(D)];
        Chain c;
        c.write(Q, mine + sa.off, sa.len, L.data(p, rank) + sa.off);
        c.flag(Q, fword(s, hi), L.flag(p, rank, fa));
        c.write(Q, mine + sb.off, sb.len, L.data(p, rank) + sb.off);
        c.flag(Q, fword(s, hi), L.flag(p, rank, fb));
        post(Q, c, false, 0);
        continue;
      }
      Chain a, b;
      Chain& c2 = (n >= kSplitFrom && nr > 1) ? b : a;
      a.write(q[D][0], mine + sa.off, sa.len, L.data(p, rank) + sa.off);
      a.flag(q[D][0], fword(s, hi), L.flag(p, rank, fa));
      Qp& Q2 = (&c2 == &b) ? q[D][1] : q[D][0];
      c2.write(Q2, mine + sb.off, sb.len, L.data(p, rank) + sb.off);
      c2.flag(Q2, fword(s, hi), L.flag(p, rank, fb));
      post(q[D][0], a, false, 0);
      if (&c2 == &b) post(Q2, b, false, 0);
    }
    st_posted.fetch_add(1, std::memory_order_relaxed);
  }

  // forward origin o's part `part` of post s (high word hi) from where it landed here to the same place on the
  // neighbour (D 0: next, 1: prev), with its flag — all-exchange: that part's bytes; reduce-scatter: what o sent this
  // rank as A. Rail: the last (base); kBal: toward next rail 0, toward prev the last — every relay of one direction on
  // one QP either way (completions in order: the relay rule's done[] counts). The call's last relay this way is
  // signalled.
  void post_relay(int D, unsigned long long s, int o, int part, uint32_t hi, bool last) {
    const int p = int(s % kSlots);
    const uint32_t n = hi & kBytes;
    uint32_t off, len;
    if (hi & kOpRS) {
      Seg a, b;
      segs(o, world, D == 0, hi, a, b);
      off = a.off, len = a.len;
    } else {
      const uint32_t h = split_at(n);
      off = part ? h : 0, len = part ? n - h : h;
    }
    Qp& Q = q[D][(hi & kBal) ? bal_rail(D) : nr - 1];
    Chain c;
    c.write(Q, host + L.data(p, o) + off, len, L.data(p, o) + off);
    c.flag(Q, fword(s, hi), L.flag(p, o, part));
    post(Q, c, last, wr_id(D == 0 ? kWrRelayNext : kWrRelayPrev, s));
    st_relayed[D].fetch_add(1, std::memory_order_relaxed);
  }

  // One thread, busy-polling: the GPU's doorbell, the relay sources' arrival flags, the completion queues. After 50 ms
  // without traffic it naps 50 µs between rounds (an idle engine near 0 % CPU; the first call after a pause waits
  // ≤ 50 µs more). Steps and prefill layers call within a few ms, so they never nap; a 1 s window had the server's
  // memory watch (a 4-byte all-gather every 5 s) spin a core 1 s in 5 at idle.
  void proxy() {
    auto active = clk::now();
    unsigned rounds = 0;
    bool worked = false;
    while (!stop.load(std::memory_order_relaxed)) {
      {
        const unsigned long long w = load_acq(hpost(int(next_post % kSlots)));
        if (uint32_t(w) == uint32_t(next_post)) {
          io_fence();
          post_direct(next_post, uint32_t(w >> 32));
          next_post++;
          worked = true;
        }
      }
      for (int D = 0; D < 2; D++) {
        if (relay[D].empty()) continue;
        const unsigned long long s = rseq[D];
        const auto [o, part] = relay[D][ridx[D]];
        const unsigned long long w = load_acq(hflag(int(s % kSlots), o, part));
        if (uint32_t(w) != uint32_t(s)) continue;
        if (!relay[1 - D].empty() && done[1 - D] + 1 < s) {  // the other way's relays of s − 1 not completed yet
          st_held.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        io_fence();
        const bool last = ridx[D] + 1 == relay[D].size();
        post_relay(D, s, o, part, uint32_t(w >> 32), last);
        if (last) ridx[D] = 0, rseq[D]++;
        else ridx[D]++;
        worked = true;
      }
      for (int D = 0; D < 2; D++)
        for (int r = 0; r < nr; r++)
          if (poll(q[D][r])) worked = true;
      if (++rounds == 1024) {
        rounds = 0;
        const auto t = clk::now();
        if (worked) active = t, worked = false;
        else if (t - active > std::chrono::milliseconds(50)) std::this_thread::sleep_for(std::chrono::microseconds(50)), rounds = 1023;
      } else {
        relax();
      }
    }
  }

  void open_qp(Qp& Q, const Rail& R, std::mt19937& rng) {
    Q.hca = R.hca, Q.ip = R.ip, Q.peer_ip = R.peer_ip;
    int ndev = 0;
    ibv_device** devs = ibv_get_device_list(&ndev);
    if (!devs) qlog::fail("ring", "ibv_get_device_list failed (/dev/infiniband in the container?)");
    for (int i = 0; i < ndev && !Q.ctx; i++)
      if (R.hca == ibv_get_device_name(devs[i])) Q.ctx = ibv_open_device(devs[i]);
    ibv_free_device_list(devs);
    if (!Q.ctx) qlog::fail("ring", "rank %d · RDMA device %s not found", rank, R.hca.c_str());
    ibv_port_attr pa{};
    if (ibv_query_port(Q.ctx, 1, &pa) || pa.state != IBV_PORT_ACTIVE) qlog::fail("ring", "%s port 1 not active", R.hca.c_str());
    Q.mtu = pa.active_mtu;
    // the GID: the rail's index, else XX_RDMA_GID_INDEX, else the RoCE v2 GID carrying the rail's IPv4 address
    Q.gidx = R.gid_index >= 0 ? R.gid_index : env_int(PLUS_ENV("RDMA_GID_INDEX"), -1);
    uint8_t want[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    if (inet_pton(AF_INET, R.ip.c_str(), want + 12) != 1) qlog::fail("ring", "rail address %s is not IPv4", R.ip.c_str());
    if (Q.gidx < 0) {
      ibv_gid_entry ge[64];
      const ssize_t ng = ibv_query_gid_table(Q.ctx, ge, 64, 0);
      for (ssize_t i = 0; i < ng && Q.gidx < 0; i++)
        if (ge[i].port_num == 1 && ge[i].gid_type == IBV_GID_TYPE_ROCE_V2 && !std::memcmp(ge[i].gid.raw, want, 16))
          Q.gidx = int(ge[i].gid_index);
    }
    if (Q.gidx < 0 || ibv_query_gid(Q.ctx, 1, Q.gidx, &Q.gid))
      qlog::fail("ring", "rank %d · %s has no RoCE v2 GID for %s", rank, R.hca.c_str(), R.ip.c_str());
    if (std::memcmp(Q.gid.raw, want, 16))
      qlog::fail("ring", "rank %d · %s GID %d is %s, not this rail's address %s", rank, R.hca.c_str(), Q.gidx,
                 gid_ip(Q.gid.raw).c_str(), R.ip.c_str());
    if (!(Q.pd = ibv_alloc_pd(Q.ctx))) qlog::fail("ring", "%s PD failed", R.hca.c_str());
    // no relaxed ordering: a flag written after its data must not become visible first
    Q.mr = ibv_reg_mr(Q.pd, host, region_size, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!Q.mr) qlog::fail("ring", "rank %d · %s MR registration failed (%.0f MiB): %s", rank, R.hca.c_str(), region_size / 1048576.0, strerror(errno));
    if (!(Q.cq = ibv_create_cq(Q.ctx, kCqDepth, nullptr, nullptr, 0))) qlog::fail("ring", "%s CQ failed", R.hca.c_str());
    ibv_qp_init_attr qa{};
    qa.send_cq = qa.recv_cq = Q.cq;
    qa.qp_type = IBV_QPT_RC;
    qa.sq_sig_all = 0;
    qa.cap.max_send_wr = kSqDepth, qa.cap.max_recv_wr = 1, qa.cap.max_send_sge = 1, qa.cap.max_recv_sge = 1;
    qa.cap.max_inline_data = 256;
    if (!(Q.qp = ibv_create_qp(Q.pd, &qa))) qlog::fail("ring", "%s QP failed: %s", R.hca.c_str(), strerror(errno));
    Q.max_inline = qa.cap.max_inline_data;
    ibv_qp_attr at{};
    at.qp_state = IBV_QPS_INIT, at.pkey_index = 0, at.port_num = 1;
    at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(Q.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
      qlog::fail("ring", "%s QP INIT failed", R.hca.c_str());
    Q.psn = rng() & 0xffffff;
  }
  void connect_qp(Qp& Q, const Wire& w, int r) {
    const auto& pr = w.r[r];
    uint8_t peer[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    inet_pton(AF_INET, Q.peer_ip.c_str(), peer + 12);
    if (std::memcmp(pr.gid, peer, 16))  // the cable: the neighbour's GID on this rail is the address given for it
      qlog::fail("ring", "rank %d · %s: the neighbour (rank %u) answers with %s on this rail, expected %s — check the links",
                 rank, Q.hca.c_str(), w.rank, gid_ip(pr.gid).c_str(), Q.peer_ip.c_str());
    Q.peer_base = w.base, Q.peer_rkey = pr.rkey;
    ibv_qp_attr at{};
    at.qp_state = IBV_QPS_RTR;
    at.path_mtu = ibv_mtu(std::min<uint32_t>(uint32_t(Q.mtu), pr.mtu));
    at.dest_qp_num = pr.qpn, at.rq_psn = pr.psn, at.max_dest_rd_atomic = 1, at.min_rnr_timer = 12;
    at.ah_attr.is_global = 1, at.ah_attr.port_num = 1;
    std::memcpy(at.ah_attr.grh.dgid.raw, pr.gid, 16);
    at.ah_attr.grh.sgid_index = uint8_t(Q.gidx), at.ah_attr.grh.hop_limit = 1;
    if (int e = ibv_modify_qp(Q.qp, &at, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
      qlog::fail("ring", "%s QP RTR failed: %s", Q.hca.c_str(), strerror(e));
    at = ibv_qp_attr{};
    at.qp_state = IBV_QPS_RTS, at.timeout = 14, at.retry_cnt = 7, at.rnr_retry = 7, at.sq_psn = Q.psn, at.max_rd_atomic = 1;
    if (int e = ibv_modify_qp(Q.qp, &at, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                            IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC))
      qlog::fail("ring", "%s QP RTS failed: %s", Q.hca.c_str(), strerror(e));
  }
  Wire wire(int D) const {
    Wire w{};
    w.magic = kMagic, w.rank = uint32_t(rank), w.world = uint32_t(world), w.rails = uint32_t(nr);
    w.cap = L.cap, w.base = reinterpret_cast<uint64_t>(host);
    for (int r = 0; r < nr; r++) {
      const Qp& Q = q[D][r];
      w.r[r].qpn = Q.qp->qp_num, w.r[r].psn = Q.psn, w.r[r].rkey = Q.mr->rkey, w.r[r].mtu = uint32_t(Q.mtu);
      std::memcpy(w.r[r].gid, Q.gid.raw, 16);
    }
    return w;
  }
  void check(const Wire& w, int want_rank, const char* side) const {
    if (w.magic != kMagic || int(w.rank) != want_rank || int(w.world) != world || int(w.rails) != nr || w.cap != L.cap)
      qlog::fail("ring", "rank %d · %s answers as rank %u of %u, %u rails, staging %llu B (expected rank %d of %d, %d rails, "
                 "%zu B) — the ring order, the links or the settings differ", rank, side, w.rank, w.world, w.rails,
                 (unsigned long long)w.cap, want_rank, world, nr, L.cap);
  }

  // rank r listens on its prev-facing address and connects to next's: both sockets lie on ring cables
  void bootstrap(const Topo& T) {
    const int base = T.port + 1;
    const bool loop = T.prev.rails[0].ip == T.next.rails[0].ip;  // one address both ways: a one-node loopback test
    const int lport = base + (loop ? rank : 0), cport = base + (loop ? next : 0);
    int ls = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in la = addr(T.prev.rails[0].ip, lport);
    if (bind(ls, reinterpret_cast<sockaddr*>(&la), sizeof la) || listen(ls, 4))
      qlog::fail("ring", "rank %d · cannot listen on %s:%d: %s", rank, T.prev.rails[0].ip.c_str(), lport, strerror(errno));
    const auto t0 = clk::now();
    const auto limit = std::chrono::seconds(boot_s);
    sockaddr_in ca = addr(T.next.rails[0].peer_ip, cport);
    for (;;) {
      fd_next = socket(AF_INET, SOCK_STREAM, 0);
      if (connect(fd_next, reinterpret_cast<sockaddr*>(&ca), sizeof ca) == 0) break;
      close(fd_next), fd_next = -1;
      if (clk::now() - t0 > limit)
        qlog::fail("ring", "rank %d · next (rank %d) not reachable at %s:%d within %d s", rank, next,
                   T.next.rails[0].peer_ip.c_str(), cport, boot_s);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(limit - (clk::now() - t0)).count();
    pollfd pf{ls, POLLIN, 0};
    int pr;
    do pr = ::poll(&pf, 1, int(std::max<long long>(1000, (long long)left)));
    while (pr < 0 && errno == EINTR);
    if (pr != 1) qlog::fail("ring", "rank %d · prev (rank %d) did not connect to %s:%d within %d s", rank, prev,
                            T.prev.rails[0].ip.c_str(), lport, boot_s);
    fd_prev = accept(ls, nullptr, nullptr);
    close(ls);
    if (fd_prev < 0) qlog::fail("ring", "rank %d · accept failed: %s", rank, strerror(errno));
    sock_opts(fd_next, boot_s), sock_opts(fd_prev, boot_s);
    const Wire mn = wire(0), mp = wire(1);
    Wire wn{}, wp{};
    send_all(fd_next, &mn, sizeof mn);
    send_all(fd_prev, &mp, sizeof mp);
    recv_all(fd_next, &wn, sizeof wn);
    recv_all(fd_prev, &wp, sizeof wp);
    check(wn, next, "next"), check(wp, prev, "prev");
    for (int r = 0; r < nr; r++) connect_qp(q[0][r], wn, r), connect_qp(q[1][r], wp, r);
  }
  void barrier() {  // a token twice round the ring: the first lap proves everyone arrived, the second releases them
    char t = 0;
    for (int lap = 0; lap < 2; lap++) {
      if (rank == 0) send_all(fd_next, &t, 1), recv_all(fd_prev, &t, 1);
      else recv_all(fd_prev, &t, 1), send_all(fd_next, &t, 1);
    }
  }
};

RingRdma::RingRdma(const Topo& T, size_t max_elems, int channel, int channels) : d_(std::make_unique<Impl>()) {
  Impl& I = *d_;
  const auto t0 = clk::now();
  I.rank = T.rank, I.world = T.world, I.next = T.next_rank(), I.prev = T.prev_rank();
  I.channel = channel, I.flip = channel & 1;
  if (T.world < 3 || T.world > kMaxWorld || T.rank < 0 || T.rank >= T.world)
    qlog::fail("ring", "world %d rank %d (the ring takes 3 … %d ranks; world 2 is the pair transport)", T.world, T.rank, kMaxWorld);
  I.nr = int(T.next.rails.size());
  if (I.nr < 1 || I.nr > kMaxRails || int(T.prev.rails.size()) != I.nr)
    qlog::fail("ring", "rank %d · rails: next %zu, prev %zu (1 … %d each, the same count)", T.rank, T.next.rails.size(),
               T.prev.rails.size(), kMaxRails);
  I.boot_s = std::max(5, env_int(PLUS_ENV("RING_BOOT_S"), 300));
  // (P714, two channels: each channel's kernels within half the SMs, so both channels' waiting grids are resident at
  // once — a channel's call never waits for SMs another channel's spinning blocks hold)
  const int smcap = 48 / std::max(1, channels);
  I.max_blocks = std::min(smcap, std::max(1, env_int(PLUS_ENV("RING_BLOCKS"), kMaxBlocks)));
  I.L = make_layout(T.world, std::max<size_t>(64, max_elems) * 2);
  if (I.L.cap > kBytes) qlog::fail("ring", "staging %zu B a call (the ring takes < 1 GiB)", I.L.cap);
  // P709 (ring.h): the reduce-scatter post's relay plan is N = 4's (N = 3: none); chunks a multiple of 16·N, ≤ cap
  I.bulk_ok = T.world == 3 || T.world == 4;
  {
    const size_t a = 16 * size_t(T.world);
    if (const char* e = std::getenv(PLUS_ENV("RING_BULK_FROM"))) I.bulk_from = size_t(std::max(0LL, std::atoll(e)));
    const size_t kb = size_t(std::max(1, env_int(PLUS_ENV("RING_BULK_KB"), 8192))) << 10;
    I.bulk_chunk = std::max(a, std::min(kb, I.L.cap) / a * a);
    I.bulk_blocks = std::min(smcap, std::max(1, env_int(PLUS_ENV("RING_BULK_BLOCKS"), 16)));
    I.bulk_copy_blocks = std::max(0, env_int(PLUS_ENV("RING_BULK_COPY_BLOCKS"), 4));
  }
  I.nap_blocks = std::min(48, std::max(1, env_int(PLUS_ENV("RING_NAP_BLOCKS"), 16)));  // P715 (ring.h)
  I.nap_threads = std::min(kThreads, std::max(32, env_int(PLUS_ENV("RING_NAP_THREADS"), kThreads) / 32 * 32));
  I.ch.timeout_ns = (long long)(std::atof(std::getenv(PLUS_ENV("RDMA_TIMEOUT_S")) ? std::getenv(PLUS_ENV("RDMA_TIMEOUT_S")) : "0") * 1e9);

  // the relay plan: origin o at clockwise distance d behind this rank (o = rank − d) reaches next through it when next
  // (distance d + 1) takes that part clockwise; likewise counter-clockwise. Order: nearest origin first, parts in the
  // order the neighbour sends them (clockwise P1 first, counter-clockwise P0 first)
  const int N = T.world;
  for (int d = 1; d + 1 < N; d++)
    for (int part : {1, 0}) {
      if (via_cw(d, N, part) && via_cw(d + 1, N, part)) I.relay[0].push_back({(T.rank - d + N) % N, part});
    }
  for (int d = 1; d + 1 < N; d++)
    for (int part : {0, 1}) {
      if (via_ccw(d, N, part) && via_ccw(d + 1, N, part)) I.relay[1].push_back({(T.rank + d) % N, part});
    }
  I.st_relayed[0] = 0, I.st_relayed[1] = 0;

  // the region: pinned host memory from cuMemCreate on the host NUMA node, mapped for the GPU and the CPU at one
  // address (GPU reads at DRAM speed; the NIC registers it), as rdma_ar's zc_alloc
  {
    auto gran_f = reinterpret_cast<CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags)>(
        drv("cuMemGetAllocationGranularity"));
    auto create = reinterpret_cast<CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                                                unsigned long long)>(drv("cuMemCreate"));
    auto reserve = reinterpret_cast<CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long)>(
        drv("cuMemAddressReserve"));
    auto map = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle,
                                             unsigned long long)>(drv("cuMemMap"));
    auto access = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t)>(drv("cuMemSetAccess"));
    if (!gran_f || !create || !reserve || !map || !access) qlog::fail("ring", "CUDA driver VMM entry points missing");
    auto ck = [](CUresult r, const char* what) {
      if (r != CUDA_SUCCESS) qlog::fail("ring", "%s failed (%d)", what, int(r));
    };
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = 0;
    size_t gran = 0;
    ck(gran_f(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "cuMemGetAllocationGranularity");
    I.region_size = (I.L.total + gran - 1) / gran * gran;
    ck(create(&I.region_h, I.region_size, &prop, 0), "cuMemCreate (host NUMA)");
    CUdeviceptr va = 0;
    ck(reserve(&va, I.region_size, gran, 0, 0), "cuMemAddressReserve");
    ck(map(va, I.region_size, 0, I.region_h, 0), "cuMemMap");
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUmemAccessDesc acc[2]{};
    acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE, acc[0].location.id = dev;
    acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, acc[1].location.id = 0;
    acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ck(access(va, I.region_size, acc, 2), "cuMemSetAccess");
    I.host = reinterpret_cast<char*>(va);
    std::memset(I.host, 0, I.region_size);
  }
  CUDA_CHECK(cudaMalloc(&I.d_seq, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&I.d_cnt, 2 * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(I.d_seq, 0, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(I.d_cnt, 0, 2 * sizeof(unsigned int)));
  CUDA_CHECK(cudaDeviceSynchronize());

  std::mt19937 rng(std::random_device{}());
  for (int r = 0; r < I.nr; r++) I.open_qp(I.q[0][r], T.next.rails[r], rng), I.open_qp(I.q[1][r], T.prev.rails[r], rng);
  I.bootstrap(T);

  I.ch.base = I.host, I.ch.rank = I.rank, I.ch.world = I.world, I.ch.cap = I.L.cap;
  I.ch.flags = I.L.flags, I.ch.posts = I.L.posts, I.ch.seq = I.d_seq, I.ch.cnt = I.d_cnt;

  I.barrier();  // every QP is ready to receive before anyone sends
  I.th = std::thread([&I] { I.proxy(); });
  I.cpu = pick_cpu(channel);
  if (I.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(I.cpu, &set);
    if (pthread_setaffinity_np(I.th.native_handle(), sizeof set, &set)) I.cpu = -1;
  }
  I.barrier();
  std::string rl;
  for (int r = 0; r < I.nr; r++)
    rl += (r ? " " : "") + I.q[0][r].hca + "→" + I.q[0][r].peer_ip + "/" + I.q[1][r].hca + "→" + I.q[1][r].peer_ip;
  const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
  if (channel) {  // (P714: the gathers' channel)
    qlog::ok("ring", "rank %d/%d · ring channel %d · P709 rails mirrored (toward next rail %d, toward prev rail 0) · "
             "staging %.1f MiB · proxy CPU %d · ≤ %d blocks a call · %.0f ms", I.rank, I.world, channel, I.nr - 1,
             I.region_size / 1048576.0, I.cpu, I.max_blocks, ms);
    return;
  }
  qlog::ok("ring", "rank %d/%d · ring · %d rails (next/prev) %s · relays %zu+%zu · staging %.1f MiB · proxy CPU %d · %.0f ms",
           I.rank, I.world, I.nr, rl.c_str(), I.relay[0].size(), I.relay[1].size(), I.region_size / 1048576.0, I.cpu, ms);
  if (I.bulk_ok && patch::on(patch::ring_bulk))
    qlog::ok("ring", "rank %d · P709 all-reduces from %zu KiB: reduce-scatter + all-gather in %zu KiB chunks, ≤ %d blocks "
             "(copies under a transfer on %d)", I.rank, I.bulk_from >> 10, I.bulk_chunk >> 10, I.bulk_blocks,
             I.bulk_copy_blocks);
}

RingRdma::~RingRdma() {
  if (!d_) return;
  Impl& I = *d_;
  if (I.fd_next >= 0 && I.fd_prev >= 0) I.barrier();  // every rank done: every relay it owed is posted
  I.stop = true;
  if (I.th.joinable()) I.th.join();
  if (I.fd_next >= 0 && I.fd_prev >= 0) I.barrier();  // no proxy posts any more before the QPs go
  for (auto& side : I.q)
    for (Qp& Q : side) {
      if (Q.qp) ibv_destroy_qp(Q.qp);
      if (Q.cq) ibv_destroy_cq(Q.cq);
      if (Q.mr) ibv_dereg_mr(Q.mr);
      if (Q.pd) ibv_dealloc_pd(Q.pd);
      if (Q.ctx) ibv_close_device(Q.ctx);
    }
  if (I.fd_next >= 0) close(I.fd_next);
  if (I.fd_prev >= 0) close(I.fd_prev);
  if (I.host) {
    auto unmap = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t)>(drv("cuMemUnmap"));
    auto afree = reinterpret_cast<CUresult (*)(CUdeviceptr, size_t)>(drv("cuMemAddressFree"));
    auto release = reinterpret_cast<CUresult (*)(CUmemGenericAllocationHandle)>(drv("cuMemRelease"));
    const CUdeviceptr va = CUdeviceptr(reinterpret_cast<uintptr_t>(I.host));
    if (unmap) unmap(va, I.region_size);
    if (afree) afree(va, I.region_size);
    if (release) release(I.region_h);
  }
  if (I.d_seq) cudaFree(I.d_seq);
  if (I.d_cnt) cudaFree(I.d_cnt);
}

int RingRdma::world() const { return d_->world; }
int RingRdma::rank() const { return d_->rank; }
int RingRdma::rails() const { return d_->nr; }
size_t RingRdma::max_elems() const { return d_->L.cap / 2; }
int RingRdma::proxy_cpu() const { return d_->cpu; }
void RingRdma::barrier() { d_->barrier(); }
void RingRdma::tune(long long bulk_from, int bulk_kb, int bulk_blocks, int skip, int copy_blocks, int rs_pipe) {
  Impl& I = *d_;
  const size_t a = 16 * size_t(I.world);
  if (bulk_from >= 0) I.bulk_from = size_t(bulk_from);
  if (bulk_kb > 0) I.bulk_chunk = std::max(a, std::min(size_t(bulk_kb) << 10, I.L.cap) / a * a);
  if (bulk_blocks > 0) I.bulk_blocks = std::min(48, bulk_blocks);
  if (skip >= 0) I.bulk_skip = uint32_t(skip) & 7;
  if (copy_blocks >= 0) I.bulk_copy_blocks = copy_blocks;
  if (rs_pipe >= 0) I.rs_pipe = rs_pipe != 0;
}
void RingRdma::stats(unsigned long long out[5]) const {
  out[0] = d_->st_posted.load(), out[1] = d_->st_relayed[0].load(), out[2] = d_->st_relayed[1].load();
  out[3] = d_->st_held.load(), out[4] = d_->st_retry.load();
}

static int grid_for(const RingRdma::Impl& I, size_t bytes) {
  const size_t u = (bytes + 15) / 16;
  return int(std::min<size_t>(size_t(I.max_blocks), std::max<size_t>(1, (u + kThreads - 1) / kThreads)));
}

// P709 ring_bulk: kBal on every post; reduce-scatters as reduce-scatter posts; all-reduces from bulk_from bytes (a
// multiple of 16·N, 16-byte aligned) by k_bulk — the same sums, the same bits
static bool bulk_on(const RingRdma::Impl& I) { return I.bulk_ok && patch::on(patch::ring_bulk); }
static uint32_t bal_bits() { return patch::on(patch::ring_bulk) ? kBal : 0; }
// P715 ring_nap (ring.h): a post of this many bytes takes the three-kernel form; its copy / sum kernels' grid for
// `bytes` to move (G blocks of T threads; cb: the blocks that copy under a transfer, 0 = all — k_rsbulk's rule)
static bool nap_on(size_t post_bytes) {
  const long long f = g_nap_from.load(std::memory_order_relaxed);
  return f > 0 && post_bytes >= size_t(f);
}
static void nap_grid(const RingRdma::Impl& I, size_t bytes, int& G, int& T, uint32_t* cb = nullptr) {
  T = I.nap_threads;
  const size_t per = size_t(kThreads) / size_t(T), u = (bytes + 15) / 16;
  G = int(std::max<size_t>(1, std::min(size_t(I.nap_blocks) * per, (u + size_t(T) - 1) / size_t(T))));
  if (cb) *cb = size_t(I.bulk_copy_blocks) * per < size_t(G) ? uint32_t(size_t(I.bulk_copy_blocks) * per) : 0;
}
void ring_nap(long long from_bytes) { g_nap_from.store(from_bytes > 0 ? from_bytes : 0, std::memory_order_relaxed); }
// k_rsbulk's grid: XX_RING_BULK_BLOCKS read again at each call (measurement: an arm switches a lane reduce-scatter's
// parked blocks between steps, every rank alike — 16 / 8 / 4), else the value the ring started with
static int rs_blocks(const RingRdma::Impl& I) {
  const int e = env_int(PLUS_ENV("RING_BULK_BLOCKS"), 0);
  return std::min(I.max_blocks, e > 0 ? std::min(48, e) : I.bulk_blocks);
}

template <bool F32>
static void reduce_run(RingRdma::Impl& I, char* buf, size_t bytes, cudaStream_t s) {
  if (bulk_on(I) && bytes >= I.bulk_from && bytes % (16 * size_t(I.world)) == 0 &&
      reinterpret_cast<uintptr_t>(buf) % 16 == 0) {
    const int G = bytes > I.bulk_chunk ? std::min(I.bulk_blocks, I.max_blocks) : grid_for(I, bytes);
    const uint32_t cb = I.bulk_copy_blocks < G ? uint32_t(I.bulk_copy_blocks) : 0;
    k_bulk<F32><<<G, kThreads, 0, s>>>(I.ch, buf, buf, bytes, uint32_t(I.bulk_chunk), kBal, I.bulk_skip, cb);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const uint32_t bits = bal_bits();
  const size_t cap = I.L.cap;  // a multiple of 4 KiB: chunk boundaries stay 16-byte aligned (and never split an fp32)
  for (size_t o = 0; o < bytes; o += cap) {
    const uint32_t nb = uint32_t(std::min(cap, bytes - o));
    k_reduce<F32><<<grid_for(I, nb), kThreads, 0, s>>>(I.ch, buf + o, 0, nb, 1, buf + o, 0, nb, bits);
    CUDA_CHECK(cudaGetLastError());
  }
}
void RingRdma::all_reduce_bf16(bf16* buf, size_t n, cudaStream_t s) {
  if (n) reduce_run<false>(*d_, reinterpret_cast<char*>(buf), 2 * n, s);
}
void RingRdma::all_reduce_f32(float* buf, size_t n, cudaStream_t s) {
  if (n) reduce_run<true>(*d_, reinterpret_cast<char*>(buf), 4 * n, s);
}
// the contribution = every part's piece [i0, i0 + c) side by side (world · c elements); this rank sums its own
void RingRdma::reduce_scatter_bf16(bf16* buf, size_t n, cudaStream_t s) {
  Impl& I = *d_;
  if (!n) return;
  if ((2 * n) % 16 || reinterpret_cast<uintptr_t>(buf) % 16)
    qlog::fail("ring", "reduce_scatter: parts of %zu elements (a multiple of 8, buffer 16-byte aligned)", n);
  const size_t c = std::max<size_t>(8, (I.L.cap / (2 * size_t(I.world))) & ~size_t(7));
  const uint32_t bits = bal_bits() | (bulk_on(I) ? kOpRS : 0);  // (P709: each part only to its rank)
  const size_t pc = I.bulk_chunk / size_t(I.world);  // P709: a piece of a part (a multiple of 16)
  char* b = reinterpret_cast<char*>(buf);
  for (size_t i0 = 0; i0 < n; i0 += c) {
    const uint32_t pb = uint32_t(2 * std::min(c, n - i0));
    char* out = b + 2 * (size_t(I.rank) * n + i0);
    if (bulk_on(I) && nap_on(size_t(pb) * size_t(I.world))) {  // P715: copy + post · one-warp wait · sum (ring.h)
      const uint32_t pn = I.rs_pipe && pb > pc ? uint32_t(pc) : pb;  // a part's piece a post (k_rsbulk's; else one post)
      const uint32_t J = (pb + pn - 1) / pn;
      int G, T;
      uint32_t cb;
      nap_grid(I, size_t(pn) * size_t(I.world - 1), G, T, &cb);
      k_rs_a<<<G, T, 0, s>>>(I.ch, b + 2 * i0, 2 * n, pb, pn, kBal, cb);
      for (uint32_t j = 0; j < J; j++) {
        const uint32_t nx = j + 1 < J ? std::min(pn, pb - (j + 1) * pn) : 0;  // the next piece's bytes a part
        k_nap<<<1, 32, 0, s>>>(I.ch, j, nx ? (uint32_t(I.world) * nx | kOpRS | kBal) : 0);
        k_rs_b<<<G, T, 0, s>>>(I.ch, b + 2 * i0, 2 * n, pb, out, pn, j, cb);
      }
      CUDA_CHECK(cudaGetLastError());
      continue;
    }
    if (bulk_on(I) && I.rs_pipe && pb > pc) {  // P709: in pieces (k_rsbulk)
      const int G = rs_blocks(I);
      const uint32_t cb = I.bulk_copy_blocks < G ? uint32_t(I.bulk_copy_blocks) : 0;
      k_rsbulk<<<G, kThreads, 0, s>>>(I.ch, b + 2 * i0, 2 * n, pb, out, uint32_t(pc), kBal, cb);
      CUDA_CHECK(cudaGetLastError());
      continue;
    }
    k_reduce<false><<<grid_for(I, size_t(pb) * I.world), kThreads, 0, s>>>(I.ch, b + 2 * i0, 2 * n, pb, I.world, out,
                                                                         uint32_t(I.rank) * pb, pb, bits);
    CUDA_CHECK(cudaGetLastError());
  }
}
void RingRdma::all_gather(const AgPiece* pc, int np, int M, cudaStream_t s, bool bg) {
  Impl& I = *d_;
  if (np < 1 || np > kAgMaxPieces || M < 0) qlog::fail("ring", "all_gather: %d pieces, %d rows", np, M);
  if (M == 0) return;
  int W = 0;
  uint64_t bits = 0;
  for (int j = 0; j < np; j++) {
    const AgPiece& q = pc[j];
    bits |= reinterpret_cast<uintptr_t>(q.src) | reinterpret_cast<uintptr_t>(q.dst) | uint64_t(q.src_ld) |
            uint64_t(q.dst_ld) | uint64_t(q.off) | uint64_t(q.stride) | uint64_t(q.width);
    if (q.width <= 0) qlog::fail("ring", "all_gather piece %d: width %d", j, q.width);
    W += q.width;
  }
  if (bits & 15) qlog::fail("ring", "all_gather: addresses, strides, offsets and widths must be multiples of 16");
  if (size_t(W) > I.L.cap) qlog::fail("ring", "all_gather row of %d bytes > staging %zu", W, I.L.cap);
  const int rows = int(std::min<size_t>(size_t(M), I.L.cap / size_t(W)));
  for (int m0 = 0; m0 < M; m0 += rows) {
    const int mc = std::min(rows, M - m0);
    GDesc g{};
    g.W = W, g.np = np;
    for (int j = 0, pre = 0; j < np; j++) {
      const AgPiece& q = pc[j];
      g.src[j] = static_cast<const char*>(q.src) + size_t(m0) * q.src_ld;
      g.dst[j] = static_cast<char*>(q.dst) + size_t(m0) * q.dst_ld + q.off;
      g.sld[j] = q.src_ld, g.dld[j] = q.dst_ld, g.stride[j] = q.stride, g.pre[j] = pre;
      pre += q.width;
    }
    const uint32_t nb = uint32_t(size_t(mc) * W);
    if (nap_on(nb)) {  // P715: copy + post · one-warp wait · placement (ring.h; nothing parked: bg or not alike)
      int Gn, T;
      nap_grid(I, nb, Gn, T);
      k_g_a<<<Gn, T, 0, s>>>(I.ch, g, nb, bal_bits());
      k_nap<<<1, 32, 0, s>>>(I.ch, 0, 0);
      k_g_b<<<Gn, T, 0, s>>>(I.ch, g, nb);
      CUDA_CHECK(cudaGetLastError());
      continue;
    }
    const int G = bg ? std::min(4, grid_for(I, nb)) : grid_for(I, nb);  // bg: few CTAs beside compute
    k_gather<<<G, kThreads, 0, s>>>(I.ch, g, nb, bal_bits());
    CUDA_CHECK(cudaGetLastError());
  }
}
// P710 (ring.h): parts of ⌈M / N⌉ rows; a call = the same rows of every part (as many as the staging holds: N slices a
// post). Without P709's reduce-scatter post (the patch off, N > 4), a row too wide for a slice or a stream of 4 GiB:
// the all-gather (every row — a superset of what the callers read)
void RingRdma::exchange_rows(const AgPiece* pc, int np, int M, cudaStream_t s, bool bg) {
  Impl& I = *d_;
  if (np < 1 || np > kAgMaxPieces || M < 0) qlog::fail("ring", "exchange_rows: %d pieces, %d rows", np, M);
  if (M == 0) return;
  size_t W = 0;
  uint64_t bits = 0;
  bool own = false;  // a piece whose source is not its place in the rows: the own part's rows are copied there
  for (int j = 0; j < np; j++) {
    const AgPiece& q = pc[j];
    bits |= reinterpret_cast<uintptr_t>(q.src) | reinterpret_cast<uintptr_t>(q.dst) | uint64_t(q.src_ld) |
            uint64_t(q.dst_ld) | uint64_t(q.off) | uint64_t(q.stride) | uint64_t(q.width);
    if (q.width <= 0) qlog::fail("ring", "exchange_rows piece %d: width %d", j, q.width);
    W += size_t(q.width);
    own = own || q.src_ld != q.dst_ld ||
          static_cast<const char*>(q.src) != static_cast<const char*>(q.dst) + q.off + (long long)I.rank * q.stride;
  }
  if (bits & 15) qlog::fail("ring", "exchange_rows: addresses, strides, offsets and widths must be multiples of 16");
  const size_t N = size_t(I.world), part = (size_t(M) + N - 1) / N;
  if (!bulk_on(I) || N * W > I.L.cap || (size_t(M) + N) * W >= (size_t(1) << 32)) return all_gather(pc, np, M, s, bg);
  const size_t rc = std::min(part, I.L.cap / (N * W));  // rows of a part a call
  for (size_t j0 = 0; j0 < part; j0 += rc) {
    const size_t rows = std::min(rc, part - j0);
    GDesc g{};
    g.W = int(W), g.np = np;
    for (int j = 0, pre = 0; j < np; j++) {
      const AgPiece& q = pc[j];
      g.src[j] = static_cast<const char*>(q.src) + j0 * q.src_ld;
      g.dst[j] = static_cast<char*>(q.dst) + j0 * q.dst_ld + q.off;
      g.sld[j] = q.src_ld, g.dld[j] = q.dst_ld, g.stride[j] = q.stride, g.pre[j] = pre;
      pre += q.width;
    }
    const size_t nb = N * rows * W;  // the post: N slices
    const int G = bg ? std::min(4, grid_for(I, nb)) : grid_for(I, nb);  // bg: few CTAs beside compute (as all_gather)
    k_xchg<<<G, kThreads, 0, s>>>(I.ch, g, uint32_t(rows * W), uint32_t((part - rows) * W),
                                  uint32_t((size_t(M) - j0) * W), own ? 1u : 0u, kOpRS | kBal);
    CUDA_CHECK(cudaGetLastError());
  }
}

// all_to_all (ring.h, core/transport.h): one kernel a call — a post when every peer's stream fits a slice of the staging,
// else pipelined pieces of ⌊chunk / N⌋ bytes a peer (P709's chunk; the staging's without it). P709's reduce-scatter post
// (N 3 or 4, P709 on), else all-exchange posts
void RingRdma::all_to_all(const A2aPiece* pc, int np, int M, cudaStream_t s, bool bg) {
  Impl& I = *d_;
  if (np < 1 || np > kA2aMaxPieces || M < 0) qlog::fail("ring", "all_to_all: %d pieces, %d rows", np, M);
  if (M == 0) return;
  ADesc g{};
  uint64_t bits = 0;
  bool own = false;  // this rank's own part is not in its place: copied there
  int W = 0;
  for (int j = 0; j < np; j++) {
    const A2aPiece& q = pc[j];
    bits |= reinterpret_cast<uintptr_t>(q.src) | reinterpret_cast<uintptr_t>(q.dst) | uint64_t(q.src_ld) |
            uint64_t(q.src_k) | uint64_t(q.dst_ld) | uint64_t(q.dst_k) | uint64_t(q.width);
    if (q.width <= 0) qlog::fail("ring", "all_to_all piece %d: width %d", j, q.width);
    g.src[j] = static_cast<const char*>(q.src), g.dst[j] = static_cast<char*>(q.dst);
    g.sld[j] = q.src_ld, g.sk[j] = q.src_k, g.dld[j] = q.dst_ld, g.dk[j] = q.dst_k, g.pre[j] = W;
    W += q.width;
    own = own || q.src_ld != q.dst_ld ||
          static_cast<const char*>(q.src) + (long long)I.rank * q.src_k !=
              static_cast<const char*>(q.dst) + (long long)I.rank * q.dst_k;
  }
  if (bits & 15) qlog::fail("ring", "all_to_all: addresses, strides and widths must be multiples of 16");
  g.W = W, g.np = np;
  const size_t L = size_t(M) * size_t(W), N = size_t(I.world);
  if (L >= (size_t(1) << 32)) qlog::fail("ring", "all_to_all: %zu bytes a peer (< 4 GiB a call)", L);
  const bool rs = bulk_on(I);
  const uint32_t pbits = rs ? (kOpRS | kBal) : bal_bits();
  const size_t chunk = rs ? I.bulk_chunk : I.L.cap;
  const size_t pc_bytes = N * L <= I.L.cap ? L : std::max<size_t>(16, (chunk / N) & ~size_t(15));
  const bool big = pc_bytes < L;
  int G = big ? std::min(I.bulk_blocks, I.max_blocks) : grid_for(I, N * L);
  if (bg) G = std::min(4, G);  // (few CTAs beside compute, as all_gather)
  const uint32_t cb = big && I.bulk_copy_blocks < G ? uint32_t(I.bulk_copy_blocks) : 0;
  k_a2a<<<G, kThreads, 0, s>>>(I.ch, g, uint32_t(L), uint32_t(pc_bytes), pbits, cb, own ? 1u : 0u);
  CUDA_CHECK(cudaGetLastError());
}

bool RingRdma::post_dst(PostDst* d) const {
  const Impl& I = *d_;
  if (d) {
    d->own = I.host + I.L.data(0, I.rank);
    d->slot = (long long)(size_t(I.world) * I.L.cap);
    d->cap = (long long)I.L.cap;
    d->slots = kSlots;
    d->seq = I.d_seq;
  }
  return true;
}

// ArNorm → the kernels' arguments (checked: H a multiple of 256 up to 8192, 512 with y8; 16-byte rows and addresses)
static AN an_args(const ArNorm& a, bool need_part, const char* who) {
  if (a.H <= 0 || a.H % 256 || a.H > 8192 || (a.y8 && a.H % 512) || a.M < 0)
    qlog::fail("ring", "%s: H %d (a multiple of 256 up to 8192; 512 with y8), M %d", who, a.H, a.M);
  if (!a.res || !a.y || !a.w || (!a.y8) != (!a.ys) || (need_part && !a.part))
    qlog::fail("ring", "%s: res, y, w needed (y8 and ys together)", who);
  const long long E = a.f32 ? 4 : 2;
  const uint64_t al = reinterpret_cast<uintptr_t>(a.part) | uint64_t(a.part ? a.ld_part * E : 0) |
                      reinterpret_cast<uintptr_t>(a.res) | uint64_t(a.ld_res * 2) |
                      reinterpret_cast<uintptr_t>(a.res_out) | uint64_t(a.res_out ? a.ld_res_out * 2 : 0) |
                      reinterpret_cast<uintptr_t>(a.w) | reinterpret_cast<uintptr_t>(a.y) | uint64_t(a.ld_y * 2) |
                      reinterpret_cast<uintptr_t>(a.y8) | uint64_t(a.y8 ? a.ld_y8 : 0) |
                      reinterpret_cast<uintptr_t>(a.ys) | uint64_t(a.ys ? a.ld_ys * 4 : 0);
  if (al & 15) qlog::fail("ring", "%s: rows and addresses must be 16-byte aligned", who);
  AN k{};
  k.part = static_cast<const char*>(a.part), k.ld_part = a.ld_part * E;
  k.res = a.res, k.ld_res = a.ld_res, k.res_out = a.res_out, k.ld_res_out = a.ld_res_out, k.w = a.w;
  k.y = a.y, k.ld_y = a.ld_y, k.y8 = a.y8, k.ld_y8 = a.ld_y8, k.ys = a.ys, k.ld_ys = a.ld_ys;
  k.eps = a.eps, k.H = a.H, k.M = a.M, k.once = a.rule == ArNorm::Rule::kOnce;
  return k;
}

// all_reduce_add_norm (ring.h): the bulk form from P709's threshold (N 3 or 4, P709 on, both posts within the staging),
// else the all-exchange form in calls of as many rows as the staging holds (posted: one call)
void RingRdma::all_reduce_add_norm(const ArNorm& a, cudaStream_t s) {
  Impl& I = *d_;
  AN k = an_args(a, false, "all_reduce_add_norm");
  if (a.M == 0) return;
  const size_t E = a.f32 ? 4 : 2, rowb = size_t(a.H) * E, N = size_t(I.world), T = size_t(a.H) / 8;
  const bool posted = !a.part;
  if (posted && size_t(a.M) * rowb > I.L.cap)
    qlog::fail("ring", "all_reduce_add_norm posted: %d rows × %zu B > the staging (%zu B)", a.M, rowb, I.L.cap);
  const size_t R = (size_t(a.M) + N - 1) / N;
  const size_t rb = 4 * size_t(a.H) + (a.y8 ? size_t(a.H) + size_t(a.H) / 32 : 0);  // a record (16-byte multiple)
  if (bulk_on(I) && size_t(a.M) * rowb >= I.bulk_from && N * R * rowb <= I.L.cap && R * rb <= I.L.cap) {
    const int G = int(std::min<size_t>(R, size_t(I.max_blocks)));
    const int ry8 = 4 * a.H, rys = 5 * a.H;
    if (a.f32) k_arnorm_bulk<true><<<G, T, 0, s>>>(I.ch, k, int(R), uint32_t(rb), ry8, rys, kBal);
    else k_arnorm_bulk<false><<<G, T, 0, s>>>(I.ch, k, int(R), uint32_t(rb), ry8, rys, kBal);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int rows = posted ? a.M : int(std::max<size_t>(1, I.L.cap / rowb));
  for (int m0 = 0; m0 < a.M; m0 += rows) {
    AN c = k;
    c.M = std::min(rows, a.M - m0);
    if (c.part) c.part += size_t(m0) * c.ld_part;
    c.res += size_t(m0) * c.ld_res, c.y += size_t(m0) * c.ld_y;
    if (c.res_out) c.res_out += size_t(m0) * c.ld_res_out;
    if (c.y8) c.y8 += size_t(m0) * c.ld_y8, c.ys += size_t(m0) * c.ld_ys;
    const int G = std::min(c.M, I.max_blocks);
    const uint32_t nb = uint32_t(size_t(c.M) * rowb);
    if (a.f32) k_arnorm<true><<<G, T, 0, s>>>(I.ch, c, nb, bal_bits());
    else k_arnorm<false><<<G, T, 0, s>>>(I.ch, c, nb, bal_bits());
    CUDA_CHECK(cudaGetLastError());
  }
}

void add_rmsnorm(const ArNorm& a, cudaStream_t s) {
  const AN k = an_args(a, false, "add_rmsnorm");
  if (a.M == 0) return;
  const int G = std::min(a.M, 65535);
  if (a.f32) k_addnorm<true><<<G, a.H / 8, 0, s>>>(k);
  else k_addnorm<false><<<G, a.H / 8, 0, s>>>(k);
  CUDA_CHECK(cudaGetLastError());
}

// core/transport.h: comm.cc's make_transport() for world > 2 (this definition replaces its weak stand-in)
std::unique_ptr<Transport> make_ring_transport(const Topo& t, size_t max_elems, int channel, int channels) {
  return std::make_unique<RingRdma>(t, max_elems, channel, channels);
}

}  // namespace PLUS_NS
