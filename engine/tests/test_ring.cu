// test_ring.cu — the ring transport (kernels/comm/ring.h) on N ranks: bits and µs. No torch, no engine: built with
// nvcc from ring.cu, model/patches.cc and this file in an engine export (tools/ring_test.sh builds and runs it on the
// nodes), e.g. nvcc … -DPLUS_NS=<short> -DPLUS_ENVP=<ENV> -D<ENV>_PATCH=PLUS_PATCH -I engine/src
// engine/src/kernels/comm/ring.cu engine/src/model/patches.cc engine/tests/test_ring.cu -libverbs
//
//   test_ring --rank R --world N --links "<links>" [--port P]   one rank per node (links: core/transport.h format,
//                                                                 next=<hca>/<ip>/<peer_ip>[/<gid>]+…;prev=…)
//   test_ring --rank R --world N --links "<links>" --large 1   P709's large variants (run_large below), no bit cases
//   test_ring --loop N --hca <dev>[,<dev2>] --ip <ip>[,<ip2>]     N ranks as threads on this node's one GPU, every
//                                                                 rail looped back on the given device(s) — the
//                                                                 protocol (relays, flags, sums) without the cables;
//                                                                 no timing (the ranks share one GPU)
//
// Bits: every case's inputs are a hash of (case, rank, index), so each rank builds all N inputs and the CPU reference
// (fp32 adds in rank order, one bf16 rounding — the transport's rule) and compares its result bit for bit; then the
// ranks all-gather {hash of every result but the reduce-scatter's (a different part on each rank), mismatches} and
// rank 0 checks they are the same on every rank.
// Every case runs three times: P709 ring_bulk off (the base), on (its defaults), and on with the bulk all-reduce forced
// (threshold 0, 64 KiB chunks: many chunks, short last ones) — each against the same CPU reference (the patch keeps the
// bits); the hash covers all three.
// µs: per size, K back-to-back all-reduces captured in one CUDA graph (as the engine's step graph runs them), replayed;
// the per-call time = replay time / K (median replay). Sizes: Ergo's decode / verify rows (1, 8, 9, 32, 36) × 8192 and
// 16384 bf16 (16 KiB … 1152 KiB), each with P709 off, on with the all-exchange (balanced relays) and on with the bulk
// all-reduce — which path is faster where (the bulk threshold).
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "core/names.h"
#include "kernels/comm/ring.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

uint64_t mix(uint64_t x) {  // splitmix64
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
uint16_t gen_bf16(uint64_t k) {  // ± 2^-8 … 2^9, random mantissa: sums cancel and round
  const uint64_t x = mix(k);
  const uint32_t e = 127 + uint32_t((x >> 1) % 17) - 8;
  return uint16_t(((x & 1) << 15) | (e << 7) | ((x >> 8) & 127));
}
uint32_t gen_f32(uint64_t k) {
  const uint64_t x = mix(k);
  const uint32_t e = 127 + uint32_t((x >> 1) % 33) - 16;
  return uint32_t(((x & 1) << 31) | (e << 23) | ((x >> 8) & 0x7fffff));
}
float f_of(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint32_t u_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
float bf_to_f(uint16_t h) { return f_of(uint32_t(h) << 16); }
uint16_t f_to_bf(float f) {  // round to nearest even (finite values)
  uint32_t u = u_of(f);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}
uint64_t key(int c, int r, size_t i) { return (uint64_t(c) << 48) ^ (uint64_t(r) << 40) ^ i; }

enum Kind { AR16, AR32, RS16, AG, XG, XGI };  // XG / XGI: exchange_rows (P710), pieces out of place / one in place
struct Case {
  const char* name;
  Kind kind;
  size_t n;  // elements (AR, RS: per part); AG: rows
};
const Case kCases[] = {
    {"all-reduce bf16 64 B", AR16, 32},
    {"all-reduce bf16 10 KB", AR16, 5120},
    {"all-reduce bf16 48 KiB (GLM verify c=1)", AR16, 24576},
    {"all-reduce bf16 1 MiB", AR16, 524288},
    {"all-reduce bf16 2000 B (tail)", AR16, 1000},
    {"all-reduce bf16 3 MiB + 16 B (split)", AR16, 1572872},
    {"all-reduce fp32 4099 (tail)", AR32, 4099},
    {"reduce-scatter bf16 4096 / part", RS16, 4096},
    {"all-gather 6 rows · 1024 + 256 B pieces", AG, 6},
    {"all-reduce bf16 [1, 8192] (Ergo decode)", AR16, 8192},
    {"all-reduce bf16 [9, 8192] (Ergo verify c=1)", AR16, 73728},
    {"all-reduce bf16 [36, 16384] (Ergo verify c=4)", AR16, 589824},
    {"all-reduce bf16 1 MiB + 192 B (bulk tail)", AR16, 524384},
    {"all-reduce fp32 256 Ki (bulk fp32)", AR32, 262144},
    {"reduce-scatter bf16 196608 / part (2 calls)", RS16, 196608},
    {"reduce-scatter bf16 100000 / part (pieces, short last)", RS16, 100000},
    {"exchange 22 rows · 1024 + 256 B (short last part)", XG, 22},
    {"exchange 3 rows · 1024 + 256 B (rows < ranks)", XG, 3},
    {"exchange 3000 rows · 1024 B in place (2 calls)", XGI, 3000},
};
constexpr int kCases_n = int(sizeof kCases / sizeof kCases[0]);
constexpr size_t kBufBytes = size_t(16) << 20;  // (the in-place exchange: 3000 rows × 4 ranks × 1024 B)
constexpr int kPasses = 3;  // P709 off · on · on with the bulk all-reduce forced (64 KiB chunks)
// every rank alike, between barriers (--loop: one process-wide switch, the ranks' threads at different calls); passes
// in order, so the defaults stand until pass 2
void set_mode(RingRdma& R, bool on, long long bulk_from, int bulk_kb) {
  R.barrier();
  patch::set(patch::ring_bulk, on);
  R.tune(bulk_from, bulk_kb, -1);
  R.barrier();
}
void set_pass(RingRdma& R, int pass) { set_mode(R, pass > 0, pass == 2 ? 0 : -1, pass == 2 ? 64 : -1); }

// AG layout: per row, piece 0 = 1024 B (src rows 1024 apart), piece 1 = 256 B (src rows 512 apart); dst row =
// [piece 0 of ranks 0 … N−1 | piece 1 of ranks 0 … N−1]
void ag_pieces(int world, char* src, char* dst, AgPiece p[2]) {
  p[0] = AgPiece{src, dst, 1024, (long long)world * 1280, 0, 1024, 1024};
  p[1] = AgPiece{src + 6 * 1024, dst, 512, (long long)world * 1280, (long long)world * 1024, 256, 256};
}

// inputs on the GPU everywhere before any rank starts the call: with --loop the ranks share one context, and a copy
// queued behind a rank's waiting kernel (a pageable copy waits on its stream) would hold the copy engine another
// rank's input copy needs — the same order per rank costs nothing in the one-rank-per-node run
void settle(RingRdma& R, cudaStream_t s) {
  CUDA_CHECK(cudaStreamSynchronize(s));
  R.barrier();
}

struct Result {
  uint64_t hash = 0xcbf29ce484222325ull;
  long long mism = 0;
  std::vector<double> us;  // per timed size
};

const int kTimeRows[] = {1, 8, 9, 32, 36};
constexpr int kTimeN = 10, kVariants = 3;  // rows × {8192, 16384}; P709 off · all-exchange (balanced) · bulk
const char* const kVariantName[kVariants] = {"base", "P709 all-exchange", "P709 bulk"};

// one rank: every case (bits) in every pass, then the timings
void run_rank(RingRdma& R, int rank, int world, bool timing, char* d_in, char* d_aux, Result& res, bool verbose) {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  std::vector<char> h(kBufBytes), want(kBufBytes);
  for (int cp = 0; cp < kPasses * kCases_n; cp++) {
    const int c = cp % kCases_n, pass = cp / kCases_n;
    if (c == 0) set_pass(R, pass);
    const Case& C = kCases[c];
    size_t out_bytes = 0, out_off = 0;
    std::fill(want.begin(), want.end(), 0);
    if (C.kind == AR16 || C.kind == RS16) {
      const size_t parts = C.kind == RS16 ? size_t(world) : 1, n = C.n * parts;
      uint16_t* in = reinterpret_cast<uint16_t*>(h.data());
      for (size_t i = 0; i < n; i++) in[i] = gen_bf16(key(c, rank, i));
      // reference: element i (AR) / this rank's part (RS)
      const size_t i0 = C.kind == RS16 ? size_t(rank) * C.n : 0, i1 = C.kind == RS16 ? i0 + C.n : n;
      uint16_t* w = reinterpret_cast<uint16_t*>(want.data());
      for (size_t i = i0; i < i1; i++) {
        float a = bf_to_f(gen_bf16(key(c, 0, i)));
        for (int k = 1; k < world; k++) a += bf_to_f(gen_bf16(key(c, k, i)));
        w[i] = f_to_bf(a);
      }
      out_off = 2 * i0, out_bytes = 2 * (i1 - i0);
      CUDA_CHECK(cudaMemcpyAsync(d_in, h.data(), 2 * n, cudaMemcpyHostToDevice, s));
      settle(R, s);
      if (C.kind == AR16) R.all_reduce_bf16(reinterpret_cast<bf16*>(d_in), n, s);
      else R.reduce_scatter_bf16(reinterpret_cast<bf16*>(d_in), C.n, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaMemcpyAsync(h.data(), d_in, 2 * n, cudaMemcpyDeviceToHost, s));
    } else if (C.kind == AR32) {
      uint32_t* in = reinterpret_cast<uint32_t*>(h.data());
      uint32_t* w = reinterpret_cast<uint32_t*>(want.data());
      for (size_t i = 0; i < C.n; i++) {
        in[i] = gen_f32(key(c, rank, i));
        float a = f_of(gen_f32(key(c, 0, i)));
        for (int k = 1; k < world; k++) a += f_of(gen_f32(key(c, k, i)));
        w[i] = u_of(a);
      }
      out_bytes = 4 * C.n;
      CUDA_CHECK(cudaMemcpyAsync(d_in, h.data(), 4 * C.n, cudaMemcpyHostToDevice, s));
      settle(R, s);
      R.all_reduce_f32(reinterpret_cast<float*>(d_in), C.n, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaMemcpyAsync(h.data(), d_in, 4 * C.n, cudaMemcpyDeviceToHost, s));
    } else if (C.kind == XG || C.kind == XGI) {
      // exchange_rows (P710): rows [M] in world parts of ⌈M / world⌉ rows. dst row = [piece 0 of ranks 0 … N − 1 | piece
      // 1 of ranks 0 … N − 1] (XG: 1024 + 256 B from d_in, as AG; XGI: one 1024-B piece, this rank's already in its
      // place), every other byte 0x5a before the call. After it this rank's part's rows must be the all-gather's; the
      // rows of the other parts must be as before the call when the ring exchanges (P709 on, world 3 or 4) — and the
      // all-gather's when it falls back to one (pass 0, another world)
      const bool inpl = C.kind == XGI, xg = pass > 0 && (world == 3 || world == 4);
      const int M = int(C.n), W1 = inpl ? 0 : 256, part = (M + world - 1) / world;
      const size_t row = size_t(world) * (1024 + W1), dst_bytes = size_t(M) * row;
      if (dst_bytes > kBufBytes) qlog::fail("test", "%s: %zu bytes at world %d", C.name, dst_bytes, world);
      auto s0 = [&](int r, int m, int b) { return char(mix(key(c, r, size_t(m) * 1024 + b)) & 0xff); };
      auto s1 = [&](int r, int m, int b) { return char(mix(key(c, r, (size_t(1) << 32) + size_t(m) * 256 + b)) & 0xff); };
      std::vector<char> src(inpl ? 0 : size_t(M) * (1024 + 512));
      for (int m = 0; m < M && !inpl; m++) {
        for (int b = 0; b < 1024; b++) src[size_t(m) * 1024 + b] = s0(rank, m, b);
        for (int b = 0; b < 256; b++) src[size_t(M) * 1024 + size_t(m) * 512 + b] = s1(rank, m, b);
      }
      for (int m = 0; m < M; m++) {
        const bool mine = m / part == rank;
        for (int k = 0; k < world; k++) {
          const size_t o0 = size_t(m) * row + size_t(k) * 1024, o1 = size_t(m) * row + size_t(world) * 1024 + size_t(k) * 256;
          const bool there = inpl && k == rank;  // (in place: this rank's piece of every row)
          for (int b = 0; b < 1024; b++) {
            h[o0 + b] = there ? s0(k, m, b) : char(0x5a);
            want[o0 + b] = mine || !xg || there ? s0(k, m, b) : char(0x5a);
          }
          for (int b = 0; b < W1; b++) h[o1 + b] = char(0x5a), want[o1 + b] = mine || !xg ? s1(k, m, b) : char(0x5a);
        }
      }
      out_bytes = dst_bytes;
      if (!inpl) CUDA_CHECK(cudaMemcpyAsync(d_in, src.data(), src.size(), cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(d_aux, h.data(), dst_bytes, cudaMemcpyHostToDevice, s));
      AgPiece p[2];
      p[0] = inpl ? AgPiece{d_aux + size_t(rank) * 1024, d_aux, (long long)row, (long long)row, 0, 1024, 1024}
                  : AgPiece{d_in, d_aux, 1024, (long long)row, 0, 1024, 1024};
      p[1] = AgPiece{d_in + size_t(M) * 1024, d_aux, 512, (long long)row, (long long)world * 1024, 256, 256};
      settle(R, s);
      R.exchange_rows(p, inpl ? 1 : 2, M, s, false);
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaMemcpyAsync(h.data(), d_aux, dst_bytes, cudaMemcpyDeviceToHost, s));
    } else {  // AG: src rows in d_in (piece 0 rows at 0, piece 1 rows at 6·1024 with ld 512), dst in d_aux
      const int M = int(C.n);
      const size_t src_bytes = 6 * 1024 + size_t(M) * 512, dst_bytes = size_t(M) * world * 1280;
      auto src_byte = [&](int r, size_t b) { return char(mix(key(c, r, b)) & 0xff); };
      for (size_t b = 0; b < src_bytes; b++) h[b] = src_byte(rank, b);
      for (int k = 0; k < world; k++)
        for (int m = 0; m < M; m++) {
          for (int b = 0; b < 1024; b++) want[size_t(m) * world * 1280 + size_t(k) * 1024 + b] = src_byte(k, size_t(m) * 1024 + b);
          for (int b = 0; b < 256; b++)
            want[size_t(m) * world * 1280 + size_t(world) * 1024 + size_t(k) * 256 + b] = src_byte(k, 6 * 1024 + size_t(m) * 512 + b);
        }
      out_bytes = dst_bytes;
      CUDA_CHECK(cudaMemcpyAsync(d_in, h.data(), src_bytes, cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemsetAsync(d_aux, 0, dst_bytes, s));
      AgPiece p[2];
      ag_pieces(world, d_in, d_aux, p);
      settle(R, s);
      R.all_gather(p, 2, M, s, false);
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaMemcpyAsync(h.data(), d_aux, dst_bytes, cudaMemcpyDeviceToHost, s));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    long long bad = 0;
    size_t first = 0;
    for (size_t b = 0; b < out_bytes; b++)
      if (h[out_off + b] != want[out_off + b] && !bad++) first = b;
    res.mism += bad;
    // (RS, exchange: each rank its own part — not in the hash the ranks compare)
    if (C.kind != RS16 && C.kind != XG && C.kind != XGI) res.hash = fnv(res.hash, h.data() + out_off, out_bytes);
    if (bad || verbose)
      std::printf("[test] rank %d · pass %d · %-48s %s", rank, pass, C.name, bad ? "" : "= CPU reference\n");
    if (bad) std::printf("%lld bytes differ from the CPU reference (first at byte %zu)\n", bad, first);
  }
  if (timing) {
    char* d = d_aux;
    CUDA_CHECK(cudaMemsetAsync(d, 0, kBufBytes, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int t = 0; t < kVariants * kTimeN; t++) {
      const int v = t / kTimeN, z = t % kTimeN;
      if (z == 0) set_mode(R, v > 0, v == 2 ? 0 : 1LL << 40, 4096);
      const size_t n = size_t(kTimeRows[z / 2]) * (z % 2 ? 16384 : 8192);
      const int K = n * 2 > (size_t(300) << 10) ? 50 : 100;
      for (int i = 0; i < 3; i++) R.all_reduce_bf16(reinterpret_cast<bf16*>(d), n, s);
      cudaGraph_t g;
      cudaGraphExec_t ge;
      CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < K; i++) R.all_reduce_bf16(reinterpret_cast<bf16*>(d), n, s);
      CUDA_CHECK(cudaStreamEndCapture(s, &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
      CUDA_CHECK(cudaStreamSynchronize(s));
      R.barrier();
      for (int w = 0; w < 2; w++) CUDA_CHECK(cudaGraphLaunch(ge, s));
      constexpr int kReps = 9;
      cudaEvent_t ev[kReps + 1];
      for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
      CUDA_CHECK(cudaEventRecord(ev[0], s));
      for (int r = 0; r < kReps; r++) {
        CUDA_CHECK(cudaGraphLaunch(ge, s));
        CUDA_CHECK(cudaEventRecord(ev[r + 1], s));
      }
      CUDA_CHECK(cudaStreamSynchronize(s));
      std::vector<float> ms(kReps);
      for (int r = 0; r < kReps; r++) CUDA_CHECK(cudaEventElapsedTime(&ms[r], ev[r], ev[r + 1]));
      std::sort(ms.begin(), ms.end());
      res.us.push_back(double(ms[kReps / 2]) * 1000.0 / K);
      for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
      CUDA_CHECK(cudaGraphExecDestroy(ge));
      CUDA_CHECK(cudaGraphDestroy(g));
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaStreamDestroy(s));
}

// every rank's {hash, mismatches} through the transport itself (16 bytes a rank)
void cross_check(RingRdma& R, int rank, int world, const Result& res, std::vector<Result>& all) {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  char *d_rec, *d_all;
  CUDA_CHECK(cudaMalloc(&d_rec, 16));
  CUDA_CHECK(cudaMalloc(&d_all, 16 * world));
  const uint64_t rec[2] = {res.hash, uint64_t(res.mism)};
  CUDA_CHECK(cudaMemcpyAsync(d_rec, rec, 16, cudaMemcpyHostToDevice, s));
  settle(R, s);
  AgPiece p{d_rec, d_all, 16, 16LL * world, 0, 16, 16};
  R.all_gather(&p, 1, 1, s, false);
  CUDA_CHECK(cudaStreamSynchronize(s));
  std::vector<uint64_t> h(2 * world);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), d_all, 16 * world, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  all.assign(world, Result{});
  for (int k = 0; k < world; k++) all[k].hash = h[2 * k], all[k].mism = (long long)h[2 * k + 1];
  (void)rank;
  CUDA_CHECK(cudaStreamDestroy(s));
  // (d_rec, d_all freed at exit: a cudaFree synchronizes the device)
}

bool parse_rails(const std::string& v, std::vector<Rail>& out) {
  size_t a = 0;
  while (a <= v.size()) {
    size_t b = v.find('+', a);
    if (b == std::string::npos) b = v.size();
    std::vector<std::string> f;
    for (size_t c = a, d; c <= b; c = d + 1) {
      d = v.find('/', c);
      if (d == std::string::npos || d > b) d = b;
      f.push_back(v.substr(c, d - c));
    }
    if (f.size() < 3 || f.size() > 4) return false;
    Rail r;
    r.hca = f[0], r.ip = f[1], r.peer_ip = f[2], r.gid_index = f.size() == 4 ? std::atoi(f[3].c_str()) : -1;
    out.push_back(r);
    a = b + 1;
  }
  return !out.empty();
}
bool parse_links_local(const std::string& s, Topo& t) {  // the links format of core/transport.h (comm.cc parses it there)
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(';', i);
    if (j == std::string::npos) j = s.size();
    const std::string part = s.substr(i, j - i);
    i = j + 1;
    const size_t eq = part.find('=');
    if (eq == std::string::npos) return false;
    const std::string side = part.substr(0, eq);
    Neighbor* n = side == "next" ? &t.next : side == "prev" ? &t.prev : nullptr;
    if (!n || !parse_rails(part.substr(eq + 1), n->rails)) return false;
  }
  t.next.rank = t.next_rank(), t.prev.rank = t.prev_rank();
  return true;
}
std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> v;
  for (size_t a = 0; a <= s.size();) {
    size_t b = s.find(c, a);
    if (b == std::string::npos) b = s.size();
    v.push_back(s.substr(a, b - a));
    a = b + 1;
  }
  return v;
}

// --large 1: Comm's staging (32 MiB a call), a [4096, 8192] bf16 all-reduce (64 MiB) eager — 1 warm call, then 8 timed —
// in P709's variants (results not checked: zeros; the bits of the default are test_comm's): base, the bulk all-reduce at
// 8 MiB chunks (copies under a transfer on all 16 / 8 / 4 blocks; without its copies and sums: the transfer alone) and
// at 4 MiB; then the reduce-scatters of a prefill lane (SP) — base, one post a call, in pieces (k_rsbulk)
int run_large(const Topo& t, int rank) {
  const size_t n = size_t(4096) * 8192;
  char* d;
  CUDA_CHECK(cudaMalloc(&d, 2 * n));
  CUDA_CHECK(cudaMemset(d, 0, 2 * n));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  struct V {
    const char* name;
    bool on;
    int kb, blocks, skip, copy_blocks;
  };
  const V vs[] = {{"base", false, 8192, 16, 0, 0},
                  {"bulk 8 MiB chunks · 16 blocks", true, 8192, 16, 0, 0},
                  {"bulk 8 MiB · 16 · copies on 8 blocks", true, 8192, 16, 0, 8},
                  {"bulk 8 MiB · 16 · copies on 4 blocks", true, 8192, 16, 0, 4},
                  {"bulk 8 MiB · 16, transfer only", true, 8192, 16, 7, 0},
                  {"bulk 4 MiB · 16", true, 4096, 16, 0, 0}};
  {
    RingRdma R(t, size_t(16) << 20);
    for (const V& v : vs) {
      set_mode(R, v.on, 0, v.kb);
      R.tune(-1, -1, v.blocks, v.skip, v.copy_blocks);
      R.all_reduce_bf16(reinterpret_cast<bf16*>(d), n, s);
      CUDA_CHECK(cudaStreamSynchronize(s));
      R.barrier();
      cudaEvent_t a, b;
      CUDA_CHECK(cudaEventCreate(&a));
      CUDA_CHECK(cudaEventCreate(&b));
      CUDA_CHECK(cudaEventRecord(a, s));
      for (int i = 0; i < 8; i++) R.all_reduce_bf16(reinterpret_cast<bf16*>(d), n, s);
      CUDA_CHECK(cudaEventRecord(b, s));
      CUDA_CHECK(cudaEventSynchronize(b));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      if (rank == 0)
        std::printf("[large] all-reduce bf16 [4096, 8192] 64 MiB · %-40s %7.2f ms · %6.2f GB/s\n", v.name, ms / 8,
                    2.0 * n / (ms / 8) / 1e6);
      cudaEventDestroy(a), cudaEventDestroy(b);
    }
    R.tune(-1, -1, -1, 0, 0);
    // the reduce-scatters of a prefill lane (SP): [1024, 16384] (the MoE row, 8 MiB a part) and [1024, 8192] (attention,
    // 4 MiB a part) — base, one reduce-scatter post a call, in pieces
    struct W {
      const char* name;
      bool on;
      int pipe;
    };
    const W ws[] = {{"base", false, 1}, {"reduce-scatter post", true, 0}, {"reduce-scatter posts in pieces", true, 1}};
    for (size_t part : {size_t(1024) * 16384 / 4, size_t(1024) * 8192 / 4})
      for (const W& w : ws) {
        set_mode(R, w.on, -1, 8192);
        R.tune(-1, -1, -1, -1, -1, w.pipe);
        R.reduce_scatter_bf16(reinterpret_cast<bf16*>(d), part, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        R.barrier();
        cudaEvent_t a, b;
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
        CUDA_CHECK(cudaEventRecord(a, s));
        for (int i = 0; i < 16; i++) R.reduce_scatter_bf16(reinterpret_cast<bf16*>(d), part, s);
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        if (rank == 0)
          std::printf("[large] reduce-scatter bf16 %2zu MiB (%zu MiB a part) · %-32s %7.3f ms · %6.2f GB/s of input\n",
                      8 * part >> 20, 2 * part >> 20, w.name, ms / 16, 8.0 * part / (ms / 16) / 1e6);
        cudaEvent_t* e[2] = {&a, &b};
        for (auto* x : e) cudaEventDestroy(*x);
      }
    R.tune(-1, -1, -1, -1, -1, 1);
  }
  CUDA_CHECK(cudaStreamDestroy(s));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int rank = -1, world = 4, loop = 0, port = 29610, large = 0;
  std::string links, hca, ip;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--rank") rank = std::atoi(v.c_str());
    else if (k == "--world") world = std::atoi(v.c_str());
    else if (k == "--links") links = v;
    else if (k == "--port") port = std::atoi(v.c_str());
    else if (k == "--loop") loop = std::atoi(v.c_str());
    else if (k == "--hca") hca = v;
    else if (k == "--ip") ip = v;
    else if (k == "--large") large = std::atoi(v.c_str());
    else qlog::fail("test", "unknown option %s", k.c_str());
  }
  const size_t max_elems = size_t(1) << 20;  // 2 MiB of bf16 a call: Ergo's verify rows in one (the 3 MiB case splits)
  if (loop) {  // N threads on this GPU, rails looped back
    setenv(PLUS_ENV("RING_CPU"), "-1", 1);  // N proxies: none pinned to one CPU
    const auto hs = split(hca, ','), is = split(ip, ',');
    if (hs.empty() || hs.size() != is.size()) qlog::fail("test", "--loop needs --hca and --ip lists of one length");
    std::vector<Result> res(loop);
    std::vector<std::thread> th;
    for (int r = 0; r < loop; r++)
      th.emplace_back([&, r] {
        CUDA_CHECK(cudaSetDevice(0));
        char *d_in, *d_aux;
        CUDA_CHECK(cudaMalloc(&d_in, kBufBytes));
        CUDA_CHECK(cudaMalloc(&d_aux, kBufBytes));
        Topo t;
        t.world = loop, t.rank = r, t.port = port;
        for (size_t j = 0; j < hs.size(); j++) {
          Rail x;
          x.hca = hs[j], x.ip = is[j], x.peer_ip = is[j];
          t.next.rails.push_back(x), t.prev.rails.push_back(x);
        }
        t.next.rank = t.next_rank(), t.prev.rank = t.prev_rank();
        RingRdma R(t, max_elems);
        run_rank(R, r, loop, false, d_in, d_aux, res[r], r == 0);
        unsigned long long st[5];
        R.stats(st);
        std::printf("[test] rank %d · posted %llu · relayed %llu→next %llu→prev · held %llu · retries %llu\n", r, st[0], st[1],
                    st[2], st[3], st[4]);
      });
    for (auto& x : th) x.join();
    bool same = true;
    long long bad = 0;
    for (int r = 0; r < loop; r++) same = same && res[r].hash == res[0].hash, bad += res[r].mism;
    if (!same || bad) qlog::fail("test", "loop %d ranks: %s, %lld bytes differ from the CPU reference", loop,
                                 same ? "results the same on every rank" : "results DIFFER between ranks", bad);
    qlog::ok("test", "loop %d ranks · %d cases × %d passes · every rank = CPU reference, bit for bit · hash %016llx", loop,
             kCases_n, kPasses,
             (unsigned long long)res[0].hash);
    return 0;
  }
  Topo t;
  t.world = world, t.rank = rank, t.port = port;
  if (rank < 0 || rank >= world || !parse_links_local(links, t)) qlog::fail("test", "need --rank, --world, --links");
  CUDA_CHECK(cudaSetDevice(0));
  if (large) return run_large(t, rank);
  char *d_in, *d_aux;
  CUDA_CHECK(cudaMalloc(&d_in, kBufBytes));
  CUDA_CHECK(cudaMalloc(&d_aux, kBufBytes));
  Result res;
  std::vector<Result> all;
  {
    RingRdma R(t, max_elems);
    run_rank(R, rank, world, true, d_in, d_aux, res, rank == 0);
    cross_check(R, rank, world, res, all);
    unsigned long long st[5];
    R.stats(st);
    std::printf("[test] rank %d · posted %llu · relayed %llu→next %llu→prev · held %llu · retries %llu · proxy CPU %d\n", rank,
                st[0], st[1], st[2], st[3], st[4], R.proxy_cpu());
  }
  bool same = true;
  long long bad = 0;
  for (int k = 0; k < world; k++) same = same && all[k].hash == all[0].hash, bad += all[k].mism;
  if (rank == 0) {
    if (!same || bad)
      qlog::fail("test", "%d ranks: %s, %lld bytes differ from the CPU reference", world,
                 same ? "results the same on every rank" : "results DIFFER between ranks", bad);
    qlog::ok("test", "bits · %d ranks · %d cases × %d passes (P709 off / on / bulk forced) · every rank = CPU reference "
             "and = each other · hash %016llx", world, kCases_n, kPasses, (unsigned long long)all[0].hash);
    std::printf("[test] µs a call (all-reduce bf16, 100 / 50-call graph replays, median): rows × width · %s / %s / %s\n",
                kVariantName[0], kVariantName[1], kVariantName[2]);
    for (int z = 0; z < kTimeN; z++)
      std::printf("[time] [%2d, %5d] %7.1f KiB · %7.1f / %7.1f / %7.1f µs\n", kTimeRows[z / 2], z % 2 ? 16384 : 8192,
                  kTimeRows[z / 2] * (z % 2 ? 32.0 : 16.0), res.us[z], res.us[kTimeN + z], res.us[2 * kTimeN + z]);
  }
  return (!same || bad) ? 1 : 0;
}
