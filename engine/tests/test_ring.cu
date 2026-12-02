// test_ring.cu — the ring transport (kernels/comm/ring.h) on N ranks: bits and µs. No torch, no engine: built with
// nvcc from ring.cu and this file (tools/ring_test.sh builds and runs it on the nodes).
//
//   test_ring --rank R --world N --links "<links>" [--port P]   one rank per node (links: core/transport.h format,
//                                                                 next=<hca>/<ip>/<peer_ip>[/<gid>]+…;prev=…)
//   test_ring --loop N --hca <dev>[,<dev2>] --ip <ip>[,<ip2>]     N ranks as threads on this node's one GPU, every
//                                                                 rail looped back on the given device(s) — the
//                                                                 protocol (relays, flags, sums) without the cables;
//                                                                 no timing (the ranks share one GPU)
//
// Bits: every case's inputs are a hash of (case, rank, index), so each rank builds all N inputs and the CPU reference
// (fp32 adds in rank order, one bf16 rounding — the transport's rule) and compares its result bit for bit; then the
// ranks all-gather {hash of every result but the reduce-scatter's (a different part on each rank), mismatches} and
// rank 0 checks they are the same on every rank.
// µs: per size, K back-to-back all-reduces captured in one CUDA graph (as the engine's step graph runs them), replayed;
// the per-call time = replay time / K (median replay). Sizes: 64 B, 10 KB, 48 KiB (a GLM-5.3 verify step at c = 1:
// 6 rows × 4096 bf16), 1 MiB.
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

enum Kind { AR16, AR32, RS16, AG };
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
};
constexpr int kCases_n = int(sizeof kCases / sizeof kCases[0]);
constexpr size_t kBufBytes = size_t(4) << 20;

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

const size_t kTimeBytes[] = {64, 10240, 49152, size_t(1) << 20};
const int kTimeK[] = {200, 200, 100, 20};

// one rank: every case (bits), then the timings
void run_rank(RingRdma& R, int rank, int world, bool timing, char* d_in, char* d_aux, Result& res, bool verbose) {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  std::vector<char> h(kBufBytes), want(kBufBytes);
  for (int c = 0; c < kCases_n; c++) {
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
    if (C.kind != RS16) res.hash = fnv(res.hash, h.data() + out_off, out_bytes);  // (RS: each rank its own part)
    if (bad || verbose)
      std::printf("[test] rank %d · %-44s %s", rank, C.name, bad ? "" : "= CPU reference\n");
    if (bad) std::printf("%lld bytes differ from the CPU reference (first at byte %zu)\n", bad, first);
  }
  if (timing) {
    char* d = d_aux;
    CUDA_CHECK(cudaMemsetAsync(d, 0, kBufBytes, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int t = 0; t < 4; t++) {
      const size_t n = kTimeBytes[t] / 2;
      const int K = kTimeK[t];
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

}  // namespace

int main(int argc, char** argv) {
  int rank = -1, world = 4, loop = 0, port = 29610;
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
    else qlog::fail("test", "unknown option %s", k.c_str());
  }
  const size_t max_elems = size_t(1) << 19;  // 1 MiB of bf16 a call (Pico's cap)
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
    qlog::ok("test", "loop %d ranks · %d cases · every rank = CPU reference, bit for bit · hash %016llx", loop, kCases_n,
             (unsigned long long)res[0].hash);
    return 0;
  }
  Topo t;
  t.world = world, t.rank = rank, t.port = port;
  if (rank < 0 || rank >= world || !parse_links_local(links, t)) qlog::fail("test", "need --rank, --world, --links");
  CUDA_CHECK(cudaSetDevice(0));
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
    qlog::ok("test", "bits · %d ranks · %d cases · every rank = CPU reference and = each other · hash %016llx", world,
             kCases_n, (unsigned long long)all[0].hash);
    std::printf("[test] µs a call (all-reduce bf16, %d-call graph replays, median):", kTimeK[0]);
    for (int i = 0; i < 4; i++)
      std::printf(" %s %.2f ·", kTimeBytes[i] >= 1048576 ? "1 MiB" : kTimeBytes[i] >= 49152 ? "48 KiB"
                                : kTimeBytes[i] >= 10240 ? "10 KB" : "64 B", res.us[i]);
    std::printf("\n");
  }
  return (!same || bad) ? 1 : 0;
}
