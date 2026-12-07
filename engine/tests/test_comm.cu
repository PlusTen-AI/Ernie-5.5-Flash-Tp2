// test_comm.cu — the engine's Comm (core/comm.h) on `world` ranks, one per node: every collective an engine calls, through
// Comm (not the transport directly), each result checked bit for bit against a CPU reference (sums: fp32 adds in rank
// order, one rounding — core/transport.h) on every rank, and the ranks' result hashes compared. No torch, no model:
// nvcc from an engine tree (its model/patches.def: P001 rdma_ar, P076, P075, P079 at their defaults; XX_PATCHES
// applies), e.g. in the image:
//   nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -Xcompiler -ffp-contract=off
//     -DPLUS_NS=<short> -DPLUS_ENVP=<ENV> -D<ENV>_PATCH=PLUS_PATCH -I engine/src engine/src/core/comm.cc
//     engine/src/kernels/comm/rdma_ar.cu engine/src/kernels/comm/ring.cu engine/src/model/patches.cc
//     engine/tests/test_comm.cu -lnccl -libverbs -o test_comm
//   test_comm --world N --rank R [--port P] [--bench 1]
//     (XX_HEAD_IP: the head's address this rank reaches; world > 2: XX_LINKS, this rank's ring links — tools/tpn.sh /
//     server/control.py pair set both)
// Cases: all-reduce bf16 (64 B, 48 KiB, 34 MiB: split by the staging), fp32 (4099), reduce-scatter bf16 (4096 a part;
// 1001 a part — world > 2: the all-reduce path), all-gather rows (aligned pieces; unaligned pieces — world > 2: through
// scratch), flat all-gathers (fp32 × 1 = the model's both_ranks, bf16 × 600000), barrier, the asynchronous path (P075:
// an all-reduce and a background row gather outstanding, a plain all-reduce behind them on the comm stream), and three
// all-reduces captured in a CUDA graph and replayed. Then core/split.h on the GPU (LSE merge, merged_rank) = the host.
// --bench 1 (a model's sizes, timed; in place of the cases above): each size once against the CPU reference as above,
// then decode sizes in µs a call (K calls captured in a CUDA graph, replayed), prefill sizes in ms a call (eager) and
// GB/s (the buffer's bytes / time). Sizes (hidden H = 8192, vocab part Vr = 65536 a rank — Ergo TP4): all-reduce bf16
// [rows, H] and [rows, 2H] at rows 1, 8, 32 and 4096; all-gather of [rows, H] bf16 a rank (embedding rows) at rows 1,
// 32; flat all-gather of [R, Vr] fp32 a rank (the head's logit rows, the full rows on every rank) at R = 1, 8, 32.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/comm.h"
#include "core/log.h"
#include "core/names.h"
#include "core/split.h"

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
char gen_byte(int c, int r, size_t b) { return char(mix(key(c, r, b)) & 0xff); }

struct T {
  int rank, world;
  Comm& C;
  cudaStream_t s;
  uint64_t hash = 0xcbf29ce484222325ull;
  long long bad = 0;
  int cases = 0;
  void check(const char* name, const void* got, const void* want, size_t bytes, bool hashed = true) {
    long long n = 0;
    size_t first = 0;
    const char* g = static_cast<const char*>(got);
    const char* w = static_cast<const char*>(want);
    for (size_t b = 0; b < bytes; b++)
      if (g[b] != w[b] && !n++) first = b;
    bad += n, cases++;
    if (hashed) hash = fnv(hash, got, bytes);
    if (n) std::printf("[test] rank %d · %-52s %lld bytes differ from the CPU reference (first at byte %zu)\n", rank, name,
                       n, first);
    else if (rank == 0) std::printf("[test] rank 0 · %-52s = CPU reference\n", name);
  }
  // bf16 inputs of case c (this rank's) and the reference sum of elements [i0, i1)
  void bf16_in(int c, size_t n, std::vector<uint16_t>& in) {
    in.resize(n);
    for (size_t i = 0; i < n; i++) in[i] = gen_bf16(key(c, rank, i));
  }
  uint16_t bf16_sum(int c, size_t i) {
    float a = bf_to_f(gen_bf16(key(c, 0, i)));
    for (int k = 1; k < world; k++) a += bf_to_f(gen_bf16(key(c, k, i)));
    return f_to_bf(a);
  }
};

void ar_bf16(T& t, int c, const char* name, size_t n, void* d) {
  std::vector<uint16_t> in, want(n), got(n);
  t.bf16_in(c, n, in);
  for (size_t i = 0; i < n; i++) want[i] = t.bf16_sum(c, i);
  CUDA_CHECK(cudaMemcpyAsync(d, in.data(), 2 * n, cudaMemcpyHostToDevice, t.s));
  t.C.all_reduce_bf16(static_cast<bf16*>(d), n, t.s);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d, 2 * n, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  t.check(name, got.data(), want.data(), 2 * n);
}

void ar_f32(T& t, int c, size_t n, void* d) {
  std::vector<uint32_t> in(n), want(n), got(n);
  for (size_t i = 0; i < n; i++) {
    in[i] = gen_f32(key(c, t.rank, i));
    float a = f_of(gen_f32(key(c, 0, i)));
    for (int k = 1; k < t.world; k++) a += f_of(gen_f32(key(c, k, i)));
    want[i] = u_of(a);
  }
  CUDA_CHECK(cudaMemcpyAsync(d, in.data(), 4 * n, cudaMemcpyHostToDevice, t.s));
  t.C.all_reduce_f32(static_cast<float*>(d), n, t.s);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d, 4 * n, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  t.check("all-reduce fp32 4099 (tail)", got.data(), want.data(), 4 * n);
}

void rs_bf16(T& t, int c, const char* name, size_t n, void* d) {  // n a part; the check: this rank's part only
  const size_t all = n * size_t(t.world);
  std::vector<uint16_t> in, want(n), got(n);
  t.bf16_in(c, all, in);
  for (size_t i = 0; i < n; i++) want[i] = t.bf16_sum(c, size_t(t.rank) * n + i);
  CUDA_CHECK(cudaMemcpyAsync(d, in.data(), 2 * all, cudaMemcpyHostToDevice, t.s));
  t.C.reduce_scatter_bf16(static_cast<bf16*>(d), n, t.s);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), static_cast<char*>(d) + 2 * size_t(t.rank) * n, 2 * n, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  t.check(name, got.data(), want.data(), 2 * n, false);  // (a different part on each rank: not hashed)
}

// rows M of two pieces: piece 0 = w0 bytes (src rows ld0 apart at src), piece 1 = w1 bytes (rows ld1 apart at src + o1);
// dst row (dld bytes) = [piece 0 of ranks 0 … N−1 at a0 + r·w0 | piece 1 of ranks 0 … N−1 at a1 + r·w1]
struct AgShape {
  int M, w0, w1, ld0, ld1, o1, a0, a1, dld;
};
void ag_rows(T& t, int c, const char* name, const AgShape& g, char* d_src, char* d_dst, bool async) {
  const size_t src_bytes = size_t(g.o1) + size_t(g.M) * g.ld1, dst_bytes = size_t(g.M) * g.dld;
  std::vector<char> src(src_bytes), want(dst_bytes, 0), got(dst_bytes);
  for (size_t b = 0; b < src_bytes; b++) src[b] = gen_byte(c, t.rank, b);
  for (int k = 0; k < t.world; k++)
    for (int m = 0; m < g.M; m++) {
      for (int b = 0; b < g.w0; b++) want[size_t(m) * g.dld + g.a0 + size_t(k) * g.w0 + b] = gen_byte(c, k, size_t(m) * g.ld0 + b);
      for (int b = 0; b < g.w1; b++)
        want[size_t(m) * g.dld + g.a1 + size_t(k) * g.w1 + b] = gen_byte(c, k, g.o1 + size_t(m) * g.ld1 + b);
    }
  CUDA_CHECK(cudaMemcpyAsync(d_src, src.data(), src_bytes, cudaMemcpyHostToDevice, t.s));
  CUDA_CHECK(cudaMemsetAsync(d_dst, 0, dst_bytes, t.s));
  const AgPiece p[2] = {{d_src, d_dst, g.ld0, g.dld, g.a0, g.w0, g.w0},
                        {d_src + g.o1, d_dst, g.ld1, g.dld, g.a1, g.w1, g.w1}};
  const int np = g.w1 ? 2 : 1;  // (w1 = 0: one piece)
  if (async) t.C.join(t.C.all_gather_rows_async(p, np, g.M, t.s), t.s);
  else t.C.all_gather_rows(p, np, g.M, t.s);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_dst, dst_bytes, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  t.check(name, got.data(), want.data(), dst_bytes);
}

void ag_flat(T& t, int c, const char* name, size_t n, bool f32, char* d_src, char* d_dst) {
  const size_t eb = f32 ? 4 : 2, bytes = n * eb;
  std::vector<char> src(bytes), want(bytes * t.world), got(bytes * t.world);
  for (size_t b = 0; b < bytes; b++) src[b] = gen_byte(c, t.rank, b);
  for (int k = 0; k < t.world; k++)
    for (size_t b = 0; b < bytes; b++) want[size_t(k) * bytes + b] = gen_byte(c, k, b);
  CUDA_CHECK(cudaMemcpyAsync(d_src, src.data(), bytes, cudaMemcpyHostToDevice, t.s));
  if (f32) t.C.all_gather_f32(reinterpret_cast<float*>(d_src), reinterpret_cast<float*>(d_dst), n, t.s);
  else t.C.all_gather_bf16(reinterpret_cast<bf16*>(d_src), reinterpret_cast<bf16*>(d_dst), n, t.s);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_dst, got.size(), cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  t.check(name, got.data(), want.data(), got.size());
}

// P075: an all-reduce (a) and a background row gather (b) outstanding, then a plain all-reduce (c: through the comm
// stream behind them), joined after
void async_mix(T& t, int c, char* d0, char* d1, char* d2, char* d3) {
  const size_t na = 24576, nc = 4096;
  std::vector<uint16_t> ia, ic, wa(na), wc(nc), ga(na), gc(nc);
  t.bf16_in(c, na, ia);
  t.bf16_in(c + 1, nc, ic);
  for (size_t i = 0; i < na; i++) wa[i] = t.bf16_sum(c, i);
  for (size_t i = 0; i < nc; i++) wc[i] = t.bf16_sum(c + 1, i);
  const int M = 4, W = 4096;
  std::vector<char> sb(size_t(M) * W), wb(size_t(M) * W * t.world), gb(wb.size());
  for (size_t b = 0; b < sb.size(); b++) sb[b] = gen_byte(c + 2, t.rank, b);
  for (int k = 0; k < t.world; k++)
    for (int m = 0; m < M; m++)
      for (int b = 0; b < W; b++) wb[(size_t(m) * t.world + k) * W + b] = gen_byte(c + 2, k, size_t(m) * W + b);
  CUDA_CHECK(cudaMemcpyAsync(d0, ia.data(), 2 * na, cudaMemcpyHostToDevice, t.s));
  CUDA_CHECK(cudaMemcpyAsync(d1, ic.data(), 2 * nc, cudaMemcpyHostToDevice, t.s));
  CUDA_CHECK(cudaMemcpyAsync(d2, sb.data(), sb.size(), cudaMemcpyHostToDevice, t.s));
  const int ta = t.C.all_reduce_bf16_async(reinterpret_cast<bf16*>(d0), na, t.s);
  const AgPiece p{d2, d3, W, (long long)W * t.world, 0, W, W};
  const int tb = t.C.all_gather_rows_async(&p, 1, M, t.s);
  t.C.all_reduce_bf16(reinterpret_cast<bf16*>(d1), nc, t.s);
  t.C.join(ta, t.s);
  t.C.join(tb, t.s);
  CUDA_CHECK(cudaMemcpyAsync(ga.data(), d0, 2 * na, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaMemcpyAsync(gc.data(), d1, 2 * nc, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaMemcpyAsync(gb.data(), d3, gb.size(), cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  t.check("async (P075): all-reduce bf16 48 KiB outstanding", ga.data(), wa.data(), 2 * na);
  t.check("async (P075): row gather 4 × 4 KiB in the background", gb.data(), wb.data(), gb.size());
  t.check("async (P075): plain all-reduce behind them", gc.data(), wc.data(), 2 * nc);
}

// three all-reduces (sizes of a decode step: 1, 6, 16 rows × 4096) captured once, inputs reset, the graph launched
void graph(T& t, int c, char* d) {
  const size_t n[3] = {4096, 6 * 4096, 16 * 4096};
  size_t off[3], all = 0;
  for (int i = 0; i < 3; i++) off[i] = all, all += n[i];
  std::vector<uint16_t> in(all), want(all), got(all);
  for (int i = 0; i < 3; i++)
    for (size_t j = 0; j < n[i]; j++) {
      in[off[i] + j] = gen_bf16(key(c + i, t.rank, j));
      want[off[i] + j] = t.bf16_sum(c + i, j);
    }
  bf16* b = reinterpret_cast<bf16*>(d);
  for (int i = 0; i < 3; i++) t.C.all_reduce_bf16(b + off[i], n[i], t.s);  // warm every size before the capture
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  cudaGraph_t g;
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaStreamBeginCapture(t.s, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < 3; i++) t.C.all_reduce_bf16(b + off[i], n[i], t.s);
  CUDA_CHECK(cudaStreamEndCapture(t.s, &g));
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  CUDA_CHECK(cudaMemcpyAsync(d, in.data(), 2 * all, cudaMemcpyHostToDevice, t.s));
  CUDA_CHECK(cudaGraphLaunch(ge, t.s));
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d, 2 * all, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaStreamSynchronize(t.s));
  t.check("graph: 3 all-reduces (1, 6, 16 rows × 4096) replayed", got.data(), want.data(), 2 * all);
  CUDA_CHECK(cudaGraphExecDestroy(ge));
  CUDA_CHECK(cudaGraphDestroy(g));
}

// core/split.h on the GPU: the LSE merge (world 2 and 4, an exact ex2 for integer exponents: the fold order and the
// rounding are what is checked) and merged_rank, against the same functions on the host
struct Ex2i {
  __host__ __device__ float operator()(float x) const { return ldexpf(1.f, int(x)); }
};
__global__ void k_split(const float* L, const float* a, int n, float* o2, float* o4, const uint64_t* keys, long long ld,
                        const int* cnt, int N, int* rk) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float l2[2] = {L[4 * i], L[4 * i + 1]}, a2[2] = {a[4 * i], a[4 * i + 1]}, w2[2];
    float l4[4] = {L[4 * i], L[4 * i + 1], L[4 * i + 2], L[4 * i + 3]}, a4[4] = {a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]}, w4[4];
    o2[i] = lse_mix<2>(a2, w2, lse_weights<2>(l2, w2, Ex2i{}));
    o4[i] = lse_mix<4>(a4, w4, lse_weights<4>(l4, w4, Ex2i{}));
  }
  if (i < N * ld) {
    const int l = int(i / ld), j = int(i % ld);
    rk[i] = j < cnt[l] ? merged_rank(keys, ld, cnt, N, l, j) : -1;
  }
}
void split_dev(T& t) {
  const int n = 4096, N = 4, ld = 512;
  std::vector<float> L(4 * n), a(4 * n), h2(n), h4(n), g2(n), g4(n);
  for (int i = 0; i < 4 * n; i++) {
    const uint64_t x = mix(key(90, 0, i));
    L[i] = (x % 23 == 0) ? -INFINITY : float(int(x % 41) - 20);
    a[i] = f_of(gen_f32(key(91, 0, i)));
  }
  for (int i = 0; i < n; i++) {
    float l2[2] = {L[4 * i], L[4 * i + 1]}, a2[2] = {a[4 * i], a[4 * i + 1]}, w2[2];
    float l4[4] = {L[4 * i], L[4 * i + 1], L[4 * i + 2], L[4 * i + 3]}, a4[4] = {a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]}, w4[4];
    h2[i] = lse_mix<2>(a2, w2, lse_weights<2>(l2, w2, Ex2i{}));
    h4[i] = lse_mix<4>(a4, w4, lse_weights<4>(l4, w4, Ex2i{}));
  }
  std::vector<uint64_t> keys(size_t(N) * ld, 0);
  std::vector<int> cnt(N), hr(size_t(N) * ld, -1), gr(hr.size());
  for (int l = 0, pos = 0; l < N; l++) {
    cnt[l] = 100 + int(mix(key(92, l, 0)) % (ld - 100));
    std::vector<uint64_t> k;
    for (int j = 0; j < cnt[l]; j++) k.push_back(topk_key(float(int(mix(key(93, l, j)) % 64)) / 8.f, pos++));
    std::sort(k.rbegin(), k.rend());
    std::copy(k.begin(), k.end(), keys.begin() + size_t(l) * ld);
  }
  for (int l = 0; l < N; l++)
    for (int j = 0; j < cnt[l]; j++) hr[size_t(l) * ld + j] = merged_rank(keys.data(), ld, cnt.data(), N, l, j);
  float *dL, *da, *d2, *d4;
  uint64_t* dk;
  int *dc, *dr;
  CUDA_CHECK(cudaMalloc(&dL, 16 * n));
  CUDA_CHECK(cudaMalloc(&da, 16 * n));
  CUDA_CHECK(cudaMalloc(&d2, 4 * n));
  CUDA_CHECK(cudaMalloc(&d4, 4 * n));
  CUDA_CHECK(cudaMalloc(&dk, 8 * keys.size()));
  CUDA_CHECK(cudaMalloc(&dc, 4 * N));
  CUDA_CHECK(cudaMalloc(&dr, 4 * hr.size()));
  CUDA_CHECK(cudaMemcpy(dL, L.data(), 16 * n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(da, a.data(), 16 * n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, keys.data(), 8 * keys.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dc, cnt.data(), 4 * N, cudaMemcpyHostToDevice));
  const int tot = std::max(n, N * ld);
  k_split<<<(tot + 255) / 256, 256>>>(dL, da, n, d2, d4, dk, ld, dc, N, dr);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(g2.data(), d2, 4 * n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(g4.data(), d4, 4 * n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(gr.data(), dr, 4 * gr.size(), cudaMemcpyDeviceToHost));
  t.check("split.h: LSE merge world 2 (GPU = host)", g2.data(), h2.data(), 4 * n, false);
  t.check("split.h: LSE merge world 4 (GPU = host)", g4.data(), h4.data(), 4 * n, false);
  t.check("split.h: merged_rank 4 lists (GPU = host)", gr.data(), hr.data(), 4 * gr.size(), false);
  cudaFree(dL), cudaFree(da), cudaFree(d2), cudaFree(d4), cudaFree(dk), cudaFree(dc), cudaFree(dr);
}

// --bench: µs a call — K calls of f captured in one graph, one warm replay, then R replays between events
template <class F>
double graph_us(cudaStream_t s, F f, int K = 16, int R = 64) {
  cudaGraph_t g;
  cudaGraphExec_t ge;
  cudaEvent_t a, b;
  CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < K; i++) f();
  CUDA_CHECK(cudaStreamEndCapture(s, &g));
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaGraphLaunch(ge, s));
  CUDA_CHECK(cudaEventRecord(a, s));
  for (int i = 0; i < R; i++) CUDA_CHECK(cudaGraphLaunch(ge, s));
  CUDA_CHECK(cudaEventRecord(b, s));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a), cudaEventDestroy(b), cudaGraphExecDestroy(ge), cudaGraphDestroy(g);
  return 1e3 * ms / (K * R);
}
// ms a call, eager: R calls between events (after the checked call: warm)
template <class F>
double eager_ms(cudaStream_t s, F f, int R = 8) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventRecord(a, s));
  for (int i = 0; i < R; i++) f();
  CUDA_CHECK(cudaEventRecord(b, s));
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  cudaEventDestroy(a), cudaEventDestroy(b);
  return ms / R;
}
void say(const T& t, const char* what, size_t bytes, double us, bool prefill) {
  if (t.rank) return;
  if (prefill)
    std::printf("[bench] %-44s %8.1f MiB · %8.2f ms a call · %6.2f GB/s (bytes / time)\n", what, bytes / 1048576.0,
                us / 1e3, bytes / us / 1e3);
  else std::printf("[bench] %-44s %8.1f KiB · %8.1f µs a call (graph replay)\n", what, bytes / 1024.0, us);
}

void bench(T& t, char* d0, char* d1, char* d2) {
  const int H = 8192, Vr = 65536, W = t.world;
  char name[96];
  int c = 100;
  for (int w : {H, 2 * H})
    for (int rows : {1, 8, 32, 4096}) {
      const size_t n = size_t(rows) * w;
      std::snprintf(name, sizeof name, "all-reduce bf16 [%d, %d]", rows, w);
      ar_bf16(t, c++, name, n, d0);
      CUDA_CHECK(cudaMemsetAsync(d0, 0, 2 * n, t.s));  // (sums of zeros: the values stay finite)
      auto f = [&] { t.C.all_reduce_bf16(reinterpret_cast<bf16*>(d0), n, t.s); };
      say(t, name, 2 * n, rows > 128 ? 1e3 * eager_ms(t.s, f) : graph_us(t.s, f), rows > 128);
    }
  for (int rows : {1, 32}) {  // embedding rows: each rank's [rows, H] → [rows][W × H]
    const int wb = 2 * H;
    std::snprintf(name, sizeof name, "all-gather rows bf16 [%d, %d] a rank", rows, H);
    ag_rows(t, c++, name, {rows, wb, 0, wb, 0, rows * wb, 0, 0, W * wb}, d1, d2, false);
    const AgPiece p{d1, d2, wb, (long long)W * wb, 0, wb, wb};
    say(t, name, size_t(rows) * wb, graph_us(t.s, [&] { t.C.all_gather_rows(&p, 1, rows, t.s); }), false);
  }
  for (int R : {1, 8, 32}) {  // the head's logit rows: each rank's [R, Vr] fp32 → [W][R][Vr] (then [R][W·Vr])
    const size_t n = size_t(R) * Vr;
    std::snprintf(name, sizeof name, "all-gather fp32 [%d, %d] a rank (logits)", R, Vr);
    ag_flat(t, c++, name, n, true, d1, d2);
    say(t, name, 4 * n, graph_us(t.s, [&] {
          t.C.all_gather_f32(reinterpret_cast<float*>(d1), reinterpret_cast<float*>(d2), n, t.s);
        }), false);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int rank = -1, world = 0, port = 29611, bench_on = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--rank") rank = std::atoi(v.c_str());
    else if (k == "--bench") bench_on = std::atoi(v.c_str());
    else if (k == "--world") world = std::atoi(v.c_str());
    else if (k == "--port") port = std::atoi(v.c_str());
    else if (k == "--head-ip") setenv(PLUS_ENV("HEAD_IP"), v.c_str(), 1);
    else qlog::fail("test", "unknown option %s", k.c_str());
  }
  const char* hip = std::getenv(PLUS_ENV("HEAD_IP"));
  if (world < 2 || rank < 0 || rank >= world || !hip)
    qlog::fail("test", "need --world N --rank R and " PLUS_ENV("HEAD_IP") " (world > 2: " PLUS_ENV("LINKS") ")");
  CUDA_CHECK(cudaSetDevice(0));
  Topo topo;
  topo.world = world, topo.rank = rank, topo.head_ip = hip, topo.port = port;  // (links: Comm reads XX_LINKS)
  const size_t big = size_t(34) << 20;  // 34 MiB: above the staging (8 MiB, P079 32 MiB) — the call is split
  char *d0, *d1, *d2, *d3;
  CUDA_CHECK(cudaMalloc(&d0, (bench_on ? size_t(128) << 20 : big) + 4096));  // (--bench: [4096, 16384] bf16)
  CUDA_CHECK(cudaMalloc(&d1, size_t(8) << 20));
  CUDA_CHECK(cudaMalloc(&d2, size_t(bench_on ? 32 : 8) << 20));  // (--bench: 4 × [32, 65536] fp32)
  CUDA_CHECK(cudaMalloc(&d3, size_t(8) << 20));
  std::vector<uint64_t> all(2 * size_t(world));
  {
    Comm C(topo);
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    T t{rank, world, C, s};
    if (rank == 0)
      std::printf("[test] world %d · transport %s · %d rail(s)\n", world, C.transport() ? C.transport()->name() : "NCCL",
                  C.transport() ? C.transport()->rails() : 0);
    if (bench_on) bench(t, d0, d1, d2);
    else {
      ar_bf16(t, 1, "all-reduce bf16 64 B", 32, d0);
      ar_bf16(t, 2, "all-reduce bf16 48 KiB (verify 6 rows × 4096)", 24576, d0);
      ar_bf16(t, 3, "all-reduce bf16 34 MiB (split by the staging)", big / 2, d0);
      ar_f32(t, 4, 4099, d0);
      rs_bf16(t, 5, "reduce-scatter bf16 4096 a part", 4096, d0);
      rs_bf16(t, 6, "reduce-scatter bf16 1001 a part (unaligned)", 1001, d0);
      ag_rows(t, 7, "all-gather rows 6 × (1024 + 256 B)", {6, 1024, 256, 1024, 512, 6 * 1024, 0, 1024 * world,
                                                            1280 * world}, d1, d2, false);
      ag_rows(t, 8, "all-gather rows 5 × (100 + 36 B, unaligned)", {5, 100, 36, 104, 52, 1000, 4, 4 + 100 * world,
                                                                    136 * world + 12}, d1 + 4, d2, false);
      ag_rows(t, 9, "all-gather rows async (bg) 16 × (32768 + 128 B)", {16, 32768, 128, 32768, 128, 16 * 32768, 0,
                                                                       32768 * world, (32768 + 128) * world}, d1, d2, true);
      ag_flat(t, 10, "all-gather fp32 × 1 (both_ranks, 4 B)", 1, true, d1, d2);
      ag_flat(t, 11, "all-gather bf16 × 600000 (1.2 MB a rank)", 600000, false, d1, d2);
      for (int i = 0; i < 3; i++) C.barrier(s);
      t.cases++;
      if (rank == 0) std::printf("[test] rank 0 · %-52s returned\n", "barrier × 3");
      async_mix(t, 12, d0, d1, d2, d3);
      graph(t, 20, d0);
      split_dev(t);
    }
    // every rank's {hash, mismatches} through Comm itself
    const uint64_t rec[2] = {t.hash, uint64_t(t.bad)};
    CUDA_CHECK(cudaMemcpyAsync(d1, rec, 16, cudaMemcpyHostToDevice, s));
    const AgPiece p{d1, d2, 16, 16LL * world, 0, 16, 16};
    C.all_gather_rows(&p, 1, 1, s);
    CUDA_CHECK(cudaMemcpyAsync(all.data(), d2, 16 * size_t(world), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (rank == 0) std::printf("[test] %d cases a rank\n", t.cases);
    CUDA_CHECK(cudaStreamDestroy(s));
  }
  bool same = true;
  long long tot = 0;
  for (int k = 0; k < world; k++) same = same && all[2 * k] == all[0], tot += (long long)all[2 * k + 1];
  if (rank == 0) {
    if (!same || tot)
      qlog::fail("test", "%d ranks: %s, %lld bytes differ from the CPU reference", world,
                 same ? "results the same on every rank" : "results DIFFER between ranks", tot);
    qlog::ok("test", "Comm · %d ranks · every rank = CPU reference and = each other, bit for bit · hash %016llx", world,
             (unsigned long long)all[0]);
  }
  return (!same || tot) ? 1 : 0;
}
