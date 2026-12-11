// test_xchg.cu — the collectives GLM-5.3 TP4 added to Comm (core/comm.h): all_to_all (the head-keyed exchange) and
// all_reduce_add_norm (the all-reduce fused with the residual add and the RMSNorm) + add_rmsnorm (kernels/comm/ring.h)
// on `world` ranks, one per node, through Comm. Every result bit for bit against a CPU emulation of the rule in
// core/transport.h (sums: fp32 adds in rank order; the norm's fixed order; ActF32's e4m3 operand); the fused results'
// hash compared across the ranks; one batch-invariance case (a row alone = the same row inside 36 rows, through the two
// different kernels). Then µs a call at 1 row and 4 × 9 rows (graph replays), ms at a 4096-row chunk (eager).
// Built in the image from an engine export (its model/patches.def):
//   nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -Xcompiler -ffp-contract=off
//     -DPLUS_NS=<short> -DPLUS_ENVP=<ENV> -D<ENV>_PATCH=PLUS_PATCH -I engine/src engine/src/core/comm.cc
//     engine/src/kernels/comm/rdma_ar.cu engine/src/kernels/comm/ring.cu engine/src/model/patches.cc
//     engine/tests/test_xchg.cu -lnccl -libverbs -lcuda -o test_xchg
//   test_xchg --world N --rank R [--port P]   (XX_HEAD_IP, XX_LINKS: tools/tpn.sh / server/control.py pair set both)
//   … --r3 1: P714's two channels (unit.comm-r3) · --r3 2: P715 ring_nap before / after (unit.ring-nap) — below
// Every case runs in two passes, P709 ring_bulk on (the default: all_to_all as reduce-scatter posts, the fused call's
// bulk form from 224 KiB) and off (all-exchange posts) — both against the same emulation.
#include <cuda_fp8.h>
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
uint64_t key(uint64_t c, uint64_t r, uint64_t i) { return (c << 48) ^ (r << 40) ^ i; }
uint16_t gen_bf16(uint64_t k, int lo = -8, int span = 17) {  // ± 2^lo … 2^(lo + span − 1), random mantissa
  const uint64_t x = mix(k);
  const uint32_t e = uint32_t(127 + lo + int((x >> 1) % uint64_t(span)));
  return uint16_t(((x & 1) << 15) | (e << 7) | ((x >> 8) & 127));
}
uint32_t gen_f32(uint64_t k) {  // ± 2^-12 … 2^12
  const uint64_t x = mix(k);
  const uint32_t e = 127 + uint32_t((x >> 1) % 25) - 12;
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
float bfr(float f) { return bf_to_f(f_to_bf(f)); }
uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

struct T {
  int rank, world;
  Comm& C;
  cudaStream_t s;
  uint64_t hash = 0xcbf29ce484222325ull;
  long long bad = 0;
  int cases = 0;
  void check(const char* name, const void* got, const void* want, size_t bytes, bool hashed) {
    long long n = 0;
    size_t first = 0;
    const char* g = static_cast<const char*>(got);
    const char* w = static_cast<const char*>(want);
    for (size_t b = 0; b < bytes; b++)
      if (g[b] != w[b] && !n++) first = b;
    bad += n, cases++;
    if (hashed) hash = fnv(hash, got, bytes);
    if (n) std::printf("[test] rank %d · %-60s %lld bytes differ (first at byte %zu)\n", rank, name, n, first);
    else if (rank == 0) std::printf("[test] rank 0 · %-60s = CPU\n", name);
  }
  void sync() { CUDA_CHECK(cudaStreamSynchronize(s)); }
  void mode(bool p709) {  // every rank alike, between barriers
    C.barrier(s);
    patch::set(patch::ring_bulk, p709);
    C.barrier(s);
  }
};

// ---- all_to_all ------------------------------------------------------------------------------------------------------
// The attention partials' layout (comm/api.md): piece 0 PART [M][64 heads][512] bf16 → PX [4 origins][M][16][512], piece
// 1 LSE [M][64] fp32 → LX [4][M][16]; in place: one buffer [4][M][W] as both src and dst (rank r's own part already
// in its slot). Bytes of origin o for peer k, row m, stream offset b: a hash.
constexpr int kHo = 16 * 512 * 2, kHl = 16 * 4;  // a peer's bytes a row: 16 heads of latent, of lse
char a2a_byte(int c, int o, int k, int M, int m, int b) {
  return char(mix(key(uint64_t(c), uint64_t(o), (uint64_t(k) * uint64_t(M) + uint64_t(m)) * 16448u + uint64_t(b))) & 0xff);
}
void a2a_case(T& t, int c, const char* name, int M, bool inpl, char* dA, char* dB, std::vector<char>& h,
              std::vector<char>& w) {
  const int N = t.world, r = t.rank;
  const size_t rowA = size_t(N) * kHo, rowL = size_t(N) * kHl;  // src row bytes
  const size_t pxB = size_t(N) * M * kHo, lxB = size_t(N) * M * kHl;
  A2aPiece p[2];
  int np;
  size_t outB;
  if (!inpl) {  // src: PART at dA, LSE at dA + M·rowA; dst: PX at dB, LX at dB + pxB
    h.assign(size_t(M) * (rowA + rowL), 0);
    for (int m = 0; m < M; m++)
      for (int k = 0; k < N; k++) {
        for (int b = 0; b < kHo; b++) h[size_t(m) * rowA + size_t(k) * kHo + b] = a2a_byte(c, r, k, M, m, b);
        for (int b = 0; b < kHl; b++)
          h[size_t(M) * rowA + size_t(m) * rowL + size_t(k) * kHl + b] = a2a_byte(c, r, k, M, m, kHo + b);
      }
    CUDA_CHECK(cudaMemcpyAsync(dA, h.data(), h.size(), cudaMemcpyHostToDevice, t.s));
    CUDA_CHECK(cudaMemsetAsync(dB, 0x5a, pxB + lxB, t.s));
    p[0] = A2aPiece{dA, dB, (long long)rowA, kHo, kHo, (long long)M * kHo, kHo};
    p[1] = A2aPiece{dA + size_t(M) * rowA, dB + pxB, (long long)rowL, kHl, kHl, (long long)M * kHl, kHl};
    np = 2, outB = pxB + lxB;
    w.assign(outB, 0);
    for (int o = 0; o < N; o++)
      for (int m = 0; m < M; m++) {
        for (int b = 0; b < kHo; b++) w[(size_t(o) * M + m) * kHo + b] = a2a_byte(c, o, r, M, m, b);
        for (int b = 0; b < kHl; b++) w[pxB + (size_t(o) * M + m) * kHl + b] = a2a_byte(c, o, r, M, m, kHo + b);
      }
  } else {  // one piece of 16,448 B; buffer [4][M][16448]: slot k holds the rows for peer k, then rank k's rows for me
    const int W = kHo + kHl;
    h.assign(size_t(N) * M * W, 0);
    for (int k = 0; k < N; k++)
      for (int m = 0; m < M; m++)
        for (int b = 0; b < W; b++) h[(size_t(k) * M + m) * W + b] = a2a_byte(c, r, k, M, m, b);
    CUDA_CHECK(cudaMemcpyAsync(dA, h.data(), h.size(), cudaMemcpyHostToDevice, t.s));
    p[0] = A2aPiece{dA, dA, W, (long long)M * W, W, (long long)M * W, W};
    np = 1, outB = h.size();
    w.assign(outB, 0);
    for (int o = 0; o < N; o++)
      for (int m = 0; m < M; m++)
        for (int b = 0; b < W; b++) w[(size_t(o) * M + m) * W + b] = a2a_byte(c, o, r, M, m, b);
    dB = dA;
  }
  t.sync(), t.C.barrier(t.s);
  t.C.all_to_all(p, np, M, t.s);
  std::vector<char> got(outB);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), dB, outB, cudaMemcpyDeviceToHost, t.s));
  t.sync();
  t.check(name, got.data(), w.data(), outB, false);  // (each rank its own part: not in the cross-rank hash)
}

// ---- all_reduce_add_norm / add_rmsnorm ---------------------------------------------------------------------------------
constexpr int kH = 6144;
constexpr float kEps = 1e-5f;
struct NormOut {
  std::vector<uint16_t> h, y;
  std::vector<uint8_t> y8;
  std::vector<float> ys;
};
// the emulation of core/transport.h's rule: S given (fp32; bf16 sums already rounded) or null (h = res)
void ref_norm(int M, const float* S, const uint16_t* res, const uint16_t* w, bool q8, NormOut& o) {
  const int H = kH, T = H / 8, nw = T / 32;
  o.h.assign(size_t(M) * H, 0), o.y.assign(size_t(M) * H, 0);
  o.y8.assign(q8 ? size_t(M) * H : 0, 0), o.ys.assign(q8 ? size_t(M) * (H / 128) : 0, 0.f);
  std::vector<float> h(H), ts(T);
  for (int m = 0; m < M; m++) {
    for (int c = 0; c < H; c++) {
      const float rv = bf_to_f(res[size_t(m) * H + c]);
      h[c] = S ? bfr(rv + S[size_t(m) * H + c]) : rv;
      o.h[size_t(m) * H + c] = S ? f_to_bf(h[c]) : res[size_t(m) * H + c];
    }
    for (int t = 0; t < T; t++) {
      float a = 0.f;
      for (int j = 0; j < 8; j++) {
        const float sq = h[8 * t + j] * h[8 * t + j];
        a = a + sq;
      }
      ts[t] = a;
    }
    float tot = 0.f;
    for (int wp = 0; wp < nw; wp++) {
      float v[32];
      for (int l = 0; l < 32; l++) v[l] = ts[32 * wp + l];
      for (int x = 16; x > 0; x >>= 1) {
        float n[32];
        for (int l = 0; l < 32; l++) n[l] = v[l] + v[l ^ x];
        std::memcpy(v, n, sizeof v);
      }
      tot = wp ? tot + v[0] : v[0];
    }
    const float var = tot / float(H), d = var + kEps, sq = std::sqrt(d), rstd = 1.0f / sq;
    float y[kH];
    for (int c = 0; c < H; c++) {
      const float a = bfr(h[c] * rstd), b = a * bf_to_f(w[c]);
      y[c] = bfr(b);
      o.y[size_t(m) * H + c] = f_to_bf(y[c]);
    }
    if (q8)
      for (int g = 0; g < H / 128; g++) {
        float am = 1e-10f;
        for (int c = 0; c < 128; c++) am = std::fmax(am, std::fabs(y[128 * g + c]));
        const float sc = std::fmax(am, 1e-10f) / 448.f;
        o.ys[size_t(m) * (H / 128) + g] = sc;
        for (int c = 0; c < 128; c++) {
          const float q = std::fmin(std::fmax(y[128 * g + c] / sc, -448.f), 448.f);
          o.y8[size_t(m) * H + 128 * g + c] = uint8_t(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
        }
      }
  }
}

// a row's data by its id (the batch-invariance case reuses one id): partial of rank k, residual, the norm's weight
uint32_t part_f32(uint64_t rid, int k, int c) { return gen_f32(key(7, uint64_t(k), rid * kH + uint64_t(c))); }
uint16_t part_bf16(uint64_t rid, int k, int c) { return gen_bf16(key(8, uint64_t(k), rid * kH + uint64_t(c))); }
uint16_t res_of(uint64_t rid, int c) {
  if (c % 997 == 5) return 0x8000;  // (−0 here and there: h = res must keep it in add_rmsnorm without a sum)
  return gen_bf16(key(9, 0, rid * kH + uint64_t(c)), -2, 10);
}
std::vector<uint16_t> g_w;  // [kH]

struct Bufs {  // device
  char *part, *res, *res_out, *y, *y8, *ys, *aux;
};
// one fused / plain case: M rows with ids rid(m); f32 or bf16 partials; mode 0 copy-in, 1 posted, 2 add_rmsnorm with a
// sum (the CPU's), 3 add_rmsnorm without; inplace: res_out = res; q8: y8 / ys. Outputs to NormOut (for the
// batch-invariance compare).
__global__ void k_produce(PostDst d, const char* src, size_t bytes) {  // a stand-in producer: its rows → the send buffer
  char* dst = d.at();
  for (size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 16; i < bytes; i += size_t(gridDim.x) * blockDim.x * 16)
    *reinterpret_cast<uint4*>(dst + i) = *reinterpret_cast<const uint4*>(src + i);
}
void norm_case(T& t, const char* name, int M, const std::vector<uint64_t>& rid, bool f32, int mode, bool inplace,
               bool q8, bool has_out, const Bufs& B, NormOut& got_o) {
  const int H = kH, N = t.world, r = t.rank;
  const size_t E = f32 ? 4 : 2, n = size_t(M) * H;
  std::vector<float> S(n);
  std::vector<uint16_t> res(n);
  std::vector<char> part(n * E);
  for (int m = 0; m < M; m++)
    for (int c = 0; c < H; c++) {
      const size_t i = size_t(m) * H + c;
      res[i] = res_of(rid[m], c);
      float a = 0.f;
      for (int k = 0; k < N; k++) {
        const float v = f32 ? f_of(part_f32(rid[m], k, c)) : bf_to_f(part_bf16(rid[m], k, c));
        a = k ? a + v : v;
      }
      S[i] = f32 ? a : bfr(a);
      if (mode == 2) {  // add_rmsnorm takes S itself
        if (f32) std::memcpy(&part[4 * i], &S[i], 4);
        else {
          const uint16_t b = f_to_bf(S[i]);
          std::memcpy(&part[2 * i], &b, 2);
        }
      } else if (f32) {
        const uint32_t v = part_f32(rid[m], r, c);
        std::memcpy(&part[4 * i], &v, 4);
      } else {
        const uint16_t v = part_bf16(rid[m], r, c);
        std::memcpy(&part[2 * i], &v, 2);
      }
    }
  NormOut want;
  ref_norm(M, mode == 3 ? nullptr : S.data(), res.data(), g_w.data(), q8, want);
  // device: rows padded to ld = H + 128 elements (bf16 / fp32), y8 ld H + 256 bytes, ys ld H / 128 + 4 floats
  const long long ld = H + 128, ld8 = H + 256, lds = H / 128 + 4;
  CUDA_CHECK(cudaMemcpy2DAsync(B.part, ld * E, part.data(), H * E, H * E, M, cudaMemcpyHostToDevice, t.s));
  CUDA_CHECK(cudaMemcpy2DAsync(B.res, ld * 2, res.data(), H * 2, H * 2, M, cudaMemcpyHostToDevice, t.s));
  CUDA_CHECK(cudaMemsetAsync(B.res_out, 0x77, size_t(M) * ld * 2, t.s));
  CUDA_CHECK(cudaMemsetAsync(B.y, 0x77, size_t(M) * ld * 2, t.s));
  CUDA_CHECK(cudaMemsetAsync(B.y8, 0x77, size_t(M) * ld8, t.s));
  CUDA_CHECK(cudaMemsetAsync(B.ys, 0x77, size_t(M) * lds * 4, t.s));
  ArNorm a;
  a.part = mode == 1 || mode == 3 ? nullptr : B.part, a.ld_part = ld, a.f32 = f32;
  a.res = reinterpret_cast<bf16*>(B.res), a.ld_res = ld;
  a.res_out = !has_out ? nullptr : inplace ? reinterpret_cast<bf16*>(B.res) : reinterpret_cast<bf16*>(B.res_out);
  a.ld_res_out = ld;
  a.w = reinterpret_cast<bf16*>(B.aux), a.eps = kEps;
  a.y = reinterpret_cast<bf16*>(B.y), a.ld_y = ld;
  if (q8) a.y8 = reinterpret_cast<uint8_t*>(B.y8), a.ld_y8 = ld8, a.ys = reinterpret_cast<float*>(B.ys), a.ld_ys = lds;
  a.H = H, a.M = M;
  t.sync(), t.C.barrier(t.s);
  if (mode == 1) {  // posted: the producer writes this rank's rows (packed) at post_dst, then the call
    PostDst d;
    if (!t.C.post_dst(&d)) qlog::fail("test", "no posted partials on this transport");
    CUDA_CHECK(cudaMemcpy2DAsync(B.aux + 65536, H * E, B.part, ld * E, H * E, M, cudaMemcpyDeviceToDevice, t.s));
    t.C.barrier(t.s);  // (its own call: the producer comes after it)
    k_produce<<<16, 256, 0, t.s>>>(d, B.aux + 65536, n * E);
    CUDA_CHECK(cudaGetLastError());
    t.C.all_reduce_add_norm(a, t.s);
  } else if (mode == 0) {
    t.C.all_reduce_add_norm(a, t.s);
  } else {
    add_rmsnorm(a, t.s);
  }
  got_o.h.assign(n, 0), got_o.y.assign(n, 0);
  got_o.y8.assign(q8 ? n : 0, 0), got_o.ys.assign(q8 ? size_t(M) * (H / 128) : 0, 0.f);
  const char* hsrc = inplace ? B.res : B.res_out;
  if (has_out) CUDA_CHECK(cudaMemcpy2DAsync(got_o.h.data(), H * 2, hsrc, ld * 2, H * 2, M, cudaMemcpyDeviceToHost, t.s));
  CUDA_CHECK(cudaMemcpy2DAsync(got_o.y.data(), H * 2, B.y, ld * 2, H * 2, M, cudaMemcpyDeviceToHost, t.s));
  if (q8) {
    CUDA_CHECK(cudaMemcpy2DAsync(got_o.y8.data(), H, B.y8, ld8, H, M, cudaMemcpyDeviceToHost, t.s));
    CUDA_CHECK(cudaMemcpy2DAsync(got_o.ys.data(), (H / 128) * 4, B.ys, lds * 4, (H / 128) * 4, M,
                                 cudaMemcpyDeviceToHost, t.s));
  }
  t.sync();
  char nm[160];
  if (has_out) {
    std::snprintf(nm, sizeof nm, "%s · h", name);
    t.check(nm, got_o.h.data(), want.h.data(), 2 * n, true);
  } else {  // res_out null: never written
    std::vector<uint16_t> g(n), w0(n, 0x7777);
    CUDA_CHECK(cudaMemcpy2DAsync(g.data(), H * 2, B.res_out, ld * 2, H * 2, M, cudaMemcpyDeviceToHost, t.s));
    t.sync();
    std::snprintf(nm, sizeof nm, "%s · res_out untouched", name);
    t.check(nm, g.data(), w0.data(), 2 * n, true);
  }
  std::snprintf(nm, sizeof nm, "%s · y", name);
  t.check(nm, got_o.y.data(), want.y.data(), 2 * n, true);
  if (q8) {
    std::snprintf(nm, sizeof nm, "%s · y8 + ys (ActF32)", name);
    std::vector<char> g(n + got_o.ys.size() * 4), w(g.size());
    std::memcpy(g.data(), got_o.y8.data(), n), std::memcpy(g.data() + n, got_o.ys.data(), got_o.ys.size() * 4);
    std::memcpy(w.data(), want.y8.data(), n), std::memcpy(w.data() + n, want.ys.data(), want.ys.size() * 4);
    t.check(nm, g.data(), w.data(), g.size(), true);
  }
}

// ---- timing ----------------------------------------------------------------------------------------------------------
template <class F>
double graph_us(cudaStream_t s, F f, int K = 16, int R = 32) {  // K calls captured in one graph, R replays
  cudaGraph_t g;
  cudaGraphExec_t ge;
  cudaEvent_t a, b;
  for (int i = 0; i < 2; i++) f();  // (warm: the first call of a size may allocate)
  CUDA_CHECK(cudaStreamSynchronize(s));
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
template <class F>
double eager_ms(cudaStream_t s, F f, int R = 5) {  // one warm call, then R between events
  f();
  CUDA_CHECK(cudaStreamSynchronize(s));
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
// the per-call model of placement.md §4 (13 µs + bytes a rank sends ÷ 6 GB/s)
double model_us(double bytes) { return 13.0 + bytes / 6e3; }

void bench(T& t, const Bufs& B, char* dA, char* dB) {
  const int H = kH, N = t.world;
  auto say = [&](const char* what, double v, bool ms, double sent) {
    if (t.rank) return;
    if (ms) std::printf("[time] %-58s %9.3f ms\n", what, v);
    else std::printf("[time] %-58s %9.1f µs   (placement §4 model %5.1f µs)\n", what, v, model_us(sent));
  };
  CUDA_CHECK(cudaMemsetAsync(dA, 0, size_t(256) << 20, t.s));
  CUDA_CHECK(cudaMemsetAsync(B.part, 0, size_t(64) << 20, t.s));
  t.sync();
  char nm[128];
  // all_to_all: the attention partial exchange
  for (int M : {1, 36, 4096}) {
    const size_t rowA = size_t(N) * kHo, rowL = size_t(N) * kHl, pxB = size_t(N) * M * kHo;
    A2aPiece p[2] = {{dA, dB, (long long)rowA, kHo, kHo, (long long)M * kHo, kHo},
                     {dA + size_t(M) * rowA, dB + pxB, (long long)rowL, kHl, kHl, (long long)M * kHl, kHl}};
    auto f = [&] { t.C.all_to_all(p, 2, M, t.s); };
    std::snprintf(nm, sizeof nm, "all_to_all %d row%s (16,448 B a peer a row)", M, M > 1 ? "s" : "");
    const double sent = double(N - 1) * M * 16448;
    if (M > 128) say(nm, eager_ms(t.s, f), true, sent);
    else say(nm, graph_us(t.s, f), false, sent);
  }
  // all_reduce_add_norm (fused) vs all_reduce_* + add_rmsnorm, at 1 and 36 rows; fp32 and bf16 partials; posted fp32
  const long long ld = H + 128;
  for (int M : {1, 36})
    for (int f32 = 1; f32 >= 0; f32--) {
      ArNorm a;
      a.part = B.part, a.ld_part = ld, a.f32 = f32;
      a.res = reinterpret_cast<bf16*>(B.res), a.ld_res = ld, a.res_out = reinterpret_cast<bf16*>(B.res_out);
      a.ld_res_out = ld, a.w = reinterpret_cast<bf16*>(B.aux), a.eps = kEps, a.y = reinterpret_cast<bf16*>(B.y);
      a.ld_y = ld, a.H = H, a.M = M;
      const double sent = 1.5 * double(M) * H * (f32 ? 4 : 2);  // (the all-exchange: 1.5 n a link; bulk 0.875 n)
      std::snprintf(nm, sizeof nm, "all_reduce_add_norm %s %d row%s (fused)", f32 ? "fp32" : "bf16", M, M > 1 ? "s" : "");
      say(nm, graph_us(t.s, [&] { t.C.all_reduce_add_norm(a, t.s); }), false, sent);
      std::snprintf(nm, sizeof nm, "all_reduce_%s + add_rmsnorm %d row%s (plain)", f32 ? "f32" : "bf16", M,
                    M > 1 ? "s" : "");
      ArNorm b = a;
      b.part = B.aux + 65536, b.ld_part = H;
      say(nm, graph_us(t.s, [&] {
            if (f32) t.C.all_reduce_f32(reinterpret_cast<float*>(B.aux + 65536), size_t(M) * H, t.s);
            else t.C.all_reduce_bf16(reinterpret_cast<bf16*>(B.aux + 65536), size_t(M) * H, t.s);
            add_rmsnorm(b, t.s);
          }), false, sent);
      if (f32 && M == 1) {
        PostDst d;
        t.C.post_dst(&d);
        ArNorm c = a;
        c.part = nullptr;
        say("all_reduce_add_norm fp32 1 row posted (+ the producer kernel)", graph_us(t.s, [&] {
              k_produce<<<16, 256, 0, t.s>>>(d, B.part, size_t(H) * 4);
              t.C.all_reduce_add_norm(c, t.s);
            }), false, sent);
        ArNorm e = a;
        e.part = B.aux + 65536, e.ld_part = H;
        say("  (the same producer kernel into a buffer + the fused call)", graph_us(t.s, [&] {
              k_produce<<<16, 256, 0, t.s>>>(PostDst{B.aux + 65536, 0, 0, 1, reinterpret_cast<unsigned long long*>(B.aux)},
                                             B.part, size_t(H) * 4);
              t.C.all_reduce_add_norm(e, t.s);
            }), false, sent);
      }
    }
  // a 4096-row prefill chunk at SP (4 lanes' shape as one): the bf16 partial's reduce-scatter, add_rmsnorm on this rank's
  // 1024 rows with the FP8 operand, the gather of the operand (6,144 + 192 B a row) vs the bf16 rows (12,288 B)
  {
    const int M = 4096, Mr = M / N;
    bf16* x = reinterpret_cast<bf16*>(dA);  // [4096][6144] bf16 partial (48 MiB)
    say("prefill 4096: reduce_scatter_bf16 [4096, 6144]", eager_ms(t.s, [&] {
          t.C.reduce_scatter_bf16(x, size_t(Mr) * H, t.s);
        }), true, 0);
    ArNorm a;
    a.part = x + size_t(t.rank) * Mr * H, a.ld_part = H, a.f32 = false;
    a.res = reinterpret_cast<bf16*>(dB), a.ld_res = H, a.res_out = reinterpret_cast<bf16*>(dB), a.ld_res_out = H;
    a.w = reinterpret_cast<bf16*>(B.aux), a.eps = kEps, a.y = reinterpret_cast<bf16*>(dB + (size_t(16) << 20));
    a.ld_y = H, a.y8 = reinterpret_cast<uint8_t*>(dB + (size_t(32) << 20)), a.ld_y8 = H;
    a.ys = reinterpret_cast<float*>(dB + (size_t(40) << 20)), a.ld_ys = H / 128, a.H = H, a.M = Mr;
    say("prefill 4096: add_rmsnorm on the own 1024 rows (+ y8 / ys)", eager_ms(t.s, [&] { add_rmsnorm(a, t.s); }), true,
        0);
    char* g = dB + (size_t(64) << 20);  // gathered rows: rank k's row m at row k·Mr + m (the SP order)
    const AgPiece q8[2] = {{a.y8, g, H, H, 0, (long long)Mr * H, H},
                           {a.ys, g + size_t(M) * H, H / 32, H / 32, 0, (long long)Mr * (H / 32), H / 32}};
    say("prefill 4096: all_gather_rows y8 + ys (6,336 B a row)", eager_ms(t.s, [&] {
          t.C.all_gather_rows(q8, 2, Mr, t.s);
        }), true, 0);
    const AgPiece qb{a.y, g, 2 * H, 2 * H, 0, (long long)Mr * 2 * H, 2 * H};
    say("prefill 4096: all_gather_rows bf16 y (12,288 B a row)", eager_ms(t.s, [&] {
          t.C.all_gather_rows(&qb, 1, Mr, t.s);
        }), true, 0);
  }
}

// ---- --r3 1: P714 (unit.comm-r3) — Comm with two channels: every call as one ring (route 1, today's path) and with the
// gathers on the second ring (route 2), in one run: the prefill shapes R = a lane's reduce-scatter (3.15 MB shard: 256
// rows × 6144 bf16 a part), G3 = a lane's SP gather (256 rows × 12,288 B a rank, 3.15 MB), G1 = the x-projection gather
// (1024 rows × 1,280 B a rank, 1.31 MB); bits against the host (sum / copies) alone and two at once, then wire ms (issue →
// the join done, async as the lanes issue them) alone and two at once, and the RDMA functions' sent bytes a route
namespace r3 {
constexpr int kRowsR = 256, kH = 6144, kRowsG3 = 256, kW3 = 12288, kRowsG1 = 1024, kW1 = 1280;
std::vector<std::string> devs() {  // this node's RDMA functions (sysfs)
  std::vector<std::string> v;
  if (FILE* p = popen("ls /sys/class/infiniband 2>/dev/null", "r")) {
    char b[128];
    while (fgets(b, sizeof b, p)) {
      std::string s(b);
      while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
      if (!s.empty()) v.push_back(s);
    }
    pclose(p);
  }
  return v;
}
long long xmit(const std::string& d) {  // port_xmit_data (4-byte units) → bytes, −1: unreadable
  const std::string f = "/sys/class/infiniband/" + d + "/ports/1/counters/port_xmit_data";
  long long v = -1;
  if (FILE* p = std::fopen(f.c_str(), "r")) {
    if (std::fscanf(p, "%lld", &v) != 1) v = -1;
    std::fclose(p);
  }
  return v < 0 ? -1 : 4 * v;
}
struct B {
  char *rs, *g3s, *g3d, *g1s, *g1d;
};
// fill this rank's inputs (case key c), clear the outputs
void fill(T& t, const B& b, int c) {
  const size_t nR = size_t(t.world) * kRowsR * kH;
  std::vector<uint16_t> r(nR);
  for (size_t i = 0; i < nR; i++) r[i] = gen_bf16(key(uint64_t(c), uint64_t(t.rank), i));
  CUDA_CHECK(cudaMemcpyAsync(b.rs, r.data(), 2 * nR, cudaMemcpyHostToDevice, t.s));
  std::vector<char> g(size_t(kRowsG3) * kW3);
  for (size_t i = 0; i < g.size(); i++) g[i] = char(mix(key(uint64_t(c) + 1, uint64_t(t.rank), i)) & 0xff);
  CUDA_CHECK(cudaMemcpyAsync(b.g3s, g.data(), g.size(), cudaMemcpyHostToDevice, t.s));
  std::vector<char> h(size_t(kRowsG1) * kW1);
  for (size_t i = 0; i < h.size(); i++) h[i] = char(mix(key(uint64_t(c) + 2, uint64_t(t.rank), i)) & 0xff);
  CUDA_CHECK(cudaMemcpyAsync(b.g1s, h.data(), h.size(), cudaMemcpyHostToDevice, t.s));
  CUDA_CHECK(cudaMemsetAsync(b.g3d, 0x5a, size_t(t.world) * kRowsG3 * kW3, t.s));
  CUDA_CHECK(cudaMemsetAsync(b.g1d, 0x5a, size_t(kRowsG1) * t.world * kW1, t.s));
  t.sync();
}
AgPiece p3(const T& t, const B& b) {  // rank r's rows at rows r·256 … (the SP order)
  return AgPiece{b.g3s, b.g3d, kW3, kW3, 0, (long long)kRowsG3 * kW3, kW3};
}
AgPiece p1(const T& t, const B& b) {  // [1024][4 × 1280]: rank r's piece at r · 1280
  return AgPiece{b.g1s, b.g1d, kW1, (long long)t.world * kW1, 0, kW1, kW1};
}
// what = bit 0 R, bit 1 G3, bit 2 G1 — issued async in that order, joined gathers first
int issue_all(T& t, const B& b, int what, int tk[3]) {
  int n = 0;
  if (what & 1) tk[n++] = t.C.reduce_scatter_bf16_async(reinterpret_cast<bf16*>(b.rs), size_t(kRowsR) * kH, t.s);
  if (what & 2) {
    const AgPiece q = p3(t, b);
    tk[n++] = t.C.all_gather_rows_async(&q, 1, kRowsG3, t.s);
  }
  if (what & 4) {
    const AgPiece q = p1(t, b);
    tk[n++] = t.C.all_gather_rows_async(&q, 1, kRowsG1, t.s);
  }
  return n;
}
void check(T& t, const B& b, int c, int what, const char* name) {
  char nm[160];
  if (what & 1) {
    const size_t n = size_t(kRowsR) * kH, i0 = size_t(t.rank) * n;
    std::vector<uint16_t> got(n), want(n);
    for (size_t i = 0; i < n; i++) {
      float a = bf_to_f(gen_bf16(key(uint64_t(c), 0, i0 + i)));
      for (int k = 1; k < t.world; k++) a += bf_to_f(gen_bf16(key(uint64_t(c), uint64_t(k), i0 + i)));
      want[i] = f_to_bf(a);
    }
    CUDA_CHECK(cudaMemcpyAsync(got.data(), b.rs + 2 * i0, 2 * n, cudaMemcpyDeviceToHost, t.s));
    t.sync();
    std::snprintf(nm, sizeof nm, "%s · R (this rank's part = the rank-order sum)", name);
    t.check(nm, got.data(), want.data(), 2 * n, false);
  }
  if (what & 2) {
    std::vector<char> got(size_t(t.world) * kRowsG3 * kW3), want(got.size());
    for (int k = 0; k < t.world; k++)
      for (size_t i = 0; i < size_t(kRowsG3) * kW3; i++)
        want[size_t(k) * kRowsG3 * kW3 + i] = char(mix(key(uint64_t(c) + 1, uint64_t(k), i)) & 0xff);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), b.g3d, got.size(), cudaMemcpyDeviceToHost, t.s));
    t.sync();
    std::snprintf(nm, sizeof nm, "%s · G3 (every rank's rows)", name);
    t.check(nm, got.data(), want.data(), got.size(), true);
  }
  if (what & 4) {
    std::vector<char> got(size_t(kRowsG1) * t.world * kW1), want(got.size());
    for (int m = 0; m < kRowsG1; m++)
      for (int k = 0; k < t.world; k++)
        for (int x = 0; x < kW1; x++)
          want[(size_t(m) * t.world + k) * kW1 + x] =
              char(mix(key(uint64_t(c) + 2, uint64_t(k), size_t(m) * kW1 + x)) & 0xff);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), b.g1d, got.size(), cudaMemcpyDeviceToHost, t.s));
    t.sync();
    std::snprintf(nm, sizeof nm, "%s · G1 (every rank's pieces)", name);
    t.check(nm, got.data(), want.data(), got.size(), true);
  }
}
// median ms of reps: issue → every join done (and → the last gather's join done: g_ms)
void timed(T& t, const B& b, int what, double& all_ms, double& g_ms) {
  constexpr int kReps = 15;
  std::vector<float> a, g;
  cudaEvent_t e0, eg, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&eg));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (int r = 0; r < kReps + 1; r++) {  // (rep 0: warm)
    t.C.barrier(t.s);
    int tk[3];
    CUDA_CHECK(cudaEventRecord(e0, t.s));
    const int n = issue_all(t, b, what, tk);
    for (int j = n - 1; j >= 1; j--) t.C.join(tk[j], t.s);  // (the gathers first)
    CUDA_CHECK(cudaEventRecord(eg, t.s));
    t.C.join(tk[0], t.s);
    CUDA_CHECK(cudaEventRecord(e1, t.s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float x = 0, y = 0;
    CUDA_CHECK(cudaEventElapsedTime(&x, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&y, e0, eg));
    if (r) a.push_back(x), g.push_back(y);
  }
  std::sort(a.begin(), a.end()), std::sort(g.begin(), g.end());
  all_ms = a[a.size() / 2], g_ms = g[g.size() / 2];
  cudaEventDestroy(e0), cudaEventDestroy(eg), cudaEventDestroy(e1);
}
void run(T& t) {
  B b;
  CUDA_CHECK(cudaMalloc(&b.rs, size_t(t.world) * kRowsR * kH * 2));
  CUDA_CHECK(cudaMalloc(&b.g3s, size_t(kRowsG3) * kW3));
  CUDA_CHECK(cudaMalloc(&b.g3d, size_t(t.world) * kRowsG3 * kW3));
  CUDA_CHECK(cudaMalloc(&b.g1s, size_t(kRowsG1) * kW1));
  CUDA_CHECK(cudaMalloc(&b.g1d, size_t(kRowsG1) * t.world * kW1));
  if (t.rank == 0)
    std::printf("[r3] Comm channels %d · P709 %s · P075 %s\n", t.C.channels(), patch::on(patch::ring_bulk) ? "on" : "off",
                patch::on(patch::ar_lanes) ? "on" : "off");
  const char* rn[3] = {"", "route 1 (one ring: today's path)", "route 2 (P714: gathers on channel 1)"};
  struct P {
    int what;
    const char* name;
  };
  const P ps[] = {{1, "R 3.15 MB"}, {2, "G 3.15 MB"}, {4, "G 1.31 MB"}, {3, "R ‖ G 3.15 MB"}, {5, "R ‖ G 1.31 MB"}};
  const auto dv = devs();
  for (int route : {1, 2}) {
    t.C.barrier(t.s);
    t.C.route(route);
    t.C.barrier(t.s);
    int c = 3000 + 100 * route;
    char nm[160];
    for (const P& p : ps) {  // bits, each pattern once
      fill(t, b, c);
      t.C.barrier(t.s);
      int tk[3];
      const int n = issue_all(t, b, p.what, tk);
      for (int j = n - 1; j >= 0; j--) t.C.join(tk[j], t.s);
      t.sync();
      std::snprintf(nm, sizeof nm, "%s · %s", route == 1 ? "route 1" : "route 2", p.name);
      check(t, b, c, p.what, nm);
      c += 10;
    }
    for (const P& p : ps) {  // ms (and, around the R ‖ G 3.15 MB pairs, the functions' sent bytes)
      std::vector<long long> x0;
      for (const auto& d : dv) x0.push_back(xmit(d));
      double am, gm;
      timed(t, b, p.what, am, gm);
      std::string bytes;
      if (p.what == 3) {
        for (size_t i = 0; i < dv.size(); i++) {
          const long long x1 = xmit(dv[i]);
          char q[96];
          std::snprintf(q, sizeof q, " %s %.1f MB", dv[i].c_str(), x0[i] < 0 || x1 < 0 ? -1.0 : (x1 - x0[i]) / 1e6);
          bytes += q;
        }
      }
      if (t.rank == 0) {
        if (p.what == 1 || p.what == 2 || p.what == 4)
          std::printf("[r3] %-38s %-16s %7.3f ms\n", rn[route], p.name, am);
        else
          std::printf("[r3] %-38s %-16s %7.3f ms both · the gather done at %7.3f ms%s%s\n", rn[route], p.name, am, gm,
                      bytes.empty() ? "" : " · sent (16 reps):", bytes.c_str());
      }
    }
  }
  t.C.barrier(t.s);
  t.C.route(2);
  t.C.barrier(t.s);
  for (char* p : {b.rs, b.g3s, b.g3d, b.g1s, b.g1d}) cudaFree(p);
}
// --r3 2: P715 ring_nap (unit.ring-nap; kernels/comm/ring.h) — the engine's routes (two channels, the gathers on the
// second ring) and the two prefill shapes R (a lane's reduce-scatter: 3.15 MB shard, two pieces a call) and G3 (a
// lane's SP gather, 3.15 MB), each in the one-kernel form (before) and in the three-kernel form (ring_nap from 1 MiB):
// bits against the host (the rank-order sum, every rank's bytes), then wire ms (issue → the join done, median of 15)
void run_nap(T& t) {
  B b;
  CUDA_CHECK(cudaMalloc(&b.rs, size_t(t.world) * kRowsR * kH * 2));
  CUDA_CHECK(cudaMalloc(&b.g3s, size_t(kRowsG3) * kW3));
  CUDA_CHECK(cudaMalloc(&b.g3d, size_t(t.world) * kRowsG3 * kW3));
  CUDA_CHECK(cudaMalloc(&b.g1s, size_t(kRowsG1) * kW1));
  CUDA_CHECK(cudaMalloc(&b.g1d, size_t(kRowsG1) * t.world * kW1));
  if (t.rank == 0)
    std::printf("[r3] Comm channels %d · P709 %s · P075 %s · P715 ring_nap: before / after from 1 MiB a post\n",
                t.C.channels(), patch::on(patch::ring_bulk) ? "on" : "off", patch::on(patch::ar_lanes) ? "on" : "off");
  struct P {
    int what;
    const char* name;
  };
  const P ps[] = {{1, "R 3.15 MB"}, {2, "G 3.15 MB"}};
  double ms[2][2] = {};
  t.C.barrier(t.s);
  t.C.route(2);
  for (int form = 0; form < 2; form++) {
    t.C.barrier(t.s);
    ring_nap(form ? (1 << 20) : 0);  // (every rank alike, nothing in flight: between barriers)
    t.C.barrier(t.s);
    int c = 5000 + 100 * form;
    char nm[160];
    for (const P& p : ps) {  // bits
      fill(t, b, c);
      t.C.barrier(t.s);
      int tk[3];
      const int n = issue_all(t, b, p.what, tk);
      for (int j = n - 1; j >= 0; j--) t.C.join(tk[j], t.s);
      t.sync();
      std::snprintf(nm, sizeof nm, "%s · %s", form ? "P715 copy · nap · sum" : "one kernel", p.name);
      check(t, b, c, p.what, nm);
      c += 10;
    }
    for (int i = 0; i < 2; i++) {  // ms
      double gm;
      timed(t, b, ps[i].what, ms[form][i], gm);
    }
  }
  if (t.rank == 0)
    for (int i = 0; i < 2; i++)
      std::printf("[r3] %-10s one kernel %7.3f ms → copy · nap · sum (P715) %7.3f ms\n", ps[i].name, ms[0][i], ms[1][i]);
  t.C.barrier(t.s);
  ring_nap(0);
  t.C.barrier(t.s);
  for (char* p : {b.rs, b.g3s, b.g3d, b.g1s, b.g1d}) cudaFree(p);
}
}  // namespace r3

}  // namespace

int main(int argc, char** argv) {
  int rank = -1, world = 0, port = 29612, r3on = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--rank") rank = std::atoi(v.c_str());
    else if (k == "--world") world = std::atoi(v.c_str());
    else if (k == "--port") port = std::atoi(v.c_str());
    else if (k == "--r3") r3on = std::atoi(v.c_str());
    else qlog::fail("test", "unknown option %s", k.c_str());
  }
  const char* hip = std::getenv(PLUS_ENV("HEAD_IP"));
  if (world < 3 || rank < 0 || rank >= world || !hip)
    qlog::fail("test", "need --world N (≥ 3) --rank R and " PLUS_ENV("HEAD_IP") ", " PLUS_ENV("LINKS"));
  CUDA_CHECK(cudaSetDevice(0));
  Topo topo;
  topo.world = world, topo.rank = rank, topo.head_ip = hip, topo.port = port;  // (links: Comm reads XX_LINKS)
  char *dA, *dB;
  CUDA_CHECK(cudaMalloc(&dA, (size_t(272) << 20)));  // all_to_all src (4096 rows: 256 MiB + lse)
  CUDA_CHECK(cudaMalloc(&dB, (size_t(272) << 20)));  // its dst
  Bufs B;
  const size_t nb = size_t(40) * (kH + 128) * 4 + 4096;  // 40 rows (37 used) at the padded ld
  for (char** p : {&B.res, &B.res_out, &B.y, &B.y8, &B.ys}) CUDA_CHECK(cudaMalloc(p, nb));
  CUDA_CHECK(cudaMalloc(&B.part, size_t(64) << 20));
  CUDA_CHECK(cudaMalloc(&B.aux, size_t(8) << 20));  // [0, 12 KiB): the norm's weight; from 64 KiB: a producer's rows
  g_w.resize(kH);
  for (int c = 0; c < kH; c++) g_w[c] = gen_bf16(key(10, 0, c), -3, 5);
  CUDA_CHECK(cudaMemcpy(B.aux, g_w.data(), 2 * kH, cudaMemcpyHostToDevice));
  std::vector<uint64_t> all(2 * size_t(world));
  {
    Comm C(topo, size_t(8) << 20, r3on ? 2 : 1);  // 16 MiB staging a call (the engine's); --r3: P714's two channels
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    T t{rank, world, C, s};
    if (r3on == 2) r3::run_nap(t);
    else if (r3on) r3::run(t);
    if (rank == 0 && !r3on)
      std::printf("[test] world %d · transport %s · %d rail(s) · P709 ring_bulk %s by default\n", world,
                  C.transport() ? C.transport()->name() : "?", C.transport() ? C.transport()->rails() : 0,
                  patch::on(patch::ring_bulk) ? "on" : "off");
    const bool p709 = patch::on(patch::ring_bulk);
    std::vector<char> h, w;
    NormOut o1, o36, tmp;
    std::vector<uint64_t> r1{1000}, r9, r36, r37, r5;
    for (int m = 0; m < 9; m++) r9.push_back(2000 + m);
    for (int m = 0; m < 36; m++) r36.push_back(m == 17 ? 1000 : 3000 + m);  // (row 17 = the 1-row case's row)
    for (int m = 0; m < 37; m++) r37.push_back(4000 + m);
    for (int m = 0; m < 5; m++) r5.push_back(5000 + m);
    for (int pass = 0; pass < (r3on ? 0 : 2); pass++) {
      const bool on = pass == 0 ? p709 : !p709;
      t.mode(on);
      if (rank == 0) std::printf("[test] pass %d · P709 ring_bulk %s\n", pass, on ? "on" : "off");
      int c = 100 * (pass + 1);
      a2a_case(t, c++, "all_to_all 1 row (2 pieces: 16 KiB + 64 B a peer)", 1, false, dA, dB, h, w);
      a2a_case(t, c++, "all_to_all 36 rows (4 × 9)", 36, false, dA, dB, h, w);
      a2a_case(t, c++, "all_to_all 4096 rows (pipelined pieces)", 4096, false, dA, dB, h, w);
      a2a_case(t, c++, "all_to_all 600 rows in place (pipelined)", 600, true, dA, dB, h, w);
      a2a_case(t, c++, "all_to_all 9 rows in place", 9, true, dA, dB, h, w);
      norm_case(t, "ar_add_norm fp32 1 row", 1, r1, true, 0, false, false, true, B, o1);
      norm_case(t, "ar_add_norm bf16 9 rows, res in place, y8", 9, r9, false, 0, true, true, true, B, tmp);
      norm_case(t, "ar_add_norm fp32 1 row posted", 1, r1, true, 1, false, false, true, B, tmp);
      norm_case(t, "ar_add_norm fp32 36 rows (bulk), y8", 36, r36, true, 0, false, true, true, B, o36);
      norm_case(t, "ar_add_norm bf16 36 rows posted", 36, r36, false, 1, false, false, true, B, tmp);
      norm_case(t, "ar_add_norm fp32 37 rows, no res_out, y8", 37, r37, true, 0, false, true, false, B, tmp);
      norm_case(t, "add_rmsnorm fp32 sum 5 rows, y8", 5, r5, true, 2, false, true, true, B, tmp);
      norm_case(t, "add_rmsnorm bf16 sum 5 rows", 5, r5, false, 2, false, false, true, B, tmp);
      norm_case(t, "add_rmsnorm no sum (h = res, −0 kept) 5 rows, y8", 5, r5, true, 3, false, true, true, B, tmp);
      // batch invariance: row 17 of the 36-row call (bulk form on pass P709 on) = the 1-row call's row (all-exchange)
      std::vector<uint16_t> g(2 * kH), wv(2 * kH);
      std::memcpy(g.data(), o36.h.data() + size_t(17) * kH, 2 * kH), std::memcpy(g.data() + kH, o36.y.data() + 17 * kH, 2 * kH);
      std::memcpy(wv.data(), o1.h.data(), 2 * kH), std::memcpy(wv.data() + kH, o1.y.data(), 2 * kH);
      t.check("batch invariance: row 17 of 36 = the row alone (h, y)", g.data(), wv.data(), 4 * kH, false);
    }
    t.mode(p709);
    if (!r3on) bench(t, B, dA, dB);
    // every rank's {hash, mismatches} through Comm itself
    const uint64_t rec[2] = {t.hash, uint64_t(t.bad)};
    CUDA_CHECK(cudaMemcpyAsync(B.aux, rec, 16, cudaMemcpyHostToDevice, s));
    const AgPiece p{B.aux, B.aux + 4096, 16, 16LL * world, 0, 16, 16};
    C.all_gather_rows(&p, 1, 1, s);
    CUDA_CHECK(cudaMemcpyAsync(all.data(), B.aux + 4096, 16 * size_t(world), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (rank == 0) std::printf("[test] %d checks a rank\n", t.cases);
    CUDA_CHECK(cudaStreamDestroy(s));
  }
  bool same = true;
  long long tot = 0;
  for (int k = 0; k < world; k++) same = same && all[2 * k] == all[0], tot += (long long)all[2 * k + 1];
  if (rank == 0) {
    if (!same || tot)
      qlog::fail("test", "%d ranks: %s, %lld bytes differ from the CPU emulation", world,
                 same ? "fused results the same on every rank" : "fused results DIFFER between ranks", tot);
    if (r3on == 2)
      qlog::ok("test", "unit.ring-nap · %d ranks · P715: R = the rank-order sum, G = every rank's bytes, bit for bit, in "
               "the one-kernel and the three-kernel form (gathered results alike: hash %016llx)", world,
               (unsigned long long)all[0]);
    else if (r3on)
      qlog::ok("test", "unit.comm-r3 · %d ranks · both routes, alone and two at once: R = the rank-order sum, G = every "
               "rank's bytes, bit for bit (gathered results alike: hash %016llx)", world, (unsigned long long)all[0]);
    else
    qlog::ok("test", "unit.xchg · %d ranks · all_to_all and all_reduce_add_norm = CPU emulation, bit for bit, on every "
             "rank (fused results alike: hash %016llx)", world, (unsigned long long)all[0]);
  }
  return (!same || tot) ? 1 : 0;
}
