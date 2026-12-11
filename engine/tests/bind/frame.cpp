// frame.cpp — tests/test_frame.py: a synthetic model on core/program + core/cache, built from kernels/linear and
// kernels/misc only, run eager (the table order) and derived (side streams, L2 prefetch windows, graph parts captured and
// replayed; prefill lanes with tickets, deferred lanes, own-rows-first, and under TP2 sequence parallel + reduce-scatter).
// Two layer kinds, 6 layers (A B A B A B), hidden 256:
//   A: qa (rep) · kva (rep, side) · store (cache rows + pooled rows, persist) · mix (heads, causal: the cache row of
//      pos − 1, + q, + state ⊙ q) · stup (state update: verify → a page per row; side) · gate (heads, side) · o ·
//      oproj (cols + all-reduce) · res1 (rep) · route (rep, side) · shared (cols, side, defer 1) · experts (whole) ·
//      comb (cols + all-reduce) · res2 (rep)
//   B: qa (rep) · cand (heads, own_first + a row all-gather) · merge · gate (side) · o · oproj (+ all-reduce) · res1 ·
//      up (cols) · down (cols + all-reduce) · res2
//   pre: embed (rep) · post: head (whole: logit rows → lm_head fp32)
// One GPU (world 1): the collectives through a stand-in on its own comm stream (an all-reduce doubles its rows, a gather
// copies this rank's part — real work, so a missing join changes bytes). TP2: Comm (tools/tp2.sh).
#include <torch/extension.h>

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/log.h"
#include "core/program.h"
#include "core/step.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {

constexpr int H = 256, F = 512, RTW = 64, CW = 64, V = 512, MR = 1100, SLOTS = 4, NLAY = 6, LRMAX = 64;
constexpr long kMaxPos = 4096, kSlack = 256;
constexpr int kSpec = 4;  // state pages beyond the live one: verify rows a slot

class Solo final : public PComm {  // world 1 stand-in (see the header)
 public:
  Solo() {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi));
    CUDA_CHECK(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
    for (auto& e : done_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  }
  ~Solo() override {
    cudaStreamSynchronize(cs_);
    for (auto& e : done_) cudaEventDestroy(e);
    cudaEventDestroy(ready_);
    cudaStreamDestroy(cs_);
  }
  int rank() const override { return 0; }
  int world() const override { return 1; }
  int all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool async) override {
    return issue(s, async, [=](cudaStream_t x) {
      if (f32) f32_round_bf16(static_cast<float*>(buf), n, x);
      else add_bf16(static_cast<bf16*>(buf), static_cast<bf16*>(buf), n, static_cast<bf16*>(buf), x);
    });
  }
  int reduce_scatter(bf16*, size_t, cudaStream_t, bool) override { qlog::fail("solo", "reduce_scatter in world 1"); }
  int gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) override {
    std::vector<AgPiece> v(p, p + np);
    return issue(s, async, [=](cudaStream_t x) {
      for (const AgPiece& q : v)
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(q.dst) + q.off, q.dst_ld, q.src, q.src_ld, q.width, M,
                                     cudaMemcpyDeviceToDevice, x));
    });
  }
  void join(int t, cudaStream_t s) override {
    if (t >= 0) CUDA_CHECK(cudaStreamWaitEvent(s, done_[t], 0));
  }

 private:
  cudaStream_t cs_ = nullptr;
  cudaEvent_t ready_ = nullptr, done_[64] = {};
  int next_ = 0;
  int issue(cudaStream_t s, bool async, const std::function<void(cudaStream_t)>& f) {
    if (!async) return f(s), -1;
    const int t = next_;
    next_ = (next_ + 1) % 64;
    CUDA_CHECK(cudaEventRecord(ready_, s));
    CUDA_CHECK(cudaStreamWaitEvent(cs_, ready_, 0));
    f(cs_);
    CUDA_CHECK(cudaEventRecord(done_[t], cs_));
    return t;
  }
};

uint16_t bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
std::vector<uint16_t> rnd(size_t n, uint64_t seed, float scale) {
  std::vector<uint16_t> w(n);
  uint64_t x = seed * 0x9E3779B97F4A7C15ull + 12345;
  for (auto& v : w) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    v = bf((float((x >> 40) & 0xffffff) / 16777216.f - 0.5f) * 2.f * scale);
  }
  return w;
}
// c ≈ 1.7: magnitude kept; the output side of each sublayer (o / shared / experts' down / mlp down) small, so the
// products (silu(g)·t) and the doubling stand-in all-reduces do not grow the residual past bf16 range in 6 layers
Lin mk(int n, int k, uint64_t seed, float c = 1.7f) {
  const auto w = rnd(size_t(n) * k, seed, c / std::sqrt(float(k)));
  return lin_make(WMat::BF16, n, k, reinterpret_cast<const uint8_t*>(w.data()), nullptr, 0, kPack12None);
}
template <class T>
T* dm(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
std::function<bool(int)> pdl_lin() { return [](int M) { return M <= 32 && patch::on(patch::lin_pdl); }; }
std::function<bool(int)> pdl_gather() { return [](int M) { return M <= 64 && patch::on(patch::dec_pdl); }; }

struct Toy {
  int world = 1, rank = 0;
  std::unique_ptr<Comm> comm;
  std::unique_ptr<PComm> pc;
  cudaStream_t s = nullptr;
  std::unique_ptr<KvPool> pool;
  std::unique_ptr<Caches> cache;
  int kc = 0, kp = 0, ks = 0;  // cache kinds: rows, pooled rows (one per 4 tokens), state
  Program prog;
  GraphCache graphs;
  bf16 *R, *Q, *KV, *C, *G, *T, *Y, *Z, *RT, *SH, *E, *Z2, *CAND, *CAND2, *GX, *UX, *AX, *HR, *EMB;
  float* LOG;
  int *d_ids, *d_mix, *d_lr;
  struct LA {
    Lin qa, kva, g, o, r, sh, gx, ux, dx;
  };
  struct LB {
    Lin qa, c, m, g, o, ug, uu, d;
  };
  std::vector<LA> la;
  std::vector<LB> lb;
  Lin lm;
  // the step
  int M = 0, B = 0, NR = 0;
  bool verify = false;
  std::vector<int> slot, ss, pos, lr;
  long hist[SLOTS] = {};
  Lanes lanes;
  float last_ms = 0;  // the last run's wall (main stream events around the plan)

  void init(int w, int r, const std::string& ip, int port) {
    world = w, rank = r;
    if (w == 2) comm = std::make_unique<Comm>(r, ip, port), pc = std::make_unique<CommP>(*comm);
    else pc = std::make_unique<Solo>();
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (bf16** b : {&R, &Q, &KV, &C, &G, &T, &Y, &Z, &SH, &E, &Z2}) *b = dm<bf16>(size_t(MR) * H);
    RT = dm<bf16>(size_t(MR) * RTW), CAND = dm<bf16>(size_t(MR) * CW), CAND2 = dm<bf16>(size_t(MR) * CW * world);
    GX = dm<bf16>(size_t(MR) * F), UX = dm<bf16>(size_t(MR) * F), AX = dm<bf16>(size_t(MR) * F);
    HR = dm<bf16>(size_t(LRMAX) * H), LOG = dm<float>(size_t(LRMAX) * V);
    d_ids = dm<int>(MR), d_mix = dm<int>(MR), d_lr = dm<int>(LRMAX);
    {
      const auto e = rnd(size_t(V) * H, 7, 1.f);
      EMB = dm<bf16>(size_t(V) * H);
      CUDA_CHECK(cudaMemcpy(EMB, e.data(), e.size() * 2, cudaMemcpyHostToDevice));
    }
    const uint64_t rs = 1000003ull * (r + 1);  // rank-own weights (heads / cols); replicated ones share the seed
    for (int L = 0; L < NLAY; L += 2) {
      const uint64_t b = 100 * (L + 1);
      la.push_back(LA{mk(H, H, b + 1), mk(H, H, b + 2), mk(H, H, b + 3 + rs), mk(H, H, b + 4 + rs, 0.2f),
                      mk(RTW, H, b + 5), mk(H, H, b + 6 + rs, 0.2f), mk(F, H, b + 7 + rs), mk(F, RTW, b + 8 + rs),
                      mk(H, F, b + 9 + rs, 0.2f)});
      const uint64_t c = 100 * (L + 2);
      lb.push_back(LB{mk(H, H, c + 1), mk(CW, H, c + 2 + rs), mk(H, CW * world, c + 3), mk(H, H, c + 4 + rs),
                      mk(H, H, c + 5 + rs, 0.2f), mk(F, H, c + 6 + rs), mk(F, H, c + 7 + rs), mk(H, F, c + 8 + rs, 0.2f)});
    }
    lm = mk(V, H, 99);
    // caches: positional rows (A layers' kv), pooled rows (one per 4 tokens), a state blob with verify pages
    pool = std::make_unique<KvPool>(160);
    cache = std::make_unique<Caches>(SLOTS, kMaxPos, kSlack, pool.get(), rank);
    kc = cache->pos_kind("rows", H * 2, NLAY / 2, 1, 2048);         // paged: 2048 rows a page
    kp = cache->pos_kind("pool4", H * 2, NLAY / 2, 4, 64, 2);       // pooled, 64-entry pages split between the ranks
    ks = cache->state_kind("state", H * 2, NLAY / 2, kSpec);
    cache->ready(s);
    cache->streams({s});
    cache->ckpt_init(SLOTS, s);  // (buffer sl: slot sl's)
    build();
    prog.init(pc.get(), s, {16, 16, 8, 3, 230});
    CUDA_CHECK(cudaStreamSynchronize(s));
  }

  void build() {
    Program& p = prog;
    const int bR = p.buf("R", R, H * 2), bQ = p.buf("Q", Q, H * 2), bKV = p.buf("KV", KV, H * 2),
              bC = p.buf("C", C, H * 2), bG = p.buf("G", G, H * 2), bT = p.buf("T", T, H * 2),
              bY = p.buf("Y", Y, H * 2), bZ = p.buf("Z", Z, H * 2), bRT = p.buf("RT", RT, RTW * 2),
              bSH = p.buf("SH", SH, H * 2), bE = p.buf("E", E, H * 2), bZ2 = p.buf("Z2", Z2, H * 2),
              bCA = p.buf("CAND", CAND, CW * 2), bCA2 = p.buf("CAND2", CAND2, CW * 2 * world),
              bGX = p.buf("GX", GX, F * 2), bUX = p.buf("UX", UX, F * 2), bAX = p.buf("AX", AX, F * 2),
              bHR = p.buf("HR", HR, 0), bLOG = p.buf("LOG", LOG, 0), bCACHE = p.buf("cache", nullptr, 0, true, true),
              bSTATE = p.buf("state", nullptr, 0, true, true);
    auto at = [](bf16* b, int r0, int w) { return b + size_t(r0) * w; };
    auto lin = [&](Lin Toy::LA::*m) { return [this, m](int L, std::vector<L2Range>& v) {
      const Lin& x = la[L / 2].*m;
      v.push_back(L2Range{x.w, size_t(x.npad) * x.k * 2});
    }; };
    auto linb = [&](Lin Toy::LB::*m) { return [this, m](int L, std::vector<L2Range>& v) {
      const Lin& x = lb[L / 2].*m;
      v.push_back(L2Range{x.w, size_t(x.npad) * x.k * 2});
    }; };
    auto op = [](std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
      POp o;
      o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
      return o;
    };
    // ---- kind A
    std::vector<POp> A;
    {
      POp o = op("qa", {bR}, {bQ}, Rows::kRep);
      o.run = [=](const PCtx& c) { lin_forward(la[c.layer / 2].qa, at(R, c.r0, H), at(Q, c.r0, H), c.n, c.s); };
      o.weights = lin(&LA::qa), o.pdl = pdl_lin();
      A.push_back(o);
    }
    {
      POp o = op("kva", {bR}, {bKV}, Rows::kRep);
      o.run = [=](const PCtx& c) { lin_forward(la[c.layer / 2].kva, at(R, c.r0, H), at(KV, c.r0, H), c.n, c.s); };
      o.weights = lin(&LA::kva), o.pdl = pdl_lin(), o.side = true;
      A.push_back(o);
    }
    {
      POp o = op("store", {bKV}, {bCACHE}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        const PosView v = cache->pos(kc, c.layer / 2);
        for (int b = 0; b < B; b++) {
          const int lo = std::max(ss[b], c.r0), hi = std::min(ss[b + 1], c.r0 + c.n);
          if (lo >= hi) continue;
          CUDA_CHECK(cudaMemcpyAsync(v.at(slot[b], pos[lo]), at(KV, lo, H), size_t(hi - lo) * H * 2,
                                     cudaMemcpyDeviceToDevice, c.s));
          for (int m = lo; m < hi; m++)  // (this rank's pages only)
            if (uint8_t* d = pos[m] % 4 == 3 ? cache->row_at(kp, c.layer / 2, slot[b], pos[m]) : nullptr)
              CUDA_CHECK(cudaMemcpyAsync(d, at(KV, m, H), H * 2, cudaMemcpyDeviceToDevice, c.s));
        }
      };
      A.push_back(o);
    }
    {
      POp o = op("mix", {bCACHE, bQ, bSTATE}, {bC, bT}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        const int a = c.layer / 2;
        const PosView v = cache->pos(kc, a);
        gather_rows(v.base, H * 2, d_mix + c.r0, c.n, at(C, c.r0, H), H * 2, H * 2, c.s);
        add_bf16(at(C, c.r0, H), at(Q, c.r0, H), size_t(c.n) * H, at(T, c.r0, H), c.s);
        const StateView sv = cache->state(ks, a);
        for (int b = 0; b < B; b++) {
          const int lo = std::max(ss[b], c.r0), hi = std::min(ss[b + 1], c.r0 + c.n);
          if (lo >= hi) continue;
          const bf16* st = reinterpret_cast<const bf16*>(sv.page(slot[b], cache->live(ks, slot[b])));
          gate_add(at(T, lo, H), H, st, at(Q, lo, H), H, hi - lo, H, c.s);
        }
      };
      o.pdl = pdl_gather();
      A.push_back(o);
    }
    {
      POp o = op("stup", {bKV, bSTATE}, {bSTATE}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        const StateView sv = cache->state(ks, c.layer / 2);
        for (int b = 0; b < B; b++) {
          const int lv = cache->live(ks, slot[b]);
          bf16* cur = reinterpret_cast<bf16*>(sv.page(slot[b], lv));
          if (verify) {
            for (int m = std::max(ss[b], c.r0); m < std::min(ss[b + 1], c.r0 + c.n); m++)
              add_bf16(cur, at(KV, m, H), H, reinterpret_cast<bf16*>(sv.page(slot[b], (lv + 1 + m - ss[b]) % sv.pages)),
                       c.s);
          } else if (ss[b + 1] - 1 >= c.r0 && ss[b + 1] - 1 < c.r0 + c.n) {
            add_bf16(cur, at(KV, ss[b + 1] - 1, H), H, cur, c.s);
          }
        }
      };
      o.side = true;
      A.push_back(o);
    }
    {
      POp o = op("gate", {bR}, {bG}, Rows::kHeads);
      o.run = [=](const PCtx& c) { lin_forward(la[c.layer / 2].g, at(R, c.r0, H), at(G, c.r0, H), c.n, c.s); };
      o.weights = lin(&LA::g), o.pdl = pdl_lin(), o.side = true;
      A.push_back(o);
    }
    {
      POp o = op("o", {bG, bT}, {bY}, Rows::kHeads);
      o.run = [=](const PCtx& c) { silu_mul(at(G, c.r0, H), at(T, c.r0, H), size_t(c.n) * H, at(Y, c.r0, H), c.s); };
      A.push_back(o);
    }
    {
      POp o = op("oproj", {bY}, {bZ}, Rows::kCols);
      o.run = [=](const PCtx& c) { lin_forward(la[c.layer / 2].o, at(Y, c.r0, H), at(Z, c.r0, H), c.n, c.s); };
      o.weights = lin(&LA::o), o.pdl = pdl_lin();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = bZ, o.coll.window = 1;
      A.push_back(o);
    }
    auto res = [&](const char* n, int bz, bf16* z) {
      POp o = op(n, {bR, bz}, {bR}, Rows::kRep);
      o.run = [=](const PCtx& c) { add_bf16(at(R, c.r0, H), at(z, c.r0, H), size_t(c.n) * H, at(R, c.r0, H), c.s); };
      return o;
    };
    A.push_back(res("res1", bZ, Z));
    {
      POp o = op("route", {bR}, {bRT}, Rows::kRep);
      o.run = [=](const PCtx& c) { lin_forward(la[c.layer / 2].r, at(R, c.r0, H), at(RT, c.r0, RTW), c.n, c.s); };
      o.weights = lin(&LA::r), o.pdl = pdl_lin(), o.side = true;
      A.push_back(o);
    }
    {
      POp o = op("shared", {bR}, {bSH}, Rows::kCols);
      o.run = [=](const PCtx& c) { lin_forward(la[c.layer / 2].sh, at(R, c.r0, H), at(SH, c.r0, H), c.n, c.s); };
      o.weights = lin(&LA::sh), o.pdl = pdl_lin(), o.side = true, o.defer = 1;
      A.push_back(o);
    }
    {
      POp o = op("experts", {bR, bRT}, {bE, bGX, bUX, bAX}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        const LA& w = la[c.layer / 2];
        lin_forward(w.gx, at(R, c.r0, H), at(GX, c.r0, F), c.n, c.s);
        lin_forward(w.ux, at(RT, c.r0, RTW), at(UX, c.r0, F), c.n, c.s);
        silu_mul(at(GX, c.r0, F), at(UX, c.r0, F), size_t(c.n) * F, at(AX, c.r0, F), c.s);
        lin_forward(w.dx, at(AX, c.r0, F), at(E, c.r0, H), c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        for (const Lin* x : {&la[L / 2].gx, &la[L / 2].ux, &la[L / 2].dx}) v.push_back(L2Range{x->w, size_t(x->npad) * x->k * 2});
      };
      o.pdl = pdl_lin();
      A.push_back(o);
    }
    {
      POp o = op("comb", {bE, bSH}, {bZ2}, Rows::kCols);
      o.run = [=](const PCtx& c) { add_bf16(at(E, c.r0, H), at(SH, c.r0, H), size_t(c.n) * H, at(Z2, c.r0, H), c.s); };
      o.coll.kind = PColl::kAllReduce, o.coll.buf = bZ2, o.coll.window = 0;
      A.push_back(o);
    }
    A.push_back(res("res2", bZ2, Z2));
    // ---- kind B
    std::vector<POp> Bk;
    {
      POp o = op("qa", {bR}, {bQ}, Rows::kRep);
      o.run = [=](const PCtx& c) { lin_forward(lb[c.layer / 2].qa, at(R, c.r0, H), at(Q, c.r0, H), c.n, c.s); };
      o.weights = linb(&LB::qa), o.pdl = pdl_lin();
      Bk.push_back(o);
    }
    {
      POp o = op("cand", {bQ}, {bCA}, Rows::kHeads);
      o.run = [=](const PCtx& c) { lin_forward(lb[c.layer / 2].c, at(Q, c.r0, H), at(CAND, c.r0, CW), c.n, c.s); };
      o.weights = linb(&LB::c), o.pdl = pdl_lin(), o.own_first = true;
      o.coll.kind = PColl::kGather, o.coll.reads = {bCA}, o.coll.writes = {bCA2}, o.coll.window = 2;
      o.coll.pieces = [=](const PCtx& c, AgPiece* pc) {
        pc[0] = AgPiece{at(CAND, c.r0, CW), at(CAND2, c.r0, CW * world), CW * 2, (long long)CW * 2 * world, 0, CW * 2,
                        CW * 2};
        return 1;
      };
      Bk.push_back(o);
    }
    {
      POp o = op("merge", {bCA2}, {bT}, Rows::kHeads);
      o.run = [=](const PCtx& c) { lin_forward(lb[c.layer / 2].m, at(CAND2, c.r0, CW * world), at(T, c.r0, H), c.n, c.s); };
      o.weights = linb(&LB::m), o.pdl = pdl_lin();
      Bk.push_back(o);
    }
    {
      POp o = op("gate", {bR}, {bG}, Rows::kHeads);
      o.run = [=](const PCtx& c) { lin_forward(lb[c.layer / 2].g, at(R, c.r0, H), at(G, c.r0, H), c.n, c.s); };
      o.weights = linb(&LB::g), o.pdl = pdl_lin(), o.side = true;
      Bk.push_back(o);
    }
    {
      POp o = op("o", {bG, bT}, {bY}, Rows::kHeads);
      o.run = [=](const PCtx& c) { silu_mul(at(G, c.r0, H), at(T, c.r0, H), size_t(c.n) * H, at(Y, c.r0, H), c.s); };
      Bk.push_back(o);
    }
    {
      POp o = op("oproj", {bY}, {bZ}, Rows::kCols);
      o.run = [=](const PCtx& c) { lin_forward(lb[c.layer / 2].o, at(Y, c.r0, H), at(Z, c.r0, H), c.n, c.s); };
      o.weights = linb(&LB::o), o.pdl = pdl_lin();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = bZ, o.coll.window = 1;
      Bk.push_back(o);
    }
    Bk.push_back(res("res1", bZ, Z));
    {
      POp o = op("up", {bR}, {bGX, bUX, bAX}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        const LB& w = lb[c.layer / 2];
        lin_forward(w.ug, at(R, c.r0, H), at(GX, c.r0, F), c.n, c.s);
        lin_forward(w.uu, at(R, c.r0, H), at(UX, c.r0, F), c.n, c.s);
        silu_mul(at(GX, c.r0, F), at(UX, c.r0, F), size_t(c.n) * F, at(AX, c.r0, F), c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        for (const Lin* x : {&lb[L / 2].ug, &lb[L / 2].uu}) v.push_back(L2Range{x->w, size_t(x->npad) * x->k * 2});
      };
      o.pdl = pdl_lin();
      Bk.push_back(o);
    }
    {
      POp o = op("down", {bAX}, {bZ2}, Rows::kCols);
      o.run = [=](const PCtx& c) { lin_forward(lb[c.layer / 2].d, at(AX, c.r0, F), at(Z2, c.r0, H), c.n, c.s); };
      o.weights = linb(&LB::d), o.pdl = pdl_lin();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = bZ2, o.coll.window = 0;
      Bk.push_back(o);
    }
    Bk.push_back(res("res2", bZ2, Z2));
    // ---- pre / post
    {
      POp o = op("embed", {}, {bR}, Rows::kRep);
      o.run = [=](const PCtx& c) { gather_rows(EMB, H * 2, d_ids + c.r0, c.n, at(R, c.r0, H), H * 2, H * 2, c.s); };
      o.pdl = pdl_gather();
      p.pre({o});
    }
    {
      POp o = op("head", {bR}, {bHR, bLOG}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        gather_rows(R, H * 2, d_lr, NR, HR, H * 2, H * 2, c.s);
        lin_forward_f32(lm, HR, LOG, NR, c.s);
      };
      o.weights = [this](int, std::vector<L2Range>& v) { v.push_back(L2Range{lm.w, size_t(lm.npad) * lm.k * 2}); };
      o.pdl = pdl_gather();
      p.post({o});
    }
    const int ka = p.kind("A", std::move(A)), kb = p.kind("B", std::move(Bk));
    std::vector<int> ks;
    for (int L = 0; L < NLAY; L++) ks.push_back(L % 2 ? kb : ka);
    p.layers(ks);
  }

  // the step: per sequence (slot, rows) at the slot's history, logit rows
  void set_step(const std::vector<int>& sl, const std::vector<int>& rows, bool ver, std::vector<int> lrows) {
    slot = sl, B = int(sl.size()), verify = ver;
    ss = {0}, pos.clear();
    std::vector<long> end;
    for (int b = 0; b < B; b++) {
      for (int j = 0; j < rows[b]; j++) pos.push_back(int(hist[sl[b]]) + j);
      ss.push_back(int(pos.size()));
      end.push_back(hist[sl[b]] + rows[b]);
    }
    M = int(pos.size());
    lr = std::move(lrows), NR = int(lr.size());
    std::vector<int> ids(M), mix(M);
    const long per = cache->pos(kc, 0).stride / (H * 2);
    for (int b = 0; b < B; b++)
      for (int m = ss[b]; m < ss[b + 1]; m++) {
        ids[m] = int((uint64_t(sl[b] * 7919 + pos[m]) * 2654435761ull) % V);
        mix[m] = int(sl[b] * per + std::max(pos[m] - 1, 0));
      }
    CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), M * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mix, mix.data(), M * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_lr, lr.data(), NR * 4, cudaMemcpyHostToDevice));
    cache->reserve(sl, end, s);
  }

  void setup() {  // each slot's history (eager), then a checkpoint at its end
    const long h[SLOTS] = {37, 20, 33, 47};
    for (int sl = 0; sl < SLOTS; sl++) {
      cache->reset(sl, s);
      hist[sl] = 0;
      set_step({sl}, {int(h[sl])}, false, {int(h[sl]) - 1});
      prog.exec(prog.plan(M, PMode{}));
      hist[sl] = h[sl];
      if (!cache->ckpt_save(sl, sl, hist[sl], s)) qlog::fail("toy", "checkpoint of slot %d", sl);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
  }

  struct Case {
    std::vector<int> slots, rows, keep, lrows;
    bool verify;
  };
  Case kase(const std::string& n) {
    if (n == "dec") return Case{{0}, {1}, {}, {0}, false};
    if (n == "verify") {
      std::vector<int> l;
      for (int i = 0; i < 16; i++) l.push_back(i);
      return Case{{0, 1, 2, 3}, {4, 4, 4, 4}, {1, 2, 3, 4}, l, true};
    }
    if (n == "prefill" || n == "prefill.wave") return Case{{3}, {1024}, {}, {0, 255, 256, 511, 512, 767, 768, 1023}, false};
    qlog::fail("toy", "case %s", n.c_str());
  }
  PMode mode(const std::string& n, bool derived) {
    PMode m;
    if (!derived) return m;
    if (n == "prefill" || n == "prefill.wave") {  // (.wave: the lanes in the wavefront order, PMode::wave)
      lanes.plan(M, 4, 128);
      m.lanes = &lanes, m.sp = world == 2, m.wave = n == "prefill.wave" ? 1 : 0;
    } else {
      m.sides = true, m.l2pf = true, m.nside = 3, m.cuts = prog.auto_cuts(2, 1.0);
    }
    return m;
  }

  py::dict run(const std::string& n, bool derived) {
    const Case k = kase(n);
    for (int sl : k.slots) hist[sl] = cache->ckpt_restore(sl, sl, hist[sl], s);
    set_step(k.slots, k.rows, k.verify, k.lrows);
    const PMode m = mode(n, derived);
    const auto& P = prog.plan(M, m);
    cudaEvent_t e0, e1;  // (the step's wall: last_ms)
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaEventRecord(e0, s));
    if (derived && m.lanes == nullptr) prog.run(P, &graphs, {M, B, NR, long(verify), long(k.slots.size())}, 256);
    else prog.exec(P);
    CUDA_CHECK(cudaEventRecord(e1, s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&last_ms, e0, e1));
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    if (verify) cache->commit(k.slots, k.keep, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto host = [](const void* d, size_t bytes) {
      auto t = torch::empty({long(bytes)}, torch::kUInt8);
      CUDA_CHECK(cudaMemcpy(t.data_ptr(), d, bytes, cudaMemcpyDeviceToHost));
      return t;
    };
    py::dict o;
    o["logits"] = host(LOG, size_t(NR) * V * 4);
    o["resid"] = host(R, size_t(M) * H * 2);
    std::vector<torch::Tensor> rows, pooled, st;
    for (int a = 0; a < NLAY / 2; a++) {
      const PosView v = cache->pos(kc, a);
      const StateView sv = cache->state(ks, a);
      for (int b = 0; b < B; b++) {
        rows.push_back(host(v.at(slot[b], pos[ss[b]]), size_t(ss[b + 1] - ss[b]) * H * 2));
        for (long e = pos[ss[b]] / 4; e <= pos[ss[b + 1] - 1] / 4; e++)
          if (const uint8_t* q = cache->row_at(kp, a, slot[b], e * 4)) pooled.push_back(host(q, H * 2));
        st.push_back(host(sv.page(slot[b], cache->live(ks, slot[b])), H * 2));
      }
    }
    // (world 2: the pooled kind's pages alternate between the ranks — a step whose pooled rows all sit on the other
    // rank's pages, e.g. the decode case's one row at 37 (page 0) on rank 1, gives this rank none: an empty tensor)
    auto cat = [](const std::vector<torch::Tensor>& v) { return v.empty() ? torch::empty({0}, torch::kUInt8) : torch::cat(v); };
    o["cache"] = cat(rows), o["pooled"] = cat(pooled), o["state"] = cat(st);
    if (verify) {  // the live pages back where they were (the next run's graph reads the same pages)
      std::vector<int> back;
      for (int x : k.keep) back.push_back((kSpec + 1 - x) % (kSpec + 1));
      cache->commit(k.slots, back, s);
    }
    return o;
  }

  std::string info(const std::string& n, bool full) {
    const Case k = kase(n);
    set_step(k.slots, k.rows, k.verify, k.lrows);  // (nothing runs; restored before the next run)
    const auto& P = prog.plan(M, mode(n, true));
    const auto c = prog.count(P);
    char b[400];
    std::snprintf(b, sizeof b,
                  "M %d · %d parts · %d runs (%d on side streams, %d forks, %d waits, %d cuts) · %d collectives (%d "
                  "async, %d reduce-scatter) · %d SP gathers · %d joins · %d prefetch windows · graphs made %ld",
                  M, c.parts, c.runs, c.side_runs, c.forks, c.waits, c.cuts, c.colls, c.async, c.rs, c.gathers,
                  c.joins, c.prefetch, graphs.made());
    return full ? std::string(b) + "\n" + prog.describe(P) : std::string(b);
  }

  void close() {
    CUDA_CHECK(cudaDeviceSynchronize());
    graphs.clear();
    prog.destroy();
    cache.reset();
    pool.reset();
    for (auto& w : la)
      for (Lin* x : {&w.qa, &w.kva, &w.g, &w.o, &w.r, &w.sh, &w.gx, &w.ux, &w.dx}) lin_free(*x);
    for (auto& w : lb)
      for (Lin* x : {&w.qa, &w.c, &w.m, &w.g, &w.o, &w.ug, &w.uu, &w.d}) lin_free(*x);
    lin_free(lm);
    for (void* p : {(void*)R, (void*)Q, (void*)KV, (void*)C, (void*)G, (void*)T, (void*)Y, (void*)Z, (void*)RT,
                    (void*)SH, (void*)E, (void*)Z2, (void*)CAND, (void*)CAND2, (void*)GX, (void*)UX, (void*)AX,
                    (void*)HR, (void*)EMB, (void*)LOG, (void*)d_ids, (void*)d_mix, (void*)d_lr})
      cudaFree(p);
    pc.reset();
    comm.reset();
    cudaStreamDestroy(s);
  }
};

std::unique_ptr<Toy> g_toy;

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", [](int world, int rank, const std::string& ip, int port) {
    g_toy = std::make_unique<Toy>();
    g_toy->init(world, rank, ip, port);
  });
  m.def("setup", [] { g_toy->setup(); });
  m.def("run", [](const std::string& n, bool derived) { return g_toy->run(n, derived); });
  m.def("info", [](const std::string& n, bool full) { return g_toy->info(n, full); });
  m.def("last_ms", [] { return double(g_toy->last_ms); });
  m.def("table", [] { return g_toy->prog.table(); });
  m.def("close", [] {
    g_toy->close();
    g_toy.reset();
  });
}
