// program.cc — the layer program's plans: flattening, the decode plan (side streams, prefetch windows, graph parts),
// the lanes plan (segments, tickets, sequence parallel) and their execution (contract: program.h).
#include "core/program.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <sstream>

#include "core/log.h"
#include "core/names.h"
#include "core/stage.h"
#include "model/patches.h"

namespace PLUS_NS {

// ---- CommP ----------------------------------------------------------------------------------------------------------
int CommP::all_reduce(void* buf, size_t n, bool f32, cudaStream_t s, bool async) {
  if (f32) {
    if (async) return c_.all_reduce_f32_async(static_cast<float*>(buf), n, s);
    c_.all_reduce_f32(static_cast<float*>(buf), n, s);
  } else {
    if (async) return c_.all_reduce_bf16_async(static_cast<bf16*>(buf), n, s);
    c_.all_reduce_bf16(static_cast<bf16*>(buf), n, s);
  }
  return -1;
}
int CommP::reduce_scatter(bf16* buf, size_t n, cudaStream_t s, bool async) {
  if (async) return c_.reduce_scatter_bf16_async(buf, n, s);
  c_.reduce_scatter_bf16(buf, n, s);
  return -1;
}
int CommP::gather_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) {
  if (async) return c_.all_gather_rows_async(p, np, M, s);
  c_.all_gather_rows(p, np, M, s);
  return -1;
}
int CommP::exchange_rows(const AgPiece* p, int np, int M, cudaStream_t s, bool async) {
  if (async) return c_.exchange_rows_async(p, np, M, s);
  c_.exchange_rows(p, np, M, s);
  return -1;
}

namespace {
using Range = std::pair<int, int>;  // rows [first, second)
bool hit(const std::vector<Range>& v, Range x) {
  for (const Range& r : v)
    if (r.first < x.second && x.first < r.second && x.first < x.second) return true;
  return false;
}
bool has(const std::vector<int>& v, int k) { return std::find(v.begin(), v.end(), k) != v.end(); }
void uniq(std::vector<int>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}
const char* rows_name(Rows r) {
  switch (r) {
    case Rows::kRep: return "rep";
    case Rows::kHeads: return "heads";
    case Rows::kCols: return "cols";
    default: return "whole";
  }
}
const char* coll_name(PColl::Kind k) {
  switch (k) {
    case PColl::kAllReduce: return "all_reduce";
    case PColl::kGather: return "gather";
    case PColl::kCustom: return "custom";
    default: return "-";
  }
}
}  // namespace

struct Program::Inst {
  const POp* op;
  int layer, line;  // line: the op's table index (its stage lines: stage.h chk_op)
  std::vector<int> rk, wk;  // buffer keys read / written (the collective's included)
  std::vector<int> dk;      // the bytes it reads as they were before it (rk without an all-reduce buffer its run writes)
  std::string cname;        // "<op> coll" (the collective's stage name)
};

struct Program::Plan {
  struct Item {
    enum K : uint8_t { kLayer, kRun, kColl, kGather, kJoin, kFork, kMark, kWait, kCut, kPf, kEnd } k;
    int inst = -1, r0 = 0, n = 0, lane = -1, sid = 0, a = -1, b = 0;
  };
  // kLayer a = layer · kRun inst, rows, lane, sid · kColl inst, rows, lane, a = ticket slot (−1 plain), b = 1: a
  // reduce-scatter of the lane (rows = the lane), b = 2: an exchange of the lane's rows (PColl::xchg) ·
  // kGather rows = the lane, a = ticket slot, b = SP set · kJoin a = slot ·
  // kFork / kCut sid · kMark sid, a = event · kWait a = event · kPf a = list, b = window · kEnd the part's end
  std::vector<long> key;
  std::vector<std::vector<Item>> parts;
  std::vector<std::vector<L2Range>> pf;
  std::vector<std::vector<int>> sp;  // buffer ids per SP gather
  int tickets = 0, M = 0;
  bool lanes = false;
};

Program::Program() = default;
Program::~Program() { destroy(); }

// ---- the table ------------------------------------------------------------------------------------------------------
int Program::buf(const std::string& name, void* p, long row_bytes, bool persist, bool per_layer) {
  if (!insts_.empty()) qlog::fail("program", "buf %s after the first plan", name.c_str());
  bufs_.push_back(Buf{name, p, row_bytes, persist, per_layer});
  return int(bufs_.size()) - 1;
}
void Program::set_buf(int b, void* p) { bufs_.at(b).p = p; }
void Program::set_row(int b, long row_bytes) {
  if (row_bytes <= 0 || bufs_.at(b).row <= 0)
    qlog::fail("program", "set_row %s: %ld", bufs_.at(b).name.c_str(), row_bytes);
  bufs_[b].row = row_bytes;
}
int Program::kind(const std::string& name, std::vector<POp> ops) {
  if (!insts_.empty()) qlog::fail("program", "kind %s after the first plan", name.c_str());
  kind_name_.push_back(name);
  kinds_.push_back(std::move(ops));
  return int(kinds_.size()) - 1;
}
void Program::pre(std::vector<POp> ops) { pre_ = std::move(ops); }
void Program::post(std::vector<POp> ops) { post_ = std::move(ops); }
void Program::layers(const std::vector<int>& k) {
  for (int x : k)
    if (x < 0 || x >= int(kinds_.size())) qlog::fail("program", "layer kind %d of %zu", x, kinds_.size());
  layer_kind_ = k;
}

int Program::bkey(int b, int layer) const {
  if (b < 0 || b >= int(bufs_.size())) qlog::fail("program", "buffer %d of %zu", b, bufs_.size());
  return b * (nlayers() + 3) + (bufs_[b].per_layer ? layer + 2 : 0);
}

void Program::flatten() {
  const int nl = nlayers();
  std::vector<int> base(kinds_.size());
  const int npre = int(pre_.size());
  {
    int o = npre;
    for (size_t k = 0; k < kinds_.size(); k++) base[k] = o, o += int(kinds_[k].size());
    if (o + int(post_.size()) > kStageOps)
      qlog::fail("program", "%d ops in the table (≤ %d: stage.h)", o + int(post_.size()), kStageOps);
  }
  auto add = [&](const POp& o, int layer, int idx) {
    Inst in{&o, layer, idx, {}, {}, {}, o.name + " coll"};
    for (int b : o.reads) in.rk.push_back(bkey(b, layer));
    for (int b : o.writes) in.wk.push_back(bkey(b, layer));
    if (o.coll.kind == PColl::kAllReduce) {
      if (o.coll.buf < 0 || bufs_.at(o.coll.buf).row <= 0 || bufs_[o.coll.buf].per_layer)
        qlog::fail("program", "%s: an all-reduce needs a row buffer (not per layer)", o.name.c_str());
      in.rk.push_back(bkey(o.coll.buf, layer)), in.wk.push_back(bkey(o.coll.buf, layer));
    }
    for (int b : o.coll.reads) in.rk.push_back(bkey(b, layer));
    for (int b : o.coll.writes) in.wk.push_back(bkey(b, layer));
    if (o.coll.kind == PColl::kGather && !o.coll.pieces) qlog::fail("program", "%s: a gather without pieces", o.name.c_str());
    if (o.coll.kind == PColl::kCustom && !o.coll.custom) qlog::fail("program", "%s: a custom collective without a call",
                                                                    o.name.c_str());
    uniq(in.rk), uniq(in.wk);
    for (int b : o.reads) in.dk.push_back(bkey(b, layer));
    for (int b : o.coll.reads) in.dk.push_back(bkey(b, layer));
    if (o.coll.kind == PColl::kAllReduce && !has(o.writes, o.coll.buf)) in.dk.push_back(bkey(o.coll.buf, layer));
    uniq(in.dk);
    insts_.push_back(std::move(in));
  };
  layer_first_.assign(nl + 3, 0);
  layer_first_[0] = 0;
  for (int i = 0; i < npre; i++) add(pre_[i], -1, i);
  for (int L = 0; L < nl; L++) {
    layer_first_[L + 1] = int(insts_.size());
    const int k = layer_kind_[L];
    for (int i = 0; i < int(kinds_[k].size()); i++) add(kinds_[k][i], L, base[k] + i);
  }
  layer_first_[nl + 1] = int(insts_.size());
  const int pb = base.empty() ? npre : base.back() + int(kinds_.back().size());
  for (int i = 0; i < int(post_.size()); i++) add(post_[i], nl, pb + i);
  layer_first_[nl + 2] = int(insts_.size());
  if (insts_.empty()) qlog::fail("program", "no ops");
}

bool Program::conflict(int a, int b) const {
  const Inst &x = insts_[a], &y = insts_[b];
  for (int k : x.wk)
    if (has(y.rk, k) || has(y.wk, k)) return true;
  for (int k : x.rk)
    if (has(y.wk, k)) return true;
  return false;
}

// ---- streams --------------------------------------------------------------------------------------------------------
void Program::init(PComm* comm, cudaStream_t main, std::vector<double> l2pf_defaults) {
  if (init_) return;
  comm_ = comm, main_ = main;
  for (auto& s : side_) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&pf_, cudaStreamNonBlocking));
  sides_.init(main, kEvents);
  if (l2pf_defaults.size() < 3) l2pf_defaults = {16, 16, 8, 3, 230};  // windows MiB …, delay µs, GB/s
  l2_.init(&sides_, pf_, std::move(l2pf_defaults));
  init_ = true;
}
void Program::destroy() {
  if (!init_) return;
  cudaStreamSynchronize(main_);
  l2_.destroy();
  sides_.destroy();
  for (auto& s : side_)
    if (s) cudaStreamSynchronize(s), cudaStreamDestroy(s), s = nullptr;
  if (pf_) cudaStreamSynchronize(pf_), cudaStreamDestroy(pf_), pf_ = nullptr;
  plans_.clear();
  init_ = false;
}

// ---- plans ----------------------------------------------------------------------------------------------------------
const Program::Plan& Program::plan(int M, const PMode& m0) {
  if (!init_) qlog::fail("program", "plan before init");
  if (insts_.empty()) flatten();
  PMode m = m0;
  const bool lanes = m.lanes && !m.lanes->empty();
  if (sync_mode()) m.sides = m.l2pf = false, m.cuts.clear();  // (lanes stay: the rows each call takes)
  std::vector<long> key{M, m.sides, m.l2pf, m.sp && lanes, m.nside, comm_ ? comm_->rank() : 0, long(m.cuts.size())};
  for (int c : m.cuts) key.push_back(c);
  key.push_back(lanes ? long(m.lanes->b.size()) : -1L);
  if (lanes)
    for (int x : m.lanes->b) key.push_back(x);
  if (lanes && m.wave > 0) key.push_back(-1000L - m.wave);  // (the wavefront order: its own plan; off — the key as before)
  key.push_back(long(std::hash<std::string>{}(patch::active())));  // (op gates; tests switch patches in-process)
  for (auto& p : plans_)
    if (p->key == key) return *p;
  if (plans_.size() >= 256) plans_.erase(plans_.begin());
  auto p = lanes ? build_lanes(M, m) : build_dec(M, m);
  p->key = std::move(key);
  plans_.push_back(std::move(p));
  return *plans_.back();
}

int Program::parts(const Plan& p) const { return int(p.parts.size()); }
long Program::key(const Plan& p) const {
  size_t h = 1469598103934665603ull;
  for (long x : p.key) h = (h ^ size_t(x)) * 1099511628211ull;
  return long(h & 0x7fffffffffffffffull);
}

// Decode / verify plan: side placement, then the items part by part.
std::unique_ptr<Program::Plan> Program::build_dec(int M, const PMode& m) {
  using It = Plan::Item;
  auto P = std::make_unique<Plan>();
  P->M = M;
  const int N = int(insts_.size()), nl = nlayers();
  std::vector<int> ps{0};  // each part's first instance
  for (int L : m.cuts)
    if (L > 0 && L < nl && layer_first_[L + 1] > ps.back()) ps.push_back(layer_first_[L + 1]);
  const int np = int(ps.size());
  ps.push_back(N);
  std::vector<int> part(N);
  for (int p = 0; p < np; p++)
    for (int i = ps[p]; i < ps[p + 1]; i++) part[i] = p;
  // side placement: fork after the last call it depends on, join before the first later call that conflicts
  const int ns = std::clamp(m.nside, 1, kMaxSides);
  std::vector<int> sid(N, 0), fork(N, -1), join(N, -1);  // join −1: at the end of the fork's part, −3: covered (P672)
  std::vector<int> busy(ns + 1, -1);                     // per side stream: where its last op is joined
  std::vector<int> last(ns + 1, -1);                     // per side stream: its last op (P672)
  std::vector<char> chained(N, 0);                       // P672: right behind its dependency on the same stream, no fork
  const bool chain_on = patch::on(patch::side_chain);
  for (int i = 0; i < N && m.sides; i++) {
    const POp& o = *insts_[i].op;
    if (!o.side || !o.run || o.coll.kind != PColl::kNone || (o.side_rows > 0 && M > o.side_rows) ||
        (o.gate && !patch::on(patch::Id(o.gate))))
      continue;
    int f = o.early ? 0 : std::max(layer_first_[insts_[i].layer + 1], ps[part[i]]);
    // P672 side_chain: the one side op it depends on that would be joined right here (its first later conflict is
    // this op) and is the last op of its stream — this op runs behind it on that stream (the stream's order is the
    // dependency): no join of it on main, no fork; its join is this op's (when that comes no later than its own next
    // conflict)
    int ch = -1, fm = f;
    bool chain_ok = chain_on;
    for (int j = 0; j < i; j++) {
      if (!conflict(i, j)) continue;
      if (!sid[j]) {
        fm = std::max(fm, j + 1);
        continue;
      }
      const int jj = join[j] >= 0 ? join[j] : ps[part[fork[j]] + 1];
      if (chain_on && jj == i && join[j] == i && last[sid[j]] == j && part[fork[j]] == part[i]) {
        if (ch < 0) ch = j;
        else chain_ok = false;
      } else {
        fm = std::max(fm, jj);
      }
    }
    if (ch >= 0 && (!chain_ok || fm > i)) fm = std::max(fm, i), ch = -1;  // (not chainable: as the base — joined here)
    f = std::max(fm, ch >= 0 ? fork[ch] : fm);
    if (f > i) continue;  // (a side op it depends on is joined only after it: stays on main)
    const int pe = ps[part[f] + 1];
    int g = -1;
    for (int j = i + 1; j < pe; j++)
      if (conflict(i, j)) {
        g = j;
        break;
      }
    int t = o.stream > 0 && o.stream <= ns ? o.stream : 0;
    if (ch >= 0) {
      t = sid[ch];
      chained[i] = fm <= fork[ch];  // its main inputs were ready at the dependency's fork: no fork of its own
      int h = -1;                   // the dependency's next conflict after this op
      for (int j = i + 1; j < pe; j++)
        if (conflict(ch, j)) {
          h = j;
          break;
        }
      join[ch] = h >= 0 && (g < 0 || h < g) ? h : -3;  // (−3: this op's join waits for it too)
    }
    if (!t)
      for (int q = 1; q <= ns && !t; q++)
        if (busy[q] <= f) t = q;
    if (!t) t = int(std::min_element(busy.begin() + 1, busy.end()) - busy.begin());
    busy[t] = std::max(busy[t], g >= 0 ? g : pe);
    last[t] = i;
    sid[i] = t, fork[i] = f, join[i] = g;
  }
  std::vector<std::vector<int>> forks_at(N + 1), joins_at(N + 1), end_joins(np);
  for (int i = 0; i < N; i++)
    if (sid[i]) {
      forks_at[fork[i]].push_back(i);
      if (join[i] >= 0) joins_at[join[i]].push_back(i);
      else if (join[i] == -1) end_joins[part[fork[i]]].push_back(i);
    }
  std::vector<char> con(N, 0);  // the collectives this plan issues (PColl::on)
  for (int i = 0; i < N; i++) {
    const PColl& c = insts_[i].op->coll;
    con[i] = c.kind != PColl::kNone && (!c.on || c.on());
  }
  std::vector<int> nxt(N + 1, -1);  // the next main call at or after a position
  for (int i = N - 1; i >= 0; i--) nxt[i] = !sid[i] && (insts_[i].op->run || con[i]) ? i : nxt[i + 1];
  auto pdl = [&](int i) { return i >= 0 && insts_[i].op->pdl && insts_[i].op->pdl(M); };
  std::vector<int> ev(N, -1);
  std::vector<char> evf(kEvents, 1);
  P->parts.resize(np);
  for (int p = 0; p < np; p++) {
    auto& it = P->parts[p];
    bool kern[kMaxSides + 1] = {};  // the side stream's last node in this part's capture is a kernel
    int layer = -2;
    auto wait = [&](int i) {
      it.push_back(It{It::kWait, i, 0, 0, -1, sid[i], ev[i]});
      evf[ev[i]] = 1;
    };
    for (int pos = ps[p]; pos < ps[p + 1]; pos++) {
      for (int i : joins_at[pos]) wait(i);
      for (int i : forks_at[pos]) {
        const int t = sid[i];
        if (!chained[i]) {
          if (kern[t] && pdl(i)) it.push_back(It{It::kCut, i, 0, 0, -1, t}), kern[t] = false;
          it.push_back(It{It::kFork, i, 0, 0, -1, t});
        }
        it.push_back(It{It::kRun, i, 0, M, -1, t});
        kern[t] = true;
        if (join[i] >= 0 && pdl(nxt[join[i]])) it.push_back(It{It::kCut, i, 0, 0, -1, t}), kern[t] = false;
        if (join[i] == -3) continue;  // (P672: a later op on this stream is joined for it — no event)
        const int e = int(std::find(evf.begin(), evf.end(), 1) - evf.begin());
        if (e >= kEvents) qlog::fail("program", "more than %d side ops outstanding", kEvents);
        evf[e] = 0, ev[i] = e;
        it.push_back(It{It::kMark, i, 0, 0, -1, t, e});
      }
      if (sid[pos]) continue;
      const Inst& in = insts_[pos];
      if (in.layer != layer) it.push_back(It{It::kLayer, pos, 0, 0, -1, 0, in.layer}), layer = in.layer;
      if (in.op->run) it.push_back(It{It::kRun, pos, 0, M, -1, 0});
      if (!con[pos]) continue;
      if (m.l2pf) {  // the weights read next, up to the second collective after this one, inside this part (a side
        std::vector<L2Range> r, w;  // op's too when it forks after this collective; one running already reads its own)
        int seen = 0;
        for (int j = pos + 1; j < ps[p + 1] && seen < 2 && int(r.size()) < kL2pfMax; j++) {
          if (sid[j] && fork[j] <= pos) continue;
          if (insts_[j].op->weights) {
            w.clear();
            insts_[j].op->weights(insts_[j].layer, w);
            for (const L2Range& x : w)
              if (x.p && x.bytes && int(r.size()) < kL2pfMax) r.push_back(x);
          }
          if (con[j]) seen++;
        }
        if (!r.empty()) {
          P->pf.push_back(std::move(r));
          it.push_back(It{It::kPf, pos, 0, 0, -1, 0, int(P->pf.size()) - 1, in.op->coll.window});
        }
      }
      it.push_back(It{It::kColl, pos, 0, M, -1, 0, -1, 0});
    }
    for (int i : end_joins[p]) wait(i);
    it.push_back(It{It::kEnd});
  }
  return P;
}

// Lanes plan (one prefill sequence): SP analysis, segments, then lane by lane with tickets joined where touched.
std::unique_ptr<Program::Plan> Program::build_lanes(int M, const PMode& m) {
  using It = Plan::Item;
  auto P = std::make_unique<Plan>();
  P->M = M, P->lanes = true;
  P->parts.resize(1);
  auto& it = P->parts[0];
  const Lanes& Ln = *m.lanes;
  const int N = int(insts_.size()), nln = Ln.n(), rank = comm_ ? comm_->rank() : 0;
  const int world = comm_ ? comm_->world() : 1, K = nlayers() + 3;
  const bool sp = m.sp && world >= 2 && Ln.even(world);
  // P673 whole_lanes: a kWhole op's all-reduce (e.g. the experts' output) issued lane by lane — a reduce-scatter like the lanes' when
  // only SP ops read it — so each lane's next calls wait for that lane's rows only
  const bool whole_lanes = patch::on(patch::whole_lanes);
  // kWhole ops that run as one call at this M (POp::whole_rows: lane by lane above it; POp::by_lane: lane by lane
  // while its patch is on)
  auto whole = [&](int i) {
    const POp& o = *insts_[i].op;
    const int wr = o.whole_rows_at ? o.whole_rows_at() : o.whole_rows;
    return o.rows == Rows::kWhole && (wr <= 0 || M <= wr) && !(o.by_lane && patch::on(patch::Id(o.by_lane)));
  };
  // which ops run sequence parallel
  std::vector<char> spon(N, 0);
  for (int i = 0; i < N && sp; i++) {
    const POp& o = *insts_[i].op;
    bool ok = o.rows == Rows::kRep && o.sp && !o.causal && o.run && o.coll.kind == PColl::kNone;
    for (int k : insts_[i].wk) {
      const Buf& b = bufs_[k / K];
      if (b.persist || b.row <= 0 || b.per_layer) ok = false;
    }
    spon[i] = ok;
  }
  // buffer states (own half only / full), the gathers after runs of SP ops, the all-reduces that become reduce-scatters
  std::map<int, int> half, lastw;
  std::vector<std::vector<int>> gat(N);
  std::vector<char> rs(N, 0), xch(N, 0);
  for (int i = 0; i < N && sp; i++) {
    const Inst& in = insts_[i];
    if (!spon[i])
      for (int k : in.dk)
        if (half[k]) {
          int q = lastw[k];
          if (!spon[q]) qlog::fail("program", "%s: a half buffer from a non-SP op", in.op->name.c_str());
          while (q + 1 < i && spon[q + 1] && !insts_[q + 1].op->defer) q++;  // (a deferred op's lanes run later)
          if (!has(gat[q], k / K)) gat[q].push_back(k / K);
          half[k] = 0;
        }
    for (int k : in.wk) half[k] = spon[i], lastw[k] = i;
    if (in.op->coll.kind == PColl::kAllReduce && !in.op->coll.f32 && (!whole(i) || whole_lanes)) {
      const int k = bkey(in.op->coll.buf, in.layer);
      bool ok = true, any = false;
      for (int j = i + 1; j < N && ok; j++) {  // (a later all-reduce of the same buffer: its run writes it first)
        const bool rd = has(insts_[j].dk, k), wr = has(insts_[j].wk, k);
        if (rd) any = true, ok = spon[j];
        if (wr && !rd) break;
      }
      if (ok && any) rs[i] = 1, half[k] = 1, lastw[k] = i;
    }
    // PColl::xchg: a gather issued lane by lane whose written buffers (row buffers) only SP ops read before they are
    // written again — the same scan: an exchange, each rank holding the other ranks' pieces of its own SP rows only
    const PColl& gc = in.op->coll;
    if (gc.kind == PColl::kGather && gc.xchg && patch::on(patch::Id(gc.xchg)) && !gc.writes.empty() &&
        (!whole(i) || (whole_lanes && in.op->coll_lanes))) {
      bool ok = true;
      for (int b : gc.writes) {
        const int k = bkey(b, in.layer);
        bool any = false;
        if (bufs_[b].persist || bufs_[b].row <= 0 || bufs_[b].per_layer) ok = false;
        for (int j = i + 1; j < N && ok; j++) {
          const bool rd = has(insts_[j].dk, k), wr = has(insts_[j].wk, k);
          if (rd) any = true, ok = spon[j];
          if (wr && !rd) break;
        }
        ok = ok && any;
      }
      if (ok) {
        xch[i] = 1;
        for (int b : gc.writes) half[bkey(b, in.layer)] = 1, lastw[bkey(b, in.layer)] = i;
      }
    }
  }
  // segments: end at every collective, SP gather and kWhole op
  std::vector<char> end(N, 0);
  for (int i = 0; i < N; i++) {
    const POp& o = *insts_[i].op;
    if (whole(i)) {
      end[i] = 1;
      if (i) end[i - 1] = 1;
    }
    if (o.coll.kind != PColl::kNone || !gat[i].empty() || o.seg_end) end[i] = 1;
  }
  end[N - 1] = 1;
  // deferred lanes: valid when nothing from the op up to the next kWhole op conflicts with it
  std::vector<int> defer(N, 0);
  for (int i = 0; i < N; i++) {
    const POp& o = *insts_[i].op;
    if (o.defer <= 0 || whole(i)) continue;
    int w = i + 1;
    while (w < N && !whole(w)) w++;
    bool ok = w < N;
    for (int j = i + 1; j <= w && ok; j++) ok = !conflict(i, j);
    if (ok) defer[i] = std::min(o.defer, nln);
  }
  // emission
  struct TEnt {
    int slot, key;
    std::vector<Range> rd, wr;
  };
  std::vector<TEnt> out;
  int layer = -2;
  auto lane = [&](int k) { return Range{Ln.off(k), Ln.off(k) + Ln.rows(k)}; };
  auto own = [&](int k) {
    return Range{int(Ln.own(k, rank, world)), int(Ln.own(k, rank, world)) + Ln.part(k, world)};
  };
  // the other ranks' SP rows of lane k: before and after this rank's (world 2: the peer's part, one range)
  auto others = [&](int k) {
    std::vector<Range> v;
    const Range o = own(k), l = lane(k);
    if (l.first < o.first) v.push_back(Range{l.first, o.first});
    if (o.second < l.second) v.push_back(Range{o.second, l.second});
    return v;
  };
  auto joins = [&](int i, Range x, bool whole) {
    const Inst& in = insts_[i];
    std::set<int> js;
    for (const TEnt& e : out) {
      const Buf& b = bufs_[e.key / K];
      const bool all = whole || b.row <= 0;
      const Range need = all ? Range{0, M} : in.op->causal ? Range{0, x.second} : x;
      const Range wr = all ? Range{0, M} : x;
      if (has(in.rk, e.key) && hit(e.wr, need)) js.insert(e.slot);
      if (has(in.wk, e.key) && (hit(e.wr, wr) || hit(e.rd, wr))) js.insert(e.slot);
    }
    for (int s : js) {
      it.push_back(It{It::kJoin, i, 0, 0, -1, 0, s});
      out.erase(std::remove_if(out.begin(), out.end(), [&](const TEnt& e) { return e.slot == s; }), out.end());
    }
  };
  auto setlayer = [&](int i) {
    if (insts_[i].layer != layer) it.push_back(It{It::kLayer, i, 0, 0, -1, 0, insts_[i].layer}), layer = insts_[i].layer;
  };
  auto run = [&](int i, Range x, int k, bool whole) {
    joins(i, x, whole);
    setlayer(i);
    it.push_back(It{It::kRun, i, x.first, x.second - x.first, k, 0});
  };
  auto coll = [&](int i, Range x, int k, bool whole) {
    const POp& o = *insts_[i].op;
    joins(i, x, whole);
    setlayer(i);
    const int slot = P->tickets++;
    // (an exchange writes only this rank's SP rows of the lane; its entry below keeps the gather's — the lane: the
    // same joins, its readers are SP calls on those rows)
    it.push_back(It{It::kColl, i, x.first, x.second - x.first, k, 0, slot, rs[i] ? 1 : xch[i] && k >= 0 ? 2 : 0});
    auto add = [&](int b, std::vector<Range> rd, std::vector<Range> wr) {
      out.push_back(TEnt{slot, bkey(b, insts_[i].layer), std::move(rd), std::move(wr)});
    };
    if (o.coll.kind == PColl::kAllReduce) {
      if (rs[i]) add(o.coll.buf, {x}, {own(k)});
      else add(o.coll.buf, {x}, {x});
    }
    for (int b : o.coll.reads) add(b, {x}, {});
    for (int b : o.coll.writes) add(b, {}, {x});
  };
  auto gather = [&](int i, int k) {  // the SP gather after the run of SP ops ending at i, lane k
    const auto& g = gat[i];
    for (size_t a = 0; a < g.size(); a += kAgMaxPieces) {
      std::vector<int> set(g.begin() + a, g.begin() + std::min(g.size(), a + kAgMaxPieces));
      int si = -1;
      for (int q = 0; q < int(P->sp.size()) && si < 0; q++)
        if (P->sp[q] == set) si = q;
      if (si < 0) P->sp.push_back(set), si = int(P->sp.size()) - 1;
      const int slot = P->tickets++;
      for (int b : set) {  // (writers of a gathered buffer's own rows join first: the gather reads them)
        const int key = bkey(b, insts_[i].layer);
        std::set<int> js;
        for (const TEnt& e : out)
          if (e.key == key && hit(e.wr, lane(k))) js.insert(e.slot);
        for (int s : js) {
          it.push_back(It{It::kJoin, i, 0, 0, -1, 0, s});
          out.erase(std::remove_if(out.begin(), out.end(), [&](const TEnt& e) { return e.slot == s; }), out.end());
        }
      }
      it.push_back(It{It::kGather, i, lane(k).first, Ln.rows(k), k, 0, slot, si});
      for (int b : set) out.push_back(TEnt{slot, bkey(b, insts_[i].layer), {own(k)}, others(k)});
    }
  };
  auto emit = [&](int i, int k) {
    const Inst& in = insts_[i];
    const POp& o = *in.op;
    if (o.run) {
      if (spon[i]) {
        run(i, own(k), k, false);
      } else {
        bool split = sp && o.own_first && !o.causal;
        if (split) {  // a gather of its reads outstanding on the other ranks' rows of this lane only
          split = false;
          for (const TEnt& e : out)
            for (const Range& r : others(k))
              if (has(in.rk, e.key) && hit(e.wr, r) && !hit(e.wr, own(k))) split = true;
        }
        if (split) {
          run(i, own(k), k, false);
          for (const Range& r : others(k)) run(i, r, k, false);
        }
        else run(i, lane(k), k, false);
      }
    }
    if (o.coll.kind != PColl::kNone) coll(i, lane(k), k, false);
    if (!gat[i].empty()) gather(i, k);
  };
  // P673: a kWhole op's collective lane by lane (each its own ticket); a gather / custom collective only with the op's
  // coll_lanes
  auto lane_coll = [&](int a) {
    const PColl& c = insts_[a].op->coll;
    return whole_lanes && (c.kind == PColl::kAllReduce || (insts_[a].op->coll_lanes && c.kind != PColl::kNone));
  };
  auto whole_run = [&](int a) {  // a kWhole op's call over every row (+ its collective when that is one call too)
    const Range all{0, M};
    if (insts_[a].op->run) run(a, all, -1, true);
    if (!lane_coll(a) && insts_[a].op->coll.kind != PColl::kNone) coll(a, all, -1, true);
  };
  // PMode::wave (the wavefront order, below): the phase-major order is first recorded as acts — 0 emit(op, lane),
  // 1 a kWhole op's whole call (a barrier), 2 its collective of one lane — then reordered; wave 0 emits as it goes
  const int lag = std::max(0, m.wave);
  struct Act {
    uint8_t kind;
    int i, k;
  };
  std::vector<Act> acts;
  auto put = [&](int i, int k) {
    if (lag) acts.push_back(Act{0, i, k});
    else emit(i, k);
  };
  std::vector<std::pair<int, int>> later;  // deferred (op, lane)
  std::vector<char> done(N, 0);            // hoisted (emitted already)
  for (int a = 0; a < N;) {
    int e = a;
    while (!end[e]) e++;
    if (whole(a) && (a == 0 || !whole(a - 1))) {
      // a run of kWhole ops: first the `hoist` ops after it up to the next kWhole op, lane by lane, each where nothing
      // from the run's start up to it (but the ops hoisted with it) conflicts with it
      int w = a;
      while (w < N && whole(w)) w++;
      std::vector<int> h;
      for (int j = w; j < N && !whole(j); j++) {
        if (!insts_[j].op->hoist) continue;
        bool ok = true;
        for (int q = a; q < j && ok; q++) ok = has(h, q) || !conflict(j, q);
        if (ok) h.push_back(j);
      }
      for (int k = 0; k < nln; k++)
        for (int j : h) put(j, k);
      for (int j : h) done[j] = 1;
    }
    if (whole(a)) {
      if (lag) {
        acts.push_back(Act{1, a, -1});
        if (lane_coll(a))
          for (int k = 0; k < nln; k++) acts.push_back(Act{2, a, k});
      } else {
        whole_run(a);
        if (lane_coll(a))
          for (int k = 0; k < nln; k++) coll(a, lane(k), k, false);
      }
      for (auto [i, k] : later) put(i, k);
      later.clear();
    } else {
      for (int k = 0; k < nln; k++)
        for (int i = a; i <= e; i++) {
          if (done[i]) continue;
          if (defer[i] && k >= nln - defer[i]) later.push_back({i, k});
          else put(i, k);
        }
    }
    a = e + 1;
  }
  for (auto [i, k] : later) put(i, k);  // (no kWhole op came: cannot happen, defer needs one)
  if (lag) {
    // The wavefront order (PMode::wave = lag): the acts in units — a lane's ops of one segment (with their collectives
    // and SP gathers), a kWhole call (a barrier: nothing moves across it), a kWhole op's collective of one lane — and
    // between two barriers the units re-listed so lane k runs `lag` segments behind lane k − 1: unit (phase p, lane k)
    // at priority p + lag · k (a kWhole op's lane collectives at their phase + ½: lane k's is posted after lane k − 1's
    // consumer, so lane 0's next ops start after the first quarter of the transfer), ties to the lower lane, then the
    // phase-major order. A unit goes only after every earlier unit (phase-major) of its lane and every earlier unit that
    // touches a buffer it touches, one of them writing, on intersecting rows (a lane's rows; a causal read: every row
    // up to its lane's end; a flat buffer: all) — so the reorder moves independent lanes' calls only: the same calls,
    // the same operands, the same bits. Tickets and joins as above (a collective posted right after its producer,
    // joined where a call first needs its rows). Every rank derives the same order (lane rows, not the SP parts).
    std::vector<int> segid(N);
    for (int i = 0, s = 0; i < N; i++) segid[i] = s, s += end[i] ? 1 : 0;
    struct Acc {
      int key;
      Range r;
      bool w;
    };
    struct Unit {
      int kind, k, group;
      size_t a0, a1;  // its acts [a0, a1)
      std::vector<Acc> acc;
    };
    std::vector<Unit> units;
    for (size_t q = 0; q < acts.size();) {
      size_t r = q + 1;
      if (acts[q].kind == 0)
        while (r < acts.size() && acts[r].kind == 0 && acts[r].k == acts[q].k && segid[acts[r].i] == segid[acts[q].i])
          r++;
      Unit u{acts[q].kind, acts[q].k, acts[q].kind == 2 ? -1 - acts[q].i : segid[acts[q].i], q, r, {}};
      if (u.kind != 1) {
        const Range L = lane(u.k), C{0, L.second}, A{0, M};
        auto rng = [&](int key, Range x) { return bufs_[key / K].row <= 0 ? A : x; };
        for (size_t j = q; j < r; j++) {
          const Inst& in = insts_[acts[j].i];
          const POp& o = *in.op;
          if (u.kind == 2) {  // the collective only (its op's call ran as the barrier)
            std::vector<int> rd(o.coll.reads.begin(), o.coll.reads.end()), wr(o.coll.writes.begin(), o.coll.writes.end());
            if (o.coll.kind == PColl::kAllReduce) rd.push_back(o.coll.buf), wr.push_back(o.coll.buf);
            for (int b : rd) u.acc.push_back(Acc{bkey(b, in.layer), rng(bkey(b, in.layer), L), false});
            for (int b : wr) u.acc.push_back(Acc{bkey(b, in.layer), rng(bkey(b, in.layer), L), true});
            continue;
          }
          for (int key : in.rk) u.acc.push_back(Acc{key, rng(key, o.causal ? C : L), false});
          for (int key : in.wk) u.acc.push_back(Acc{key, rng(key, L), true});
          for (int b : gat[acts[j].i]) {  // (its SP gather: this rank's rows read, the others' written)
            const int key = bkey(b, in.layer);
            u.acc.push_back(Acc{key, rng(key, L), true});
          }
        }
      }
      units.push_back(std::move(u));
      q = r;
    }
    auto meet = [](Range x, Range y) { return x.first < y.second && y.first < x.second && x.first < x.second && y.first < y.second; };
    auto clash = [&](const Unit& x, const Unit& y) {
      for (const Acc& p : x.acc)
        for (const Acc& q : y.acc)
          if (p.key == q.key && (p.w || q.w) && meet(p.r, q.r)) return true;
      return false;
    };
    auto perform = [&](const Unit& u) {
      for (size_t j = u.a0; j < u.a1; j++) {
        const Act& x = acts[j];
        if (x.kind == 0) emit(x.i, x.k);
        else if (x.kind == 1) whole_run(x.i);
        else coll(x.i, lane(x.k), x.k, false);
      }
    };
    for (size_t w0 = 0; w0 < units.size();) {
      if (units[w0].kind == 1) {
        perform(units[w0++]);
        continue;
      }
      size_t w1 = w0;
      while (w1 < units.size() && units[w1].kind != 1) w1++;
      const int n = int(w1 - w0);
      std::vector<double> pri(n);
      {
        std::map<int, int> phase;  // a group's place among the window's groups (first appearance)
        for (int x = 0; x < n; x++) {
          const Unit& u = units[w0 + x];
          const int ph = phase.emplace(u.group, int(phase.size())).first->second;
          pri[x] = ph + double(lag) * u.k + (u.kind == 2 ? 0.5 : 0.0);
        }
      }
      std::vector<int> need(n, 0);
      std::vector<std::vector<int>> next(n);
      for (int y = 0; y < n; y++)
        for (int x = 0; x < y; x++)
          if (units[w0 + x].k == units[w0 + y].k || clash(units[w0 + x], units[w0 + y])) next[x].push_back(y), need[y]++;
      std::vector<char> gone(n, 0);
      for (int left = n; left > 0; left--) {
        int best = -1;
        for (int x = 0; x < n; x++) {
          if (gone[x] || need[x]) continue;
          if (best < 0 || pri[x] < pri[best] || (pri[x] == pri[best] && units[w0 + x].k < units[w0 + best].k)) best = x;
        }
        if (best < 0) qlog::fail("program", "wave: no unit ready (a dependency cycle)");  // (cannot: edges go forward)
        gone[best] = 1;
        perform(units[w0 + best]);
        for (int y : next[best]) need[y]--;
      }
      w0 = w1;
    }
  }
  std::set<int> left;
  for (const TEnt& e : out) left.insert(e.slot);
  for (int s : left) it.push_back(It{It::kJoin, -1, 0, 0, -1, 0, s});
  it.push_back(It{It::kEnd});
  return P;
}

// ---- execution ------------------------------------------------------------------------------------------------------
void Program::exec(const Plan& P, int part) {
  using It = Plan::Item;
  std::vector<int> tk(size_t(P.tickets), -1);
  const int rank = comm_ ? comm_->rank() : 0, world = comm_ ? comm_->world() : 1;
  const int p0 = part < 0 ? 0 : part, p1 = part < 0 ? int(P.parts.size()) : part + 1;
  // XX_OP_TRACE (measurement, dev; default off: nothing recorded): each call's start and end as points of its stream in
  // the collectives' trace (Comm::mark: recorded only while XX_COMM_TRACE names a window), coded
  // ((layer + 2) · 100 + lane + 1) · 10 + (0 start, 1 end), the op's name as the point's text
  const char* ot = std::getenv(PLUS_ENV("OP_TRACE"));
  const bool optr = comm_ && ot && *ot && *ot != '0';
  for (int p = p0; p < p1; p++)
    for (const It& x : P.parts.at(p)) switch (x.k) {
        case It::kLayer: chk_layer(x.a); break;
        case It::kRun: {
          const Inst& in = insts_[x.inst];
          const PCtx c{side(x.sid), x.sid, in.layer, x.r0, x.n, x.lane, rank};
          const int code = ((in.layer + 2) * 100 + x.lane + 1) * 10;
          if (optr) comm_->mark(in.op->name.c_str(), code, c.s);
          in.op->run(c);
          if (optr) comm_->mark(in.op->name.c_str(), code + 1, c.s);
          chk_op(c.s, in.op->name.c_str(), in.line, false);
          break;
        }
        case It::kColl: {
          const Inst& in = insts_[x.inst];
          const POp& o = *in.op;
          const PCtx c{main_, 0, in.layer, x.r0, x.n, x.lane, rank};
          const bool async = x.a >= 0;
          int t = -1;
          if (!comm_) qlog::fail("program", "%s: a collective without a comm", o.name.c_str());
          // (XX_OP_TRACE: the plan collective after the op as points of the main stream, codes + 2 / + 3 — a plain one
          // runs there, so its wait and transfer lie between them; an asynchronous one's are in its own trace record)
          const int code = ((in.layer + 2) * 100 + x.lane + 1) * 10;
          if (optr) comm_->mark(o.name.c_str(), code + 2, main_);
          if (o.coll.kind == PColl::kAllReduce) {
            const Buf& b = bufs_[o.coll.buf];
            uint8_t* q = static_cast<uint8_t*>(b.p) + size_t(x.r0) * b.row;
            if (x.b) t = comm_->reduce_scatter(reinterpret_cast<bf16*>(q), size_t((x.n + world - 1) / world) * b.row / 2,
                                               main_, async);
            else t = comm_->all_reduce(q, size_t(x.n) * b.row / (o.coll.f32 ? 4 : 2), o.coll.f32, main_, async);
          } else if (o.coll.kind == PColl::kGather) {
            AgPiece pc[kAgMaxPieces];
            const int np = o.coll.pieces(c, pc);
            t = x.b == 2 ? comm_->exchange_rows(pc, np, x.n, main_, async) : comm_->gather_rows(pc, np, x.n, main_, async);
          } else {
            t = o.coll.custom(c, *comm_, async);
          }
          if (async) tk[x.a] = t;
          else if (t >= 0) comm_->join(t, main_);
          if (optr) comm_->mark(o.name.c_str(), code + 3, main_);
          chk_op(main_, in.cname.c_str(), in.line, true);
          break;
        }
        case It::kGather: {
          AgPiece pc[kAgMaxPieces];
          int np = 0;
          const int h = (x.n + world - 1) / world;  // (Lanes::part)
          for (int b : P.sp[x.b]) {
            const Buf& B = bufs_[b];
            uint8_t* base = static_cast<uint8_t*>(B.p) + size_t(x.r0) * B.row;
            pc[np++] = AgPiece{base + size_t(rank) * h * B.row, base, B.row, B.row, 0, (long long)h * B.row, int(B.row)};
          }
          tk[x.a] = comm_->gather_rows(pc, np, h, main_, true);
          break;
        }
        case It::kJoin:
          comm_->join(tk[x.a], main_), tk[x.a] = -1;
          break;
        case It::kFork: sides_.fork(side(x.sid)); break;
        case It::kMark: sides_.mark(side(x.sid), x.a); break;
        case It::kWait: sides_.wait(x.a); break;
        case It::kCut: sides_.cut(side(x.sid)); break;
        case It::kPf: l2_.issue(P.pf[x.a].data(), int(P.pf[x.a].size()), x.b); break;
        case It::kEnd: l2_.join(); break;
      }
}

void Program::run(const Plan& p, GraphCache* g, std::vector<long> k, size_t cap) {
  if (!g || p.lanes) return exec(p, -1);
  k.push_back(key(p));
  g->run(k, parts(p), cap, main_, [&] { exec(p, -1); }, [&](int q) { exec(p, q); });
}

// ---- reading --------------------------------------------------------------------------------------------------------
std::string Program::table() const {
  std::ostringstream o;
  o << "layer\tkind\top\trows\tcausal\tcoll\tside\tsp\tweight_bytes\n";
  std::vector<L2Range> w;
  auto line = [&](const POp& op, int layer, const std::string& kind) {
    w.clear();
    if (op.weights) op.weights(layer, w);
    size_t b = 0;
    for (const L2Range& x : w) b += x.bytes;
    o << layer << '\t' << kind << '\t' << op.name << '\t' << rows_name(op.rows) << '\t' << int(op.causal) << '\t'
      << coll_name(op.coll.kind) << '\t' << int(op.side) << '\t' << int(op.rows == Rows::kRep && op.sp) << '\t' << b
      << '\n';
  };
  for (const POp& op : pre_) line(op, -1, "pre");
  for (int L = 0; L < nlayers(); L++)
    for (const POp& op : kinds_[layer_kind_[L]]) line(op, L, kind_name_[layer_kind_[L]]);
  for (const POp& op : post_) line(op, nlayers(), "post");
  return o.str();
}

std::string Program::describe(const Plan& P) const {
  using It = Plan::Item;
  std::ostringstream o;
  auto nm = [&](int i) { return i >= 0 ? insts_[i].op->name : std::string("-"); };
  for (size_t p = 0; p < P.parts.size(); p++) {
    o << "part " << p << '\n';
    for (const It& x : P.parts[p]) {
      switch (x.k) {
        case It::kLayer: o << "layer " << x.a; break;
        case It::kRun: o << "  run " << nm(x.inst) << " [" << x.r0 << ',' << x.r0 + x.n << ") s" << x.sid
                         << (x.lane >= 0 ? " lane " + std::to_string(x.lane) : std::string()); break;
        case It::kColl: o << "  coll " << nm(x.inst) << (x.b == 1 ? " reduce-scatter" : x.b == 2 ? " exchange" : "") << " [" << x.r0 << ','
                          << x.r0 + x.n << ')' << (x.a >= 0 ? " ticket " + std::to_string(x.a) : " plain"); break;
        case It::kGather: o << "  sp gather lane " << x.lane << " ticket " << x.a; break;
        case It::kJoin: o << "  join ticket " << x.a; break;
        case It::kFork: o << "  fork s" << x.sid << " (" << nm(x.inst) << ')'; break;
        case It::kMark: o << "  mark s" << x.sid << " e" << x.a; break;
        case It::kWait: o << "  wait e" << x.a << " (" << nm(x.inst) << ')'; break;
        case It::kCut: o << "  cut s" << x.sid; break;
        case It::kPf: o << "  l2pf window " << x.b << ", " << P.pf[x.a].size() << " ranges"; break;
        case It::kEnd: o << "end"; break;
      }
      o << '\n';
    }
  }
  return o.str();
}

Program::Count Program::count(const Plan& P) const {
  using It = Plan::Item;
  Count c{};
  c.parts = int(P.parts.size());
  for (const auto& part : P.parts)
    for (const It& x : part) switch (x.k) {
        case It::kRun: c.runs++, c.side_runs += x.sid > 0; break;
        case It::kColl: c.colls++, c.async += x.a >= 0, c.rs += x.b == 1, c.xchg += x.b == 2; break;
        case It::kGather: c.gathers++; break;
        case It::kJoin: c.joins++; break;
        case It::kFork: c.forks++; break;
        case It::kWait: c.waits++; break;
        case It::kCut: c.cuts++; break;
        case It::kPf: c.prefetch++; break;
        default: break;
      }
  return c;
}

std::vector<int> Program::auto_cuts(int first, double grow) const {
  const int nl = nlayers();
  if (const char* e = std::getenv(PLUS_ENV("GRAPH_SPLIT")); e && *e) return parse_cuts(e, nl);
  std::vector<int> c;
  double w = std::max(1, first);
  for (int L = int(w); L < nl; w *= std::max(1.0, grow), L += std::max(1, int(w))) c.push_back(L);
  return c;
}

}  // namespace PLUS_NS
