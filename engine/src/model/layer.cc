// layer.cc — ERNIE 5.5 Flash's op tables on the frame (core/program.h). Each op's body is the kernel calls of
// model.cc's attention / FFN functions in the reference's order; the frame derives the lanes, sequence parallel and
// collective tickets from what the ops read and write.
//   prog_     decode / verify / draft-source steps (the eager plan: every call over the step's rows), prompt chunks in
//             one call, and prefill lanes without P261 sp_resid
//   prog_sp_  prefill lanes with P261 (built when it is on at load): the replicated per-row work on this rank's half of
//             each lane; P703 a2a_attn (the attention's output side on the row owner), P704 a2a_sched (gates and ring /
//             state writes before the exchanges' joins), P4101 dsa_sel_ahead (the DSA selection its own op: every
//             lane's records exchange before the first lane's attention), P706 sp_shared / P705 sp_late_shared (the
//             shared expert: SP on both halves, or this rank's half; the last 2 lanes after the experts)
//   prog_spt_ prog_sp_ with P4102 last_trim's last layer (a step takes it when its kept rows allow: model.cc step())
// Buffers that no collective, SP gather or ticket touches (per-call scratch: t2_ / t4_ / xq_ / oq_ …, the caches'
// pointers) are not named; ops on them keep the stream order of the plan.
#include <algorithm>
#include <string>
#include <vector>

#include "core/log.h"
#include "model/layer.h"
#include "model/patches.h"

namespace e55 {

namespace {
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  return o;
}
void ar(POp& o, int buf, bool f32 = false) { o.coll.kind = PColl::kAllReduce, o.coll.buf = buf, o.coll.f32 = f32; }
}  // namespace

void Engine::build_program() {
  pc_ = std::make_unique<CommP>(*comm_);
  const size_t MR = c_.max_rows;
  const bool sched = a2a_w_ && patch::on(patch::a2a_sched);  // P704
  // ---- the buffers (row bytes: the strides the ops and the collectives use; one memory may carry several names)
  struct B {
    int R, INP, MH, AOUT, FOUT, ZH, ZD, O, KV, PART, T1H, CKV, SPQ, KW, QRX, VQ, LSE, VRX, LRX, CAND, G, SPXQ, SPXS, QF4,
        QS, IDS, MW, RT, PL, PS;
  };
  auto bufs = [&](Program& p) {
    B b;
    b.R = p.buf("R", R_, long(kHcDim) * 2), b.INP = p.buf("inp", inp_, kHidden * 2);
    b.MH = p.buf("mhc", post_, 4 * 4);  // (post_, comb_: written and read by the mHC ops alone; no collective moves it)
    b.AOUT = p.buf("aout", aout_, kHidden * 2), b.FOUT = p.buf("fout", fout_, kHidden * 2);
    b.ZH = p.buf("z.hca", zp_, long(kVhaRank) * kHeadDim * 4), b.ZD = p.buf("z.dsa", zp_, long(kVhaRank) * kMlaV * 4);
    b.O = p.buf("o", o_, 16384 * 2);
    b.KV = p.buf("kv", nullptr, 0, true, true);  // the layer's caches (rings, states, compressed / MLA / indexer rows)
    b.PART = p.buf("part", part_, 6144 * 2);     // one call: [latent ‖ shared] rows (ffn_bufs)
    b.T1H = p.buf("qkv.hca", t1_, 1536 * 2), b.CKV = p.buf("ckv", ckv_, 1024 * 4);
    b.SPQ = p.buf("qkv.dsa", spq_, 1600 * 2), b.KW = p.buf("kw", aout_, 192 * 2);
    b.QRX = p.buf("o.rx", q_, 16384 * 2);  // P703: the peer's heads of this rank's rows (HCA)
    b.VQ = p.buf("v", q_, 16384 * 2), b.LSE = p.buf("lse", lse_, 64 * 4);  // DSA prefill: V of all 64 heads, lse
    b.VRX = p.buf("v.rx", o_, 16384 * 2), b.LRX = p.buf("lse.rx", lse_rx_, 64 * 4);
    b.CAND = p.buf("cand", dcand_, 2L * kIdxTop * long(sizeof(DsaCand)));
    b.G = p.buf("gates", t3_, 16384 * 2);  // P704: this rank's packed gate rows
    b.SPXQ = p.buf("x8", spxq_, kHidden), b.SPXS = p.buf("x8s", spxs_, kHidden / 128);
    b.QF4 = p.buf("lat8", qf4_, kLatent), b.QS = p.buf("lat8s", qs_, kLatent / 32);
    b.IDS = p.buf("ids", d_moe_ids_, kTopK * 4), b.MW = p.buf("mw", mw_, kTopK * 4);
    b.RT = p.buf("route", sprt_, 80);  // SP: ids ‖ weights a row (the gather's rows: 16-byte multiples)
    b.PL = p.buf("lat", part_, kLatent * 2);
    b.PS = p.buf("shared", reinterpret_cast<bf16*>(part_) + MR * kLatent, kHidden * 2);
    return b;
  };
  auto L = [this](const PCtx& c) -> Layer& { return *L_[c.layer]; };
  // a layer's HCA / DSA index (is_dsa: every 7th layer from 7)
  auto hca_i = [](int layer) { return layer - layer / 7; };
  auto dsa_i = [](int layer) { return layer / 7 - 1; };

  // ---- the mHC, embedding and head ops (both tables)
  auto pre_ops = [&](const B& b) {
    std::vector<POp> v;
    if (emb_half_) {  // P702 embed_split: this rank's half's tokens, exchanged (the op's gather), then the pick
      POp o = op("embed", {}, {b.R}, Rows::kHeads);
      o.run = [this](const PCtx& c) { embed_rows(c.r0, c.n, c.s); };
      o.coll.kind = PColl::kGather, o.coll.reads = {b.R}, o.coll.writes = {b.R};
      o.coll.pieces = [this](const PCtx& c, AgPiece* pc) {
        bf16* E = R_ + size_t(c.r0) * kHcDim + 2 * kHidden;
        pc[0] = AgPiece{E + c.rank * kHidden, E, kHcDim * 2, kHcDim * 2, 0, kHidden * 2, kHidden * 2};
        return 1;
      };
      v.push_back(o);
      POp k = op("embed.pick", {b.R}, {b.R}, Rows::kRep);
      k.run = [this](const PCtx& c) { embed_pick(c.r0, c.n, c.s); }, k.sp = false;
      v.push_back(k);
    } else {
      POp o = op("embed", {}, {b.R}, Rows::kRep);
      o.run = [this](const PCtx& c) { embed_rows(c.r0, c.n, c.s); }, o.sp = false;
      v.push_back(o);
    }
    POp o = op("mhc.embed", {b.R}, {b.R, b.MH, b.INP}, Rows::kRep);
    o.run = [this](const PCtx& c) { mhc_embed(c.r0, c.n); };
    v.push_back(o);
    return v;
  };
  auto post_ops = [&]() {
    std::vector<POp> v;
    POp h = op("head", {}, {}, Rows::kWhole);  // (R_'s logit rows: from their owners inside, sp_rows — not an SP gather)
    h.run = [this](const PCtx&) { head(); };
    v.push_back(h);
    POp d = op("dsp.ctx", {}, {}, Rows::kWhole);  // DSpark: the context rows' aux (from their owners) → its KV rows
    d.run = [this](const PCtx&) {
      if (dsp_) dsp_step_end();
    };
    v.push_back(d);
    return v;
  };
  auto mhc_attn = [&](const B& b) {  // the attention's post + the FFN's pre
    POp o = op("mhc.attn", {b.AOUT, b.R, b.MH}, {b.R, b.MH, b.INP}, Rows::kRep);
    o.run = [this, L](const PCtx& c) {
      mhc_rows(&L(c).hf, aout_, c.r0, c.n);
      chk_stage(s_, "mhc_post_pre attn", __LINE__);
      if (!taps_.empty() && c.lane < 0) taps_mid(c.layer, c.n);
    };
    return o;
  };
  auto mhc_ffn = [&](const B& b) {  // the FFN's post + the next attention's pre (the last layer: the post)
    POp o = op("mhc.ffn", {b.FOUT, b.R, b.MH}, {b.R, b.MH, b.INP}, Rows::kRep);
    o.run = [this](const PCtx& c) {
      mhc_rows(c.layer + 1 < kLayers ? &L_[c.layer + 1]->ha : nullptr, fout_, c.r0, c.n);
      chk_stage(s_, "mhc_post_pre ffn", __LINE__);
      if (!taps_.empty() && c.lane < 0) taps_copy(c.layer, c.n);  // R_: the layer's output residual
    };
    return o;
  };
  auto dsp_aux_op = [&](const B& b) {  // DSpark: the stream means of R_ after layers 40–42 (its own buffer: not named)
    POp o = op("dsp.aux", {b.R}, {}, Rows::kRep);
    o.run = [this](const PCtx& c) {
      if (dsp_) dsp_aux_rows(c.layer, c.r0, c.n, c.s);
    };
    return o;
  };

  // ---- prog_: the base table
  {
    Program& p = prog_;
    const B b = bufs(p);
    auto make = [&](bool dsa, bool dense) {
      std::vector<POp> v;
      if (!dsa) {
        POp a = op("hca.a", {b.INP, b.KV}, {b.ZH, b.O, b.CKV, b.KV}, Rows::kHeads);
        a.run = [this, L, hca_i](const PCtx& c) { attn_hca_a(L(c), hca_i(c.layer), span(c.r0, c.n), false, false); };
        a.causal = true, ar(a, b.ZH, true);
        v.push_back(a);
        POp o = op("hca.b", {b.ZH, b.O, b.CKV, b.KV}, {b.AOUT, b.KV}, Rows::kHeads);
        o.run = [this, L, hca_i](const PCtx& c) { attn_hca_b(L(c), hca_i(c.layer), span(c.r0, c.n)); };
        ar(o, b.AOUT);
        v.push_back(o);
      } else {
        POp a = op("dsa.a", {b.INP, b.KV}, {b.ZD, b.CAND, b.KV}, Rows::kHeads);
        a.run = [this, L, dsa_i](const PCtx& c) {
          attn_dsa_a(L(c), dsa_i(c.layer), span(c.r0, c.n), false, false, 0, c.lane >= 0);
        };
        a.causal = true, ar(a, b.ZD, true);
        v.push_back(a);
        POp o = op("dsa.b", {b.ZD}, {b.AOUT}, Rows::kHeads);
        o.run = [this, L, dsa_i](const PCtx& c) { attn_dsa_b(L(c), dsa_i(c.layer), span(c.r0, c.n)); };
        ar(o, b.AOUT);
        v.push_back(o);
      }
      v.push_back(mhc_attn(b));
      if (dense) {
        POp f = op("dense", {b.INP}, {b.FOUT}, Rows::kCols);
        f.run = [this, L](const PCtx& c) { ffn_a(L(c), span(c.r0, c.n)); };
        ar(f, b.FOUT);
        v.push_back(f);
      } else {
        POp f = op("moe.a", {b.INP}, {b.PART, b.IDS, b.MW}, Rows::kWhole);  // (calls of ≤ 8192 rows)
        f.run = [this, L](const PCtx& c) {
          for (int o = c.r0; o < c.r0 + c.n; o += 8192) ffn_a(L(c), span(o, std::min(8192, c.r0 + c.n - o)));
          if (dsp_) dsp_count(c.layer, c.n);
        };
        ar(f, b.PART);
        v.push_back(f);
        POp g = op("moe.b", {b.PART}, {b.FOUT}, Rows::kRep);
        g.run = [this, L](const PCtx& c) { ffn_b(L(c), span(c.r0, c.n), false); };
        v.push_back(g);
      }
      v.push_back(mhc_ffn(b));
      v.push_back(dsp_aux_op(b));
      return v;
    };
    const int k_hd = p.kind("hca_dense", make(false, true)), k_hm = p.kind("hca_moe", make(false, false));
    const int k_dm = p.kind("dsa_moe", make(true, false));
    std::vector<int> kinds(kLayers);
    for (int l = 0; l < kLayers; l++) kinds[l] = is_dsa(l) ? k_dm : l == 0 ? k_hd : k_hm;
    p.layers(kinds);
    p.pre(pre_ops(b));
    p.post(post_ops());
    p.init(pc_.get(), s_, {});
  }

  // ---- prog_sp_: the prefill lanes' SP table; prog_spt_: the same with P4102 last_trim's last layer
  sp_tab_ = patch::on(patch::sp_resid) && patch::on(patch::hca_fuse);
  if (!sp_tab_) return;
  if (!is_dsa(kLayers - 1)) qlog::fail("program", "P4102: the last layer is not a DSA layer");
  const bool a2a_t = a2a_w_, shs = shw_;
  auto build_sp = [&](Program& p, bool trim) {
  const B b = bufs(p);
  auto make = [&](bool dsa, bool dense) {
    std::vector<POp> v;
    {  // the attention's replicated projections on this rank's rows (q_down + kv, the compressor / q_a + kv_a, the
       // indexer's k ‖ weights) — the frame gathers them for the attention core
      POp o = op("attn.front", {b.INP}, dsa ? std::vector<int>{b.SPQ, b.KW} : std::vector<int>{b.T1H, b.CKV}, Rows::kRep);
      o.run = [this, L](const PCtx& c) { attn_front(L(c), span(c.r0, c.n)); };
      v.push_back(o);
    }
    if (!dsa && a2a_t) {
      POp a = op("hca.core", {b.T1H, b.CKV, b.KV}, {b.O, b.ZH, b.KV}, Rows::kHeads);
      a.run = [this, L, hca_i](const PCtx& c) { attn_hca_a(L(c), hca_i(c.layer), span(c.r0, c.n), true, true); };
      a.causal = true;
      a.coll.kind = PColl::kCustom, a.coll.reads = {b.O}, a.coll.writes = {b.QRX};  // P703: o of the peer's rows to it
      a.coll.custom = [this](const PCtx& c, PComm&, bool async) { return a2a(o_, q_, 16384 * 2, c.lane, async); };
      v.push_back(a);
    } else if (!dsa) {
      POp a = op("hca.a", {b.T1H, b.CKV, b.KV}, {b.ZH, b.O, b.KV}, Rows::kHeads);
      a.run = [this, L, hca_i](const PCtx& c) { attn_hca_a(L(c), hca_i(c.layer), span(c.r0, c.n), true, false); };
      a.causal = true, ar(a, b.ZH, true);
      v.push_back(a);
      POp o = op("hca.b", {b.ZH, b.O, b.CKV, b.KV}, {b.AOUT, b.KV}, Rows::kHeads);
      o.run = [this, L, hca_i](const PCtx& c) { attn_hca_b(L(c), hca_i(c.layer), span(c.r0, c.n)); };
      ar(o, b.AOUT);  // (a reduce-scatter: only SP ops read it)
      v.push_back(o);
    } else {
      if (sel_split_) {  // P4101: the selection and its records' exchange (the op's collective) for every lane first
        POp s = op("dsa.sel", {b.SPQ, b.KW, b.KV}, {b.CAND, b.KV}, Rows::kHeads);
        s.run = [this, L, dsa_i](const PCtx& c) {
          attn_dsa_a(L(c), dsa_i(c.layer), span(c.r0, c.n), true, a2a_w_, 1, true);
        };
        s.causal = true;
        s.coll.kind = PColl::kCustom, s.coll.reads = {b.CAND}, s.coll.writes = {b.CAND};
        s.coll.custom = [this](const PCtx& c, PComm& pc, bool async) {
          if (span(c.r0, c.n).max_pos - kWindow + 1 <= kIdxTop) return -1;  // (no row selects: no records)
          constexpr long kRec = long(kIdxTop) * sizeof(DsaCand);
          DsaCand* cand = dcand_ + size_t(c.r0) * 2 * kIdxTop;
          const AgPiece pk{cand + c.rank * kIdxTop, cand, 2 * kRec, 2 * kRec, 0, kRec, int(kRec)};
          return pc.gather_rows(&pk, 1, c.n, c.s, async);
        };
        v.push_back(s);
      }
      const int phase = sel_split_ ? 2 : 0;
      POp a = op(a2a_t ? "dsa.core" : "dsa.a", {b.SPQ, b.KW, b.CAND, b.KV}, {b.VQ, b.LSE, b.ZD, b.CAND, b.KV},
                 Rows::kHeads);
      a.run = [this, L, dsa_i, phase](const PCtx& c) {
        attn_dsa_a(L(c), dsa_i(c.layer), span(c.r0, c.n), true, a2a_w_, phase, true);
      };
      a.causal = true;
      if (a2a_t) {  // P703: V and lse of the peer's rows to their owner
        a.coll.kind = PColl::kCustom, a.coll.reads = {b.VQ, b.LSE}, a.coll.writes = {b.VRX, b.LRX};
        a.coll.custom = [this](const PCtx& c, PComm&, bool async) { return a2a_dsa(c.lane, async); };
      } else {
        ar(a, b.ZD, true);
      }
      v.push_back(a);
      if (!a2a_t) {
        POp o = op("dsa.b", {b.ZD, b.VQ}, {b.AOUT}, Rows::kHeads);
        o.run = [this, L, dsa_i](const PCtx& c) { attn_dsa_b(L(c), dsa_i(c.layer), span(c.r0, c.n)); };
        ar(o, b.AOUT);
        v.push_back(o);
      }
    }
    if (a2a_t) {
      if (sched) {  // P704: every lane's ring / state writes and gates before the first exchange's join
        if (!dsa) {
          POp s = op("hca.state", {b.CKV, b.KV}, {b.KV}, Rows::kRep);
          s.run = [this, L, hca_i](const PCtx& c) {
            hca_post_state(d_meta_ + c.r0, rows_ + size_t(c.r0) * kKvRowBytes, ckv_ + size_t(c.r0) * 1024, L(c).h.ape,
                           c.n, hc_[hca_i(c.layer)], s_);
            chk_stage(s_, "hca_post", __LINE__);
            ci_hca(hca_i(c.layer), L(c).h.ape, c.r0, c.n);  // (server.checkpoint_inside)
          };
          s.sp = false;
          v.push_back(s);
        }
        POp g = op("attn.gate", {dsa ? b.SPQ : b.T1H}, {b.G}, Rows::kRep);
        g.run = [this, L, hca_i, dsa_i](const PCtx& c) {
          Layer& l = L(c);
          attn_gate(l, l.dsa ? dsa_i(c.layer) : hca_i(c.layer), span(c.r0, c.n), gates(l, c.lane));
        };
        g.seg_end = true;
        v.push_back(g);
      }
      std::vector<int> rd{b.O, b.ZH, b.ZD, b.QRX, b.VQ, b.VRX, b.LSE, b.LRX, b.CKV, b.KV};
      if (sched) rd.push_back(b.G);
      else rd.push_back(dsa ? b.SPQ : b.T1H);
      // (SP: this rank's rows. P704 off: the lane's ring / state writes first, on every rank — the layer's cache, not a
      // row buffer the frame splits)
      POp o = op("attn.own", rd, {b.AOUT}, Rows::kRep);
      o.run = [this, L, hca_i, dsa_i, sched](const PCtx& c) {
        Layer& l = L(c);
        attn_own(l, l.dsa ? dsa_i(c.layer) : hca_i(c.layer), c.lane, sched ? gates(l, c.lane) : nullptr);
      };
      v.push_back(o);
    }
    v.push_back(mhc_attn(b));
    {  // the FFN's per-row work on this rank's rows: its FP8 input copy; MoE: router + routing, fc1 + the latent's MXFP8
      std::vector<int> wr{b.SPXQ, b.SPXS};
      if (!dense) wr.insert(wr.end(), {b.IDS, b.MW, b.RT, b.QF4, b.QS});
      POp o = op("ffn.front", {b.INP}, wr, Rows::kRep);
      o.run = [this, L](const PCtx& c) { ffn_front(L(c), span(c.r0, c.n)); };
      v.push_back(o);
    }
    if (dense) {
      POp f = op("dense.tp", {b.SPXQ, b.SPXS}, {b.FOUT}, Rows::kWhole);
      f.run = [this, L](const PCtx& c) { ffn_dense_tp(L(c), c.r0, c.n); };
      ar(f, b.FOUT);  // (lane by lane, a reduce-scatter: P673)
      v.push_back(f);
    } else {
      POp r = op("route.peer", {b.RT}, {b.IDS, b.MW}, Rows::kRep);  // the peer's routing rows of the lane (gathered)
      r.run = [this](const PCtx& c) { route_peer(c.lane); };
      r.sp = false;
      v.push_back(r);
      if (shs) {  // P706: the shared expert on this rank's rows with both halves
        POp s = op("shared", {b.SPXQ, b.SPXS}, {b.PS}, Rows::kRep);
        s.run = [this, L](const PCtx& c) { ffn_shared(L(c), span(c.r0, c.n)); };
        s.defer = 2;  // lanes 0–1 before the experts, the last 2 after (cover for the latent reduce-scatters)
        v.push_back(s);
      } else {
        POp s = op("shared", {b.SPXQ, b.SPXS}, {b.PS}, Rows::kCols);
        s.run = [this, L](const PCtx& c) { ffn_shared_tp(L(c), span(c.r0, c.n)); };
        ar(s, b.PS);
        s.defer = patch::on(patch::sp_late_shared) ? 2 : 0;  // P705: the last 2 lanes' after the experts
        v.push_back(s);
      }
      POp e = op("moe.ex", {b.QF4, b.QS, b.IDS, b.MW}, {b.PL}, Rows::kWhole);
      e.run = [this, L](const PCtx& c) {
        ffn_experts(L(c), c.r0, c.n);
        if (dsp_) dsp_count(c.layer, c.n);
      };
      ar(e, b.PL);  // (lane by lane, a reduce-scatter: P673)
      v.push_back(e);
      POp g = op("ffn.b", {b.PL, b.PS}, {b.FOUT}, Rows::kRep);
      g.run = [this, L](const PCtx& c) { ffn_b(L(c), span(c.r0, c.n), true); };
      v.push_back(g);
    }
    v.push_back(mhc_ffn(b));
    v.push_back(dsp_aux_op(b));
    return v;
  };
  const int k_hd = p.kind("hca_dense", make(false, true)), k_hm = p.kind("hca_moe", make(false, false));
  const int k_dm = p.kind("dsa_moe", make(true, false));
  std::vector<int> kinds(kLayers);
  for (int l = 0; l < kLayers; l++) kinds[l] = is_dsa(l) ? k_dm : l == 0 ? k_hd : k_hm;
  if (trim) {
    // P4102 last_trim: the last layer as the SP front (its rows' q_a ‖ kv_a and the indexer's k ‖ weights, gathered by
    // the frame for the op after it, as for dsa.sel / dsa.core) and one op over the step (model.cc last_trim): the KV
    // rows of every row, the whole layer for the kept rows only (their collectives inside; nothing it touches is named:
    // the head and dsp.ctx after it are on the same stream, as after the base table's last op)
    POp f = op("attn.front", {b.INP}, {b.SPQ, b.KW}, Rows::kRep);
    f.run = [this, L](const PCtx& c) { attn_front(L(c), span(c.r0, c.n)); };
    POp t = op("last.trim", {b.SPQ, b.KW}, {}, Rows::kWhole);
    t.run = [this](const PCtx&) { last_trim(); };
    kinds[kLayers - 1] = p.kind("dsa_moe_trim", {f, t});
  }
  p.layers(kinds);
  p.pre(pre_ops(b));
  p.post(post_ops());
  p.init(pc_.get(), s_, {});
  };
  build_sp(prog_sp_, false);
  build_sp(prog_spt_, true);
}

}  // namespace e55
