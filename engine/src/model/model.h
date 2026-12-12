// model.h — one step of ERNIE 5.5 Flash on this rank (TP=2; docs/model.md, docs/design.md), kernels from src/kernels/*.
// A step takes M = Σ_b T_b rows: rows of sequence b are consecutive positions starting at the slot's history length
// (caches are positional; the caller continues a slot's sequence or resets it). Every rank makes the same calls in the
// same order (collectives in every layer). Output: fp32 logits [R, 201216] (multimax applied) on both ranks.
#pragma once
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cache.h"
#include "core/comm.h"
#include "core/common.h"
#include "core/kv_pool.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"
#include "core/stage.h"
#include "core/weights.h"
#include "kernels/attn/dsa.h"
#include "kernels/attn/hca.h"
#include "kernels/gemm/gemm.h"
#include "kernels/linear/linear.h"
#include "kernels/mhc/mhc.h"
#include "kernels/moe/moe.h"
#include "kernels/lp/lp.h"
#include "kernels/sample/sample.h"

namespace e55 {


struct EngineCfg {
  std::string model_dir, table;
  int rank = 0;
  std::string head_ip;   // the head's CX7 address (NCCL bootstrap)
  int port = 29611;
  int slots = 4;         // sequences with resident caches
  int ctx = 32768;       // tokens per slot (P125 kv_pool: per request at most — the address ranges; memory as it grows)
  int max_rows = 4096;   // M per step (prefill chunk)
  int logit_rows = 64;   // rows that can get logits in one step
  int pool_tokens = 0;   // P125: the pool at init holds every slot's first pool_tokens positions (0: ctx — what the
                         // per-slot caches took); kv_pool_init then sizes it to the room left
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  // ids / pos [M], slot [B], seq_start [B+1] (host). Returns device fp32 [R, 201216] (valid until the next step):
  // R = M if all_logits (M ≤ logit_rows), else the last row of each sequence (R = B); `rows` (non-empty) names the
  // logit rows instead (the gate).
  // gather = false (P800 sparse_wire): no logits all-gather — returns this rank's vocabulary half [R, kVocabHalf]
  // (ids rank·kVocabHalf …, multimax applied); then sparse_cands() for the sparse sampler or gather_logits() for the
  // full rows (both collectives: every rank calls them in the same order).
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows = {},
                    bool gather = true, bool prefill = false);  // prefill: the step's kind (core/step_kind.h), set by the caller
  // P800: both ranks' top-kSparseK records of the last step's rows (its half as it is now — penalties applied by the
  // caller go in): device [2][R][kSparseRec]
  const SparseCand* sparse_cands();
  // P800: the last step's full rows [R, kVocab] from the halves as they are now
  const float* gather_logits();
  int logit_rows_last() const { return last_rows_; }
  void reset(int slot);  // history 0 (P125: the slot's pool chunks go back)
  int history(int slot) const { return hist_.at(slot); }
  // Gate taps: rows (of the next steps, step-local indices) whose residual after every layer and sublayer outputs
  // are kept: resid [43][n][4][4096], attn / ffn [43][n][4096] (device bf16; filled by each step with taps on)
  void set_taps(const std::vector<int>& rows);
  const bf16* tap_resid() const { return tap_r_; }
  const bf16* tap_attn() const { return tap_a_; }
  const bf16* tap_ffn() const { return tap_f_; }
  const int* tap_route() const { return tap_route_; }  // [43][n][10] expert ids (layer 0: unset)
  // mid-layer state, so the gate can rebuild the fused mHC's unrounded fp32 residual exactly: the residual after the
  // attention post [43][n][4][4096] bf16 and the FFN pre's post [43][n][4] / comb [43][n][16] (fp32)
  const bf16* tap_mid() const { return tap_m_; }
  const float* tap_post() const { return tap_p_; }
  const float* tap_comb() const { return tap_c_; }
  cudaStream_t stream() const { return s_; }
  int rank() const { return c_.rank; }
  const EngineCfg& cfg() const { return c_; }

  // ---- the sequence caches (core/cache.h; P125 kv_pool, P146 prefix_ckpt) -------------------------------------------
  // Kinds: what grows with a sequence — the DSA MLA rows (656 B a position) and indexer rows (68 B), split by position
  // (256-token pages alternate between the ranks: dsa.h), the HCA compressed entries (584 B per 128 positions) — from
  // one KvPool of 2 MiB chunks (P125: mapped as a slot's positions grow, given back at reset; KvFull if the pool has
  // too few); fixed per slot: every HCA layer's window ring (128 × 584 B) and compressor state (128 × 4 KiB), the
  // draft's context ring (3 stages × 256 × 584 B). The kernels index the same [slot][rows][row] layouts (dsa.h, hca.h):
  // the same bytes, the same bits. A checkpoint (P146) holds the rings, states and the open compressed entry; the
  // server's n buffers are shared by all slots (iface 1).
  // kv_pool_init (both ranks, before the first request, after dspark_init and a warm-up of the serving paths so their
  // lazy allocations are already taken): every slot reset, then the pool grows (or shrinks) to its chunks + the room
  // left = min over both nodes of MemAvailable − reserve_gib, at most max_gib in all
  // (> 0) — the same chunk count on both ranks. Returns the chunk count (0: P125 off).
  size_t kv_pool_init(double reserve_gib, double max_gib);
  bool kv_pool() const { return pool_ != nullptr; }
  size_t kv_need(long tokens) const { return cache_->need(tokens); }  // chunks one sequence of `tokens` positions maps
  size_t kv_held(int slot) const { return cache_->held(slot); }
  size_t kv_sole(int slot) const { return cache_->sole(slot); }          // chunks only this slot maps
  size_t kv_shared(long q) const { return cache_->share_maps(q); }       // chunks a share at q maps from the holder
  size_t kv_copies(long q) const { return cache_->share_copies(q); }     // chunks it copies
  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … under the head, as the step's head op runs it
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  size_t kv_free() const { return cache_->free_chunks(); }
  size_t kv_total() const { return cache_->total_chunks(); }
  // both nodes' MemAvailable in GiB [rank0, rank1] (a collective: every rank calls it in the same order)
  std::vector<double> mem_free_gib();
  bool ckpt_on() const { return cache_->ckpt_on(); }
  void ckpt_init(int n) { cache_->ckpt_init(n, s_); }
  bool ckpt_save(int slot, int id) { return cache_->ckpt_save(slot, id, hist_.at(slot), s_); }
  long ckpt_restore(int slot, int id);  // → the slot's history (−1: no chunks for the copies, nothing changed)
  long ckpt_share(int dst, int id);     // an emptied slot takes another slot's checkpoint → its history (−1 as restore)
  void ckpt_drop(int id) { cache_->ckpt_drop(id); }
  long ckpt_pos(int id) const { return cache_->ckpt_pos(id); }
  int ckpt_slot(int id) const { return cache_->ckpt_slot(id); }
  size_t ckpt_need(long q) const { return cache_->ckpt_need(q); }
  size_t ckpt_chunks(int id) const { return cache_->ckpt_chunks(id); }
  size_t ckpt_held(int slot) const { return cache_->ckpt_held(slot); }
  // server.checkpoint_inside (the binding's fill_ckpt): the next step — a prompt chunk of slot's sequence alone —
  // also saves the slot's state at `at` rounded down to kRatio (a multiple of the HCA groups: no open compressor group
  // or compressed row) into buffer id, when that point lies in its rows [p0, end); ckpt_inside_done() after it: the
  // position saved, or −1 (buffer id empty). The bytes a chunk ending there leaves (ci_begin / ci_hca, dsp_step_begin).
  void ckpt_inside(int slot, long at, int id) { ci_req_ = CiReq{slot, at, id}; }
  long ckpt_inside_done() const { return ci_done_; }

  // ---- DSpark speculative decoding (model/dspark.cc) ---------------------------------------------------------------
  // dspark_init: load the draft (model.mtp.*; the tensor table must place them) and its state. From then on every step
  // also writes the draft's context rows of its last ≤ 128 rows per sequence (the residual after layers 40–42 →
  // feature_projection → each stage's context KV), so plain steps (prefill chunks, decode) and spec rounds mix freely.
  // The round loop is core/spec's (the binding's Spec, `spec`) on target(): reserve, the verify step (decode kind,
  // all logits; the verify's rollback state saved), commit (spec_commit), the drafts (spec_draft) and the verify
  // lengths (spec_lengths: P803 / P804 / P805).
  void dspark_init();
  bool dspark() const { return dsp_ != nullptr; }
  Spec* spec = nullptr;  // the round loop (the binding's): the drafter's q rows (Spec::qs, qd) for sampled drafts
  SpecTarget target();
  // per slot: the drafts an anchor makes (the block, 1 … 15) and its verify gate (P803: > 0 the confidence gate —
  // drafts j while Π_{i≤j} σ(conf_i) ≥ gate; < 0 the count n that maximizes the expected tokens per ms, (1 + Σ_{j<n}
  // Π_{i≤j} σ(conf_i)) / cost[n] (spec_cost's table), or with P805 the round's such sequences together
  // (spec_round_cost); 0: every draft) — P804 cap_verify: at most cap − 1 drafts
  void set_depth(int slot, int depth);
  void set_gate(int slot, float gate);
  // spec_draft: the drafter over the sequences' anchors (q.last at q.pos), the slot's depth rows each → q.drafts,
  // q.conf (sampled sequences: drawn from q with temp / top_k / top_p, no min_p — their q rows into spec->qs)
  void spec_draft(const std::vector<SpecSeq*>& seqs);
  // keep[b] of the rows of each sequence of the last verify step (≥ 1): the histories, the caches rolled back
  void spec_commit(const std::vector<int>& keep);
  const float* spec_logits(int* rows) const;  // the last step's logits [rows, V] (until the next step)
  double ms_ctx(bool reset);  // ms of the verify steps' draft context rows (part of Spec::stats.ms_verify)
  // gate < 0: ms of a round by verified drafts — the same numbers on both ranks (the verify count drives collectives)
  void spec_cost(const std::vector<float>& ms) { spec_cost_ = ms; }
  // P805 verify_joint: ms of a whole round (the verify step with the draft's context rows, accept, commit, the next
  // drafts) by its sequences B = 1 … and total verify rows R = 0 … rmax, ms[(B − 1) · (rmax + 1) + R]; a round's
  // gate < 0 sequences then get their verify lengths together: the counts that maximize the round's expected emitted
  // tokens Σ_b (1 + Σ_{j ≤ k_b} Π_{i ≤ j} σ(conf_b,i)) / ms(B, Σ_b (1 + k_b)). Both ranks take rank 0's table (a
  // collective: every rank calls it at the same point, with the same size). Empty: off.
  void spec_round_cost(const std::vector<float>& ms, int rmax);
  // test hooks: the draft's context rows of slot from given aux features (device bf16 [K, 3·4096]) at positions pos;
  // distinct routed experts per layer, summed over the steps since the last call (on: count in every step)
  void dspark_ctx(int slot, const bf16* aux, const std::vector<int>& pos);
  void set_history(int slot, int n) { hist_.at(slot) = n; }  // test hook: the caller vouches for the caches
  void expert_count(bool on);
  std::vector<double> expert_take(long* steps);

  struct HcaW;
  struct DsaW;
  struct FfnW;
  struct Layer;

 private:
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  std::unique_ptr<Comm> comm_;
  cudaStream_t s_ = nullptr;
  std::unique_ptr<Lp> lp_;       // prompt_lp's pass (made at its first call)
  bool lp_sp_ = false;           // the last step ran the SP table (its rows are right on their owners only)
  std::shared_ptr<void> lp_buf_;  // prompt_lp's row lists and head rows (model/lp.cc)
  std::vector<std::unique_ptr<Layer>> L_;
  HcHead head_;
  Lin lm_;
  bf16 *embed_ = nullptr, *final_norm_ = nullptr;  // embed_: P702 embed_split — this rank's vocabulary half only
  bool emb_half_ = false;                          // P702 (fixed at load)
  float* mm_ = nullptr;  // multimax r0…r3, t0…t3
  float *inv_hca_ = nullptr, *inv_dsa_ = nullptr;
  std::vector<HcaCache> hc_;  // per HCA layer (all slots)
  std::vector<DsaCache> dc_;  // per DSA layer (split by position: dsa.h)
  // the position split's scratch (attn_dsa_a): both ranks' selection records of a call's rows [cand_rows_][2][kIdxTop],
  // the selection counts by rank [MR][2]; decode: this rank's / the peer's head-group partials and the peer's partial
  // of this rank's heads [3][dec_rows_][kDsaSlab], the peer's q576 [dec_rows_][32·576]; prefill: lse of all 64 heads
  // [MR + 1][64] and the peer's (received, non-P707) [MR + 1][64]; the select's view of the rows (pos = this rank's
  // candidates + 127)
  DsaCand* dcand_ = nullptr;
  int cand_rows_ = 0, dec_rows_ = 0;
  int* d_cnt2_ = nullptr;
  float *slab_ = nullptr, *lse_ = nullptr, *lse_rx_ = nullptr;
  bf16* q576p_ = nullptr;
  RowMeta* d_smeta_ = nullptr;
  std::vector<RowMeta> smeta_;  // (its host copy: kept until the upload ran — pinned-free async copy of a member)
  std::vector<int> hist_;
  // server.checkpoint_inside (ckpt_inside): the request for the next step, and this step's save — ckpt_save at d before
  // the step's kernels (the state pages as the step finds them), then the HCA window rows of positions [max(p0, d −
  // 128), d) (step rows [ra, rb)) into the buffer's ring pages as each layer writes them (ci_hca: hca_post's ring store
  // on the buffer's page) and, with DSpark, the draft's context rows of those positions into its draft ring
  // (dsp_step_begin / dsp_context: list indices [i0, i0 + nck) to the buffer, [s0, s1) not to the slot's ring)
  struct CiReq {
    int slot = -1;
    long at = 0;
    int id = -1;
  };
  struct CiStep {
    bool on = false;
    int id = -1, ra = 0, rb = 0, i0 = 0, nck = 0, s0 = 0, s1 = 0;
  };
  CiReq ci_req_;
  CiStep ci_;
  long ci_done_ = -1;
  RowMeta* d_cmeta_ = nullptr;   // the saved window rows' meta [kWindow] (slot 0: the buffer's one ring, pend d − 1)
  std::vector<RowMeta> cmeta_;   // (its host copy: kept until the upload ran)
  void ci_begin(const CiReq& q, const std::vector<int>& pos, const std::vector<int>& slot,
                const std::vector<int>& seq_start, bool prefill);
  void ci_hca(int il, const float* ape, int o, int n);
  std::unique_ptr<KvPool> pool_;  // P125 (null: off)
  std::unique_ptr<Caches> cache_;
  int k_mla_ = -1, k_idx_ = -1, k_comp_ = -1, k_ring_ = -1, k_cst_ = -1, k_dring_ = -1;
  float* mem_d_ = nullptr;  // mem_free_gib's exchange [8]
  void dsp_declare();       // (dspark.cc) the draft's context ring as a cache kind
  MoeScratch* moe_ = nullptr;
  // activations [max_rows, …]
  bf16 *R_, *inp_, *t1_, *t2_, *t3_, *t4_, *q_, *o_, *aout_, *fout_;
  float *mix_, *post_, *comb_, *ckv_, *zp_, *lgr_, *part_, *wts_, *mw_;
  uint8_t *xq_, *xs_, *rows_, *oq_, *os_, *qf4_, *qs_;
  int *d_ids_, *d_list_, *d_cnt_, *d_moe_ids_, *d_rows_;
  RowMeta* d_meta_ = nullptr;
  float *aws_ = nullptr, *lg_half_ = nullptr, *lg2_ = nullptr, *lg_ = nullptr;
  GemmWs gws_;  // the GEMMs' split partials (part: the largest gemm_ws_part of any call)
  uint8_t* sp_ = nullptr;  // P700 tp_split: this rank's column halves before their all-gather
  // P261 sp_resid (in the upper half of part_): DSA q_a ‖ kv_a rows [MR, 1600] bf16, the FFN input's FP8 rows
  // [MR, 4096] + scales [MR, 32], the routing [MR][ids 10 ‖ weights 10] (80 B a row: its SP gather's 16-byte rows);
  // owners of the logit rows [logit_rows] and of the draft's context rows [max_rows]
  bf16* spq_ = nullptr;
  uint8_t *spxq_ = nullptr, *spxs_ = nullptr, *sprt_ = nullptr;
  int* d_own_ = nullptr;
  bool sp_on_ = false;       // this step runs the SP table (prog_sp_)
  // P703 a2a_attn: the peer's halves of the attention's output side per HCA / DSA layer (its gate rows, wo_a groups,
  // o_proj K half — as the peer uploads them — and its VHA U / V rows), loaded when the patch is on at load
  struct A2aW {
    GemmLin gate, woa, oproj;  // (woa: HCA only)
    float *U = nullptr, *V = nullptr;
  };
  std::vector<A2aW> a2h_, a2d_;
  bool a2a_w_ = false;  // P703 weights loaded (the SP table's output side on the row owner; fixed at load)
  bool shw_ = false;    // P706 sp_shared: the peer's shared halves loaded (the SP table's shared expert; fixed at load)
  // P707 zc_a2a: the o exchange's receive rows, NIC-registered (Comm::zc_alloc; null: none) — each lane's own half
  // compact at a2a_rx(k) rows (≤ zr_rows_ × 32 KiB); zr_on_: this step's exchanges land there (puts)
  uint8_t* zr_ = nullptr;
  float* zr_lse_ = nullptr;  // (after zr_rows_ rows: the DSA prefill exchange's lse rows, 256 B each)
  size_t zr_rows_ = 0;
  bool zr_on_ = false;
  size_t aws_bytes_ = 0;
  bf16* hbuf_ = nullptr;  // head rows [logit_rows, 4096]
  SparseCand *cand_ = nullptr, *cand2_ = nullptr;  // P800: this rank's records [logit_rows][…], gathered [2][…][…]
  int last_rows_ = 0;
  // taps
  std::vector<int> taps_;
  int* d_taps_ = nullptr;
  bf16 *tap_r_ = nullptr, *tap_a_ = nullptr, *tap_f_ = nullptr, *tap_m_ = nullptr;
  float *tap_p_ = nullptr, *tap_c_ = nullptr;
  int* tap_route_ = nullptr;

  // DSpark (model/dspark.cc)
  struct Dsp;
  static void dsp_delete(Dsp* d);
  std::unique_ptr<Dsp, void (*)(Dsp*)> dsp_{nullptr, &dsp_delete};
  bool verify_ = false;  // the next step is a verify: rollback state is saved (spec_commit)
  std::vector<float> spec_cost_;
  std::vector<float> rcost_;  // P805: spec_round_cost's table [B][rmax + 1]
  int rcost_rmax_ = 0;
  std::vector<int> spec_lengths(const std::vector<SpecSeq*>& seqs) const;
  void dsp_step_begin(const std::vector<RowMeta>& meta, const std::vector<int>& slot, const std::vector<int>& seq_start);
  std::vector<int> ctx_rows_;  // this step's draft context rows (step rows, ascending)
  void dsp_aux_rows(int L, int r0, int n, cudaStream_t s);  // layers 40–42: the aux rows of the context rows in [r0, r0 + n)
  void dsp_stash(int il, int o, int M);
  void dsp_step_end();
  void dsp_context(int K);
  void dsp_forward(const std::vector<SpecSeq*>& seqs, int M);
  void dsp_count(int L, int M);

  // ---- the step on the frame (core/program; model/layer.cc builds the op tables) -------------------------------
  // prog_: the base table — decode / verify / draft-source steps (the eager plan), prompt chunks in one call, and in
  // lanes without sequence parallel (P075 with P261 off). prog_sp_: the prefill lanes' table with P261 sp_resid (built
  // at load when P261 is on) — the replicated per-row work on this rank's half of each lane; P703 / P704 / P706 /
  // P4101 / P705 pick its ops at load. A step runs one plan of one table (step()).
  Program prog_, prog_sp_, prog_spt_;  // prog_spt_: prog_sp_ with P4102's last layer (built with prog_sp_)
  bool sp_tab_ = false;          // prog_sp_ built
  // P4102 last_trim: this step's first kept row k0 of the last layer (0: not trimmed; after the step, until prompt_lp
  // finishes the layer: rows [0, k0) hold the residual / input / mHC coefficients before layer 42, on their owners)
  int trim_k0_ = 0;
  int* d_trow_ = nullptr;        // owners of the rows last_trim / trim_finish take from them [max_rows]
  std::vector<int> trim_own_;    // (its host copy: kept until the upload ran)
  void last_trim();              // the op of prog_spt_'s last layer (the step's lanes, SP state)
  void trim_finish();            // prompt_lp: layer 42 for rows [0, trim_k0_) (the same calls as the base table's)
  void trim_rows_in(int o, int n);  // rows [o, o + n) of R_ / inp_ / post_ / comb_ from their owners (d_trow_)
  void layer_rows(int o, int n);    // the last layer's base-table calls (eager) on rows [o, o + n), both ranks
  bool sel_split_ = false;       // P4101 (prog_sp_): the DSA selection its own op, its records exchange the op's collective
  std::unique_ptr<PComm> pc_;
  Lanes lanes_;                  // this step's lanes (empty: one call)
  std::vector<RowMeta> meta_;    // this step's rows (host; RowMeta::r0 absolute)
  std::vector<int> ss_;          // this step's seq_start
  int M_ = 0;
  void build_program();          // layer.cc
  // the rows [o, o + n) of a call and their key bounds (from meta_)
  struct Span {
    int o = 0, n = 0, max_hca = 0, max_dsa = 0, max_pos = 0;
  };
  Span span(int o, int n) const;
  int lane_of(int row) const;    // the lane of a step row (0: no lanes)
  int owner(int row) const;      // SP: the rank whose half of its lane holds the row
  // the attention halves. _a: x → q / kv / compressor → attention → VHA z partial (the op's collective: its fp32
  // all-reduce); _b: z → wo_a → o_proj partial (the op's collective: its bf16 all-reduce). sp: q_down + kv / the
  // compressor (HCA), q_a + kv_a / the indexer's k (DSA) are there already (the SP front). a2a (P703): no gate here
  // (attn_own), the exchange is the op's collective. DSA phase (prefill, P4101): 0 all; 1 up to the selection records
  // (their exchange: the op's collective); 2 the rest. lanes: the records' exchange inside phase 0 as a ticket.
  void attn_hca_a(Layer& l, int il, const Span& ln, bool sp, bool a2a);
  void attn_hca_b(Layer& l, int il, const Span& ln);
  void attn_dsa_a(Layer& l, int id, const Span& ln, bool sp, bool a2a, int phase, bool lanes);
  void attn_dsa_b(Layer& l, int id, const Span& ln);
  // FFN, one call (decode, prompt chunks in one call, the drafter): ffn_a up to the partials ([latent ‖ shared] in part_,
  // or the dense FFN's fout_ — the caller all-reduces), ffn_b after the all-reduce: latent_norm → fc2, + shared → fout_.
  // lanes: part_ as two blocks (latent [MR, 2048], shared [MR, 4096]) — the SP table's reduce-scatters
  void ffn_a(Layer& l, const Span& ln);
  void ffn_b(Layer& l, const Span& ln, bool lanes);
  void ffn_bufs(bool lanes, bf16*& pl, int& ldl, bf16*& ps, int& lds) const;
  // the SP table: the replicated per-row work on this rank's rows of a lane (the frame gathers what others read)
  void attn_front(Layer& l, const Span& me);
  void ffn_front(Layer& l, const Span& me);
  void ffn_dense_tp(Layer& l, int o, int n);     // the dense FFN over rows [o, o + n) (kWhole: calls of ≤ 8192 rows)
  void ffn_experts(Layer& l, int o, int n);      // the routed experts over rows [o, o + n) (kWhole)
  void ffn_shared_tp(Layer& l, const Span& ln);  // the shared expert of a lane, this rank's intermediate half (P706 off)
  void ffn_shared(Layer& l, const Span& me);     // P706: both halves on this rank's rows
  void route_peer(int k);  // lane k: the peer's routing rows (gathered in sprt_) into d_moe_ids_ / mw_
  // P703 a2a_attn: lane k's exchange — the peer's half of the lane's rows of send (w bytes a row) to the peer, this
  // rank's half from the peer into recv (P707: into zr_ at a2a_rx(k)); the DSA prefill one (V and lse rows)
  int a2a(const void* send, void* recv, int w, int k, bool async);
  int a2a_dsa(int k, bool async);
  size_t a2a_rx(int k) const;  // P707: lane k's first row in zr_ (the own halves of the earlier lanes)
  bf16* gates(const Layer& l, int k) const;  // P704: lane k's gates among this rank's packed gate rows (t3_)
  void attn_own(Layer& l, int i, int k, bf16* g = nullptr);  // g: the gates (P704), else made here
  void attn_gate(Layer& l, int i, const Span& me, bf16* g);
  void mhc_rows(const MhcW* next, const bf16* out, int o, int n);  // post (+ the next pre; next null: the last post)
  void mhc_embed(int o, int n);  // layer 0's attention pre of the embedded rows
  void head();                   // the head (post op): logit rows → lg_half_
  // rows [n] of buf (stride ld, w bytes each) right only on their owner (own: device [n]) → right on both ranks
  void sp_rows(void* buf, long ld, int w, const int* own, int n);
  // the embedding of rows [r0, r0 + n): P702 embed_split — this rank's half's tokens into streams 2 / 3 (the op's
  // collective exchanges them), then each row taken from the half that holds its token; else the whole table
  void embed_rows(int r0, int n, cudaStream_t s);
  void embed_pick(int r0, int n, cudaStream_t s);
  void embed(int M);  // ids d_ids_ [M] → R_ in one call (the drafter)
  void logits_gather(int R);  // lg_half_ of both ranks → lg_ [R, kVocab] (P076: in place over RDMA)
  GemmAct act(const bf16* x, int ldx, int M, int k, int group);
  void mm(std::initializer_list<GemmOut> o, const GemmAct& a, int M, const GemmAux* aux = nullptr);
  void taps_copy(int layer, int M);
  void taps_mid(int layer, int M);
};

}  // namespace e55
