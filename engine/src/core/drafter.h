// drafter.h — DSpark drafters as a common library (dsk): the draft frame the round loop (core/spec.h) calls through a
// model's SpecTarget::draft, the context rows the target's steps write, and the built-in kinds. Kernels:
// kernels/dsk/dsk.h. Model-free: the model gives a Config (its drafter's config.json), a Source (the checkpoint's
// tensors by their names), the target's hooks (embedding rows, the head's logits) and its switches (patches).
//
// A round (vLLM spec_decode/dspark + dflash, SGLang dspark — "anchor-first" DSpark):
//   context  every committed target row r (prefill chunks, verify rows) at position p_r: f = hidden_norm(fc(taps(r)))
//            (taps: the target's residual rows after its target layers, concatenated; fc output-split over the ranks
//            + one row gather), then per draft layer l: k = rope(k_norm_l(f · k_projᵀ), p_r), v = f · v_projᵀ → layer
//            l's cache row of p_r (the context rows go through no input norm)
//   block    anchor p = the position of `last` (emitted, not yet through the target): rows j = 0 … block − 1 at p + j,
//            row 0 = the target's embedding of `last`, rows ≥ 1 = the embedding of mask_token; the backbone kind's
//            layers over them (their K / V written at p … p + block − 1 first), the final norm → H
//   drafts   anchor_first: row i predicts position p + i + 1 (drafts = block); else rows 1 … block − 1 (block − 1).
//            base_i = the target head on H_i; step i (sequential): z_i = bf16(base_i + Markov bias(prev)), prev =
//            last, then the previous draft; greedy: argmax; drawn: sample_rows with the sequence's sampling (q rows
//            kept: standard speculative sampling); conf_i = confidence head on [H_i ; Markov embedding of prev]
//            P807 strict_think (Spec::strict on): before step i the base row's masked ids → −inf while the sequence's
//            block is open after prev (kernels/sample strict_chain: the verify row i's mode, the same rule) — the
//            drafts rarely propose what the target masks, and a drawn q row is the masked distribution it was drawn from
// No rollback: every cache row is addressed by position; a rejected verify row and the block's own rows are rewritten
// before any later draft reads them (the next block starts at the last kept position + 1 and writes its rows first).
//
// Kinds (Config): backbone kQwen3 — DFlash / DSpark Qwen3 layers (vLLM qwen3_dflash.py: pre-norm, GQA with per-head q /
// k RMSNorm + RoPE, SwiGLU; context from fc over the target taps); Markov kVanilla — bias = markov_w2 · markov_w1[prev]
// (qwen3_dspark.py DSparkMarkovHead). A new kind (e.g. a recurrent Markov head, a DFlare context mix) is a new enum
// value with its load / ctx / layer / chain step in drafter.cc — the frame (inputs, graphs, the chain loop, sampling,
// P684, agree) stays.
// Weights: every matrix NVFP4 W4A16 (kernels/linear lin_load_nvfp4: the decode kernel; context rows in 64-row passes —
// the same per-row bits at any M); norms bf16, the confidence head fp32. One global scale a Lin: q, k, v and o, gate ‖ up
// and down of a layer are Lins of their own (gate ‖ up fused), the context K (every layer's k_proj rows) and V Lins fuse
// across layers — their tensors carry one global scale (the decode kernel's e4m3 group scales are read as stored, so
// parts with other global scales cannot share a Lin). TP (world W, rank r): q heads / W, kv heads /
// W, o input rows, MLP inter / W → bf16 all-reduces (the comm's rank-order fp32 sums); fc output rows / W → a row
// gather; markov_w2 and the head's logits: the vocabulary part [r · V / W, +V / W); markov_w1 (a table: B rows a step)
// replicated. The Markov chain on every rank: greedy — each rank's (max, id) gathered; drawn — the bf16 rows gathered
// into full rows, the same draws on every rank.
// P807 strict_think's mask on the draft steps: above (block, strict_chain on the step-i base rows before the greedy
// pick / the draw — the q rows keep the masked rows).
// Host syncs: draft() waits once, for its drafts; graph (P751) sends its inputs as one pinned copy and replays the
// drafting as a CUDA graph per (sequences, drawn, attention bucket, q rows); ctx() with ctx_pin (P3109) does not wait;
// ctx_dev() never does and is graph-capturable (a verify step's rows: no host input at all).
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "core/common.h"
#include "core/program.h"  // PComm
#include "core/spec.h"
#include "core/step.h"
#include "kernels/dsk/dfl2.h"
#include "kernels/dsk/dsk.h"
#include "kernels/linear/linear.h"

namespace PLUS_NS {

// A safetensors file's header — the one parser of the engines' side files (drafter checkpoints, adapters; the target's
// own weights: core/weights). The header's JSON read in full (strings with their escapes, unknown values skipped):
// every tensor's dtype, shape and byte extent (off: absolute, 8 + the header's bytes + data_offsets[0]). The bytes come
// from the file through core/weights weights_read (works under cluster.weights_on) or from a copy of the whole file the
// caller already holds (the second constructor). Failures name the file under the caller's log tag.
class StFile {
 public:
  struct Ent {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, len = 0;
  };
  explicit StFile(const std::string& path, const std::string& tag = "safetensors");
  StFile(const std::string& path, std::vector<uint8_t> file, const std::string& tag = "safetensors");
  const std::string& path() const { return path_; }
  const std::map<std::string, Ent>& tensors() const { return t_; }
  bool has(const std::string& name) const { return t_.count(name) != 0; }
  const Ent& at(const std::string& name) const;  // fails on a missing tensor
  std::vector<uint8_t> bytes(const Ent& e) const;
  // the whole tensor, its dtype and shape checked (fails otherwise)
  std::vector<uint8_t> get(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape) const;

 private:
  void parse(const std::string& header);
  std::string path_, tag_;
  std::vector<uint8_t> file_;  // the whole file (second constructor), else empty: bytes() reads the file
  uint64_t hdr_ = 0;           // the header's bytes
  std::map<std::string, Ent> t_;
};

namespace dsk {

enum class Backbone : int { kQwen3 = 0 };
// kSelector — DFlash2 (z-lab dflash/model.py DFlash2DraftModel; vLLM qwen3_dflash2.py, spec_decode/dflash2): no Markov
// head. The target head on the block's draft rows → each rank's top candidates gathered and merged (kSelTop a row:
// larger logit first, ties to the lower id; unary u = bf16 of the logit) → hp = hidden_projection(row) → scores
// S[t][p][c] = bf16(u_c + bf16(Σ_r bf16(A[prev_p][r] · hp[r]) · B[c][r])) (A / B: the predecessor / successor codebook
// rows, 4-bit tables) → one walk from the anchor: greedy — the largest S (ties: the lower token id); drawn —
// softmax(S / T) over the candidates (temperature only), the q row (−inf off the candidates) kept for the accept.
// With Config::conv_group the layers carry DFlash2's two-tap grouped dynamic convs (kernels/dsk/dfl2.h conv2): x =
// norm(res) → coef = kernel_projection(x) → conv(x; side 0) → the sublayer → (its all-reduce) → conv(·; side 1) → the
// residual add, around the attention and around the MLP; context rows pass no conv.
enum class Markov : int { kVanilla = 0, kSelector = 1 };

// the drafter's shape (the checkpoint's config.json; the model checks it)
struct Config {
  Backbone kind = Backbone::kQwen3;
  Markov markov = Markov::kVanilla;
  int hidden = 0, layers = 0, qheads = 0, kvheads = 0, inter = 0;  // head dim 128
  int block = 8;              // query rows a sequence: the anchor + block − 1 mask rows
  bool anchor_first = true;   // every block row predicts the next position (drafts = block); false: rows 1 … (block − 1)
  bool causal = true;         // vLLM / SGLang: a "sliding_attention" draft layer is causal inside the block
  int window = 0;             // sliding window (0: none)
  int ntaps = 0;              // target features: fc input = ntaps · hidden (the target's hidden)
  int vocab = 0, vocab_real = 0;  // the head's rows (all ranks) · real tokens (ids ≥ it: −inf)
  int mrank = 0;              // Markov rank
  int mask_token = -1;        // the mask rows' token (its embedding: made at load through Hooks::embed)
  bool confidence = false;    // confidence head [hidden + mrank] → 1 (with the Markov embedding), bias
  // drawn drafts: false — temperature only (vLLM DSpark's Gumbel draft sampling); true — the sequence's top_k / top_p /
  // min_p too. The accept rule uses the q the drafts were drawn from either way (Spec::qd)
  bool draw_trunc = false;
  float eps = 1e-6f, theta = 1e6f;
  // DFlash2 (all off: the drafter above)
  int conv_group = 0;        // > 0: two-tap grouped dynamic convs around every layer's attention and MLP — channels a
                             // group (kernel_projection: hidden → 4 · hidden / conv_group = [side][tap][group])
  int sel_topk = 0;          // kSelector: candidates a draft position (kernels/dsk/dfl2.h kSelTop); mrank = its rank
  bool row_window = false;   // non-causal + window: row j's first key is p + j − window + 1 (the maker's mask |kp −
                             // (p + j)| < window), in place of the anchor's p − window + 1
};

// a checkpoint tensor (host bytes, whole): BF16 / F32 as stored, or NVFP4 — codes [n][k / 2] (OCP order: element 2j the
// low nibble of byte j), scales e4m3 [n][k / 16], global scale g (w = e2m1 · e4m3 · g; modelopt's weight,
// weight_scale, weight_scale_2)
enum TFmt : int { kTBF16 = 0, kTF32 = 1, kTNVFP4 = 2 };
struct Tensor {
  int fmt = kTBF16;
  std::vector<int64_t> shape;  // logical [n, k] (NVFP4: the weight's shape)
  std::vector<uint8_t> w, sc;  // data · NVFP4 scales
  float g = 1.f;
};
using Source = std::function<Tensor(const std::string& name)>;  // fails on a missing tensor
// a safetensors file (StFile): BF16 / F32 tensors; NVFP4 = <name> U8 [n][k / 2] + <name>_scale F8_E4M3 [n][k / 16] +
// <name>_scale_2 F32 [] (modelopt names)
Source st_source(const std::string& file);

// the target's pieces (graph-capturable, on every rank alike)
struct Hooks {
  // out[b] (bf16 [hidden], row stride hidden) = the target's input embedding of tok[b] (device ids), B ≤ slots — the
  // model's lookup and its collective (a vocabulary-split table)
  std::function<void(const int* tok, int B, bf16* out, cudaStream_t s)> embed;
  // out [M][vocab / world] fp32 = this rank's vocabulary part of the head's logits of h [M][hidden] bf16 (the target's
  // head, or its draft copy — P801)
  std::function<void(const bf16* h, int M, float* out, cudaStream_t s)> head;
};

// the model's patches, passed per call (the library reads no patch names)
struct Switches {
  bool graph = false;    // P751 draft_graph: inputs as one pinned copy, the drafting a CUDA graph
  bool pdl = false;      // P3108 dsp_pdl: the small kernels as programmatic dependents
  bool agree = false;    // P3110 draft_agree (world > 1): every rank takes rank 0's drafts / q probabilities / conf
  bool ctx_pin = false;  // P3109 dsp_ctx_pin: ctx()'s row metadata as one pinned copy, no host wait
  bool adapt = false;    // P684 spec_adapt: SpecRule cuts a sampled sequence's drafts (calls of ≤ rule.solo)
  // P809 spec_greedy (with adapt): a greedy sequence's drafts are cut by the same rule (SpecRule::next greedy, thg) —
  // its q probabilities = the softmax of each draft row at temperature 1 at its argmax (kernels/sample
  // greedy_conf_rows; the Markov kind gathers the row's vocabulary parts for it). Off: greedy sequences take `fixed`
  bool greedy = false;
  // P684's rule for this drafter (null: Spec::rule) — an engine with two drafters gives each its own thresholds
  const SpecRule* rule = nullptr;
};

class Drafter {
 public:
  struct Init {
    Config cfg;
    int rank = 0, world = 1;
    PComm* comm = nullptr;  // world > 1: the collectives (the engine's CommP)
    int slots = 1;          // sequences a draft call at most (block · slots ≤ 64)
    int ctx_rows = 8192;    // rows a ctx call at most
    bool k_fp8 = true;      // cache K e4m3 unit scale (else bf16)
    bool v_fp8 = false;     // cache V e4m3 unit scale (else bf16) — only when V fits ±448 (kernels/dsk/dsk.h)
    // the Source's rank-split tensors (q / k / v rows, o / down columns, gate / up rows, fc rows, markov_w2 rows) are
    // this rank's cuts already — a rank part file; false: whole tensors, cut here
    bool pre_cut = false;
  };
  Drafter() = default;
  ~Drafter();
  Drafter(const Drafter&) = delete;
  Drafter& operator=(const Drafter&) = delete;

  void load(const Init& in, const Source& src, const Hooks& hooks, cudaStream_t s);

  // caches: bytes of one layer's row (this rank) — the model allocates each layer's rows (a ring of ring_rows(slot)
  // rows a slot when window > 0: Caches ring kind — or a state kind —, else positional rows) and passes the views
  size_t row_bytes() const { return cache_row_bytes(kvh_, kf8_, vf8_); }
  // ring rows a slot for a window: window + block + verify rows (≤ 64), rounded up to 64
  int ring_rows() const { return C_.window ? (C_.window + C_.block + 64 + 63) / 64 * 64 : 0; }
  void caches(const Cache* views);  // [layers]

  // context rows: taps [M][ntaps · hidden] bf16 rows (row stride ld = ntaps · hidden), positions / slots (host)
  void ctx(const bf16* taps, const std::vector<int>& pos, const std::vector<int>& slot, cudaStream_t s,
           const Switches& sw);
  static std::vector<CtxRow> ctx_meta(const std::vector<int>& pos, const std::vector<int>& slot);
  // the same from a device meta already complete (ctx_meta's rows; graph-capturable)
  void ctx_dev(const bf16* taps, const CtxRow* meta, int M, cudaStream_t s, bool pdl);

  // drafts at the sequences' anchors (q.pos, q.last): q.drafts (drafts(), or fewer under adapt), q.qp, q.conf (the
  // confidence logits; empty without a head); sampling sequences' drafts drawn from q with their own temp / top_k /
  // top_p / min_p (sp.qd, sp.qs). Sequences whose block would pass max_pos get none.
  void draft(const std::vector<SpecSeq*>& seqs, Spec* sp, long max_pos, cudaStream_t s, const Switches& sw);

  int drafts() const { return nd_; }
  int vocab_part() const { return Vp_; }
  const Config& config() const { return C_; }
  double weight_gib() const { return wbytes_ / 1073741824.0; }
  // every draft graph destroyed (a model's iface mem_reclaim: memory back below the floor; nothing in flight — the
  // caller synchronizes first); each shape runs eagerly once and is captured again on its next use, as after the LRU
  void drop_graphs() { graphs_.clear(); }
  // tests: the last draft call's step-i logits of sequence b (this rank's part, bf16 [Vp]) · its final-norm rows
  // [block · B][hidden] · its base logits [block · B][Vp] fp32
  const bf16* dbg_z(int i, int b) const { return zh_ + (size_t(i) * B_ + b) * Vp_; }
  const bf16* dbg_h() const { return h_; }
  const float* dbg_base() const { return base_; }
  // tests (kSelector), the last draft call, by block row m = b · block + j (draft t of b: j = 1 + t): the merged
  // candidates' ids / unary [block · B][kSelTop] · the hidden_projection rows [block · B][mrank] · the scores
  // [B · drafts][kSelTop][kSelTop] (row p: the predecessor's slot among draft t − 1's candidates; t = 0: any p)
  const int* dbg_ids() const { return ids_; }
  const float* dbg_x() const { return ux_; }
  const bf16* dbg_hp() const { return hpr_; }
  const float* dbg_S() const { return S_; }
  // the weights' bytes by part (the load line prints them): 0 linears + norms · 1 the convs (kernel_projection,
  // base_kernel) · 2 the selector / Markov head
  double part_gib(int part) const { return part >= 0 && part < 3 ? pbytes_[part] / 1073741824.0 : 0.0; }

 private:
  struct Layer {
    Lin q, k, v, o, gu, down;
    bf16 *in_ln = nullptr, *post_ln = nullptr, *qn = nullptr, *kn = nullptr;
    Lin ca, cm;                            // conv_group: the attention / MLP conv's kernel_projection (whole)
    bf16 *cab = nullptr, *cmb = nullptr;   // … and base_kernel [side 2][tap 2][hidden]
  };
  Config C_;
  Hooks hk_;
  PComm* comm_ = nullptr;
  int R_ = 0, W_ = 1, qh_ = 0, kvh_ = 0, I_ = 0, Vp_ = 0, Hp_ = 0, nd_ = 0, slots_ = 1, crows_ = 0, B_ = 0;
  bool kf8_ = true, vf8_ = false, cache_ok_ = false;
  double wbytes_ = 0;
  std::vector<Layer> L_;
  Lin fc_, kc_, vc_, w2_;
  bf16 *hnorm_ = nullptr, *norm_ = nullptr, *kn_all_ = nullptr, *mask_ = nullptr;
  uint8_t *w1c_ = nullptr, *w1s_ = nullptr;
  float w1g_ = 1.f;
  float *inv_ = nullptr, *cw_ = nullptr, *cb_ = nullptr;
  Caches cache_{};
  // context buffers (pieces of ≤ kPiece rows)
  bf16 *fco_ = nullptr, *fcf_ = nullptr, *nrm_ = nullptr, *cks_ = nullptr, *cvs_ = nullptr;
  CtxRow *cmeta_ = nullptr, *hmeta_ = nullptr;
  // drafting buffers (B ≤ slots)
  bf16 *emb_ = nullptr, *res_ = nullptr, *h_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *o_ = nullptr,
       *part_ = nullptr, *gu_ = nullptr,
       *act_ = nullptr, *lat_ = nullptr, *mem_ = nullptr, *zh_ = nullptr, *full_ = nullptr;
  float *base_ = nullptr, *acc_ = nullptr, *zf_ = nullptr, *qp_ = nullptr, *prob_ = nullptr, *conf_ = nullptr;
  float2 *apart_ = nullptr, *cand_ = nullptr, *cands_ = nullptr;
  int *tok_ = nullptr, *prev_ = nullptr, *drafts_ = nullptr, *sflag_ = nullptr;  // sflag_: P807, a sequence's block open
  Seq* seq_ = nullptr;
  void* aws_ = nullptr;
  float *p_temp_ = nullptr, *p_topp_ = nullptr, *p_minp_ = nullptr;
  int* p_topk_ = nullptr;
  uint64_t *p_seed_ = nullptr, *p_ctr_ = nullptr;
  void* pin_ = nullptr;
  StepInputs in_, cin_;
  GraphCache graphs_;
  long gn_ = 0;
  void* pout_ = nullptr;
  // P3110: a sequence's drafts ‖ q probabilities ‖ conf (64 B each: ≤ 16 drafts), this rank's rows then [slots][world]
  static constexpr int kAgreeRow = 192;
  uint8_t* agree_ = nullptr;
  // DFlash2: conv rows / coefficients; the selector's projection, 4-bit codebooks and per-call buffers
  bool pre_ = false;
  double pbytes_[4] = {0, 0, 0, 0};
  bf16 *cv_ = nullptr, *coef_ = nullptr, *hpr_ = nullptr, *prow_ = nullptr, *srow_ = nullptr;
  Lin hp_;
  uint8_t *pcc_ = nullptr, *pcs_ = nullptr, *scc_ = nullptr, *scs_ = nullptr;
  float pcg_ = 1.f, scg_ = 1.f;
  SparseCand* rec_ = nullptr;
  Cand *cpk_ = nullptr, *call_ = nullptr;
  int *ids_ = nullptr, *pidx_ = nullptr, *sidx_ = nullptr, *old_ = nullptr;
  float *ux_ = nullptr, *S_ = nullptr;
  // gc (P809): greedy rows' q probabilities = greedy_conf_rows of their draft rows (else pick's 1 / the draw's value)
  void selector(int B, bool drawn, bool gc, bool pdl, Spec* sp, cudaStream_t s);
  void ar(bf16* x, size_t n, cudaStream_t s);
  void lin(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s);  // NVFP4 in ≤ 64-row passes
  void forward(int B, int hmax, bool drawn, bool gc, bool pdl, bool agree, Spec* sp, cudaStream_t s);
};

}  // namespace dsk
}  // namespace PLUS_NS
