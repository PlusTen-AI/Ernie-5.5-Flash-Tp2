// model.cc — the ERNIE 5.5 Flash step on this rank (contract: model.h). TP=2 placement: tools/tensor_table.py.
#include "model/model.h"

#include <malloc.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "core/log.h"
#include "kernels/glue/glue.h"
#include "kernels/sample/sample.h"
#include "model/layer.h"
#include "model/patches.h"

namespace e55 {

namespace {
template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}
// mem_free_gib's exchange [8], zeroed on the engine stream s: its first exchange (an H2D copy on s) is ordered after
// the zeros (dmalloc's legacy-stream memset is not ordered with the non-blocking s)
float* mem_alloc(cudaStream_t s) {
  float* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, 8 * sizeof(float)));
  CUDA_CHECK(cudaMemsetAsync(p, 0, 8 * sizeof(float), s));
  return p;
}
float bf16_to_f(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f_to_bf16_exact(float f) {  // values known to be exact in bf16
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t(u >> 16);
}
std::vector<float> as_f32(const Weights& W, const std::string& n, std::vector<int64_t>* sh = nullptr) {
  const auto& ti = W.info(n);
  auto b = W.slice(n, sh);
  std::vector<float> v;
  if (ti.dtype == "F32") {
    v.resize(b.size() / 4);
    std::memcpy(v.data(), b.data(), b.size());
  } else if (ti.dtype == "BF16") {
    v.resize(b.size() / 2);
    for (size_t i = 0; i < v.size(); i++) v[i] = bf16_to_f(uint16_t(b[2 * i] | (b[2 * i + 1] << 8)));
  } else {
    qlog::fail("model", "%s: dtype %s is not a float", n.c_str(), ti.dtype.c_str());
  }
  return v;
}
float* up_f32(const std::vector<float>& v) {
  float* p = dmalloc<float>(v.size());
  CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
  return p;
}
float* up_f32(const Weights& W, const std::string& n) { return up_f32(as_f32(W, n)); }
// cudaFree each and null it (unset pointers are null: a no-op)
template <typename... T>
void dfree(T*&... p) {
  ((cudaFree(p), p = nullptr), ...);
}
bf16* up_bf16(const Weights& W, const std::string& n) {
  auto b = W.slice(n);
  bf16* p = dmalloc<bf16>(b.size() / 2);
  CUDA_CHECK(cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice));
  return p;
}
// VHA factor rows of this rank's heads (64 × 16 replicated → 32 × 16 fp32)
float* up_vha(const Weights& W, const std::string& n, int rank) {
  auto v = as_f32(W, n);
  if (v.size() != size_t(kHeads) * kVhaRank) qlog::fail("model", "%s shape", n.c_str());
  return up_f32(std::vector<float>(v.begin() + rank * 32 * kVhaRank, v.begin() + (rank + 1) * 32 * kVhaRank));
}
// RoPE inverse frequencies, as the reference computes them in fp32 (vLLM rotary_embedding)
std::vector<float> inv_plain(float theta) {
  std::vector<float> v(32);
  for (int i = 0; i < 32; i++) v[i] = 1.0f / powf(theta, float(2 * i) / 64.0f);
  return v;
}
std::vector<float> inv_yarn(float theta, float factor, double orig, double bfast, double bslow) {
  std::vector<float> v(32);
  auto corr = [&](double r) { return 64.0 * std::log(orig / (r * 2 * M_PI)) / (2 * std::log(double(theta))); };
  double low = std::max(std::floor(corr(bfast)), 0.0), high = std::min(std::ceil(corr(bslow)), 63.0);
  if (low == high) high += 0.001;
  for (int i = 0; i < 32; i++) {
    const float pf = powf(theta, float(2 * i) / 64.0f);
    const float extra = 1.0f / pf, inter = 1.0f / (factor * pf);
    const float ramp = std::min(1.0f, std::max(0.0f, (float(i) - float(low)) / float(high - low)));
    const float mask = 1.0f - ramp;
    v[i] = inter * (1.0f - mask) + extra * mask;
  }
  return v;
}
}  // namespace

// an FP8-block weight (layer.h): the checkpoint's names "<name>.weight" / the bare linear_o_group_proj
GemmLin f8_upload(const Weights& W, std::vector<std::string> names, int groups) {
  for (auto& n : names)
    if (n.size() < 19 || n.compare(n.size() - 19, 19, "linear_o_group_proj") != 0) n += ".weight";
  return gemm_upload(W, names, 0, kGemmFp8e8, groups);
}

// P700 tp_split: rows [r0, r0 + n) of an uploaded weight as a weight of its own — a view: the same tiles in device
// memory and the same K split, so each output is the same chain of MMAs and sums as from the whole weight. Tile
// layouts: GemmLin [tile16][k/32][512 B] + UE8M0 [tile16][k/128] (gemm.h e8b); bf16 Lin [tile16][k/32][1024 B] (linear.cu)
// and its P013 / P770 12-bit copy [tile16][k/32][768 B] + a base byte per row + per-tile offsets into one exception
// list (p013_pack12.cuh; the list itself is shared). r0 and n are multiples of the 64-row CTA tile of both kernels.
GemmLin f8_rows(const GemmLin& L, int r0, int n) {
  if (r0 % 64 || n % 64 || r0 + n > L.n || L.groups != 1) qlog::fail("model", "f8_rows %d+%d of %d", r0, n, L.n);
  GemmLin v = L;
  v.n = v.npad = n;
  v.w = L.w + size_t(r0 / 16) * (L.k / 32) * 512;
  v.s = L.s + size_t(r0 / 16) * (L.k / 128);
  return v;
}
Lin lin_rows(const Lin& L, int r0, int n) {
  if (L.fmt != WMat::BF16 || r0 % 64 || n % 64 || r0 + n > L.n) qlog::fail("model", "lin_rows %d+%d of %d", r0, n, L.n);
  Lin v = L;
  v.n = v.npad = n;
  if (L.w) v.w = static_cast<uint8_t*>(L.w) + size_t(r0 / 16) * (L.k / 32) * 1024;  // (P098: 12-bit copy only)
  if (L.pk) v.pk = L.pk + size_t(r0 / 16) * (L.k / 32) * 768, v.pk_base = L.pk_base + r0, v.pk_xo = L.pk_xo + r0 / 16;
  return v;
}

// P770 lin_pack12_rc / P098 lin12_prefill: the router's and the HCA compressor's copies (the draft's routers too) —
// none, the bf16 one + the 12-bit one, or (P098) the 12-bit one alone
int pack12_rc() {
  if (!patch::on(patch::lin_pack12_rc)) return kPack12None;
  return patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
}

namespace {
// P700: steps of up to kSplit078 rows read the halves (+ one all-gather per split point); larger steps the whole
// weights (no gathers). P701 tp_split64: up to kSplitMaxRows (verify / draft steps of 3–8 sequences) — the same views
// and gathers on more rows, same bits. Scratch per row for the halves: kSplitRowBytes (sp_: kSplitMaxRows rows, the
// layout strides below are by kSplitMaxRows whichever rows a step has).
constexpr int kSplit078 = 16, kSplitMaxRows = 64, kSplitRowBytes = 16384;
bool split_rows(int M) {
  if (M < 1 || !patch::on(patch::tp_split)) return false;
  return M <= kSplit078 || (M <= kSplitMaxRows && patch::on(patch::tp_split64));
}
// rows [o, o + n) of a [rows, w] buffer
template <typename T>
T* at(T* p, int o, size_t w) {
  return p + size_t(o) * w;
}
// Rows per kernel call: at most kMaxCall (mHC's workspace, the linear kernels) — the FFN of a larger step (prefill
// chunks up to max_rows) runs in parts of ≤ kMaxCall rows — and at most kMaxAttn for the attention and mHC calls (an
// 8192-row call at positions 8192… differs from two 4096-row calls from layer 8 on, measured; ≤ 4096 checked equal).
// P075 ar_lanes: steps of at least kLaneMinRows rows run in lanes (lane_bounds); steps above kMaxAttn rows always.
constexpr int kMaxCall = 8192, kMaxAttn = 4096, kLaneMinRows = 1024, kLaneRows = 512, kPartLanes = 4;
constexpr int kZcRowBytes = 32768;  // P707: zr_ rows (HCA o rows; DSA's 16 KiB rows use the same row offsets)
// the caches' slack: positions mapped past what a call writes (no kernel reads past a row's own position — the key
// tiles' tails are zero-size copies — this keeps any tile rounding inside mapped memory; 512: ≥ 256 of each rank's
// local DSA rows)
constexpr long kKvSlack = 512;
// → lane bounds b[0 … NL]: per FFN part of ≤ kMaxCall rows, ≤ kPartLanes lanes of ≥ kLaneRows rows (lanes; else one
// lane a part unless it has more than kMaxAttn rows; E55_LANES=n: n a part — server/model.py LANES_ENV), equal sizes in
// multiples of 64 rows
void lane_bounds(int M, bool lanes, std::vector<int>& b) {
  const char* e = std::getenv("E55_LANES");
  const int want = e ? std::max(1, std::atoi(e)) : kPartLanes;
  const int P = (M + kMaxCall - 1) / kMaxCall;
  b.assign(1, 0);
  auto r64 = [](long long x) { return int((x + 32) / 64 * 64); };
  for (int q = 0; q < P; q++) {
    const int p0 = q ? r64((long long)M * q / P) : 0, p1 = q + 1 < P ? r64((long long)M * (q + 1) / P) : M;
    const int nl = std::max((p1 - p0 + kMaxAttn - 1) / kMaxAttn, lanes ? std::min(want, (p1 - p0) / kLaneRows) : 1);
    for (int k = 1; k <= nl; k++) b.push_back(k < nl ? p0 + r64((long long)(p1 - p0) * k / nl) : p1);
  }
}
// a stage (core/stage.h: sync mode 1 / 2 — the failing kernel's name, each stage's wall time by source line)
inline void chk(cudaStream_t s, const char* what, int line) { chk_stage(s, what, line); }
}  // namespace

Engine::Engine(const EngineCfg& c) : c_(c) {
  auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  w_ = std::make_unique<Weights>(c.model_dir, c.table, c.rank);
  comm_ = std::make_unique<Comm>(c.rank, c.head_ip, c.port);
  const Weights& W = *w_;
  const int r = c.rank;
  int n_hca = 0, n_dsa = 0;
  // P703 a2a_attn (fixed at load; the SP table's, with P1005's fused activations): the peer's slices of the attention's
  // output side through a Weights view of the peer rank — the same bytes, shapes and K splits as the peer's own uploads
  const bool spt = patch::on(patch::sp_resid) && patch::on(patch::hca_fuse);
  a2a_w_ = spt && patch::on(patch::a2a_attn) && gemm_ops_ok(1);
  shw_ = spt && patch::on(patch::sp_shared) && gemm_ops_ok(1);  // P706 (fixed at load): the peer's shared-expert halves
  sel_split_ = a2a_w_ && patch::on(patch::dsa_sel_ahead);    // P4101 (fixed at load)
  // (also the position split's prefill: the peer's q_b rows and kv_b heads, its sinks)
  std::unique_ptr<Weights> Wp = std::make_unique<Weights>(c.model_dir, c.table, 1 - r);
  for (int L = 0; L < kLayers; L++) {
    auto l = std::make_unique<Layer>();
    const std::string p = "model.layers." + std::to_string(L) + ".";
    l->ha = mhc_upload(W, p + "self_attention_hyper_connection.", p + "input_layernorm.weight");
    l->hf = mhc_upload(W, p + "mlp_hyper_connection.", p + "post_attention_layernorm.weight");
    l->dsa = is_dsa(L);
    const std::string a = p + "self_attn.";
    if (!l->dsa) {
      auto& h = l->h;
      h.qkv = f8_upload(W, {a + "linear_q_down_proj", a + "linear_kv_proj"});
      h.qup = f8_upload(W, {a + "linear_q_up_proj"});
      h.gate = f8_upload(W, {a + "gate_proj"});
      h.woa = f8_upload(W, {a + "linear_o_group_proj"}, 4);
      h.oproj = f8_upload(W, {a + "o_proj"});
      h.comp = lin_upload(W, {a + "core_attention.compressor.linear_wkv.weight",
                              a + "core_attention.compressor.linear_wgate.weight"},
                          pack12_rc());  // P770: + the 12-bit decode copy (P098: only that)
      h.qn = up_bf16(W, a + "q_layernorm.weight");
      h.kvn = up_bf16(W, a + "kv_layernorm.weight");
      h.cnw = up_bf16(W, a + "core_attention.compressor.norm.weight");
      h.ape = up_f32(W, a + "core_attention.compressor.ape");
      h.sink = up_f32(W, a + "core_attention.attn_sink");
      h.U = up_vha(W, a + "vha_postmix_U", r);
      h.V = up_vha(W, a + "vha_postmix_V", r);
      h.qv = f8_rows(h.qkv, 0, kQLora), h.kvh = f8_rows(h.qkv, kQLora + r * 256, 256);  // P700 views
      h.cvh = lin_rows(h.comp, r * 256, 256), h.cgh = lin_rows(h.comp, 512 + r * 256, 256);
      if (a2a_w_) {  // P703: + gate 4 MiB, wo_a 16 MiB, o_proj 16 MiB
        A2aW x;
        x.gate = f8_upload(*Wp, {a + "gate_proj"});
        x.woa = f8_upload(*Wp, {a + "linear_o_group_proj"}, 4);
        x.oproj = f8_upload(*Wp, {a + "o_proj"});
        x.U = up_vha(W, a + "vha_postmix_U", 1 - r), x.V = up_vha(W, a + "vha_postmix_V", 1 - r);
        a2h_.push_back(x);
      }
      n_hca++;
    } else {
      auto& d = l->d;
      d.qkv = f8_upload(W, {a + "q_a_proj", a + "kv_a_proj_with_mqa"});
      d.qb = f8_upload(W, {a + "q_b_proj"});
      d.gate = f8_upload(W, {a + "gate_proj"});
      d.oproj = f8_upload(W, {a + "o_proj"});
      const std::string ix = a + "core_attention.indexer.";
      d.iq = f8_upload(W, {ix + "wq_b"});
      d.ikw = lin_upload(W, {ix + "wk.weight", ix + "weights_proj.weight"});
      d.knw = up_bf16(W, ix + "k_norm.weight");
      d.knb = up_bf16(W, ix + "k_norm.bias");
      d.qan = up_bf16(W, a + "q_a_layernorm.weight");
      d.kvan = up_bf16(W, a + "kv_a_layernorm.weight");
      d.sink = up_f32(W, a + "core_attention.softmax_offset");
      d.U = up_vha(W, a + "vha_postmix_U", r);
      d.V = up_vha(W, a + "vha_postmix_V", r);
      if (a2a_w_) {  // P703: + gate 8 MiB, o_proj 32 MiB
        A2aW x;
        x.gate = f8_upload(*Wp, {a + "gate_proj"});
        x.oproj = f8_upload(*Wp, {a + "o_proj"});
        x.U = up_vha(W, a + "vha_postmix_U", 1 - r), x.V = up_vha(W, a + "vha_postmix_V", 1 - r);
        a2d_.push_back(x);
      }
      // kv_b_proj (a rank's 32 heads × (192 k_nope + 256 v) rows × 512): W_UKᵀ [32][512][192], W_UV [32][256][512] —
      // this rank's heads (and P2006's e4m3 bytes, scales), the peer's (bf16 only: the split prefill's other head group)
      auto kvb = [&](const Weights& X, bf16*& wuk, bf16*& wuv, uint8_t** wuk8, uint8_t** wuv8, float** kvs) {
        std::vector<int64_t> sh, ss;
        auto wb = X.slice(a + "kv_b_proj.weight", &sh);
        auto sc = as_f32(X, a + "kv_b_proj.weight_scale_inv", &ss);
        if (sh[0] != 32 * 448 || sh[1] != kKvLora) qlog::fail("model", "kv_b_proj shape");
        std::vector<uint16_t> uk(size_t(32) * 512 * 192), uv(size_t(32) * 256 * 512);
        std::vector<uint8_t> uk8(uk.size()), uv8(uv.size());  // P2006: the same elements as e4m3 bytes
        for (int h = 0; h < 32; h++)
          for (int i = 0; i < 448; i++)
            for (int k = 0; k < 512; k++) {
              const int row = h * 448 + i;
              const float v = e4m3_to_float(wb[(size_t)row * 512 + k]) * sc[(row / 128) * 4 + k / 128];
              if (i < 192) uk[((size_t)h * 512 + k) * 192 + i] = f_to_bf16_exact(v), uk8[((size_t)h * 512 + k) * 192 + i] = wb[(size_t)row * 512 + k];
              else uv[((size_t)h * 256 + (i - 192)) * 512 + k] = f_to_bf16_exact(v), uv8[((size_t)h * 256 + (i - 192)) * 512 + k] = wb[(size_t)row * 512 + k];
            }
        if (wuk8) {
          *wuk8 = dmalloc<uint8_t>(uk8.size());
          *wuv8 = dmalloc<uint8_t>(uv8.size());
          CUDA_CHECK(cudaMemcpy(*wuk8, uk8.data(), uk8.size(), cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(*wuv8, uv8.data(), uv8.size(), cudaMemcpyHostToDevice));
          *kvs = up_f32(sc);
        }
        wuk = dmalloc<bf16>(uk.size());
        wuv = dmalloc<bf16>(uv.size());
        CUDA_CHECK(cudaMemcpy(wuk, uk.data(), uk.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(wuv, uv.data(), uv.size() * 2, cudaMemcpyHostToDevice));
      };
      kvb(W, d.wuk, d.wuv, &d.wuk8, &d.wuv8, &d.kvs);
      kvb(*Wp, d.wukp, d.wuvp, nullptr, nullptr, nullptr);
      d.qbp = f8_upload(*Wp, {a + "q_b_proj"});
      {
        auto s0 = as_f32(W, a + "core_attention.softmax_offset"), s1 = as_f32(*Wp, a + "core_attention.softmax_offset");
        if (r) std::swap(s0, s1);
        s0.insert(s0.end(), s1.begin(), s1.end());
        d.sink64 = up_f32(s0);
      }
      n_dsa++;
    }
    auto& f = l->f;
    if (L == 0) {
      f.dense = true;
      f.gu = f8_upload(W, {p + "mlp.gate_proj", p + "mlp.up_proj"});
      f.down = f8_upload(W, {p + "mlp.down_proj"});
    } else {
      const std::string m = p + "block_sparse_moe.";
      f.router = lin_upload(W, {m + "gate.weight", m + "gate.weight_1"}, pack12_rc());  // P770 / P098
      f.bias = up_f32(W, m + "e_score_correction_bias");
      f.rscale = up_f32(W, m + "gate.routed_scaling_factor_param");
      f.fc1 = f8_upload(W, {m + "fc1_latent_proj"});
      f.fc2 = f8_upload(W, {m + "fc2_latent_proj"});
      f.lnorm = up_bf16(W, m + "latent_norm.weight");
      f.gu = f8_upload(W, {m + "shared_experts.w1", m + "shared_experts.w3"});
      f.down = f8_upload(W, {m + "shared_experts.w2"});
      if (shw_) {  // P706: + gate/up 8 MiB, down 4 MiB
        f.gup = f8_upload(*Wp, {m + "shared_experts.w1", m + "shared_experts.w3"});
        f.downp = f8_upload(*Wp, {m + "shared_experts.w2"});
      }
      f.ex = moe_upload(W, L);
      f.r0h = lin_rows(f.router, r * 256, 256), f.r1h = lin_rows(f.router, 512 + r * 256, 256);  // P700 views
      f.fc1h = f8_rows(f.fc1, r * 1024, 1024), f.fc2h = f8_rows(f.fc2, r * 2048, 2048);
    }
    L_.push_back(std::move(l));
    if (L % 6 == 5 || L == kLayers - 1)
      qlog::info("load", "rank%d · layers 0–%d · %.0f s", r, L,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  head_ = hc_head_upload(W);
  emb_half_ = patch::on(patch::embed_split);
  if (emb_half_) {  // P702 embed_split: rows rank·kVocabHalf … of the table (embed() exchanges the embedded rows)
    auto b = W.slice("model.embed_tokens.weight");
    const size_t hb = size_t(kVocabHalf) * kHidden * 2;
    if (b.size() != 2 * hb) qlog::fail("model", "embed_tokens: %zu bytes", b.size());
    embed_ = dmalloc<bf16>(hb / 2);
    CUDA_CHECK(cudaMemcpy(embed_, b.data() + size_t(r) * hb, hb, cudaMemcpyHostToDevice));
  } else {
    embed_ = up_bf16(W, "model.embed_tokens.weight");
  }
  final_norm_ = up_bf16(W, "model.norm.weight");
  // P013: lm_head's 12-bit copy for the decode kernel; P771 lm12_only: that copy alone (every lm_head read goes
  // through it: the target's R ≤ logit_rows rows, the draft's base logits with P801 off)
  lm_ = lin_upload(W, {"lm_head.weight"}, patch::on(patch::lm12_only) ? kPack12Only : kPack12Both);
  {
    auto rr = as_f32(W, "model.lm_head.multimax_ranges"), tt = as_f32(W, "model.lm_head.multimax_ts");
    std::vector<float> v(rr.begin(), rr.end());
    v.insert(v.end(), tt.begin(), tt.end());
    mm_ = up_f32(v);
  }
  inv_hca_ = up_f32(inv_yarn(160000.f, 16.f, 65536, 32, 1));
  inv_dsa_ = up_f32(inv_plain(8000000.f));
  Wp.reset();
  w_->drop_cache();
  // caches (model.h): the DSA rows' slot stride a whole 2^19 rows with the pool — one row count for both kinds, as the
  // kernels index them (dsa.h DsaCache::ctx) —, the compressed entries' a whole 2^18 entries (hca.h max_comp)
  const int S = c.slots;
  if (patch::on(patch::kv_pool)) pool_ = std::make_unique<KvPool>(1);
  cache_ = std::make_unique<Caches>(S, c.ctx, kKvSlack, pool_.get(), r);
  k_mla_ = cache_->pos_kind("dsa mla", kMlaRowBytes, n_dsa, 1, 256, 2, 1L << 19);
  k_idx_ = cache_->pos_kind("dsa idx", kIdxRowBytes, n_dsa, 1, 256, 2, 1L << 19);
  k_comp_ = cache_->pos_kind("hca comp", kKvRowBytes, n_hca, kRatio, 0, 1, 1L << 18);
  k_ring_ = cache_->state_kind("hca ring", size_t(kWindow) * kKvRowBytes, n_hca);
  k_cst_ = cache_->state_kind("hca state", size_t(kRatio) * 1024 * 4, n_hca);
  dsp_declare();
  if (pool_) {  // every slot's first pool_tokens positions (0: ctx); kv_pool_init sizes it to the room left
    const long pt = c.pool_tokens > 0 ? std::min<long>(c.pool_tokens, c.ctx) : c.ctx;
    if (!pool_->resize(size_t(S) * cache_->need(pt))) qlog::fail("kv pool", "%d slots × %ld tokens", S, pt);
    mem_d_ = mem_alloc(s_);
  }
  cache_->ready(s_);
  for (int i = 0; i < n_hca; i++) {
    const PosView v = cache_->pos(k_comp_, i);
    HcaCache h;
    h.ring = cache_->state(k_ring_, i).base;
    h.comp = v.base, h.max_comp = int(v.stride / kKvRowBytes);
    h.state = reinterpret_cast<float*>(cache_->state(k_cst_, i).base);
    hc_.push_back(h);
  }
  for (int i = 0; i < n_dsa; i++) {  // (this rank's local rows: a split kind's pos view)
    const PosView m = cache_->pos(k_mla_, i), x = cache_->pos(k_idx_, i);
    if (m.stride % kMlaRowBytes || x.stride % kIdxRowBytes || m.stride / kMlaRowBytes != x.stride / kIdxRowBytes)
      qlog::fail("model", "DSA cache strides %lld / %lld B", m.stride, x.stride);
    DsaCache d;
    d.mla = m.base, d.idx = x.base;
    d.ctx = int(m.stride / kMlaRowBytes), d.split = 1, d.rank = r;
    dc_.push_back(d);
  }
  hist_.assign(S, 0);
  // activations
  const size_t MR = c.max_rows;
  R_ = dmalloc<bf16>(MR * kHcDim);
  inp_ = dmalloc<bf16>(MR * kHidden);
  t1_ = dmalloc<bf16>(MR * 18432);
  t2_ = dmalloc<bf16>(MR * 8192);
  t3_ = dmalloc<bf16>(MR * 8192);
  t4_ = dmalloc<bf16>(MR * 8192);
  q_ = dmalloc<bf16>(MR * 16384);
  o_ = dmalloc<bf16>(MR * 16384);
  if (patch::on(patch::zc_a2a) && comm_->rdma()) {  // P707 (fixed at load): the o exchange's registered receive rows —
    // the own halves of every lane (≤ ⌈M/2⌉ + one row a lane; ≤ 16 lanes per 8192-row part)
    zr_rows_ = MR / 2 + 16 * ((MR + kMaxCall - 1) / kMaxCall) + 16;
    // (+ 256 B a row after them: the DSA prefill exchange's lse rows)
    zr_ = static_cast<uint8_t*>(comm_->zc_alloc(zr_rows_ * (kZcRowBytes + 256)));  // (both ranks: same size, same order)
    if (!zr_) zr_rows_ = 0;
    else zr_lse_ = reinterpret_cast<float*>(zr_ + zr_rows_ * kZcRowBytes);
  }
  aout_ = dmalloc<bf16>(MR * kHidden);
  fout_ = dmalloc<bf16>(MR * kHidden);
  mix_ = dmalloc<float>(MR * 72);
  post_ = dmalloc<float>(MR * 4);
  comb_ = dmalloc<float>(MR * 16);
  ckv_ = dmalloc<float>(MR * 1024);
  zp_ = dmalloc<float>(MR * kVhaRank * 512);
  lgr_ = dmalloc<float>(MR * 1024);
  part_ = dmalloc<float>(MR * 6144);
  {  // P261 sp_resid: in part_'s upper half (the MoE partials take its lower half, [MR, 6144] bf16, in both layouts)
    uint8_t* u = reinterpret_cast<uint8_t*>(part_) + MR * 12288;
    spq_ = reinterpret_cast<bf16*>(u), u += MR * 3200;
    spxq_ = u, u += MR * kHidden;
    spxs_ = u, u += MR * (kHidden / 128);
    sprt_ = u;  // + MR · 80 ≤ MR · 12288
  }
  d_own_ = dmalloc<int>(MR + c.logit_rows);
  d_trow_ = dmalloc<int>(MR);  // P4102
  wts_ = dmalloc<float>(MR * 64);
  mw_ = dmalloc<float>(MR * kTopK);
  xq_ = dmalloc<uint8_t>(MR * 8192);
  xs_ = dmalloc<uint8_t>(MR * 256);
  rows_ = dmalloc<uint8_t>(MR * kKvRowBytes);
  oq_ = dmalloc<uint8_t>(4 * MR * 4096);
  os_ = dmalloc<uint8_t>(4 * MR * 32);
  qf4_ = dmalloc<uint8_t>(MR * 64 * 64);
  qs_ = dmalloc<uint8_t>(MR * 256);
  d_ids_ = dmalloc<int>(MR);
  d_list_ = dmalloc<int>(MR * (kIdxTop + kWindow));
  d_cnt_ = dmalloc<int>(MR);
  d_moe_ids_ = dmalloc<int>(MR * kTopK);
  d_rows_ = dmalloc<int>(std::max(c.logit_rows, 1));
  d_meta_ = dmalloc<RowMeta>(MR);
  d_cmeta_ = dmalloc<RowMeta>(kWindow);  // server.checkpoint_inside
  // the position split (attn_dsa_a): decode-kind steps up to dec_rows_ rows (verify / copy rounds ≤ logit_rows)
  d_smeta_ = dmalloc<RowMeta>(MR);
  d_cnt2_ = dmalloc<int>(2 * MR + 2);
  dec_rows_ = std::max({c.logit_rows, c.slots, 128});
  cand_rows_ = std::max(std::min(int(MR), kMaxAttn), dec_rows_);
  if (sel_split_) cand_rows_ = std::max(cand_rows_, int(MR) + 1);  // P4101: every lane's records by step row
  dcand_ = dmalloc<DsaCand>(size_t(cand_rows_) * 2 * kIdxTop);
  slab_ = dmalloc<float>(size_t(3) * dec_rows_ * kDsaSlab);
  q576p_ = dmalloc<bf16>(size_t(dec_rows_) * 32 * 576);
  lse_ = dmalloc<float>((MR + 1) * 64);
  lse_rx_ = dmalloc<float>((MR + 1) * 64);
  hbuf_ = dmalloc<bf16>(size_t(c.logit_rows) * kHidden);
  lg_half_ = dmalloc<float>(size_t(c.logit_rows) * kVocabHalf);
  lg2_ = dmalloc<float>(size_t(2) * c.logit_rows * kVocabHalf);
  lg_ = dmalloc<float>(size_t(c.logit_rows) * kVocab);
  cand_ = dmalloc<SparseCand>(size_t(c.logit_rows) * kSparseRec);
  cand2_ = dmalloc<SparseCand>(size_t(2) * c.logit_rows * kSparseRec);
  size_t fws = 0;
  for (auto& l : L_) {
    for (const GemmLin* f : {&l->h.qkv, &l->h.qup, &l->h.gate, &l->h.woa, &l->h.oproj, &l->d.qkv, &l->d.qb, &l->d.gate,
                           &l->d.oproj, &l->d.iq, &l->f.gu, &l->f.down, &l->f.fc1, &l->f.fc2})
      if (f->w) fws = std::max(fws, gemm_ws_part(*f, std::min(c.max_rows, kMaxCall)));  // calls ≤ kMaxCall rows
  }
  gws_.part_bytes = fws;
  gws_.part = dmalloc<float>(std::max<size_t>(fws / 4, 1));
  aws_bytes_ = size_t(1) << 30;
  aws_ = dmalloc<float>(aws_bytes_ / 4);
  moe_ = moe_scratch(std::min(c.max_rows, kMaxCall));
  sp_ = dmalloc<uint8_t>(size_t(kSplitMaxRows) * kSplitRowBytes);  // P700 / P701 halves (1 MiB)
  build_program();  // (layer.cc: the op tables)
  malloc_trim(0);  // the loaders' freed host buffers back to the system (GB10: CUDA allocates from free pages)
  CUDA_CHECK(cudaDeviceSynchronize());
  size_t fr, tot;
  cudaMemGetInfo(&fr, &tot);
  if (pool_)
    qlog::ok("engine", "rank%d · %d layers (%d HCA · %d DSA) · %d slots · ≤ %d tokens a request · KV pool %zu chunks "
             "(P125) · %.0f s · %.1f GiB free", r, kLayers, n_hca, n_dsa, S, c.ctx, cache_->total_chunks(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), fr / 1073741824.0);
  else
    qlog::ok("engine", "rank%d · %d layers (%d HCA · %d DSA) · %d slots × %d tokens · %.0f s · %.1f GiB free", r, kLayers,
             n_hca, n_dsa, S, c.ctx, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
             fr / 1073741824.0);
}

// Everything the engine allocated goes back (tests/mem_report.py: "after close" ≈ "before init"): the draft, the layers'
// weights (P700 views are not owned), caches, activations, workspaces, taps, then the transports and the streams.
Engine::~Engine() {
  if (s_) cudaStreamSynchronize(s_);
  prog_.destroy(), prog_sp_.destroy(), prog_spt_.destroy();  // (their streams; before the comm and s_)
  comm_.reset();  // waits for its stream; RDMA proxy, QPs, pinned staging, NCCL
  dsp_.reset();
  for (auto& l : L_) {
    mhc_free(l->ha), mhc_free(l->hf);
    auto& h = l->h;
    for (GemmLin* f : {&h.qkv, &h.qup, &h.gate, &h.woa, &h.oproj}) gemm_free(*f);
    lin_free(h.comp);
    dfree(h.qn, h.kvn, h.cnw, h.ape, h.sink, h.U, h.V);
    auto& d = l->d;
    for (GemmLin* f : {&d.qkv, &d.qb, &d.gate, &d.oproj, &d.iq, &d.qbp}) gemm_free(*f);
    lin_free(d.ikw);
    dfree(d.qan, d.kvan, d.knw, d.knb, d.wuk, d.wuv, d.wuk8, d.wuv8, d.kvs, d.sink, d.U, d.V, d.wukp, d.wuvp, d.sink64);
    auto& f = l->f;
    for (GemmLin* x : {&f.gu, &f.down, &f.fc1, &f.fc2, &f.gup, &f.downp}) gemm_free(*x);
    lin_free(f.router);
    dfree(f.bias, f.rscale, f.lnorm);
    moe_free(f.ex), f.ex = nullptr;
  }
  L_.clear();
  for (auto* v : {&a2h_, &a2d_})  // P703
    for (auto& x : *v) gemm_free(x.gate), gemm_free(x.woa), gemm_free(x.oproj), dfree(x.U, x.V);
  a2h_.clear(), a2d_.clear();
  dfree(head_.fn, head_.sb);
  lin_free(lm_);
  dfree(embed_, final_norm_, mm_, inv_hca_, inv_dsa_);
  hc_.clear(), dc_.clear();  // (views of cache_)
  cache_.reset();
  pool_.reset();
  dfree(mem_d_);
  dfree(R_, inp_, t1_, t2_, t3_, t4_, q_, o_, aout_, fout_);
  dfree(mix_, post_, comb_, ckv_, zp_, lgr_, part_, wts_, mw_);
  dfree(xq_, xs_, rows_, oq_, os_, qf4_, qs_);
  dfree(d_ids_, d_list_, d_cnt_, d_moe_ids_, d_rows_, d_meta_, d_trow_, d_cmeta_);
  dfree(d_smeta_, d_cnt2_, dcand_, slab_, q576p_, lse_, lse_rx_);
  dfree(gws_.part, aws_, lg_half_, lg2_, lg_, sp_, hbuf_, cand_, cand2_);
  set_taps({});
  moe_scratch_free(moe_), moe_ = nullptr;
  w_.reset();
  if (s_) cudaStreamDestroy(s_);
  malloc_trim(0);
}

// ---- the caches (P125 kv_pool, P146 prefix_ckpt) ----------------------------------------------------------------
namespace {
double mem_free_local() {  // MemAvailable (GiB): GB10's driver takes page cache back for CUDA memory
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) qlog::fail("kv pool", "cannot read /proc/meminfo");
  char k[64], u[16];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %15s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemAvailable:")) v = x;
  std::fclose(f);
  if (v < 0) qlog::fail("kv pool", "no MemAvailable in /proc/meminfo");
  return v / 1048576.0;
}
}  // namespace

void Engine::reset(int slot) {
  hist_.at(slot) = 0;
  cache_->reset(slot, s_);
}

long Engine::ckpt_restore(int slot, int id) {
  const long q = cache_->ckpt_restore(slot, id, hist_.at(slot), s_);
  if (q >= 0) hist_[slot] = int(q);
  return q;
}

long Engine::ckpt_share(int dst, int id) {
  const int src = cache_->ckpt_slot(id);
  if (src < 0 || src >= c_.slots || src == dst)
    qlog::fail("ckpt", "share to slot %d from buffer %d (slot %d)", dst, id, src);
  if (hist_.at(dst)) qlog::fail("ckpt", "share: slot %d holds %d positions (reset it first)", dst, hist_[dst]);
  const long q = cache_->ckpt_share(dst, id, hist_.at(src), s_);
  if (q >= 0) hist_[dst] = int(q);
  return q;
}

std::vector<double> Engine::mem_free_gib() {
  if (!mem_d_) mem_d_ = mem_alloc(s_);  // (P125 off: on the first call)
  const float v[2] = {float(mem_free_local()), 0.f};
  CUDA_CHECK(cudaMemcpyAsync(mem_d_, v, 8, cudaMemcpyHostToDevice, s_));
  comm_->all_gather_f32(mem_d_, mem_d_ + 4, 2, s_);  // [rank0 ‖ rank1], 2 floats each
  float h[4];
  CUDA_CHECK(cudaMemcpyAsync(h, mem_d_ + 4, 16, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return {double(h[0]), double(h[2])};
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  if (!pool_) return 0;
  for (int s = 0; s < c_.slots; s++) reset(s);
  CUDA_CHECK(cudaDeviceSynchronize());
  malloc_trim(0);
  const size_t have = pool_->total_chunks();
  const auto f = mem_free_gib();  // both ranks: the same numbers, so the same chunk count
  const double room = std::min(f[0], f[1]) - reserve_gib;
  long want = long(have) + long(std::floor(room * 1073741824.0 / KvPool::kChunk));
  if (max_gib > 0) want = std::min(want, long(max_gib * 1073741824.0 / KvPool::kChunk));
  const size_t least = cache_->need(std::min<long>(c_.ctx, c_.max_rows + c_.logit_rows));
  if (want < long(least))
    qlog::fail("kv pool", "room for %.2f GiB of caches (MemAvailable rank0 %.1f, rank1 %.1f GiB, %.1f GiB kept free%s) — not "
               "even one %d-token sequence", want * double(KvPool::kChunk) / 1073741824.0, f[0], f[1], reserve_gib,
               max_gib > 0 ? ", capped" : "", c_.max_rows + c_.logit_rows);
  if (!pool_->resize(size_t(want))) qlog::fail("kv pool", "resize to %ld chunks: chunks still mapped", want);
  auto g = mem_free_gib();
  // a chunk takes a little more than its 2 MiB (the driver's bookkeeping: ~2 % measured, 0.23 GiB for 5,931 chunks):
  // what took a node under the reserve goes back — the same count on both ranks (both see both nodes' numbers)
  const long added = want - long(have);
  long drop = 0;
  for (int k = 0; k < 2 && added > 0; k++) {
    const double per = (f[k] - g[k]) / double(added);  // GiB a new chunk took on rank k
    if (g[k] < reserve_gib && per > 0) drop = std::max(drop, long(std::ceil((reserve_gib - g[k]) / per)));
  }
  if (drop) {
    want = std::max(long(have), want - drop);
    if (want < long(least)) qlog::fail("kv pool", "after the chunks' overhead: not even one sequence");
    if (!pool_->resize(size_t(want))) qlog::fail("kv pool", "resize to %ld chunks", want);
    g = mem_free_gib();
  }
  // one request at most: the longest sequence the whole pool holds (≤ ctx)
  long lo = 0, hi = c_.ctx;
  while (lo < hi) {
    const long m = (lo + hi + 1) / 2;
    if (cache_->need(m) <= size_t(want)) lo = m;
    else hi = m - 1;
  }
  // (the DSA rows split by position: half a token's on each rank)
  const double per_tok =
      double(dc_.size()) * (kMlaRowBytes + kIdxRowBytes) / 2 + double(hc_.size()) * kKvRowBytes / kRatio;
  qlog::ok("kv pool", "rank%d · %ld chunks · %.2f GiB · ≈ %.2fM tokens (%.0f B a token; one request ≤ %ld) · MemAvailable "
           "rank0 %.2f, rank1 %.2f GiB (before: %.2f / %.2f, %.1f kept free%s; %ld chunks back for their overhead)",
           c_.rank, want, want * double(KvPool::kChunk) / 1073741824.0, want * double(KvPool::kChunk) / per_tok / 1e6,
           per_tok, lo, g[0], g[1], f[0], f[1], reserve_gib, max_gib > 0 ? ", capped" : "", drop);
  return size_t(want);
}

GemmAct Engine::act(const bf16* x, int ldx, int M, int k, int group) {
  // P1002 f8_fuse_act: the decode GEMMs quantize x themselves (x stays intact until the last GEMM that reads it)
  if (group == 128 && gemm_act_in_cta(M)) return gemm_ax(x, ldx, xq_, xs_, k);
  gemm_act_quant_e8(x, ldx, M, k, group, xq_, k, xs_, s_);
  return gemm_aq(xq_, xs_, k);
}

// the GEMMs of a call site on one activation (gemm.h; e8b chooses its schedule by M: the kind is not read)
void Engine::mm(std::initializer_list<GemmOut> o, const GemmAct& a, int M, const GemmAux* aux) {
  gemm(kGemmDec, o.begin(), int(o.size()), a, M, gws_, s_, false, aux);
}

// (positions rise within a sequence: a range's largest is at its last row in each sequence; both key bounds rise with
// the position. An odd last lane's scratch row M: none)
Engine::Span Engine::span(int o, int n) const {
  Span ln{o, n, 0, 0, 0};
  const int e = std::min(o + n, M_);
  for (size_t b = 0; b + 1 < ss_.size(); b++) {
    const int z = std::min(e, ss_[b + 1]);
    if (std::max(o, ss_[b]) < z) ln.max_pos = std::max(ln.max_pos, meta_[z - 1].pos);
  }
  if (e > o) {
    const int p = ln.max_pos;
    ln.max_hca = (p + 1) / kRatio + std::min(p + 1, kWindow), ln.max_dsa = std::min(p + 1, kIdxTop + kWindow);
  }
  return ln;
}
int Engine::lane_of(int row) const {
  int k = 0;
  while (k + 1 < lanes_.n() && row >= lanes_.off(k + 1)) k++;
  return k;
}
int Engine::owner(int row) const {
  if (lanes_.empty()) return 0;
  const int k = lane_of(row);
  return row - lanes_.off(k) < lanes_.part(k) ? 0 : 1;
}

// ---- attention: HCA -------------------------------------------------------------------------------------------------
// Patches inside, per call on its M rows: P700 tp_split (M ≤ 16: kv + compressor as column halves, gathered), P1005
// f8_fuse_ops (q / kv norms, σ, z ⊙ gate inside the GEMM launches), P2201 hca_fuse (the 3-launch HCA chain).

void Engine::attn_hca_a(Layer& l, int il, const Span& ln, bool sp, bool a2a) {
  auto& h = l.h;
  const int M = ln.n, o = ln.o;
  const RowMeta* meta = d_meta_ + ln.o;
  bf16 *inp = at(inp_, o, kHidden), *t1 = at(t1_, o, 1536), *t2 = at(t2_, o, kQLora), *t3 = at(t3_, o, 4096);
  bf16 *t4 = at(t4_, o, kHeadDim), *q = at(q_, o, 16384), *ob = at(o_, o, 16384);
  float *zp = at(zp_, o, size_t(kVhaRank) * kHeadDim), *ckv = at(ckv_, o, 1024);
  uint8_t* rows = at(rows_, o, kKvRowBytes);
  // sp: q_down + kv (t1) and the compressor (ckv) of the call's rows are there already (attn_front)
  GemmAct xa;
  if (!sp) {
    xa = act(inp, kHidden, M, kHidden, 128);
    chk(s_, "act", __LINE__);
  }
  const bool tps = split_rows(M) && patch::on(patch::hca_fuse);
  if (tps) {  // P700: q_down whole; kv and the compressor as this rank's column halves, gathered in one call
    bf16* kvh = reinterpret_cast<bf16*>(sp_);
    float *ckh = reinterpret_cast<float*>(sp_ + size_t(kSplitMaxRows) * 512), *cgh = ckh + size_t(kSplitMaxRows) * 256;
    mm({{&h.qv, t1, 1536}, {&h.kvh, kvh, 256}}, xa, M);
    chk(s_, "f8_forward", __LINE__);
    if (patch::on(patch::lin_pair)) {  // P114: both halves in one launch
      lin_forward_f32_pair(h.cvh, h.cgh, inp, ckh, cgh, M, s_);
    } else {
      lin_forward_f32(h.cvh, inp, ckh, M, s_);
      lin_forward_f32(h.cgh, inp, cgh, M, s_);
    }
    chk(s_, "lin_forward_f32", __LINE__);
    const AgPiece pc[3] = {{kvh, t1 + kQLora, 512, 1536 * 2, 0, 512, 512},
                           {ckh, ckv, 1024, 4096, 0, 1024, 1024},
                           {cgh, ckv, 1024, 4096, 2048, 1024, 1024}};
    comm_->all_gather_rows(pc, 3, M, s_);
    chk(s_, "comm_->all_gather_rows", __LINE__);
  } else {
    if (!sp) mm({{&h.qkv, t1, 1536}}, xa, M);
    chk(s_, "f8_forward", __LINE__);
  }
  // P1005 f8_fuse_ops: q_norm as q_up + gate's activation op, kv_norm as its side RMSNorm, σ as gate's epilogue (later:
  // z ⊙ gate as o_proj's activation op) — the misc kernels' bits, without their launches
  const bool fz = gemm_ops_ok(M);
  if (fz) {
    const GemmAux kv{t1 + kQLora, 1536, h.kvn, kHeadDim, t4, kHeadDim};
    if (a2a)  // P703: the gate on the row owner (attn_own)
      mm({{&h.qup, q, 16384}}, gemm_ax(t1, 1536, xq_, xs_, kQLora, kProNorm, h.qn, 0), M, &kv);
    else
      mm({{&h.qup, q, 16384}, {&h.gate, t3, 4096, kEpiSigmoid}},
         gemm_ax(t1, 1536, xq_, xs_, kQLora, kProNorm, h.qn, 0), M, &kv);
    chk(s_, "f8_forward", __LINE__);
  } else {
    rmsnorm(t1, 1536, h.qn, M, kQLora, t2, kQLora, s_);
    chk(s_, "rmsnorm", __LINE__);
    rmsnorm(t1 + kQLora, 1536, h.kvn, M, kHeadDim, t4, kHeadDim, s_);
    chk(s_, "rmsnorm", __LINE__);
    GemmAct qa = act(t2, kQLora, M, kQLora, 128);
    chk(s_, "act", __LINE__);
    mm({{&h.qup, q, 16384}, {&h.gate, t3, 4096}}, qa, M);  // P1004: one launch at decode
    chk(s_, "f8_forward", __LINE__);
  }
  // P2201 hca_fuse: q_prep happens inside the attention (q_ read raw); kv_rows + compress → hca_pre; the compressor
  // state update and the ring store move after the attention into hca_post (with vha_out); vha_partial is fused.
  // Lanes (hca.h row contract): every pointer here is advanced to the call's first row o, and the lane's RowMeta carry
  // r0 − o (step(): d_meta_), so the step's keys — the window rows in rows_, a closing group's compressor rows in
  // ckv_, written by this or an earlier lane — are read at their absolute rows.
  const bool fuse = patch::on(patch::hca_fuse);
  if (!fuse) {
    hca_q_prep(q, meta, inv_hca_, M, s_);
    chk(s_, "hca_q_prep", __LINE__);
  }
  if (!fz) {
    sigmoid_inplace(t3, size_t(M) * 4096, s_);
    chk(s_, "sigmoid_inplace", __LINE__);
  }
  if (fuse) {
    if (!tps && !sp) lin_forward_f32(h.comp, inp, ckv, M, s_);  // (P700 / sp: there already)
    chk(s_, "lin_forward_f32", __LINE__);
    if (verify_) dsp_stash(il, o, M);  // DSpark verify: the compressor projections, for a rejected group close
    hca_pre(t4, kHeadDim, ckv, h.ape, h.cnw, meta, inv_hca_, M, rows, hc_[il], aws_, aws_bytes_, s_);
    chk(s_, "hca_pre", __LINE__);
    hca_attn_fused(q, rows, meta, hc_[il], h.sink, inv_hca_, h.U, M, ln.max_hca, ob, zp, aws_, aws_bytes_, s_);
    chk(s_, "hca_attn_fused", __LINE__);
  } else {
    hca_kv_rows(t4, kHeadDim, meta, inv_hca_, M, rows, s_);
    chk(s_, "hca_kv_rows", __LINE__);
    lin_forward_f32(h.comp, inp, ckv, M, s_);
    chk(s_, "lin_forward_f32", __LINE__);
    if (verify_) dsp_stash(il, o, M);
    hca_compress(ckv, h.ape, h.cnw, meta, inv_hca_, M, hc_[il], s_);
    chk(s_, "hca_compress", __LINE__);
    hca_attn(q, rows, meta, hc_[il], h.sink, M, ln.max_hca, ob, aws_, aws_bytes_, s_);
    chk(s_, "hca_attn", __LINE__);
    hca_ring_store(rows, meta, M, hc_[il], s_);
    chk(s_, "hca_ring_store", __LINE__);
    vha_partial(ob, kHeadDim, h.U, M, zp, s_);
    chk(s_, "vha_partial", __LINE__);
  }
}

void Engine::attn_hca_b(Layer& l, int il, const Span& ln) {
  auto& h = l.h;
  const int M = ln.n, o = ln.o;
  const RowMeta* meta = d_meta_ + ln.o;
  bf16 *t2 = at(t2_, o, 4096), *t3 = at(t3_, o, 4096), *t4 = at(t4_, o, 4096), *ob = at(o_, o, 16384);
  bf16* aout = at(aout_, o, kHidden);
  const float* zp = at(zp_, o, size_t(kVhaRank) * kHeadDim);
  if (patch::on(patch::hca_fuse)) {
    hca_post(ob, zp, h.V, meta, inv_hca_, at(rows_, o, kKvRowBytes), at(ckv_, o, 1024), h.ape, M, hc_[il], oq_, os_, s_);
    chk(s_, "hca_post", __LINE__);
    ci_hca(il, h.ape, o, M);  // (server.checkpoint_inside)
  } else {
    hca_vha_out(ob, zp, h.V, meta, inv_hca_, M, oq_, os_, s_);
    chk(s_, "hca_vha_out", __LINE__);
  }
  GemmAct ga = gemm_aq(oq_, os_, 4096);  // wo_a's 4 row groups: activation blocks [4][M][4096]
  ga.gx = long(M) * 4096, ga.gs = long(M) * 32;
  if (gemm_ops_ok(M) && gemm_epi_in_store(h.woa, M, kEpiMulQ, gws_)) {
    // P1008 f8_tile_epi: z ⊙ gate quantized as o_proj's FP8 activation in wo_a's store (z itself not written)
    mm({{&h.woa, nullptr, 4096, kEpiMulQ, t3, 4096, xq_, xs_}}, ga, M);
    chk(s_, "f8_forward", __LINE__);
    mm({{&h.oproj, aout, kHidden}}, gemm_aq(xq_, xs_, 4096), M);
    chk(s_, "f8_forward", __LINE__);
  } else if (gemm_ops_ok(M)) {  // P1005: z ⊙ gate as o_proj's activation op
    mm({{&h.woa, t4, 4096}}, ga, M);
    chk(s_, "f8_forward", __LINE__);
    mm({{&h.oproj, aout, kHidden}}, gemm_ax(t4, 4096, xq_, xs_, 4096, kProMul, t3, 4096), M);
    chk(s_, "f8_forward", __LINE__);
  } else {
    mm({{&h.woa, t4, 4096}}, ga, M);
    chk(s_, "f8_forward", __LINE__);
    mul_bf16(t4, 4096, t3, 4096, M, 4096, t2, 4096, s_);
    chk(s_, "mul_bf16", __LINE__);
    GemmAct za = act(t2, 4096, M, 4096, 128);
    chk(s_, "act", __LINE__);
    mm({{&h.oproj, aout, kHidden}}, za, M);
    chk(s_, "f8_forward", __LINE__);
  }
}

// ---- attention: DSA -------------------------------------------------------------------------------------------------
// _a: x → q / kv / indexer → top-2048 select → MLA attention → VHA z partial; _b: z → gate → o_proj partial. P1005
// inside (q_a / kv_a norms, σ), per call on its M rows.

// The DSA attention under the position split (dsa.h; design.md "TP = 2"). Each rank holds the MLA / indexer rows of its
// positions (256-token pages alternate), selects over them and attends with all 64 heads over its share of the keys;
// the two ranks' candidates and attention partials are merged exactly:
//   selection  rows with more than kIdxTop candidates: this rank's top kIdxTop of its candidates (dsa_select on the
//              local rows) with their logits (dsa_cand) → both ranks' records all-gathered → dsa_sel_merge: the global
//              top kIdxTop (dsa_select's set and order on the whole cache) + the window, this rank's share as local rows
//   decode     (decode / verify / draft steps) q576 of this rank's heads rides the candidates' all-gather; the
//              attention of both head groups → f32 partials (no sink); the peer's group to the peer, its partial of
//              this rank's heads back → dsa_merge_lat (one more level of the chunk merge, rank order, the sink) → olat;
//              then W_UV, VHA and o_proj as before (2 more collectives a layer)
//   prefill    (prefill chunks; the prefill rule, gate --pf) q of all 64 heads from q_b whole (d.qbp) and W_UK of both
//              groups; the partials (o / l bf16, lse) through W_UV of both groups → V [rows, 64 × 256] (in q_'s rows);
//              P703 lanes: the peer's rows of V + lse to their owner (the op's exchange), merged there in V space
//              (attn_own); otherwise the peer's 32 heads of every row to the peer, dsa_merge_v of this rank's heads,
//              then as before
// The selection records: phase 0 at the records buffer's first rows (≤ cand_rows_ a call); P4101 (phases 1 / 2) by
// step row (every lane's records outstanding at once: cand_rows_ ≥ max_rows).
void Engine::attn_dsa_a(Layer& l, int id, const Span& ln, bool sp, bool a2a, int phase, bool lanes) {
  auto& d = l.d;
  const int M = ln.n, o = ln.o, r = c_.rank;
  const RowMeta* meta = d_meta_ + ln.o;
  const bool pf = step_prefill();
  if (!pf && M > dec_rows_) qlog::fail("dsa", "a decode-kind step of %d rows (the split's decode partials: %d)", M, dec_rows_);
  if ((phase ? o + M : M) > cand_rows_) qlog::fail("dsa", "rows %d + %d (selection records: %d)", phase ? o : 0, M, cand_rows_);
  if (phase && !pf) qlog::fail("dsa", "attn_dsa_a phases: prefill only");
  DsaCand* cand = phase ? dcand_ + size_t(o) * 2 * kIdxTop : dcand_;
  // (sp: q_a ‖ kv_a gathered into spq_ — t1_ holds the earlier lanes' q576 then — and the indexer's k ‖ weights into
  // kw, both by attn_front)
  bf16 *inp = at(inp_, o, kHidden), *t1 = at(sp ? spq_ : t1_, o, 1600), *t2 = at(t2_, o, kQLora);
  bf16* t3 = at(t3_, o, 8192);
  const int ldq = pf ? 16384 : 8192;  // q_b out: decode this rank's 32 heads, prefill all 64 (head h at cols 256h)
  bf16 *t4 = at(t4_, o, kKvLora), *q = at(q_, o, ldq), *qi = at(o_, o, 16384), *kw = at(aout_, o, 192);
  bf16 *q576 = at(t1_, o, 32 * 576), *olat = at(o_, o, 32 * 512);
  uint8_t *qf4 = at(qf4_, o, 64 * 64), *qs = at(qs_, o, 256);
  float *wts = at(wts_, o, 64), *zp = at(zp_, o, size_t(kVhaRank) * kMlaV);
  int *list = at(d_list_, o, kIdxTop + kWindow), *cnt = d_cnt_ + o, *cnt2 = d_cnt2_ + 2 * o;
  const DsaCache dc = dc_[id];
  const bool sel_any = ln.max_pos - kWindow + 1 > kIdxTop;
  bf16 *qown = pf ? q + r * 8192 : q, *qpeer = q + (1 - r) * 8192;  // (qpeer: prefill)
  if (phase != 2) {  // (phase 2: done by phase 1)
    if (!sp) {
      GemmAct xa = act(inp, kHidden, M, kHidden, 128);
      chk(s_, "act", __LINE__);
      mm({{&d.qkv, t1, 1600}}, xa, M);
      chk(s_, "f8_forward", __LINE__);
    }
    if (gemm_ops_ok(M)) {  // P1005 f8_fuse_ops: q_a norm as the activation op, kv_a norm as the side RMSNorm, σ as
                          // gate's epilogue
      const GemmAux kv{t1 + kQLora, 1600, d.kvan, kKvLora, t4, kKvLora};
      const GemmAct qa = gemm_ax(t1, 1600, xq_, xs_, kQLora, kProNorm, d.qan, 0);
      if (pf) {
        mm({{&d.qb, qown, 16384}, {&d.qbp, qpeer, 16384}, {&d.iq, qi, 16384}}, qa, M, &kv);
        if (!a2a)  // (P703: the gate on the row owner, attn_own)
          mm({{&d.gate, t3, 8192, kEpiSigmoid}}, gemm_ax(t1, 1600, xq_, xs_, kQLora, kProNorm, d.qan, 0), M);
      } else {
        mm({{&d.qb, q, 8192}, {&d.gate, t3, 8192, kEpiSigmoid}, {&d.iq, qi, 16384}}, qa, M, &kv);
      }
      chk(s_, "f8_forward", __LINE__);
    } else {
      rmsnorm(t1, 1600, d.qan, M, kQLora, t2, kQLora, s_);
      chk(s_, "rmsnorm", __LINE__);
      rmsnorm(t1 + kQLora, 1600, d.kvan, M, kKvLora, t4, kKvLora, s_);
      chk(s_, "rmsnorm", __LINE__);
      GemmAct qa = act(t2, kQLora, M, kQLora, 128);
      chk(s_, "act", __LINE__);
      // q_b, gate, indexer q [M, 64, 128] — P1004: one launch at decode
      if (pf) {
        mm({{&d.qb, qown, 16384}, {&d.qbp, qpeer, 16384}, {&d.iq, qi, 16384}}, qa, M);
        mm({{&d.gate, t3, 8192}}, qa, M);
      } else {
        mm({{&d.qb, q, 8192}, {&d.gate, t3, 8192}, {&d.iq, qi, 16384}}, qa, M);
      }
      chk(s_, "f8_forward", __LINE__);
      sigmoid_inplace(t3, size_t(M) * 8192, s_);
      chk(s_, "sigmoid_inplace", __LINE__);
    }
    if (!sp) lin_forward(d.ikw, inp, kw, M, s_);  // indexer k ‖ weights [M, 192]
    dsa_mla_rows(t4, kKvLora, t1 + 1536, 1600, meta, inv_dsa_, M, dc, s_);  // (this rank's positions)
    chk(s_, "dsa_mla_rows", __LINE__);
    dsa_idx_prep(kw, qi, d.knw, d.knb, meta, inv_dsa_, M, dc, qf4, qs, wts, s_, 16384);
    chk(s_, "dsa_idx_prep", __LINE__);
    // this rank's top kIdxTop of its own candidates (the select on its local rows) and their logits → cand[row][rank]
    if (sel_any) {
      const int smax = dsa_nloc(ln.max_pos - kWindow + 1, r) + kWindow - 1;
      // (P2107 dsa_sel_rec: the prefill selects write the records themselves — 1: all, 2: the rows that select)
      const int rec = dsa_select(qf4, qs, wts, d_smeta_ + o, dc, M, smax, list, cnt, aws_, aws_bytes_, s_, cand, meta);
      chk(s_, "dsa_select", __LINE__);
      if (rec != 1) {
        dsa_cand(qf4, qs, wts, meta, dc, M, list, cand, s_, rec == 2);
        chk(s_, "dsa_cand", __LINE__);
      }
    }
  }
  if (phase == 1) return;  // (the records' exchange: the op's collective)
  constexpr long kRec = long(kIdxTop) * sizeof(DsaCand);  // a rank's records of a row (16 KiB)
  const AgPiece pk{cand + r * kIdxTop, cand, 2 * kRec, 2 * kRec, 0, kRec, int(kRec)};
  // an exchange as an all-gather piece (a2a's form): this rank's rows at send (row stride w = its width) go to the
  // peer's recv; the peer's arrive at recv here; this rank's part lands in place
  auto xpiece = [&](const void* send, void* recv, long ld, int w) {
    char *sr = static_cast<char*>(const_cast<void*>(send)), *rv = static_cast<char*>(recv);
    return r == 0 ? AgPiece{sr, sr, ld, ld, 0, rv - sr, w} : AgPiece{sr, rv, ld, ld, 0, sr - rv, w};
  };
  auto q_side = [&](int g, bf16* dst) {  // q576 [M, 32, 576] of head group g (rank g's heads) = [q_nope · W_UK ‖ q_pe]
    const bf16* qg = pf ? q + g * 8192 : q;
    dsa_q_pe(qg, meta, inv_dsa_, M, dst, s_, ldq);
    chk(s_, "dsa_q_pe", __LINE__);
    if (g != r || !dsa_bmm_f8(qg, ldq, 256, d.wuk8, d.kvs, 0, 32, kKvLora, kMlaNope, M, dst, 32 * 576, 576, s_))  // P2006
      dsa_bmm(qg, ldq, 256, g == r ? d.wuk : d.wukp, 32, kKvLora, kMlaNope, M, dst, 32 * 576, 576, s_);
    chk(s_, "dsa_bmm", __LINE__);
  };
  if (!pf) {  // ---- decode / verify / draft rows
    q_side(r, q576);
    AgPiece pc[2];
    int np = 0;
    if (sel_any) pc[np++] = pk;
    pc[np++] = xpiece(q576, q576p_, 32 * 576 * 2, 32 * 576 * 2);  // the peer's heads' q576 → q576p_
    comm_->all_gather_rows(pc, np, M, s_);
    chk(s_, "comm_->all_gather_rows", __LINE__);
    dsa_sel_merge(cand, meta, M, r, list, cnt, cnt2, s_);
    chk(s_, "dsa_sel_merge", __LINE__);
    float *pa = slab_, *pb = slab_ + size_t(dec_rows_) * kDsaSlab, *pr = slab_ + size_t(2) * dec_rows_ * kDsaSlab;
    const DsaPart A{pa}, B{pb};
    dsa_attn(q576, list, cnt, meta, dc, nullptr, M, ln.max_dsa, olat, aws_, aws_bytes_, s_, &A);    // this rank's heads
    dsa_attn(q576p_, list, cnt, meta, dc, nullptr, M, ln.max_dsa, olat, aws_, aws_bytes_, s_, &B);  // the peer's
    chk(s_, "dsa_attn", __LINE__);
    const AgPiece px = xpiece(pb, pr, long(kDsaSlab) * 4, kDsaSlab * 4);  // → the peer; its partial of ours → pr
    comm_->all_gather_rows(&px, 1, M, s_);
    chk(s_, "comm_->all_gather_rows", __LINE__);
    dsa_merge_lat(r ? pr : pa, r ? pa : pr, cnt2, d.sink, M, olat, s_);
    chk(s_, "dsa_merge_lat", __LINE__);
    if (!dsa_bmm_f8(olat, 32 * 512, 512, d.wuv8, d.kvs, 1, 32, kMlaV, kKvLora, M, q, 8192, 256, s_))  // P2006
      dsa_bmm(olat, 32 * 512, 512, d.wuv, 32, kMlaV, kKvLora, M, q, 8192, 256, s_);
    chk(s_, "dsa_bmm", __LINE__);
    vha_partial(q, kMlaV, d.U, M, zp, s_);
    chk(s_, "vha_partial", __LINE__);
    return;
  }
  // ---- prefill rows: both head groups here, V = W_UV of each group's partial in q's columns of the group
  int tc = -1;
  if (phase == 0 && sel_any) {  // (under the first group's q_side; phase 2: the op before exchanged them)
    tc = lanes ? comm_->all_gather_rows_async(&pk, 1, M, s_) : (comm_->all_gather_rows(&pk, 1, M, s_), -1);
    chk(s_, "comm_->all_gather_rows", __LINE__);
  }
  float* lse = lse_ + size_t(o) * 64;  // [rows][64 heads]
  for (int k = 0; k < 2; k++) {
    const int g = k ? 1 - r : r;
    q_side(g, q576);
    if (k == 0) {
      comm_->join(tc, s_);
      dsa_sel_merge(cand, meta, M, r, list, cnt, cnt2, s_);
      chk(s_, "dsa_sel_merge", __LINE__);
    }
    DsaPart P;
    P.o = olat, P.ldo = 32 * 512, P.lse = lse + g * 32, P.ldl = 64;
    dsa_attn(q576, list, cnt, meta, dc, nullptr, M, ln.max_dsa, olat, aws_, aws_bytes_, s_, &P);
    chk(s_, "dsa_attn", __LINE__);
    bf16* vg = q + g * 8192;  // (q's group-g columns: used by q_side above)
    if (g != r || !dsa_bmm_f8(olat, 32 * 512, 512, d.wuv8, d.kvs, 1, 32, kMlaV, kKvLora, M, vg, 16384, 256, s_))
      dsa_bmm(olat, 32 * 512, 512, g == r ? d.wuv : d.wuvp, 32, kMlaV, kKvLora, M, vg, 16384, 256, s_);
    chk(s_, "dsa_bmm", __LINE__);
  }
  if (a2a) return;  // (P703: V and lse of the peer's rows to their owner — the op's exchange)
  // the peer's 32 heads of every row (V, lse) to the peer; its partial of this rank's heads → o_ / lse_rx_
  bf16* vp = at(o_, o, 16384);
  float* lp = lse_rx_ + size_t(o) * 64 + r * 32;
  const AgPiece pc[2] = {xpiece(qpeer, vp, 16384 * 2, 8192 * 2), xpiece(lse + (1 - r) * 32, lp, 64 * 4, 32 * 4)};
  comm_->all_gather_rows(pc, 2, M, s_);
  chk(s_, "comm_->all_gather_rows", __LINE__);
  const float* lo = lse + r * 32;
  dsa_merge_v(r ? vp : qown, 16384, r ? lp : lo, 64, r ? qown : vp, 16384, r ? lo : lp, 64, cnt2, d.sink, 32, M, qown,
              16384, s_);  // → this rank's heads of V, in place
  chk(s_, "dsa_merge_v", __LINE__);
  vha_partial(qown, kMlaV, d.U, M, zp, s_, 16384);
  chk(s_, "vha_partial", __LINE__);
}

void Engine::attn_dsa_b(Layer& l, int id, const Span& ln) {
  auto& d = l.d;
  const int M = ln.n, o = ln.o;
  const bool pf = step_prefill();  // (prefill: this rank's heads of V in q_'s rows of 16384, attn_dsa_a)
  bf16 *q = pf ? at(q_, o, 16384) + c_.rank * 8192 : at(q_, o, 8192), *t2 = at(t2_, o, 8192), *t3 = at(t3_, o, 8192);
  bf16* aout = at(aout_, o, kHidden);
  const float* zp = at(zp_, o, size_t(kVhaRank) * kMlaV);
  GemmAct ya = gemm_aq(xq_, xs_, 8192);
  if (!pf || !dsa_vha_gate_q(q, zp, d.V, t3, M, xq_, xs_, s_, 16384)) {  // (P1018 dsa_vha_q: prefill, M > 16)
    dsa_vha_gate(q, zp, d.V, t3, M, t2, s_, pf ? 16384 : 0);
    chk(s_, "dsa_vha_gate", __LINE__);
    ya = act(t2, 8192, M, 8192, 128);
  }
  chk(s_, "act", __LINE__);
  mm({{&d.oproj, aout, kHidden}}, ya, M);
  chk(s_, "f8_forward", __LINE__);
  (void)id;
}

// ---- FFN ------------------------------------------------------------------------------------------------------------
// ffn_a: router → routing, fc1 (latent) + shared gate/up, experts, shared down → [latent ‖ shared] (the caller's
// all-reduce); ffn_b (after it): latent_norm → fc2, + shared. Per call on its M rows: P700 tp_split (M ≤ 16: router,
// fc1, fc2 as column halves, gathered), P1005 f8_fuse_ops (the latent's MXFP8 copy, SiTU, latent_norm, + shared inside
// the GEMM launches).

// the MoE's all-reduced partials (bf16 inside the fp32 buffer part_): one call — rows of [latent 2048 ‖ shared 4096]
// (one all-reduce); the SP table — latent [rows, 2048] and shared [rows, 4096] in two blocks (separate reduce-scatters)
void Engine::ffn_bufs(bool lanes, bf16*& pl, int& ldl, bf16*& ps, int& lds) const {
  pl = reinterpret_cast<bf16*>(part_);
  if (lanes) ldl = kLatent, ps = pl + size_t(c_.max_rows) * kLatent, lds = kHidden;
  else ldl = 6144, ps = pl + kLatent, lds = 6144;
}

void Engine::ffn_a(Layer& l, const Span& ln) {
  auto& f = l.f;
  const int M = ln.n, o = ln.o;
  bf16 *inp = at(inp_, o, kHidden), *t1 = at(t1_, o, f.dense ? 14336 : 2048), *t2 = at(t2_, o, f.dense ? 7168 : kLatent);
  bf16 *t3 = at(t3_, o, 1024), *fout = at(fout_, o, kHidden);
  float *lgr = at(lgr_, o, 1024), *mw = at(mw_, o, kTopK);
  int* ids = at(d_moe_ids_, o, kTopK);
  uint8_t *lq = at(qf4_, o, kLatent), *ls = at(qs_, o, kLatent / 32);  // the latent as MXFP8 (qf4_/qs_ are free here)
  if (f.dense) {
    GemmAct xa = act(inp, kHidden, M, kHidden, 128);
    mm({{&f.gu, t1, 14336}}, xa, M);
    situ_bf16(t1, M, 7168, t2, s_);
    GemmAct ha = act(t2, 7168, M, 7168, 128);
    mm({{&f.down, fout, kHidden}}, ha, M);
    chk(s_, "f8_forward", __LINE__);
    return;
  }
  // P1005 f8_fuse_ops: the latent's MXFP8 copy as fc1's epilogue, SiTU as the shared down's activation op (ffn_b:
  // latent_norm as fc2's and + shared as its epilogue)
  const bool fz = gemm_ops_ok(M);
  const bool fused = moe_fused_ok(M);  // P2703: routing + (the latent's MXFP8) + experts + combine in one launch below
  if (split_rows(M)) {  // P700: router and fc1 as this rank's column halves, gathered in one call, then the routing
    float *r0h = reinterpret_cast<float*>(sp_), *r1h = r0h + size_t(kSplitMaxRows) * 256;
    bf16* lath = reinterpret_cast<bf16*>(r1h + size_t(kSplitMaxRows) * 256);
    if (patch::on(patch::lin_pair)) {  // P114: both halves in one launch
      lin_forward_f32_pair(f.r0h, f.r1h, inp, r0h, r1h, M, s_);
    } else {
      lin_forward_f32(f.r0h, inp, r0h, M, s_);
      lin_forward_f32(f.r1h, inp, r1h, M, s_);
    }
    chk(s_, "lin_forward_f32", __LINE__);
    GemmAct xa = act(inp, kHidden, M, kHidden, 128);
    chk(s_, "act", __LINE__);
    if (fz) {  // + P1005: the half's MXFP8 copy (groups of 32 inside the half: the whole row's bytes) is what is gathered
      uint8_t *lqh = reinterpret_cast<uint8_t*>(lath + size_t(kSplitMaxRows) * 1024), *lsh = lqh + kSplitMaxRows * 1024;
      mm({{&f.fc1h, lath, 1024, kEpiQ32, nullptr, 0, lqh, lsh}, {&f.gu, t1, 2048}}, xa, M);
      chk(s_, "f8_forward", __LINE__);
      const AgPiece pc[4] = {{r0h, lgr, 1024, 4096, 0, 1024, 1024}, {r1h, lgr, 1024, 4096, 2048, 1024, 1024},
                             {lqh, lq, 1024, kLatent, 0, 1024, 1024}, {lsh, ls, 32, kLatent / 32, 0, 32, 32}};
      comm_->all_gather_rows(pc, 4, M, s_);
    } else {
      mm({{&f.fc1h, lath, 1024}, {&f.gu, t1, 2048}}, xa, M);  // P1004: one launch
      chk(s_, "f8_forward", __LINE__);
      const AgPiece pc[3] = {{r0h, lgr, 1024, 4096, 0, 1024, 1024}, {r1h, lgr, 1024, 4096, 2048, 1024, 1024},
                             {lath, t2, 2048, kLatent * 2, 0, 2048, 2048}};
      comm_->all_gather_rows(pc, 3, M, s_);
    }
    chk(s_, "comm_->all_gather_rows", __LINE__);
    if (!fused) {
      moe_route(lgr, f.bias, f.rscale, M, ids, mw, s_);
      chk(s_, "moe_route", __LINE__);
    }
  } else {
    lin_forward_f32(f.router, inp, lgr, M, s_);
    chk(s_, "lin_forward_f32", __LINE__);
    if (!fused) {
      moe_route(lgr, f.bias, f.rscale, M, ids, mw, s_);
      chk(s_, "moe_route", __LINE__);
    }
    GemmAct xa = act(inp, kHidden, M, kHidden, 128);
    chk(s_, "act", __LINE__);
    if (fz) mm({{&f.fc1, t2, kLatent, kEpiQ32, nullptr, 0, lq, ls}, {&f.gu, t1, 2048}}, xa, M);
    else mm({{&f.fc1, t2, kLatent}, {&f.gu, t1, 2048}}, xa, M);  // P1004: one launch at decode
    chk(s_, "f8_forward", __LINE__);
  }
  if (!fz && !fused) {  // (P2703 quantizes the bf16 latent itself)
    gemm_act_quant_e8(t2, kLatent, M, kLatent, 32, lq, kLatent, ls, s_);
    chk(s_, "act_quant", __LINE__);
  }
  // The combine as vLLM at TP = 2: this rank's routed latent and shared-expert output leave in bf16, one bf16
  // all-reduce of [latent 2048 ‖ shared 4096] (= vLLM's two), latent_norm → fc2, then bf16 + bf16.
  bf16 *pl, *ps;
  int ldl, lds;
  ffn_bufs(false, pl, ldl, ps, lds);
  pl = at(pl, o, ldl), ps = at(ps, o, lds);
  if (fused)  // the latent as fc1's MXFP8 copy (P1005) or bf16 (quantized inside, act_quant's arithmetic)
    moe_fused(f.ex, moe_, lgr, f.bias, f.rscale, fz ? nullptr : t2, kLatent, fz ? lq : nullptr, fz ? ls : nullptr, M, ids,
              mw, pl, ldl, s_);
  else
    moe_experts_bf16(f.ex, moe_, lq, ls, ids, mw, M, pl, ldl, s_);
  chk(s_, "moe_experts", __LINE__);
  if (fz) {
    mm({{&f.down, ps, lds}}, gemm_ax(t1, 2048, xq_, xs_, 1024, kProAct, nullptr, 0), M);
    chk(s_, "f8_forward", __LINE__);
    return;
  }
  situ_bf16(t1, M, 1024, t3, s_);
  chk(s_, "situ_bf16", __LINE__);
  GemmAct ha = act(t3, 1024, M, 1024, 128);
  chk(s_, "act", __LINE__);
  mm({{&f.down, ps, lds}}, ha, M);
  chk(s_, "f8_forward", __LINE__);
}

void Engine::ffn_b(Layer& l, const Span& ln, bool lanes) {
  auto& f = l.f;
  if (f.dense) return;
  const int M = ln.n, o = ln.o;
  bf16 *pl, *ps;
  int ldl, lds;
  ffn_bufs(lanes, pl, ldl, ps, lds);
  pl = at(pl, o, ldl), ps = at(ps, o, lds);
  bf16 *t2 = at(t2_, o, kLatent), *t4 = at(t4_, o, kHidden), *fout = at(fout_, o, kHidden);
  const bool fz = gemm_ops_ok(M);  // P1005: latent_norm as fc2's activation op, + shared as its epilogue
  const GemmAct rn = gemm_ax(pl, ldl, xq_, xs_, kLatent, kProNorm, f.lnorm, 0);
  GemmAct ra;
  if (!fz) {
    rmsnorm(pl, ldl, f.lnorm, M, kLatent, t2, kLatent, s_);
    chk(s_, "rmsnorm", __LINE__);
    ra = act(t2, kLatent, M, kLatent, 128);
    chk(s_, "act", __LINE__);
  }
  if (split_rows(M)) {  // P700: this rank's half of fc2's outputs and of the sum with the shared expert, gathered
    bf16 *yh = reinterpret_cast<bf16*>(sp_), *fh = yh + size_t(kSplitMaxRows) * 2048;
    const bf16* sh = ps + c_.rank * 2048;
    if (fz) {
      mm({{&f.fc2h, fh, 2048, kEpiAdd, sh, lds}}, rn, M);
      chk(s_, "f8_forward", __LINE__);
    } else {
      mm({{&f.fc2h, yh, 2048}}, ra, M);
      chk(s_, "f8_forward", __LINE__);
      add_bf16(yh, sh, lds, M, 2048, fh, s_);
      chk(s_, "add_bf16", __LINE__);
    }
    const AgPiece pc{fh, fout, 4096, kHidden * 2, 0, 4096, 4096};
    comm_->all_gather_rows(&pc, 1, M, s_);
    chk(s_, "comm_->all_gather_rows", __LINE__);
    return;
  }
  if (fz) {
    mm({{&f.fc2, fout, kHidden, kEpiAdd, ps, lds}}, rn, M);
    chk(s_, "f8_forward", __LINE__);
  } else {
    mm({{&f.fc2, t4, kHidden}}, ra, M);
    chk(s_, "f8_forward", __LINE__);
    add_bf16(t4, ps, lds, M, kHidden, fout, s_);
    chk(s_, "add_bf16", __LINE__);
  }
}

// ---- the SP table (P261 sp_resid): sequence-parallel residual in prefill lanes ---------------------------------------
// Each lane's rows are split in parts of h = ⌈n/2⌉ rows (core/lanes): rank r owns [o + r·h, o + r·h + h) — its rows of
// the residual R, the mHC post / pre, and the per-row work both ranks did for every row: the attention's q_down + kv
// (HCA) / q_a + kv_a (DSA) and the compressor / the indexer's k ‖ weights; the FFN's FP8 input copy, router + routing,
// fc1 and the latent's MXFP8 copy; after the reduce, latent_norm → fc2 + the shared sum. An odd lane (the step's last,
// M odd: Lanes::odd_last) gives rank 1 one scratch row past the lane (row M < max_rows): computed from whatever is
// there, never read. The tensor-parallel parts (heads, groups, intermediates) still run on every row of the lane: what
// they read the frame all-gathers as the bytes the owner wrote (deterministic per-row kernels — the bytes either rank
// computes); where the step all-reduced partials (o_proj, the MoE latent and shared expert, the dense FFN) a
// reduce-scatter leaves each rank exactly the all-reduce's value for its rows. Logit rows and DSpark's context rows
// are taken from their owners at the end (sp_rows).
void Engine::attn_front(Layer& l, const Span& me) {
  const int M = me.n, o = me.o;
  const bf16* inp = at(inp_, o, kHidden);
  GemmAct xa = act(inp, kHidden, M, kHidden, 128);
  chk(s_, "act", __LINE__);
  if (!l.dsa) {
    mm({{&l.h.qkv, at(t1_, o, 1536), 1536}}, xa, M);
    chk(s_, "f8_forward", __LINE__);
    lin_forward_f32(l.h.comp, inp, at(ckv_, o, 1024), M, s_);
    chk(s_, "lin_forward_f32", __LINE__);
  } else {
    mm({{&l.d.qkv, at(spq_, o, 1600), 1600}}, xa, M);
    chk(s_, "f8_forward", __LINE__);
    lin_forward(l.d.ikw, inp, at(aout_, o, 192), M, s_);  // indexer k ‖ weights (attn_dsa_a's kw)
    chk(s_, "lin_forward", __LINE__);
  }
}

void Engine::ffn_front(Layer& l, const Span& me) {
  auto& f = l.f;
  const int M = me.n, o = me.o;
  const bf16* inp = at(inp_, o, kHidden);
  uint8_t *xq = at(spxq_, o, kHidden), *xs = at(spxs_, o, kHidden / 128);  // act()'s bytes, kept per row
  gemm_act_quant_e8(inp, kHidden, M, kHidden, 128, xq, kHidden, xs, s_);
  const GemmAct xa = gemm_aq(xq, xs, kHidden);
  chk(s_, "act", __LINE__);
  if (f.dense) return;
  float* lgr = at(lgr_, o, 1024);
  int* ids = at(d_moe_ids_, o, kTopK);
  float* mw = at(mw_, o, kTopK);
  lin_forward_f32(f.router, inp, lgr, M, s_);
  chk(s_, "lin_forward_f32", __LINE__);
  moe_route(lgr, f.bias, f.rscale, M, ids, mw, s_);
  chk(s_, "moe_route", __LINE__);
  bf16* t2 = at(t2_, o, kLatent);
  uint8_t *lq = at(qf4_, o, kLatent), *ls = at(qs_, o, kLatent / 32);
  if (gemm_ops_ok(M)) {  // P1005: the latent's MXFP8 copy as fc1's epilogue
    mm({{&f.fc1, t2, kLatent, kEpiQ32, nullptr, 0, lq, ls}}, xa, M);
    chk(s_, "f8_forward", __LINE__);
  } else {
    mm({{&f.fc1, t2, kLatent}}, xa, M);
    chk(s_, "f8_forward", __LINE__);
    gemm_act_quant_e8(t2, kLatent, M, kLatent, 32, lq, kLatent, ls, s_);
    chk(s_, "act_quant", __LINE__);
  }
  // routing rows [ids 10 ‖ weights 10] (80 B: the SP gather's rows are 16-byte multiples; the peer's: route_peer)
  uint8_t* rt = sprt_ + size_t(o) * 80;
  CUDA_CHECK(cudaMemcpy2DAsync(rt, 80, ids, kTopK * 4, kTopK * 4, M, cudaMemcpyDeviceToDevice, s_));
  CUDA_CHECK(cudaMemcpy2DAsync(rt + 40, 80, mw, kTopK * 4, kTopK * 4, M, cudaMemcpyDeviceToDevice, s_));
}
void Engine::route_peer(int k) {
  const int h = lanes_.part(k), po = lanes_.off(k) + (1 - c_.rank) * h;
  CUDA_CHECK(cudaMemcpy2DAsync(at(d_moe_ids_, po, kTopK), kTopK * 4, sprt_ + size_t(po) * 80, 80, kTopK * 4, h,
                               cudaMemcpyDeviceToDevice, s_));
  CUDA_CHECK(cudaMemcpy2DAsync(at(mw_, po, kTopK), kTopK * 4, sprt_ + size_t(po) * 80 + 40, 80, kTopK * 4, h,
                               cudaMemcpyDeviceToDevice, s_));
}

// the dense FFN / the experts over rows [o, o + n) of the SP table (calls of ≤ kMaxCall rows)
void Engine::ffn_dense_tp(Layer& l, int o0, int n0) {
  auto& f = l.f;
  for (int o = o0; o < o0 + n0; o += kMaxCall) {
    const int M = std::min(kMaxCall, o0 + n0 - o);
    const GemmAct xa = gemm_aq(at(spxq_, o, kHidden), at(spxs_, o, kHidden / 128), kHidden);
    bf16 *t1 = at(t1_, o, 14336), *t2 = at(t2_, o, 7168), *fout = at(fout_, o, kHidden);
    mm({{&f.gu, t1, 14336}}, xa, M);
    situ_bf16(t1, M, 7168, t2, s_);
    GemmAct ha = act(t2, 7168, M, 7168, 128);
    mm({{&f.down, fout, kHidden}}, ha, M);
    chk(s_, "f8_forward", __LINE__);
  }
}
void Engine::ffn_experts(Layer& l, int o0, int n0) {
  auto& f = l.f;
  bf16 *pl, *ps;
  int ldl, lds;
  ffn_bufs(true, pl, ldl, ps, lds);
  for (int o = o0; o < o0 + n0; o += kMaxCall) {
    const int M = std::min(kMaxCall, o0 + n0 - o);
    moe_experts_bf16(f.ex, moe_, at(qf4_, o, kLatent), at(qs_, o, kLatent / 32), at(d_moe_ids_, o, kTopK),
                     at(mw_, o, kTopK), M, at(pl, o, ldl), ldl, s_);
    chk(s_, "moe_experts", __LINE__);
  }
}

// the shared expert of lane ln's rows, this rank's intermediate half → its partial (the op's reduce-scatter; P706 off)
void Engine::ffn_shared_tp(Layer& l, const Span& x) {
  auto& f = l.f;
  bf16 *pl, *ps;
  int ldl, lds;
  ffn_bufs(true, pl, ldl, ps, lds);
  const bool fz = gemm_ops_ok(x.n);
  const GemmAct xa = gemm_aq(at(spxq_, x.o, kHidden), at(spxs_, x.o, kHidden / 128), kHidden);
  bf16 *t1 = at(t1_, x.o, 2048), *t3 = at(t3_, x.o, 1024), *pk = at(ps, x.o, lds);
  if (fz && gemm_epi_in_store(f.gu, x.n, kEpiActQ, gws_)) {  // P1011: SiTU + down's FP8 activation in gate/up's store
    mm({{&f.gu, nullptr, 1024, kEpiActQ, nullptr, 0, xq_, xs_}}, xa, x.n);
    chk(s_, "f8_forward", __LINE__);
    mm({{&f.down, pk, lds}}, gemm_aq(xq_, xs_, 1024), x.n);
    chk(s_, "f8_forward", __LINE__);
    return;
  }
  mm({{&f.gu, t1, 2048}}, xa, x.n);
  chk(s_, "f8_forward", __LINE__);
  if (fz) {
    mm({{&f.down, pk, lds}}, gemm_ax(t1, 2048, xq_, xs_, 1024, kProAct, nullptr, 0), x.n);
  } else {
    situ_bf16(t1, x.n, 1024, t3, s_);
    GemmAct ha = act(t3, 1024, x.n, 1024, 128);
    mm({{&f.down, pk, lds}}, ha, x.n);
  }
  chk(s_, "f8_forward", __LINE__);
}

// P706 sp_shared: the shared expert of this rank's rows of a lane with both intermediate halves — gate/up of this
// rank's rows and of the peer's (one activation: act()'s bytes of these rows, spxq_), each half's down as that rank's
// GEMM makes it (bf16: the reduce-scatter's operands, row by row — the GEMMs are batch-invariant), the peer's half's
// down adding this rank's partial in its epilogue (kEpiAdd bf16(h + e) = the reduce-scatter's bf16(a + b)) → the rows of
// the shared sum (ps) the reduce-scatter leaves this rank. Scratch t2_ / t4_ (free between the lanes' output sides).
void Engine::ffn_shared(Layer& l, const Span& me) {
  auto& f = l.f;
  const int M = me.n;
  bf16 *pl, *ps;
  int ldl, lds;
  ffn_bufs(true, pl, ldl, ps, lds);
  const GemmAct xa = gemm_aq(at(spxq_, me.o, kHidden), at(spxs_, me.o, kHidden / 128), kHidden);
  bf16 *t = t2_, *pm = t4_, *pk = at(ps, me.o, lds);
  mm({{&f.gu, t, 4096}, {&f.gup, t + 2048, 4096}}, xa, M);
  chk(s_, "f8_forward", __LINE__);
  mm({{&f.down, pm, kHidden}}, gemm_ax(t, 4096, xq_, xs_, 1024, kProAct, nullptr, 0), M);
  mm({{&f.downp, pk, lds, kEpiAdd, pm, kHidden}}, gemm_ax(t + 2048, 4096, xq_, xs_, 1024, kProAct, nullptr, 0), M);
  chk(s_, "f8_forward", __LINE__);
}

// ---- P703 a2a_attn: the attention's output side on the row owner -------------------------------------------------
// The attention core stays heads-split on every row of the lane; its output o (this rank's 32 heads) goes to each row's
// owner (the exchange: the core op's collective), which then has all 64 heads of its rows and runs, for them only, what
// both ranks ran for every row: z = the two ranks' VHA partials (this rank's as its kernel made it, the peer's by the
// same chain) added as the all-reduce adds them; per rank's half of the heads VHA out (its V) → its 4 wo_a groups, its
// gate columns, its K half of o_proj (each partial bf16 as that rank's GEMM), the two partials added as the
// reduce-scatter adds them → aout's rows bit for bit. hca_post's ring / state writes stay on every row (KV is
// replicated). No z all-reduce (32 KiB a row fp32), no o_proj reduce-scatter: one exchange of half the lane's o rows
// (HCA 32 KiB, DSA 16 KiB a row).
int Engine::a2a(const void* send, void* recv, int w, int k, bool async) {
  const int h = lanes_.part(k), r = c_.rank, o = lanes_.off(k);
  const char* sr = static_cast<const char*>(send) + size_t(o + (1 - r) * h) * w;  // the peer's half: sent
  char* rv = static_cast<char*>(recv) + size_t(o + r * h) * w;                     // this rank's half: received
  if (zr_on_) {  // P707: the peer's half (staged from send) straight into the peer's receive rows of this lane — the
    // same offset in its zr_ as here (a2a_rx: both ranks count the lanes' own halves alike); this rank's half arrives
    // the same way at a2a_rx(k) here (attn_own reads it from there)
    const ZcPut x{sr, zr_ + a2a_rx(k) * kZcRowBytes, size_t(h) * w};
    if (async) return comm_->put_async(&x, 1, s_);
    comm_->put(&x, 1, s_);
    return -1;
  }
  // an all-gather piece whose own part lands in place (rdma_ar skips it): rank r's part at dst + r · stride = sr, the
  // peer's at dst + (1 − r) · stride = rv
  char* s0 = const_cast<char*>(sr);
  const AgPiece pc = r == 0 ? AgPiece{sr, s0, w, w, 0, rv - s0, w} : AgPiece{sr, rv, w, w, 0, s0 - rv, w};
  if (async) return comm_->all_gather_rows_async(&pc, 1, h, s_);
  comm_->all_gather_rows(&pc, 1, h, s_);
  return -1;
}

int Engine::a2a_dsa(int k, bool async) {
  const int h = lanes_.part(k), r = c_.rank, o = lanes_.off(k);
  constexpr int kV = 16384 * 2, kL = 64 * 4;  // a row's V (64 heads × 256 bf16) · its lse (64 fp32)
  const char* sv = reinterpret_cast<const char*>(at(q_, o, 16384)) + size_t(1 - r) * h * kV;  // the peer's half: sent
  const char* sl = reinterpret_cast<const char*>(lse_ + size_t(o) * 64) + size_t(1 - r) * h * kL;
  if (zr_on_) {  // P707: straight into the peer's receive rows (attn_own reads this rank's from zr_ / zr_lse_)
    const size_t x = a2a_rx(k);
    const ZcPut pu[2] = {{sv, zr_ + x * kZcRowBytes, size_t(h) * kV}, {sl, zr_lse_ + x * 64, size_t(h) * kL}};
    if (async) return comm_->put_async(pu, 2, s_);
    comm_->put(pu, 2, s_);
    return -1;
  }
  // this rank's half arrives in o_ / lse_rx_ (its rows); a2a's in-place all-gather pieces
  char* rv = reinterpret_cast<char*>(at(o_, o + r * h, 16384));
  char* rl = reinterpret_cast<char*>(lse_rx_ + size_t(o + r * h) * 64);
  char *s0 = const_cast<char*>(sv), *s1 = const_cast<char*>(sl);
  const AgPiece pc[2] = {r == 0 ? AgPiece{s0, s0, kV, kV, 0, rv - s0, kV} : AgPiece{s0, rv, kV, kV, 0, s0 - rv, kV},
                         r == 0 ? AgPiece{s1, s1, kL, kL, 0, rl - s1, kL} : AgPiece{s1, rl, kL, kL, 0, s1 - rl, kL}};
  if (async) return comm_->all_gather_rows_async(pc, 2, h, s_);
  comm_->all_gather_rows(pc, 2, h, s_);
  return -1;
}

size_t Engine::a2a_rx(int k) const {
  size_t c = 0;
  for (int j = 0; j < k; j++) c += size_t(lanes_.part(j));
  return c;
}

// P704 a2a_sched: the gates of this rank's rows of a lane (both halves, σ) into g [rows][2 · half] (HCA half 4096, DSA
// 8192): their inputs are this rank's own rows (q_lora / q_a, no exchange), so they run before the exchanges' joins
void Engine::attn_gate(Layer& l, int i, const Span& me, bf16* g) {
  const int M = me.n, o = me.o;
  if (!l.dsa) {
    mm({{&l.h.gate, g, 4096, kEpiSigmoid}, {&a2h_.at(i).gate, g + size_t(M) * 4096, 4096, kEpiSigmoid}},
       gemm_ax(at(t1_, o, 1536), 1536, xq_, xs_, kQLora, kProNorm, l.h.qn, 0), M);
  } else {
    mm({{&l.d.gate, g, 8192, kEpiSigmoid}, {&a2d_.at(i).gate, g + size_t(M) * 8192, 8192, kEpiSigmoid}},
       gemm_ax(at(spq_, o, 1600), 1600, xq_, xs_, kQLora, kProNorm, l.d.qan, 0), M);
  }
  chk(s_, "f8_forward", __LINE__);
}
bf16* Engine::gates(const Layer& l, int k) const { return t3_ + a2a_rx(k) * (l.dsa ? 16384 : 8192); }

// lane k's output side on this rank's rows (g: its gates, P704; null: made here, and the HCA ring / state writes of the
// lane's rows first)
void Engine::attn_own(Layer& l, int i, int k, bf16* g) {
  const int M = lanes_.part(k), o = lanes_.off(k) + c_.rank * M, lo = lanes_.off(k);
  const Span me{o, M, 0, 0, 0};
  const RowMeta* meta = d_meta_ + o;
  bf16* aout = at(aout_, o, kHidden);
  const size_t MR = c_.max_rows;
  if (!l.dsa) {
    auto& h = l.h;
    const A2aW& p = a2h_.at(i);
    if (!g) {  // (P704: the op before ran them for every lane)
      hca_post_state(d_meta_ + lo, at(rows_, lo, kKvRowBytes), at(ckv_, lo, 1024), h.ape, lanes_.rows(k), hc_[i], s_);
      ci_hca(i, h.ape, lo, lanes_.rows(k));  // (server.checkpoint_inside)
    }
    chk(s_, "hca_post", __LINE__);
    const float* zp = at(zp_, o, size_t(kVhaRank) * kHeadDim);
    const bf16 *om = at(o_, o, 16384), *op = at(q_, o, 16384);  // o of this rank's heads · of the peer's (received)
    if (zr_on_) op = reinterpret_cast<const bf16*>(zr_ + a2a_rx(k) * kZcRowBytes);  // (P707)
    uint8_t *qm = oq_, *qp = oq_ + size_t(4) * M * 4096, *sm = os_, *sq = os_ + size_t(4) * M * 32;
    hca_vha_own(om, op, zp, p.U, h.V, p.V, meta, inv_hca_, M, qm, sm, qp, sq, s_);  // z, VHA out of all 64 heads
    chk(s_, "hca_vha_out", __LINE__);
    bf16 *t4m = t4_, *t4p = t4_ + size_t(M) * 4096, *pm = t2_;
    GemmAct am = gemm_aq(qm, sm, 4096), ap = gemm_aq(qp, sq, 4096);  // (wo_a's 4 row groups, as attn_hca_b)
    am.gx = ap.gx = long(M) * 4096, am.gs = ap.gs = long(M) * 32;
    if (gemm_ops_ok(M) && gemm_epi_in_store(h.woa, M, kEpiMulQ, gws_) && gemm_epi_in_store(p.woa, M, kEpiMulQ, gws_)) {
      // P1020 f8_mulq: z ⊙ gate quantized as o_proj's FP8 activation in each half's wo_a store (z not written; the
      // gates first), the halves' activations side by side in xq_ / xs_
      if (!g) attn_gate(l, i, me, g = t3_);
      const bf16 *gm = g, *gp = g + size_t(M) * 4096;
      uint8_t *q1 = xq_, *q2 = xq_ + size_t(M) * 4096, *s1 = xs_, *s2 = xs_ + size_t(M) * 32;
      mm({{&h.woa, nullptr, 4096, kEpiMulQ, gm, 4096, q1, s1}}, am, M);
      mm({{&p.woa, nullptr, 4096, kEpiMulQ, gp, 4096, q2, s2}}, ap, M);
      chk(s_, "f8_forward", __LINE__);
      mm({{&h.oproj, pm, kHidden}}, gemm_aq(q1, s1, 4096), M);
      mm({{&p.oproj, aout, kHidden, kEpiAdd, pm, kHidden}}, gemm_aq(q2, s2, 4096), M);
      chk(s_, "f8_forward", __LINE__);
      return;
    }
    mm({{&h.woa, t4m, 4096}}, am, M);
    mm({{&p.woa, t4p, 4096}}, ap, M);
    chk(s_, "f8_forward", __LINE__);
    // the gates of these rows: q_norm + quantization (attn_hca_a's prologue, per row), each half with σ (P704: given)
    if (!g) attn_gate(l, i, me, g = t3_);
    bf16 *gm = g, *gp = g + size_t(M) * 4096;
    // o_proj: this rank's K half → bf16 partial; the peer's K half + that partial (P1005 kEpiAdd: bf16(h + e))
    mm({{&h.oproj, pm, kHidden}}, gemm_ax(t4m, 4096, xq_, xs_, 4096, kProMul, gm, 4096), M);
    mm({{&p.oproj, aout, kHidden, kEpiAdd, pm, kHidden}}, gemm_ax(t4p, 4096, xq_, xs_, 4096, kProMul, gp, 4096), M);
    chk(s_, "f8_forward", __LINE__);
    return;
  }
  auto& d = l.d;
  const A2aW& p = a2d_.at(i);
  float* z = at(zp_, o, size_t(kVhaRank) * kMlaV);
  const bf16 *om = at(q_, o, 8192), *op = q_ + (MR + o) * 8192;
  long ldo = 0;
  if (step_prefill()) {  // the position split's prefill (attn_dsa_a): merge this rank's rows of V in place, all 64 heads
    const int r = c_.rank;
    bf16* vo = at(q_, o, 16384);
    const bf16* vp = zr_on_ ? reinterpret_cast<const bf16*>(zr_ + a2a_rx(k) * kZcRowBytes) : at(o_, o, 16384);
    const float* lo64 = lse_ + size_t(o) * 64;
    const float* lp = zr_on_ ? zr_lse_ + a2a_rx(k) * 64 : lse_rx_ + size_t(o) * 64;
    dsa_merge_v(r ? vp : vo, 16384, r ? lp : lo64, 64, r ? vo : vp, 16384, r ? lo64 : lp, 64, d_cnt2_ + 2 * o, d.sink64,
                64, M, vo, 16384, s_);
    chk(s_, "dsa_merge_v", __LINE__);
    om = vo + r * 8192, op = vo + (1 - r) * 8192, ldo = 16384;
  } else if (zr_on_) {
    op = reinterpret_cast<const bf16*>(zr_ + a2a_rx(k) * kZcRowBytes);  // (P707)
  }
  vha_z(op, p.U, om, d.U, nullptr, kMlaV, M, z, s_, ldo);  // both partials (this rank's: vha_partial's chain)
  chk(s_, "vha_z", __LINE__);
  if (!g) attn_gate(l, i, me, g = t3_);
  bf16 *gm = g, *gp = g + size_t(M) * 8192, *ym = t2_, *yp = t2_ + size_t(M) * 8192, *pm = t4_;
  uint8_t *qa = oq_, *qb = oq_ + size_t(M) * 8192, *sa = os_, *sb = os_ + size_t(M) * 64;
  if (dsa_vha_gate_q(om, z, d.V, gm, M, qa, sa, s_, ldo)) {  // P1018 dsa_vha_q: o_proj's FP8 input written directly
    dsa_vha_gate_q(op, z, p.V, gp, M, qb, sb, s_, ldo);
    chk(s_, "dsa_vha_gate", __LINE__);
    mm({{&d.oproj, pm, kHidden}}, gemm_aq(qa, sa, 8192), M);
    mm({{&p.oproj, aout, kHidden, kEpiAdd, pm, kHidden}}, gemm_aq(qb, sb, 8192), M);
    chk(s_, "f8_forward", __LINE__);
    return;
  }
  dsa_vha_gate(om, z, d.V, gm, M, ym, s_, ldo);
  dsa_vha_gate(op, z, p.V, gp, M, yp, s_, ldo);
  chk(s_, "dsa_vha_gate", __LINE__);
  GemmAct ya = act(ym, 8192, M, 8192, 128);
  mm({{&d.oproj, pm, kHidden}}, ya, M);
  GemmAct yb = act(yp, 8192, M, 8192, 128);
  mm({{&p.oproj, aout, kHidden, kEpiAdd, pm, kHidden}}, yb, M);
  chk(s_, "f8_forward", __LINE__);
}

// rows whose bytes only their owner has (the others' are stale) → right on both ranks: all-gathered side by side into
// q_ (free at the step's end), then each row taken from its owner
void Engine::sp_rows(void* buf, long ld, int w, const int* own, int n) {
  if (n <= 0) return;
  const AgPiece pc{buf, q_, ld, 2LL * w, 0, w, w};
  comm_->all_gather_rows(&pc, 1, n, s_);
  pick_rows(q_, 2L * w, w, own, n, buf, ld, s_);
  chk(s_, "comm_->all_gather_rows", __LINE__);
}

// ---- P4102 last_trim: the last layer for the rows read after the step -------------------------------------------
// After a prompt chunk only the logit rows (the head) and the draft's context rows (dsp.aux of layer 42, dsp.ctx) of
// the last layer's output are read — prompt_lp too, but it finishes the rest first (trim_finish). So prog_spt_'s last
// layer is the SP front (q_a ‖ kv_a and the indexer's k ‖ weights of this rank's rows, gathered by the frame — the
// bytes the base table's attention reads) and last_trim: every row's KV from those bytes (kv_a_layernorm → MLA rows,
// the indexer's K rows: the kernels attn_dsa_a runs on them, P1005's side norm = rmsnorm's bits), then the whole layer
// for the kept rows [k0, M) only, as the base table runs it (layer_rows: eager, every call on both ranks, the inputs
// taken from their owners first). Rows below k0 keep the residual, the input and the mHC coefficients the layer reads.
void Engine::last_trim() {
  Layer& l = *L_[kLayers - 1];
  auto& d = l.d;
  const int id = int(dc_.size()) - 1, k0 = trim_k0_;
  for (int k = 0; k < lanes_.n(); k++) {  // (lane by lane: attn_dsa_a's calls)
    const int a = lanes_.off(k), n = std::min(lanes_.off(k + 1), k0) - a;
    if (n <= 0) break;
    const bf16* t1 = at(spq_, a, 1600);
    bf16* t4 = at(t4_, a, kKvLora);
    rmsnorm(t1 + kQLora, 1600, d.kvan, n, kKvLora, t4, kKvLora, s_);
    chk(s_, "rmsnorm", __LINE__);
    dsa_mla_rows(t4, kKvLora, t1 + 1536, 1600, d_meta_ + a, inv_dsa_, n, dc_[id], s_);
    chk(s_, "dsa_mla_rows", __LINE__);
    dsa_idx_prep(at(aout_, a, 192), nullptr, d.knw, d.knb, d_meta_ + a, inv_dsa_, n, dc_[id], nullptr, nullptr,
                 at(wts_, a, 64), s_, 16384, true);
    chk(s_, "dsa_idx_prep", __LINE__);
  }
  trim_rows_in(k0, M_ - k0);
  layer_rows(k0, M_ - k0);
}

void Engine::trim_rows_in(int o, int n) {
  const int step = std::max(1, c_.max_rows / 2);  // (sp_rows: q_ holds [rows][2][32 KiB] for max_rows / 2 rows)
  for (int a = o; a < o + n; a += step) {
    const int m = std::min(step, o + n - a);
    trim_own_.resize(m);
    for (int i = 0; i < m; i++) trim_own_[i] = owner(a + i);
    CUDA_CHECK(cudaMemcpyAsync(d_trow_, trim_own_.data(), size_t(m) * 4, cudaMemcpyHostToDevice, s_));
    sp_rows(at(R_, a, kHcDim), kHcDim * 2, kHcDim * 2, d_trow_, m);
    sp_rows(at(inp_, a, kHidden), kHidden * 2, kHidden * 2, d_trow_, m);
    sp_rows(at(post_, a, 4), 16, 16, d_trow_, m);
    sp_rows(at(comb_, a, 16), 64, 64, d_trow_, m);
  }
}

// the base table's ops of the last layer (dsa_moe: dsa.a, dsa.b, mhc.attn, moe.a, moe.b, mhc.ffn, dsp.aux) on rows
// [o, o + n) as its eager plan runs them, each op's all-reduce after it (n ≤ kMaxAttn)
void Engine::layer_rows(int o, int n) {
  Layer& l = *L_[kLayers - 1];
  const int id = int(dc_.size()) - 1;
  const Span sp = span(o, n);
  attn_dsa_a(l, id, sp, false, false, 0, false);
  comm_->all_reduce_f32(at(zp_, o, size_t(kVhaRank) * kMlaV), size_t(n) * kVhaRank * kMlaV, s_);
  chk(s_, "comm_->all_reduce_f32", __LINE__);
  attn_dsa_b(l, id, sp);
  comm_->all_reduce_bf16(at(aout_, o, kHidden), size_t(n) * kHidden, s_);
  chk(s_, "comm_->all_reduce_bf16", __LINE__);
  mhc_rows(&l.hf, aout_, o, n);
  chk(s_, "mhc_post_pre attn", __LINE__);
  ffn_a(l, sp);
  if (dsp_ && trim_k0_) dsp_count(kLayers - 1, n);  // (in the step only)
  comm_->all_reduce_bf16(at(reinterpret_cast<bf16*>(part_), o, 6144), size_t(n) * 6144, s_);
  chk(s_, "comm_->all_reduce_bf16", __LINE__);
  ffn_b(l, sp, false);
  mhc_rows(nullptr, fout_, o, n);
  chk(s_, "mhc_post_pre ffn", __LINE__);
  if (dsp_) dsp_aux_rows(kLayers - 1, o, n, s_);
}

// prompt_lp after a trimmed step: layer 42 for rows [0, k0) — the same calls lane by lane (the KV rows written again
// with the same bytes), the prefill kernels as in the step; then every row's final residual is there (on both ranks)
void Engine::trim_finish() {
  if (!trim_k0_) return;
  const StepScope kind(true);
  const int k0 = trim_k0_;
  trim_k0_ = 0;
  for (int k = 0; k < lanes_.n(); k++) {
    const int a = lanes_.off(k), n = std::min(lanes_.off(k + 1), k0) - a;
    if (n <= 0) break;
    trim_rows_in(a, n);
    layer_rows(a, n);
  }
}

// mHC: the post of a sublayer's output + the next sublayer's pre (next null: the last post) on rows [o, o + n)
void Engine::mhc_rows(const MhcW* next, const bf16* out, int o, int n) {
  if (next) mhc_post_pre(*next, at(out, o, kHidden), at(R_, o, kHcDim), n, at(mix_, o, 72), at(post_, o, 4),
                         at(comb_, o, 16), at(inp_, o, kHidden), s_);
  else mhc_post(at(out, o, kHidden), at(R_, o, kHcDim), at(post_, o, 4), at(comb_, o, 16), n, at(R_, o, kHcDim), s_);
}
// the first pre: R = [e, e, e, e], broadcast mixer (every later pre is fused with a post)
void Engine::mhc_embed(int o, int n) {
  mhc_pre_embed(L_[0]->ha, at(R_, o, kHcDim), n, at(mix_, o, 72), at(post_, o, 4), at(comb_, o, 16), at(inp_, o, kHidden),
                s_);
}

void Engine::embed_rows(int r0, int n, cudaStream_t s) {
  if (!emb_half_) return embed4(embed_, d_ids_ + r0, n, at(R_, r0, kHcDim), s);
  // P702 embed_split: streams 2 / 3 of each row of R_ take the row as rank 0 / 1 embeds it (its half's tokens; the
  // rest stale) — the op's collective exchanges them in place — then embed_pick: the owner's copy into all four
  embed_half(embed_, d_ids_ + r0, n, c_.rank * kVocabHalf, kVocabHalf, at(R_, r0, kHcDim) + (2 + c_.rank) * kHidden,
             kHcDim, s);
}
void Engine::embed_pick(int r0, int n, cudaStream_t s) { embed4_pick(d_ids_ + r0, n, kVocabHalf, at(R_, r0, kHcDim), s); }
void Engine::embed(int M) {  // (the drafter's: one call)
  embed_rows(0, M, s_);
  if (!emb_half_) return;
  bf16* E = R_ + 2 * kHidden;
  const AgPiece pc{E + c_.rank * kHidden, E, kHcDim * 2, kHcDim * 2, 0, kHidden * 2, kHidden * 2};
  comm_->all_gather_rows(&pc, 1, M, s_);
  embed_pick(0, M, s_);
}

void Engine::set_taps(const std::vector<int>& rows) {
  taps_ = rows;
  cudaFree(d_taps_), cudaFree(tap_r_), cudaFree(tap_a_), cudaFree(tap_f_), cudaFree(tap_route_), cudaFree(tap_m_);
  cudaFree(tap_p_), cudaFree(tap_c_);
  d_taps_ = nullptr, tap_r_ = tap_a_ = tap_f_ = tap_m_ = nullptr, tap_route_ = nullptr, tap_p_ = tap_c_ = nullptr;
  if (rows.empty()) return;
  const size_t n = rows.size();
  d_taps_ = dmalloc<int>(n);
  CUDA_CHECK(cudaMemcpy(d_taps_, rows.data(), n * 4, cudaMemcpyHostToDevice));
  tap_r_ = dmalloc<bf16>(kLayers * n * kHcDim);
  tap_a_ = dmalloc<bf16>(kLayers * n * kHidden);
  tap_f_ = dmalloc<bf16>(kLayers * n * kHidden);
  tap_route_ = dmalloc<int>(kLayers * n * kTopK);
  tap_m_ = dmalloc<bf16>(kLayers * n * kHcDim);
  tap_p_ = dmalloc<float>(kLayers * n * 4);
  tap_c_ = dmalloc<float>(kLayers * n * 16);
}

void Engine::taps_mid(int layer, int M) {
  if (taps_.empty()) return;
  const int n = int(taps_.size());
  gather_rows(R_, kHcDim * 2, d_taps_, n, M, tap_m_ + size_t(layer) * n * kHcDim, s_);
  gather_rows(post_, 4 * 4, d_taps_, n, M, tap_p_ + size_t(layer) * n * 4, s_);
  gather_rows(comb_, 16 * 4, d_taps_, n, M, tap_c_ + size_t(layer) * n * 16, s_);
}

void Engine::taps_copy(int layer, int M) {
  if (taps_.empty()) return;
  const int n = int(taps_.size());
  gather_rows(R_, kHcDim * 2, d_taps_, n, M, tap_r_ + size_t(layer) * n * kHcDim, s_);
  gather_rows(aout_, kHidden * 2, d_taps_, n, M, tap_a_ + size_t(layer) * n * kHidden, s_);
  gather_rows(fout_, kHidden * 2, d_taps_, n, M, tap_f_ + size_t(layer) * n * kHidden, s_);
  if (layer > 0) gather_rows(d_moe_ids_, kTopK * 4, d_taps_, n, M, tap_route_ + size_t(layer) * n * kTopK, s_);
}

const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows,
                          bool gather, bool prefill) {
  chk_begin(s_);
  const CiReq ciq = ci_req_;  // (server.checkpoint_inside: this step's only — a throw below leaves none pending)
  ci_req_ = CiReq{}, ci_ = CiStep{}, ci_done_ = -1;
  const int M = int(ids.size()), B = int(slot.size());
  if (M < 1 || M > c_.max_rows || int(pos.size()) != M || int(seq_start.size()) != B + 1 || seq_start[B] != M)
    qlog::fail("step", "bad step shape (M %d, B %d)", M, B);
  if (prefill && verify_) qlog::fail("step", "a verify step is a decode step (prefill = true)");
  // the step's kind for every kernel call below (core/step_kind.h): the caller's prefill flag, never M; back to the
  // previous kind (decode outside steps) when the step returns or throws
  const StepScope kind(prefill);
  std::vector<RowMeta> meta(M);
  for (int b = 0; b < B; b++) {
    const int r0 = seq_start[b], n = seq_start[b + 1] - r0, s = slot[b], p0 = pos[r0];
    if (n < 1 || s < 0 || s >= c_.slots) qlog::fail("step", "sequence %d: %d rows, slot %d", b, n, s);
    if (p0 != hist_[s]) qlog::fail("step", "slot %d continues at %d, history is %d", s, p0, hist_[s]);
    if (p0 + n > c_.ctx) qlog::fail("step", "slot %d: position %d past the context %d", s, p0 + n - 1, c_.ctx);
    for (int i = 0; i < n; i++) {
      const int p = pos[r0 + i];
      if (p != p0 + i) qlog::fail("step", "positions of sequence %d are not consecutive", b);
      meta[r0 + i] = RowMeta{p, s, r0, p0, p0 + n - 1};
    }
  }
  if (pool_) {  // P125: the rows this step writes mapped (KvFull before anything changes)
    std::vector<long> end(B);
    for (int b = 0; b < B; b++) end[b] = long(pos[seq_start[b + 1] - 1]) + 1;
    cache_->reserve(slot, end, s_);
  }
  if (ciq.id >= 0) ci_begin(ciq, pos, slot, seq_start, prefill);  // (before the drafter's context rows: its rows too)
  std::vector<int> lrows;
  if (!rows.empty()) {
    if (int(rows.size()) > c_.logit_rows) qlog::fail("step", "%zu logit rows > %d", rows.size(), c_.logit_rows);
    lrows = rows;
  } else if (all_logits) {
    if (M > c_.logit_rows) qlog::fail("step", "all_logits with M %d > logit_rows %d", M, c_.logit_rows);
    for (int i = 0; i < M; i++) lrows.push_back(i);
  } else {
    for (int b = 0; b < B; b++) lrows.push_back(seq_start[b + 1] - 1);
    if (B > c_.logit_rows) qlog::fail("step", "%d sequences > logit_rows %d", B, c_.logit_rows);
  }
  const int R = int(lrows.size());
  // P075 ar_lanes (prefill, core/program lanes): rows in lanes (lane_bounds); per segment of the table lane by lane,
  // every collective a ticket joined where its rows are read (a later lane's attention reads the earlier lanes' KV
  // rows / compressed entries; all attention reads of a layer come before its ring / state writes, as in one call).
  // Same kernels on the same rows → same bits. Steps above kMaxAttn rows take lanes with P075 off too.
  const bool async = patch::on(patch::ar_lanes) && patch::on(patch::hca_fuse);
  const bool lanes = (async && M >= kLaneMinRows && taps_.empty()) || M > kMaxAttn;
  if (M > kMaxAttn && (!taps_.empty() || !patch::on(patch::hca_fuse)))
    qlog::fail("step", "%d rows > %d per call: taps / the unfused HCA path take one call", M, kMaxAttn);
  lanes_.clear();
  if (lanes) lane_bounds(M, async && M >= kLaneMinRows, lanes_.b);
  // P261 sp_resid (lanes): the SP table (an odd last lane needs the scratch row M)
  const bool sp = lanes && sp_tab_ && (M % 2 == 0 || M < c_.max_rows);
  lanes_.odd_last = sp && M % 2;
  sp_on_ = lp_sp_ = sp;
  // P707 zc_a2a: this step's o exchanges as puts into the peer's registered receive rows (both ranks decide alike)
  zr_on_ = sp && a2a_w_ && zr_ && patch::on(patch::zc_a2a) && comm_->zc_ready() && a2a_rx(lanes_.n()) <= zr_rows_;
  meta_ = meta, ss_ = seq_start, M_ = M;
  // device RowMeta: r0 relative to the row's lane (hca.h: the HCA kernels index the step's keys by r0 relative to the
  // pointers passed, which each lane advances to its first row; negative when the sequence began in an earlier lane)
  std::vector<RowMeta> dmeta = meta;
  for (int k = 0; k < lanes_.n(); k++)
    for (int i = lanes_.off(k); i < lanes_.off(k + 1); i++) dmeta[i].r0 -= lanes_.off(k);
  CUDA_CHECK(cudaMemcpyAsync(d_ids_, ids.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d_meta_, dmeta.data(), M * sizeof(RowMeta), cudaMemcpyHostToDevice, s_));
  if (!dc_.empty()) {  // the DSA select's view of the rows (dsa.h dsa_cand): pos = this rank's candidates + 127
    smeta_.assign(dmeta.begin(), dmeta.end());
    for (auto& m : smeta_) m.pos = dsa_nloc(m.pos - kWindow + 1, c_.rank) + kWindow - 1;
    CUDA_CHECK(cudaMemcpyAsync(d_smeta_, smeta_.data(), M * sizeof(RowMeta), cudaMemcpyHostToDevice, s_));
  }
  CUDA_CHECK(cudaMemcpyAsync(d_rows_, lrows.data(), R * 4, cudaMemcpyHostToDevice, s_));
  if (sp) {  // the owner of each logit row (the head takes them from there)
    std::vector<int> own(R);
    for (int j = 0; j < R; j++) own[j] = owner(lrows[j]);
    CUDA_CHECK(cudaMemcpyAsync(d_own_, own.data(), R * 4, cudaMemcpyHostToDevice, s_));
  }
  chk(s_, "uploads", __LINE__);
  if (dsp_) {  // DSpark: the draft's context rows of this step; a verify's rollback state (one call: M ≤ logit_rows)
    if (verify_ && lanes) qlog::fail("step", "a verify step of %d rows in lanes", M);
    dsp_step_begin(meta, slot, seq_start);
  }
  // P4102 last_trim (a prompt chunk of one sequence in SP lanes): after the step only the logit rows and the draft's
  // context rows of the last layer's output are read (the head, dsp.ctx; prompt_lp: trim_finish) — the last layer
  // runs in full for rows [k0, M) only (prog_spt_, last_trim), when they fit one attention call
  trim_k0_ = 0;
  if (sp && prefill && B == 1 && patch::on(patch::last_trim)) {
    int k0 = M;
    for (int r : lrows) k0 = std::min(k0, r);
    if (dsp_)
      for (int r : ctx_rows_) k0 = std::min(k0, r);
    if (k0 > 0 && M - k0 <= kMaxAttn) trim_k0_ = k0;
  }
  last_rows_ = R;  // (the head op's rows)
  Program& P = sp ? (trim_k0_ ? prog_spt_ : prog_sp_) : prog_;
  PMode m;
  m.lanes = lanes ? &lanes_ : nullptr, m.sp = sp;
  P.run(P.plan(M, m), nullptr, {}, 0);
  if (gather) logits_gather(R);  // else (P800) the caller samples from the halves' records, or calls gather_logits()
  chk(s_, "logits", __LINE__);
  sp_on_ = zr_on_ = false;
  ci_.on = false;
  for (int b = 0; b < B; b++) hist_[slot[b]] += seq_start[b + 1] - seq_start[b];
  return gather ? lg_ : lg_half_;
}

// server.checkpoint_inside: this step's save (model.h CiStep). Refused — buffer q.id emptied — unless the step is a
// prompt chunk of q.slot's sequence alone with P2201's fused HCA post (its ring stores: ci_hca) and P146, and d (q.at
// rounded down to kRatio) lies in its rows' positions [p0, end) (d = p0: the state as the step finds it)
void Engine::ci_begin(const CiReq& q, const std::vector<int>& pos, const std::vector<int>& slot,
                      const std::vector<int>& seq_start, bool prefill) {
  const long d = q.at - q.at % kRatio;
  const bool one = slot.size() == 1 && slot[0] == q.slot;
  const long p0 = one ? pos[0] : 0, end = one ? long(pos[seq_start[1] - 1]) + 1 : 0;
  if (!(one && prefill && patch::on(patch::hca_fuse) && cache_->ckpt_on() && d >= std::max(1L, p0) && d < end) ||
      !cache_->ckpt_save(q.slot, q.id, d, s_)) {
    cache_->ckpt_drop(q.id);
    return;
  }
  ci_done_ = d;
  const long a = std::max(p0, d - kWindow);
  if (a == d) return;  // (d = p0: nothing of this step in it)
  ci_.on = true, ci_.id = q.id, ci_.ra = int(a - p0), ci_.rb = int(d - p0);
  cmeta_.resize(size_t(d - a));
  for (long p = a; p < d; p++) cmeta_[size_t(p - a)] = RowMeta{int(p), 0, 0, int(p0), int(d - 1)};
  CUDA_CHECK(cudaMemcpyAsync(d_cmeta_, cmeta_.data(), cmeta_.size() * sizeof(RowMeta), cudaMemcpyHostToDevice, s_));
}

// server.checkpoint_inside: HCA layer il's window rows of the saved positions among step rows [o, o + n) — written by
// the layer's hca_pre (rows_, ckv_), stored by hca_post's own ring store into the buffer's ring page as into a slot's
// ring of a chunk ending at d (meta: slot 0, pend d − 1 — positions < d: no state writes)
void Engine::ci_hca(int il, const float* ape, int o, int n) {
  if (!ci_.on) return;
  const int a = std::max(o, ci_.ra), b = std::min(o + n, ci_.rb);
  if (a >= b) return;
  HcaCache c = hc_[il];
  c.ring = cache_->ckpt_state(ci_.id, k_ring_, il);
  c.state = reinterpret_cast<float*>(cache_->ckpt_state(ci_.id, k_cst_, il));
  hca_post_state(d_cmeta_ + (a - ci_.ra), at(rows_, a, kKvRowBytes), at(ckv_, a, 1024), ape, b - a, c, s_);
  chk(s_, "ckpt inside", __LINE__);
}

// the head (layer kLayers' post op): the logit rows' contraction of the 4 streams (SP: each row as its owner has it),
// the final norm, lm_head of this rank's vocabulary half, multimax
void Engine::head() {
  const int R = last_rows_;
  hc_head(head_, R_, d_rows_, R, hbuf_, s_);
  chk(s_, "hc_head", __LINE__);
  if (sp_on_) sp_rows(hbuf_, kHidden * 2, kHidden * 2, d_own_, R);  // P261: each logit row as its owner has it
  rmsnorm(hbuf_, kHidden, final_norm_, R, kHidden, t2_, kHidden, s_);
  lin_forward_f32(lm_, t2_, lg_half_, R, s_);
  chk(s_, "lm_head", __LINE__);
  multimax(lg_half_, R, kVocabHalf, kVocabHalf, mm_, s_);
}

const SparseCand* Engine::sparse_cands() {  // P800 sparse_wire
  const int R = last_rows_;
  sample_cands(lg_half_, R, kVocabHalf, c_.rank * kVocabHalf, cand_, s_);
  comm_->all_gather_f32(reinterpret_cast<const float*>(cand_), reinterpret_cast<float*>(cand2_),
                        size_t(R) * kSparseRec * sizeof(SparseCand) / 4, s_);
  return cand2_;
}

const float* Engine::gather_logits() {  // P800: the full rows after a step with gather = false
  logits_gather(last_rows_);
  return lg_;
}

void Engine::logits_gather(int R) {
  if (patch::on(patch::rdma_gather) && comm_->rdma()) {  // P076: each rank's half lands in place in the rows of lg_
    const AgPiece pc{lg_half_, lg_, kVocabHalf * 4, kVocab * 4, 0, kVocabHalf * 4, kVocabHalf * 4};
    comm_->all_gather_rows(&pc, 1, R, s_);
  } else {
    comm_->all_gather_f32(lg_half_, lg2_, size_t(R) * kVocabHalf, s_);
    halves_to_rows(lg2_, R, kVocabHalf, lg_, s_);
  }
}

}  // namespace e55
