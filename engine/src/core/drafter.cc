// drafter.cc — the common DSpark drafter (contract: drafter.h; kernels: kernels/dsk). From Inkling's DSpark frame
// (models/inkling-2-small model/dspark.cc: inputs, graphs, the chain loop, sampling, P684, agree) made model-free; the
// math of the built-in kinds: vLLM @b338d208 model_executor/models/qwen3_dflash.py (layers, context K / V),
// qwen3_dspark.py (Markov / confidence heads), v1/worker/gpu/spec_decode/dspark/speculator.py (anchor-first chain);
// StFile: the engines' one safetensors header parser (drafter files, adapters).
#include "core/drafter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>

#include "core/log.h"
#include "core/stage.h"  // sync_mode
#include "core/weights.h"
#include "kernels/sample/sample.h"

namespace PLUS_NS {

// ---- StFile ----------------------------------------------------------------------------------------------------------
namespace {
// the header's JSON read in order: p over [b, e) (a NUL follows e: the header is a std::string)
struct Js {
  const char *b, *p, *e;
  const std::string& path;
  const std::string& tag;
  [[noreturn]] void bad(const char* want) const {
    qlog::fail(tag.c_str(), "%s: safetensors header: %s expected at byte %ld", path.c_str(), want, long(p - b));
  }
  void ws() {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
  }
  bool eat(char c) {
    ws();
    if (p < e && *p == c) return p++, true;
    return false;
  }
  std::string str() {
    ws();
    if (p >= e || *p != '"') bad("a string");
    std::string s;
    for (p++; p < e && *p != '"'; p++) {
      if (*p != '\\') {
        s += *p;
        continue;
      }
      if (++p >= e) break;
      switch (*p) {
        case 'n': s += '\n'; break;
        case 't': s += '\t'; break;
        case 'r': s += '\r'; break;
        case 'b': s += '\b'; break;
        case 'f': s += '\f'; break;
        case 'u':  // (no tensor name needs one: a placeholder)
          if (e - p < 5) bad("\\uXXXX");
          s += '?', p += 4;
          break;
        default: s += *p;
      }
    }
    if (p >= e) bad("a string's end");
    p++;
    return s;
  }
  uint64_t uint() {
    ws();
    if (p >= e || *p < '0' || *p > '9') bad("a number");
    char* q = nullptr;
    const unsigned long long v = std::strtoull(p, &q, 10);
    p = q;
    return v;
  }
  void skip() {  // any value
    ws();
    if (p >= e) bad("a value");
    if (*p == '"') {
      str();
      return;
    }
    if (*p == '{' || *p == '[') {
      const bool obj = *p == '{';
      const char close = obj ? '}' : ']';
      p++;
      if (eat(close)) return;
      for (;;) {
        if (obj) {
          str();
          if (!eat(':')) bad("':'");
        }
        skip();
        if (eat(',')) continue;
        if (eat(close)) return;
        bad(obj ? "',' or '}'" : "',' or ']'");
      }
    }
    const char* a = p;  // a number, true, false, null
    while (p < e && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    if (p == a) bad("a value");
  }
};
}  // namespace

StFile::StFile(const std::string& path, const std::string& tag) : path_(path), tag_(tag) {
  uint64_t n = 0;
  weights_read(path, &n, 8, 0);
  if (n == 0 || n > (64u << 20)) qlog::fail(tag_.c_str(), "%s: header of %llu bytes", path.c_str(), (unsigned long long)n);
  std::string h(n, '\0');
  weights_read(path, h.data(), n, 8);
  hdr_ = n;
  parse(h);
}

StFile::StFile(const std::string& path, std::vector<uint8_t> file, const std::string& tag)
    : path_(path), tag_(tag), file_(std::move(file)) {
  uint64_t n = 0;
  if (file_.size() >= 8) std::memcpy(&n, file_.data(), 8);
  if (n == 0 || n > (64u << 20) || file_.size() < 8 + n)
    qlog::fail(tag_.c_str(), "%s: not a safetensors file (header %llu bytes, file %zu)", path.c_str(),
               (unsigned long long)n, file_.size());
  hdr_ = n;
  parse(std::string(reinterpret_cast<const char*>(file_.data()) + 8, n));
}

void StFile::parse(const std::string& h) {
  Js j{h.data(), h.data(), h.data() + h.size(), path_, tag_};
  if (!j.eat('{')) j.bad("'{'");
  if (j.eat('}')) return;
  for (;;) {
    const std::string name = j.str();
    if (!j.eat(':')) j.bad("':'");
    if (name == "__metadata__") {
      j.skip();
    } else {
      Ent en;
      bool dt = false, sh = false, of = false;
      uint64_t b0 = 0, b1 = 0;
      if (!j.eat('{')) j.bad("a tensor's '{'");
      if (!j.eat('}'))
        for (;;) {
          const std::string k = j.str();
          if (!j.eat(':')) j.bad("':'");
          if (k == "dtype") {
            en.dtype = j.str(), dt = true;
          } else if (k == "shape") {
            if (!j.eat('[')) j.bad("'['");
            if (!j.eat(']'))
              for (;;) {
                en.shape.push_back(int64_t(j.uint()));
                if (j.eat(',')) continue;
                if (j.eat(']')) break;
                j.bad("',' or ']'");
              }
            sh = true;
          } else if (k == "data_offsets") {
            if (!j.eat('[')) j.bad("'['");
            b0 = j.uint();
            if (!j.eat(',')) j.bad("','");
            b1 = j.uint();
            if (!j.eat(']')) j.bad("']'");
            of = true;
          } else {
            j.skip();
          }
          if (j.eat(',')) continue;
          if (j.eat('}')) break;
          j.bad("',' or '}'");
        }
      if (!dt || !sh || !of || b1 < b0)
        qlog::fail(tag_.c_str(), "%s: tensor %s: dtype, shape and data_offsets expected", path_.c_str(), name.c_str());
      en.off = 8 + hdr_ + b0, en.len = b1 - b0;
      t_[name] = en;
    }
    if (j.eat(',')) continue;
    if (j.eat('}')) break;
    j.bad("',' or '}'");
  }
}

const StFile::Ent& StFile::at(const std::string& name) const {
  const auto it = t_.find(name);
  if (it == t_.end()) qlog::fail(tag_.c_str(), "%s: no tensor %s", path_.c_str(), name.c_str());
  return it->second;
}

std::vector<uint8_t> StFile::bytes(const Ent& e) const {
  std::vector<uint8_t> v(e.len);
  if (!e.len) return v;
  if (!file_.empty()) {
    if (e.off + e.len > file_.size()) qlog::fail(tag_.c_str(), "%s: a tensor past the file's end", path_.c_str());
    std::memcpy(v.data(), file_.data() + e.off, e.len);
  } else {
    weights_read(path_, v.data(), e.len, e.off);
  }
  return v;
}

std::vector<uint8_t> StFile::get(const std::string& name, const std::string& dtype,
                                 const std::vector<int64_t>& shape) const {
  const Ent& e = at(name);
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  const int64_t es = dtype == "F32" ? 4 : dtype == "BF16" || dtype == "F16" ? 2 : dtype == "U8" || dtype == "F8_E4M3" ? 1 : 0;
  if (e.dtype != dtype || e.shape != shape || (es && uint64_t(n * es) != e.len))
    qlog::fail(tag_.c_str(), "%s: %s is %s of another shape or size (%s expected)", path_.c_str(), name.c_str(),
               e.dtype.c_str(), dtype.c_str());
  return bytes(e);
}

namespace dsk {

namespace {
template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}
template <typename T>
T* dup(const void* h, size_t n) {
  T* p = dalloc<T>(n);
  CUDA_CHECK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
float bf2f(uint16_t x) {
  const uint32_t u = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
int64_t numel(const std::vector<int64_t>& s) {
  int64_t n = 1;
  for (int64_t d : s) n *= d;
  return n;
}

constexpr int kPiece = 1024;  // context rows a pass (buffers)

// st_source's tensor: BF16 / F32 as stored, NVFP4 as codes + _scale + _scale_2
Tensor tensor_of(const StFile& st, const std::string& name) {
  const StFile::Ent& e = st.at(name);
  Tensor t;
  t.shape = e.shape;
  if (e.dtype == "BF16") {
    t.fmt = kTBF16, t.w = st.bytes(e);
  } else if (e.dtype == "F32") {
    t.fmt = kTF32, t.w = st.bytes(e);
  } else if (e.dtype == "U8") {  // NVFP4: codes, <name>_scale, <name>_scale_2
    const auto sc = st.tensors().find(name + "_scale"), g2 = st.tensors().find(name + "_scale_2");
    if (sc == st.tensors().end() || g2 == st.tensors().end() || sc->second.dtype != "F8_E4M3" ||
        g2->second.dtype != "F32" || e.shape.size() != 2 || sc->second.shape.size() != 2 ||
        sc->second.shape[0] != e.shape[0] || sc->second.shape[1] * 8 != e.shape[1])
      qlog::fail("drafter", "%s: %s is not NVFP4 (codes, _scale, _scale_2)", st.path().c_str(), name.c_str());
    t.fmt = kTNVFP4, t.w = st.bytes(e), t.sc = st.bytes(sc->second);
    const std::vector<uint8_t> g = st.bytes(g2->second);
    std::memcpy(&t.g, g.data(), 4);
    t.shape = {e.shape[0], e.shape[1] * 2};
  } else {
    qlog::fail("drafter", "%s: %s of dtype %s", st.path().c_str(), name.c_str(), e.dtype.c_str());
  }
  return t;
}
}  // namespace

Source st_source(const std::string& file) {
  auto st = std::make_shared<StFile>(file, "drafter");
  return [st](const std::string& name) { return tensor_of(*st, name); };
}

namespace {
// rows [r0, r0 + nr) × columns [c0, c0 + nc) of NVFP4 tensors, stacked along N in order → one Lin (one global scale)
struct Cut {
  const Tensor* t;
  int64_t r0, nr, c0, nc;
};
Lin nvfp4_of(const std::vector<Cut>& cuts, const char* what, double* bytes) {
  int64_t N = 0;
  const int64_t K = cuts.at(0).nc;
  const float g = cuts[0].t->g;
  for (const Cut& c : cuts) {
    const Tensor& t = *c.t;
    if (t.fmt != kTNVFP4 || t.shape.size() != 2 || c.nc != K || c.c0 % 16 || c.nc % 16 || c.r0 + c.nr > t.shape[0] ||
        c.c0 + c.nc > t.shape[1])
      qlog::fail("drafter", "%s: an NVFP4 cut [%lld +%lld, %lld +%lld] of a %lld × %lld tensor", what,
                 (long long)c.r0, (long long)c.nr, (long long)c.c0, (long long)c.nc,
                 (long long)(t.shape.empty() ? 0 : t.shape[0]), (long long)(t.shape.size() < 2 ? 0 : t.shape[1]));
    if (std::memcmp(&t.g, &g, 4))
      qlog::fail("drafter", "%s: fused NVFP4 parts with different global scales (%g, %g)", what, double(g), double(t.g));
    N += c.nr;
  }
  std::vector<uint8_t> cw(size_t(N) * K / 2), cs(size_t(N) * K / 16);
  int64_t n0 = 0;
  for (const Cut& c : cuts) {
    const int64_t kt = c.t->shape[1];
    for (int64_t r = 0; r < c.nr; r++) {
      std::memcpy(cw.data() + size_t(n0 + r) * K / 2, c.t->w.data() + size_t(c.r0 + r) * kt / 2 + c.c0 / 2, K / 2);
      std::memcpy(cs.data() + size_t(n0 + r) * K / 16, c.t->sc.data() + size_t(c.r0 + r) * kt / 16 + c.c0 / 16, K / 16);
    }
    n0 += c.nr;
  }
  *bytes += double(cw.size() + cs.size());
  return lin_load_nvfp4(int(N), int(K), cw.data(), cs.data(), g);
}
bf16* vec_bf16(const Tensor& t, int64_t n, const char* what, double* bytes) {
  if (t.fmt != kTBF16 || numel(t.shape) != n) qlog::fail("drafter", "%s: bf16 [%lld] expected", what, (long long)n);
  *bytes += double(n) * 2;
  return dup<bf16>(t.w.data(), size_t(n));
}
}  // namespace

Drafter::~Drafter() {
  for (Layer& l : L_) {
    lin_free(l.q), lin_free(l.k), lin_free(l.v), lin_free(l.o), lin_free(l.gu), lin_free(l.down);
    if (C_.conv_group) lin_free(l.ca), lin_free(l.cm);
  }
  lin_free(fc_), lin_free(kc_), lin_free(vc_);
  if (C_.markov == Markov::kSelector) lin_free(hp_);
  else lin_free(w2_);
  graphs_.clear();
  in_.destroy(), cin_.destroy();
  // (device buffers live as long as the engine; freed with the process)
}

void Drafter::load(const Init& in, const Source& src, const Hooks& hooks, cudaStream_t s) {
  C_ = in.cfg, hk_ = hooks, R_ = in.rank, W_ = in.world, comm_ = in.comm;
  slots_ = in.slots, crows_ = in.ctx_rows, kf8_ = in.k_fp8, vf8_ = in.v_fp8;
  const Config& c = C_;
  const bool sel = c.markov == Markov::kSelector;
  if (c.kind != Backbone::kQwen3 || (c.markov != Markov::kVanilla && !sel)) qlog::fail("drafter", "kind not built");
  if (sel && (c.sel_topk != kSelTop || c.mrank < 16 || c.mrank > kSelRank || c.mrank % 16 || c.anchor_first ||
              c.confidence || c.draw_trunc || c.vocab_real != c.vocab))
    qlog::fail("drafter", "selector: top %d (built: %d), rank %d (≤ %d); anchor_first / confidence / draw_trunc off",
               c.sel_topk, kSelTop, c.mrank, kSelRank);
  if (c.conv_group && (c.conv_group % 8 || c.hidden % c.conv_group || (4 * c.hidden / c.conv_group) % 64))
    qlog::fail("drafter", "conv: hidden %d, group %d", c.hidden, c.conv_group);
  pre_ = in.pre_cut;
  // a rank-split extent's first row / column: whole tensors — rank r's part at r · n; a rank part (pre_cut) — 0, and
  // the tensor's extent there is n
  auto at = [&](const Tensor& t, int dim, int64_t n, const char* what) -> int64_t {
    if (!pre_) return int64_t(R_) * n;
    if (int(t.shape.size()) <= dim || t.shape[size_t(dim)] != n)
      qlog::fail("drafter", "%s: this rank's part of %lld expected (pre_cut)", what, (long long)n);
    return 0;
  };
  if (W_ < 1 || c.qheads % W_ || c.kvheads % W_ || c.inter % W_ || c.vocab % W_ || c.hidden % W_ || c.qheads % c.kvheads)
    qlog::fail("drafter", "world %d: heads %d / %d, inter %d, vocab %d, hidden %d", W_, c.qheads, c.kvheads, c.inter,
               c.vocab, c.hidden);
  if (W_ > 1 && !comm_) qlog::fail("drafter", "world %d without a comm", W_);
  if (c.layers < 1 || c.layers > kMaxLayers || c.block < 2 || c.block > kMaxBlock || c.block * slots_ > 64)
    qlog::fail("drafter", "layers %d, block %d × slots %d", c.layers, c.block, slots_);
  if (c.block * (c.qheads / c.kvheads) % 16 || c.block * (c.qheads / c.kvheads) > 64)
    qlog::fail("drafter", "attention: block %d × %d q heads a kv head", c.block, c.qheads / c.kvheads);
  if (!hk_.embed || !hk_.head) qlog::fail("drafter", "hooks: embed and head needed");
  qh_ = c.qheads / W_, kvh_ = c.kvheads / W_, I_ = c.inter / W_, Vp_ = c.vocab / W_, Hp_ = c.hidden / W_;
  nd_ = c.anchor_first ? c.block : c.block - 1;
  const int64_t H = c.hidden, D = kHeadDim;
  wbytes_ = 0;
  // layers; k / v of every layer kept for the context projections
  std::vector<Tensor> ks(c.layers), vs(c.layers);
  std::vector<uint16_t> kn_all;
  L_.assign(c.layers, Layer{});
  for (int l = 0; l < c.layers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    Layer& Ly = L_[l];
    {
      const Tensor q = src(p + "self_attn.q_proj.weight");
      Ly.q = nvfp4_of({{&q, at(q, 0, qh_ * D, "q_proj"), qh_ * D, 0, H}}, "q_proj", &wbytes_);
    }
    ks[l] = src(p + "self_attn.k_proj.weight"), vs[l] = src(p + "self_attn.v_proj.weight");
    Ly.k = nvfp4_of({{&ks[l], at(ks[l], 0, kvh_ * D, "k_proj"), kvh_ * D, 0, H}}, "k_proj", &wbytes_);
    Ly.v = nvfp4_of({{&vs[l], at(vs[l], 0, kvh_ * D, "v_proj"), kvh_ * D, 0, H}}, "v_proj", &wbytes_);
    {
      const Tensor o = src(p + "self_attn.o_proj.weight");
      Ly.o = nvfp4_of({{&o, 0, H, at(o, 1, qh_ * D, "o_proj"), qh_ * D}}, "o", &wbytes_);
    }
    {
      const Tensor ga = src(p + "mlp.gate_proj.weight"), up = src(p + "mlp.up_proj.weight");
      Ly.gu = nvfp4_of({{&ga, at(ga, 0, I_, "gate_proj"), I_, 0, H}, {&up, at(up, 0, I_, "up_proj"), I_, 0, H}},
                       "gate_up", &wbytes_);
    }
    {
      const Tensor dn = src(p + "mlp.down_proj.weight");
      Ly.down = nvfp4_of({{&dn, 0, H, at(dn, 1, I_, "down_proj"), I_}}, "down", &wbytes_);
    }
    if (c.conv_group) {  // DFlash2: the two convs' kernel_projection (whole: the conv runs on full rows) + base_kernel
      const double w0 = wbytes_;
      const int64_t CG = 4 * H / c.conv_group;
      const Tensor ka = src(p + "attention_conv.kernel_projection.weight");
      const Tensor km = src(p + "mlp_conv.kernel_projection.weight");
      Ly.ca = nvfp4_of({{&ka, 0, CG, 0, H}}, "attention_conv", &wbytes_);
      Ly.cm = nvfp4_of({{&km, 0, CG, 0, H}}, "mlp_conv", &wbytes_);
      Ly.cab = vec_bf16(src(p + "attention_conv.base_kernel"), 4 * H, "attention_conv.base_kernel", &wbytes_);
      Ly.cmb = vec_bf16(src(p + "mlp_conv.base_kernel"), 4 * H, "mlp_conv.base_kernel", &wbytes_);
      pbytes_[1] += wbytes_ - w0;
    }
    Ly.in_ln = vec_bf16(src(p + "input_layernorm.weight"), H, "input_layernorm", &wbytes_);
    Ly.post_ln = vec_bf16(src(p + "post_attention_layernorm.weight"), H, "post_attention_layernorm", &wbytes_);
    Ly.qn = vec_bf16(src(p + "self_attn.q_norm.weight"), D, "q_norm", &wbytes_);
    const Tensor kn = src(p + "self_attn.k_norm.weight");
    Ly.kn = vec_bf16(kn, D, "k_norm", &wbytes_);
    const uint16_t* kw = reinterpret_cast<const uint16_t*>(kn.w.data());
    kn_all.insert(kn_all.end(), kw, kw + D);
  }
  kn_all_ = dup<bf16>(kn_all.data(), kn_all.size());
  {  // the context K and V of every layer, one Lin each: row = [layer][kvh][128] (a second copy of the k / v rows)
    std::vector<Cut> kc, vc;
    const int64_t k0 = pre_ ? 0 : R_ * kvh_ * D;  // (the extents were checked above: Ly.k / Ly.v)
    for (int l = 0; l < c.layers; l++)
      kc.push_back({&ks[l], k0, kvh_ * D, 0, H}), vc.push_back({&vs[l], k0, kvh_ * D, 0, H});
    kc_ = nvfp4_of(kc, "context k", &wbytes_);
    vc_ = nvfp4_of(vc, "context v", &wbytes_);
  }
  ks.clear(), vs.clear();
  {
    const Tensor fc = src("fc.weight");
    fc_ = nvfp4_of({{&fc, at(fc, 0, Hp_, "fc"), Hp_, 0, int64_t(c.ntaps) * H}}, "fc", &wbytes_);
  }
  hnorm_ = vec_bf16(src("hidden_norm.weight"), H, "hidden_norm", &wbytes_);
  norm_ = vec_bf16(src("norm.weight"), H, "norm", &wbytes_);
  if (sel) {  // DFlash2's selector: hidden_projection (whole) and the two codebooks as 4-bit tables (rows looked up)
    const double w0 = wbytes_;
    const Tensor hp = src("candidate_selector.hidden_projection.weight");
    hp_ = nvfp4_of({{&hp, 0, c.mrank, 0, H}}, "hidden_projection", &wbytes_);
    auto table = [&](const char* name, uint8_t*& cc, uint8_t*& cs, float& g) {
      const Tensor t = src(name);
      if (t.fmt != kTNVFP4 || t.shape != std::vector<int64_t>{c.vocab, c.mrank})
        qlog::fail("drafter", "%s: NVFP4 [%d, %d] expected", name, c.vocab, c.mrank);
      cc = dup<uint8_t>(t.w.data(), t.w.size()), cs = dup<uint8_t>(t.sc.data(), t.sc.size()), g = t.g;
      wbytes_ += double(t.w.size() + t.sc.size());
    };
    table("candidate_selector.predecessor_codebook", pcc_, pcs_, pcg_);
    table("candidate_selector.successor_codebook", scc_, scs_, scg_);
    pbytes_[2] += wbytes_ - w0;
  } else {
    const double w0 = wbytes_;
    const Tensor w1 = src("markov_head.markov_w1.weight");
    if (w1.fmt != kTNVFP4 || w1.shape != std::vector<int64_t>{c.vocab, c.mrank})
      qlog::fail("drafter", "markov_w1: NVFP4 [%d, %d] expected", c.vocab, c.mrank);
    w1c_ = dup<uint8_t>(w1.w.data(), w1.w.size()), w1s_ = dup<uint8_t>(w1.sc.data(), w1.sc.size()), w1g_ = w1.g;
    wbytes_ += double(w1.w.size() + w1.sc.size());
    const Tensor w2 = src("markov_head.markov_w2.weight");
    w2_ = nvfp4_of({{&w2, at(w2, 0, Vp_, "markov_w2"), Vp_, 0, c.mrank}}, "markov_w2", &wbytes_);
    pbytes_[2] += wbytes_ - w0;
  }
  if (c.confidence) {
    const Tensor w = src("confidence_head.proj.weight"), b = src("confidence_head.proj.bias");
    if (w.fmt != kTBF16 || numel(w.shape) != H + c.mrank || b.fmt != kTBF16 || numel(b.shape) != 1)
      qlog::fail("drafter", "confidence head: bf16 [1, %lld] + [1] expected", (long long)(H + c.mrank));
    std::vector<float> f(size_t(H + c.mrank) + 1);
    const uint16_t* x = reinterpret_cast<const uint16_t*>(w.w.data());
    for (int64_t k = 0; k < H + c.mrank; k++) f[k] = bf2f(x[k]);
    cw_ = dup<float>(f.data(), size_t(H + c.mrank));
    const float bb = bf2f(*reinterpret_cast<const uint16_t*>(b.w.data()));
    cb_ = dup<float>(&bb, 1);
  }
  {  // RoPE inverse frequencies θ^(−2i / 128) (fp64 → fp32)
    std::vector<float> inv(64);
    for (int i = 0; i < 64; i++) inv[i] = float(1.0 / std::pow(double(c.theta), double(2 * i) / 128.0));
    inv_ = dup<float>(inv.data(), 64);
  }
  // buffers
  const int S = slots_, M = c.block * S, kvw = c.layers * kvh_ * int(D);
  fco_ = dalloc<bf16>(size_t(kPiece) * Hp_), fcf_ = W_ > 1 ? dalloc<bf16>(size_t(kPiece) * H) : fco_;
  nrm_ = dalloc<bf16>(size_t(kPiece) * H), cks_ = dalloc<bf16>(size_t(kPiece) * kvw), cvs_ = dalloc<bf16>(size_t(kPiece) * kvw);
  cin_.init({size_t(crows_) * sizeof(CtxRow)});
  cmeta_ = reinterpret_cast<CtxRow*>(cin_.at(0));
  CUDA_CHECK(cudaMallocHost(&hmeta_, size_t(crows_) * sizeof(CtxRow)));
  emb_ = dalloc<bf16>(size_t(S) * H), mask_ = dalloc<bf16>(H);
  res_ = dalloc<bf16>(size_t(M) * H), h_ = dalloc<bf16>(size_t(M) * H), q_ = dalloc<bf16>(size_t(M) * qh_ * D);
  k_ = dalloc<bf16>(size_t(M) * kvh_ * D), v_ = dalloc<bf16>(size_t(M) * kvh_ * D);
  o_ = dalloc<bf16>(size_t(M) * qh_ * D), part_ = dalloc<bf16>(size_t(M) * H);
  gu_ = dalloc<bf16>(size_t(M) * 2 * I_), act_ = dalloc<bf16>(size_t(M) * I_);
  base_ = dalloc<float>(size_t(M) * Vp_);
  if (!sel) {  // the Markov chain's rows
    acc_ = dalloc<float>(size_t(S) * Vp_);
    lat_ = dalloc<bf16>(size_t(S) * c.mrank), mem_ = dalloc<bf16>(size_t(nd_) * S * c.mrank);
    zh_ = dalloc<bf16>(size_t(nd_) * S * Vp_), full_ = W_ > 1 ? dalloc<bf16>(size_t(S) * c.vocab) : nullptr;
    apart_ = dalloc<float2>(size_t(S) * logit_blocks(Vp_)), cand_ = dalloc<float2>(S);
    cands_ = dalloc<float2>(size_t(S) * W_);
  } else {  // the selector's: candidates by block row, the codebook rows and scores of slots × drafts positions
    const size_t ne = size_t(S) * nd_ * kSelTop;
    rec_ = dalloc<SparseCand>(size_t(M) * kSparseRec), cpk_ = dalloc<Cand>(size_t(M) * kSelTop);
    call_ = W_ > 1 ? dalloc<Cand>(size_t(M) * kSelTop * W_) : cpk_;
    ids_ = dalloc<int>(size_t(M) * kSelTop), ux_ = dalloc<float>(size_t(M) * kSelTop);
    hpr_ = dalloc<bf16>(size_t(M) * c.mrank);
    pidx_ = dalloc<int>(ne), sidx_ = dalloc<int>(ne);
    prow_ = dalloc<bf16>(ne * c.mrank), srow_ = dalloc<bf16>(ne * c.mrank);
    S_ = dalloc<float>(ne * kSelTop);
    old_ = dalloc<int>(size_t(S) * kSelTop);
    CUDA_CHECK(cudaMemset(old_, 0xFF, size_t(S) * kSelTop * 4));  // −1: nothing written yet
  }
  if (c.conv_group) cv_ = dalloc<bf16>(size_t(M) * H), coef_ = dalloc<bf16>(size_t(M) * (4 * H / c.conv_group));
  zf_ = dalloc<float>(size_t(S) * c.vocab), qp_ = dalloc<float>(size_t(S) * nd_), prob_ = dalloc<float>(S);
  conf_ = dalloc<float>(size_t(S) * nd_);
  tok_ = dalloc<int>(S), drafts_ = dalloc<int>(size_t(S) * nd_);
  aws_ = dalloc<uint8_t>(attn_ws(S, kvh_, c.block * (c.qheads / c.kvheads)));
  // a call's inputs, one block (graph: one pinned copy; else each array)
  in_.init({size_t(S) * sizeof(Seq), size_t(S) * 4, size_t(S) * 4, size_t(S) * 4, size_t(S) * 4, size_t(S) * 4,
            size_t(S) * 8, size_t(nd_) * S * 8, size_t(S) * 4});
  seq_ = reinterpret_cast<Seq*>(in_.at(0)), prev_ = reinterpret_cast<int*>(in_.at(1));
  p_temp_ = reinterpret_cast<float*>(in_.at(2)), p_topp_ = reinterpret_cast<float*>(in_.at(3));
  p_minp_ = reinterpret_cast<float*>(in_.at(4)), p_topk_ = reinterpret_cast<int*>(in_.at(5));
  p_seed_ = reinterpret_cast<uint64_t*>(in_.at(6)), p_ctr_ = reinterpret_cast<uint64_t*>(in_.at(7));
  sflag_ = reinterpret_cast<int*>(in_.at(8));  // P807 (sent only while Spec::strict is on)
  CUDA_CHECK(cudaMallocHost(&pin_, size_t(S) * 64 + size_t(kMaxBlock) * S * 8 + 4096));
  CUDA_CHECK(cudaMallocHost(&pout_, size_t(S) * kAgreeRow));
  agree_ = dalloc<uint8_t>(size_t(S) * kAgreeRow * (1 + W_));
  // the mask rows: the target's embedding of mask_token
  {
    int* t = dalloc<int>(1);
    // on s, the hook's stream: a plain cudaMemcpy from pageable memory may return before its DMA lands, and s (non-
    // blocking) does not wait for the legacy stream — the embed could read the id early
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamLegacy));  // (dalloc's memset)
    CUDA_CHECK(cudaMemcpyAsync(t, &c.mask_token, 4, cudaMemcpyHostToDevice, s));
    hk_.embed(t, 1, mask_, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaFree(t));
  }
  // the selector's drawn rows: −inf off the candidates, kept so by sel_row (after the legacy stream's memsets landed)
  if (sel) {
    CUDA_CHECK(cudaDeviceSynchronize());
    fill_ninf(zf_, size_t(S) * c.vocab, s);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  pbytes_[0] = wbytes_ - pbytes_[1] - pbytes_[2];
  qlog::info("drafter", "rank%d/%d · %d layers NVFP4 · %.2f GiB · %d drafts a round · KV K %s V %s %zu B a row%s", R_,
             W_, c.layers, weight_gib(), nd_, kf8_ ? "e4m3" : "bf16", vf8_ ? "e4m3" : "bf16", row_bytes(),
             c.window ? (", ring " + std::to_string(ring_rows()) + " rows a slot").c_str() : "");
  if (sel || c.conv_group)  // (the DFlash2 kind: its weights by part — a model sizes its pool around them)
    qlog::info("drafter", "rank%d · weights by part: linears + norms %.3f · convs %.3f · selector %.3f GiB%s", R_,
               part_gib(0), part_gib(1), part_gib(2), pre_ ? " (rank part)" : "");
}

void Drafter::caches(const Cache* views) {
  for (int l = 0; l < C_.layers; l++) cache_.l[l] = views[l];
  cache_.kvh = kvh_, cache_.kf8 = kf8_ ? 1 : 0, cache_.vf8 = vf8_ ? 1 : 0;
  cache_ok_ = true;
}

std::vector<CtxRow> Drafter::ctx_meta(const std::vector<int>& pos, const std::vector<int>& slot) {
  std::vector<CtxRow> m(pos.size());
  std::map<int, int> last;
  for (size_t k = 0; k < pos.size(); k++) {
    auto it = last.find(slot[k]);
    if (it == last.end() || it->second < pos[k]) last[slot[k]] = pos[k];
  }
  for (size_t k = 0; k < pos.size(); k++) m[k] = CtxRow{pos[k], slot[k], last[slot[k]]};
  return m;
}

void Drafter::lin(const Lin& L, const bf16* x, bf16* y, int M, cudaStream_t s) {
  for (int m0 = 0; m0 < M; m0 += kDecodeRows)
    lin_forward(L, x + size_t(m0) * L.k, y + size_t(m0) * L.n, std::min(kDecodeRows, M - m0), s);
}

void Drafter::ar(bf16* x, size_t n, cudaStream_t s) {
  if (W_ > 1) comm_->all_reduce(x, n, false, s, false);
}

void Drafter::ctx(const bf16* taps, const std::vector<int>& pos, const std::vector<int>& slot, cudaStream_t s,
                  const Switches& sw) {
  const int M = int(pos.size());
  if (M > crows_) qlog::fail("drafter", "ctx: %d rows (load: %d)", M, crows_);
  if (M <= 0) return;
  const std::vector<CtxRow> m = ctx_meta(pos, slot);
  if (sw.ctx_pin) {  // P3109: one pinned copy, buffers alternating (no wait for this call's)
    const StepInputs::Up up{cmeta_, m.data(), M * sizeof(CtxRow)};
    cin_.send_pinned(&up, 1, M * sizeof(CtxRow), s);
  } else {
    CUDA_CHECK(cudaStreamSynchronize(s));  // (the pinned staging of the previous call)
    std::memcpy(hmeta_, m.data(), M * sizeof(CtxRow));
    CUDA_CHECK(cudaMemcpyAsync(cmeta_, hmeta_, M * sizeof(CtxRow), cudaMemcpyHostToDevice, s));
  }
  ctx_dev(taps, cmeta_, M, s, sw.pdl && M <= 64 && !sync_mode());
}

void Drafter::ctx_dev(const bf16* taps, const CtxRow* meta, int M, cudaStream_t s, bool pdl) {
  if (!cache_ok_) qlog::fail("drafter", "ctx before caches()");
  if (M > crows_) qlog::fail("drafter", "ctx: %d rows (load: %d)", M, crows_);
  const int H = C_.hidden, K = C_.ntaps * H;
  for (int k0 = 0; k0 < M; k0 += kPiece) {
    const int n = std::min(kPiece, M - k0);
    lin(fc_, taps + size_t(k0) * K, fco_, n, s);  // this rank's fc output rows
    if (W_ > 1) {
      const AgPiece pc{fco_, fcf_, 2LL * Hp_, 2LL * H, 0, 2LL * Hp_, 2 * Hp_};
      comm_->gather_rows(&pc, 1, n, s, false);
    }
    rms_rows(fcf_, H, n, H, hnorm_, C_.eps, nrm_, H, s, pdl);  // hidden_norm
    lin(kc_, nrm_, cks_, n, s);  // every layer's k of this rank's heads
    lin(vc_, nrm_, cvs_, n, s);  // … and v
    ctx_kv(cks_, cvs_, meta + k0, n, C_.layers, kn_all_, C_.eps, inv_, cache_, s, pdl);
  }
}

// DFlash2's draft chain (Markov::kSelector; drafter.h): the candidates of every block row, the scores of every
// (predecessor, candidate) pair of the drafts, then the walk — a pick or a draw a draft
void Drafter::selector(int B, bool drawn, bool gc, bool pdl, Spec* sp, cudaStream_t s) {
  const Config& c = C_;
  const int M = c.block * B, row0 = 1, N = nd_, n = B * N * kSelTop;
  sample_cands(base_, M, Vp_, R_ * Vp_, rec_, s);  // this rank's vocabulary part: its candidates from the top
  cand_pack(rec_, M, cpk_, s, pdl);
  if (W_ > 1) {
    const long long w = (long long)sizeof(Cand) * kSelTop;
    const AgPiece pc{cpk_, call_, w, w * W_, 0, w, int(w)};
    comm_->gather_rows(&pc, 1, M, s, false);
  }
  cand_merge(call_, W_, M, ids_, ux_, s, pdl);
  lin(hp_, h_, hpr_, M, s);
  sel_index(ids_, prev_, B, c.block, row0, N, pidx_, sidx_, s, pdl);  // (prev_: the anchors until the first pick)
  nvfp4_rows(pcc_, pcs_, pcg_, c.mrank, pidx_, n, prow_, nullptr, s, pdl);
  nvfp4_rows(scc_, scs_, scg_, c.mrank, sidx_, n, srow_, nullptr, s, pdl);
  sel_edges(prow_, srow_, ux_, hpr_, B, c.block, row0, N, c.mrank, S_, s, pdl);
  for (int t = 0; t < N; t++) {
    if (!drawn) {
      // P809: the walk row (from the predecessor, before the pick moves prev_) → its softmax at the pick, T 1
      if (gc) sel_row(S_, ids_, prev_, B, c.block, row0, N, t, zf_, c.vocab, old_, s, pdl);
      sel_pick(S_, ids_, B, c.block, row0, N, t, nd_, prev_, drafts_, qp_, s, pdl);
      if (gc) {
        greedy_conf_rows(zf_, B, c.vocab, p_temp_, prev_, prob_, s);
        put_qp(prob_, B, t, nd_, qp_, s, false);
      }
    } else {  // the q row (−inf off the candidates), the draw at the temperature, the row kept for the accept
      sel_row(S_, ids_, prev_, B, c.block, row0, N, t, zf_, c.vocab, old_, s, pdl);
      sample_rows(zf_, B, c.vocab, p_temp_, p_topk_, p_topp_, p_minp_, p_seed_, p_ctr_ + size_t(t) * B, tok_, prob_, s);
      if (gc) greedy_conf_rows(zf_, B, c.vocab, p_temp_, tok_, prob_, s);  // P809: the call's greedy rows (T 0)
      put(tok_, prob_, B, t, nd_, prev_, drafts_, qp_, zf_, c.vocab, seq_, p_temp_, sp->qs, s, false);
    }
  }
}

void Drafter::forward(int B, int hmax, bool drawn, bool gc, bool pdl, bool agree, Spec* sp, cudaStream_t s) {
  const Config& c = C_;
  const int M = c.block * B, H = c.hidden, grp = c.qheads / c.kvheads;
  const size_t HB = size_t(M) * H;
  hk_.embed(prev_, B, emb_, s);  // the anchors' rows (prev_ holds the anchors until the chain's first pick)
  embed_block(emb_, mask_, B, c.block, H, L_[0].in_ln, c.eps, res_, h_, s, pdl);
  // DFlash2's convs (conv_group): x = the normed rows → coef = kernel_projection(x) → conv side 0 (prepare) → the
  // sublayer → its all-reduce → conv side 1 (finish, the same coef) → the residual add. x: the sublayer's input rows,
  // pend: the sublayer output the next residual add takes (cv_ is free again once that add ran)
  const bool cvn = c.conv_group > 0;
  const bf16* pend = part_;
  for (int l = 0; l < c.layers; l++) {
    const Layer& Ly = L_[l];
    if (l) add_norm(res_, pend, Ly.in_ln, M, H, c.eps, h_, s, pdl);
    const bf16* x = h_;
    if (cvn) {
      lin(Ly.ca, h_, coef_, M, s);
      conv2(h_, coef_, 0, Ly.cab, M, c.block, H, c.conv_group, cv_, s, pdl);
      x = cv_;
    }
    lin(Ly.q, x, q_, M, s), lin(Ly.k, x, k_, M, s), lin(Ly.v, x, v_, M, s);
    qk_block(q_, k_, v_, seq_, B, c.block, qh_, Ly.qn, Ly.kn, c.eps, inv_, cache_, l, s, pdl);
    attn(q_, qh_ * kHeadDim, seq_, B, c.block, grp, cache_, l, c.causal, c.window, hmax, aws_, o_, s, pdl,
         c.row_window);
    lin(Ly.o, o_, part_, M, s);
    ar(part_, HB, s);
    pend = part_;
    if (cvn) conv2(part_, coef_, 1, Ly.cab + 2 * H, M, c.block, H, c.conv_group, cv_, s, pdl), pend = cv_;
    add_norm(res_, pend, Ly.post_ln, M, H, c.eps, h_, s, pdl);
    x = h_;
    if (cvn) {
      lin(Ly.cm, h_, coef_, M, s);
      conv2(h_, coef_, 0, Ly.cmb, M, c.block, H, c.conv_group, cv_, s, pdl);
      x = cv_;
    }
    lin(Ly.gu, x, gu_, M, s);
    silu_mul(gu_, M, I_, act_, s, pdl);
    lin(Ly.down, act_, part_, M, s);
    ar(part_, HB, s);
    pend = part_;
    if (cvn) conv2(part_, coef_, 1, Ly.cmb + 2 * H, M, c.block, H, c.conv_group, cv_, s, pdl), pend = cv_;
  }
  add_norm(res_, pend, norm_, M, H, c.eps, h_, s, pdl);   // H: the final norm's rows
  hk_.head(h_, M, base_, s);                              // base logits of every block row (this rank's part)
  const int row0 = c.anchor_first ? 0 : 1, nb = logit_blocks(Vp_);
  const bool st = sp && sp->strict.on();  // P807
  const bool sel = c.markov == Markov::kSelector;
  if (sel) selector(B, drawn, gc, pdl, sp, s);  // (P807's mask is not applied to its drafts: the q rows are what was drawn)
  for (int i = 0; i < (sel ? 0 : nd_); i++) {
    // vanilla Markov: e = w1[prev] (also kept for the confidence head), bias = e · w2ᵀ (this rank's part)
    nvfp4_rows(w1c_, w1s_, w1g_, c.mrank, prev_, B, lat_, mem_ + size_t(i) * B * c.mrank, s, pdl);
    lin_forward_f32(w2_, lat_, acc_, B, s);
    // P807: the step's input (prev) closes an open block; still open → the masked ids of base row row0 + i to −inf (a
    // plain launch: it reads prev, the last pick's / put's output)
    if (st)
      strict_chain(base_, c.block, row0 + i, Vp_, R_ * Vp_, B, prev_, sflag_, sp->strict_ids(), sp->strict_n(),
                   sp->strict.close, s);
    bf16* zh = zh_ + size_t(i) * B * Vp_;
    logits(base_, c.block, row0 + i, acc_, B, Vp_, R_ * Vp_, c.vocab_real, zh, apart_, s, pdl);
    if (!drawn) {  // greedy: each rank's first maximum, exchanged
      argmax(apart_, nb, B, cand_, s, pdl);
      if (W_ > 1) {
        const AgPiece pc{cand_, cands_, 8, 8LL * W_, 0, 8, 8};
        comm_->gather_rows(&pc, 1, B, s, false);
      }
      pick(W_ > 1 ? cands_ : cand_, W_, B, i, nd_, prev_, drafts_, qp_, s, pdl);
      if (gc) {  // P809: the full row on every rank (as a draw's), its softmax at the pick (prev_), T 1
        const bf16* full = zh;
        if (W_ > 1) {
          const AgPiece pc{zh, full_, 2LL * Vp_, 2LL * c.vocab, 0, 2LL * Vp_, 2 * Vp_};
          comm_->gather_rows(&pc, 1, B, s, false);
          full = full_;
        }
        qrows(full, B, c.vocab, c.vocab_real, zf_, s, pdl);
        greedy_conf_rows(zf_, B, c.vocab, p_temp_, prev_, prob_, s);
        put_qp(prob_, B, i, nd_, qp_, s, false);
      }
    } else {  // drawn: the full rows on every rank, the same draws; q rows kept for the accept
      const bf16* full = zh;
      if (W_ > 1) {
        const AgPiece pc{zh, full_, 2LL * Vp_, 2LL * c.vocab, 0, 2LL * Vp_, 2 * Vp_};
        comm_->gather_rows(&pc, 1, B, s, false);
        full = full_;
      }
      qrows(full, B, c.vocab, c.vocab_real, zf_, s, pdl);
      sample_rows(zf_, B, c.vocab, p_temp_, p_topk_, p_topp_, p_minp_, p_seed_, p_ctr_ + size_t(i) * B, tok_, prob_, s);
      if (gc) greedy_conf_rows(zf_, B, c.vocab, p_temp_, tok_, prob_, s);  // P809: the call's greedy rows (T 0)
      // a plain launch: it reads the draw (a programmatic dependent of the sampler's cluster kernel may read the token
      // before the probability landed — Inkling 12-03)
      put(tok_, prob_, B, i, nd_, prev_, drafts_, qp_, zf_, c.vocab, seq_, p_temp_, sp->qs, s, false);
    }
  }
  if (c.confidence) confidence(h_, c.block, row0, mem_, B, nd_, H, c.mrank, cw_, cb_, conf_, s, pdl);
  if (W_ > 1 && agree) {  // P3110: each sequence's drafts ‖ q probabilities ‖ conf, rank 0's for all
    const size_t w = size_t(nd_) * 4;
    CUDA_CHECK(cudaMemcpy2DAsync(agree_, kAgreeRow, drafts_, w, w, B, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(agree_ + kAgreeRow / 3, kAgreeRow, qp_, w, w, B, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(agree_ + 2 * kAgreeRow / 3, kAgreeRow, conf_, w, w, B, cudaMemcpyDeviceToDevice, s));
    const AgPiece pc{agree_, agree_ + size_t(slots_) * kAgreeRow, kAgreeRow, (long long)kAgreeRow * W_, 0, kAgreeRow,
                     kAgreeRow};
    comm_->gather_rows(&pc, 1, B, s, false);
  }
}

void Drafter::draft(const std::vector<SpecSeq*>& seqs, Spec* sp, long max_pos, cudaStream_t s, const Switches& sw) {
  if (!cache_ok_) qlog::fail("drafter", "draft before caches()");
  const Config& c = C_;
  std::vector<SpecSeq*> go;
  for (SpecSeq* q : seqs) {
    q->drafts.clear(), q->conf.clear(), q->qp.clear();
    if (sp) sp->qd[q->slot] = Spec::QDraw{};
    if (q->pos + c.block > max_pos) continue;  // the block would pass the cache rows: none
    go.push_back(q);
  }
  const int B = int(go.size());
  if (!B) return;
  if (B > slots_) qlog::fail("drafter", "draft: %d sequences (load: %d)", B, slots_);
  bool drawn = false, greedy = false;
  int hmax = 0;
  for (SpecSeq* q : go) drawn |= q->temp > 0.f, greedy |= !(q->temp > 0.f), hmax = std::max(hmax, q->pos + c.block);
  // P684 / P809: the rule (this drafter's own, else Spec's) cuts the call's sequences when it has ≤ solo of them;
  // gc: the greedy ones' q probabilities are computed for it (P809)
  const SpecRule* rule = sw.rule ? sw.rule : sp ? &sp->rule : nullptr;
  const bool cut = sw.adapt && sp && B <= rule->solo;
  const bool gc = cut && sw.greedy && greedy;
  const bool st = sp && sp->strict.on();  // P807: each sequence's block open after `last` (its first step's mode)
  std::vector<int> hf(st ? B : 0);
  for (int b = 0; b < int(hf.size()); b++) hf[b] = sp->strict.after(sp->strict.state(go[b]->slot), go[b]->last);
  if (drawn && !sp) qlog::fail("drafter", "drawn drafts need the Spec (q rows)");
  if (drawn) sp->qs_alloc();
  const bool gv = sw.graph && !sync_mode();
  const bool pdl = sw.pdl && !sync_mode();
  const bool agree = sw.agree && W_ > 1;
  // the call's inputs (seq, tokens, sampling parameters, counters); a draw's counter: 2^63 | anchor · 16 | draft
  std::vector<Seq> hs(B);
  std::vector<int> ht(B), tk(B);
  std::vector<float> tf(size_t(3) * B);
  std::vector<uint64_t> sd(B), ct(size_t(nd_) * B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *go[b];
    hs[b] = Seq{q.slot, q.pos}, ht[b] = q.last;
    tf[b] = q.temp > 0.f ? q.temp : 0.f;  // draws: the temperature; truncation only with draw_trunc
    tf[B + b] = c.draw_trunc ? q.top_p : 1.f, tf[2 * B + b] = c.draw_trunc ? q.min_p : 0.f;
    tk[b] = c.draw_trunc ? q.top_k : 0;
    sd[b] = q.seed;
    for (int i = 0; i < nd_; i++) ct[size_t(i) * B + b] = 1ull << 63 | uint64_t(q.pos) << 4 | uint64_t(i);
  }
  if (gv) {  // P751: one pinned copy, no wait
    StepInputs::Up up[] = {{seq_, hs.data(), B * sizeof(Seq)},       {prev_, ht.data(), size_t(B) * 4},
                           {p_temp_, tf.data(), size_t(B) * 4},      {p_topp_, tf.data() + B, size_t(B) * 4},
                           {p_minp_, tf.data() + 2 * B, size_t(B) * 4}, {p_topk_, tk.data(), size_t(B) * 4},
                           {p_seed_, sd.data(), size_t(B) * 8},      {p_ctr_, ct.data(), ct.size() * 8},
                           {sflag_, hf.data(), hf.size() * 4}};
    // (P809 greedy-only call: the temperatures too — greedy_conf_rows reads them)
    const uint8_t* end = drawn ? reinterpret_cast<const uint8_t*>(p_ctr_ + ct.size()) : in_.at(gc ? 3 : 2);
    int n = drawn ? 8 : gc ? 3 : 2;
    if (st) up[n++] = up[8], end = reinterpret_cast<const uint8_t*>(sflag_ + B);  // (P807: the block past the flags)
    in_.send_pinned(up, n, size_t(end - in_.base()), s);
  } else {
    CUDA_CHECK(cudaStreamSynchronize(s));  // (the pinned staging of the previous call)
    uint8_t* p = static_cast<uint8_t*>(pin_);
    auto stage = [&](void* dst, const void* h, size_t n) {
      std::memcpy(p, h, n);
      CUDA_CHECK(cudaMemcpyAsync(dst, p, n, cudaMemcpyHostToDevice, s));
      p += (n + 15) / 16 * 16;
    };
    stage(seq_, hs.data(), B * sizeof(Seq)), stage(prev_, ht.data(), size_t(B) * 4);
    if (drawn) {
      stage(p_temp_, tf.data(), size_t(B) * 4), stage(p_topp_, tf.data() + B, size_t(B) * 4);
      stage(p_minp_, tf.data() + 2 * B, size_t(B) * 4), stage(p_topk_, tk.data(), size_t(B) * 4);
      stage(p_seed_, sd.data(), size_t(B) * 8), stage(p_ctr_, ct.data(), ct.size() * 8);
    } else if (gc) {
      stage(p_temp_, tf.data(), size_t(B) * 4);  // P809: greedy_conf_rows reads the temperatures
    }
    if (st) stage(sflag_, hf.data(), size_t(B) * 4);
  }
  B_ = B;
  if (gv) {
    // one graph per (sequences, drawn, attention grid bucket, switches, q rows): the bucket's largest anchor (1K, 2K, …
    // 32K keys, then the cap) — a graph replays for every anchor below it
    int hb = 1024;
    while (hb < hmax && hb < 32768) hb *= 2;
    if (hb < hmax) hb = 1 << 24;
    auto run = [&] { forward(B, hb, drawn, gc, pdl, agree, sp, s); };
    const long qs = drawn ? long(reinterpret_cast<intptr_t>(sp->qs)) : 0L;
    const size_t nodes = graphs_.run({B, long(drawn), hb, long(pdl) | long(agree) << 1 | long(st) << 2 | long(gc) << 3, qs},
                                     1, 32, s, run, [&](int) { run(); });
    if (nodes && (++gn_ & (gn_ - 1)) == 0)
      qlog::info("graph", "rank%d · draft graph %ld (B %d%s): %zu nodes", R_, gn_, B, drawn ? ", drawn" : "", nodes);
  } else {
    forward(B, hmax, drawn, gc, pdl, agree, sp, s);
  }
  // read back: drafts, q probabilities, conf (rank 0's under agree) — one wait
  std::vector<int> dr(size_t(B) * nd_);
  std::vector<float> qp(size_t(B) * nd_), cf(size_t(B) * nd_);
  uint8_t* h = static_cast<uint8_t*>(pout_);
  if (agree) {
    CUDA_CHECK(cudaMemcpy2DAsync(h, kAgreeRow, agree_ + size_t(slots_) * kAgreeRow, size_t(kAgreeRow) * W_, kAgreeRow,
                                 B, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (int b = 0; b < B; b++) {
      std::memcpy(&dr[size_t(b) * nd_], h + size_t(b) * kAgreeRow, nd_ * 4);
      std::memcpy(&qp[size_t(b) * nd_], h + size_t(b) * kAgreeRow + kAgreeRow / 3, nd_ * 4);
      std::memcpy(&cf[size_t(b) * nd_], h + size_t(b) * kAgreeRow + 2 * kAgreeRow / 3, nd_ * 4);
    }
  } else {
    const size_t n = dr.size() * 4;
    CUDA_CHECK(cudaMemcpyAsync(h, drafts_, n, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h + n, qp_, n, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h + 2 * n, conf_, n, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::memcpy(dr.data(), h, n), std::memcpy(qp.data(), h + n, n), std::memcpy(cf.data(), h + 2 * n, n);
  }
  for (int b = 0; b < B; b++) {
    SpecSeq& q = *go[b];
    const bool pr = q.temp > 0.f;
    int n = nd_;
    // P684: a sampled sequence in a call of ≤ solo sequences stops at the rule (a stopping time of the drafts); with
    // P809 a greedy one too, on its argmax probabilities against thg (one rule for every temperature). Calls of more
    // sequences — and greedy ones without P809 — verify the rule's fixed count (a length chosen before the draws)
    if (cut && (pr || sw.greedy)) {
      n = 1;
      while (rule->next(&qp[size_t(b) * nd_], n, nd_, !pr)) n++;
    } else if (sw.adapt && sp) {
      n = std::min(nd_, std::max(1, rule->fixed));
    }
    q.drafts.assign(dr.begin() + size_t(b) * nd_, dr.begin() + size_t(b) * nd_ + n);
    q.qp.assign(qp.begin() + size_t(b) * nd_, qp.begin() + size_t(b) * nd_ + n);
    if (c.confidence) q.conf.assign(cf.begin() + size_t(b) * nd_, cf.begin() + size_t(b) * nd_ + n);
    if (sp && pr)  // how the drafts were drawn (the accept's q)
      sp->qd[q.slot] = c.draw_trunc ? Spec::QDraw{true, q.temp, q.top_p, q.min_p, q.top_k} : Spec::QDraw{true, q.temp, 1.f, 0.f, 0};
    else if (sp)
      sp->qd[q.slot] = Spec::QDraw{};
  }
}

}  // namespace dsk
}  // namespace PLUS_NS
