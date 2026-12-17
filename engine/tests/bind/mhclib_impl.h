// mhclib_impl.h — the mHC test bindings' calls into the library (kernels/mhc/mhc_lib.cuh) over a list of policies:
// mhclib_k.cu (the engine's MhcPolicy, engine/tests/test_mhc.py) and mhcfam_k.cu (lib_check's fixed policies, family
// mhc; test_mhc.py --fam). Included after mhc_lib.cuh; MHCT_API(P0, P1, …) defines the binding's calls over the
// policies (index p = the order given). Also built against a library from before the shape was a policy member
// (lib_check's base side: no PLUS_MHCLIB_SHAPES): then every policy is H 4096 without kPrePrev, and tail / stream_mean
// report themselves absent (has_tail() false).
#pragma once
#include <stdexcept>
#include <vector>

namespace mhct {
namespace lib = PLUS_NS::mhclib;
using bf16 = PLUS_NS::bf16;

#ifdef PLUS_MHCLIB_SHAPES
constexpr bool kShapes = true;
template <class P>
constexpr int hidden() { return lib::Shp<P>::kHidden; }
template <class P>
constexpr bool pre_prev() { return lib::Shp<P>::kPrePrev; }
template <class P>
constexpr bool norm_rounded() { return lib::Shp<P>::kNormRounded; }
#else
constexpr bool kShapes = false;
template <class P>
constexpr int hidden() { return 4096; }
template <class P>
constexpr bool pre_prev() { return false; }
template <class P>
constexpr bool norm_rounded() { return false; }
#endif

template <class... Ps>
struct List {};
template <class... Ps>
constexpr int count(List<Ps...>) { return int(sizeof...(Ps)); }

struct Handle {
  int p;  // the policy index
  lib::Mixer m;
};
inline std::vector<Handle> g_m;
inline bool g_cpa = false;  // the schedules' cpa forms (P2417: fn by cp.async pieces instead of the bulk copy)

// fn_f32, factor (0 rsqrt_eps, 1 inv_sqrt_eps), factor ε, hc ε, norm ε, post mult, sinkhorn, col (0 mul0, 1 fma01),
// embed_from_r, hidden, pre_prev, norm_rounded
template <class P>
std::vector<double> policy_of() {
  return {double(P::kFnF32),     double(int(P::kFactor)), double(P::kFactorEps), double(P::kHcEps),
          double(P::kNormEps),   double(P::kPostMult),    double(P::kSinkhorn),   double(int(P::kCol)),
          double(P::kEmbedFromR), double(hidden<P>()),     double(pre_prev<P>()),  double(norm_rounded<P>())};
}

template <class P, int MODE>
void sched(int s, int arg, int flags, lib::Args a, cudaStream_t st) {
  switch (s) {
    case 0: lib::base<P, MODE>(a, st); break;
    case 1:  // chunk_rows: arg = rb, flags bit 0 = early_rows, bit 1 = k_chunk's early launch
      a.early = (flags >> 1) & 1;
      lib::chunk_rows<P, MODE>(a, arg, flags & 1, st, g_cpa);
      break;
    case 2: lib::pf<P, MODE>(a, arg, st, g_cpa); break;            // arg = NB (1 | 2)
    default: lib::pf2<P, MODE>(a, arg, flags & 1, st, g_cpa); break;  // arg = NB (2 | 4), flags bit 0 = discard
  }
}

template <class P>
void run_p(int s, int mode, int arg, int flags, const lib::Mixer& m, const void* in, void* R, int r0, int M,
           float* post, float* comb, void* inp, const float* pre_in, float* pre_out, cudaStream_t st) {
  const void* w = mode == 2 ? static_cast<const void*>(m.fnb) : m.fnq;
#ifdef PLUS_MHCLIB_SHAPES
  const lib::Args a = lib::make_args<P>(w, m.sb, m.nw, static_cast<const bf16*>(in), static_cast<bf16*>(R), r0, M, post,
                                        comb, static_cast<bf16*>(inp), pre_in, pre_out);
#else
  (void)pre_in, (void)pre_out;
  const lib::Args a = lib::make_args(w, m.sb, m.nw, static_cast<const bf16*>(in), static_cast<bf16*>(R), r0, M, post,
                                     comb, static_cast<bf16*>(inp));
#endif
  switch (mode) {
    case 0: sched<P, 0>(s, arg, flags, a, st); break;
    case 1: sched<P, 1>(s, arg, flags, a, st); break;
    case 2: sched<P, 2>(s, arg, flags, a, st); break;
    default: sched<P, 3>(s, arg, flags, a, st); break;
  }
}

template <class P>
void tail_p(const lib::Mixer& m, void* R, const void* in, const float* post, const float* comb, const float* pre,
            void* inp, void* ol, int M, cudaStream_t st) {
#ifdef PLUS_MHCLIB_SHAPES
  lib::Tail t{static_cast<bf16*>(R), static_cast<const bf16*>(in), post, comb, pre, m.nw, static_cast<bf16*>(inp),
              static_cast<bf16*>(ol), M};
  lib::tail<P>(t, st);
#else
  (void)m, (void)R, (void)in, (void)post, (void)comb, (void)pre, (void)inp, (void)ol, (void)M, (void)st;
  throw std::runtime_error("mhc tail: not in this library");
#endif
}

template <class P>
void smean_p(const void* R, int M, void* out, int ldo, cudaStream_t st) {
#ifdef PLUS_MHCLIB_SHAPES
  lib::stream_mean<P>(static_cast<const bf16*>(R), M, static_cast<bf16*>(out), ldo, st);
#else
  (void)R, (void)M, (void)out, (void)ldo, (void)st;
  throw std::runtime_error("mhc stream_mean: not in this library");
#endif
}

// f(P{}) for the policy of index p in List<Ps...>
template <class F, class P0, class... Ps>
void with(int p, F&& f, List<P0, Ps...>) {
  if (p == 0) f(P0{});
  else if constexpr (sizeof...(Ps) > 0) with(p - 1, f, List<Ps...>{});
  else throw std::out_of_range("mhc: no such policy");
}
}  // namespace mhct

// the binding's calls (declared in mhclib_py.h) over the policies given
#define MHCT_API(...)                                                                                                     \
  namespace mhct {                                                                                                        \
  using Pol = List<__VA_ARGS__>;                                                                                          \
  int policies() { return count(Pol{}); }                                                                                 \
  bool has_tail() { return kShapes; }                                                                                     \
  std::vector<double> policy(int p) {                                                                                     \
    std::vector<double> r;                                                                                                \
    with(p, [&](auto t) { r = policy_of<decltype(t)>(); }, Pol{});                                                        \
    return r;                                                                                                             \
  }                                                                                                                       \
  /* fn fp32 [24][4H] (values exact in the policy's fn type), base [24], scale [3], nw bf16 bits [H] */                  \
  int upload(int p, const float* fn, const float* base, const float* scale, const uint16_t* nw, bool broadcast) {         \
    with(p, [&](auto t) {                                                                                                 \
      using P = decltype(t);                                                                                              \
      const size_t D = size_t(4) * hidden<P>();                                                                           \
      g_m.push_back({p, lib::upload<P>([&](int n, int q) { return fn[size_t(n) * D + q]; }, base, scale, nw, broadcast)}); \
    }, Pol{});                                                                                                            \
    return int(g_m.size()) - 1;                                                                                           \
  }                                                                                                                       \
  void reserve(int rows) {                                                                                                \
    for (int p = 0; p < policies(); p++) with(p, [&](auto t) { lib::reserve<decltype(t)>(rows); }, Pol{});               \
  }                                                                                                                       \
  void rows_force(int r) { lib::g_rows_force = r; }                                                                       \
  void cpa(bool on) { g_cpa = on; }                                                                                       \
  float* ws() { return lib::g_ws; }                                                                                       \
  size_t ws_bytes() { return lib::ws_bytes(); }                                                                           \
  /* rows [r0, r0 + M) of buffers whose row 0 the pointers are at; mode 0 pre · 1 post + pre · 2 layer-0 pre · 3 post +  \
     pre (x = bf16(r)); pre_in / pre_out: kPrePrev policies */                                                            \
  void run(int s, int mode, int arg, int flags, int h, const void* in, void* R, int r0, int M, float* post, float* comb, \
           void* inp, const float* pre_in, float* pre_out, cudaStream_t st) {                                             \
    const Handle& x = g_m.at(h);                                                                                          \
    with(x.p, [&](auto t) {                                                                                               \
      run_p<decltype(t)>(s, mode, arg, flags, x.m, in, R, r0, M, post, comb, inp, pre_in, pre_out, st);                   \
    }, Pol{});                                                                                                            \
  }                                                                                                                       \
  void tail(int h, void* R, const void* in, const float* post, const float* comb, const float* pre, void* inp, void* ol, \
            int M, cudaStream_t st) {                                                                                     \
    const Handle& x = g_m.at(h);                                                                                          \
    with(x.p, [&](auto t) { tail_p<decltype(t)>(x.m, R, in, post, comb, pre, inp, ol, M, st); }, Pol{});                 \
  }                                                                                                                       \
  void smean(int p, const void* R, int M, void* out, int ldo, cudaStream_t st) {                                          \
    with(p, [&](auto t) { smean_p<decltype(t)>(R, M, out, ldo, st); }, Pol{});                                            \
  }                                                                                                                       \
  }  // namespace mhct
