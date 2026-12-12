// mhclib_k.cu — the mHC library's schedules (kernels/mhc/mhc_lib.cuh) under this engine's policy (PLUS_NS::MhcPolicy,
// its kernels/mhc/mhc.h), called by name for engine/tests/test_mhc.py (binding: tests/bind/mhclib.cpp; no torch here).
#include <vector>

#include "kernels/mhc/mhc.h"
#include "kernels/mhc/mhc_lib.cuh"

namespace mhct {
namespace lib = PLUS_NS::mhclib;
using P = PLUS_NS::MhcPolicy;
using bf16 = PLUS_NS::bf16;

std::vector<lib::Mixer> g_m;

// fn_f32, factor (0 rsqrt_eps, 1 inv_sqrt_eps), factor ε, hc ε, norm ε, post mult, sinkhorn, col (0 mul0, 1 fma01),
// embed_from_r
std::vector<double> policy() {
  return {double(P::kFnF32), double(int(P::kFactor)), double(P::kFactorEps), double(P::kHcEps), double(P::kNormEps),
          double(P::kPostMult), double(P::kSinkhorn), double(int(P::kCol)), double(P::kEmbedFromR)};
}

// fn fp32 [24][16384] (values exact in the policy's fn type), base [24], scale [3], nw bf16 bits [4096]
int upload(const float* fn, const float* base, const float* scale, const uint16_t* nw, bool broadcast) {
  g_m.push_back(lib::upload<P>([&](int n, int q) { return fn[size_t(n) * lib::kHcDim + q]; }, base, scale, nw, broadcast));
  return int(g_m.size()) - 1;
}

bool g_cpa = false;  // the schedules' cpa forms (P2417: fn by cp.async pieces instead of the bulk copy)
void reserve(int rows) { lib::reserve<P>(rows); }
void rows_force(int r) { lib::g_rows_force = r; }
void cpa(bool on) { g_cpa = on; }
float* ws() { return lib::g_ws; }
size_t ws_bytes() { return lib::ws_bytes(); }

template <int MODE>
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

// rows [r0, r0 + M) of buffers whose row 0 the pointers are at; mode 0 pre · 1 post + pre · 2 layer-0 pre · 3 post +
// pre (x = bf16(r))
void run(int s, int mode, int arg, int flags, int h, const void* in, void* R, int r0, int M, float* post, float* comb,
         void* inp, cudaStream_t st) {
  const lib::Mixer& m = g_m.at(h);
  const void* w = mode == 2 ? static_cast<const void*>(m.fnb) : m.fnq;
  const lib::Args a = lib::make_args(w, m.sb, m.nw, static_cast<const bf16*>(in), static_cast<bf16*>(R), r0, M, post,
                                     comb, static_cast<bf16*>(inp));
  switch (mode) {
    case 0: sched<0>(s, arg, flags, a, st); break;
    case 1: sched<1>(s, arg, flags, a, st); break;
    case 2: sched<2>(s, arg, flags, a, st); break;
    default: sched<3>(s, arg, flags, a, st); break;
  }
}

}  // namespace mhct
