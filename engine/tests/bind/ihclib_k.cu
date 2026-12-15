// Test kernels for the iHC skeleton of the hyper-connection library (kernels/mhc/ihc_lib.cuh), for
// engine/tests/lib_check.py (family ihc): the library under Hy4's policy shape (a stream 3072 wide, ε 1e-5 — the only
// engine with iHC) and every schedule an engine's entries pick (Hy4's kernels/ihc/ihc.cu): the base pair (k_stats +
// k_finish; k_post), onepass (P2410, T ≥ 65), dec (P2411, T ≤ 64; dec::post) and dec with the folded norm (P2412) —
// called directly, so no patch switch is read here. Sublayer pres as <8, false>, the head as <4, true>.
#include "core/common.h"

namespace PLUS_NS {
struct IhcPolicy {  // (kernels/mhc/ihc_lib.h: defined by the model before the header)
  static constexpr int kHidden = 3072;
  static constexpr float kEps = 1e-5f;
};
}  // namespace PLUS_NS
#include "kernels/mhc/ihc_lib.cuh"

namespace ihct {
namespace L = PLUS_NS::ihclib;
using bf16 = __nv_bfloat16;

int hidden() { return L::kHidden; }
size_t ws_floats(int T) { return L::ws_floats(T); }

// sched 0 base, 1 onepass, 2 dec, 3 dec + norm (y = z, the raw all-reduce output; zw its norm weights → yout)
void run(int sched, int nm, float* fn, float* sb, bf16* normw, bf16* R, const bf16* y, const bf16* zw, bf16* yout,
         const float* post_in, int T, float* ws, float* post_out, bf16* out, cudaStream_t s) {
  L::IhcW w;
  w.fn = fn, w.sb = sb, w.normw = normw, w.nm = nm;
  if (nm == 8) {
    if (sched == 0) L::run<8, false>(w, R, y, post_in, T, ws, post_out, out, s);
    else if (sched == 1) L::onepass::run<8, false>(w, R, y, post_in, T, ws, post_out, out, s);
    else if (sched == 2) L::dec::run<8, false>(w, R, y, nullptr, nullptr, post_in, T, ws, post_out, out, s);
    else L::dec::run<8, false>(w, R, y, zw, yout, post_in, T, ws, post_out, out, s);
  } else {
    if (sched == 0) L::run<4, true>(w, R, y, post_in, T, ws, nullptr, out, s);
    else if (sched == 1) L::onepass::run<4, true>(w, R, y, post_in, T, ws, nullptr, out, s);
    else L::dec::run<4, true>(w, R, y, nullptr, nullptr, post_in, T, ws, nullptr, out, s);
  }
  CUDA_CHECK(cudaGetLastError());
}

// the post step alone: sched 0 k_post, 2 dec::post
void post(int sched, bf16* R, const bf16* y, const float* p, int T, cudaStream_t s) {
  if (sched == 2) {
    L::dec::post(R, y, p, T, s);
  } else {
    const size_t n8 = size_t(T) * L::kQ / 8;
    L::k_post<<<unsigned((n8 + 255) / 256), 256, 0, s>>>(R, y, p, T);
  }
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace ihct
