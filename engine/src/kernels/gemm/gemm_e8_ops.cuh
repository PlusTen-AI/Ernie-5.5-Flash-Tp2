// gemm_e8_ops.cuh — the fused ops of the e8b schedules (gemm.h GemmPro / GemmEpi / GemmAux; ERNIE P1005 f8_fuse_ops,
// P1008 f8_tile_epi, P1011 f8_situ_epi): an op on the activation before its quantization (prologue), an op on the bf16
// output in the store (epilogue), a side row op in the same launch (GemmAux) — each saves a launch and a round trip.
//   generic (here): kProMul bf16(x ⊙ e); kEpiSigmoid bf16(σ(h)); kEpiAdd bf16(h + e); kEpiQ32 h and its MXFP8 copy by
//     the UE8M0 rule (act_scale_e8, G 32); kEpiMulQ bf16(h ⊙ e) as the next GEMM's activation (G 128)
//   the model's (its hook policy GemmHooks, below): kProNorm's row scale (its RMSNorm kernel's reduction tree, so the
//     fused value is that kernel's bits) and the normalized value; the gated activation of kProAct / kEpiActQ; the side
//     op of GemmAux. A model defines PLUS_GEMM_HOOKS 1 and struct GemmHooks in its kernels/gemm/gemm.cu before
//     gemm_impl.cuh; without them the stubs below (the host refuses those ops).
//   M ≤ 8 (the dec schedule's in-CTA quantization): the prologue in the GEMM's activation staging, GemmAux as an extra
//         unit of the launch, the epilogue in its store.
//   M > 8: one launch computes the op and quantizes the result (k_prep: the bytes the e8b act quant would write from the
//         op's separate kernel's output; GemmAux in the same launch); the epilogue in the GEMM's store where the
//         schedule takes it (dec / mid; tile / seq: gemm_epi_in_store), else one elementwise launch after it (k_epi).
// Bitwise: every value is the separate kernels' — each op's expression with its bf16 rounding, then the e8b act quant's
// amax, scale and e4m3 conversion. Both kernels are programmatic dependents (griddepcontrol.wait before any read or
// write). Included by gemm_e8.cuh.
#pragma once

namespace PLUS_NS {

#if !PLUS_GEMM_HOOKS
// no model hooks (a build without e8b fused ops of its own, the library's unit test): kProNorm, kProAct, kEpiActQ and
// GemmAux are refused on the host (kHave), the device stubs below never run
struct GemmHooks {
  static constexpr bool kHave = false;
  static bool norm_ok(int) { return false; }
  __device__ static void rows_rs(const bf16*, int, int, int, float*, float*) {}
  __device__ static float norm(float x, float, float) { return x; }
  __device__ static float act(float g, float) { return g; }
  __device__ static void aux_rows(const GemmAux&, int, int, int, int) {}
};
#endif

namespace ge8 {
using namespace gk;
namespace ops {

// the sigmoid gate on a bf16 value: bf16(1 / (1 + e^−h))
__device__ __forceinline__ bf16 sigmoid_bf16(bf16 h) {
  return __float2bfloat16_rn(__fdiv_rn(1.0f, 1.0f + expf(-__bfloat162float(h))));
}

// ---- M > 8: op + quantization in one launch -------------------------------------------------------------------------
struct PrepArgs {
  const bf16* x;
  int ldx;
  const bf16* pw;
  int pld;
  int M, k;
  uint8_t* q;   // e4m3 [M][ld]
  uint8_t* s;   // UE8M0 [M][ld / 128]
  int ld;
  GemmAux aux;  // aux.x == nullptr: none
  int nrow;     // blockIdx.x < nrow: rows 2·x, 2·x + 1, groups kGC·y …; then (y = 0) the side op, 4 rows a CTA
};
constexpr int kGC = 4;  // 128-groups per CTA and row

// 128 threads: rows 2x, 2x+1 × groups [kGC·y, kGC·y + kGC); a warp per (row, 128-group), 4 elements a lane — the e8b
// act quant's (k_act_quant, G = 128). kProNorm: each CTA takes its rows' rs over the whole row first (the hooks).
template <int OP>
__global__ void __launch_bounds__(128) k_prep(PrepArgs a) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (int(blockIdx.x) >= a.nrow) {
    if (blockIdx.y == 0) GemmHooks::aux_rows(a.aux, a.M, (blockIdx.x - a.nrow) * 4 + warp, 1 << 30, lane);
    return;
  }
  const int r0 = blockIdx.x * 2, mv = min(2, a.M - r0);
  [[maybe_unused]] __shared__ float red[8 * 8], rs[8];
  if constexpr (OP == kProNorm) GemmHooks::rows_rs(a.x + (size_t)r0 * a.ldx, a.ldx, a.k, mv, red, rs);
  const int g0 = blockIdx.y * kGC, gn = min(kGC, (a.k >> 7) - g0);
  for (int u = warp; u < mv * gn; u += 4) {  // warp-uniform
    const int rr = u / gn, g = g0 + u - rr * gn, c = g * 128 + lane * 4, row = r0 + rr;
    const uint2 xv = *reinterpret_cast<const uint2*>(a.x + (size_t)row * a.ldx + c);
    float v[4] = {bf16_lo(xv.x), bf16_hi(xv.x), bf16_lo(xv.y), bf16_hi(xv.y)};
    if constexpr (OP != kProNone) {
      const bf16* op = OP == kProNorm ? a.pw + c : OP == kProMul ? a.pw + (size_t)row * a.pld + c
                                                                 : a.x + (size_t)row * a.ldx + a.k + c;
      const uint2 wv = *reinterpret_cast<const uint2*>(op);
      const float w[4] = {bf16_lo(wv.x), bf16_hi(wv.x), bf16_lo(wv.y), bf16_hi(wv.y)};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        if constexpr (OP == kProNorm) v[i] = bf16r(GemmHooks::norm(v[i], rs[rr], w[i]));  // the model's RMSNorm
        else if constexpr (OP == kProMul) v[i] = bf16r(v[i] * w[i]);                     // a · b
        else v[i] = bf16r(GemmHooks::act(v[i], w[i]));                                   // the gated activation
      }
    }
    const float m = warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const uint32_t e = act_scale_e8(m, 1e-10f);
    uint32_t out = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) out |= quant_e4m3(v[i], e) << (8 * i);
    *reinterpret_cast<uint32_t*>(a.q + (size_t)row * a.ld + c) = out;
    if (lane == 0) a.s[(size_t)row * (a.ld >> 7) + g] = uint8_t(e);
  }
}

// ---- the epilogue after a GEMM that could not take it: in place on y [M, n] (row stride ldy) --------------------------
// kEpiSigmoid: σ; kEpiAdd: y + e; kEpiQ32: the UE8M0 quantization (G 32) of y into q [M][ldy] / qs [M][ldy/32]
__global__ void k_epi(int op, bf16* y, int ldy, int M, int n, const bf16* e, int lde, uint8_t* q, uint8_t* qs) {
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)M * n) return;  // whole warps (n % 32 == 0)
  const int m = int(i / n), c = int(i % n);
  bf16* p = y + (size_t)m * ldy + c;
  if (op == kEpiSigmoid) {
    *p = sigmoid_bf16(*p);
  } else if (op == kEpiAdd) {
    *p = __float2bfloat16_rn(__bfloat162float(*p) + __bfloat162float(e[(size_t)m * lde + c]));
  } else {
    const float h = __bfloat162float(*p);
    const uint32_t ex = act_scale_e8(warp_max(fabsf(h)), 1e-10f);
    q[(size_t)m * ldy + c] = uint8_t(quant_e4m3(h, ex));
    if ((threadIdx.x & 31) == 0) qs[(size_t)m * (ldy / 32) + c / 32] = uint8_t(ex);
  }
}

template <class... P, class... A>
void launch_pdl(void (*k)(P...), dim3 grid, unsigned block, cudaStream_t s, bool pdl, A... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid, cfg.blockDim = dim3(block), cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}

// x.pro of x.x → x.q / x.s (group 128, row stride x.ld), and the side op if aux
template <class X>
void prep(const X& x, int M, int k, const GemmAux* aux, cudaStream_t s, bool pdl) {
  PrepArgs a{x.x, x.ldx, x.pw, x.pld, M, k, x.q, x.s, x.ld, aux ? *aux : GemmAux{}, cdiv(M, 2)};
  const dim3 grid(unsigned(a.nrow + (aux ? cdiv(M, 4) : 0)), unsigned(cdiv(k / 128, kGC)));
  switch (x.pro) {
    case kProNorm: return launch_pdl(k_prep<kProNorm>, grid, 128, s, pdl, a);
    case kProMul: return launch_pdl(k_prep<kProMul>, grid, 128, s, pdl, a);
    case kProAct: return launch_pdl(k_prep<kProAct>, grid, 128, s, pdl, a);
    default: return launch_pdl(k_prep<kProNone>, grid, 128, s, pdl, a);
  }
}
inline void epi(const GemmOut& o, int M, cudaStream_t s, bool pdl) {
  const size_t n = (size_t)M * o.L->n;
  launch_pdl(k_epi, dim3(unsigned((n + 255) / 256)), 256, s, pdl, o.epi, static_cast<bf16*>(o.y), o.ldy, M, o.L->n,
             o.e, o.lde, o.q, static_cast<uint8_t*>(o.qs));
}

}  // namespace ops
}  // namespace ge8
}  // namespace PLUS_NS
