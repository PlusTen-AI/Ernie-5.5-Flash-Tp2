// p1321_pfa.cuh — P1321 exl3_pfa (included by exl3_impl.cuh after p1314_pf3.cuh): a prefill-kind call of P1304's or
// P1314's shapes run by P1304's kernel, of P1308's shapes by P1308's kernel (so the bits of the call without it), with
// the input rotation ahead of ONE GEMM grid instead of row slabs:
//   - a memset zeroes the call's ready counters (one int a 64-row block, in the workspace after xh);
//   - the rotation as a persistent grid (one 128-thread CTA an SM; an ordinary launch: it waits for x's producer):
//     pieces of 16 rows × 128 k in row-block order (piece q to CTA q mod G), x through NS cp.async stages of 4 KB (no
//     registers held while the loads fly), each warp 4 of a piece's rows, every value rot128's (the same fp32
//     products, butterflies, scale and fp16 rounding: the same xh); after a piece the CTA's barrier, a fence and one
//     atomic add to its 64-row block's counter; launch_dependents at entry, so the GEMM grid launches at once beside
//     it. A rotation CTA takes ≤ 8 K
//     registers and 16 KB (beside P1308) / 24 KB (beside P1304) of shared memory: P1304's two CTAs an SM run beside
//     it, P1308 one until the rotation's CTAs exit;
//   - the GEMM grid over all M rows (a programmatic dependent of the rotation): each CTA waits for its rows' counters
//     (exl3_tiled.cuh rdy_wait), then its kernel's code unchanged; the grid's last CTA waits for the rotation's
//     completion before it exits (rdy_done), so the call's completion implies all of it.
// Why: in the slab form each slab's GEMM starts only when the previous slab's whole grid has ended (a partial wave a
// slab, the first slab's rotation exposed) — at DeepSeek-V4.1's narrow outputs (wkv 512, wo_a 1024, the shared expert
// 1152, wq_a 1280: rotation bytes high against the GEMM's FLOPs) ~1/6 of its dense prompt linears' time (test_exl3d.py
// --dsv41-pf). P1304's kernel, not P1314's: in this form its two CTAs
// an SM beat P1314's one at every DSV41 shape (4096 rows: 1–5 %). Taken: x bf16, K 4 … 6, y fp32 / bf16 (exl3_tiled.cuh
// rdy_form), and M ≥ kMinRows or out ≥ kWideOut (takes: the narrow outputs' short GEMMs at few rows — x and xh in L2,
// where the slab form's rotation is fast — expose this form's rotation start); the others keep the slabs.
// Not P1315 (Ergo, retired 12-07): that one kept P1314's CTAs resident over the call (persistent GEMM) and lost in the
// engine beside other streams' work; here the GEMM grid is an ordinary one, only the light rotation grid is resident.
#pragma once

namespace PLUS_NS {
namespace {
namespace pfa {

using tiled::TArgs;

constexpr int PR = 16;                           // rows a piece (x: 16 × 256 B = 4 KB a stage)
constexpr int kMinRows = 1600, kWideOut = 1280;  // takes (DSV41 measured, test_exl3d.py --dsv41-pf)

// xh rows [0, M) (rot128's values) in pieces of 16 rows × 128 k, row-block-major (piece q: 64-row block q / (4·nblk),
// then its k block, then its quarter; piece q to CTA q mod G); rdy[rb] += 1 a finished piece (4·nblk a block). x bf16
// only. ≤ 64 registers (8 K of an SM). (A unit of 4 pieces a CTA with one fence a unit: its rotation alone 5–10 %
// faster, the calls beside the GEMM 3–10 % slower)
template <int NS>
__global__ void __launch_bounds__(128, 8) rot_kernel(const bf16* x, int ldx, const half* suh, half* xh, int in, int M,
                                                  int* rdy) {
  pdl_launch();  // the GEMM grid may launch now: its CTAs wait for their rows' counters
  __shared__ __align__(16) unsigned char buf[NS][PR * 256];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nblk = in >> 7;
  const int nq = ((M + 63) >> 6) * 4 * nblk, G = gridDim.x;
  auto issue = [&](int q, int st) {  // piece q's x rows → stage st (rows past M: the last row, not stored)
    if (q < nq) {
      const int rb = q / (4 * nblk), rest = q - rb * 4 * nblk, k0 = (rest >> 2) * 128, row0 = rb * 64 + (rest & 3) * PR;
#pragma unroll
      for (int j = 0; j < PR * 16 / 128; ++j) {
        const int idx = threadIdx.x + j * 128, r = idx >> 4, p = idx & 15;
        tiled::cp16(buf[st] + r * 256 + p * 16, x + size_t(min(row0 + r, M - 1)) * ldx + k0 + p * 8);
      }
    }
    tiled::cp_commit();  // (an empty group past the end keeps the count)
  };
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) issue(blockIdx.x + s * G, s);
  for (int i = 0;; ++i) {
    const int q = blockIdx.x + i * G;
    if (q >= nq) break;
    issue(q + (NS - 1) * G, (i + NS - 1) % NS);
    tiled::cp_wait<NS - 1>();
    __syncthreads();  // piece q's rows in stage i % NS
    const int rb = q / (4 * nblk), rest = q - rb * 4 * nblk, k0 = (rest >> 2) * 128 + 4 * lane;
    const int row0 = rb * 64 + (rest & 3) * PR + warp * (PR / 4);
    float s[4];
    load4(suh + k0, s);
    const unsigned char* b = buf[i % NS] + warp * (PR / 4) * 256 + lane * 8;
#pragma unroll
    for (int r = 0; r < PR / 4; ++r) {  // rot128 (fmt_exl3.cuh) on the staged values
      float v[4];
      load4(reinterpret_cast<const bf16*>(b + r * 256), v);
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], s[j]);
      fwht128(v, lane);
      const half2 p = __floats2half2_rn(__fmul_rn(v[0], kHad), __fmul_rn(v[1], kHad));
      const half2 h = __floats2half2_rn(__fmul_rn(v[2], kHad), __fmul_rn(v[3], kHad));
      if (row0 + r < M)
        *reinterpret_cast<uint2*>(xh + size_t(row0 + r) * in + k0) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&p), *reinterpret_cast<const uint32_t*>(&h));
    }
    __syncthreads();  // the stage is free; every row of the piece stored
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(rdy + rb, 1);
    }
  }
  tiled::cp_wait<0>();
}
// stages beside each GEMM (an SM's 102,400 B: P1304 2 × (36,864 + 1,024) + 6 × 4 KB + 1,024; P1308 2 × (40,960 +
// 1,024) + 4 × 4 KB + 1,024)
constexpr int kStages1304 = 6, kStages1308 = 4;

// the workspace beyond xh [M, in] fp16: the counters at the next 256-byte boundary
size_t ws_extra(int M) { return 256 + size_t(cdiv(M, 64)) * sizeof(int); }
int* counters(void* ws, const Exl3Lin& w, int M) {
  const size_t off = (size_t(M) * w.in * sizeof(half) + 255) & ~size_t(255);
  return reinterpret_cast<int*>(static_cast<char*>(ws) + off);
}

// the calls taken (besides the caller's: switch on, a workspace, prefill kind, form): enough rows or a wide output
bool takes(const Exl3Lin& w, int M) { return M >= kMinRows || w.out >= kWideOut; }

template <int NS>
void rotate(const Exl3Lin& w, const bf16* x, int M, int ldx, half* xh, int* rdy, cudaStream_t st) {
  CUDA_CHECK(cudaMemsetAsync(rdy, 0, size_t(cdiv(M, 64)) * sizeof(int), st));
  rot_kernel<NS><<<pf::sms(), 128, 0, st>>>(x, ldx, w.suh, xh, w.in, M, rdy);
  CUDA_CHECK(cudaGetLastError());
}

// p2: the shape is P1308's (its kernel and prefill rule), else P1304's kernel (P1304's / P1314's shapes: the dec chain)
template <int K, int OUT>
void run(const Exl3Lin& w, const bf16* x, int M, int ldx, void* y, int ldy, cudaStream_t st, void* ws, bool p2) {
  static_assert(tiled::rdy_form(K, OUT), "P1321: K 4 … 6, y fp32 / bf16");
  half* xh = static_cast<half*>(ws);
  int* rdy = counters(ws, w, M);
  const int S = exl3_split(w.in, w.out);
  TArgs a{xh, reinterpret_cast<const uint32_t*>(w.trellis), w.svh, y, M, w.in, w.out, w.in / 16 / S, 0, 0};
  a.ldy = ldy, a.rdy = rdy, a.need = 4 * (w.in / 128);
  strides(w, a.ks, a.bs);
  if (!p2) {
    pf::init();
    rotate<kStages1304>(w, x, M, ldx, xh, rdy, st);
    pf::gemm<K, OUT, true, true>(a, S, st);
  } else {
    pf2::init();
    rotate<kStages1308>(w, x, M, ldx, xh, rdy, st);
    a.Tg = w.in / 16;
    if (pf2::rows_cta(M, w.out) == 64) pf2::gemm<K, OUT, 64, true, true>(a, st);
    else pf2::gemm<K, OUT, 128, true, true>(a, st);
  }
}

}  // namespace pfa
}  // namespace
}  // namespace PLUS_NS
