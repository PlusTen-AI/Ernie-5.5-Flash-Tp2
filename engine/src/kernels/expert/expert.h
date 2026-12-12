// expert.h — the expert GEMM library's host-safe part (kernels/expert): one expert's gated-MLP matrices as a loader hands
// them to a format policy's pack (fmt_nvfp4.cuh / fmt_nvfp4_a4.cuh k_pack). A model's MoE header includes it.
//
// The library (header-only, compiled only into the engines that include it): the expert GEMM skeleton — a warp's chain
// over a 16-row pair tile's super-chunks, two in flight (chain.cuh) — × a format policy:
//   fmt_nvfp4.cuh     NVFP4 W4A16: exact bf16 dequant (e2m1 · e4m3 · 2^k in bf16) for mma.m16n8k16, the pair layout
//   fmt_nvfp4_a4.cuh  NVFP4 W4A4: mma kind::mxf4nvf4 on the same pair grid, activation quantization, compressed scales
//   fmt_mxfp4_a4.cuh  MXFP4 W4A4: mma kind::mxf4nvf4 scale_vec::2X ue8m0 on the pair grid (2176-B super-chunks), the
//                     e8m0 activation quantization (Quark "even", RNE)
//   fmt_mxfp4_a8.cuh  MXFP4 W4A8: the same stored bytes × e4m3 activations, mma kind::mxf8f6f4 m16n8k32 e2m1 × e4m3 with
//                     the row's e8m0 scale in the instruction (ERNIE's expert kernel form on the pair grid, the code half
//                     of a super-chunk ordered by k32 block); activations FP8 per 128 k with fp32 scales (a staged
//                     chain, = kernels/gemm kGemmMx4A8) or MXFP8 (the straight chain)
//   fmt_exl3.cuh      EXL3 (trellis, mul1 or mcg codebook, K 2 / 3 / 3.5 / 4): tile loads, exact fp16 decode into
//                     mma.m16n8k16 fragments, the 128-point Hadamard rotation of the activations and outputs, expert
//                     groups (Grp: KT k tiles × a tile pair as one 16-byte load a lane)
// The regime kernels around the chain (queues, routing, prefill tiles, combine) are the engine's.
#pragma once
#include <cstdint>

namespace PLUS_NS::expert {

// One expert's matrices (device pointers in the checkpoint's layout: e2m1 pairs, lower k in the low nibble; e4m3 scales
// one per 16 k), row strides in bytes: gate / up [I rows] × H/2 B, scales [I] × H/16; down [H rows] × I/2 B, scales
// [H] × I/16. g_* = weight_scale_2 (fp32). MXFP4 (fmt_mxfp4_a4): e8m0 scales one per 32 k ([I] × H/32, [H] × I/32),
// g_* unused.
struct ExpertSrc {
  const uint8_t *gate, *gate_s, *up, *up_s, *down, *down_s;
  int ld_gate, ld_gate_s, ld_up, ld_up_s, ld_down, ld_down_s;
  float g_gate, g_up, g_down;
};

}  // namespace PLUS_NS::expert
