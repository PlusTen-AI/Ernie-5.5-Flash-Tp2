// delta.h — gated delta-rule linear attention (Gated DeltaNet, Kimi Delta Attention): the per-sequence state, the
// verify record and the row inputs of the library's decode / verify / commit kernels (delta.cuh). Host-safe (model
// headers and .cc files include it); the kernels and the policy a model sets: delta.cuh.
#pragma once
#include "core/common.h"

namespace PLUS_NS {
namespace delta {

// One sequence, one layer: S [H][128 (v)][128 (k)] fp32 | conv [3][QKV] bf16 (the last 3 pre-conv q|k|v rows, oldest
// first; QKV = q | k of the HK k-heads, v of the H v-heads). Where they live is the model's (blobs, arrays).
struct State {
  float* S = nullptr;
  bf16* conv = nullptr;
};

// The rows of one sequence's last verify call, one layer (row t = the t-th row of the sequence in the call): e^g (per
// v-head, or per v-head × key channel), δ [H][128] (per v row), k̂ [HK][128] (l2-normalised, as used in the update),
// x [QKV] bf16 (the pre-conv row). The four pointers are row 0's fields; row t is the policy's per-row stride further
// (kRecEg, kRecDl, kRecK, kRecX) — the layout is the model's (field after field, or row after row).
struct Rec {
  float* eg = nullptr;
  float* dl = nullptr;
  float* k = nullptr;
  bf16* x = nullptr;
};

// Rows m < M of one call (sequence b = rows seq_start[b] … seq_start[b+1]−1, in order). Row strides in elements; every
// base and stride·2 bytes 16-B aligned for qkv, z and a per-channel g (cp.async 16 B), 4-B aligned for β and a
// per-head g (cp.async 4 B).
struct In {
  const bf16* qkv = nullptr;  long ld_qkv = 0;   // [M][≥ QKV] q | k | v before the conv
  const bf16* beta = nullptr; long ld_beta = 0;  // [M][≥ H] raw β logits (v-head h at column h)
  const bf16* g = nullptr;    long ld_g = 0;     // [M][…] raw gate input: per head (column h) or channel (h·128 + c)
  const bf16* z = nullptr;    long ld_z = 0;     // [M][≥ H·128] output gate (column h·128 + v row)
};

}  // namespace delta
}  // namespace PLUS_NS
