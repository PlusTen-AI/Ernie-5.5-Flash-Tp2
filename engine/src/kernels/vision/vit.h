// vit.h — vision-tower blocks shared by the engines (the ViT encoders of multimodal checkpoints), library code with the
// shapes as arguments. First member: the bidirectional per-sequence attention of GLM-5.3-Flash's tower (its
// kernels/vision k_attn, moved here unchanged in arithmetic; GLM-5.3-Flash calls this one now), also
// Inkling-2-Small's (16 heads × 64, TP2: 8 a rank).
//
//   attn   per sequence (one image / one video temporal group: rows [start, start + len) of the call), per head h:
//          o = softmax(q kᵀ / 8) v over the sequence's own rows, no mask — S fp32 (one m16n8k16 bf16 MMA chain over the
//          64 dims), the online softmax fp32 in exp2 (scale 1/8 · log2 e, ex2.approx), P rounded to bf16 for the PV MMA
//          and its fp32 sums for the denominator (FlashAttention-2's form), o = bf16(acc / l). Keys in 64-row tiles in
//          ascending order: a row's bits depend only on its sequence's rows (never on the other sequences of the call
//          or the tiling of the queries).
//
// Day-1 checklist (docs/ladder.md): Family: vision attention  Format: bf16  Regimes: prefill only (a tower runs between
// steps, one call a layer); one CTA per (64 query rows, head), 4 warps × 16 rows, K / V double-buffered by cp.async.
// No PDL / graph (an encode is a few hundred launches on one stream).
#pragma once
#include "core/common.h"

namespace PLUS_NS {
namespace vit {

constexpr int kHeadDim = 64;  // the attention's head dimension (q, k, v, o)
constexpr int kQTile = 64;    // query rows a tile (attn_tiles)

// A qkv row holds q of every head of the call, then k, then v (head h's 64 values at h · 64 from each part's column);
// an output row o holds head h at h · 64.  GLM (one GPU, 16 heads): {16, 3072, 1024, 2048, 1024};  Inkling-2-Small TP2
// (8 heads a rank): {8, 1536, 512, 1024, 512}.
struct AttnShape {
  int heads = 16;
  long ld_qkv = 3072;           // elements a qkv row
  long off_k = 1024, off_v = 2048;  // columns of head 0's k / v (q at 0)
  long ld_o = 1024;             // elements an output row
  // P901 vit_p32 (default off; the model turns it on): P carried as a bf16 pair (hi + the remainder) through two PV
  // MMAs — P to ~16 bits instead of bf16's 8, near PyTorch's math SDPA (fp32 P · fp32 V, the official towers' 3D
  // scaled_dot_product_attention); off: the form above, bit for bit
  bool p32 = false;
  // P902 vit_p16 (default off; wins over p32): P in fp16 (11 bits) and V converted bf16 → fp16 in registers (exact for
  // |v| < 65,520 above fp16's subnormal range), one PV MMA — P901's precision class at the base's MMA count
  bool p16 = false;
};

// Host: one tile a 64-query-row piece of each sequence: int4 {sequence start row, sequence rows, q0, 0} into tiles
// (4 ints × cap); returns the count (fails above cap). seq_rows: the call's sequences in row order.
int attn_tiles(const int* seq_rows, int nseq, int* tiles, int cap);
// qkv [rows][ld_qkv] bf16, o [rows][ld_o] bf16 (device), tiles: device copy of attn_tiles' ints.
void attn(const AttnShape& sh, const bf16* qkv, bf16* o, const int* tiles, int ntiles, cudaStream_t s);

}  // namespace vit
}  // namespace PLUS_NS
