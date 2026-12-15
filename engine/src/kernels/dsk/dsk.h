// dsk.h — kernels of the common DSpark drafter library (core/drafter.h: the frame). Model-free: every size is an
// argument (hidden, heads, block, vocabulary part); the head dimension is 128. The drafter's big linears run through
// kernels/linear (NVFP4 W4A16 copies, the decode kernel in ≤ 64-row passes: every M the same per-row bits); here only
// what a draft has of its own. Every kernel is deterministic and batch-invariant: a row's (a sequence's) result is the
// same chain of operations whatever the other rows are (one row a CTA, or fixed chunking by the sequence's own key
// count, partials merged in chunk order; no atomics).
// Rounding points follow vLLM's DFlash / DSpark Qwen3 draft (model_executor/models/qwen3_dflash.py, qwen3_dspark.py;
// layers/layernorm.py's rms_norm kernel: bf16(bf16(x · rsqrt(mean x² + eps)) · w); residual adds in bf16) — the draft's
// numerics are free (the accept rule keeps the output) and kept close to the maker's, so the drafts are its drafts.
// RoPE (neox, fp32 angle pos · θ^(−2i/128), one rounding) is fp32 where vLLM keeps a bf16 cos / sin cache.
//
// Cache rows (one draft layer, this rank's kvh kv heads): K[kvh][128] ‖ V[kvh][128], each part bf16 or e4m3 unit scale
// (satfinite RNE from the fp32 value, read back exactly — the target KV's convention): kf8 / vf8. A part e4m3 only when
// its values fit e4m3's ±448 (Ergo-dspark: K after k_norm ≤ ~13 → e4m3; V = context · v_projᵀ up to ~8e4 → bf16).
// Slot s, position p at base + s · stride + (ring ? p % ring : p) · row (ring 0: positional rows; a ring holds the window
// + the block + the verify rows: every stale row is rewritten before a draft reads it).
#pragma once
#include "core/common.h"

namespace PLUS_NS {
namespace dsk {

constexpr int kHeadDim = 128;
constexpr int kMaxLayers = 8;   // draft layers at most
constexpr int kMaxBlock = 16;   // block rows a sequence at most
constexpr int kMaxChunks = 128;  // attention chunks a sequence at most (keys a chunk ≥ kChunk)
constexpr int kChunk = 256;

// a drafting sequence (device): its slot and anchor position p (block rows at p … p + block − 1)
struct Seq {
  int slot, pos;
};
// a context row (a committed target row): its position, slot, and the last position this call writes for the slot (a
// ring layer skips rows ≤ last − ring: a later row of the same call takes their ring row)
struct CtxRow {
  int pos, slot, last;
};
struct Cache {  // one draft layer of this rank
  uint8_t* base;
  long long stride;
  int ring;
};
struct Caches {
  Cache l[kMaxLayers];
  int kvh;       // kv heads of this rank
  int kf8, vf8;  // K / V e4m3 (else bf16)
#ifdef __CUDACC__
  __device__ __forceinline__ int voff() const { return kvh * 128 * (kf8 ? 1 : 2); }  // V's byte offset in a row
  __device__ __forceinline__ uint8_t* row(int layer, int slot, long long pos) const {
    const Cache& c = l[layer];
    return c.base + slot * c.stride + (c.ring ? pos % c.ring : pos) * (long long)(kvh * 128 * ((kf8 ? 1 : 2) + (vf8 ? 1 : 2)));
  }
#endif
};
inline size_t cache_row_bytes(int kvh, bool kf8, bool vf8) { return size_t(kvh) * 128 * ((kf8 ? 1 : 2) + (vf8 ? 1 : 2)); }

// pdl (every launcher): the kernel's programmatic-dependent instance (kernels/misc/p380_pdl.cuh form: launch_dependents
// + griddepcontrol.wait at entry, then the base's code; same bits) — the caller's switch (core/drafter.h Switches::pdl)

// ---- norms (one CTA a row; n % 8 == 0) -------------------------------------------------------------------------------
// y[m] = bf16(bf16(x[m] · rsqrt(mean x[m]² + eps)) · w), rows M (x at x + m · ldx, y at y + m · ldy)
void rms_rows(const bf16* x, long long ldx, int M, int n, const bf16* w, float eps, bf16* y, long long ldy,
              cudaStream_t s, bool pdl = false);
// the block's first residual: row b · block = anchor[b] (bf16 [B][n]), rows b · block + 1 … = mask [n]; h = rms_w(res)
void embed_block(const bf16* anchor, const bf16* mask, int B, int block, int n, const bf16* w, float eps, bf16* res,
                 bf16* h, cudaStream_t s, bool pdl = false);
// res = bf16(res + x) (x null: unchanged), h = rms_w(res) — rows M
void add_norm(bf16* res, const bf16* x, const bf16* w, int M, int n, float eps, bf16* h, cudaStream_t s, bool pdl = false);

// ---- block attention -------------------------------------------------------------------------------------------------
// q [block · B][nqh · 128], k / v [block · B][kvh · 128] (row b · block + j at position seq[b].pos + j): q and k heads
// per-head RMSNorm (qn / kn [128]) then RoPE (inv [64] fp32 inverse frequencies); q back in place (bf16), k and v → the
// layer's cache rows
void qk_block(bf16* q, const bf16* k, const bf16* v, const Seq* seq, int B, int block, int nqh, const bf16* qn,
              const bf16* kn, float eps, const float* inv, Caches c, int layer, cudaStream_t s, bool pdl = false);
// attention of the block rows: q [block · B][ldq] (q head h at h · 128), the layer's cache rows of the sequence;
// grp = q heads a kv head (block · grp ≤ 64, a multiple of 16). Row j (position p + j) sees keys kp with
// lo ≤ kp ≤ hi: hi = causal ? p + j : p + block − 1; lo = window ? max(0, (causal ? p + j : p) − window + 1) : 0 (vLLM's
// sliding window: the row's own position and window − 1 before it). Scale 128^-0.5, fp32 softmax, o [block · B][nqh · 128]
// bf16. ws: attn_ws bytes; hmax: the call's largest p + block (host; the grid) — chunking depends only on a sequence's
// own key count
size_t attn_ws(int B, int kvh, int rows);
int attn_chunks(int hmax, int block, int window);
// row_window (non-causal with a window only; DFlash2 — z-lab's mask |kp − (p + j)| < window): row j's lo is
// max(0, p + j − window + 1), its own window bound, in place of the anchor's
void attn(const bf16* q, int ldq, const Seq* seq, int B, int block, int grp, Caches c, int layer, bool causal,
          int window, int hmax, void* ws, bf16* o, cudaStream_t s, bool pdl = false, bool row_window = false);
// out[m][i] = bf16(silu(gu[m][i]) · gu[m][n + i]) in fp32 (silu = x / (1 + expf(−x)), IEEE division), rows M
void silu_mul(const bf16* gu, int M, int n, bf16* out, cudaStream_t s, bool pdl = false);

// ---- context rows ----------------------------------------------------------------------------------------------------
// k / v [K][layers][kvh][128] bf16 (row r: every layer's k / v projections of this rank's kv heads), kn [layers][128]
// (each layer's k_norm): k = rope(rms_kn(k), pos), v as is → the layers' cache rows of meta[r]
void ctx_kv(const bf16* k, const bf16* v, const CtxRow* meta, int K, int layers, const bf16* kn, float eps,
            const float* inv, Caches c, cudaStream_t s, bool pdl = false);

// ---- Markov (vanilla) and the draft logits ---------------------------------------------------------------------------
// out[b] = table[idx[b]] (bf16 rows of n elements, n % 8 == 0), B rows (e.g. a replicated bf16 embedding's lookup)
void take_rows(const bf16* table, int n, const int* idx, int B, bf16* out, cudaStream_t s, bool pdl = false);
// rows of an NVFP4 table (codes [rows][n / 2], OCP order: element 2j the low nibble of byte j; scales e4m3
// [rows][n / 16]; global scale g): out[b] = bf16(e2m1 · e4m3 · g) of row idx[b] (n ≤ 1024); out2 (null: none) a copy
void nvfp4_rows(const uint8_t* codes, const uint8_t* sc, float g, int n, const int* idx, int B, bf16* out, bf16* out2,
                cudaStream_t s, bool pdl = false);
// this rank's vocabulary part [off, off + Vp): z = bf16(bf16(base) + bf16(bias)) for sequence b (base row
// base + (b · stride_b + row) · Vp, fp32 — the head's; bias [B][Vp] fp32 — the Markov bias; null: none); ids ≥ vreal:
// −inf. zh [B][Vp] bf16 (null: not kept); part [B][logit_blocks(Vp)] (value, id): each CTA's first maximum (NaN as −inf)
int logit_blocks(int Vp);
void logits(const float* base, int stride_b, int row, const float* bias, int B, int Vp, int off, int vreal, bf16* zh,
            float2* part, cudaStream_t s, bool pdl = false);
// a rank's parts → cand [B] (value, id as float bits)
void argmax(const float2* part, int nb, int B, float2* cand, cudaStream_t s, bool pdl = false);
// cand [B][world] → token = the first maximum (ties: the lower id); prev[b] = token, drafts[b · nd + i] = token,
// qp[b · nd + i] = 1
void pick(const float2* cand, int world, int B, int i, int nd, int* prev, int* drafts, float* qp, cudaStream_t s,
          bool pdl = false);
// full bf16 rows [B][V] → fp32 rows (ids ≥ vreal: −inf)
void qrows(const bf16* full, int B, int V, int vreal, float* out, cudaStream_t s, bool pdl = false);
// drawn drafts: prev[b] = tok[b], drafts[b · nd + i] = tok[b], qp[b · nd + i] = prob[b]; rows b with temp[b] > 0: their
// q row (rows [B][V]) copied to qs[(slot · nd + i) · V] (core/spec.h Spec::qs)
void put(const int* tok, const float* prob, int B, int i, int nd, int* prev, int* drafts, float* qp, const float* rows,
         int V, const Seq* seq, const float* temp, float* qs, cudaStream_t s, bool pdl = false);
// P809 (core/drafter.h Switches::greedy): qp[b · nd + i] = prob[b] — a greedy draft's q probability (kernels/sample
// greedy_conf_rows' value of the draft row at its argmax), B rows
void put_qp(const float* prob, int B, int i, int nd, float* qp, cudaStream_t s, bool pdl = false);
// confidence logits (DSpark confidence head with the Markov embedding): conf[b · nd + i] = bias + Σ_k w[k] · x_k,
// x = [H row (b · block + row0 + i) (hidden) ; mem[i][b] (r)] in fp32 (one warp a draft, fixed order)
void confidence(const bf16* H, int block, int row0, const bf16* mem, int B, int nd, int hidden, int r, const float* w,
                const float* bias, float* conf, cudaStream_t s, bool pdl = false);

}  // namespace dsk
}  // namespace PLUS_NS
