// dsa.h — ERNIE 5.5's MLA-DSA attention (6 layers; docs/model.md "DSA attention") on this rank's 32 heads.
//
// Per slot and layer, one row per position:
//   MLA cache  656 B: kv_c (after kv_a_layernorm) as e4m3 with one power-of-two fp32 scale per 128
//              (2^ceil(log2(max(amax/448, 1e-4)))), then k_pe (RoPE'd) as bf16 — [512 e4m3][4 fp32][64 bf16]
//   indexer K   68 B: LayerNorm(wk x) → NeoX RoPE on dims 0…63 → Hadamard128 → MXFP4 (e2m1 pairs, low nibble = even
//              dim, UE8M0 per 32 = 2^(floor(log2(amax rounded)) − 2)) — [64 B codes][4 UE8M0]
// Indexer logits of a query at p over candidates t ≤ p − 128: Σ_h relu(q_h · k_t) · w_h, with q in MXFP4 too, on
// tensor cores (e2m1 × e2m1, UE8M0 per 32, fp32 sums); the top 2048 (all if fewer) plus the window p−127 … p are
// the keys of the sparse MLA attention: per head q = [q_nope·W_UK (512) ‖ q_pe (64)], k = [kv_c ‖ k_pe], v = kv_c,
// scale 256^-0.5, the per-head sink. Keys are taken in position order, in fixed chunks of 256.
#pragma once
#include "core/common.h"
#include "kernels/attn/hca.h"  // RowMeta

namespace e55 {

// Position split (TP = 2, the engine's layout since 0.7.0; split = 0: every position, local row = position — the
// kernel tests): token t lives on rank (t >> 8) & 1 (256-token pages alternate) at local row ((t >> 9) << 8) | (t & 255)
// of its slot; a rank stores, scores and attends only its own rows. A rank's own positions below n are its local rows
// 0 … dsa_nloc(n, rank) − 1 in position order, so the kernels that read the cache (the indexer's select, the attention)
// run unchanged on local rows; the model merges the two ranks' candidates and attention partials (model.cc).
struct DsaCache {
  uint8_t* mla = nullptr;  // [slots][ctx][656]  (split: ctx = local rows a slot)
  uint8_t* idx = nullptr;  // [slots][ctx][68]
  int ctx = 0;
  int split = 0, rank = 0;
};
__host__ __device__ inline int dsa_owner(int t) { return (t >> 8) & 1; }
__host__ __device__ inline int dsa_loc(int t) { return ((t >> 9) << 8) | (t & 255); }
__host__ __device__ inline int dsa_pos(int u, int rank) { return ((u >> 8) << 9) | (rank << 8) | (u & 255); }
__host__ __device__ inline int dsa_nloc(int n, int rank) {  // rank's positions in [0, n)
  if (n <= 0) return 0;
  const int x = (n & 511) - 256 * rank;
  return (n >> 9) * 256 + (x < 0 ? 0 : x > 256 ? 256 : x);
}

// The split attention's partial output (dsa_attn with a DsaPart): this rank's keys only, no sink —
//   f32 (decode / verify / draft steps): per row of 32 heads [m 32][l 32][o 32 × 512] fp32: m = max of the row's chunk
//       maxima, l = Σ_c expf(m_c − m)·l_c, o = Σ_c expf(m_c − m)·o_c (chunk order; unnormalized) — the chunk merge's
//       terms without the sink, merged across the ranks by dsa_merge_lat;
//   o / lse (prefill chunks): o = bf16(that o / l) at o + row·ldo + head·512, lse = m + logf(l) at lse + row·ldl + head
//       (through W_UV, merged in V space by dsa_merge_v).
// A row with no own key is not written (the merges skip a rank whose count is 0).
struct DsaPart {
  float* f32 = nullptr;
  bf16* o = nullptr;
  float* lse = nullptr;
  long ldo = 0, ldl = 0;
};
constexpr int kDsaSlab = 2 * 32 + 32 * kKvLora;  // floats a row of the f32 partial
// one indexer candidate of the split selection: okey(logit) (order-preserving uint32 of the fp32 logit) and position
struct DsaCand {
  uint32_t key;
  int pos;
};

// kvl [M, ld] bf16: cols 0…511 kv_c after kv_a_layernorm (kvn, own buffer) and the raw k_pe at col off_pe of kvl
void dsa_mla_rows(const bf16* kvn, int ldn, const bf16* kpe, int ldpe, const RowMeta* meta, const float* inv8, int M,
                  DsaCache c, cudaStream_t s);
// q [M, 32, 256] (q_b_proj out, row stride ldq) → q576 [M, 32, 576]: cols 512… = RoPE'd q_pe (cols 0…511 written by
// dsa_bmm)
void dsa_q_pe(const bf16* q, const RowMeta* meta, const float* inv8, int M, bf16* q576, cudaStream_t s, int ldq = 8192);
// Y[m][h][n] = Σ_k X[m][h][k] · W[h][n][k] (bf16, fp32 sums): X row m head h at x + m·xm + h·xh, Y at y + m·ym + h·yh
void dsa_bmm(const bf16* x, long xm, long xh, const bf16* w, int H, int N, int K, int M, bf16* y, long ym, long yh,
             cudaStream_t s);
// P073 dsa_bmm_f8 (decode, M ≤ 16): dsa_bmm with W from kv_b_proj's own FP8 bytes — w8 [H][N][K] e4m3 (mode 0 W_UK:
// the transposed bytes [h][k_lat][i] = kv_b_proj[448h + i][k_lat]; mode 1 W_UV: rows 448h + 192 + n as stored) and
// its block scales sc (fp32 [rows / 128][4], this rank's rows). Same bits as dsa_bmm on the bf16 copy. false: not run
// (patch off, M > 16, other shape) — the caller runs dsa_bmm.
bool dsa_bmm_f8(const bf16* x, long xm, long xh, const uint8_t* w8, const float* sc, int mode, int H, int N, int K,
                int M, bf16* y, long ym, long yh, cudaStream_t s);
// indexer: kw [M, 192] bf16 = x · [wk ‖ weights_proj]ᵀ; qi [M, 64·128] bf16 = wq_b(q_c). Writes the K rows and the
// query's MXFP4 codes / scales (qf4 [M, 64·64] bytes, qs [M, 64·4]) and weights fp32 [M, 64]. q = false: the K rows
// and weights only (qi, qf4, qs not touched; may be null) — the same launch's K blocks. ldqi: qi's row stride. Split
// cache: K rows of this rank's positions only.
void dsa_idx_prep(const bf16* kw, const bf16* qi, const bf16* knw, const bf16* knb, const RowMeta* meta,
                  const float* inv8, int M, DsaCache c, uint8_t* qf4, uint8_t* qs, float* wts, cudaStream_t s,
                  bool q = true, int ldqi = 64 * 128);
// keys of each row → list [M, 2176] int32 (position order) + count [M]. Rows with more than 2048 candidates get the
// indexer's top 2048 (logits in ws, rows in passes that fit ws_bytes).
// P240 dsa_sel_rec (cand, gmeta given — the position split's select on the local rows, meta = its view (smeta), gmeta
// the rows' own): the prefill selects (P091 / P153) also write the selection records dsa_cand would (the same
// DsaCand bits) → returns 1: every row's records written (P091); 2: the selecting rows' (P153) — dsa_cand(…, small =
// true) for the others; 0: none (dsa_cand for all)
int dsa_select(const uint8_t* qf4, const uint8_t* qs, const float* wts, const RowMeta* meta, DsaCache c, int M,
               int max_pos, int* list, int* cnt, float* ws, size_t ws_bytes, cudaStream_t s, DsaCand* cand = nullptr,
               const RowMeta* gmeta = nullptr);
// P140 dsa_sel_split: the part of dsa_select's output that is a function of a row's position alone — list entries
// 2048 … count − 1 (the window p − 127 … p of a row with more than 2048 candidates; positions 2048 … p of one with
// fewer) and the count. With entries 0 … 2047 from the rank that selected the row: dsa_select's list and count.
void dsa_select_tail(const RowMeta* meta, int M, int* list, int* cnt, cudaStream_t s);
void dsa_select_cfg(int rpc, int kr);  // tests: P046's rows a CTA (1 / 8) and keys a split forced (0, 0: its rule)
// sparse MLA: q576 [M, 32, 576] → olat [M, 32, 512] bf16; with part (split cache): the partial of this rank's keys
// instead (DsaPart; sink unused, olat not written)
void dsa_attn(const bf16* q576, const int* list, const int* cnt, const RowMeta* meta, DsaCache c, const float* sink,
              int M, int max_keys, bf16* olat, float* ws, size_t ws_bytes, cudaStream_t s,
              const DsaPart* part = nullptr);
// o' = bf16(o + Σ_r V[h][r] z_r) · gate → y [M, 32·256] bf16 (o [M, 32, 256] at row stride ldo (0: 8192), z fp32
// [M, 16, 256], gate [M, 8192])
void dsa_vha_gate(const bf16* o, const float* z, const float* V, const bf16* gate, int M, bf16* y, cudaStream_t s,
                  long ldo = 0);
// P242 dsa_vha_q: dsa_vha_gate's y written as o_proj's FP8-block activation instead — q [M, 8192] e4m3 and qs [M, 64]
// UE8M0 (F8Act{q, qs, 8192}), act_quant's bytes (group 128) on the same bf16 values; no bf16 y. false: not run (patch
// off, M ≤ 16) — dsa_vha_gate + act_quant then.
bool dsa_vha_gate_q(const bf16* o, const float* z, const float* V, const bf16* gate, int M, uint8_t* q, uint8_t* qs,
                    cudaStream_t s, long ldo = 0);

// ---- the position split's merges (model.cc attn_dsa_a / attn_own) ------------------------------------------------
// The selection. Rows with more than kIdxTop candidates (p − 127 > 2048; the others need none): each rank's select runs
// on its own candidates (dsa_select over the local rows, smeta: the rows with pos = own candidates + 127) → its local
// top kIdxTop (all of them if fewer). dsa_cand: those candidates' logits (k_idx_logits' arithmetic, bit for bit) as
// DsaCand records → cand [M][2][kIdxTop] at [row][rank] (own part; the peer's arrives by the model's all-gather).
// small: only the rows with ≤ kIdxTop own candidates (after a select that wrote the others' records, P240)
void dsa_cand(const uint8_t* qf4, const uint8_t* qs, const float* wts, const RowMeta* meta, DsaCache c, int M,
              const int* list, DsaCand* cand, cudaStream_t s, bool small = false);
// dsa_sel_merge: per row the global selection — the top kIdxTop of both ranks' records by (logit, then the lower
// position), exactly dsa_select's set on the whole cache (each rank's records hold its share of that set), then the
// window p − 127 … p; or every position 0 … p (≤ kIdxTop candidates) — and this rank's share of it as local rows in
// position order → list [M, 2176] and cnt [M], with both ranks' counts → cnt2 [M][2] (rank order).
void dsa_sel_merge(const DsaCand* cand, const RowMeta* meta, int M, int rank, int* list, int* cnt, int* cnt2,
                   cudaStream_t s);
// dsa_merge_lat (decode / verify): this rank's 32 heads — the f32 partials of rank 0 and rank 1 (p0 / p1, kDsaSlab
// floats a row) merged as one more level of the chunk merge, in rank order, with the sink: m = max(sink, m_r), l =
// Σ_r expf(m_r − m)·l_r + expf(sink − m), o = Σ_r expf(m_r − m)·o_r / l → olat [M, 32, 512] bf16 (a rank with count
// 0 skipped; cnt2 [M][2])
void dsa_merge_lat(const float* p0, const float* p1, const int* cnt2, const float* sink, int M, bf16* olat,
                   cudaStream_t s);
// dsa_merge_v (prefill): the V-space merge — per row and head the two ranks' W_UV outputs v_r (bf16 [256]) with their
// lse_r: m = max(sink, lse_r), w_r = expf(lse_r − m), o = bf16((w_0·v_0 + w_1·v_1) / ((w_0 + w_1) + expf(sink − m)))
// (a rank with count 0 skipped). H heads a row (32: one rank's half, or 64), sink [H]; v_r rows at stride ldv_r,
// head h at h·256; lse_r at stride ldl_r; o at stride ldo (may be v0 or v1: elementwise in place)
void dsa_merge_v(const bf16* v0, long ldv0, const float* l0, long ldl0, const bf16* v1, long ldv1, const float* l1,
                 long ldl1, const int* cnt2, const float* sink, int H, int M, bf16* o, long ldo, cudaStream_t s);

}  // namespace e55
