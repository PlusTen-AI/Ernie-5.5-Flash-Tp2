// dec.cuh — the chunk-fold skeleton of the latent-attention library (kernels/latent), decode / verify kind: GLM's
// mla_attn kDec (k_dec + k_dec_fold) and HY4's P2026 attn_mrow (k_mrow + k_mrow_fold; at G = 1 P2021's CTA) are this
// kernel with their policies. Both engines' bits, unchanged:
//
//   the row's list entries [0, width) cut into chunks of kChunk = 128 by index; a chunk's valid entries (code ≥ 0) in
//   list order, in tiles of kKT = 32 keys, an online softmax per (head, tile) from a fresh state at the chunk start:
//     s  = (Σ_{dims 0 … kQk/2 − 1} + Σ_{dims kQk/2 …}) · kScale     two m16n8k16 chains of kQk/32 k16 steps from +0
//     mn = max(m, max_tile s);  p = ex(s − mn);  f = ex(m − mn)       ex = Pol::Exp (expf | ex2.approx)
//     l  = l·f + Σ_tile p   (8 lanes a head: ((p_j + p_j+16) + (p_j+8 + p_j+24)), then xor 4, 2, 1 — a 32-lane
//                           butterfly's adds);  m = mn
//     o  = o·f + bf16(p)·V  (the tile's two k16 MMAs in key order; XP: + (p − bf16(p))·V after each)
//   the chunk partials (m, l, o) folded left in chunk order from the empty state, empty chunks skipped (math.cuh fold),
//   then the model's output (Pol::dec_head / dec_out2 at G = 1, Pol::fold_out in the fold kernel).
// Schedule (no effect on the bits): a CTA per (row, 32-head pair, piece) — two 16-head groups of 4 warps taking turns
// on the tensor cores (G0 QK, G1 QK, G0 P·V, G1 P·V; named barriers 1 | 2, the group's own 3 | 4), tile loads by group
// 1 (cp.async → mbarrier, two buffers), FP8 rows (Pol::kFp8) expanded in place to their exact bf16 values by group 0
// (the next tile during group 1's P·V). A row is cut into G pieces of consecutive chunks (cut by its key count): piece
// 0 folds as it goes, the others store their chunk partials, k_dec_fold (a programmatic dependent, a CTA per (row,
// head)) continues the left fold in chunk order. G = 1: the whole row in one CTA, its output written there.
//
// The policy (template argument Pol, the model's; all functions static __device__ __forceinline__):
//   Params, Row, Exp                      kernel arguments (by value), what a row's code reads once, latent::ExpE | Exp2
//   kQk, kChunk, kMaxList, kKeyPad        score dims (V = dims 0 … 511), list entries a chunk, the longest list row,
//                                         the most valid entries a row (the compacted key array)
//   kFp8, kRowBytes                       key rows FP8 in memory (expanded in place: Pol::expand) and their bytes
//   kScale                                the score scale (natural: 1/√d; base 2: log2 e/√d)
//   Row row(P, r) · int pairs(P) · int chunks(P) · int rows(P)
//   int width(P, rw)                      list entries of the row (chunks = cdiv(width, kChunk) ≤ chunks(P))
//   int code(P, rw, r, i)                 entry i < width → the key's code, −1: none
//   const void* key(P, rw, code)          the key row in memory (bf16 [kQk] or kFp8 [kRowBytes])
//   const void* dummy(P)                  any readable address (a zero-filled cp.async's source; not read)
//   const bf16* q(P, r, head)             row r's q of head `head` of the call (32·pair + 16·group + h), kQk dims
//   void expand(bf16* row, int lane)      kFp8: a warp expands one smem row slot in place (bytes kRS·2 − kRowBytes …)
//   void dec_head(P, r, hs, h, m, l, float& a, float& b, int& c)    G = 1, lane 0 of head h of 16-head set hs: the
//                                         row's folded m, l → the per-head scalars dec_out2 takes (and any m / l / lse
//                                         output)
//   void dec_out2(P, r, hs, h, d, v0, v1, a, b, c)                   G = 1: dims d, d + 1 of the folded o
//   void fold_out(P, r, hs, h, d, float4 v, m, l, bool first)         the fold kernel: dims d … d + 3 (first: tid 0)
//
// Two key kinds (optional; DeepSeek-V4.1: window rows Fp8x32 and compressed rows Fp4x16 in one row's list,
// kernels/latent/keyfmt.cuh) — a kFp8 policy that also has
//   kRowBytes2                            the second kind's row bytes (kRowBytes: the first kind's)
//   int kind(int code)                    0 | 1: the kind of the key with this code
//   void expand2(bf16* row, int lane)     the second kind's expansion (expand: the first kind's)
// A key row lands at the slot offset of the longer kind (kRS·2 − max(kRowBytes, kRowBytes2)) with its own bytes only;
// the tile's padding rows (past the valid keys) are zero-filled at the first kind's length and expanded as the first
// kind. Policies without kRowBytes2 compile to the kernels as they were (every branch below is `if constexpr`).
#pragma once
#include <type_traits>

#include "kernels/latent/math.cuh"

namespace PLUS_NS {
namespace latent {

// the two-kind policy members (dec.cuh head comment); absent: one kind
template <class Pol, class = void>
struct Kinds2 : std::false_type {};
template <class Pol>
struct Kinds2<Pol, std::void_t<decltype(Pol::kRowBytes2)>> : std::true_type {};
template <class Pol>
__host__ __device__ constexpr int row_bytes_max() {
  if constexpr (Kinds2<Pol>::value) return Pol::kRowBytes > Pol::kRowBytes2 ? Pol::kRowBytes : Pol::kRowBytes2;
  else return Pol::kRowBytes;
}
template <class Pol>
__device__ __forceinline__ int row_bytes_of(int code) {  // a two-kind policy's key row bytes (code < 0: padding)
  return code >= 0 && Pol::kind(code) ? Pol::kRowBytes2 : Pol::kRowBytes;
}

namespace dec {
constexpr int kKT = 32;                // keys a tile
constexpr int kV = 512;                // P·V dims (4 warps × 128)
constexpr int kSlab = 16 * kV + 32;    // a 16-head group's partial: o [16][512], m [16], l [16]
constexpr int kSlot = 2 * kSlab + 4;   // a (row, pair, chunk) workspace slot: both groups + a header word

template <class Pol>
constexpr int max_chunks() { return (Pol::kMaxList + Pol::kChunk - 1) / Pol::kChunk; }
template <class Pol>
constexpr int row_stride() { return Pol::kQk + 8; }  // smem key row (bf16): conflict-free ldmatrix

template <bool XP>
struct PLo {  // exact_p: p − bf16(p)
  bf16 pl[2][16][kKT + 8];
};
template <>
struct PLo<false> {};

template <class Pol, bool XP>
struct Smem : PLo<XP> {
  bf16 k[2][kKT][row_stride<Pol>()];
  float s[2][2][16][kKT + 1];  // [group][k-half][head][key]
  bf16 p[2][16][kKT + 8];
  float f[2][16], fa[2][16], fb[2][16];
  int fm[2][16];
  int key[Pol::kKeyPad];  // the row's compacted key codes
  int cs[max_chunks<Pol>() + 2];
  int wcnt[8];
  uint64_t full[2];
};

// workspace bytes for rows · pairs (row, pair) units of a call with `chunks` chunks a row
inline size_t ws_bytes(int units, int chunks) { return (size_t)units * (chunks + 1) * kSlot * sizeof(float); }
}  // namespace dec

// grid (row, 32-head pair, piece) row-major, 256 threads. ws: the pieces' slots (G > 1; dec::ws_bytes).
template <class Pol, bool XP>
__global__ void __launch_bounds__(256, 1) k_dec(typename Pol::Params P, int G, float* ws) {
  using namespace dec;
  using E = typename Pol::Exp;
  constexpr int QH = Pol::kQk / 2, KS = QH / 16, kRS = row_stride<Pol>();
  extern __shared__ __align__(16) uint8_t smraw[];
  Smem<Pol, XP>& S = *reinterpret_cast<Smem<Pol, XP>*>(smraw);
  pdl_launch();  // the fold kernel may become resident; it waits for this grid's completion
  pdl_wait();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 2, wg = warp & 3, gt = tid & 127;
  const int npr = Pol::pairs(P), pc = blockIdx.x % G, rp = blockIdx.x / G, pr = rp % npr, r = rp / npr;
  const int nch = Pol::chunks(P);
  const typename Pol::Row rw = Pol::row(P, r);
  const int hb = 32 * pr + 16 * grp, hs = 2 * pr + grp;  // the group's first head, its 16-head set
  float* const wrow = ws + (size_t)rp * (nch + 1) * kSlot;

  const int nt = wg >> 1, kh = wg & 1;  // QK: heads 8nt … of the group, dims QH·kh …
  uint32_t qb[KS][2];
  {
    const bf16* qr = Pol::q(P, r, hb + 8 * nt + g) + QH * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < KS; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }

  {  // compaction of the list in order (every round's entries requested at once); cs[c] = valid entries before chunk c
    const int e1 = Pol::width(P, rw);
    constexpr int kR = (Pol::kMaxList + 255) / 256;
    int codes[kR];
#pragma unroll
    for (int k = 0; k < kR; k++) codes[k] = k * 256 + tid < e1 ? Pol::code(P, rw, r, k * 256 + tid) : -1;
    int base = 0;
#pragma unroll
    for (int k = 0; k < kR; k++) {
      const int bb = k * 256;
      if (bb >= e1) break;
      const int i = bb + tid;
      const int code = codes[k];
      const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (code >= 0) S.key[pre] = code;
      if (i < e1 && i % Pol::kChunk == 0) S.cs[i / Pol::kChunk] = pre;
      __syncthreads();
      base += tot;
    }
    if (tid == 0) {
      for (int c = (e1 + Pol::kChunk - 1) / Pol::kChunk; c < nch; c++) S.cs[c] = base;  // chunks past the list
      S.cs[nch] = base;
      mb_init(&S.full[0], 128), mb_init(&S.full[1], 128);
      mb_fence_init();
    }
    __syncthreads();
  }
  // the piece: chunks [cb, ce) — piece j starts at the first chunk whose keys start at ≥ ⌈j · total / G⌉; the last
  // piece ends at nch (so every chunk, empty ones too, is in exactly one piece)
  const int total = S.cs[nch];
  auto start = [&](int j) {
    if (j == 0) return 0;
    if (j >= G) return nch;
    const int k = (j * total + G - 1) / G;
    int c = 0;
    while (c < nch && S.cs[c] < k) c++;
    return c;
  };
  const int cb = start(pc), ce = start(pc + 1);
  if (pc > 0 && tid < 32)  // the piece's empty chunks: m = −inf (the fold skips them)
    for (int c = cb; c < ce; c++)
      if (S.cs[c] == S.cs[c + 1]) wrow[(size_t)(1 + c) * kSlot + (tid >> 4) * kSlab + 16 * kV + (tid & 15)] = -INFINITY;

  int cc = cb;
  while (cc < ce && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < ce ? S.cs[cc] : 0;
  auto issue = [&](int o, int n, int buf) {  // group 1: the tile's 32 rows (rows ≥ n zero-filled)
    if constexpr (Pol::kFp8 && Kinds2<Pol>::value) {  // two kinds: each row's own bytes at the longer kind's offset
      constexpr int RB = row_bytes_max<Pol>(), OFF = kRS * 2 - RB, NP = RB / 16;
      static_assert(Pol::kRowBytes % 16 == 0 && Pol::kRowBytes2 % 16 == 0, "key rows in 16-byte pieces");
      for (int i = gt; i < kKT * NP; i += 128) {
        const int kk = i / NP, p = i - kk * NP;
        const int code = kk < n ? S.key[o + kk] : -1;
        if (16 * p >= (code < 0 ? Pol::kRowBytes : row_bytes_of<Pol>(code))) continue;  // past this row's bytes
        const uint8_t* src = code >= 0 ? static_cast<const uint8_t*>(Pol::key(P, rw, code)) + 16 * p
                                       : static_cast<const uint8_t*>(Pol::dummy(P));
        cp_async16(reinterpret_cast<uint8_t*>(&S.k[buf][kk][0]) + OFF + 16 * p, src, code >= 0);
      }
    } else if constexpr (Pol::kFp8) {  // the row's bytes into the slot's upper part, 16 B a piece
      constexpr int RB = Pol::kRowBytes, OFF = kRS * 2 - RB;
      for (int i = gt; i < kKT * (RB / 16); i += 128) {
        const int kk = i / (RB / 16), p = i - kk * (RB / 16);
        const bool ok = kk < n;
        const uint8_t* src = ok ? static_cast<const uint8_t*>(Pol::key(P, rw, S.key[o + kk])) + 16 * p
                                : static_cast<const uint8_t*>(Pol::dummy(P));
        cp_async16(reinterpret_cast<uint8_t*>(&S.k[buf][kk][0]) + OFF + 16 * p, src, ok);
      }
    } else {
      const int p0 = (gt & 7) * 8;
#pragma unroll
      for (int hh = 0; hh < 2; hh++) {
        const int kk = (gt >> 3) + 16 * hh;
        const bool ok = kk < n;
        const bf16* src = ok ? static_cast<const bf16*>(Pol::key(P, rw, S.key[o + kk])) + p0
                             : static_cast<const bf16*>(Pol::dummy(P));
        bf16* dst = &S.k[buf][kk][p0];
#pragma unroll
        for (int j = 0; j < Pol::kQk / 64; j++) cp_async16(dst + 64 * j, ok ? src + 64 * j : src, ok);
      }
    }
    cp_arrive(&S.full[buf]);
  };
  // FP8, group 0: wait for the tile (list entries o …, n valid), expand its 32 rows (zero rows → 0)
  auto expand = [&](int buf, int use, int o, int n) {
    if constexpr (Pol::kFp8) {
      mb_wait(&S.full[buf], use & 1);
      for (int kk = wg; kk < kKT; kk += 4) {
        if constexpr (Kinds2<Pol>::value) {  // the row's kind (warp-uniform)
          if (kk < n && Pol::kind(S.key[o + kk])) Pol::expand2(&S.k[buf][kk][0], lane);
          else Pol::expand(&S.k[buf][kk][0], lane);
        } else {
          (void)o, (void)n;
          Pol::expand(&S.k[buf][kk][0], lane);
        }
      }
      __threadfence_block();
      bar_sync(3, 128);
    }
  };
  if (cc < ce && grp == 1) issue(off, min(kKT, S.cs[cc + 1] - off), 0);
  if constexpr (Pol::kFp8)
    if (cc < ce && grp == 0) expand(0, 0, off, min(kKT, S.cs[cc + 1] - off));

  float o[16][4], ac[16][4];  // P·V: dims 128·wg + 8j + 2t (+1), heads g | g + 8 of the group
#pragma unroll
  for (int j = 0; j < 16; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.f, ac[j][e] = 0.f;
  const int sh = wg + 4 * (lane >> 3), sl = lane & 7;  // softmax: head sh, keys sl + 8i
  float m = -INFINITY, l = 0.f, am = -INFINITY, al = 0.f;
  const int bt = 1 + grp, bo = 2 - grp, bg = 3 + grp;  // my turn, the other group's turn, my group
  if (cc < ce && grp == 1) bar_arrive(1, 256);        // G0 starts

  for (int ti = 0; cc < ce; ti++) {
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < ce && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < ce ? S.cs[ncc] : 0;
    }
    if (grp == 1 && ncc < ce) {
      if (ti > 0) bar_sync(bg, 128);  // the group's P·V of tile ti − 1 done (G0's came before it)
      issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
    }
    bar_sync(bt, 256);  // my turn (QK)
    if constexpr (!Pol::kFp8) mb_wait(&S.full[buf], (ti >> 1) & 1);  // (FP8: group 0 expanded it, ordered by the turns)
    {  // Sᵀ partials (dims QH·kh …) of keys 0…31 (two m16 tiles) × heads 8nt …
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      if (n > 16) {
#pragma unroll
        for (int kk = 0; kk < KS; kk++)
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &S.k[buf][16 * mt + (lane & 15)][QH * kh + 16 * kk + (lane >> 4) * 8]);
            mma_bf16(acc[mt], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
          }
      } else {  // keys 16…31 are padding: their scores are never read
#pragma unroll
        for (int kk = 0; kk < KS; kk++) {
          uint32_t a0, a1, a2, a3;
          ldsm_x4(a0, a1, a2, a3, &S.k[buf][(lane & 15)][QH * kh + 16 * kk + (lane >> 4) * 8]);
          mma_bf16(acc[0], a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
        }
      }
      const int hh = 8 * nt + 2 * t;
#pragma unroll
      for (int mt = 0; mt < 2; mt++) {
        const int key = 16 * mt + g;
        S.s[grp][kh][hh][key] = acc[mt][0], S.s[grp][kh][hh + 1][key] = acc[mt][1];
        S.s[grp][kh][hh][key + 8] = acc[mt][2], S.s[grp][kh][hh + 1][key + 8] = acc[mt][3];
      }
    }
    bar_arrive(bo, 256);
    bar_sync(bg, 128);
    {  // online softmax of head sh over the tile (8 lanes a head)
      float sc[4], p[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int j = sl + 8 * i;
        sc[i] = j < n ? __fmul_rn(__fadd_rn(S.s[grp][0][sh][j], S.s[grp][1][sh][j]), Pol::kScale) : -INFINITY;
      }
      float mx = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
      const float mn = fmaxf(m, mx);
#pragma unroll
      for (int i = 0; i < 4; i++) p[i] = E::ex(__fsub_rn(sc[i], mn));
      const float fac = E::ex(__fsub_rn(m, mn));
      float sum = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));
#pragma unroll
      for (int x = 4; x > 0; x >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, x));
      l = __fadd_rn(__fmul_rn(l, fac), sum);
      m = mn;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        S.p[grp][sh][sl + 8 * i] = __float2bfloat16_rn(p[i]);
        if constexpr (XP) S.pl[grp][sh][sl + 8 * i] = __float2bfloat16_rn(__fsub_rn(p[i], rbf(p[i])));
      }
      if (sl == 0) S.f[grp][sh] = fac;
      if (lastt) {
        if (pc == 0) {
          const Fold fd = fold_ml<E>(am, al, m, l);
          if (sl == 0) S.fa[grp][sh] = fd.fa, S.fb[grp][sh] = fd.fb, S.fm[grp][sh] = fd.mode;
        } else if (sl == 0) {  // the chunk's partial m, l
          float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
          w[16 * kV + sh] = m, w[16 * kV + 16 + sh] = l;
        }
        m = -INFINITY, l = 0.f;
      }
    }
    bar_sync(bt, 256);  // my turn again (and the group's P complete)
    {  // o = o·f + P·V: warp → dims 128·wg …, the group's 16 heads
      const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
      for (int j = 0; j < 16; j++)
        o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
        o[j][3] = __fmul_rn(o[j][3], f1);
      uint32_t pa[2][4], pq[2][4];
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++) {
        ldsm_x4(pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], &S.p[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
        if constexpr (XP)
          ldsm_x4(pq[ks][0], pq[ks][1], pq[ks][2], pq[ks][3], &S.pl[grp][lane & 15][16 * ks + (lane >> 4) * 8]);
      }
#pragma unroll
      for (int jh = 0; jh < 2; jh++)
#pragma unroll
        for (int ks = 0; ks < kKT / 16; ks++)
#pragma unroll
          for (int j = 8 * jh; j < 8 * jh + 8; j++) {
            uint32_t b0, b1;
            ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][128 * wg + 8 * j]);
            mma_bf16(o[j], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
            if constexpr (XP) mma_bf16(o[j], pq[ks][0], pq[ks][1], pq[ks][2], pq[ks][3], b0, b1);
          }
    }
    if (!(grp == 1 && ncc >= ce)) bar_arrive(bo, 256);
    if (lastt) {
      if (pc == 0) {  // fold_o per head (mode 1 for the first chunk, else 0)
        const Fold f0 = {S.fa[grp][g], S.fb[grp][g], S.fm[grp][g]};
        const Fold f1 = {S.fa[grp][g + 8], S.fb[grp][g + 8], S.fm[grp][g + 8]};
#pragma unroll
        for (int j = 0; j < 16; j++) {
          ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
          ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
        }
      } else {  // the chunk's partial o
        float* w = wrow + (size_t)(1 + cc) * kSlot + grp * kSlab;
#pragma unroll
        for (int j = 0; j < 16; j++) {
          const int d = 128 * wg + 8 * j + 2 * t;
          __stcg(reinterpret_cast<float2*>(w + g * kV + d), make_float2(o[j][0], o[j][1]));
          __stcg(reinterpret_cast<float2*>(w + (g + 8) * kV + d), make_float2(o[j][2], o[j][3]));
        }
      }
#pragma unroll
      for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    }
    // FP8: group 0 expands the next tile while group 1 runs this tile's P·V (other buffer)
    if constexpr (Pol::kFp8)
      if (grp == 0 && ncc < ce) expand(buf ^ 1, (ti + 1) >> 1, noff, min(kKT, S.cs[ncc + 1] - noff));
    cc = ncc, off = noff;
  }
  if (pc > 0) return;
  if (G == 1) {  // the whole row: the model's output
    bar_sync(bg, 128);  // the group's last fold factors read
    if (sl == 0) Pol::dec_head(P, r, hs, sh, am, al, S.fa[grp][sh], S.fb[grp][sh], S.fm[grp][sh]);
    bar_sync(bg, 128);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const int d = 128 * wg + 8 * j + 2 * t;
#pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const int h = g + 8 * hf;
        Pol::dec_out2(P, r, hs, h, d, ac[j][2 * hf], ac[j][2 * hf + 1], S.fa[grp][h], S.fb[grp][h], S.fm[grp][h]);
      }
    }
    return;
  }
  // piece 0: its state (the fold's prefix over chunks 0 … ce − 1) and ce
  float* w = wrow + grp * kSlab;
  if (sl == 0) w[16 * kV + sh] = am, w[16 * kV + 16 + sh] = al;
  if (tid == 0) reinterpret_cast<int*>(wrow)[2 * kSlab] = ce;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = 128 * wg + 8 * j + 2 * t;
    __stcg(reinterpret_cast<float2*>(w + g * kV + d), make_float2(ac[j][0], ac[j][1]));
    __stcg(reinterpret_cast<float2*>(w + (g + 8) * kV + d), make_float2(ac[j][2], ac[j][3]));
  }
}

// the fold's rest of one (row, head): grid (row · pair) · 32, 128 threads × 4 dims — from piece 0's state, fold_ml over
// the stored chunks in order, fold_o of each dim in the same order, then the model's output. A programmatic dependent
// of k_dec (launched with the attribute by the model).
template <class Pol>
__global__ void __launch_bounds__(128) k_dec_fold(typename Pol::Params P, float* ws) {
  using namespace dec;
  using E = typename Pol::Exp;
  constexpr int kMaxCh = max_chunks<Pol>();
  pdl_launch();
  pdl_wait();
  const int tid = threadIdx.x, h32 = blockIdx.x % 32, rp = blockIdx.x / 32, grp = h32 >> 4, h = h32 & 15;
  const int npr = Pol::pairs(P), pr = rp % npr, r = rp / npr, nch = Pol::chunks(P);
  const float* wrow = ws + (size_t)rp * (nch + 1) * kSlot;
  const int ce = __ldcg(reinterpret_cast<const int*>(wrow) + 2 * kSlab);
  const float* w0 = wrow + grp * kSlab;
  float fm_ = __ldcg(w0 + 16 * kV + h), fl_ = __ldcg(w0 + 16 * kV + 16 + h);
  float4 v = __ldcg(reinterpret_cast<const float4*>(w0 + h * kV + 4 * tid));
  float mm[kMaxCh], ll[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch) {
      const float* wc = wrow + (size_t)(1 + c) * kSlot + grp * kSlab;
      mm[c] = __ldcg(wc + 16 * kV + h);
      ll[c] = __ldcg(wc + 16 * kV + 16 + h);
    }
  Fold fd[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch) fd[c] = fold_ml<E>(fm_, fl_, mm[c], ll[c]);
  float4 x[kMaxCh];
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch && fd[c].mode != 2)
      x[c] = __ldcg(reinterpret_cast<const float4*>(wrow + (size_t)(1 + c) * kSlot + grp * kSlab + h * kV + 4 * tid));
#pragma unroll
  for (int c = 0; c < kMaxCh; c++)
    if (c >= ce && c < nch && fd[c].mode != 2) {
      v.x = fold_o(v.x, x[c].x, fd[c]), v.y = fold_o(v.y, x[c].y, fd[c]);
      v.z = fold_o(v.z, x[c].z, fd[c]), v.w = fold_o(v.w, x[c].w, fd[c]);
    }
  Pol::fold_out(P, r, 2 * pr + grp, h, 4 * tid, v, fm_, fl_, tid == 0);
}

}  // namespace latent
}  // namespace PLUS_NS
