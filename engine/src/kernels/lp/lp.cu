// lp.cu — kernels/lp/lp.h: the row reduction kernel and the host merge (no collective here: the pass is lp_pass.cu;
// the unit binding tests/bind/lp.cpp builds this file alone).
#include "kernels/lp/lp.h"

#include <algorithm>
#include <climits>
#include <cmath>

#include "core/log.h"

namespace PLUS_NS {

namespace {
constexpr int kT = 256;  // threads a row

// One block a row. Passes over the row's n logits, thread t the elements t, t + 256, …:
//   top passes  k = 0 … max(top, 1) − 1: the best element after pass k − 1's pick in the order (value descending,
//               index ascending) — pass 0 the maximum. A NaN logit is never picked.
//   sum pass    Σ expf(x − m) (each thread a double in index order; the thread sums added in thread order)
__global__ void __launch_bounds__(kT) k_lp(const float* lg, long ld, int n, const int* tgt, int id0, int top,
                                            LpRec* out, int ostride) {
  __shared__ float sv[kT];
  __shared__ int si[kT];
  __shared__ double sd[kT];
  const int r = blockIdx.x, t = threadIdx.x;
  const float* x = lg + size_t(r) * size_t(ld);
  LpRec* o = out + size_t(r) * size_t(ostride);
  const float ninf = -__builtin_huge_valf();
  const int K = top > 1 ? top : 1;
  float pv = 0.f, m = ninf;
  int pi = -1;
  for (int k = 0; k < K; k++) {
    float bv = ninf;
    int bi = INT_MAX;  // (none yet)
    for (int i = t; i < n; i += kT) {
      const float v = x[i];
      const bool el = k == 0 || v < pv || (v == pv && i > pi);
      if (el && (v > bv || (v == bv && i < bi))) bv = v, bi = i;
    }
    sv[t] = bv, si[t] = bi;
    __syncthreads();
    for (int w = kT / 2; w > 0; w >>= 1) {
      if (t < w) {
        const float a = sv[t + w];
        const int ai = si[t + w];
        if (a > sv[t] || (a == sv[t] && ai < si[t])) sv[t] = a, si[t] = ai;
      }
      __syncthreads();
    }
    pv = sv[0], pi = si[0];
    __syncthreads();  // (every thread has read the pick before the next pass writes sv / si)
    if (k == 0) m = pv;
    if (t == 0) o->v[k] = pv, o->id[k] = pi == INT_MAX ? -1 : id0 + pi;
  }
  double acc = 0.0;
  for (int i = t; i < n; i += kT) acc += double(expf(x[i] - m));
  sd[t] = acc;
  __syncthreads();
  if (t == 0) {
    double S = 0.0;
    for (int j = 0; j < kT; j++) S += sd[j];
    const int g = tgt ? tgt[r] - id0 : -1;
    o->m = m, o->s = S, o->tl = g >= 0 && g < n ? x[g] : __builtin_nanf("");
  }
}

}  // namespace

void lp_rows(const float* lg, long ld, int n, int rows, const int* tgt, int id0, int top, LpRec* out, int ostride,
             cudaStream_t s) {
  if (rows < 1) return;
  if (n < 1 || top < 0 || top > kLpTop || ostride < 1) qlog::fail("lp", "rows: %d columns, top %d, stride %d", n, top, ostride);
  k_lp<<<rows, kT, 0, s>>>(lg, ld, n, tgt, id0, top, out, ostride);
  CUDA_CHECK(cudaGetLastError());
}

void lp_tiles(const LpHead& head, int row0, int n, float* tile, int part, const int* tgt, int id0, int top, LpRec* out,
              int ostride, cudaStream_t s) {
  for (int r = 0; r < n; r += kLpTile) {
    const int t = std::min(kLpTile, n - r);
    head(row0 + r, t, tile, s);
    lp_rows(tile, part, part, t, tgt ? tgt + r : nullptr, id0, top, out + size_t(r) * ostride, ostride, s);
  }
}

LpOut lp_merge(const LpRec* rec, int n, int world, const std::vector<int>& tgt, int top) {
  if (int(tgt.size()) != n || world < 1 || top < 0 || top > kLpTop) qlog::fail("lp", "merge: %d rows, %zu targets, world %d, top %d", n, tgt.size(), world, top);
  const int K = std::max(top, 1);
  LpOut o;
  o.lp.assign(n, std::nan("")), o.rank.assign(n, 0);
  o.ids.assign(size_t(n) * top, -1), o.lps.assign(size_t(n) * top, 0.0);
  std::vector<int> at(world);
  for (int i = 0; i < n; i++) {
    const LpRec* q = rec + size_t(i) * world;
    double M = q[0].m;
    for (int r = 1; r < world; r++) M = std::max(M, double(q[r].m));
    double S = 0.0;
    float tl = std::nanf("");
    for (int r = 0; r < world; r++) {  // rank order: the same sum on every rank
      S += q[r].s * std::exp(double(q[r].m) - M);
      if (tl != tl && q[r].tl == q[r].tl) tl = q[r].tl;
    }
    const double lse = M + std::log(S);
    if (tgt[i] >= 0) o.lp[i] = double(tl) - lse;
    std::fill(at.begin(), at.end(), 0);
    for (int k = 0; k < K; k++) {  // the parts' lists merged: (value descending, id ascending)
      int b = -1;
      for (int r = 0; r < world; r++) {
        if (at[r] >= K || q[r].id[at[r]] < 0) continue;
        if (b < 0 || q[r].v[at[r]] > q[b].v[at[b]] ||
            (q[r].v[at[r]] == q[b].v[at[b]] && q[r].id[at[r]] < q[b].id[at[b]]))
          b = r;
      }
      if (b < 0) break;
      const int id = q[b].id[at[b]];
      const double v = q[b].v[at[b]];
      at[b]++;
      if (id == tgt[i]) o.rank[i] = k + 1;
      if (k < top) o.ids[size_t(i) * top + k] = id, o.lps[size_t(i) * top + k] = v - lse;
    }
  }
  return o;
}

}  // namespace PLUS_NS
