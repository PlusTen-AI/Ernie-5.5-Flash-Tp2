// p811_gumbel.cuh — P811 spec_gumbel's draws (sample.h "Gumbel draws", the rule: gumbel.cuh). Included by sample.cu
// inside its anonymous namespace (philox-free: the noise is gumbel.cuh's; okey / zkey / temp_scale are sample.cu's).
//
// k_gpart: grid (C, R), 256 threads — CTA c of row r scores the float4 run [c·n4/C, (c+1)·n4/C) of the row (n4 = Vp / 4)
// and writes its GumbelRec to ws[r·C + c]: the best kept score (sampled rows: T > 0; kept = Z_v ≥ the row's cut when
// a cut is given) and the argmax in sample_rows' order, ids off + local index. k_gcomb: one thread a row — the C recs
// of row r folded (the same total orders: the result does not depend on C, on the order or on the CTA runs) → a rec
// (a part's) or the token (the draw rule). Every row's result depends only on its own logits, T, cut, seed and ctr.
namespace p811 {

constexpr int kT = 256;
constexpr int kPer4 = 4096;  // float4 a CTA at least when choosing C (16,384 logits)
constexpr int kMaxC = 16;

inline int parts_of(int V) { return std::max(1, std::min(kMaxC, cdiv(V / 4, kPer4))); }

__device__ __forceinline__ void fold(GumbelRec& a, const GumbelRec& b) {
  if (b.gid >= 0 && (a.gid < 0 || gumbel::above(b.gs, b.gid, a.gs, a.gid))) a.gs = b.gs, a.gid = b.gid;
  if (b.aid >= 0 && (a.aid < 0 || gumbel::above(b.ax, b.aid, a.ax, a.aid))) a.ax = b.ax, a.aid = b.aid;
}

__device__ __forceinline__ GumbelRec shfl(const GumbelRec& r, int o) {
  GumbelRec x;
  x.gs = __shfl_xor_sync(0xffffffffu, r.gs, o), x.gid = __shfl_xor_sync(0xffffffffu, r.gid, o);
  x.ax = __shfl_xor_sync(0xffffffffu, r.ax, o), x.aid = __shfl_xor_sync(0xffffffffu, r.aid, o);
  return x;
}

// x: row r at x + r·ldx, Vp logits (ids off …); temp / seed / ctr [R]; cut [R][2] (nullable: every token kept)
__global__ void __launch_bounds__(kT) k_gpart(const float* x, long ldx, int Vp, int off, const float* temp,
                                              const u64* seed, const u64* ctr, const u64* cut, GumbelRec* ws, int C) {
  const int r = blockIdx.y, c = blockIdx.x;
  const float t = temp[r];
  const bool smp = t > 0.f;
  const float sc = smp ? temp_scale(t) : 0.f;
  const u64 sd = seed[r], ct = ctr[r], zc = cut ? cut[2 * r] : 0ull;
  const int n4 = Vp / 4, a4 = int(long(n4) * c / C), b4 = int(long(n4) * (c + 1) / C);
  const float4* row = reinterpret_cast<const float4*>(x + long(r) * ldx);
  GumbelRec best{-INFINITY, -1, -INFINITY, -1};
  for (int i = a4 + int(threadIdx.x); i < b4; i += kT) {
    const float4 v4 = row[i];
    const float v[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const int id = off + 4 * i + k;
      if (best.aid < 0 || gumbel::above(v[k], id, best.ax, best.aid)) best.ax = v[k], best.aid = id;
      if (smp && (!cut || zkey(v[k], id) >= zc)) {
        const float s = gumbel::score(v[k], sc, gumbel::noise(sd, ct, id));
        if (best.gid < 0 || gumbel::above(s, id, best.gs, best.gid)) best.gs = s, best.gid = id;
      }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) fold(best, shfl(best, o));
  __shared__ GumbelRec w[kT / 32];
  if ((threadIdx.x & 31) == 0) w[threadIdx.x >> 5] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    GumbelRec a = w[0];
    for (int k = 1; k < kT / 32; k++) fold(a, w[k]);
    ws[long(r) * C + c] = a;
  }
}

// rows r < R: fold recs ws[r·ld + 0 … C) → out rec [r] (part) and / or token [r] (the rule: gid of a sampled,
// non-degenerate row, else aid)
__global__ void k_gcomb(const GumbelRec* ws, long ld, int C, int R, const float* temp, GumbelRec* out, int* token) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  GumbelRec a = ws[r * ld];
  for (int k = 1; k < C; k++) fold(a, ws[r * ld + k]);
  if (out) out[r] = a;
  if (token) {
    const bool smp = temp ? temp[r] > 0.f : a.gid >= 0;
    const bool degen = !(a.ax - a.ax == 0.f);  // ax ±inf or NaN (every logit −inf: ax −inf)
    token[r] = smp && !degen && a.gid >= 0 ? a.gid : a.aid;
  }
}

// the ranks' recs of row r (rank k's at rec[k·ld + r]) folded → the draw rule (a part rec's gid ≥ 0 only for sampled
// rows) → token[r]
__global__ void k_gpick(const GumbelRec* rec, int W, long ld, int R, int* token) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R) return;
  GumbelRec a = rec[r];
  for (int k = 1; k < W; k++) fold(a, rec[k * ld + r]);
  const bool degen = !(a.ax - a.ax == 0.f);
  token[r] = a.gid >= 0 && !degen ? a.gid : a.aid;
}

}  // namespace p811
