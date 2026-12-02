// test_split.cpp — core/split.h on the host (no GPU, no CUDA toolkit needed):
//   c++ -std=c++17 -O2 -ffp-contract=off -DPLUS_NS=plus -I engine/src engine/tests/test_split.cpp -o /tmp/ts && /tmp/ts
// Checks: PosSplit (every position on one rank, dense local rows, global(local(p)) = p, rows(n), world 2 / block 256 =
// GLM's MLA split), the LSE merge (world 2 = GLM's k_merge expression bit for bit; world 4 = a direct softmax over all
// keys within float error, and the same bits for every rank's call), topk_key's order (score desc, then position asc,
// −0 = +0) and merged_rank (N sorted lists → one permutation = the global sort). The device side of the same header
// runs in tests/test_comm.cu. Exit 0 = all passed.
#include "core/split.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace PLUS_NS;

static int bad = 0;
#define CHECK(c, ...)                         \
  do {                                        \
    if (!(c)) {                               \
      if (bad++ < 20) {                       \
        std::printf("FAIL %s:%d  ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__);             \
        std::printf("\n");                    \
      }                                       \
    }                                         \
  } while (0)

static uint32_t bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

static void pos_split() {
  for (int W : {1, 2, 3, 4})
    for (int B : {1, 3, 64, 256}) {
      const long long n = 37LL * B * W + 5 * B / 2 + 1;
      std::vector<std::vector<long long>> got(W);
      for (long long p = 0; p < n; p++) {
        int owners = 0;
        for (int r = 0; r < W; r++) {
          const PosSplit s{W, r, B};
          if (!s.own(p)) continue;
          owners++;
          const long long l = s.local(p);
          CHECK(s.global(l) == p, "W %d B %d p %lld: global(local) %lld", W, B, p, s.global(l));
          got[r].push_back(l);
        }
        CHECK(owners == 1, "W %d B %d p %lld: %d owners", W, B, p, owners);
      }
      for (int r = 0; r < W; r++) {
        const PosSplit s{W, r, B};
        CHECK((long long)got[r].size() == s.rows(n), "W %d B %d r %d: %zu rows, rows() %lld", W, B, r, got[r].size(),
              s.rows(n));
        for (size_t i = 0; i < got[r].size(); i++)
          CHECK(got[r][i] == (long long)i, "W %d B %d r %d: row %zu is %lld (dense, in order)", W, B, r, i, got[r][i]);
      }
    }
  for (int t = 0; t < 1 << 16; t++)  // GLM kernels/mla cache_row (split 2): owner (t >> 8) & 1, row ((t >> 9) << 8) | (t & 255)
    for (int r = 0; r < 2; r++) {
      const PosSplit s{2, r, 256};
      CHECK(s.own(t) == (((t >> 8) & 1) == r), "GLM owner t %d", t);
      if (s.own(t)) CHECK(s.local(t) == (((t >> 9) << 8) | (t & 255)), "GLM row t %d", t);
    }
}

static void lse() {
  std::mt19937 g(7);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  auto ex2 = [](float x) { return exp2f(x); };
  auto lg2 = [](float x) { return log2f(x); };
  // world 2: GLM k_merge — L = fmaxf(L0, L1); w = ex2(L − L); den = w0 + w1; x = (a·w0 + b·w1) / den
  for (int i = 0; i < 100000; i++) {
    float L[2] = {u(g) * 8, u(g) * 8}, a[2] = {u(g), u(g)}, w[2];
    if (i % 97 == 0) L[i % 2] = -INFINITY;
    const float den = lse_weights<2>(L, w, ex2), x = lse_mix<2>(a, w, den);
    const float m = fmaxf(L[0], L[1]);
    const float w0 = exp2f(L[0] - m), w1 = exp2f(L[1] - m), d = w0 + w1;
    const float y = (a[0] * w0 + a[1] * w1) / d;
    CHECK(bits(x) == bits(y), "world 2: %a vs GLM %a", x, y);
  }
  {  // no keys anywhere: 0 and −inf
    float L[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, a[4] = {1, 2, 3, 4}, w[4];
    const float den = lse_weights<4>(L, w, ex2);
    CHECK(lse_mix<4>(a, w, den) == 0.f && lse_total<4>(L, den, lg2) == -INFINITY, "empty merge");
  }
  // world 4 against a direct softmax over all keys (each rank: 16 keys, its o normalised, L its log2-sum-exp)
  double worst = 0;
  for (int t = 0; t < 2000; t++) {
    const int K = 16, D = 8;
    float s[4][16], v[4][16][8], o[4][8], L[4];
    for (int r = 0; r < 4; r++) {
      float m = -INFINITY;
      for (int k = 0; k < K; k++) m = fmaxf(m, s[r][k] = u(g) * 2);
      double l = 0, acc[8] = {};
      for (int k = 0; k < K; k++) {
        const double e = std::exp2(double(s[r][k]) - m);
        l += e;
        for (int d = 0; d < D; d++) acc[d] += e * (v[r][k][d] = u(g));
      }
      for (int d = 0; d < D; d++) o[r][d] = float(acc[d] / l);
      L[r] = float(m + std::log2(l));
    }
    float w[4];
    const float den = lse_weights<4>(L, w, ex2);
    double ref_m = -INFINITY;
    for (int r = 0; r < 4; r++)
      for (int k = 0; k < K; k++) ref_m = std::max(ref_m, double(s[r][k]));
    double ref_l = 0, ref[8] = {};
    for (int r = 0; r < 4; r++)
      for (int k = 0; k < K; k++) {
        const double e = std::exp2(double(s[r][k]) - ref_m);
        ref_l += e;
        for (int d = 0; d < D; d++) ref[d] += e * v[r][k][d];
      }
    for (int d = 0; d < D; d++) {
      const float a[4] = {o[0][d], o[1][d], o[2][d], o[3][d]};
      const float x = lse_mix<4>(a, w, den);
      worst = std::max(worst, std::fabs(x - ref[d] / ref_l));
      // the same call on another "rank" (same inputs, same order) is the same bits; a different order is not required
      float w2[4];
      const float den2 = lse_weights<4>(L, w2, ex2);
      CHECK(bits(lse_mix<4>(a, w2, den2)) == bits(x), "world 4: not deterministic");
    }
    const float tot = lse_total<4>(L, den, lg2);
    CHECK(std::fabs(tot - (ref_m + std::log2(ref_l))) < 1e-4, "world 4 lse %g vs %g", tot, ref_m + std::log2(ref_l));
  }
  CHECK(worst < 1e-5, "world 4 vs direct softmax: %g", worst);
  std::printf("lse     world 2 = GLM k_merge bits (100000) · world 4 vs direct softmax max |err| %.2e\n", worst);
}

static void topk() {
  std::mt19937 g(11);
  std::uniform_real_distribution<float> u(-3.f, 3.f);
  std::vector<std::pair<float, int>> v;
  for (int i = 0; i < 4000; i++) {
    float s = i % 13 == 0 ? 0.f : i % 17 == 0 ? -0.f : std::round(u(g) * 4) / 4;  // many equal scores
    if (i == 5) s = INFINITY;
    if (i == 6) s = -INFINITY;
    v.push_back({s, int(g() % 100000)});
  }
  for (size_t i = 0; i < v.size(); i++)
    for (size_t j = i + 1; j < v.size() && j < i + 64; j++) {
      const auto& a = v[i];
      const auto& b = v[j];
      const bool a_first = a.first > b.first || (a.first == b.first && a.second < b.second);
      const bool b_first = b.first > a.first || (a.first == b.first && b.second < a.second);
      const uint64_t ka = topk_key(a.first, a.second), kb = topk_key(b.first, b.second);
      if (a_first) CHECK(ka > kb, "key order (%g,%d) (%g,%d)", a.first, a.second, b.first, b.second);
      if (b_first) CHECK(kb > ka, "key order (%g,%d) (%g,%d)", b.first, b.second, a.first, a.second);
      if (!a_first && !b_first) CHECK(ka == kb, "equal entries, different keys");
    }
  // merged_rank: N lists of unique keys, each descending → ranks = the global descending order
  for (int N : {1, 2, 3, 4}) {
    const int ld = 300;
    std::vector<uint64_t> keys(size_t(N) * ld);
    std::vector<int> cnt(N);
    std::vector<uint64_t> all;
    int pos = 0;
    for (int l = 0; l < N; l++) {
      cnt[l] = int(g() % (ld + 1));
      std::vector<uint64_t> k;
      for (int i = 0; i < cnt[l]; i++) k.push_back(topk_key(std::round(u(g) * 8) / 8, pos++));
      std::sort(k.rbegin(), k.rend());
      std::copy(k.begin(), k.end(), keys.begin() + size_t(l) * ld);
      all.insert(all.end(), k.begin(), k.end());
    }
    std::sort(all.rbegin(), all.rend());
    std::vector<int> seen(all.size(), 0);
    for (int l = 0; l < N; l++)
      for (int i = 0; i < cnt[l]; i++) {
        const int r = merged_rank(keys.data(), ld, cnt.data(), N, l, i);
        CHECK(r >= 0 && r < int(all.size()) && all[r] == keys[size_t(l) * ld + i], "N %d list %d entry %d: rank %d", N,
              l, i, r);
        if (r >= 0 && r < int(all.size())) seen[r]++;
      }
    for (size_t r = 0; r < seen.size(); r++) CHECK(seen[r] == 1, "N %d: rank %zu taken %d times", N, r, seen[r]);
  }
  std::printf("topk    key order (4000 entries, ties by position) · merged_rank N 1…4 = the global sort\n");
}

int main() {
  pos_split();
  std::printf("split   worlds 1…4 × blocks 1, 3, 64, 256: one owner, dense rows, global(local) · GLM split 2 × 256\n");
  lse();
  topk();
  std::printf(bad ? "%d FAILED\n" : "all passed\n", bad);
  return bad ? 1 : 0;
}
