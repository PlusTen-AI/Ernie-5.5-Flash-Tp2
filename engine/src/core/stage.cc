// stage.cc — staged synchronization and per-stage wall times (contract: stage.h).
#include "core/stage.h"

#include <chrono>

#include "core/log.h"

namespace PLUS_NS {

namespace {
constexpr int kProfLines = 8192;
int g_sync = 0;
int g_layer = -1;
struct ProfEnt {
  const char* what = "";
  double ms = 0;
  long n = 0;
};
std::vector<ProfEnt>& prof() {
  static std::vector<ProfEnt> p(kProfLines);
  return p;
}
std::chrono::steady_clock::time_point g_t;
}  // namespace

void chk_stage(cudaStream_t s, const char* what, int line) {
  if (!g_sync) return;
  cudaError_t e = cudaStreamSynchronize(s);
  if (e == cudaSuccess) e = cudaGetLastError();
  if (e != cudaSuccess) qlog::fail("sync", "layer %d · %s (line %d): %s", g_layer, what, line, cudaGetErrorString(e));
  if (g_sync == 2) {
    const auto now = std::chrono::steady_clock::now();
    auto& p = prof().at(line);
    p.what = what, p.ms += std::chrono::duration<double, std::milli>(now - g_t).count(), p.n++;
    g_t = now;
  }
}
void chk_begin(cudaStream_t s) {
  if (g_sync == 2) {
    CUDA_CHECK(cudaStreamSynchronize(s));
    g_t = std::chrono::steady_clock::now();
  }
}
void chk_layer(int L) { g_layer = L; }

void set_sync_mode(int m) { g_sync = m; }
int sync_mode() { return g_sync; }
std::vector<ProfLine> prof_take() {
  auto& p = prof();
  std::vector<ProfLine> out;
  for (int i = 0; i < int(p.size()); i++)
    if (p[i].n) out.push_back(ProfLine{p[i].what, i, p[i].ms, p[i].n});
  p.assign(kProfLines, ProfEnt{});
  return out;
}

}  // namespace PLUS_NS
