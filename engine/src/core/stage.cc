// stage.cc — staged synchronization and per-stage wall times (contract: stage.h).
#include "core/stage.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>

#include "core/log.h"

namespace PLUS_NS {

namespace {
constexpr int kProfLines = kStageLines;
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

namespace {
void stage_at(cudaStream_t s, const char* what, int line) {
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
}  // namespace

void chk_stage(cudaStream_t s, const char* what, int line) {
  if (!g_sync) return;
  if (line < 0 || line >= kStageProg)
    qlog::fail("sync", "stage %s: line %d outside the model lines 0 … %d (stage.h)", what, line, kStageProg - 1);
  stage_at(s, what, line);
}
void chk_op(cudaStream_t s, const char* what, int op, bool coll) {
  if (!g_sync) return;
  if (op < 0 || op >= kStageOps) qlog::fail("sync", "stage %s: op %d outside 0 … %d (stage.h)", what, op, kStageOps - 1);
  stage_at(s, what, (coll ? kStageColl : kStageProg) + op);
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

void LoadMem::mark(const char* stage) {
  CUDA_CHECK(cudaDeviceSynchronize());
  double m[6] = {};  // MemFree, Cached, Shmem, AnonPages, SUnreclaim, RssAnon (GiB)
  auto read = [&m](const char* path, std::initializer_list<std::pair<const char*, int>> keys) {
    FILE* f = std::fopen(path, "r");
    if (!f) return;
    char ln[256];
    while (std::fgets(ln, sizeof ln, f))
      for (auto& [k, i] : keys)
        if (!std::strncmp(ln, k, std::strlen(k))) m[i] = std::atof(ln + std::strlen(k)) / 1048576.0;
    std::fclose(f);
  };
  read("/proc/meminfo", {{"MemFree:", 0}, {"Cached:", 1}, {"Shmem:", 2}, {"AnonPages:", 3}, {"SUnreclaim:", 4}});
  read("/proc/self/status", {{"RssAnon:", 5}});
  v_.push_back({stage, -(m[0] + (m[1] - m[2]) + (m[3] - m[5])), m[2], m[5], m[4]});
}

void LoadMem::line(int rank) const {
  if (v_.size() < 2) return;
  std::string s;
  char b[96];
  for (size_t i = 1; i < v_.size(); i++) {
    std::snprintf(b, sizeof b, "%s%s %.2f", i > 1 ? " · " : "", v_[i].what, v_[i].own - v_[i - 1].own);
    s += b;
  }
  const Level &a = v_.front(), &z = v_.back();
  qlog::info("mem", "rank%d · own GiB by stage: %s · total %.2f (pinned host %.2f, heap %.2f, kernel slab %.2f)", rank,
             s.c_str(), z.own - a.own, z.shm - a.shm, z.anon - a.anon, z.slab - a.slab);
}

}  // namespace PLUS_NS
