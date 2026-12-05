// stage.h — staged synchronization and per-stage wall times (debugging; model code marks its stages with CHK-style
// calls: chk_stage(stream, what, __LINE__)).
//   sync mode 0: off · 1: synchronize after every stage and name the first stage whose kernel failed · 2: also add each
//   stage's wall time (since the previous stage, synchronized) to a table by source line, which prof_take returns and
//   clears. Lines are the caller's: a second source file adds an offset (e.g. + 4096) to keep its stages apart.
// The line space (one table, no two regions overlap): model sources [0, kStageProg) — each file's __LINE__ plus its own
// offset (model.cc 0, a drafter file + 2048 / 6144 / 7168 / 8192 …); core/program's ops kStageProg + the op's table index
// (chk_op; < kStageOps ops, Program::flatten checks) and their collectives kStageColl + the index. A line outside its
// region fails (qlog) instead of landing in another's.
// Code that changes its scheduling while stages synchronize (side streams, graphs) reads sync_mode().
// LoadMem: the load's memory by stage — one [mem] line at the end of an engine's start.
#pragma once
#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace PLUS_NS {

struct ProfLine {
  std::string what;
  int line;
  double ms;
  long n;
};
void set_sync_mode(int m);
int sync_mode();
std::vector<ProfLine> prof_take();

constexpr int kStageProg = 16384;                  // first program line (model source lines stay below)
constexpr int kStageOps = 2048;                    // ops in one program table, at most
constexpr int kStageColl = kStageProg + kStageOps;  // first collective line
constexpr int kStageLines = kStageColl + kStageOps;

void chk_stage(cudaStream_t s, const char* what, int line);  // the stage `what` (source line) ends here
void chk_op(cudaStream_t s, const char* what, int op, bool coll);  // core/program: op `op` (its collective) ends here
void chk_begin(cudaStream_t s);                              // a step begins (mode 2: the clock starts)
void chk_layer(int L);                                       // the layer named in a failure (−1: none)

// The load's memory by stage. GB10: one memory — device allocations, pinned host buffers and the heap all come out of
// MemFree. A stage's own GiB = the drop of MemFree + the page cache (Cached − Shmem: the shard reads' readahead,
// reclaimable) + the other processes' anon pages (AnonPages − this process's RssAnon) — what this process took, whatever
// else runs on the node; of it pinned host (Shmem), heap (RssAnon) and the kernel's slab for the driver's allocations
// (SUnreclaim). (A stage's share is approximate — a large free may show in the next stage — the total is not.)
// Usage: clear(), mark("start"), then mark(<stage>) at the end of each stage, line(rank) once at the end of the start.
class LoadMem {
 public:
  void clear() { v_.clear(); }
  // the levels after the device's work so far (cudaDeviceSynchronize); `stage` is kept by pointer (a literal)
  void mark(const char* stage);
  // [mem] rank<r> · own GiB by stage: <stage> <GiB> · … · total <GiB> (pinned host <GiB>, heap <GiB>, kernel slab <GiB>)
  void line(int rank) const;

 private:
  struct Level { const char* what; double own, shm, anon, slab; };
  std::vector<Level> v_;
};

}  // namespace PLUS_NS
