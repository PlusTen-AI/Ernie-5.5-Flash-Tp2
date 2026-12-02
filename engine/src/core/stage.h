// stage.h — staged synchronization and per-stage wall times (debugging; model code marks its stages with CHK-style
// calls: chk_stage(stream, what, __LINE__)).
//   sync mode 0: off · 1: synchronize after every stage and name the first stage whose kernel failed · 2: also add each
//   stage's wall time (since the previous stage, synchronized) to a table by source line, which prof_take returns and
//   clears. Lines are the caller's: a second source file adds an offset (e.g. + 4096) to keep its stages apart.
// Code that changes its scheduling while stages synchronize (side streams, graphs) reads sync_mode().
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

void chk_stage(cudaStream_t s, const char* what, int line);  // the stage `what` (source line) ends here
void chk_begin(cudaStream_t s);                              // a step begins (mode 2: the clock starts)
void chk_layer(int L);                                       // the layer named in a failure (−1: none)

}  // namespace PLUS_NS
