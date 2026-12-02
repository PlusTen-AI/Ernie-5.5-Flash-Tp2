// patches.h — runtime switches for the numbered patches listed in patches.def (the model's; each entry XX_PATCH(…),
// which the build maps to PLUS_PATCH: core/names.h; a renamed patch's earlier name: PLUS_PATCH_ALIAS(old, name), taken
// wherever a name is — XX_PATCHES, set(name), on(name)). Numbers: one list across the plus engines (docs/patches.md).
//   if (PLUS_NS::patch::on(PLUS_NS::patch::rdma_ar)) { … }
#pragma once
#include <string>

#include "core/names.h"

namespace PLUS_NS::patch {

enum Id : int {
#define PLUS_PATCH(num, name, def, what) name = num,
#define PLUS_PATCH_ALIAS(old, name)
#include "model/patches.def"
#undef PLUS_PATCH
#undef PLUS_PATCH_ALIAS
  kNone = 0
};

bool on(Id id);           // patches.def default, overridden once by env XX_PATCHES ("+name,-name"; old names too)
std::string active();     // "P001 rdma_ar, …" or "none" — logged once at engine start
void set(Id id, bool on); // tests: switch a patch inside one process (base vs patch comparisons)
void set(const std::string& name, bool on);
bool on(const std::string& name);  // by name (bindings); unknown name → fail
long hash();              // the current switch state (CUDA-graph keys: a graph keeps the kernels of its capture)

}  // namespace PLUS_NS::patch
