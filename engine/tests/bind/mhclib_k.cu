// mhclib_k.cu — the mHC library's schedules (kernels/mhc/mhc_lib.cuh) under this engine's policy (PLUS_NS::MhcPolicy,
// its kernels/mhc/mhc.h), called by name for engine/tests/test_mhc.py (binding: tests/bind/mhclib.cpp; the calls:
// tests/bind/mhclib_impl.h; no torch here). Policy index 0 = the engine's.
#include "kernels/mhc/mhc.h"
#include "kernels/mhc/mhc_lib.cuh"
#include "mhclib_impl.h"

MHCT_API(PLUS_NS::MhcPolicy)
