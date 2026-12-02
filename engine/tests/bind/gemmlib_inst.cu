// gemmlib_inst.cu — the format GEMM library (src/kernels/gemm, gemm.h) built for its unit test (test_gemmlib.py): every
// format (PLUS_GEMM_E8), the model's switches settable from the test (g_test_model), in any engine's tree.
#define PLUS_GEMM_E8 1
#include "kernels/gemm/gemm_impl.cuh"

namespace PLUS_NS {
GemmModel g_test_model;
GemmModel gemm_model() { return g_test_model; }
}  // namespace PLUS_NS
