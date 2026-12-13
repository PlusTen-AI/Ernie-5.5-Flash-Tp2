// gemm.cu — ERNIE's build of the format GEMM library (common kernels/gemm, contract gemm.h): FP8 block W8A8 with
// power-of-two scales (kGemmFp8e8 and its schedules, gemm_e8*.cuh; fp8b / mxfp8_a8 not built) with ERNIE's own fused
// ops as the library's hooks (fuse.cuh: its RMSNorm tree, SiTU, the side kv norm) and its switches for the schedules
// (patches.def P1000–P1013, P1020–P1022, P1024 — every one keeps the bits).
#define PLUS_GEMM_E8 1
#define PLUS_GEMM_FB 0
#include "kernels/gemm/fuse.cuh"
#include "kernels/gemm/gemm_impl.cuh"
#include "model/patches.h"

namespace e55 {

GemmModel gemm_model() {
  GemmModel m;
  m.e8_dec = patch::on(patch::f8_decode);         // P1000
  m.e8_pf = patch::on(patch::f8_prefill);         // P1001
  m.e8_fuse_act = patch::on(patch::f8_fuse_act);  // P1002
  m.e8_pdl = patch::on(patch::f8_pdl);            // P1003
  m.e8_multi = patch::on(patch::f8_multi);        // P1004
  m.e8_ops = patch::on(patch::f8_fuse_ops);       // P1005
  m.e8_pf_next = patch::on(patch::f8_pf_next);    // P1006
  m.e8_tile = patch::on(patch::f8_tile);          // P1007
  m.e8_tile_epi = patch::on(patch::f8_tile_epi);  // P1008
  m.e8_chain = patch::on(patch::f8_tile_chain);   // P1009
  m.e8_seq = patch::on(patch::f8_tile_seq);       // P1010
  m.e8_act_epi = patch::on(patch::f8_situ_epi);   // P1011
  m.e8_mid = patch::on(patch::f8_mid);            // P1012
  m.e8_mid32 = patch::on(patch::f8_mid32);        // P1013
  m.e8_mulq = patch::on(patch::f8_mulq);          // P1020
  m.e8_eadd = patch::on(patch::f8_eadd);          // P1021
  m.e8_rast = patch::on(patch::f8_rast);          // P1022
  m.e8_ilv = patch::on(patch::f8_ilv);            // P1024
  m.tune = patch::on(patch::tune);                // P900
  return m;
}

}  // namespace e55
