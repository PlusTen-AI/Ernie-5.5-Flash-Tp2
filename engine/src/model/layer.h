// layer.h — one decoder layer's weights on this rank (model.cc loads the target's, dspark.cc the draft stages').
#pragma once
#include "model/model.h"

namespace e55 {

struct Engine::HcaW {
  GemmLin qkv, qup, gate, woa, oproj;
  Lin comp;
  GemmLin qv, kvh;  // P700 tp_split views of qkv: q_down (every row) and this rank's half of the kv rows
  Lin cvh, cgh;   // P700: this rank's halves of the compressor's wkv / wgate rows
  bf16 *qn = nullptr, *kvn = nullptr, *cnw = nullptr;
  float *ape = nullptr, *sink = nullptr, *U = nullptr, *V = nullptr;
};
struct Engine::DsaW {
  GemmLin qkv, qb, gate, oproj, iq;
  Lin ikw;
  bf16 *qan = nullptr, *kvan = nullptr, *knw = nullptr, *knb = nullptr, *wuk = nullptr, *wuv = nullptr;
  uint8_t *wuk8 = nullptr, *wuv8 = nullptr;  // P2006 dsa_bmm_f8: kv_b_proj's e4m3 bytes (W_UK transposed, W_UV as stored)
  float* kvs = nullptr;                      // P2006: its block scales, fp32 [32·448 / 128][4]
  float *sink = nullptr, *U = nullptr, *V = nullptr;
  // the position split's prefill (all 64 heads over this rank's keys): the peer's q_b rows, W_UK / W_UV of the peer's
  // heads (bf16, as wuk / wuv) and both ranks' sinks in head order [64]
  GemmLin qbp;
  bf16 *wukp = nullptr, *wuvp = nullptr;
  float* sink64 = nullptr;
};
struct Engine::FfnW {
  bool dense = false;
  GemmLin gu, down, fc1, fc2;
  Lin router;
  Lin r0h, r1h;      // P700 tp_split: this rank's halves of the router's gate.weight / gate.weight_1 rows
  GemmLin fc1h, fc2h;  // P700: this rank's halves of fc1 / fc2 (output rows)
  GemmLin gup, downp;  // P706 sp_shared: the peer's shared-expert halves (gate/up rows, down K half) as the peer uploads them
  float *bias = nullptr, *rscale = nullptr;
  bf16* lnorm = nullptr;
  MoeExperts* ex = nullptr;
};
// an FP8-block weight of the checkpoint on this rank (model.cc): "<name>.weight" + "_scale_inv" (the bare
// linear_o_group_proj too), names concatenated along n — the library's e8b (common kernels/gemm)
GemmLin f8_upload(const Weights& W, std::vector<std::string> names, int groups = 1);
// P700 tp_split views (model.cc): rows [r0, r0 + n) of an uploaded weight, the same tiles and K split
GemmLin f8_rows(const GemmLin& L, int r0, int n);
Lin lin_rows(const Lin& L, int r0, int n);

struct Engine::Layer {
  MhcW ha, hf;
  bool dsa = false;
  HcaW h;
  DsaW d;
  FfnW f;
};

}  // namespace e55
