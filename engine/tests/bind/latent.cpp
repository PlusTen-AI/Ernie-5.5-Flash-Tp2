// latent.cpp — tests/test_latent.py: the latent-attention cores of one engine through their public calls, so the same
// binding builds against two trees of that engine (the kernels before and after their move into kernels/latent) and
// the test compares the two modules' outputs bit for bit. Arguments are device pointers (int) and plain values; the
// engine is told by its headers: GLM kernels/mla (mla_attn, mla_merge, mla_merge_v), ERNIE kernels/attn/dsa.h + hca.h
// (hca_attn, dsa_attn), HY4 kernels/attn/attn.h (attn_core, attn_merge2). patch(name, on) switches a patch.
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include <string>

#include "model/patches.h"

#if __has_include("kernels/mla/mla.h")
#include "kernels/mla/mla.h"
#define LAT_GLM 1
#elif __has_include("kernels/attn/dsa.h")
#include "kernels/attn/dsa.h"
#include "kernels/attn/hca.h"
#define LAT_ERNIE 1
#elif __has_include("kernels/attn/attn.h")
#include "kernels/attn/attn.h"
#define LAT_HY4 1
#else
#error "latent.cpp: no latent-attention core in this tree"
#endif

using namespace PLUS_NS;

namespace {
template <typename T>
T* ptr(int64_t p) { return reinterpret_cast<T*>(p); }
cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
  m.def("sync", [] { cudaDeviceSynchronize(); });
#if defined(LAT_GLM)
  m.attr("engine") = "glm";
  m.def("ws_bytes", [] { return (int64_t)mla_ws_bytes(); });
  // kind 0 kDec, 1 kPrefill; cache: kv, slot_rows, split, rank, fp8; out: o, o32, part, part_bf16, lse
  m.def("attn", [](int64_t q, int H, int64_t list, int ld, int64_t cnt, int64_t slot, int M, int64_t kv, int64_t slot_rows,
                   int split, int rank, bool fp8, int64_t o, int64_t o32, int64_t part, bool part_bf16, int64_t lse,
                   int64_t ws, int kind) {
    MlaCache c;
    c.kv = ptr<void>(kv), c.slot_rows = slot_rows, c.split = split, c.rank = rank, c.fp8 = fp8;
    MlaOut out;
    out.o = ptr<bf16>(o), out.o32 = ptr<float>(o32), out.part = ptr<void>(part), out.part_bf16 = part_bf16;
    out.lse = ptr<float>(lse);
    mla_attn(ptr<const bf16>(q), H, ptr<const int>(list), ld, ptr<const int>(cnt), ptr<const int>(slot), M, c, out,
             ptr<void>(ws), MlaKind(kind), cur());
  });
  m.def("merge", [](int64_t p0, int64_t l0, int64_t p1, int64_t l1, int64_t ldp, int64_t ldl, bool bf, int M, int64_t o,
                    int64_t o32) {
    mla_merge(ptr<const void>(p0), ptr<const float>(l0), ptr<const void>(p1), ptr<const float>(l1), ldp, ldl, bf, M,
              ptr<bf16>(o), ptr<float>(o32), cur());
  });
  m.def("merge_v", [](int64_t p0, int64_t l0, int64_t p1, int64_t l1, int64_t ldp, int64_t ldl, int M, int64_t o,
                      int64_t ldo) {
    mla_merge_v(ptr<const bf16>(p0), ptr<const float>(l0), ptr<const bf16>(p1), ptr<const float>(l1), ldp, ldp, ldl, M,
                ptr<bf16>(o), ldo, cur());
  });
#elif defined(LAT_ERNIE)
  m.attr("engine") = "ernie";
  // meta: RowMeta [M] (5 ints); cache ring [slots][128][584], comp [slots][max_comp][584]
  m.def("hca", [](int64_t q, int64_t rows, int64_t meta, int64_t ring, int64_t comp, int max_comp, int64_t sink, int M,
                  int max_keys, int64_t o, int64_t ws, int64_t ws_bytes) {
    HcaCache c;
    c.ring = ptr<uint8_t>(ring), c.comp = ptr<uint8_t>(comp), c.max_comp = max_comp;
    hca_attn(ptr<const bf16>(q), ptr<const uint8_t>(rows), ptr<const RowMeta>(meta), c, ptr<const float>(sink), M,
             max_keys, ptr<bf16>(o), ptr<float>(ws), size_t(ws_bytes), cur());
  });
  // cache mla [slots][ctx][656]; part: f32 / o + lse (DsaPart; all 0: the final with the sink into olat)
  m.def("dsa", [](int64_t q, int64_t list, int64_t cnt, int64_t meta, int64_t mla, int ctx, int split, int rank,
                  int64_t sink, int M, int max_keys, int64_t olat, int64_t ws, int64_t ws_bytes, int64_t f32, int64_t po,
                  int64_t lse, int64_t ldo, int64_t ldl) {
    DsaCache c;
    c.mla = ptr<uint8_t>(mla), c.ctx = ctx, c.split = split, c.rank = rank;
    DsaPart P;
    P.f32 = ptr<float>(f32), P.o = ptr<bf16>(po), P.lse = ptr<float>(lse), P.ldo = ldo, P.ldl = ldl;
    const bool part = f32 || po;
    dsa_attn(ptr<const bf16>(q), ptr<const int>(list), ptr<const int>(cnt), ptr<const RowMeta>(meta), c,
             ptr<const float>(sink), M, max_keys, ptr<bf16>(olat), ptr<float>(ws), size_t(ws_bytes), cur(),
             part ? &P : nullptr);
  });
#elif defined(LAT_HY4)
  m.attr("engine") = "hy4";
  m.def("ws_bytes", [](int M, int nh, int ld) { return (int64_t)attn_core_ws_bytes(M, nh, ld); });
  m.def("dec_step", [](bool on) { attn_dec_step(on); });
  // cache kv [slots][rows][576], ring (SWA) / split, rank (DSA); rows: AttnRow [M] (5 ints)
  m.def("core", [](int64_t q, int H, int h0, int nh, int64_t sink, int64_t list, int ld, int64_t krow, int64_t rows, int M,
                   int64_t kv, int64_t crows, int ring, int split, int rank, int64_t o, int64_t o32, int64_t part,
                   int64_t ws, bool exact_p) {
    AttnCache c;
    c.kv = ptr<bf16>(kv), c.rows = crows, c.ring = ring, c.split = split, c.rank = rank;
    attn_core(ptr<const bf16>(q), H, h0, nh, ptr<const float>(sink), ptr<const int>(list), ld, ptr<const bf16>(krow),
              ptr<const AttnRow>(rows), M, c, ptr<bf16>(o), ptr<float>(o32), ptr<float>(part), ptr<void>(ws), cur(),
              exact_p);
  });
  m.def("merge2", [](int64_t pa, int64_t pb, int64_t sink, int M, int64_t o, int64_t o32) {
    attn_merge2(ptr<const float>(pa), ptr<const float>(pb), ptr<const float>(sink), M, ptr<bf16>(o), ptr<float>(o32),
                cur());
  });
#endif
}
