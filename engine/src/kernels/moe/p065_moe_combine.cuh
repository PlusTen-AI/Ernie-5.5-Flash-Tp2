// p065_moe_combine.cuh — P2702 moe_combine's routing plan, included by moe.cu after p037 (its tile constants). P2702
// itself (the down tile with the combine in its epilogue, one lane a chain) is retired (12-14: P2704 took all its
// calls); P2704 (p086) runs on this plan, its chain-state protocol and park buffer.
//   plan : plan() — two small launches (moe_common plan_count / plan_place, from this patch's k_plan65a / b) build what
//          k_plan ×2 + k_scan + k_tiles37 built (cnt / off / act / nact / prow / pidx, an expert's pairs in (row, slot)
//          order, and the up kernel's tile list), plus pair → row·10 + slot.
namespace p065 {

using p037::kNP;

// ordered-chain primitives (kernels/moe_common/sync.cuh) that P2704 takes from here
using moe_common::ld_acquire;
using moe_common::ldcg4;
using moe_common::pol_last;
using moe_common::stcg4;

// ------------------------------------------------------------------------------------------------------------ plan
// Two small launches over kPC chunks of the P ids (pair i = row·10 + slot), moe_common's counting sort: a: each CTA
// counts its chunk per expert. b: each CTA derives its chunk's base inside every expert and the expert offsets, then
// places its chunk, so an expert's pairs come out in pair-index ((row, slot)) order, exactly the base's plan. CTA 0
// also writes cnt / off / act / nact and the up kernel's tile list (PlanOut).
constexpr int kPC = 64;

struct PlanOut {  // the base plan's records (cnt, off, act, nact, prow, pidx), the up kernel's tiles, pair → row·10 + slot
  int *cnt, *off, *act, *nact, *prow, *pidx, *pfl;
  int2* tiles;
  int* ntiles;
  __device__ __forceinline__ void expert(int e, int c, int oc, int nt, int on, int oa) const {
    cnt[e] = c, off[e] = oc;
    if (c > 0) act[oa] = e;
    for (int j = 0; j < nt; j++) tiles[on + j] = make_int2(e, j * kNP);
  }
  __device__ __forceinline__ void total(int np, int nt, int na) const { off[kExperts] = np, *ntiles = nt, *nact = na; }
  __device__ __forceinline__ void pair(int p, int i) const { prow[p] = i / kTopK, pfl[p] = i, pidx[i] = p; }
};
inline void plan(MoeScratch* S, const int* ids, int P, cudaStream_t s) {
  moe_common::plan_count<kExperts, kPC, false><<<kPC, 256, 0, s>>>(ids, P, S->phist);
  moe_common::plan_place<kExperts, kNP, kPC, false><<<kPC, kExperts, 0, s>>>(
      ids, P, S->phist, PlanOut{S->cnt, S->off, S->act, S->nact, S->prow, S->pidx, S->pfl, S->tiles, S->ntiles});
}

}  // namespace p065
