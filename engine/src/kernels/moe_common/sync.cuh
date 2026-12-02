// sync.cuh — moe_common: the memory-order, cache-hint and queue primitives of the MoE kernels (header only).
// The engines' persistent decode launches (one integer work queue of resident warps), their routing tails and the
// prefill down tiles' ordered combine chains (chain.cuh) all speak through these few PTX forms; each was spelled the
// same in two or more engines (GLM moe.cu, ERNIE P2700 / P2702 / P2704, HY4 P2711 / P2713, Qwen moe.cu) and lives here once.
// No arithmetic: moving a kernel onto them changes no value (integers only order work, never a float sum's order).
//   PDL      pdl_wait (griddepcontrol.wait: the predecessors' writes visible), pdl_trigger (launch_dependents: a
//            programmatic dependent may become resident and request its weights now)
//   loads    ld_stream (16 B, read once: not kept in L1), ld_acquire (gpu-scope acquire of a counter / state word),
//            ldcg4 / stcg4 (16 B through L2 only), ldcg4p / stcg4p (the same with an L2 cache policy, pol_last =
//            evict_last: running sums that must stay in L2 while weights stream through)
//   atomics  atom_or / atom_cas (acq_rel, gpu scope), st_rlx (relaxed store)
//   queue    wait_ge (lane 0 spins with acquire until a counter reaches v, then the warp goes on), ticket (the
//            last-block pattern per warp: every lane's stores fenced, one integer add, the old count to all lanes),
//            take (the next item of a queue), leave (true in the last warp out of a persistent launch — it then resets
//            the call's counters, so a graph replay needs no memset)
//   misc     gtime (%globaltimer, ns: phase stamps in tests), fma4 (four __fmaf_rn: the chains' one rounding a term)
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {
namespace moe_common {

// ---- PDL -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// ---- loads / stores ---------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint4 ld_stream(const void* p) {  // weights: read once, not kept in L1
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_acquire(const int* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float4 ldcg4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void stcg4(float* p, float4 v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
// L2 eviction policy for the running sums (keep them while the weights stream through)
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ float4 ldcg4p(const float* p, uint64_t pol) {
  float4 v;
  asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void stcg4p(float* p, float4 v, uint64_t pol) {
  asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
               "f"(v.w), "l"(pol) : "memory");
}

// ---- atomics ----------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t atom_or(uint32_t* p, uint32_t v) {
  uint32_t o;
  asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;" : "=r"(o) : "l"(p), "r"(v) : "memory");
  return o;
}
__device__ __forceinline__ uint32_t atom_cas(uint32_t* p, uint32_t c, uint32_t v) {
  uint32_t o;
  asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(o) : "l"(p), "r"(c), "r"(v) : "memory");
  return o;
}
__device__ __forceinline__ void st_rlx(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// ---- queue ------------------------------------------------------------------------------------------------------------
// lane 0 spins (acquire, NS ns between polls) until *p ≥ v; the warp waits for it
template <int NS = 64>
__device__ __forceinline__ void wait_ge(const uint32_t* p, uint32_t v, int lane) {
  if (lane == 0)
    while (ld_acquire(p) < v) __nanosleep(NS);
  __syncwarp();
}
// warp-wide ticket: every lane's stores fenced, one integer add, the old count to all lanes (the caller that is last
// fences again before reading the others' stores)
__device__ __forceinline__ uint32_t ticket(uint32_t* c, int lane) {
  __threadfence();
  __syncwarp();
  uint32_t old = 0;
  if (lane == 0) old = atomicAdd(c, 1u);
  return __shfl_sync(0xffffffffu, old, 0);
}
// the queue's next item (lane 0 takes it, every lane gets it)
__device__ __forceinline__ uint32_t take(uint32_t* q, int lane) {
  uint32_t nx = 0;
  if (lane == 0) nx = atomicAdd(q, 1u);
  return __shfl_sync(0xffffffffu, nx, 0);
}
// leaving a persistent launch of nw warps: true in the last warp out (no fence here: the caller fences before it reads
// what the others wrote, then resets the call's counters)
__device__ __forceinline__ bool leave(uint32_t* exits, uint32_t nw, int lane) {
  uint32_t old = 0;
  if (lane == 0) old = atomicAdd(exits, 1u);
  old = __shfl_sync(0xffffffffu, old, 0);
  return old == nw - 1;
}

// ---- misc -------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ float4 fma4(float w, float4 y, float4 a) {
  return make_float4(__fmaf_rn(w, y.x, a.x), __fmaf_rn(w, y.y, a.y), __fmaf_rn(w, y.z, a.z), __fmaf_rn(w, y.w, a.w));
}

}  // namespace moe_common
}  // namespace PLUS_NS
