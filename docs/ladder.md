# Kernel ladder — what every kernel family ends up with

Three engines on GB10 TP2 ran their speed rounds kernel by kernel, and every family climbed the same steps in the same
order. The weight format and model blocks change per engine, so kernels are new each time, but the steps are not. Use
this page on day 1: design the first version of each family with every regime's entry point and hook, and give each
(family, regime) pair its own agent from the start.

Gains are typical measured ones from patch lines (kernel or step ms, before → after), written as a share of the
kernel or step they changed. Per-engine numbers and patch ids: the evidence table kept outside this tree. "Dead" means
the patch was built, proved bitwise, measured, and left off.

## Regimes (pick the path by step kind, never by M alone)

| regime | rows M | what runs there | what bounds it |
|---|---|---|---|
| decode | 1 … ~16 | one sequence's verify (N+1 rows), drafting | weight bytes, launch / dependency latency |
| mid | 17 … 128 | verify of 3–16 concurrent sequences | weights re-read per row tile, wave quantization |
| prefill | > 128 (chunks 1K–16K) | prompt chunks | MMA throughput, collectives |
| long context | any M, 128K–1M keys | attention, indexer, selection | key gathers from DRAM, score buffers |

- Decode and mid share one numeric rule: a row's bits do not depend on its batch (verify of B sequences == each alone).
  Mid kernels must use the decode chains and fold order; they only schedule differently.
- Prefill may use its own accumulation order (rounding points, determinism and chunk-size invariance kept), checked by
  the reference gate, not by bits vs decode. That buys one-pass softmax and full-tile GEMM chains.
- A verify step of 65–128 rows that silently took a prefill-rule kernel broke batch invariance in one engine: every
  kernel entry takes a step-kind flag (`dec` / `prefill`) that the model passes; M only picks a tile inside a kind.
- The mid regime was built last in every engine (a whole extra session each) — it carries concurrency. Plan it day 1.

## The ladder (build order inside a regime)

1. **Base kernel** in the reference's order: defines the bits. Bit test (rows alone == batched, chunk sizes, poisoned
   intermediates) and the regime's floor (bytes / FLOPs, `tools/floor.py`) written with it.
2. **PDL**: `launch_dependents` early, weights (and norm / scale vectors) requested before `griddepcontrol.wait`, the
   activation after it, the next stages prefetched to L2 right after it. Weight-streaming kernels −1…7 %; µs-sized
   kernels (norms, mixers, finishes) up to −45 %; all-reduces −2…3 µs a call; a decode step −1…4 % per family wired.
3. **Loads in flight and load shape**: whole k group in registers / deep stage rings (−9…14 %); one-warp or two-warp
   CTAs for few-tile grids so the grid fills the SMs in one wave (−9…27 %); widest load a lane (pair / quad tiles packed
   at load time, interleaved words) — GB10 streams at the warp request rate, not the bytes: 224 B requests reach
   ~202 GB/s, 448 B ~230. Pair / quad loads −5…11 % on decode linears and experts.
4. **Lossless narrower copies** of bf16 / fp16 weights (12-bit exponent-window copy + exception lists; 4-bit scale
   records): −25 % on lm_head, −29 % on mixer weights, −4…6 % on expert scales. Only where the kernel is byte-bound
   (an output projection through the same copy got 50 % slower — dead there).
5. **K split + fixed-order fold**: either sum the split in a thread-block cluster (DSMEM, no workspace: −9 % on decode
   GEMMs) or store fp32 partials to a workspace and fold them in a PDL finish kernel (no cluster: −9…21 %). Fold order
   is part of the bits. One workspace per concurrent stream, reserved at load whatever the patch state (a workspace
   sized by patch state crashed a run when the patch was switched on later).
6. **Same-input group as one launch**: q/kv projections, gate + up, two column halves — one grid over both matrices,
   each CTA the base CTA of its matrix: −20…30 % on the pair, ~−1 % a step.
7. **Epilogue / prologue fusion**: activation quantization in the GEMM's prologue; SiLU·mul, bf16 rounding, residual
   add, σ gate, the next GEMM's activation quantization, the next norm's statistics in the store. −6…20 % on the
   fused pair (decode and prefill alike); folding a norm into the next mixer's stats −58 % on that tiny chain.
8. **Mid-regime kernel** (17–128): read the weights from DRAM once across all row tiles (adjacent CTAs on one weight
   block; the decode kernel re-streams the matrix per 16-row tile). −38…76 % on the step's linears at 24–128 rows;
   persistent work queues for experts (no wave tails): −1…2 % a verify step; per-shape selection table, since a mid
   kernel loses on some shapes / M (always keep the measured winner per shape).
9. **Prefill tiles**: 128 × 128 (or 64 × 128 at 2 CTAs/SM) tiles, 3-stage cp.async / TMA pipelines, grouped CTA order,
   ×3–5 over a naive tile, then −15…16 % from tile tuning; the next GEMM of a group waits after its main loop
   (computes in the previous one's last wave) −3…9 %; K splits chained in one CTA instead of a cluster −4…17 %.
10. **Side streams** (decode / mid): pieces that read only the layer input (router, kv projection, shared expert, gate
   projections, cache stores, lookups) beside the main chain: −0.4…2.5 % a step each.
11. **Step graph**: the whole decode / verify step as CUDA graphs keyed by shape, captured on the second sight, split
   in parts so only the first part's upload is exposed (−1.7 %), LRU of ~256 graphs so concurrency's shape churn does
   not recapture (−3 % at 16 sequences).
12. **L2 prefetch under collectives**: while a step waits on an all-reduce, a side block prefetches the next weights
   in paced bulk waves (~230 GB/s): −2.5…2.9 % a verify step, −4 % on drafting.
13. **Prefill lanes / sequence parallel**: a chunk's rows in 2–4 lanes, each lane's collectives on a highest-priority
   comm stream under the other lanes (−7…12 % a chunk); replicated per-row projections and residual work split by
   rank and all-gathered (−4 %); attention output to the row owner by one exchange.

## Per family

**Format GEMM / linear** (block FP8, codebook / trellis, MXFP8, bf16)
- decode: PDL → deep loads + prefetch after wait → K split (cluster or workspace + PDL finish) → finish as PDL →
  pairs / multi-matrix → epilogues → pair-tile loads → lossless copies for bf16 → one-/two-warp CTAs for tiny grids.
  Codebook formats: K bits do not matter at decode, the load request count does.
- mid: decode chains over ≤ 64- / 128-row blocks, rotation once into the workspace, tiled kernel for wide outputs,
  rotation in the CTA prologue for narrow outputs (−12 %), pairs as one grid (−8…30 %).
- prefill: tiles + pipelines → epilogues in the store → chained group GEMMs → K splits in-CTA → (prefill rule) one
  4-MMA chain per 64-k piece summed in fp32: a single full-K tensor-core chain measured 3–8× the error (the
  accumulator truncates). Dead: 64 × 64 warp tiles, warp-specialized variant, sharing one input rotation across
  matrices (each matrix has its own sign vector), a producer + PDL rotation.
- prefill, 8-bit forms (a lossy model setting, not a patch): weights int8 / e4m3 decoded from the trellis in registers,
  activations int8 / e4m3 per row and 128-block (scale + zero-point sum) from the fp32 rotation, mma.m16n8k32 (2× the
  f16 rate), per-block chains folded in fp32 in order: ×1.3–1.6 a call over A16 at 2048–4096 rows. The GEMM stays at
  ×1.9–2.4 of its 8-bit floor (the per-tile decode is A16's work, now the larger share), and the separate quantization
  pass (DRAM-bound, ~0.23 ms a 2048 × 8192 call) hides only on SMs a slab leaves free. Dead: 64-column CTA halves as a
  2-CTA cluster at 2 CTAs an SM (no faster).
- prefill, 8-bit forms, operand given (`exl3_linear_q8` over rows that `exl3_operand8` or a model kernel fused with
  x's producer wrote — the same bytes and scales, so the same bits; nothing calls it unless a model patch does): the
  GEMM alone in one launch. It saves what the slabs did not hide of the operand pass — at in 8192, 4096 rows
  −187 … −371 µs a call (wqkv K 6 1,901 → 1,713, shared 8192 → 2048 K 5 1,674 → 1,303), 1024 rows −2 … −82 — and the
  operand row is 17/32 of the bf16 row for whatever moves it between ranks (the producer's own rank writes it once).
  The rows layout is its own instantiation of the GEMM kernel: as arguments of the one kernel the same call on x
  moved −6.8 … +3.9 % by shape (the slabs' schedule), so the workspace kernels keep their source.

**MoE experts + routing**
- decode: launches 6 → 2 (up; down + combine as PDL), plan built in-kernel; then one persistent launch (route +
  quantize + experts + combine, each distinct expert read once); pair / quad loads; scales as one 128-B load a stage.
- routing: warp `redux` max / min per argmax round, logits + top-k in one launch (last CTA by ticket) −7 %, plan ready
  ~9 µs earlier (−37 %), router on a side stream, shared expert on a side stream.
- mid: the persistent launch extended to 64 rows (×1.05), queue to 128. Dead: the 128-row fused variant (×0.94 at 128);
  experts already at the plain-read rate (82–84 % of DRAM peak) — no patch.
- prefill: 256 × 64 pair tiles, 3-stage cp.async, 2 CTAs/SM; the input rotation inside gate/up (−14 %); router tiles
  with cp.async ring (−28 %); combine in the down epilogue by ordered lock-free chains (one engine −5 %); evict-first
  stores for the routed y (−2.4 %). Dead: combine in epilogue where the slots finish far apart (no gain); L2 ring for
  xd, one-pass rotation task, cluster sharing, 128-row items (all bitwise, all slower); persistent warp-specialized
  down and gate / up (loader warp + stage ring + MMA warps: ×2.4 / ×1.1 slower — below).

**Attention** — dense / sparse-selected (MLA + top-k list) / sliding window / compressed
- decode: each chunk CTA requests its first two key tiles together, the fold as a PDL kernel reading all chunk
  partials at once (−20…33 %); a thread-block cluster per row with partials on chip at long context (−29 % in step);
  `W_UK` / `W_UV` from the checkpoint's own narrow bytes (−35 %); compressed-attention compress step as one cluster.
- mid (7–23 rows): a row CTA cut into pieces of consecutive chunks, left fold continued by PDL (−37 % at 3 sequences).
- prefill: one CTA per (row, all heads) so each gathered key tile serves every head (−26 %); two head groups taking
  turns on the tensor cores, softmax under the other group's MMAs (−39 %); score warps + P·V warps with named
  barriers (×1.18); chunk partials stored `evict_last` (−9 %); (prefill rule) one online softmax over 16-key tiles, no
  chunk fold (−19…33 %).
- long context: persistent CTAs taking 2–3-chunk items by ticket, partials kept in L2, merged by the row's last CTA
  (−46 % at 512K); producer warps doing exact dequant into a K ring. Dead: an L2 prefetch of K/V rows (slower); skipping
  a zero P·V step (noise); a 12-bit W_UK copy (+0.2 GiB for ~0.1 ms, off); a setmaxnreg warp-specialized pipeline when
  q + accumulators already fill the register file (not faster; the one-pass form later was).

**Indexer / top-k selection**
- decode / mid: query in registers over cp.async key tiles, narrow MMA only where provably exact (exponent guard),
  top-k by exact histogram threshold; small tiles split over more warps at 5–8 rows (−31 %), more CTAs at 17–64 rows
  (−52 %); key projection + pooling on a side stream.
- prefill: keys as the MMA's A side, query row in registers (−37 %); an exact lower bound from a strided sample, score
  again keeping only keys above it, exact top-k of the survivors (no full score matrix): −42…65 % at 128K–512K; leaner
  epilogue +25 % TFLOPS; wide / long rows with 32-bit counts and a running bound (−33…34 % at 1M); each rank selects
  only its own rows, the lists exchanged under the next work (−48 % staged). Keep the base below ~512 rows (slower).

**Norm + hyper-connection / mixer blocks**
- decode: the mixer's fixed fp32 chunk order on many CTAs, last CTA finishes the row, PDL with weights by TMA before
  the wait (−47 %); the post-all-reduce RMSNorm folded into the next mixer's statistics (−58 %); lossless 12-bit
  weight copy (−29 %); first kernel as a PDL dependent of the all-reduce (−4 % a step).
- mid: one CTA a chunk at every M, rows in passes of 16 (−37 % at M 1, −36 % at 64 rows).
- prefill: the whole boundary as one launch of persistent clusters, partials through L2 (−21…31 %). Dead: norm fold at
  prefill (−14 % on the boundary, hidden under lanes, no chunk gain); 8-CTA clusters at decode (slower).

**Head / sampling / embedding**
- lm_head as a 12-bit copy only (−25 %, the bf16 copy not uploaded); each rank's top-64 candidates instead of
  all-gathering full fp32 rows (sampling −90 %, exact with fallback flags); greedy argmax keys gathered (128 B a row);
  block verification in exact integers (+0.4…2.4 % tokens a round, same distribution); embedding split by vocabulary.

**Collectives**
- dual-rail RDMA WRITE with a CPU proxy instead of NCCL (−62 % a small all-reduce, −5.5 % a decode step); all-gathers
  on the same transport (−76 %); PDL launch; BlueFlame single-WQE posts, host-side sequence numbers, a measured
  small-call plan (−2…8 % each); 32 MiB staging; copy engines + stream memops for large calls (×2 under load);
  column-split of small replicated weights + one gather (−1 ms a step); zero-copy receive for the prefill exchange.
  Dead: NUMA-node staging (noise), graph-position sequence numbers (noise).

**Drafting / verify**
- draft head from a quantized lm_head copy (−69 % a call) or a small codebook copy (−15 % drafting); drafting as one
  graph; its own side streams, in-place row reads, argmax keys, the shared input half of a correction run once for
  all steps, L2 prefetch before its collectives (−2…4 % each); only last rows of a sequence run the full head;
  confidence gate on verify length (−18 % ms a token, exact: a stopping time of the drafts); cap verify to what can
  be emitted; copy drafts from the history. Dead: vocabulary sub-lists (lose acceptance), cost-based joint verify when
  drafts are sampled (not lossless together), higher-precision drafter (slower, same acceptance), drafts already at
  96–98 % of their floor (no tuning), split pipelines whose launches cost more than the overlap.

## Repeated lessons

- Most repeated steps across all three: PDL with weights before the wait (every family), K split + fixed fold with a
  PDL finish, same-input pairs as one launch, epilogue fusion, side streams + graph + L2 prefetch at step level, and
  a separate mid-regime kernel added late.
- Stop near the floor: within 20–25 % no patch (experts at 82–84 %, mixer boundary 1.06×, draft head 96–98 %).
- Graph replay: a PDL kernel with two programmatic in-edges (main + side join) lost ordering on some replays → put
  a non-kernel node before such a join. Test cold-repeat determinism once per new join shape.
- GB10: ~6 MB of dirty L2 lines stay at speed; NIC-registered memory is not kept in L2 across kernels; profiler
  counters (ncu) need root and profiling admin, which the dev containers (1000:1000) lack — count bytes with probes
  (L2 / DRAM read and read-modify-write GB/s) and the kernel's own byte tally, time with step markers.
- A byte / FLOP floor can overstate what an ordered-chain combine reaches: a prefill MoE down at 1.2× its DRAM floor
  in a loader + MMA overlap ran 2.4× slower whole — the chain's dependent L2 round trips got 3–4× slower once the
  stream saturated DRAM. Knock the stage out first (no chain, loader only, operands from L2) and build only what the
  knockout leaves room for.

## Day 1 checklist (paste into each kernel brief)

```
Family: ____  Format: ____  Regimes: decode ≤16 | mid 17–128 | prefill >128 | long ctx (keys 128K–1M)
- One entry per regime with a step-kind flag from the model (dec / prefill); M picks tiles only inside a kind.
- Floor per regime from tools/floor.py (bytes, FLOPs); stop within 20–25 %.
- Bits: decode + mid = base chains and fold order (rows alone == batched); prefill may own its order (ref gate).
- v1 hooks: PDL entry (launch_dependents early, weights before griddepcontrol.wait), deep loads, widest lane load
  (pack pairs / quads at load), K split with fixed fold (cluster or workspace + PDL finish; workspace per stream,
  reserved always), multi-matrix entry for same input, prologue (act quant / rotation) and epilogue (act, round,
  add, quant, next-norm stats) slots, graph-capturable (no host sync, device-indexed), side-stream safe.
- Mid: weights from DRAM once across row tiles; per-shape winner table.
- Prefill: 128×128 / 64×128 tiles, 3-stage pipeline, group chaining, lanes-friendly (async collectives).
- Long ctx: no full score buffers; ticketed persistent items; partials in L2 (evict_last).
- Tests: per regime vs base bitwise, poisoned intermediates, chunk / batch invariance, cold-repeat determinism.
- Before the first GPU start of a new or changed kernel: tools/sass_check.sh lists the kernels with an LDL.LU reload —
  on sm_121a one such kernel (a spilled MMA operand reloaded inside its K loop) died with Xid 13, others run: look at
  the new ones; make test variants separate compile-time instances.
- Skip known dead ends (above) unless the floor says otherwise. Report ms before → after, per regime.
```
