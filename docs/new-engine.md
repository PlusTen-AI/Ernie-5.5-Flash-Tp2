# Starting a new engine from `base`

Follows the common rules `../CLAUDE.md` §2 (steps 0–3) and §4. This page adds where `docs/ladder.md` and
`tools/floor.py` come in. One model, GB10 TP2, checkpoint precision, lossless only.

## 0. Model folder
- In the plus tree: `models/<folder>/` from `models/_template/` (the model's own files: server/model.py,
  chat_model.py, proto/, serve.model.toml, docker/Dockerfile, patches.def, tensor table, gate, public docs); the common
  layer is `common/`, shared byte for byte. No site data in the tree.
- The binding (`engine/tests/bind/engine.cpp`) speaks the fixed engine interface `docs/iface.md` (iface 1: init(cfg)
  → facts, a kind on every step, draft_init(kind, args), the kind → kernel table at its top; `bind/iface_bind.h`,
  `bind/spec_bind.h`, `core/mem.h`).
  The server, the tests and `engine/tests/fake_engine.py` + `server/test_sched.py` (no GPU) are common.
- `models/<folder>/plus.toml`: the names (short, env prefix `<env>_<SECTION>_<KEY>`, project, served, ckpt, image,
  container) — read at run time (server/names.py, tools/names.sh, the build's `-DPLUS_NS` / `-DPLUS_ENVP`); nothing is
  renamed. patches.def entries are `<env>_PATCH(…)`. Patch numbers are one list across the plus engines (`docs/patches.tsv` at the
  tree root, rules in `docs/patches.md`): ids carried from `base` keep their numbers and names, the model's own take the
  next free number of their range (formats 1000s, blocks 2000s, drafters 3000s, model-only 4000s) — never a retired one.
- `models/<folder>/CLAUDE.md` from `ENGINE-TEMPLATE.md`: date and name fields now; the model fields after step 1.
- `tools/export.sh <folder> <out>` (the plus tree's) writes the model's repo: the common layer + the model folder.
- Common is a library: every engine uses the tree's current `common/` (`plus.toml` `common = ""`; only a stopped engine
  names a tag there). A common change keeps every engine's output at the defaults (kernels and frame bit-identical, new
  behaviour behind a patch that is off by default — an engine switching it on is that engine's change and its gate).
  Its check is `tools/common_check.sh` (no weights; the tests follow the changed paths), then `tools/release.sh --all`
  bumps, pushes and pulls into ops every unpinned engine. A model folder change: that model's gate, then
  `tools/release.sh <folder>`.

## 1. Model research (read only)
- Checkpoint (config, model card, generation config, template / parser files, draft weights, license), the official
  serving code (the numeric reference: dtypes, rounding points, all-reduce dtype / order, routing, rotary, draft and
  accept rule), other implementations, other GB10 engines. Commit of every source; code under `ref/<name>/` (git ignored).
- The numeric reference is the **model maker's own code** (their upstream vLLM / SGLang support), pinned first. A
  third-party quantized checkpoint's recommended fork / kernels are the reference **only for the weight format** (scale
  encoding, how its formats are applied). Match the maker's **behaviour** (formulas, selection / routing rules, what is
  computed); code, accumulation order, fusion and rounding placement are free for speed (lossless, deterministic,
  batch-invariant, reference gate). What the maker leaves open (e.g. top-k tie order) takes any fixed rule.
- **Weight precision as the checkpoint labels it**: read every layer's quant label first and run that format's native
  compute — e.g. modelopt `NVFP4` = W4A4 (activations FP4 with the checkpoint's input_scale, FP4 block-scaled MMA),
  `MXFP8` = W8A8, FP8 block = W8A8 per token group, a `W4A16_*` / weight-only label = A16, bf16 = bf16. Never widen
  (no bf16-dequant path copied from an older engine) and never narrow. The drafter is the one exception: its
  precision / format is free, chosen by accepted tokens per ms. `base`'s `kernels/linear` runs MXFP8 as W8A16 (bf16
  activations): used as is for layers labelled MXFP8 it widens them — those take a W8A8 format kernel (`kernels/gemm`,
  not in `base`), linear keeps bf16 weights and their 12-bit copies.
- Write `docs/model.md` first (one forward as formulas), then the "techniques to take" table
  (technique · source file:line · lossless? · expected gain (estimate) · taken).
- Mark what does not run on sm_121 (we write it) and what is approximate (left out, one line why).

## 2. Classify `base` parts
- Per the §2 table: as is / rename / adapt / new. Show the maintainer once, then go; a part that does not fit gets the
  recommended replacement in the plan, not a question each.
- New per model: tensor table (TP2 placement), loader, model forward + drafter, format kernels (GEMM, experts),
  model-block kernels (attention kinds, indexer, mixers), reference forward + gate.
- The common libraries first (a skeleton × the model's policy / shape constants; a missing format or block is added
  to them): `kernels/linear`, `kernels/gemm` (W8A8 FP8 block / MXFP8, e8b), `kernels/exl3` (dense EXL3),
  `kernels/expert` (expert GEMM × format policy), `kernels/moe_common` (top-k, plan, combine chains; `glm.cuh` the
  GLM MoE's format-free parts), `kernels/latent` (latent attention cores), `kernels/gqa` (GQA attention core: bf16 / FP8 / INT4 KV),
  `kernels/idxsel` (indexer selection; `score.cuh` the GLM indexers' score kernels), `kernels/mhc` (mHC / iHC / gated
  HC), `kernels/delta` (gated delta-rule mixers), `core/drafter.h` + `kernels/dsk` (block drafters).
- The model forward is an op table per layer kind (`core/program.h`, `docs/frame.md`): graphs, lanes / SP, side streams,
  prefetch windows, the draft round loop and checkpoints come from the common frame. No override, `omit` or `build_skip`
  takes the frame out; what the frame lacks is added to it as a hook (a placement hint, a cache kind, a drafter hook).

## 3. Plan — one gate per stage
| stage | gate |
|---|---|
| tensor table + loader + reference forward (dumps per layer) | reference dumps reproducible |
| base kernels per family (all regime entries, base bodies) + model forward | correctness gate vs reference, layer by layer |
| server up (template, parser, effort, scheduler, KV pool, drafting) | server_check smoke / tools / thinking once |
| speed rounds per family and regime | `patch_check` bitwise per patch; `step_prof` ms |
| done | one server session: server_check, 1M needle, bench baseline (the maintainer runs the bench) |

### Where `docs/ladder.md` comes in
- At stage 2 (base kernels): each kernel family's brief pastes the ladder's day-1 checklist. The first version
  already has the step-kind flag, the four regime entries (decode ≤ 16, mid 17–128, prefill > 128, long context),
  PDL entry, K split with a fixed fold and per-stream workspaces reserved at load, same-input pair entry, prologue /
  epilogue slots, graph-capturable launches. Bodies may stay base; the hooks may not be missing.
- At stage 4 (speed): split agents per (family, regime) from the start, e.g. linear-decode, linear-mid,
  linear-prefill, experts-decode, experts-mid, experts-prefill, attention-decode/mid, attention-prefill/long,
  indexer, mixers, collectives, drafting. Each brief lists the ladder steps not yet done and the known dead ends.
  Mid (concurrency) is a first-round regime, not a late session.

### Where `tools/floor.py` comes in
- Stage 1 / plan: from the tensor table, the bytes and FLOPs a step reads / does per regime and rows (decode step,
  verify at B sequences, a prefill chunk at a context position) — the targets the plan writes down.
- Stage 4: every kernel / step measurement is set against its floor; within 20–25 % no patch unless the gain is
  large. Speed lists are ordered by (measured ms − floor), estimates and measurements kept apart.
- MoE: fill the model block's `DISTINCT` (distinct experts a layer by rows, measured on real text) — independent
  uniform routing overstates the experts a verify touches, so its floor can sit above the measured step.

## Rules carried over (short)
- Path by step kind, never by M alone; decode + mid keep batch-invariant bits, prefill may own its order (ref gate).
- Every patch: base stays, variant bitwise to base (prefill-rule kernels: reference gate), one line in `patches.def`
  with what changed and ms before → after; off patches keep their line as the record of a dead end.
- Measure only what decides: one baseline measurement before completion, then ms only; the needle once at completion
  (1M); agent briefs carry from the start one correctness check + one batch-invariance check (+ one chunk split for
  prefill) + one ms run at a few points — no repeats, no sweeps, no extra content kinds.

## Development tools (short)
- `tools/agent.sh <name> [--gpu] <cmd>`: one sandbox per agent on its home node (A for the names in `site.local.sh`
  `AGENT_HOME_A`, else B): an agent compiles and times on one node, and the two GPUs serve two halves of the agents.
- `tools/tp2.sh`: `XX_TREE=<name>` runs a private tree (built on both nodes before the TP2 queue), `XX_GPU_LOCK=1` takes
  both GPU locks before either rank starts. Compiles and pre-builds hold `gpu.share` shared.
- Server window: the Mac's TP2 lock (`lockf ${TMPDIR:-/tmp}/<short>-tp2.lock`, as tp2.sh) and `gpu.lock` + `gpu.share`
  exclusive on A and B (flock), released right after `tools/dev.sh stop`; short (fix offline, then one more window).
- `engine/tests/step_prof.py`: verify widths, prefill points (`--pf 0,131072`: lanes vs eager, parts by op), patch
  groups off / on with a bitwise check (`--ab 'a,b;c;+d'`, `--pf-ab`), the serving shape (`--slots --ctx-max --pool`);
  `--seqs 1,4` → `conc_prof.py` (B sequences' draft rounds, verify by width).
  The group profile (`--steps / --verify / --prefill-at / --nsys` → `group_prof.py`): at each `--ctx 64,9400` plain decode
  steps through `run()` and B-sequence verify steps (`--verify 8 --vseqs 1,4`, `--ab-verify` patch sets), prefill chunks
  (`--prefill-at`, `--pf-rows`, `--lanes`, `--ab-pf`), wall and staged by stage group (`server/model.py` PROF_GROUPS).
- `engine/tests/tpn_prof.py`: step_prof.py in the run's world (`tools/tpn.sh`: the ring; init with the world and
  cables the launcher passes, each rank's tensor table `--world W`, `--pool G` the server's KV pool, `--prompts
  FILE:KEY` one tree file's tokens on every rank, `--base-rows N`, `--dfl-check` with a second drafter, `--then <args>`
  a second load in the same start): `tools/pair.sh ABCD tools/tpn.sh prof python3 engine/tests/tpn_prof.py --seqs 1,4`.
- Timelines (where a step's wall goes; the engine's dev trace XX_COMM_TRACE / XX_OP_TRACE, nothing else changes; through
  `tools/tpn.sh`, or `tools/tp2.sh`): `engine/tests/pf_timeline.py` — prefill chunks at `--pos` as served (KV pool,
  drafter), host stamps, every RDMA port's tx sampled beside, patch / environment arms (`--ab-pf`, `--ab-env`) with a
  hidden-row hash when the binding has `hidden_hash`, a longer-step arm (`--big-rows N --big-patch <the model's>`) →
  `<out>/rank<R>.chunks.json`, `.link.tsv`, `comm.rank<R>`; `engine/tests/dec_timeline.py` — B×n verify steps graph /
  eager / traced and the graph's node count → `rank<R>.steps.json`, `comm.rank<R>`. Read on any machine (no GPU):
  `timeline_an.py <out>` (per rank and chunk: busy, idle by collective waited for, link overlap, per layer by kind —
  `--kinds`, else the trace's op sets → `analysis.json`), `timeline_sum.py <out>` (medians per position and arm, each
  arm's op ms against the defaults), `timeline_layer.py <out>/comm.rank<R> <window> <layer | kind>` (one layer's ops,
  collectives and joins in time order).
- `tools/sass_check.sh <objects | build folder>` (inside the build container, no GPU): `cuobjdump -sass` of every
  kernel, lists the kernels with an `LDL.LU` reload (kernel and count; `--strict` fails on any) — look at a new or
  changed kernel that shows up there before its first GPU start (`docs/ladder.md` day 1).
- `tools/tune.py`: after the patch screen, the same-bit tile table of the model's shapes (synthetic data, no weights,
  one GPU): `models/<m>/engine/src/model/tune_table.h`, read by the build (P900); a shape without a row keeps the rule.
- `engine/tests/lib_check.py`: the common kernel libraries vs a pinned common revision, bit for bit, no weights (one
  GPU): from any engine's dev export on the Mac, `python3 engine/tests/lib_check.py --agent <name> [--base common-1.3.1]`
  writes `scratch/lib_check/<rev>` (the same engine on the base's common layer, this tree's `tests/bind` and `ext.py`
  over it) and runs through `tools/agent.sh --gpu`: both builds, the same synthetic cases in each (fixed seeds) with the
  common patches at their defaults and all off, a sha256 per case — linear (bf16, MXFP8 W8A16, P013 / P098 12-bit,
  NVFP4, K splits, P114 pairs, P671 / P670 parts), the format GEMM (FP8 block, MXFP8 W8A8, e8b), idxsel, the EXL3 mul1
  policy (K 3 / 3.5 / 4), the dense EXL3 linear (`kernels/exl3`, K 5 / 6 / 8, both kinds), the iHC boundary
  (`kernels/mhc` ihc_lib; a base without either library: "new, no base"), the mHC boundary (`kernels/mhc` mhc_lib
  under fixed policies of each engine shape: ERNIE's and GLM's H 4096, DeepSeek-V4.1's H 5120 with pre from the
  previous mixer; `tests/bind/mhcfam_k.cu`). `tools/common_check.sh` runs it after a common kernel change (base: the
  newest `common-*` tag, only the changed libraries; an mhc_lib change also runs `test_mhc.py --fam all`: the official
  op in torch and every schedule == the base); what it does not run (the engines' MoE / latent / delta paths, hc_lib,
  sampling, TP2 comm, the frame) it prints with the test that covers it, and paths new since the base as "new, no
  base".
- `patch_check.py --base` keeps the `+name` entries of `XX_PATCHES` (a base with a by-design change switched on).
- `engine/tests/patch_screen.py`: a new model's (or a changed library's) runtime patches in one TP2 process, one load,
  ~20 min: `XX_TREE=<t> XX_GPU_LOCK=1 tools/tp2.sh screen python3 engine/tests/patch_screen.py`. Each patch not in
  `server/model.py` `PATCH_FIXED` (init / load / server: listed with its state, not measured) is flipped from its
  current state and timed A / B / A on the workloads it rides only (by its name and description head): W1 / W2 a
  c 1 / c 4 verify step at 8K (decode, median of ~1 s of graph replays, 10–50), W3 one `server.chunk` prefill chunk at
  0 (prefill), W4.1 / W4.4 the verify steps at 128K (a description with a context bound, e.g. ≥ 12288 local pools),
  W5 a chunk at 128K (prefill selection), W6.1 / W6.4 a draft round of 1 / 4 sequences (drafter and accept patches;
  ms a token emitted, serving sampling). One prefill to 128K, the other slots take it over with P146 checkpoints
  (share, restore before each W5 / W6 call). Outputs are compared bitwise with the current state's in the same run
  (W6: tokens, next drafts, verify logits; a "same distribution" patch's W6 is neither compared nor classed). Noise = 2 × the spread of the run's A2 − A1 (A / A pairs up to 8 for a workload few
  patches ride); a Δ beyond it is measured once more and counts only when both agree in sign beyond it. Classes:
  bug (bits differ), fix candidate (on slower: look at its shape-bound constants for this model — not a drop), gain,
  neutral (within noise; the branch is not instrumented), not exercised (server / checkpoint path, or its workloads
  off). The plan's minutes are printed first and a plan over `--budget` (30) stops. It writes no default: the table
  (`<work>/results/patch-screen/<label>.tsv`) is for a person to decide. GLM 12-02: 58 patches in 16.2 min (load and
  fills 1.5); noise 0.5–0.7 % of a 75 / 109 ms verify step and of an 8K chunk, 0.25 % of a 128K chunk, 0.2–0.4 % of a
  draft round — decode patches worth a few 0.1 ms read neutral; two lone ~2 % decode outliers (switches only prefill
  reads, then measured on decode too) are why a Δ beyond the noise is measured twice.

## Lessons from finished engines
- Prefix checkpoints: a save at the cap re-maps chunks (VMM unmap / map / access a chunk) — save over the dropped
  entry's mapping, keep the newest. A served read slower than step_prof's chunk ms × chunks is such a server gap:
  find it with `server.prefill_marks` before touching kernels.
- Take the prompt-end checkpoint before the prompt's last row (that row a step of its own): a resent prompt restores
  there and runs one row (seconds → tens of ms to the first token).
- A request waiting for placement retries within ~50 ms while nothing runs; it never sleeps the memory watch's period.
- Draft random draws are keyed by the request (seed, position, its own draft calls), never by what the slot ran
  before: else a restored prefix drafts differently and the same seed gives different sampled text.
- Server exactness test: sampled alone = alone again; greedy alone = all at once = alone again. Sampled at once may
  differ by design when the draft count adapts per round (lone rounds vs rounds of several).
- Drafting rule from the start: no fixed draft count — each sequence's length from the number of sequences in the round
  and the drafts' own confidence (thresholds from the engine's measured round costs); one rule at every temperature;
  a shared round's length priced by that round's own row cost; with two drafters, one drafter for the whole round (a
  round that mixes them pays both passes). Judge on served sampled code and prose as well as the greedy lane, up to the
  slots the engine serves.
- The needle at ~1M needs a larger answer cap (~1K tokens): at that length the model may reason in its reply first.
- README numbers: `server/bench_lite.py` on the final tree (the maintainer's choice; it mirrors the bench's settings). Rows
  that were not measured are left out, not written as TBD.
- Versions: an engine for new weights is 1.0.0 at its first GitHub push (`_template` CHANGELOG starts there).
- Floors and knockouts before building, and no profiler counters in the dev containers: see `docs/ladder.md`
  (repeated lessons).
- A PDL-launched kernel may start before its predecessor's writes land: it reads a predecessor's output only after
  `griddepcontrol.wait` (a non-PDL predecessor, e.g. a cluster kernel, included). A bitwise on / off test does not
  catch the race (timing-dependent): review every PDL patch's reads by hand. Inkling 12-03: the drafter's put read the
  sampler's probability early on one rank → different draft counts → different verify rows → both ranks spun in the
  all-reduce.
- Every decision that sizes a collective (draft count, verify rows, a lane split, a skip) is taken from values both
  ranks hold bit-identically (gathered), or on rank 0 and sent — never from a rank-local value, however equal it
  should be.
- Before any decode MoE work, time the MoE call against a plain read of the same expert bytes (the same unique experts
  and layout, L2 flushed) and GB10's measured read bandwidth (Inkling 12-04: 237.6 GB/s for 1 GiB; experts at 0.90–0.95
  of the same-bytes read → no expert-kernel work; the gap at 21 rows was the router's input rotation, fixed by P2607).
- A gate bar for a tower or any op the reference runs in a different form: the distance the official form (e.g.
  flash attention's bf16 P) has from the reference, times a margin — not a fixed tolerance picked by hand (Inkling's
  vision gate failed twice on an ad-hoc 2e-2 before that).
- A narrow tower split over two ranks (ViT, 1024 wide) is all-reduce bound: partials in fp32 (bf16 partials cost three
  times flash attention's own error at layer 0), and the all-reduces under the next lanes' GEMMs (Inkling P4402:
  1 MP 60.1 → 53.0 ms) — the link floor stays above the FLOP floor.
- Media: the common frame drops an item's payload after its last feed; a model whose feed reads earlier items again
  (Qwen: every picture's embeddings at the first chunk with image rows) keeps them with `media.release` (Qwen 1.5.0).
- **Check what bounds speed before promising it (GLM-5.3 full, four nodes, 12-11).** For a large MoE model the
  weight bytes bound both paths on GB10, not the MMA: prefill reads every expert once a chunk (a rank's 256 experts,
  1.17 GiB a layer, ≈ 5.0 ms of the 8.4 ms call whatever the rows — loads-only 4.03 vs full 4.11 ms for gate‖up), and
  decode reads a row's 8 experts in every layer (2.7 GiB a rank a row ≈ 9–11 ms a verify row). So a native 4-bit
  format is not faster than a lower-bit coded one here, and a lower-bit one is not slower: the format buys precision
  and memory, not speed. Before the plan: (bytes a rank a step) ÷ read bandwidth against (FLOPs a step) ÷ MMA peak,
  for the prefill chunk and for one verify row; the share of the chunk that depends on the format at all (experts were
  27 % of the chunk; attention, projections, indexer and the ring are the same work in any format); and the numbers an
  existing engine already measured for the same model on the same nodes — say the expected ratio with its arithmetic.
- **Estimates from counts were wrong five times in one day; knock out first.** A timing-only instance of the kernel
  with the suspected cost removed (as separate compile-time instances) gives the most a change can win; build only
  above a bar. Measured this way: the MoE combine's addressing could win 1.1–1.2 ms a layer (built: −0.78); the
  FP8-block GEMMs are bound by cp.async staging into shared memory (staging alone = 88–93 % of the kernel; MMA-only
  reaches the 203–206 TFLOPS peak; 96 B staged a QMMA caps them at 65–68 %), not by the promotion, barrier or store;
  the prefill attention is 40 % MMA / 60 % the per-tile path, and on GB10 scalar work does not hide under MMAs
  (taking turns on the tensor cores was slower).
- **A wall-mode timeline before blind fixes.** The synchronized stage sums hide where the wall goes. Op marks
  (`XX_OP_TRACE`) plus the collective trace (`XX_COMM_TRACE*`) give GPU busy / idle by cause without syncing; a
  graph replay records nothing, so trace a decode step eagerly beside the graph-mode wall. nsys under the engine
  container gave no report / lost its agent. Found with it: prefill idle = the whole-row MoE behind one FIFO comm
  queue (fixed by a second ring channel + the wavefront order, not by splitting the MoE: a split reads the experts
  again); a collective hidden under an op costs that op its grid's share of the SMs (0.33 of the overlap for a GEMM,
  0.64 for the attention core) — a unit's gain does not arrive whole in the engine; decode's 256 byte-carrying
  collectives a step are ≈ 26 µs each (≈ 14 µs local floor) and cannot be merged (a dependency chain).
- **Ring at world 4:** a direction carries ≈ 11–12 GB/s whichever RDMA functions are used (the PCIe links bound it);
  a second channel helps by ordering, not by bandwidth.
- **Decode rounds need ≥ 96 rounds a variant.** The first ~30 rounds of a reply are easier text: 24 rounds right
  after the prompt read 36–44 tok/s where 96 rounds read 26–34 on the same engine. Compare settings with `--turns`
  in one run (`--variants th=…`, `dfl=…`).
- **Toolchain:** on sm_121a ptxas can reload a spilled operand with `LDL.LU`; one kernel whose spilled MMA operand was
  reloaded that way inside its K loop died on every SM with Xid 13. Not every `LDL.LU` is fatal (shipped builds have
  them in 10 of 773 kernels and run), so it is a suspect to look at in a new or changed kernel, not a verdict: list
  them with `tools/sass_check.sh` before a GPU start (variants as compile-time instances, not run-time arguments).
  The build globs `kernels/*/*.cu`, `core/*.cc`, `model/*.cc`: an export from a tree where another agent's files are
  half-written compiles them in — export from a commit (a worktree) for a run. A file added to a rank folder must
  be skipped by the model's `tensor_table.py`. Launch long runs in the background: a foreground launcher was cut
  when a message arrived.
- **A merged run measures the one number its round was for.** The reference gate only when numerics changed (and
  never with "stop on fail" while it has known-open checks), decode only when decode changed, one position, no
  trace-off / trace-on pair; arms only where they decide a default, with an output hash a chunk (`hidden_hash`) as
  the in-run bit check.
