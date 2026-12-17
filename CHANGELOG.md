# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 1.4.26 — 2026-12-18
- common: README: one form, the 2026-12-18 agent bench numbers only
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.25 — 2026-12-18
- common: README: speeds from our agent bench (2026-12-18), the old speed tables removed
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.24 — 2026-12-18
- common: the start check waits while a node's memory comes back after the image was sent to the worker (at most 300 s, only while it rises); outputs unchanged
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.23 — 2026-12-17
- common: OpenAI predicted outputs as a copy-draft source, measuring tools follow the served KV pool, EXL3 prefill / decode and vision attention options, the prefill fill_more and checkpoint-at-prefix hooks; outputs unchanged by default
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.22 — 2026-12-15
- fix: P2105 `dsa_select_long` puts a barrier and fence between its warps' bound and the group count (a late warp's bound could land after the selecting CTA had reset it); it stays ahead of P2106 in decode / verify steps at ≥ 131,072 candidates, measured faster there (verify of 4 / 8 sequences × 8 rows at ~131K: 0.703 / 0.952 ms against P2106's 1.126 / 1.730), and both patch texts now say so
- patches retired, each one's calls all taken by another: P2005 `dsa_attn_ws` (by P2008), P2011 `hca_attn_long` (by P2012), P2400 `mhc_dec` and P2404 `mhc_rows_pdl` (by P2405; the unused mixer buffer, ~2.4 MB at 8,192 rows, goes too), P2700 `moe_decode`, P2701 `moe_prefill` and P2702 `moe_combine` (by P2703 / P2705 up to 64 rows, P2704 above); their kernel files removed
- one code instead of copies, the same bits: the DSA indexer's logits and candidates tile, P2101 / P2105's logits, P2705 runs P2703's kernel at 64 rows. The HCA score tile shared by P2004 / P2007 is undone: it made P2004 spill (stack 200 → 264 B) and run slower (verify-step attention at 16 rows 0.043 → 0.047 ms, prefill attention 4,096 rows at 0 / 16,384 1.707 → 1.783 / 3.022 → 3.094 ms); back to the two copies, whose SASS is 1.4.21's
- patches: 107 in `engine/src/model/patches.def`, 101 on by default
- serving, the same output (only the calls and their order change): on an idle server a prompt's first read waits until 40 ms after it came, so a burst whose requests arrive tens of ms apart is read together (`server.prefill_gather_idle_ms` 40; a lone request waits the 40 ms); long prompts arriving together are read fewest rows left first, one that waited 4 chunks of others' rows first (`server.prefill_shortest` 4); while others decode a prompt is read in pieces of 4,096 rows with one round after each (`server.decode_chunk` 4096, `decode_rounds` 1); a reply that finds the pool full pauses and the request placed last is preempted and read again, the same tokens (`server.pool_full` "preempt")
- checks: patch_check runs the drafter from init and the common draft / copy / sampled / checkpoint stages (a differing checkpoint restore fails the run); gate.py rounds C / D (a draft round; greedy rounds equal plain greedy) and an absolute KL bound beside the relative one; test_moe's reference allows 6 of 300 rows off (each one element at an e4m3 rounding midpoint); the scripts exit 1 on a failure
- golden: 9 new stages (after_copy, ckpt, copy_logits, copy_tokens, draft0, draft_logits, draft_tokens, keep_state, sampled_tokens); the 16 earlier ones the same bit for bit; patch_check base → all (`--pf off --long chunks --wide --w32 --dspark`) all bitwise identical
- common: the large-M prefill linear kernels back to `common-1.6.19`'s code (shared raster / store helpers had made them slower: Qwen's 8,192-row chunk 1,441 → 1,478 ms, 1,440 with them undone); the FP8 GEMM library's epilogues one copy each (the same bits; 22 prefill sites here 0.97–1.01× the earlier times); NVFP4 draft copies decode subnormal group scales exactly (none in this engine's draft lm_head: the same bits); `/v1/completions` checks its prompt (empty, token ids out of range → 400), honours `stop` and refuses fields it does not implement; an idle slot's history is shared by a new request with the same start; stop's leftover check counts only this run's; transport time limits, the worker's boot wait 900 s; P230 `verify_cost` retired (not used here); the round-cost table, memory helpers and the bindings' speculative glue as common files
- the common layer from `common-1.6.19` to `common-1.6.20`
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.21 — 2026-12-13
- common: prompt-end prefix checkpoints make room in a full pool (warm long prompts reuse len − 1 again); chunk-end checkpoints thinned; /metrics prefix_ckpt counters
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.20 — 2026-12-13
- common: Comm::rows_rdma and POp::whole_rows_at (common, default off)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.19 — 2026-12-13
- common: the reasoning text is sent under both keys again, reasoning and reasoning_content (one key dropped earlier thinking from clients that carry back reasoning_content); server.prefill_gather_ms (default 0) and the FP8 GEMM library switches e8_rast / e8_ilv (default off)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.18 — 2026-12-13
- memory and decode, bitwise: the routed experts' UE8M0 weight scales are kept as 2-bit offsets on a per-row base, chosen at load and expanded to the same byte for the same MMA in every expert kernel (P1200 `moe_scale4`, on; a layer with a row whose scales differ by more than 3 keeps the bytes — DSpark stage 2): an expert 3,342,336 → 3,198,976 B (−4.29 %), 3.0 GiB a rank less; KV pool (8 slots, 12 GiB kept free) 16.2 → 19.1 GiB (≈ 7.41M → 8.75M tokens); rounds of 8 sequences 132.7 → 130.0 ms, 4 sequences 91.5 → 89.9, 1 sequence 58.5 → 57.4; 8192-row chunk @0 2,090.8 → 2,083.3 ms; the same tokens
- prefill, bitwise: the short-K FP8 GEMMs (q_up, DSA q_b / iq / gate, HCA gate, shared down, fc2) rastered over all token tiles at once (each weight tile read from memory once) and their stage copies issued after each k32 step's operand reads instead of in one burst before them (P1022 `f8_rast`, P1024 `f8_ilv`, on) — 8192-row chunk @0 2,086.7 → 2,080.9 ms (3,926 → 3,937 tok/s)
- prompts arriving together are read together (`server.prefill_gather_ms` 30): while a request that came in is still being tokenized, the first waiting prompt's read waits for it (at most 30 ms; a lone request does not wait), and a packed last step's first drafts come from one draft pass instead of one each; the same output. Measured (8 slots, a coding request, temperature 0, reasoning effort low, 256 tokens): first token at 8 at once 1.046 → 0.547 s (median), total tok/s 8 at once 193.1 → 198.1, 4 at once 129.1 → 139.8
- patches: 114 in `engine/src/model/patches.def`, 108 on by default
- common: prompts arriving together read together (`server.prefill_gather_ms`, default 0; with `server.prefill_pack`), the FP8 GEMM library's one-group raster and copies after the operand reads (GemmModel `e8_rast` / `e8_ilv`, default off) — off unless an engine turns them on
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.17 — 2026-12-13
- prefill, bitwise: the last layer of a prompt chunk computes in full only the rows read after it — the logit rows and DSpark's context rows; the other rows write their KV and indexer keys only, and prompt log-probabilities finish the layer first (P4102 `last_trim`, on) — 8192-row chunk @0 2,187 → 2,110 ms (3,745 → 3,883 tok/s), @128K 2,803 → 2,677 ms (2,922 → 3,060); the kept rows' logits and the next chunk bitwise
- prefill, bitwise: HCA attention's z ⊙ gate goes straight from wo_a's store into o_proj's FP8 activation at the prefill lanes' rows (the gate staged in shared memory; no bf16 z, no separate quantize launch), and o_proj's second half adds the first's partial from shared memory (P1020 `f8_mulq`, P1021 `f8_eadd`, on) — 8192-row chunk @0 2,103 → 2,084 ms (3,895 → 3,931 tok/s)
- prompts read together (`server.prefill_pack`, on): the fills of waiting prompts in one call of several sequences and their last rows in one step, each prompt's first-token logits, drafts and caches bitwise as alone; the checkpoint 1,024 tokens before a prompt's end is saved inside the prompt's step (`server.checkpoint_inside`, on; the engine call `fill_ckpt`, at a multiple of 128) instead of ending the step there — restore + the rest bitwise the whole read. Measured (8 slots, a coding request, temperature 0, 256 tokens, total tok/s): 4 at once 122.5 → 134.8, 8 at once 160.0 → 198.5; first token at 8 at once 1.87 → 1.07 s (median); a cold 8K prompt's first token 2.445 → 2.214 s, 32K 8.840 → 8.586 s
- decode: copy drafts in rounds of several requests too (`decode.copy_shared`, on; the engine call `spec_round_copy`): each request whose reply repeats its history verifies its copy in place of its drafts, accepted by the same rule (greedy tokens plain decoding's, sampled ones its distribution) — a 1.6K-token file rewritten with one edit, 4 at once 256 → 405 tok/s (tokens a round a sequence 6.78 → 14.45); prose 4 at once 137.5 → 134.5 tok/s. The verify-length table reaches `copy_rows` with it; rows past the table get the one-sequence rule
- decode: P133 `ar_fused2` on — the HCA VHA fp32 partials of a verify step of 8 sequences (33–64 rows) and of a draft pass of 5–8 sequences go by the one-kernel fused all-reduce (a call 106.7 → 63.4 µs at 33 rows … 156.3 → 111.5 µs at 64; 37 a step), the same sums: a round of 8 sequences 127.3 → 125.4 ms; the same tokens
- patches: 111 in `engine/src/model/patches.def`, 105 on by default
- common: the server sends the reasoning text under one key, `reasoning`, as vLLM does (`reasoning_content` is no longer sent beside it; an incoming assistant message may still carry either name); prompts read together (`server.prefill_pack`), a checkpoint saved inside a prefill step (`server.checkpoint_inside`, `fill_ckpt`), copy drafts in shared rounds (`decode.copy_shared`, `spec_round_copy`), P133 `ar_fused2`, the FP8 GEMM tile's epilogue operands staged in shared memory (GemmModel `e8_mulq` / `e8_eadd`) — all off unless an engine turns them on
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.16 — 2026-12-12
- common: a chat template's content format ("openai" / "string") is detected from the template as vLLM does: a message's text parts reach a template that reads parts as a list, joined by "\n" otherwise (this engine's prompts are unchanged)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.15 — 2026-12-12
- common: a model can own ./start.sh download when its nodes hold one rank part each (hook download_rank); GEMM library format MXFP4 weights with FP8 activations (kGemmMx4A8) and the expert format file for it — other engines' kernels and output unchanged
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.14 — 2026-12-12
- common: greedy sequences can draft by the stopping rule (patch 809 spec_greedy, default off); prompt log-probabilities on /v1/completions (echo + logprobs, prompt_logprobs) through the optional engine call prompt_lp, with this engine's hook; ignore_eos and cache_salt request fields; launcher lines for optional extra files
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.13 — 2026-12-12
- common: mHC library schedules without bulk async copies (patch 2417, default off)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.12 — 2026-12-12
- common: latent prompt kernel form without bulk async copies (patch 2034, default off); server_check's loop line judged by the loop guard's own rule; conc_prof --replies
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.11 — 2026-12-11
- common: ring collectives (second channel, nap form of large calls), block-drafter library additions, wavefront lanes, op and collective trace points with timeline tools, build-lock takeover — all default off
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.10 — 2026-12-10
- common: prompt chunks: row exchange for the MoE output, 8-bit operand rows from the producer (off unless an engine turns them on)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.9 — 2026-12-09
- common: 8-bit prompt chunks setting (server.prefill_8bit int8 | fp8, server.prefill_attn_fp8; off unless an engine turns them on); /v1/completions streams the usage chunk; README number tables as markdown
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.8 — 2026-12-07
- common: log lines: only the [tag] is colored; OK text is plain (warnings yellow and failures red as before)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.7 — 2026-12-07
- common: the engine build's compiler lines go to the build log only (the screen shows the build start and end; a failed build shows its first errors)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.6 — 2026-12-07
- common: tool-call grammar for tool_choice auto calls and drafts kept inside constrained calls (P808, off unless an engine turns it on); the ring proxy naps after 50 ms idle (no idle CPU spin)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.5 — 2026-12-07
- common: memory guard (bounded wait, then 503 + Retry-After), ring caches from the KV pool (ring_kind), the tool-call grammar hook (P808, off), sampled draft rounds verify with the drafter's own truncation, the DSpark library; defaults unchanged (goldens identical)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.4 — 2026-12-06
- common: ./start.sh download: a model hook for extra files (Qwen: the loop adapter when it is on)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.3 — 2026-12-06
- common: step_prof: stage lines in fixed regions (a model's own lines no longer run past the table); Qwen: the loop adapter option
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.2 — 2026-12-06
- common: the latest common layer — engines are no longer pinned to a common version; outputs at the defaults unchanged
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.1 — 2026-12-05
- fix (sampled output): `[decode] verify = "cost"` (the default, P805 `verify_joint`, and `verify_len`'s cost rule) took the number of drafts to verify as the best expected tokens per ms over every length up to the cap. Draft j's confidence head reads draft j − 1, so that choice looked at a draft's own value when deciding whether to verify it: drafts that make the next ones look good were verified more often, and at temperature > 0 the output was no longer exactly the model's distribution (DSpark, arXiv 2607.05147, App. A). Rows are now added while each raises the expected tokens per ms and stop at the first that does not — a stopping time: whether draft j is verified depends only on the drafts before it. Greedy requests were not affected (the accepted tokens are the model's argmax either way); the gate rule (`verify = "gate"`) was already a stopping time
- the common layer stays `common-1.4.1`; image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.4.0 — 2026-12-03
- memory: NCCL sets up 2 channels instead of its default (up to 64) while P001 `rdma_ar` is on (the default): the all-reduces and the row gathers go over RDMA, and NCCL carries only the start's small gathers and an odd-sized all-gather. About 1.5 GiB a rank less pinned host, device and heap memory (measured with NCCL 2.30 on another engine of the same common layer), which the KV pool takes; the same sums and bytes. A `NCCL_MAX_NCHANNELS` already set wins
- fix (server): a streamed reply's first chunk (the role chunk) goes out with the first generated token, as vLLM's, not before the prefill — a client that timed the first chunk read a time to first token of about 0 s; `bench_lite.py` read: a reply whose first token the parser hides gets its first token at its end (the bench's rule); `checks/server_check.py`: the model hook ANSWER_FRAME (default 0, as here)
- fix (build): the engine's build at the start follows every file a compile reads (`patches.def` and other included files, not only `.h` / `.cuh`), so an update that changed only such a file no longer reuses the old objects
- the common layer from `common-1.3.1` to `common-1.4.1`: the kernel library paths this engine runs keep their bits (the libraries checked against `common-1.3.1` without weights — linear, GEMM, index selection, EXL3: 453 cases, at the defaults and with every patch off). New there and not used here: an INT8 g32 linear copy, the EXL3 mcg codebook and K 2 tiles, `weights_done` and the load-memory line (`LoadMem`), the scheduler's hooks for a reply that opens its own blocks (off unless the model's chat sets them)
- development tools: `engine/tests/lib_check.py` (the kernel libraries against a pinned common revision, bit for bit, no weights) and `test_lin_int8.py`; `mem_report.py` fills its slot before the position chunk; the tests' prompts default to the first of `/work/results/ref`, `/work/ref` that exists; `tools/watch.sh` calls a run clean only when both ranks' containers exited 0; timed runs (`agent.sh --gpu`, `tp2.sh`) keep builds off the node
- known, unchanged (as in 1.3.1 and before): once a CUDA graph has been captured (the server's first decode), the copy-engine all-reduce path (P131 `rdma_ce`) and P707 `zc_a2a`'s zero-copy put stay off for the rest of the process (`kernels/comm/rdma_ar.cu` `ce_ok`), so later prefills take the SM-kernel all-reduce and P707 does not run — the same sums; its speed effect here is not measured
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.3.1 — 2026-12-03
- the KV pool, the start's room check and the memory watch (the admission floor, `/health`, `/metrics`) go by MemAvailable, not MemFree: GB10's driver takes page cache back for CUDA memory (measured: 82.7 GiB allocated with 29.6 GiB free and 89.5 GiB cached), so page cache left by builds or other readers no longer shrinks the pool or stops a start; `/health` names the node memory `available_gib`
- measured: the KV pool 14.5 GiB after a start with an empty page cache (14.6 GiB by MemFree); an answer right
- the common layer `common-1.3.1`

## 1.3.0 — 2026-12-03
- `cluster.weights_on` (new; default `both` = as before): `head` / `worker` keeps the checkpoint's weight files on that node only — the other node reads its half from it over the CX7 link while the engine loads (TCP on the CX7 address, `cluster.weights_port` 29651) and keeps only the small files (config, tokenizer, template). The same bytes land in memory; serving is the same. The node with the files keeps what it read in the page cache while the next 16 GiB are read (both ranks load layer by layer and much of what one reads the other reads too), so its disk is read about once and the start takes about as long as with a copy on each node. After loading the reader closes its connections and the node with the files drops their pages; nothing stays busy
- measured (ERNIE, files on the worker): ready 64 → 64 s; the KV pool 14.6 → 13.6 GiB
- `./start.sh download` fetches onto the node with the files and copies the small files to the other; `check` and the tensor table (made on the node with the files) follow the setting
- the common layer from `common-1.2.1` to `common-1.3.0` (only this change)
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.2.1 — 2026-12-02
- fix: `/health` answered 500 right after the start (the memory guard's per-node free memory was NaN until its first reading, which JSON cannot carry); those values are now `null` until measured
- fix (start / stop): a rank stopped in the middle of its engine build left the build's lock file (`.work/cache/ext/<module>/lock`), and the next start's build on that node waited for it forever; `./start.sh start` and `./stop.sh` now remove such a lock once the server's container is gone

## 1.2.0 — 2026-12-02
- the step on the common frame (core/program, stage, spec, cache, lanes): `engine/src/model/layer.cc` holds two op tables — decode, verify, drafts and one-call prompt chunks; prefill lanes with the sequence-parallel residual (P261) — and the frame runs the lanes and their collectives, the DSpark rounds and the prefix checkpoints; ERNIE's own lane loops, SP gathers and reduce-scatters, round loop and checkpoint code are gone (the op bodies are 1.1.0's calls). No common file is replaced by an ERNIE copy any more (`plus.toml` overrides 3 → 0, build_skip empty)
- the common weights loader (ERNIE's copy gone): each rank's bytes of every tensor are 1.1.0's
- FP8-block GEMMs from the common GEMM library: its e8b runs ERNIE's schedules (P1000–P1013), fused prologues / epilogues and the wo_a groups, the model keeps only its hooks (tree RMSNorm, SiTU, kv norm) — every shape and fused call bitwise 1.1.0's kernel (222 of 222), the same instruction sequences
- P900 `tune` (new, on): kernel choices by shape from the model's measured table (`engine/src/model/tune_table.h`, written by `tools/tune.py`: only candidates bitwise equal to the rule's choice, a row only where one measured > 3 % faster twice; other shapes and P900 off keep the rule) — 9 rows here, e.g. hca.q_down+kv at 129–256 rows 55.2 → 38.9 µs, dense.gate_up 308.9 → 289.8 µs
- patches: P672 `side_chain` and P673 `whole_lanes` are the frame's switches (P673: a whole op's all-reduce lane by lane, P261's reduce-scatter), P773 `lin_pdl_async` (new, off: another decode-linear PDL order of the common layer); 105 patches, 101 on. The development variables `E55_SPS`, `E55_SP_LATE`, `E55_A2A_AHEAD` are gone (the op table holds 1.1.0's defaults)
- fix (common communication): an all-gather over NCCL or the ring (P076 `rdma_gather` off, or more than two nodes) grew its scratch by free + malloc while a captured CUDA graph still held the old buffer, so replaying that graph wrote freed memory; a grown scratch is now a new buffer and the old one stays until close. The default path (P076 on, two nodes) uses no scratch: unchanged
- the same output: patch_check's golden stages are bitwise 1.1.0's (16 of 16); the same speed (decode @9.4K 31.9 → 32.0 ms, verify 1 × 8 / 4 × 8 @9.5K 58.6 / 125.0 → 58.8 / 125.4 ms, prefill 8192 rows 2195 → 2202 ms); a server session passed (smoke, tools, thinking, DSpark drafts, prefix reuse)
- tools: step_prof is the common one; its group profile runs 1.1.0's ERNIE profiles (`--ctx 64,9400 --verify 8 --vseqs 1,4 --chunk 4096`; `--pf-rows` was `--rows`, `--ab-verify` was `--ab`); patch_screen also measures verify steps at 128K (W4), 8192-row chunks at 128K (W5) and drafting rounds of 1 / 4 sequences (W6); `tools/tp2.sh` removes a stopped build's or run's containers on both nodes
- image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 1.1.0 — 2026-12-02
- kernels moved into the common layer's library (`engine/src/kernels/`: gemm, moe_common, latent, mhc): one skeleton per family with this engine's policies (accumulation order, rounding, split rules) as constants — the same kernels and the same bits; each family was compared bit for bit with the old kernel on random inputs and timed (no slowdown)
- the same output: patch_check's golden stages are bitwise 1.0.0's (16 of 16)
- patch numbers follow one list across the engines of this family (common 1–999, formats 1000s, blocks 2000s, drafters 3000s, model-only 4000s); every patch keeps its name — `E55_PATCHES` and settings are unchanged — and `patches.def` notes the old number (`was P…`)
- removed patches that stayed off because they measured no gain or a loss (and two already retired): `rdma_numa`, `ar_graph_seq`, `hca_side`, `ctx_side`, `markov_pipe`, `markov_topk`, `hca_attn_long3`, `moe_fused128`, `draft_lm8`, `dsa_sel_split`, `dsa_q_own` — `E55_PATCHES` naming one of them is an unknown-patch error
- tools: `engine/tests/patch_screen.py` measures every runtime patch once against the defaults in one load (A/B/A, a re-measure for any change beyond the noise, the output compared bit for bit) and reports it — it writes no defaults

## 1.0.0 — 2026-12-02
- the engine and server on a common layer shared with the other GB10 engines of this family: a fixed engine interface (iface 1, docs/iface.md — `init(cfg)` returns the engine's facts, which the server checks; every fill / step / run names its kind: a prompt chunk, a prompt's last rows and injected tokens run the prefill kernels, decode and verify steps the decode ones, as in 0.7.0), the common server (main, scheduler, KV guard, HTTP front, chat front, settings, control) in place of 0.7.0's own, and the model's part in `server/model.py`, `server/chat_model.py` (Baidu's Python chat protocol, `server/ernie_proto/`, unchanged, behind the common chat front) and `serve.model.toml`; ERNIE's binding makes 0.7.0's engine calls in 0.7.0's order (fewer drafts near a slot's end, the drafts drawn again after a forced token, the round-cost tables after the KV pool)
- the same output: patch_check's golden stages are bitwise 0.7.0's (16 of 16: a 16K prefill in one step and in chunks, decode, 5- and 16-row steps, 32 / 64 / 128-row verify steps, DSpark drafts and confidences, the prefill rule's state), and a server session passed (smoke, tools, thinking, the same tokens alone / at once / again for sampled and greedy requests, prefix reuse ≥ 99.7 %)
- settings: new names `decode.draft` (was `decode.dspark`) and `decode.drafts` (was `decode.block`; 1 … 15, default 7) — the old names still work in `serve.local.toml`, as `E55_DECODE_DSPARK` / `E55_DECODE_BLOCK` and with `--set` (`serve.model.toml` `[alias]`); `serve.toml` holds the common settings, `serve.model.toml` ERNIE's defaults and its own keys (`decode.drafts`, `verify`, `gate`); new `[cluster]` keys `world` (2), `nodes`, `node_addrs`, `proxy_cpu`
- prefix checkpoints in one pool all slots share: `server.checkpoints` 32 in all (0.7.0: 8 a slot — a `serve.local.toml` that sets it now sets the total), least recently used out, never a slot's newest; besides before a prompt's last row and every `checkpoint_every` tokens, also at the start of its last message and 1,024 tokens before its end (an edited last message, or the same document with another question, reads ~1K tokens again); a restore takes the longest one below the common prefix; the server counts a checkpoint saved again over an older one at the chunks the engine keeps (it counted the new size; the engine keeps the larger)
- server, the common one's fixes: a long session continued alone gives its own checkpoints back when the pool is full instead of waiting; a restore that finds no room is placed again as a start over; a planned checkpoint on a chunk's end is taken; a large request body is parsed off the event loop, and /v1/completions' body and /detokenize too
- /metrics: drafter rounds by verify rows (`e55_spec_{rounds,seqs,verified,accepted,verify_ms,draft_ms,accept_ms}_total{rows=…}`); every 0.7.0 name stays
- names unchanged: `E55_*` variables, containers `ernie55-tp2-plus`, image `ernie55-plus:a96e5971` (the same Dockerfile, so the same tag; the engine is compiled again at the first start), `owned_by` `ernie55-engine`, the `e55_` metrics, the download's `.ernie55-download` marker; `plus.toml` (new) holds them
- server: reasoning_effort `no_think` turns thinking off (as `none`, as the other engines); the start line names the verify rule (P143 by cost, or P121's gate) instead of "every one verified"
- the common layer runs more than two nodes as a ring (one RDMA ring transport for every collective, `cluster.world` > 2); ERNIE's engine is built for two (`server/model.py` WORLDS = (2,)), `./start.sh check` says so for another world, and the two-node path is unchanged
- engine: ERNIE's small ops in `kernels/glue` (0.7.0's `kernels/misc`, the same code; the common `misc` beside it), its step's scope type renamed StepScope (the common `StepKind` is the interface's); the memory-exchange buffer and the round-cost table written after their zeroing, in order (a start-up window, no arithmetic change); patches.def lists the common layer's P380 / P382 / P670 / P671 (off: ERNIE's step does not take them)
- tools: 0.7.0's scheduler tests (kv_admit, round_prof, sched_ckpt / copy / dspark / round) are gone — `server/test_sched.py` runs the common scheduler against a fake engine (no GPU); patch_check is the common one with ERNIE's stages as a hook (`engine/tests/patch_check_model.py`; the golden command is the same)
- the common layer as it stands after Qwen's move onto it: `/metrics` adds `e55_copy_rows_total` and `e55_copy_tokens_total` (copy rounds' verify rows and emitted tokens; every earlier name stays), and the development preflight (`tools/preflight.sh`) counts the checkpoint's shards by `server/model.py` WEIGHT_GLOBS as `./start.sh check` does (`*.safetensors` here: the same files as before); the rest are optional model hooks ERNIE does not use (another meminfo field, the model's own /metrics lines, a media placement hook, an `[alias]` to a patch)

## 0.7.0 — 2026-12-02
- the DSA caches split by position between the ranks, nothing replicated (kernels/attn/dsa.h): a 256-token page of MLA latent rows and indexer keys on rank (t >> 8) & 1 — 2,341 B a token a rank (0.6.0: 4,513), the KV pool ≈ 5.4M tokens (≈ 2.9M; computed: 12 GiB kept free, −0.3 GiB of new buffers and the peer's q_b / kv_b); selection: each rank its top 2048 of its own candidates (the select kernels on its local rows) + their logits (dsa_cand, bit for bit), 16 KiB a row all-gathered, merged on both ranks to exactly one select's set and order on the whole cache (dsa_sel_merge; test_dsa_split.py: equal on every case, also ≥ 131072 local candidates); attention: all 64 heads over the own keys, the partials merged exactly — decode / verify / draft fp32 (m, l, unnormalized o) as one more level of the chunk merge, rank order, the sink last (q576 rides the candidates' gather; 2 more collectives a DSA layer), prefill chunks in V space (q_b and kv_b whole on both ranks, W_UV of both head groups, P100: the peer's rows of V + lse to their owner, 32 KiB + 256 B a row; the prefill rule); P140 / P141 retired (no effect) — gate (ko_short / en_tools / doc_long, 377 prefill positions, the reference regenerated): KL(ref‖·) 0.414 rule off / 0.350 on, top-1 0.788 / 0.798 (0.6.0 on the same reference 0.653 / 0.420, 0.772 / 0.777; its CHANGELOG 0.645 / 0.420 / 0.777), the 96 cached decode positions KL 0.647 / 0.656, top-1 0.760 / 0.750 (0.6.0 0.604 / 0.539, 0.740 / 0.760); patch_check all off = all on bitwise on every target stage (16K prefill one step vs chunks, decode, r5 / r16, verify w32 / w64 / w128, the 2601-row lane step: P100's owner merge = the heads-split merge); step_prof (TP2, wall): decode 1 row at 9.4K 31.1 → 31.4 ms, verify 1 × 8 / 4 × 8 rows 61.2 / 121.8 → 58.3 / 124.4 (non-MoE staged +0.5 / +1.6 ms; the MoE moves with the routing), 8192-row prefill chunk at 0 / 131K 2,090 / 2,696 → 2,226 / 2,859 ms (+6.5 / +6.0 %: dsa_cand 36 / 57, dsa_sel_merge 33 ms at 131K, W_UK / W_UV of both groups), 1M-context decode 51.4 → 48.3 ms (dsa_select 6.24 → 3.16 ms a step)
- HCA compressed entries stay replicated (7 % of a token's bytes): with an HCA position split's collectives and merge added to every HCA layer (measured, not kept) a verify step +2.6 ms at 1 × 8 (+4.5 %), +7.8 ms at 4 × 8 (+6.3 %)
- fix: the DSA attention / select counters grown lazily (P045, P046, P071, P091 / P153, P092) were zeroed by cudaMemset on the legacy stream, racing the engine's non-blocking stream's next kernel — the first longer prompt's first DSA layer could select from stale counts (0.6.0's gate, doc_long, rule off: layer 7 attention 1.15 relative error, KL 0.64); now cudaMemsetAsync on the launch stream
- tools: test_dsa_split.py (the split on one GPU, both ranks emulated: local rows, exact selection, merges against the whole cache, partials patches off = on), step_prof --vseqs 1,4
- server, prefix checkpoints P146: a checkpoint before every prompt's last row (at len − 1, which then runs as a 1-row prompt chunk on the prefill kernels: the same bits), instead of after the first token — the same prompt sent again restores there and reads one row; no minimum length any more (was 1,024: a short conversation's next turn read from 0); at a slot's cap the new checkpoint is saved over the one adding the fewest positions over the one below (a tie: the lower one; never the newest — it was the newest that went, again and again), and the engine keeps that entry's pool chunks (no unmap / map, no stream sync for a save)
- server: a request waiting to be placed while nothing runs is tried again within 0.05 s (it slept the memory watch's 5 s)
- server: `server.plain_specials` takes effect (false: client text may hold control tokens, as a plain tokenizer; the default, true, was unaffected); a prompt's template render and tokenization (chat, /tokenize, /v1/completions) run in a prep thread, off the event loop; a raw prompt is tokenized with encode_batch of one (the same ids; the image's tokenizers lets go of the GIL only there: a 13.5M-character /tokenize held the loop 5.2 → 1.0 s)
- /metrics: vLLM's `spec_decode_num_accepted_tokens_per_pos`, verified drafts per position, both per slot too (DSpark rounds), P168 copy lookups / rounds
- `./start.sh download`: an interrupted download resumes when run again (a marker file in the folder while it fills; `./start.sh` refuses a folder that still has it), a `SOURCE` file names the repository and full commit, a full 40-character revision skips the commit lookup
- the development server (tools/dev.sh) runs each node's `ernie55-plus:dev` image instead of building and copying the deployed tag
- prefill, bitwise (DSA under the position split): the select writes the selection records itself (P240 dsa_sel_rec — the logits it compared; no dsa_cand pass), lane j + 1 selects before lane j attends so the records' exchange runs under a lane's attention (P241 dsa_sel_ahead), o_proj's FP8 input written by the VHA + gate kernel (P242 dsa_vha_q, no act_quant launch) — 8192-row chunk wall (one run, A/B) @0 2,232 → 2,200 ms (3,670 → 3,724 tok/s), @128K 2,872 → 2,780 (2,852 → 2,947); staged @128K dsa_cand 57.3 → 0, dsa_sel_merge 32.7 → 10.3 ms (its kernel at the byte floor)
- tools: test_dsa_split.py checks P240's records and P242's bytes bitwise (and --prof: the selection / VHA stages' ms on one GPU); step_prof --ab-pf: prefill chunks with patch sets, wall, alternating rounds
- server_check needle: answer up to 1,024 tokens (was 64)
- server: `server.memory_free_gib` 12 by default (as the other engines; was 15)
- serving (./start.sh, 4 slots, 2026-12-02): server_check smoke · api · tools · thinking, exact 4/4 · 4/4, reuse 99.7 %, needle 3/3 at 892,493 tokens (458.7 s); KV pool 14.6 GiB a node ≈ 6.72M tokens at memory_free_gib 12 with the page cache dropped before the start (0.6.0: 9.2 GiB ≈ 2.19M at 15); patch_check of the merged tree: every stage bitwise (P240–P242 off vs on: 16K prefill, chunks, decode, 5 / 16 rows, 4 / 8 / 16-sequence verify, DSpark drafts and confidences)
- tools: a test module is rebuilt by its inputs' content (inputs.json beside it; a changed file gets the current time before ninja runs), not by modification time alone — rsync keeps the Mac's times, so an edit older than the last build was skipped; rank 0 stops after E55_BOOT_TIMEOUT_S (900 s) when rank 1 never connects (NCCL bootstrap) and after 300 s at the RDMA bootstrap, instead of waiting forever
- measured, not kept: L2 prefetch under the decode collectives (base P350 form, its side stream started by the collective's programmatic event): verify 1 × 8 / 4 × 8 −0.2 … +1.8 ms, a DSpark draft round at B = 1 +0.03 ms — most windows already stream the next GEMM's weights (PDL), the side kernel costs ~2 µs a window in the eager step

## 0.6.0
- concurrency up to 16 requests (server.slots 1 … 16, default still 4): every step carries its kind, set by its caller — a prompt chunk is prefill, decode / verify / draft steps are decode (core/step_kind.h, `Engine::step(…, prefill)`) — and the kind, never M alone, chooses the kernels (a 1-row prompt chunk after a restore takes the prefill kernels, a 128-row verify the decode ones); the DSpark draft head (P081's NVFP4 lm_head) called in 64-row pieces, bitwise at B ≥ 10; nothing else in the engine was fixed at 4 (16 sequences a round, logit rows slots × 8)
- verify / draft steps of 5–16 sequences, bitwise: P066's one-launch decode MoE at 33 … 64 rows P190 (×1.05 at 40–64 rows), P078's column-half split weights at 17 … 64 rows P191, mHC one CTA a chunk at 33 … 64 rows P192 (post + pre a step 4.22 → 2.71 ms at 64 rows, 2.86 → 2.18 at 48), the router / compressor pair kernel at 33 … 64 rows P193 (47 → 22 µs at 40 rows, 56 → 28 at 64); MoE at 65 … 128 rows P194 measured, off (×1.07 at 65 rows, ×0.94 at 128)
- FP8 block GEMM at 33 … 128 rows P200, bitwise: P030's kernel with token tiles of 32 / 64 rows (a weight block's tiles on adjacent CTAs, the weights read from DRAM once), the same K splits and cluster sum; taken only where measured faster (fp8.cu mid_takes: always over the base; over P031 at ≤ 64 rows with split 1 or k/split ≥ 2048, at 65 … 128 rows with k/split ≥ 3072) — −1 … −36 µs a call (dsa.qgi 148.2 → 113.7 µs at 64 rows), a verify step est. −2.5 ms at B = 8, −0.6 at B = 16, 0 at B = 4
- 4-sequence verify steps (32 rows), bitwise: the large FP8 shapes at 17 … 32 rows on P200's kernel P220 (HCA wo_a / o_proj, DSA o_proj, dense: 171.8 → 155.4 µs a site), the DSA select of 17 … 64 verify rows on P046 with 1024-key splits P221 (32 rows 0.211 → 0.101 ms) — the 32-row step 123.7 → 120.7 ms (its MoE, 64 % of it, is at the bandwidth floor)
- DSpark verify by cost P143: the round-cost table measured at B = 8 / 16 (≈ 9.6K context; B 8 R 32 / 64 129.3 / 181.7 ms, B 16 R 64 / 96 / 128 184.2 / 231.0 / 255.8, the round's rest 17.0 / 26.6) instead of extended from B = 4
- the prefill rule: a prefill kernel may accumulate in its own order instead of the decode kernels' bits, keeping the reference's rounding points, determinism, batch and chunk-size invariance within prefill and the MoE combine's slot order; it is judged by the reference gate at the noise floor (gate.py --pf: rule off → on against the reference; engine/tests/pf_rule.py lists the rule's patches), not bitwise; decode / verify / draft steps keep their bits — P210 against the reference on ko_short / en_tools / doc_long (377 positions): KL(ref‖·) 0.645 off → 0.420 on, top-1 0.777 both
- prefill HCA attention as one online softmax over a row's keys P210 (prefill rule; 16-key tiles from key 0, no 256-key chunks, partials or merge; 4 producer warps dequantizing exactly into a 4-deep ring, setmaxnreg): a 2048-row call at 0 / 131K / 524K 1.06 → 0.95 / 4.48 → 3.30 / 16.2 → 10.85 ms; deterministic, chunk / lane invariant (bitwise), its error vs fp64 the current kernel's (rms ≤ 1.04×) — a 990K-token cold prompt 522.7 s (1,894 tok/s; 0.5.0 625.8 s for 995K), the next turn at 1M 9.0 s (10.8)
- server, host side: stream pushes on a pusher thread, flushed before every long engine call; GIL switch interval 0.5 ms; the loop guard incremental; an idle scheduler waits instead of polling; KV guard snapshots every 0.5 s; server.decode_chunk (0 = off: a new prompt's chunk read in pieces of ≥ 512 rows with decode rounds between, the same output) — host work a round at B 4 / 8 / 16 0.054 / 0.102 / 0.189 → 0.036 / 0.058 / 0.103 ms (sched_round.py, a fake engine)
- /metrics: spec_decode_num_drafts counts the sequence-rounds that verified at least one draft (vLLM's definition), not every sequence-round
- tools/tp2.sh: E55_GPU_LOCK=1 takes A's and B's GPU locks before either rank starts (rank 1 alone waited for B's, so the ranks could start apart)
- bitwise (TP2): the new tree with the new patches off = 0.5.0 on every patch_check stage (16K prefill, chunks, decode, multi-row steps, DSpark drafts and confidences); 16 slots with P190–P193 + P200 on = off, the 64 / 128-row stages included; a B = 16 verify (128 rows) = each sequence's 8 rows alone, 128/128 (wide_check --seqs 16)
- tools: test_gemm_mid.py, test_hca_pf.py, pf_check.py (prefill-rule determinism, chunk and checkpoint invariance on a 139K prompt), pf_rule.py, sched_round.py, tools/ref/noise_floor.py; gate.py --pf, patch_check --pf / --wide, wide_check --seqs, sched_dspark --slots 16 / --cost-b 4,8,16, prompts.py --long; ernie_ref.py --qchunk / --rows / --key-slice for long prompts (not yet trustworthy: KL 0.249 against the default path on doc_long)
- serving (2026-11-28, bench_lite, coding item ≈9.4K context, 16 slots): decode total 71.0 / 128.1 / 183.0 / 246.8 tok/s at 1 / 4 / 8 / 16 at once; prefill by length 8K 3,907 · 32K 3,816 · 128K 3,454 · 256K 3,063 · 512K 2,506 · 990K 1,894 tok/s; server_check smoke passes, exact: greedy alone / at once / again identical, seeded sampling alone / again identical (sampled requests at once keep the distribution, not the sample path)

## 0.5.0
- copy drafts P168 (`[decode] copy`, `copy_rows` 64, `copy_match` 8; server/copy_draft.py): a request decoding alone whose reply repeats text of its history verifies the tokens that followed that text there (first copy 7 tokens, doubling while taken whole, up to 63) in place of DSpark's drafts, each row drawn as plain decoding draws it — a 1,591-token file rewritten: 92.9 → 311 tok/s, 5.4 → 39 tokens a round, tokens identical to copy off; kept rows bitwise one-row decoding's at 16 / 32 / 64 rows, also at 140K context (wide_check); logit rows 64 (+~96 MiB a rank)
- DSpark draft pass, bitwise: the sampled Markov sweep backwards on odd steps P161, q halves gathered into rows in place P162 — round B=1 54.65 → 53.98 ms, B=4 91.94 → 91.61 (P160 context rows on a side stream and P163 split sweep measured, off)
- decode: the HCA compressor back inline (P074 hca_side off; same kernels, same bits) — 1 row 31.3 → 30.9 ms, verify 5 / 16 rows 49.7 / 78.1 → 49.3 / 77.8
- decode / verify kernels, bitwise: mHC at M ≤ 32 in one wave with register-blocked partials P164 (M 1 / 16 / 32: 14.3 / 20.3 / 26.9 → 9.0 / 15.0 / 19.1 µs a call), router / compressor at M 17–32 as 64 two-warp CTAs P165
- prefill, bitwise: P100's o exchange put straight into the peer's registered receive buffer P176 (+129 MiB a rank) — 8192-row chunk at 0 2,111 → 2,094 ms (3,912 tok/s); long-context HCA attention with the K-tile gather rescheduled, from 5 key chunks P172 — chunk at 131K 3,027 → 2,850 ms, at 524K 5,247 → 5,185
- measured, not built: decode verify step's small parts (knock-outs: 8.1 ms at 5 rows vs ~4.4 floor, each gap a redesign), HCA long-context attention ‖ MoE on one GPU (2.2 % / 0.3 % — no lane overlap), CUDA graphs (no launch gap), a warp-specialized HCA long-context attention P180 (setmaxnreg, bitwise; 524K 15.72 → 16.52 ms a call, 1M 39.35 → 38.97 — off: the 2-buffer K ring in 99 KB of shared memory and the exact FP8 → bf16 K fill bound it)
- serving (./start.sh, 0.5.0): server_check smoke / tools / thinking pass; a 1,655-token file rewrite over HTTP at the default sampling 306.7 tok/s, the file exact; bench_lite decode 1 at once (8K, thinking) 54.7 → 57.3 tok/s; start 204 s with the one-time engine build (140 s), ~1 min without
- serving: HTTP port 8888 by default; /metrics has vLLM's speculative counters (spec_decode_num_drafts / _num_draft_tokens / _num_accepted_tokens, copy drafts included, the warm-up's rounds not)
- server_check: the streamed tool call passes with an empty thinking (at T 1 ERNIE may close it at once — a plain draw of the first token)
- tools: wide_check.py, sched_copy.py, round_prof.py, test_markov_back.py, test_overlap.py, zcmem.py; scheduler round cost ROUND_REST_MS 5.9 / 11.0

## 0.4.0
- prefill, bitwise equal to 0.3.0 (patch_check: 16K lanes, chunks, decode, multi-row, DSpark drafts): FP8 split chains in one CTA P133 + the shared expert's SiTU in its gate/up store P134, the shared expert sequence-parallel P136 (+504 MiB a rank), the DSA indexer's selection split over the ranks P140–141, P091 also above 65,536 candidates P142 — 8192-row chunk 2,183 → 2,113 ms at 0 (3,878 tok/s), 2,303 → 2,199 ms at 16K (3,725), 3,049 ms at 131K (2,686); decode at 9.4K 32.0 → 31.5 ms
- prefix checkpoints P146 (server.checkpoints / checkpoint_every): a prompt that leaves a slot's history part-way restores the longest checkpoint below the common prefix — a 33K turn without the last reply's reasoning: first token 9.49 → 0.19 s; bitwise a full prefill's
- DSpark: the round's verify lengths chosen together by the measured round cost P143 ([decode] verify = "cost"; "gate" = P121 alone); multi-slot rounds, penalties and KvGuard waits tested on the GPU (tokens = plain decoding's)
- serving: context 1,048,576 (server.context), a request without max_tokens gets server.max_tokens = 131,072; server_check's needle is one request with three facts (10 / 50 / 90 %) per length, exact / reuse only when named
- long context, bitwise equal (patch_check vs the 0.4.0 default): HCA prefill attention with ≥ 6 key chunks in items handed to persistent CTAs, partials merged from L2 P150; the indexer select for rows of ≥ 131,072 candidates with an exact lower bound and compact kept keys, no fp32 logits round trip P153 — 8192-row chunk at 524K ≈ 7.8 → 5.25 s; a cold 995K prompt 625.8 s (1,591 tok/s; 998,950 tokens took 960 s before), 128K 40.2 s (3,264), 512K 235 s (2,231); 1M needle ✓✓✓
- server.prefill_marks (measurement, off): each prefill chunk waited for and one [prefill] line a request — the time to first token of a cold 8K / 32K / 128K / 256K / 512K / full prompt from one long read; bench_lite --streams (decode 1 … 4 at once) and long prompts fitted by /tokenize
- tools: sched_ckpt.py, sched_dspark.py multi / cost / rate / kvwait, xfer_prof.py, xfer_trace.py (E55_COMM_TRACE), test_dsa --split / --wide, test_gemm sites at the 8192-row chunk

## 0.3.0
- prefill, bitwise equal to 0.2.1 (patch_check: 16K lanes, chunks, decode, multi-row, DSpark drafts): attention output side on the row owner by one o all-to-all + its schedule + late shared experts P100–102, FP8 prefill tiles / epilogues / chains P103–105, mHC prefill P106–107, DSA attention epilogue P110, large RDMA calls by the copy engines P131 (P132 NUMA staging: off) — 8192-row chunk 2,183 ms at 0 (3,752 tok/s; 0.2.1 2 × 1,304 ms), 2,303 ms at 16K
- decode / verify, bitwise: router / compressor halves in one launch + small-grid linears P114–115, RDMA small calls (BlueFlame posts, host sequence, small-call plan) P118–120, DSpark draft attention / Markov chain P129–130 — decode at 9.4K 32.5 → 32.0 ms, verify 4 / 8 rows 44.4 / 58.0 → 43.3 / 57.1 ms
- the server decodes by DSpark rounds ([decode] dspark, block 7, gate 0.3; logit rows slots × (block + 1)): per-round caps at max_tokens / thinking budget / loop guard / end-token drafts, confidence gate P121, verify ≤ cap − 1 drafts P122 — sched_dspark T = 0 thinking + code: tokens identical to plain greedy, kept rows' logits bitwise (447/447, 319/319)
- KV pool P125: the growing caches from one pool of 2 MiB chunks, sized at start after a warm-up of the serving paths (min MemFree − memory_free_gib, kv_pool_gib cap), requests admitted by the pool (output_reserve, memory_floor_gib watch, /health · /metrics), up to 1,048,576 tokens a request — 4 slots × 64K, chunk 8192, DSpark: engine 83.1 + draft 6.1 GiB a rank, pool 6,228 chunks = 12.16 GiB ≈ 2.89M tokens, MemFree after 15.00 / 15.16 GiB (reserve 15); bitwise (patch_check)
- tools: sched_dspark.py, kv_admit.py, test_bigxfer.py, test_comm.py probes, step_prof --lanes-env

## 0.2.1
- prefill, bitwise equal to 0.2.0 (patch_check: 16K lanes, chunks, decode, multi-row, DSpark drafts): sequence-parallel residual P094, HCA attention / pre P088–89, DSA select / attention / bmm P091–93, MoE combine P086, router / compressor from the 12-bit copy P098 — 4096-row chunk 1,562 → 1,398 ms at 0, 1,666 → 1,454 ms at 16K
- memory: embedding as vocabulary halves P095, lm_head only as the 12-bit copy P097, router / compressor only as the 12-bit copy P098 (≈ 2.2 GiB per rank); the engine frees everything on close; the server's memory check counts free pages and the measured engine size
- serve.toml chunk 8192 (was 4096): 4096 rows of prefill 1,398 → 1,304 ms at 0 (3,140 tok/s), the engine ~89 GiB a rank at 4 × 64K with DSpark
- tools: step_prof --verify / --lanes, mem_report.py, test_lin12.py; tp2.sh runs one at a time (Mac lock)

## 0.2.0
- numerics aligned to Baidu's serving (vLLM-ERNIE TP2): MoE bf16 combine, mHC decode-path mixer for every M, vLLM SiTU, routing slot order + tree sum, DSA / indexer bf16 cos/sin
- batch-1 kernels, bitwise equal to the base: FP8 GEMM P030–34, MoE P035–37, HCA P040–44, DSA P045–48, mHC P050–51
- batch-2: fused ops around FP8 GEMMs + PDL + 12-bit router/compressor + sparse logits P060–64, MoE combine / fused decode P065–66, attention / mHC P070–74, prefill lanes with async all-reduces + RDMA gather + split replicated weights + larger staging P075–79
- DSpark speculative decoding (engine + binding API; draft patches P080–83), lossless (tokens and kept-row logits equal plain decode)
- engine binding calls run without the GIL
- gate taps the mid-layer mHC state (exact isolated-layer checks); engine/tests/patch_check.py (all patches off vs on, bitwise)
- development tools: tools/agent.sh sandboxes with a GPU lock; tp2.sh E55_GPU_LOCK / E55_SYNC_FILES / E55_TREE

## 0.1.0
- first version
