# iface 1 — the fixed engine interface

The contract between the common server (`server/`, model-independent) and a model's engine binding
(`engine/tests/bind/engine.cpp`, pybind module `engine`). Every engine of this tree speaks it; the server checks the
version at start. Constants: `server/iface.py` (Python) and `engine/src/core/iface.h` (C++). The N-rank transport
behind the collectives is §4 (`engine/src/core/transport.h`). A Python stand-in that keeps every rule below without a
GPU is `engine/tests/fake_engine.py`; `server/test_sched.py` drives the real scheduler and kvguard on it.

Version rule: a change that a binding or the server must follow (a new required call, an argument, a meaning) is a new
version `iface N+1`; optional calls (marked *opt*) and extra fact / stats keys are not.

## 1. Engine calls

### 1.1 Rules — threads, paths, streams

- One thread drives the engine per rank: rank 0 the thread that called `init` (the scheduler), rank r > 0 the replay
  loop (`server/link.py`). The HTTP thread never calls the engine (it reads kvguard's snapshot).
- Three paths:
  - **M** (mirrored): a call that changes state or runs a collective. Rank 0 sends (name, positional args) to every
    other rank (`link.Mirror`) and then makes it itself; the others replay it. Positional arguments only, picklable
    values (int, float, str, bool, list, dict, None). Results are not sent back: every rank computes the same result
    (sampling keys are seed and position only).
  - **P** (peek): a rank-0 local read (`Scheduler.peek` = the engine itself) — changes nothing, no collective, may keep
    the GIL.
  - **D** (direct): `init` only — each rank with its own rank.
- Every rank makes the same M calls in the same order. A binding that adds or skips GPU work does it inside the binding
  (on every rank alike), never in rank-0 Python, or the collectives no longer pair up.
- GPU work runs on the engine stream `s` (non-blocking) and on side streams inside the engine that join `s` before the
  call returns. The binding's H2D / D2H copies and zero fills are `*Async` on `s`. No legacy-stream `cudaMemset`
  followed by a write from another stream. A call that returns host values synchronizes `s` first; `fill` may return
  before the GPU is done (`sync()` waits).
- GPU calls release the GIL (pybind `py::call_guard<py::gil_scoped_release>`).
- KV pool full: `RuntimeError("KV pool full: … slot N …")` raised with nothing changed, on every rank at the same call.
  Replay swallows it (`link.replay`); `kvguard.call` ends that request only.
- `patch_on(name)` with a name the build does not have stops the engine (patches.cc) — the server asks only names in
  `settings.patch_names()` (`Scheduler`/`main` go through `settings.patch_on(eng, name)`).

### 1.2 Calls

`ids`, `pos` [M] (positions consecutive per sequence, the first at the slot's history), `slot` [B], `ss` = seq_start
[B + 1] (row offsets, host). `kind`: §1.3.

| call → returns | meaning | path |
|---|---|---|
| `init(cfg)` → facts | cfg (`iface.cfg`): `model` checkpoint dir, `table` tensor table, `rank`, **`world`**, `head_ip`, `port` (bootstrap; the transport uses port + 1, a second ring channel port + 17: §4), `slots`, `ctx` (positions a slot holds), `max_rows` (rows a step), `logit_rows`, `pool` (P125: the server will call `kv_pool_init`), `draft` (None, or `{kind, n}` for an engine that declares its drafter's caches at init), `links` (world > 2: this rank's rails, §4), `extra` (the model's dict, `model.init_extra`, with the server's own two keys laid over it: `prefill_8bit` and `prefill_attn_fp8`, §2). facts: `iface` (= 1), `world`, `vocab`, `verify_rows` (rows of one sequence in a verify step), `drafts` (most drafts a round, 0 = no drafter) + the model's keys. A world the binding does not build for (`model.WORLDS`) fails here | D |
| `close()` | sync `s`, free the transport (RDMA proxy, QPs), NCCL, the GPU memory. Rank 0: `m.close()` (the others get `__close__`) then its own | M |
| `fill(kind, ids, pos, slot, ss, nxt)` | a step without logits. kind PROMPT (a prompt chunk) or INJECT (forced tokens). `nxt`: [the token after the chunk] or [] — one a sequence (server.prefill_pack: several prompts' chunks in one fill, each with its own) — an engine whose drafter writes a row's state at once takes it (a checkpoint after the chunk then holds the drafter's state); others ignore it | M |
| `fill_ckpt(kind, ids, pos, slot, ss, nxt, at, id)` → q | *opt*, server.checkpoint_inside: `fill` of one sequence (kind PROMPT) that also saves the slot's state at position q into checkpoint buffer `id` — q the largest point ≤ `at` the engine's state allows (e.g. a multiple of its compressor's groups), inside the fill's rows — with the bytes `ckpt_save` stores after a fill that ends at q (over what the buffer held, as `ckpt_save`). −1: no save (the point not inside the rows, no pool chunks for it, the engine's path without it) and buffer `id` empty — also when the call throws (KV pool full) | M |
| `step(kind, ids, pos, slot, ss, all_logits, rows)` → logits | a step with logits: device fp32 tensor [R, vocab] — every row (all_logits), else `rows` (step rows, any order) when not empty, else each sequence's last row. kind LAST / INJECT / DECODE / VERIFY (PROMPT: tests). Keeps each sequence's last row's draft source for `spec_begin` | M |
| `run(kind, ids, pos, slot, ss, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres)` → [B] | a step + sampling on the GPU of each sequence's last row (penalties, temperature, min_p, top-k, top-p; Philox counter `ctr` = the new token's position). kind LAST / DECODE. Per-sequence lists | M |
| `verify(ids, pos, slot, ss)` → logits · `commit(slots, keep)` | *opt*, tests: a verify step that keeps its records / keep each sequence's first `keep` rows | M |
| `reset(slot)` | empty the slot: its pool chunks back, its own checkpoints dropped, its speculative sequence gone | M |
| `pen_begin(slot, prompt)` · `pen_add(slot, toks)` | penalty state: the prompt's counts · add tokens (forced / prompt rows) | M |
| `draft_init(kind, args)` → facts | the drafter and the round loop. `kind` = `model.DRAFTER` (= cfg.draft.kind when given), `args` = `model.draft_args(S)` (the model's knobs: cost tables, gates, a draft head's path, rule thresholds — a dict). facts: `drafts` + the model's | M |
| `spec_begin(slot, temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres, draft)` → tok | the first token from the last step's logit row `lrow` (counter = its position); `draft`: the first drafts from that row's source | M |
| `spec_round(slots, draft_next, caps)` → [[tok]] | verify, accept, roll back, then (draft_next) draft the next round. `caps[i]`: the sequence emits at most caps[i] tokens (verifies ≤ caps[i] − 1 drafts; 0 = no cap); the engine's own rule may verify fewer (`spec_verified`). A sequence whose next block would pass its rows (the context's end) gets no drafts — the engine's rule | M |
| `spec_copy(slot, copy, cap, follow, draft_next)` → [tok] | P168: `copy` rows verified in place of drafts; no drafter drafts when every copied token and then `follow` (≥ 0) came out | M |
| `spec_round_copy(slots, draft_next, caps, copies)` → [[tok]] | *opt*, decode.copy_shared: `spec_round` with `copies[i]` (not empty) verified in place of sequence i's drafts, under the round's acceptance as a one-token draft distribution (greedy: plain decoding's tokens; sampled: its distribution), ≤ caps[i] − 1 of them; the round's rows ≤ logit_rows; every sequence's next drafts as `spec_round` | M |
| `spec_draft(slots)` | drafts from the kept source (after `spec_copy`) | M |
| `spec_last(slot, tok)` | the server put `tok` in place of the last token: last = tok; the drafts after it are the engine's (dropped, or drawn again) | M |
| `spec_mask(slot, mask)` | *opt*, P808 tool_grammar (the server's call grammar, `server/grammar.py`): the slot's next draw — `run`, `spec_begin` (one row), or `spec_round`'s verify rows of that sequence (n ≤ drafts + 1 rows: row j's mask after its first j drafts, the rows past n unmasked — the server's masks end at the first draft its grammar refuses, and its cap at n; it runs no `spec_copy` for it) — only among the ids whose bit is set: `mask` = bytes, n rows of ⌈vocab / 32⌉ little-endian uint32 words, bit id & 31 of word id >> 5; every other logit −inf before the draw. Used once by that draw; `b""` clears (the server sends it when a request ends with a mask unused); `reset` clears too | M |
| `spec_drafts(slot)` → [tok] · `spec_conf(slot)` → [float] | the drafts the next round verifies · their confidence logits ([] without a head; tests and tools — the server does not read them) | P |
| `spec_verified()` → [int] · `spec_stats(reset)` → dict | per sequence of the last `spec_round` / `spec_copy`, the drafts it verified · totals: rounds seqs rows verified accepted emitted ms_verify ms_accept ms_commit ms_draft (+ the model's) | P |
| `ckpt_on()` → bool · `ckpt_init(n)` | P146 on · n buffers that all slots share | P · M |
| `ckpt_save(slot, id)` → bool | the slot's state at its history into buffer `id` (over what it held, another slot's too: its chunks kept when they fit). false: the buffer is empty, the slot unchanged | M |
| `ckpt_restore(slot, id)` → q / −1 | back to the slot's own checkpoint at q; its buffers above q emptied; the drafter rolled back, the speculative sequence dropped (the server takes q below the prompt's common prefix with the history, not at it: a drafter row q − 1 written with the token at q then holds the prompt's own — the cold read's drafts). −1: going back below a shared prefix needs copies the pool has no chunks for — nothing changed (the server places again, then `reset`) | M |
| `ckpt_share(dst, id)` → q / −1 | `dst` (reset before) takes another slot's checkpoint (that slot busy or idle): the positional chunks below q mapped again, the ones q's rows fall in copied. −1: no chunks for the copies, dst left empty | M |
| `ckpt_drop(id)` | | M |
| `ckpt_need(q)` → chunks · `ckpt_chunks(id)` → chunks · `ckpt_pos(id)` · `ckpt_slot(id)` | pool chunks of one checkpoint at history q (the layout is the engine's) · chunks buffer id maps · tests | P |
| `kv_pool_init(reserve_gib, max_gib, warm)` → chunks | after `warm` (an engine with lazy allocations runs its serving paths once first) the pool takes min over every rank of (MEM_FIELD — MemAvailable unless the model names another, §4 — + the pool it holds) − reserve, at most max_gib (0: no cap). Every rank the same chunk count | M, collective |
| `kv_on` `kv_total` `kv_free` `kv_need(t)` `kv_held(s)` `kv_sole(s)` `kv_shared(q)` `kv_copies(q)` | the pool's books (kvguard): chunks in all · free · a sequence of t tokens needs · slot s holds · only s maps · a share at q maps from its holder · copies | P |
| `mem_free()` → [GiB × world] | MEM_FIELD (MemAvailable unless the model names another) of every rank — GB10's CUDA takes back page cache, so MemFree would undercount | M, collective |
| `mem_reclaim()` → GiB | *opt*: give back the memory the engine rebuilds on its next use — its cached step / drafter graphs (captured again: the same kernels, the same bits), an allocator's free blocks; outputs unchanged. Every rank at the same call. → this rank's free memory (MEM_FIELD) after − before (rank 0's; the server's [mem] line takes every rank's from the `mem_free` reads around it). The server calls it when `mem_free` reads below server.memory_floor_gib (then `mem_free` at once); without it requests wait for the memory, at most server.memory_wait_seconds | M |
| `prompt_lp(row0, targets, top)` → (lp, rank, ids, lps) | *opt*: prompt log-probabilities (`/v1/completions` echo + logprobs, prompt_logprobs — the server refuses those fields with 400 for a binding without the call). Rows row0 … row0 + len(targets) − 1 of the last step (a `fill` or `step` — the rows it read, in its order; every row's final hidden state is still there): the model's head over each row — its lm_head at its stored precision, the arithmetic the decode path's logits use — and its log-softmax. Per row i: `lp[i]` the log-probability of token `targets[i]` (−1: none → NaN), `rank[i]` that token's rank when it is among the row's top max(top, 1), else 0, `ids` / `lps` flat [n · top]: the row's `top` (0 … 20) most likely tokens and their log-probabilities, ties to the lower id. Host lists. The head runs in tiles of ≤ 128 rows and each rank keeps a record a row, never rows × vocabulary; one row gather a call puts the ranks' records together (the vocabulary's parts in rank order: the same sums on every rank). Changes no state: caches, histories, drafts and the last step's logits are as before, so a `spec_begin` after it reads the same row. The common pass: engine/src/kernels/lp/lp.h (a model's hook names its head call, its final-norm rows and its vocabulary part), the binding's piece engine/tests/bind/lp_bind.h | M, collective |
| `prompt_lp_next()` | *opt*: the next `fill` / `step` / `run` is a prompt step of a request that asks for prompt log-probabilities (the scheduler calls it right before each such step, only on an engine that has it): that step computes every row `prompt_lp` reads — for an engine whose prompt steps skip some rows' work (DeepSeek-V4.1: P4600 bounded replay runs the deep layers on a step's tail only). The same tokens, caches and logits as without it (only rows' work the step would skip is done); used by that one step | M |
| `fill_more_rows()` → R · `fill_more(n)` | *opt* (the server checks `hasattr`; R 0: not now — e.g. the engine's patch off — and the server marks nothing): `fill_more(n)` right before a `fill(PROMPT, …)` of one sequence marks it — nothing reads the slot's state at that fill's end but the slot's next call, a prompt step of that sequence alone (`fill` / `step` / `run`, not packed with others) from that end over n ≥ R rows (server: no checkpoint saved there; that request's next piece, a `decode_chunk` cut raised to n rows; a request that ends before it takes the slot back to its newest checkpoint below, `ckpt_restore`, or `reset`s it). The engine may leave out of the marked fill the work only such a step reads (DeepSeek-V4.1 P4630: layers 20 … 39 of its bounded replay — the next step's own replay of ≥ 2,541 rows reads none of it); the caches after that next step, its logits and every token are the ones without the mark. Until then the slot takes only that step (or another marked fill from the same end), `reset`, `ckpt_restore`; `ckpt_save` of it saves nothing (false, buffer emptied); any other step on it is refused as a request error (link.py REQUEST_ERRORS). Used by that one fill | P · M |
| `history(s)` · `set_history(s, n)` · `patch(name, on)` · `patch_on(name)` · `sync()` · `sync_mode(m)` · `prof()` | diagnostics, tests | P / tests |
| `info(full)` · `table()` · `taps()` · `set_taps(on)` · `spec_logits()` · `spec_pos(s)` | *opt* (the server checks `hasattr`) | P / tests |

A binding may have more calls (its tests'); the server calls only the ones above. An engine without a drafter has no
`draft_init` / `spec_*` (the server decodes plainly: `model.DRAFTS = 0`); an engine without P146 returns false from
`ckpt_on`; without P125, false from `kv_on`.

Common pieces a binding builds these calls from (header only; each binding keeps its own calls, GIL handling and
`m.def` lines): `engine/tests/bind/iface_bind.h` (cfg and facts), `engine/tests/bind/spec_bind.h` (the sampling /
speculative glue: logit rows out, the penalty state per slot behind `pen_begin` / `pen_add`, a sequence's settings,
the slots' sequences and caps of a round, `spec_copy`'s row clamp, the older seed streams, `Samp` for a `run()` that
draws with kernels/sample directly — no token changes), `engine/src/core/mem.h` (`mem_free`, `kv_pool_init`'s plain
sizing — an engine with its own rule keeps it —, `mem_reclaim`'s frame, MemAvailable read from /proc/meminfo).

Test calls by convention (never called by the server; the common tools in engine/tests look for them with `hasattr`;
a call that changes what a round drafts is made on every rank alike): `spec_rule(th, fixed, solo)` → [fixed, solo, t2,
t3, …] — P684's rule (core/spec.h `SpecRule`) set and read back: `th` = the thresholds of drafts 2, 3, … (empty:
kept), `fixed` / `solo` ≤ 0: kept (conc_prof.py `--variants th=… / fixed=N`; without the call such a variant stops
with a message); `dfl_force(v)` — an engine with two drafters: −1 its chooser, 0 / 1 every sequence on the first / the
second drafter (conc_prof.py `dfl=`; without it such a variant stops likewise); `hidden_hash(rows)` → a string, a hash
of the last step's output hidden rows (e.g. 16 hex digits of FNV-1a 64 over its final-norm rows [rows][hidden] bf16) —
pf_timeline.py prints it a chunk and compares its arms with the defaults (an arm that changes no bits prints the same
hash; without the call it runs with no bit check). An engine with two drafters adds to `spec_stats`: `pick_rounds_<d>`,
`pick_rows_<d>`, `pick_tokens_<d>` (the sequence-rounds that verified drafts, their rows and their tokens by drafter;
conc_prof.py prints its `[pick]` line when it finds `pick_rounds_mtp`, and reads the `_mtp` / `_dflash` names),
`pick_probes`, `pick_takeovers` (core/spec.h `SpecPick`).

### 1.3 Kinds

`server/iface.py`: PROMPT 0 · LAST 1 · INJECT 2 · DECODE 3 · VERIFY 4 (`core/iface.h` kPrompt …).

| kind | rows | called by the server as |
|---|---|---|
| PROMPT | a prompt chunk that is not the prompt's last rows (server.prefill_pack: several prompts' chunks) | `fill` |
| LAST | a prompt's last rows (one sequence; server.prefill_pack: several prompts' last rows, then each one's `spec_begin` from its own logit row — with server.prefill_gather_ms `draft` false, then one `spec_draft` over them) | `step` (draft rounds) · `run` (plain decoding) |
| INJECT | forced tokens: [last] + T | `step` (draft rounds) · `fill` (plain decoding) |
| DECODE | one row a sequence | `run` (plain decoding) |
| VERIFY | a verify step's rows | tests (`spec_round` verifies inside the engine) |

A kind says what the rows are; which kernels run them is the binding's table, written at the top of its engine.cpp
(e.g. GLM: `fill` → prefill kernels; `step` / `run` LAST and INJECT → prefill when one sequence of more than 16 rows,
else decode; DECODE / VERIFY → decode). The server has no row threshold of its own.
server.prefill_pack (default off; a model turns it on) packs prompts' PROMPT chunks into one `fill` and their LAST rows
into one `step` / `run` (each sequence's rows consecutive, `ss`; server.prefill_pack_rows, a model's: only prompts with
at most that many rows left join another's call — the calls change, nothing the binding sees): the binding must give every row the bits it gets in a
step of its own sequence alone, whatever rows and sequences share the step (its table by kind, not by the step's rows or
sequences — e.g. lanes or row splits that a step's total rows switch on must keep each row's bits).

### 1.4 Call order

1. Each rank: compile / load the module → `facts = eng.init(cfg_r)` (D) → `iface.check_facts(facts, world)`.
2. Rank 0: `m = link.Mirror(eng, socks)`; `model.INIT_CALLS` in order (M, no arguments) → with draft rounds
   `m.draft_init(model.DRAFTER, model.draft_args(S))` → with the pool `m.kv_pool_init(memory_free_gib, kv_pool_gib,
   True)` → `Scheduler(...)`, which calls `m.ckpt_init(n)` when `peek.ckpt_on()` and n > 0 → serving.
3. A request: placement (`ckpt_restore` / `ckpt_share` / `reset`) → (`pen_begin`) → `fill(PROMPT, …)` chunks
   (`ckpt_save` at the planned points; server.checkpoint_inside: `fill_ckpt` for a fill a planned point lies inside;
   *opt* `fill_more` right before a fill whose end only that request's next piece reads; server.prefill_pack: several requests' chunks in one `fill`, their last rows in one `step` / `run` — with
   server.prefill_gather_ms the prompts arriving together, their `spec_begin`s without drafts and then one
   `spec_draft`) → draft rounds: `step(LAST, …)` + `spec_begin`; plain: `run(LAST, …)` → rounds
   (`spec_round` / `spec_copy` / `run(DECODE, …)`); a forced token: `spec_last`; forced tool-call tokens: `step(INJECT)`
   + `spec_begin` (draft rounds) or `fill(INJECT)` (plain). LRU: `ckpt_drop`. Every 5 s: `mem_free` (below the floor:
   `mem_reclaim`, then `mem_free` again). server.pool_full "preempt": a preempted request's slot goes back to its
   newest checkpoint (`ckpt_restore`) and the request is placed again later as a new prompt (its prompt + the reply so
   far) — the same calls as any request.
4. Stop: rank 0 `m.close()` → every rank `eng.close()` (a close that hangs > 20 s exits the process).

## 2. Model hooks (`models/<m>/`, read by the common files)

| file | what |
|---|---|
| `plus.toml` | names: short (C++ namespace, metric prefix), env prefix, project label, served name, checkpoint folder, image, container; *opt* stem (the public name stem: owned_by `<stem>-engine`, `.<stem>-download`, helper / dev containers, locks; default short); *opt* build_skip (common sources the build leaves out: ext.engine_sources); tree only: common pin, overrides, omit |
| `server/model.py` | NAME, MAX_CONTEXT, WORLDS (a tuple: the worlds — rank counts, §3 — the engine builds for: (2,) for a pair engine — `cluster.world`'s default —, (4,) for an engine built for a ring of four; the server refuses to start on a `cluster.world` that is not in it, `./start.sh check` names it, and init fails), DRAFTS (drafts a round at most: the server sizes the round loop by it — cfg.draft.n, the logit rows slots × (DRAFTS + 1), the cache rows a round reserves — so an engine with two drafters gives the longer round's, e.g. GLM-5.3: 7 with its second drafter of block 8 beside a chain of 5), DRAFTER, VERIFY_ROWS, *opt* STEP_ROWS (the most rows the engine's verify step takes over all its sequences, e.g. a decode-kind kernel's cap: the start stops when the logit rows — slots × (DRAFTS + 1), decode.copy_rows — pass it, naming the slots that fit; none = not checked), PROB_DRAFTS, INIT_CALLS; `draft_args(S)` → draft_init's args (read by the binding; by convention `th` = [t2, t3, …], `fixed`, `solo`: P684's rule, core/spec.h `SpecRule` — `XX_SPEC_TH` wins over `th` — and a second drafter's own knobs as a sub-dict under its name, e.g. GLM-5.3 `"dflash": {"fixed": n, "th": […]}`; a model whose draft_args hands the engine P805's round-cost table builds it with the common `server/dspark_cost.py`: lerp, round_cost, rmax_of, check_verify, verify_note); `init_extra(S)` → cfg.extra; *opt* CKPT_ALIGN (default 1: none; the scheduler cuts a prompt at multiples of it — a chunk's end and a server.decode_chunk piece at the largest multiple not past the cut (kept as it is when none lies past the chunk's start), planned checkpoint points rounded down, and with P146 the prompt-end checkpoint at the largest multiple ≤ len − 1, the 1 … CKPT_ALIGN rows after it the LAST step — so a restored prefix and a fresh read split the same row groups; a read may still start at any position (a continued history) and a prompt ends anywhere: the engine still takes a call that starts or ends inside a group; e.g. GLM-5.3: 2, its prompt attention runs rows 2k, 2k + 1 as a pair); *opt* CKPT_AT_LCP (default False; True: a request may restore a slot's checkpoint AT the common prefix of that slot's history and its prompt, not only below it — for a model whose caches at a position hold nothing of the token there (no drafter row that reads the next token, as an MTP layer's does), e.g. DeepSeek-V4.1: its generation prompt ends in "<think>", which the next turn renders as "</think>", so the prompt-end checkpoint sits exactly at that common prefix); *opt* CHUNK_BIG (default 0: off; prompt chunks of up to this many rows in place of server.chunk, cut at CKPT_ALIGN like any chunk — a prompt chunk (`fill(PROMPT, …)`; without P146 a prompt's LAST step too) then carries more rows than init's `max_rows`, which stays max(server.chunk, logit rows): the engine runs such a chunk as one step when its memory allows, else as steps of server.chunk, the guaranteed size); *opt* PREFILL_8BIT (default (): none; the 8-bit prompt-chunk forms the engine has, a tuple of "int8" / "fp8" — what serve.toml `server.prefill_8bit` may be set to beside its default "off": a form the model does not list stops the start; the server hands the setting to init on every rank as cfg.extra["prefill_8bit"], a str, and the engine then runs its prompt chunks with 8-bit weights and activations of that form — "off", or no key as in the tests' init: as the weights are stored; lossy: the prompt's numbers — its KV, the first token — are not the stored format's, while the reply's tokens — decode, verify, drafts — are computed as before); *opt* PREFILL_ATTN_FP8 (default False; True lets serve.toml `server.prefill_attn_fp8` — default false — be set, else a true setting stops the start; handed to init as cfg.extra["prefill_attn_fp8"], a bool (a binding that reads cfg through engine/tests/bind/iface_bind.h gets every extra value as its str: "True" / "False"): the engine then runs its prompt chunks' attention over an FP8 KV cache with the query and the softmax weights as FP8 too; lossy as PREFILL_8BIT's forms, the reply's tokens as before; these two are the only keys the common serve.toml marks lossy — off there, the model's opt-in: it offers a form here and may make it its default in serve.model.toml, stating its measured loss and gain beside it, and the operator's layers override it as any key); memory: ENGINE_GIB, CHUNK_GIB, TOKEN_BYTES, SLOT_BYTES, MEM_GROUPS, `engine_gib(chunk, rank)`, NEED_MEM_GIB; downloads: VARIANTS, SHARED, WEIGHT_GLOBS; checks (checks/server_check.py): MEDIA, IMAGE_ROWS, *opt* MAX_MEDIA_TOKENS (server.max_media_tokens' default: a request's image / video tokens at most; none = no cap), THINK_OFF, REUSE_SHORT, *opt* ANSWER_FRAME (a plain answer's hidden framing tokens beside its text and end token; default 0); tests (engine/tests): PROMPTS_FALLBACK, DRAFT_PREFIXES, CHAT_THINKING, *opt* PATCH_FIXED (patch_screen.py: the patches it does not flip in-process, name → why; default none); *opt* SCREEN_DRAFTS (its c 1 / c 4 drafts a sequence); *opt* PROF_GROUPS ((group, (stage name prefix, …)), …: step_prof's group profile, engine/tests/group_prof.py — the first group with a matching prefix, `other` when none; a plan collective's stage name is `<op> coll`; without the hook a stage's group is its name up to the first `.`); *opt* LANES_ENV (the key after `XX_` of the prefill lanes variable step_prof `--lanes` sets; default PF_LANES); *opt* DRAFTS_RANGE (lo, hi): the drafts a round as a setting (serve.model.toml `[decode] drafts`, default DRAFTS; draft_args reads it); *opt* EXTRA_FILES (control.py: files from another repo beside the checkpoint — fetched and sha256-checked with it, mounted read-only at `<mount>/<file>`, named in `XX_<env>`, `<patch>` off on a node without it); *opt* `download_extra(S)` → [(repo, revision, file, dest relative to the checkpoint folder, sha256 or None)] (control.py: files a setting asks for inside the checkpoint folder, e.g. an option's adapter — `./start.sh download` fetches them in the image as it fetches the checkpoint, on the node(s) with its weight files (`cluster.weights_on`), sha256-checked (None: present is enough), kept when already there; [] = none, no line), `download_rank(ctl, args)` → exit code (control.py: `./start.sh download` of a model whose nodes each hold only their rank's part, `cluster.weights_on "rank"` — the model's own fetch, cut and placing with the launcher's Ctl; args = the words after `download`; no hook: the launcher says the parts are cut by the model's split tool); *opt* `verify_note(S)` → the start line's words for how a round's drafts are verified (else "every one verified"); *opt* `wrap(eng, rank, S)` → what each rank's engine calls go to (rank 0 through link.Mirror, the others replayed; made after init in the same order on every rank; forwards every other call to eng — e.g. a vision tower with its own collectives); *opt* MEM_FIELD (the /proc/meminfo field the start check reads and the engine's `mem_free` returns; default MemAvailable (server/main.py) — every engine's `mem_free` / `kv_pool_init` reads it; name another only for an engine whose pool is sized by that field: kvguard's lines, /health's key and the metric name follow it); *opt* `metrics(sched)` → more /metrics lines (the scheduler's counters under the model's own names, e.g. an earlier release's: `sched.kstats` drafter rounds by (sequences, deepest verified), `sched.ck_evicted`, the checkpoints) |
| `server/media.py` | *opt*: image / video inputs (a media URL through the common `server/mediaurl.py` `get`: data: URLs always, http(s) only with serve.toml `server.fetch_urls` — public addresses, redirects checked, a deadline and a size cap the model passes; `Media.items(parts[, max_tokens])` — max_tokens when its signature names it: the request's cap, server.max_media_tokens, refused from the media's headers before decoding (chat.media_items; the HTTP front checks the expanded plan's rows in any case), `feed(eng, plan, c0, c1[, slot])` — slot when its signature names it); *opt* `release(item)`: an item whose prompt rows are all fed lets go of its payload (without it the frame's rule, scheduler._release: every attribute holding a buffer — numpy array, torch tensor, bytes — set to None; digests, grids and the plan's spans stay for prefix reuse); *opt* `idle(eng, budget_s)` → work left: the scheduler loop's gap, once a pass after its steps (e.g. a tower in slices on every rank through eng; feed finishes the rest); *opt* `place(eng, slot, plan)`: a request took the slot (its caches continued / restored / shared / reset), before its first chunk — plan = its prompt's media plan or None: the slot's media state set, or cleared for a prompt without media |
| `server/chat_model.py` + `server/proto/` | the model's part of the common chat frame (`server/chat.py`, `proto/render.py`, `proto/stream.py`): template markers THINK, THINK_END, CALLS, CALLS_END, CALL, CALL_END, GRAMMAR, KNOWN_ROLES, KWARGS, MSG_STARTS; `prepare_message(m)` (a content may be a list of parts: the template's content format "openai"; *opt* CONTENT_FORMAT — "auto" by default = detected from the template as vLLM detects it, or "openai" / "string": vLLM's `--chat-template-content-format`); EFFORT_LEVEL, EFFORT_DEFAULT, OFF_CLOSES_THINK, `template_vars(thinking, level)`, `tool_kwargs(body, kw)`; a `Parser` class of its own (*opt* a `stream=` argument: whether the reply streams; `feed(ids, final)` gets the finish reason as final — "length" for a reply cut off) or `parse_call(parser, body)` for the common BlockParser; `proto/` the template file (and its license); a protocol several models of one family share lives once in the common `server/proto/<family>.py` (e.g. `glm47`: GLM-5.3, GLM-5.3-Flash) and the model's `chat_model.py` imports its names. A protocol that is not a Jinja template (e.g. the checkpoint's own Python encoder): `Chat` (replaces the Jinja Chat: render → .reasoning, encode_chat, force_ids, encode / decode, template_kwargs, tok, eos, think_end, call / call_end, msg_start, defaults; *opt* think_open / think_other: a reply that opens its own blocks — the scheduler counts the thinking budget and loop guard only inside think_open's blocks, a think_other block ends the thinking; *opt* call_grammar(tools, named, one, auto) → an xgrammar structural tag of the reply's calls from the call's first token (force_ids' first; auto: one call the model opened, for tool_choice auto) and grammar_vocab() → (each token id's bytes, the end ids): P808 tool_grammar, with xgrammar in the image and the engine's `spec_mask`), with its own `normalize_messages` / `normalize_tools` and `TemplateError`; thinking_mode, Detok and Parser stay the frame's (the marker names above are still read by proto/render.py) |
| `serve.model.toml` | the model's defaults over the common `serve.toml` (same keys keep their type; the model may add keys and sections) and its aliases of operator keys (`[alias]`: "old.key" = "new.key", read in serve.local.toml, the environment and --set; the new key may be a patch, "patches.<name>", for an old server switch that is a patch now). Order: serve.toml < serve.model.toml < serve.local.toml < env < --set |
| `engine/tests/patch_check_model.py` | *opt*: the model's part of the common engine/tests/patch_check.py (its docstring): args(ap), patches(a, cur) → XX_PATCHES, loaded(E, a, say) → checks + {key: tensor} saved first, shape(a) over SHAPE (init slots / ctx / logit_rows / draft, the stages' sizes, r5 / r16's kind), stages(a, S) (common stage names and its own f(R)), comparable(res, ref, path, say) (--cmp refusal); without it the common stages as they are |
| `engine/src/model/tune_table.h` | *opt*: the model's same-bit schedule picks per shape (core/tune.h, patch P900 tune): its linear / GEMM calls (`PLUS_TUNE_CALL`) and the rows `tools/tune.py` writes (`PLUS_TUNE`); none = every family's rule |
| `engine/src/model/consts.h` | *opt*: the model's part of core/common.h (included at its end, namespace PLUS_NS): config.json's constants, weight formats, number formats, matrix descriptors |
| `engine/` | the binding (§1), the kind table (§1.3), the model's kernels, patches.def — with every patch name the common code it builds reads (e.g. kernels/linear: lin_pair, lin_small, lin_small2, lin_small64, lin_pdl, lin_pdl_async, lin_pack12, lin12_prefill, gemm_tune, lin_split_pf, lin_parts; core/comm + kernels/comm: rdma_ar, ar_lanes, rdma_gather, ar_pdl, ar_staging, ar_bf_post, ar_host_seq, ar_plan, rdma_ce, rdma_replay_seq (core/step + core/comm too); a model without the path: the entry off) |

## 3. Ranks

`world` = ranks of one engine (cfg.world; the server's `cluster.world`, default 2). Rank order = `cluster.nodes`
order; rank 0 is the head (HTTP, scheduler), every other rank replays. The command link: rank 0 connects to every rank
(`link.connect_all`; world 2 on the CX7 address, world > 2 on `cluster.node_addrs` / the workers' ssh hosts — the head
has no cable to the ranks across a ring), `Mirror` sends each call once per rank, any rank gone stops all. `mem_free`
returns world values.
The common C++ takes world from `Comm::world()` (no `2`, `1 − rank` or `/ 2` in core): SP and lanes split rows in
world parts, the position-split cache splits by world, the tensor table's TP rules divide by world. A model's code keeps
its own world-2 assumptions until it lists more in `model.WORLDS`.

## 4. Transport (`engine/src/core/transport.h`)

`Comm` (core/comm.h, `Comm(const Topo&, staging = 0, channels = 1)`; staging: P079's bf16 elements a call, 0 = 32 MiB;
channels: the ring's channels, below) runs every collective either on NCCL or on a `Transport` (P001 rdma_ar on).
Its constructor picks: world 2 → `RdmaAR` (kernels/comm/rdma_ar.h, "pair": the pair's two rails, unchanged; NCCL as
the patch-off path); world > 2 → `RingRdma` (`make_ring_transport`, kernels/comm/ring.{h,cu}, "ring") and **no NCCL**
(the ranks across the ring have no cable, NCCL cannot connect them): P001 must be on (else the start stops), every
collective — barrier and the flat gathers included — goes over the ring; gathers the ring does not take (not 16-byte
aligned, a row wider than its staging) go through scratch copies, a reduce-scatter whose part is not a multiple of 16
bytes through the all-reduce — the same bytes and sums. Bootstrap: world 2 — the other rank connects to head_ip:port
for the NCCL id; world > 2 — a rendezvous (rank 0 listens on every address at port, each rank connects to its own
head_ip: the head's address it routes to, `XX_HEAD_IP` per rank from the launcher; rank 0 answers when all world − 1
are in), then the ring's own bootstrap with the neighbours on the cables (port + 1). Both bootstraps wait
`XX_BOOT_TIMEOUT_S` (900 s) on either side: rank 0 for the others to connect, a worker retrying until the head listens.

- `Topo`: world, rank, head_ip, port (above; a transport bootstraps on port + 1), `next` / `prev` neighbours (ring
  order r ± 1 mod world; their rails: hca, gid_index, ip, peer_ip). Pairs
  (0, 1) (2, 3) share a pair cable; ranks across the ring (A–C, B–D) are reached through a neighbour. `links` string
  (cfg / tests `XX_LINKS`): `next=<hca>/<ip>/<peer_ip>[/<gid>]+<hca>/…;prev=…`, rails in order.
- Calls (every rank, same order, stream-ordered, one in flight per transport, graph-capturable once warm):
  `all_reduce_bf16(buf, n, s)` · `all_reduce_f32(buf, n, s)` · `reduce_scatter_bf16(buf, n, s)` (buf [world·n]; rank r
  ends with the sum in [r·n, (r+1)·n)) · `all_gather(pieces, np, M, s, bg)` (rank r's piece of row m lands at
  dst + m·dst_ld + off + r·stride on every rank) · zero-copy `zc_alloc` / `put_ready` / `put_ok` / `put` (ZcPut.to =
  the receiving rank) *opt* · `exchange_rows(pieces, np, M, s, bg)` *opt* (the default is `all_gather` itself: a
  transport without it changes nothing) — all_gather's rows in world parts of ⌈M / world⌉ rows (the rows rank k owns,
  `Lanes::part`); a rank's pieces of part k's rows go to rank k only, so rank k's own rows end as all_gather leaves
  them and its other rows are not written (ring: P709's reduce-scatter post, placed; `Comm::exchange_rows`, the frame's
  `PColl::xchg`) · `all_to_all(pieces, np, M, s, bg)` *opt* (`has_all_to_all()`) · `all_reduce_add_norm(ArNorm, s)`
  *opt* (`has_add_norm()`, `post_dst(PostDst*)`) — both below; the defaults answer false, so a transport without them
  changes nothing.
- Sums: fp32 adds in rank order, one rounding (bf16(fp32 sum)) — every rank the same bits; world 2 = today's
  bf16(float(a) + float(b)). Gathers and puts move bytes unchanged. None of the additions below changes a sum or a
  byte: a reduce's adds are its ring's rank-order fp32 adds whatever the channels (the reduces stay on channel 0) and
  in the nap form (the same posts, the same sum); `all_reduce_add_norm` gives the bits of `all_reduce_*` followed by
  `add_rmsnorm`; `all_to_all`, `exchange_rows` and the gathers place bytes.
- Buffers: 16-byte aligned; `max_elems()` bf16 elements a call (Comm splits larger ones); host staging / registered
  memory is the transport's own.
- Row gathers with several pieces: a call takes np ≤ `kAgMaxPieces` (5) pieces (`AgPiece`: src, dst, src_ld, dst_ld,
  off, stride, width — bytes) of the same M rows; a row's pieces travel packed as one row of W = Σ width bytes, so
  several buffers' rows cost one call. The ring posts as many rows as its staging holds (a larger M: several posts); a
  row wider than the staging, or an address / stride / offset / width that is no multiple of 16, goes through Comm's
  scratch form (rows of W rounded up to 16 bytes, gathered in column chunks the staging holds, then copied to their
  places — the same bytes). The frame (core/program): a `PColl::kGather` op's `pieces` fills at most `kAgMaxPieces`;
  the SP gather after a run of SP ops takes one piece a buffer (width = its row bytes, this rank's part of the lane's
  rows) and issues the buffers `kAgMaxPieces` a call — a sixth buffer starts a second call with its own ticket.
- `Comm::all_to_all(pieces, np, M, s)` (+ `_async`) — the head-keyed exchange: np ≤ `kA2aMaxPieces` (4) pieces
  (`A2aPiece`: src, dst, src_ld, src_k, dst_ld, dst_k, width — bytes) of rows [M]. This rank's rows for rank k, at
  src + k·src_k + m·src_ld, land on rank k at dst + r·dst_k + m·dst_ld (r = the sending rank, on rank k's own dst):
  rank k ends with every rank's part k (e.g. a position-split attention's partial results at the rank that owns the
  heads); a rank's own part is copied src → dst too unless it is there already. Bytes moved, no arithmetic. The ring
  has it: addresses, strides and widths multiples of 16, any M below 4 GiB a peer a call — one post when the world
  parts fit its staging, else pipelined pieces; with P709 on at world 3 / 4 a part travels to its rank only, else as
  all-exchange posts (more bytes on the links, the same result). World 2: Comm does it itself — a row gather of the
  peer's part and a copy of the own part (an own part already in place is not supported there: the call stops).
  World > 2 on a transport without it: the call stops.
- `Comm::all_reduce_add_norm(ArNorm, s)` (+ `_async`, `part` given) — an all-reduce fused with the residual add and the
  next RMSNorm. `ArNorm` (core/transport.h): rows m < M of H elements (H a multiple of 256, ≤ 8192; of 512 with y8),
  leading dimensions in elements (y8: bytes), rows and addresses 16-byte aligned — `part` (this rank's partial rows,
  fp32 or bf16 by `f32`), `res` → `res_out` (may be `res`; null: not written), `w`, `eps`, `y`, optional `y8` + `ys`
  (both or neither), `rule`.
  - S = the partials' sum in rank order (fp32 adds; bf16 partials: rounded to bf16 once — `all_reduce_bf16`'s bits;
    fp32 partials: kept fp32 — `all_reduce_f32`'s); h = bf16(float(res) + S); y = the norm of h by `ArNorm::Rule`:
    `kTwice` (the default) bf16(float(bf16(h · rstd)) · float(w)), rstd = 1 / sqrt(ss / H + eps) with IEEE division
    and square root; `kOnce` bf16((h · rstd) · float(w)) in fp32, rstd = rsqrtf(ss / H + eps) — for a model whose own
    norm rounds once. The rule is the model's numerics, not a patch. ss = Σ h² in a fixed order a row, whatever M
    (batch-invariant).
  - `y8` / `ys`: y also as the W8A8 operand of the next FP8-block GEMM — e4m3 a 1 × 128 group, fp32 scale amax / 448:
    the bytes that GEMM's own activation quantization writes from y (a consumer, or a gather, takes them in place of
    bf16 y).
  - `add_rmsnorm(ArNorm, s)` (kernels/comm/ring.h, defined in ring.cu: a build that calls it builds that file): the
    same add + norm without a collective — `part` = S itself (null: h = res) — and the same bits a row as the fused
    call, so `all_reduce_*` + `add_rmsnorm` and the fused call are interchangeable (a model's patch picks: e.g.
    GLM-5.3 P711).
  - The ring has the fused call (one kernel); world 2: Comm runs the all-reduce on a copy, then `add_rmsnorm`.
  - Posted partials (`part` null, when `Comm::post_dst(&d)` is true: the ring): a producer kernel writes this rank's
    rows, packed [M][H], at `PostDst::at()` — the transport's send buffer of its next call — and no copy-in runs. The
    producer runs on the call's stream after the transport's previous call and before this one, with no other
    collective of that transport between them; Comm stops a posted call while an asynchronous ticket of the reduces'
    channel is outstanding; the rows fit one call's staging (`PostDst::cap`); there is no `_async` form and none at
    world 2.
- Channels (world > 2; `Comm(topo, staging, 2)` — the model's choice, e.g. GLM-5.3's patch P714 comm2: core reads no
  patch for it; world 2: one channel whatever is asked): a second ring (channel 1) with its own registered region,
  queue pairs, sequence numbers, proxy thread and high-priority comm stream. Channel 1 carries every gather —
  `all_gather_rows`, `exchange_rows`, the flat `all_gather_bf16` / `_f32`, `all_to_all`; channel 0 keeps the reduces —
  `all_reduce_*`, `reduce_scatter_bf16`, `all_reduce_add_norm`, `barrier`. A gather then never waits in the FIFO
  behind an unrelated reduce. Calls of one channel keep their issue order; between channels the caller orders by
  joins (the frame joins a ticket before any call that touches its rows), and a plain call goes behind outstanding
  tickets of its own channel only. With P709 on, channel 1's rails are the mirror of channel 0's — toward next the
  last rail, toward prev rail 0: the two RDMA functions channel 0 leaves idle. A channel's one-kernel calls take at
  most 24 blocks (48 / channels), so both channels' waiting grids can be resident at once. `Comm::channels()`;
  tests: `Comm::route(1 | 2)`.
- The nap form of large calls (`ring_nap(from_bytes)`, kernels/comm/ring.h; 0 = off, the default; a model's patch
  calls it with its threshold, e.g. GLM-5.3 P715 with 1 MiB — common code reads no patch name; every ring of the
  process, every rank the same value, changed only with no collective in flight): a reduce-scatter (with P709's
  reduce-scatter post) or an all-gather whose post is at least from_bytes runs as a copy + post kernel, a one-warp
  wait kernel (it polls the arrival flags, sleeping between polls, and rings the next piece's doorbell) and a sum /
  placement kernel, in place of one kernel whose blocks stay on the SMs while the NIC moves the bytes — an op running
  beside the call keeps those SMs. The posts, pieces, flags, sequence numbers and flow-control order are the
  one-kernel form's: the same bytes and sums. Its copy / sum grid: `XX_RING_NAP_BLOCKS` (16, in 1024-thread units) ×
  `XX_RING_NAP_THREADS` (1024). `all_to_all`, `exchange_rows`, the all-reduces and `all_reduce_add_norm` keep their
  one-kernel forms.
- Links (world > 2): the launcher (server/control.py `link_ring`, settings.py `ifaces` / `routes` / `ring_rails` /
  `ring_links`) lists every node's RDMA interfaces, takes a cable = the subnets two neighbours share (rail k = the k-th
  subnet at both ends), checks each route on its node, and passes each rank its `XX_LINKS`. Ring staging: 3 slots ×
  world × the call's bytes (Comm: 8 MiB, P079 32 MiB → world 4: 96 / 384 MiB of pinned host memory a rank). Proxy core:
  `XX_RING_CPU` (serve.toml `cluster.proxy_cpu`).
- What the additions cost. A second channel: its own region, 3 slots × world × min(8 MiB, the first channel's bytes a
  call) (`XX_RING2_STAGING_MB` overrides; world 4: + 96 MiB of pinned host memory a rank); a second proxy thread on
  another core (`XX_RING_CPU2`, else the highest-capacity CPU that is not channel 0's); its bootstrap on port + 17
  (the channel's own port = port + 16, + 1 as every ring). The launcher (server/control.py) counts both ring ports at
  world > 2, whether or not the engine opens the second channel: `./start.sh check` (no server running) wants port + 1
  and port + 17 free on every rank, and a stop looks for listeners on both among its leftovers. The nap form takes no
  memory: a call is 3 launches (an all-gather) or 1 + 2 a piece (a reduce-scatter) in place of one.
  `all_reduce_add_norm` and `all_to_all` use the ring's staging as any call does; world 2's `all_reduce_add_norm`
  copies the partial rows into Comm's scratch buffer first.
- N-way helpers for a model's position-split attention (core/split.h, host + device, unit-tested): `PosSplit` (block b
  on rank b % world, local rows packed; world 2 × 256 = GLM's MLA split), `lse_weights` / `lse_mix` / `lse_total`
  (partial results merged in rank order without FMA; world 2 = GLM's k_merge bits), `topk_key` (score desc, position
  asc) and `merged_rank` (an entry's place in the merge of N sorted candidate lists).
