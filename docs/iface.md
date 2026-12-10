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
| `init(cfg)` → facts | cfg (`iface.cfg`): `model` checkpoint dir, `table` tensor table, `rank`, **`world`**, `head_ip`, `port` (bootstrap; the transport uses port + 1), `slots`, `ctx` (positions a slot holds), `max_rows` (rows a step), `logit_rows`, `pool` (P125: the server will call `kv_pool_init`), `draft` (None, or `{kind, n}` for an engine that declares its drafter's caches at init), `links` (world > 2: this rank's rails, §4), `extra` (the model's dict, `model.init_extra`). facts: `iface` (= 1), `world`, `vocab`, `verify_rows` (rows of one sequence in a verify step), `drafts` (most drafts a round, 0 = no drafter) + the model's keys. A world the binding does not build for (`model.WORLDS`) fails here | D |
| `close()` | sync `s`, free the transport (RDMA proxy, QPs), NCCL, the GPU memory. Rank 0: `m.close()` (the others get `__close__`) then its own | M |
| `fill(kind, ids, pos, slot, ss, nxt)` | a step without logits. kind PROMPT (a prompt chunk) or INJECT (forced tokens). `nxt`: [the token after the chunk] or [] — an engine whose drafter writes a row's state at once takes it (a checkpoint after the chunk then holds the drafter's state); others ignore it | M |
| `step(kind, ids, pos, slot, ss, all_logits, rows)` → logits | a step with logits: device fp32 tensor [R, vocab] — every row (all_logits), else `rows` (step rows, any order) when not empty, else each sequence's last row. kind LAST / INJECT / DECODE / VERIFY (PROMPT: tests). Keeps each sequence's last row's draft source for `spec_begin` | M |
| `run(kind, ids, pos, slot, ss, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres)` → [B] | a step + sampling on the GPU of each sequence's last row (penalties, temperature, min_p, top-k, top-p; Philox counter `ctr` = the new token's position). kind LAST / DECODE. Per-sequence lists | M |
| `verify(ids, pos, slot, ss)` → logits · `commit(slots, keep)` | *opt*, tests: a verify step that keeps its records / keep each sequence's first `keep` rows | M |
| `reset(slot)` | empty the slot: its pool chunks back, its own checkpoints dropped, its speculative sequence gone | M |
| `pen_begin(slot, prompt)` · `pen_add(slot, toks)` | penalty state: the prompt's counts · add tokens (forced / prompt rows) | M |
| `draft_init(kind, args)` → facts | the drafter and the round loop. `kind` = `model.DRAFTER` (= cfg.draft.kind when given), `args` = `model.draft_args(S)` (the model's knobs: cost tables, gates, a draft head's path, rule thresholds — a dict). facts: `drafts` + the model's | M |
| `spec_begin(slot, temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres, draft)` → tok | the first token from the last step's logit row `lrow` (counter = its position); `draft`: the first drafts from that row's source | M |
| `spec_round(slots, draft_next, caps)` → [[tok]] | verify, accept, roll back, then (draft_next) draft the next round. `caps[i]`: the sequence emits at most caps[i] tokens (verifies ≤ caps[i] − 1 drafts; 0 = no cap); the engine's own rule may verify fewer (`spec_verified`). A sequence whose next block would pass its rows (the context's end) gets no drafts — the engine's rule | M |
| `spec_copy(slot, copy, cap, follow, draft_next)` → [tok] | P168: `copy` rows verified in place of drafts; no drafter drafts when every copied token and then `follow` (≥ 0) came out | M |
| `spec_draft(slots)` | drafts from the kept source (after `spec_copy`) | M |
| `spec_last(slot, tok)` | the server put `tok` in place of the last token: last = tok; the drafts after it are the engine's (dropped, or drawn again) | M |
| `spec_mask(slot, mask)` | *opt*, P808 tool_grammar (the server's call grammar, `server/grammar.py`): the slot's next draw — `run`, `spec_begin` (one row), or `spec_round`'s verify rows of that sequence (n ≤ drafts + 1 rows: row j's mask after its first j drafts, the rows past n unmasked — the server's masks end at the first draft its grammar refuses, and its cap at n; it runs no `spec_copy` for it) — only among the ids whose bit is set: `mask` = bytes, n rows of ⌈vocab / 32⌉ little-endian uint32 words, bit id & 31 of word id >> 5; every other logit −inf before the draw. Used once by that draw; `b""` clears (the server sends it when a request ends with a mask unused); `reset` clears too | M |
| `spec_drafts(slot)` → [tok] · `spec_conf(slot)` → [float] | the drafts the next round verifies · their confidence logits ([] without a head) | P |
| `spec_verified()` → [int] · `spec_stats(reset)` → dict | per sequence of the last `spec_round` / `spec_copy`, the drafts it verified · totals: rounds seqs rows verified accepted emitted ms_verify ms_accept ms_commit ms_draft (+ the model's) | P |
| `ckpt_on()` → bool · `ckpt_init(n)` | P146 on · n buffers that all slots share | P · M |
| `ckpt_save(slot, id)` → bool | the slot's state at its history into buffer `id` (over what it held, another slot's too: its chunks kept when they fit). false: the buffer is empty, the slot unchanged | M |
| `ckpt_restore(slot, id)` → q / −1 | back to the slot's own checkpoint at q; its buffers above q emptied; the drafter rolled back, the speculative sequence dropped (the server takes q below the prompt's common prefix with the history, not at it: a drafter row q − 1 written with the token at q then holds the prompt's own — the cold read's drafts). −1: going back below a shared prefix needs copies the pool has no chunks for — nothing changed (the server places again, then `reset`) | M |
| `ckpt_share(dst, id)` → q / −1 | `dst` (reset before) takes another slot's checkpoint: the positional chunks below q mapped again, the ones q's rows fall in copied. −1: no chunks for the copies, dst left empty | M |
| `ckpt_drop(id)` | | M |
| `ckpt_need(q)` → chunks · `ckpt_chunks(id)` → chunks · `ckpt_pos(id)` · `ckpt_slot(id)` | pool chunks of one checkpoint at history q (the layout is the engine's) · chunks buffer id maps · tests | P |
| `kv_pool_init(reserve_gib, max_gib, warm)` → chunks | after `warm` (an engine with lazy allocations runs its serving paths once first) the pool takes min over every rank of (MemFree + the pool it holds) − reserve, at most max_gib (0: no cap). Every rank the same chunk count | M, collective |
| `kv_on` `kv_total` `kv_free` `kv_need(t)` `kv_held(s)` `kv_sole(s)` `kv_shared(q)` `kv_copies(q)` | the pool's books (kvguard): chunks in all · free · a sequence of t tokens needs · slot s holds · only s maps · a share at q maps from its holder · copies | P |
| `mem_free()` → [GiB × world] | MemFree of every rank | M, collective |
| `mem_reclaim()` → GiB | *opt*: give back the memory the engine rebuilds on its next use — its cached step / drafter graphs (captured again: the same kernels, the same bits), an allocator's free blocks; outputs unchanged. Every rank at the same call. → this rank's free memory (MEM_FIELD) after − before (rank 0's; the server's [mem] line takes every rank's from the `mem_free` reads around it). The server calls it when `mem_free` reads below server.memory_floor_gib (then `mem_free` at once); without it requests wait for the memory, at most server.memory_wait_seconds | M |
| `history(s)` · `set_history(s, n)` · `patch(name, on)` · `patch_on(name)` · `sync()` · `sync_mode(m)` · `prof()` | diagnostics, tests | P / tests |
| `info(full)` · `table()` · `taps()` · `set_taps(on)` · `spec_logits()` · `spec_pos(s)` | *opt* (the server checks `hasattr`) | P / tests |

A binding may have more calls (its tests'); the server calls only the ones above. An engine without a drafter has no
`draft_init` / `spec_*` (the server decodes plainly: `model.DRAFTS = 0`); an engine without P146 returns false from
`ckpt_on`; without P125, false from `kv_on`.

### 1.3 Kinds

`server/iface.py`: PROMPT 0 · LAST 1 · INJECT 2 · DECODE 3 · VERIFY 4 (`core/iface.h` kPrompt …).

| kind | rows | called by the server as |
|---|---|---|
| PROMPT | a prompt chunk that is not the prompt's last rows | `fill` |
| LAST | a prompt's last rows (one sequence) | `step` (draft rounds) · `run` (plain decoding) |
| INJECT | forced tokens: [last] + T | `step` (draft rounds) · `fill` (plain decoding) |
| DECODE | one row a sequence | `run` (plain decoding) |
| VERIFY | a verify step's rows | tests (`spec_round` verifies inside the engine) |

A kind says what the rows are; which kernels run them is the binding's table, written at the top of its engine.cpp
(e.g. GLM: `fill` → prefill kernels; `step` / `run` LAST and INJECT → prefill when one sequence of more than 16 rows,
else decode; DECODE / VERIFY → decode). The server has no row threshold of its own.

### 1.4 Call order

1. Each rank: compile / load the module → `facts = eng.init(cfg_r)` (D) → `iface.check_facts(facts, world)`.
2. Rank 0: `m = link.Mirror(eng, socks)`; `model.INIT_CALLS` in order (M, no arguments) → with draft rounds
   `m.draft_init(model.DRAFTER, model.draft_args(S))` → with the pool `m.kv_pool_init(memory_free_gib, kv_pool_gib,
   True)` → `Scheduler(...)`, which calls `m.ckpt_init(n)` when `peek.ckpt_on()` and n > 0 → serving.
3. A request: placement (`ckpt_restore` / `ckpt_share` / `reset`) → (`pen_begin`) → `fill(PROMPT, …)` chunks
   (`ckpt_save` at the planned points) → draft rounds: `step(LAST, …)` + `spec_begin`; plain: `run(LAST, …)` → rounds
   (`spec_round` / `spec_copy` / `run(DECODE, …)`); a forced token: `spec_last`; forced tool-call tokens: `step(INJECT)`
   + `spec_begin` (draft rounds) or `fill(INJECT)` (plain). LRU: `ckpt_drop`. Every 5 s: `mem_free` (below the floor:
   `mem_reclaim`, then `mem_free` again).
4. Stop: rank 0 `m.close()` → every rank `eng.close()` (a close that hangs > 20 s exits the process).

## 2. Model hooks (`models/<m>/`, read by the common files)

| file | what |
|---|---|
| `plus.toml` | names: short (C++ namespace, metric prefix), env prefix, project label, served name, checkpoint folder, image, container; *opt* stem (the public name stem: owned_by `<stem>-engine`, `.<stem>-download`, helper / dev containers, locks; default short); *opt* build_skip (common sources the build leaves out: ext.engine_sources, CMakeLists); tree only: common pin, overrides, omit |
| `server/model.py` | NAME, MAX_CONTEXT, WORLDS (ranks the engine builds for; now (2,)), DRAFTS, DRAFTER, VERIFY_ROWS, PROB_DRAFTS, INIT_CALLS; `draft_args(S)` → draft_init's args; `init_extra(S)` → cfg.extra; memory: ENGINE_GIB, CHUNK_GIB, TOKEN_BYTES, SLOT_BYTES, MEM_GROUPS, `engine_gib(chunk, rank)`, NEED_MEM_GIB; downloads: VARIANTS, SHARED, WEIGHT_GLOBS; checks (checks/server_check.py): MEDIA, IMAGE_ROWS, *opt* MAX_MEDIA_TOKENS (server.max_media_tokens' default: a request's image / video tokens at most; none = no cap), THINK_OFF, REUSE_SHORT, *opt* ANSWER_FRAME (a plain answer's hidden framing tokens beside its text and end token; default 0); tests (engine/tests): PROMPTS_FALLBACK, DRAFT_PREFIXES, CHAT_THINKING, *opt* PATCH_FIXED (patch_screen.py: the patches it does not flip in-process, name → why; default none); *opt* SCREEN_DRAFTS (its c 1 / c 4 drafts a sequence); *opt* PROF_GROUPS ((group, (stage name prefix, …)), …: step_prof's group profile, engine/tests/group_prof.py — else a stage's group is its name up to the first `.`); *opt* LANES_ENV (the key after `XX_` of the prefill lanes variable step_prof `--lanes` sets; default PF_LANES); *opt* DRAFTS_RANGE (lo, hi): the drafts a round as a setting (serve.model.toml `[decode] drafts`, default DRAFTS; draft_args reads it); *opt* EXTRA_FILES (control.py: files from another repo beside the checkpoint — fetched and sha256-checked with it, mounted read-only at `<mount>/<file>`, named in `XX_<env>`, `<patch>` off on a node without it); *opt* `download_extra(S)` → [(repo, revision, file, dest relative to the checkpoint folder, sha256 or None)] (control.py: files a setting asks for inside the checkpoint folder, e.g. an option's adapter — `./start.sh download` fetches them in the image as it fetches the checkpoint, on the node(s) with its weight files (`cluster.weights_on`), sha256-checked (None: present is enough), kept when already there; [] = none, no line); *opt* `verify_note(S)` → the start line's words for how a round's drafts are verified (else P230 verify_cost or "every one verified"); *opt* `wrap(eng, rank, S)` → what each rank's engine calls go to (rank 0 through link.Mirror, the others replayed; made after init in the same order on every rank; forwards every other call to eng — e.g. a vision tower with its own collectives); *opt* MEM_FIELD (the /proc/meminfo field the start check reads and the engine's `mem_free` returns, when not MemFree — e.g. MemAvailable for an engine whose pool is sized by it: kvguard's lines, /health's key and the metric name follow it); *opt* `metrics(sched)` → more /metrics lines (the scheduler's counters under the model's own names, e.g. an earlier release's: `sched.kstats` drafter rounds by (sequences, deepest verified), `sched.ck_evicted`, the checkpoints) |
| `server/media.py` | *opt*: image / video inputs (`Media.items(parts[, max_tokens])` — max_tokens when its signature names it: the request's cap, server.max_media_tokens, refused from the media's headers before decoding (chat.media_items; the HTTP front checks the expanded plan's rows in any case), `feed(eng, plan, c0, c1[, slot])` — slot when its signature names it); *opt* `release(item)`: an item whose prompt rows are all fed lets go of its payload (without it the frame's rule, scheduler._release: every attribute holding a buffer — numpy array, torch tensor, bytes — set to None; digests, grids and the plan's spans stay for prefix reuse); *opt* `idle(eng, budget_s)` → work left: the scheduler loop's gap, once a pass after its steps (e.g. a tower in slices on every rank through eng; feed finishes the rest); *opt* `place(eng, slot, plan)`: a request took the slot (its caches continued / restored / shared / reset), before its first chunk — plan = its prompt's media plan or None: the slot's media state set, or cleared for a prompt without media |
| `server/chat_model.py` + `server/proto/` | the model's part of the common chat frame (`server/chat.py`, `proto/render.py`, `proto/stream.py`): template markers THINK, THINK_END, CALLS, CALLS_END, CALL, CALL_END, GRAMMAR, KNOWN_ROLES, KWARGS, MSG_STARTS; `prepare_message(m)`; EFFORT_LEVEL, EFFORT_DEFAULT, OFF_CLOSES_THINK, `template_vars(thinking, level)`, `tool_kwargs(body, kw)`; a `Parser` class of its own (*opt* a `stream=` argument: whether the reply streams; `feed(ids, final)` gets the finish reason as final — "length" for a reply cut off) or `parse_call(parser, body)` for the common BlockParser; `proto/` the template file (and its license). A protocol that is not a Jinja template (e.g. the checkpoint's own Python encoder): `Chat` (replaces the Jinja Chat: render → .reasoning, encode_chat, force_ids, encode / decode, template_kwargs, tok, eos, think_end, call / call_end, msg_start, defaults; *opt* think_open / think_other: a reply that opens its own blocks — the scheduler counts the thinking budget and loop guard only inside think_open's blocks, a think_other block ends the thinking; *opt* call_grammar(tools, named, one, auto) → an xgrammar structural tag of the reply's calls from the call's first token (force_ids' first; auto: one call the model opened, for tool_choice auto) and grammar_vocab() → (each token id's bytes, the end ids): P808 tool_grammar, with xgrammar in the image and the engine's `spec_mask`), with its own `normalize_messages` / `normalize_tools` and `TemplateError`; thinking_mode, Detok and Parser stay the frame's (the marker names above are still read by proto/render.py) |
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

`Comm` (core/comm.h, `Comm(const Topo&, staging = 0)`; staging: P079's bf16 elements a call, 0 = 32 MiB) runs every
collective either on NCCL or on a `Transport` (P001 rdma_ar on).
Its constructor picks: world 2 → `RdmaAR` (kernels/comm/rdma_ar.h, "pair": the pair's two rails, unchanged; NCCL as
the patch-off path); world > 2 → `RingRdma` (`make_ring_transport`, kernels/comm/ring.{h,cu}, "ring") and **no NCCL**
(the ranks across the ring have no cable, NCCL cannot connect them): P001 must be on (else the start stops), every
collective — barrier and the flat gathers included — goes over the ring; gathers the ring does not take (not 16-byte
aligned, a row wider than its staging) go through scratch copies, a reduce-scatter whose part is not a multiple of 16
bytes through the all-reduce — the same bytes and sums. Bootstrap: world 2 — the other rank connects to head_ip:port
for the NCCL id; world > 2 — a rendezvous (rank 0 listens on every address at port, each rank connects to its own
head_ip: the head's address it routes to, `XX_HEAD_IP` per rank from the launcher; rank 0 answers when all world − 1
are in, limit `XX_BOOT_TIMEOUT_S` 900 s), then the ring's own bootstrap with the neighbours on the cables (port + 1).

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
  `PColl::xchg`).
- Sums: fp32 adds in rank order, one rounding (bf16(fp32 sum)) — every rank the same bits; world 2 = today's
  bf16(float(a) + float(b)). Gathers and puts move bytes unchanged.
- Buffers: 16-byte aligned; `max_elems()` bf16 elements a call (Comm splits larger ones); host staging / registered
  memory is the transport's own.
- Links (world > 2): the launcher (server/control.py `link_ring`, settings.py `ifaces` / `routes` / `ring_rails` /
  `ring_links`) lists every node's RDMA interfaces, takes a cable = the subnets two neighbours share (rail k = the k-th
  subnet at both ends), checks each route on its node, and passes each rank its `XX_LINKS`. Ring staging: 3 slots ×
  world × the call's bytes (Comm: 8 MiB, P079 32 MiB → world 4: 96 / 384 MiB of pinned host memory a rank). Proxy core:
  `XX_RING_CPU` (serve.toml `cluster.proxy_cpu`).
- N-way helpers for a model's position-split attention (core/split.h, host + device, unit-tested): `PosSplit` (block b
  on rank b % world, local rows packed; world 2 × 256 = GLM's MLA split), `lse_weights` / `lse_mix` / `lse_total`
  (partial results merged in rank order without FMA; world 2 = GLM's k_merge bits), `topk_key` (score desc, position
  asc) and `merged_rank` (an entry's place in the merge of N sorted candidate lists).
