# Frame — what core gives, what a model writes

The model writes its weights, its layer math (kernel calls in order) and its drafter's forward. The execution
structure — step graphs, side streams, prefetch windows, prefill lanes, concurrent rows, the speculative round loop,
staged debugging — is `engine/src/core/` and is never rewritten per model. None of it changes a kernel, an operand or a
stream's launch order: a patch that moves work onto it stays bitwise equal to the eager base (patch_check).

## The model's layer program (core/program.h)
The model writes per layer kind an op table in the reference's order (the eager order: it defines the bits) instead of
wiring the scheduling by hand; `Program` derives the plans below from it. `step()` still validates rows, builds the
step's host arrays and picks the mode; `forward` becomes `prog.run(prog.plan(M, mode), &graphs, key, cap)`.

- Buffers: `buf(name, ptr, row_bytes, persist, per_layer)` — logical ids; row-indexed activations, or row_bytes 0 (a
  cache, a state: one whole). Ops conflict when one writes what the other reads or writes (on intersecting rows); name
  disjoint regions (a ring's step rows vs its older rows) as different buffers.
- `POp`: `run(PCtx)` (stream, sid for per-stream workspaces, layer, rows [r0, r0 + n), lane, rank), `reads` / `writes`,
  `rows` (kRep replicated per row · kHeads this rank's heads, row-wise · kCols a partial for the collective after it ·
  kWhole one call over all rows — up to `whole_rows` rows, lane by lane above: a kernel's call limit), `causal`, `coll` (kAllReduce in place on a buffer · kGather row pieces · kCustom a
  call returning a ticket; `window` = its prefetch budget; `on` = issued only while true at plan time), `weights(layer)`,
  and the placement hints: `side`, `side_rows`, `early`, `stream`, `gate` (a patch id), `pdl(M)`; `sp`, `own_first`,
  `defer`, `hoist`, `coll_lanes` (a kWhole op's gather / custom collective lane by lane, as P673 issues its all-reduces;
  off by default).
- `kind(name, ops)`, `pre(ops)` (layer −1), `post(ops)` (layer nlayers), `layers({kind…})`; `init(PComm*, main, l2pf
  defaults)`; `plan(M, PMode)` (cached; sync mode → no sides / l2pf / parts, lanes kept), `exec(plan[, part])`, `run(plan, GraphCache*, key, cap)`,
  `count` / `describe` / `table()` (TSV per op instance for `tools/floor.py`), `auto_cuts(first, grow)`
  (XX_GRAPH_SPLIT overrides). Collectives through `PComm` (`CommP` wraps Comm; tests a one-GPU stand-in).
- Passes (`PMode`, each a patch of the caller; the eager plan is the base, every pass bitwise it):
  - `sides` (decode / verify): a `side` op without a collective forks right after the last call it depends on (RAW /
    WAR / WAW on the named buffers; its layer's start at the earliest unless `early`), joins before the first later
    call that conflicts, at the latest at its part's end; a join before a programmatic launch on main, or a fork of a
    programmatic side op onto a stream whose last node is a kernel, takes a `Sides::cut` (no kernel with two
    programmatic in-edges in a graph). Streams: the hint, else the first free one (up to `nside`). P672 side_chain: an
    op whose one side dependency would be joined right at it and is its stream's last op runs behind it on that stream
    (no join, no fork). Each join is an event wait and a cut before main's next programmatic launch: side ops pay off
    only when they are long enough to hide that.
  - `l2pf` (P350): before each collective on main, `L2Prefetch::issue` of the weights of the ops after it up to the
    second collective after it — main ops and side ops that fork after it (one forked before reads its own) —, inside
    its part (≤ 16 ranges; the window budget cuts the bytes).
  - `cuts` (P383): graph parts before the given layers; each part ends with every side stream and prefetch joined.
  - conc rows (P530): `decode_path()` picks the decode plan for decode-kind steps; a side op also needs M ≤ `side_rows`.
  - `lanes` (P075 / P260): the table cut into segments at every collective (and SP gather) and every kWhole op; a
    segment runs lane by lane (each lane a sub-step: `PCtx::lane`), collectives asynchronous (tickets), joined only
    before the first call touching their rows (`causal`: all earlier rows; kWhole / flat buffers: everything); kWhole
    ops once over all rows (experts reading their weights once a chunk); `defer` n: the last n lanes after the next
    kWhole op; `hoist`: lane by lane before the run of kWhole ops before it (a later layer's lookup and its all-reduce
    under an FFN front; the decode / eager plans keep its place). P673 whole_lanes: a kWhole op's all-reduce lane by lane (a reduce-scatter when only SP ops read it).
  - `seg_end`: a segment also ends after the op (e.g. every lane's exchange-free work before the first join).
  - `sp` (P261, TP2, even lanes — or `odd_last`): kRep ops with `sp` (no persistent writes) run on this rank's half of each lane; what a
    non-SP call reads is all-gathered in place right after the run of SP ops that wrote it (one gather of ≤ 5 buffers
    ending a segment, so every lane's front runs before the attentions); a bf16 all-reduce read only by SP ops becomes
    a reduce-scatter (comm `reduce_scatter_bf16`: the residual stays SP); `own_first`: a row-wise op reading a gathered
    buffer runs this rank's rows before the join, the peer's after it.
- What the table does not derive (the model writes it as a variant table for that mode, the frame schedules it): ops
  that change operands — e.g. an attention's output side on the row owner with the peer's weights, both halves of a
  shared expert on the owner, column halves of replicated weights, a data-dependent skip of a lane's call. Not
  expressed: lanes running n fronts ahead (the plan is phase-major), FFN parts smaller than the chunk (kWhole = the
  whole chunk), SP of per-layer buffers. A side op's collective is a separate op on main after it.

## Sequence caches (core/cache.h)
- Kinds on top of kv_pool: `pos_kind(name, row_bytes, layers, ratio)` — positional rows (ratio 1) or pooled rows (one
  per `ratio` tokens: e.g. an indexer's compressed keys); `state_kind(name, bytes, layers, spec_rows | rec_bytes,
  rec_rows)` — a fixed blob per sequence (a linear-attention state, a conv tail) with `spec_rows` verify pages or a
  record area. `pos_kind(…, page_rows, split)`: a page table of `page_rows` rows a page (fixed at ready — the VMM ranges
  never move); `split` 2: page g on rank g % 2 only (a position split), ⌈pages / 2⌉ mapped on both ranks so the pools
  count alike. E.g. latent rows of 1 KiB with `page_rows` 2048 (a page = one 2 MiB pool chunk); compressed keys ratio
  4, `page_rows` 64, split 2. `ring_kind(name, row_bytes, layers, ring_rows)`: a window's keys at row position mod
  ring_rows (`RingView`; the kernels take the modulo), pool chunks for rows [0, min(positions + slack, ring_rows)) as
  the slot grows (a layer's ring under a chunk: the slot's layers packed in one array, mapped whole), back at reset; a
  checkpoint copies its rows below min(q, ring_rows) (never shared: after a wrap the low rows hold later positions).
- `workspace(name, bytes_per_row, rows, streams)`: fixed buffers reserved at load whatever the patch state, one per
  stream that runs the kernel (a long-context prefill workspace, a mixer's rows) — `ws(id, sid)`, `ws_bytes()`.
- Views kernels receive: `PosView::at(slot, pos)` (each slot's rows contiguous: base + slot·stride), `PageView`
  (`page(s, g)`, `at(s, pos)`, `own(pos)`), host `row_at(kind, layer, slot, pos)`, `StateView` (`page`, device `cur(s)`
  = the live page, `after(s, j)` = the page of the state after verify row j), `RecView`.
- P125: `need(tokens)`, `held(slot)`, `sole(slot)` (the chunks no other slot maps), `free_chunks()`, `total_chunks()`,
  `reserve(slots, ends)` (KvFull "KV pool full: …" before anything changed), `reset(slot)` (chunks back — shared ones
  stay with the other slot —, states zeroed, its checkpoints dropped).
- Speculative rows: `commit(slots, keep)` — page kinds flip the live page to the state after the kept rows (no copy;
  keep 0 = rollback), record kinds store keep for the model's replay (`flush` hook before a checkpoint).
- P146: `ckpt_init(n)` (n buffers all slots share; the server picks which, least recently used first),
  `ckpt_need(q)`, `ckpt_save(slot, id, q)` (the live state pages + the pooled kinds' open rows — a paged kind's whole
  open page, counted on both ranks, copied by its owner; a buffer still mapped for the new bytes is overwritten in
  stream order, its chunks kept: no unmap / map / access a save), `ckpt_restore(slot, id, hist)` → q (chunks past q and
  the slot's later checkpoints back; below a prefix shared with another slot the chunks it rewrites become its own
  copies first; −1 when the pool has no chunks for them), `ckpt_share(dst, id, hist)` → q (an emptied slot takes
  another slot's checkpoint: the positional chunks below q are the holder's mapped again — `KvPool::share`, no copy —
  the ones q's rows fall in copied; −1: no chunks for those), `ckpt_drop(id)`, `ckpt_pos(id)` / `ckpt_slot(id)`,
  `share_maps(q)` / `share_copies(q)` (the server's accounting) — the server's ckpt_* calls one to one. Shared chunks
  are never written: every write at a position ≥ q lands past what a share at q maps.

## The model's Engine (model/model.{h,cc})
- `step(ids, pos, slot, seq_start, all_logits, rows)`: validates rows, builds the step's small host arrays, decides the
  scheduling, sends the inputs (`StepInputs`), then one of: `run_graph` (decode path, no taps), `forward_lanes`
  (one long prefill sequence), `forward` (eager). Updates histories and draft sources.
- `forward(M, B, R, max_pos, L0, L1)`: the layers L0 … L1 − 1 and (last part) the head. Every launch sized by the
  step's shape and switches only, so a captured graph replays it for any step of that shape. At a part's end every
  side stream is joined (`Sides::wait`, `L2Prefetch::join`).
- `run_graph`: builds the key (shape, switches, a hash of the active patches and env budgets), the part bounds
  (`parse_cuts`), and calls `GraphCache::run(key, nparts, cap, s, comm, eager, part)`.
- the drafter's forward, and a `SpecTarget` for the round loop (below).
- the load: `weights_done(w_)` (core/weights.h) after the last read — the shard pages dropped, the table freed, the
  loaders' heap trimmed; a `LoadMem` (core/stage.h) marked at each load stage, its `[mem]` line at the end. A Lin with
  two copies (kInt8Both) is read with the step kind's `LinCopy` (kernels/linear/linear.h), never `kAuto`.

## core/step.h
- `Sides` — `init(main, nevents)`; `fork(t)`: t waits for what main queued; `mark(t, k)`; `wait(k)`; `join(t, k)`;
  `cut(t)`: during capture only, an external event node at t's end before a join that a programmatic launch follows.
  The model picks which pieces of a layer run off the main chain (inputs ready, outputs read later).
- `L2Prefetch` — `init(&sides, stream, {window MiB…, delay µs, GB/s})`, `on` (this step), `configure(env string)`,
  `issue(ranges, n, window)` right before a collective (the model names the weights read next), `join()`.
- `GraphCache` — first call of a key eager, second captured in parts, then replayed; LRU with the caller's cap;
  `made()`, `last_ms()`, `all_ms()` for the log line. Bounded set (off unless a model calls it): `freeze(true)` after
  the model ran its serving shapes twice (kv_pool_init's warm-up, before the pool takes the room left) — a key outside
  the held set then runs eagerly and is never kept (`outside()`), so no graph memory comes after start; `clear()`
  keeps a frozen set's keys (captured again at their next use); `keys()`, `held()`, `nodes()` for the log line. Its
  key must hold everything a captured launch bakes in (the step kind too: a prefill-kind and a decode-kind step of one
  shape run different kernels).
- `StepInputs` — `init({bytes…})`, `at(i)`; `send(ups)` eager, `send_pinned(ups, end)` for graph steps (two pinned
  buffers alternating; a replayed graph never reads host memory).
- `decode_path(M, dec_kind, small_rows, conc, conc_rows)` — decode-path scheduling for ≤ small_rows rows, or for a
  decode-kind step (verify, or one row a sequence) up to conc_rows; never in sync mode.
- `parse_cuts(s, n)`, `parse_list(s, v, n, sep)` — env strings.

## core/lanes.h
- `Lanes::plan(M, want, align)`, `n()`, `off(k)`, `rows(k)`, `half(k)`, `own(k, rank)`, `even()`; `odd_last`: the last
  lane may be odd (parts of ⌈rows / 2⌉, rank 1's last SP row a scratch row past the step the model's buffers hold).
- `ag_flat_async(comm, send, recv, bytes, s)` → ticket; `sp_gather(comm, lanes, k, rank, {(buffer, bytes a row)…}, s)`
  → ticket (sequence-parallel halves gathered in place). The model keeps its per-layer phase order; it joins each
  ticket (`comm.join`) only where the rows are read.

## core/spec.h
- `SpecSeq` (slot, pos, last, cap, sampling, penalties, seed, src_ok, drafts, conf), `SpecStats`.
- `SpecTarget` — the model's five callbacks: `reserve(slot, end)` (cache room, throws before any change), `verify(ids,
  pos, slot, ss, copy)` → logits [M][V] (the target step, every row kept as a draft source candidate), `commit(seqs,
  p0, n, keep)` (histories, rollback, draft sources), `draft(seqs)`, `emitted(tokens)` (optional).
- `Spec(slots, rows, ndraft, vocab, stream)` — `first(q, row)`, `round(target, seqs, draft_next, gate_on, gate)`,
  `copy(target, q, tokens, follow, draft_next)`, `stats`. Prob drafts: the drafter records `qd[slot]` and writes `qs`
  (`qs_alloc()`); the round verifies them with that q (standard speculative sampling) or one-hot q for greedy drafts.
  A round's arrays go as one pinned copy (StepInputs). `xr_first` / `xr_acc`: seeds of the first / copy-round draws and
  of the accept (q.seed ^ …; a model's earlier streams). P019 sparse_logits (optional SpecTarget `cands`, `full`,
  `halves`): while `Spec::sparse` a verify may leave each rank's vocab-part candidate records (`Spec(…, world)`: 2 or 4
  records a row; penalties then the target's, `pen_rows` while `pen_on`); accept / copy draws from records, a row they
  cannot decide from the full rows; a sparse drafter keeps its drafts' records in `qc` and this rank's part in `qs`
  (`qd.sparse`).
- P807 strict_think (core/strict.h; the model turns it on: `Spec::strict_set(open, close, special ids)` after it made
  Spec, then `strict_step(kind, ids, slot, ss)` on every fill / step / run): while a reply's reasoning block is open
  the special ids but close are −inf before every draw / accept — the first draw's row (close too right after the
  prompt's open), verify and copy rows by their own prefix, the drafter's chain (core/drafter); a target with `cands`
  masks its own rows (`strict_part` while `strict_live`, then sample_cands with ninf_ok). Off: nothing runs.
- P808 tool_grammar (the binding's iface *opt* `spec_mask` → `Spec::gm_set(slot, mask, bytes)`; the server's call
  grammar for tool_choice required / named): a slot's pending mask (⌈V / 32⌉ words) limits its next draw — first()'s
  row, or a round's / copy's row 0 (its drafts dropped unverified, P019 records off for that round: full rows) — to the
  allowed ids (kernels/sample `allow_rows`: the rest −inf after penalties and P807); taken at the call's start, used
  once. Never called: nothing allocated, every row as before.
  The gate stops at the first draft whose running Π σ(conf) falls below `gate` (a stopping time: exact).
- `SpecRule` (P684, `Spec::rule`, XX_SPEC_TH): the drafter's own stop while it drafts — draft j + 1 only while
  Π_{i≤j} qp_i ≥ th[j + 1] (`SpecSeq::qp`: each draft's q probability), in calls of ≤ `solo` sequences; else `fixed`.

## core/stage.h
- `chk_stage(s, what, __LINE__)` after each stage (a second source file adds a line offset, e.g. 4096),
  `chk_begin(s)`, `chk_layer(L)`; `set_sync_mode(m)` (1 sync + name the failing stage, 2 also wall ms by line),
  `prof_take()`; `sync_mode()` turns the side streams and graphs off.
- `LoadMem`: `clear()`, `mark("start")`, `mark(<stage>)` at each load stage's end, `line(rank)` → `[mem] rank<r> · own
  GiB by stage: …` (device, pinned host, heap and the driver's slab, whatever else runs on the node).

## Writing a new model
1. Weights + the op table per layer kind (core/program.h) with each op's reads / writes / rows / collective / weights;
   caches as kinds (core/cache.h). The eager plan is the forward: gate it against the reference.
2. Decode path: `decode_path` → `PMode{sides, l2pf, cuts}` → `Program::run` with the step's graph key; `StepInputs`.
   Mark the side ops (`side`, `pdl`), give side streams their own workspaces (`PCtx::sid`).
3. Prefill: `Lanes::plan` → `PMode{lanes, sp}`; lane sub-step views per `PCtx::lane`.
4. Drafter forward + `SpecTarget` → `Spec`; `Caches::commit` in the target's commit. Every pass is a patch with the
   eager plan kept (patches.def), proven bitwise (patch_check; `engine/tests/test_frame.py` checks the frame itself on a
   synthetic model). Without the table: the core/step and core/lanes pieces by hand, as above.
