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
  call returning a ticket; `window` = its prefetch budget; `on` = issued only while true at plan time; `xchg` = a patch
  id: a lane's gather as a row exchange, below), `weights(layer)`,
  and the placement hints: `side`, `side_rows`, `early`, `stream`, `gate` (a patch id), `pdl(M)`; `sp`, `own_first`,
  `defer`, `hoist`, `coll_lanes` (a kWhole op's gather / custom collective lane by lane, as P673 issues its all-reduces;
  off by default), `by_lane` (a patch id: a row-wise kWhole op lane by lane, below). A `kGather`'s `pieces` fills at
  most `kAgMaxPieces` (5) pieces for the call's rows; a `kCustom` call is how a table issues Comm's other collectives
  (`all_to_all`, `all_reduce_add_norm`: iface.md §4) and returns their ticket (−1: it ran on the stream).
- `kind(name, ops)`, `pre(ops)` (layer −1), `post(ops)` (layer nlayers), `layers({kind…})`; `init(PComm*, main, l2pf
  defaults)`; `plan(M, PMode)` (cached; sync mode → no sides / l2pf / parts, lanes kept), `exec(plan[, part])`, `run(plan, GraphCache*, key, cap)`,
  `count` / `describe` / `table()` (TSV per op instance for `tools/floor.py`), `auto_cuts(first, grow)`
  (XX_GRAPH_SPLIT overrides). Collectives through `PComm` (`CommP` wraps Comm; tests a one-GPU stand-in).
  The table closes at the first plan (`buf` / `kind` after it stop); what may still change between steps:
  `set_buf(id, ptr)` (a buffer moved: plans keep ids, not pointers) and `set_row(id, bytes)` (a row buffer's rows
  re-typed: the bytes a row its collectives move). `PComm::mark(what, i, s)`: a point of stream s in the collectives'
  trace (`CommP` → `Comm::mark`; the default, a stand-in's, ignores it) — "Traces" below.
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
  - `by_lane` (POp, a patch id; 0: none): a kWhole op that is row-wise (a row range is the same call per row) runs
    lane by lane while the patch is on — in each lane's place like any row-wise op, its collective after each lane's
    call, and no barrier for the lanes or the wave — instead of once over the chunk (e.g. a shared expert's GEMMs as
    each lane's gather lands, under the later lanes' collectives). Off: the one call as before. Lanes plans only (the
    decode / eager plans call the op once over the step's rows).
  - `wave` (PMode, int, default 0 = the phase-major order above; a model sets it from its own patch, e.g. GLM-5.3
    P713): the wavefront order. The phase-major emission is cut in units — a lane's ops of one segment with their
    collectives and SP gathers, a kWhole call (a barrier: nothing crosses it), a kWhole op's collective of one lane
    (P673) — and between two barriers re-listed by priority phase + wave · lane (a kWhole op's lane collectives at
    their phase + ½), ties to the lower lane: lane k runs `wave` segments behind lane k − 1 (lane 0 into the next ops
    while the later lanes' collectives travel), a kWhole op's lane reduce-scatters posted each behind the previous
    lane's consumer (lane 0's next ops start after a quarter of the transfer). A unit goes only after every earlier
    unit of its lane and every earlier unit touching a buffer it touches (one writing) on intersecting rows — a lane's
    rows, a causal read every row up to its lane's end, a flat buffer all — so only independent lanes' calls move: the
    same bits. Rank-independent (lane rows, not SP parts). Ops that hand data on through a workspace they do not name
    must keep it within one segment (as the phase-major order already needs).
  - `sp` (P261, TP2, even lanes — or `odd_last`): kRep ops with `sp` (no persistent writes) run on this rank's half of each lane; what a
    non-SP call reads is all-gathered in place right after the run of SP ops that wrote it (one gather of ≤ 5 buffers
    ending a segment, so every lane's front runs before the attentions); a bf16 all-reduce read only by SP ops becomes
    a reduce-scatter (comm `reduce_scatter_bf16`: the residual stays SP); `own_first`: a row-wise op reading a gathered
    buffer runs this rank's rows before the join, the peer's after it.
    World N (the plan takes world from `PComm::world()`): a "half" is this rank's part — ⌈lane rows / world⌉ rows
    (`Lanes::part`; every lane splitting evenly, `Lanes::even(world)`, or `odd_last`) —, "the peer's" rows are the
    other ranks', a reduce-scatter leaves this rank's part of the lane.
    `PColl::xchg` (a patch id): a kGather issued lane by lane whose written row buffers are read only by SP ops before
    they are written again is issued as a row exchange while the patch is on (`PComm::exchange_rows`; iface.md §4) — a
    rank then holds the other ranks' pieces of its own SP rows only.
  - What an SP gather carries is the table's choice. The frame gathers exactly the row buffers a run of SP ops wrote
    and a non-SP call reads: one `AgPiece` a buffer (its row bytes, this rank's part of the lane), `kAgMaxPieces` (5)
    buffers a gather call, further buffers in further calls (each its own ticket). So an SP op that writes its
    consumer's operand rows in place of bf16 x — e.g. the next GEMM's 8-bit activation rows and scales, a routed
    expert's 4-bit codes, scales and routing — makes the gather carry those bytes: fewer bytes a row, and the consumer
    skips its own quantization. Required of such an op: kRep with `sp`, not causal, no collective of its own, every
    buffer it writes a row buffer (not `persist`, not `per_layer`) — else the op is not run sequence parallel. Row
    bytes and addresses that are multiples of 16 keep the ring's direct gather (else Comm's scratch form: the same
    bytes). The frame moves bytes and proves no equality: that a consumer reading gathered operands gives the bits of
    computing them itself is the model's to show.
- What the table does not derive (the model writes it as a variant table for that mode, the frame schedules it): ops
  that change operands — e.g. an attention's output side on the row owner with the peer's weights, both halves of a
  shared expert on the owner, column halves of replicated weights, a data-dependent skip of a lane's call. Not
  expressed: lanes running fronts ahead past a kWhole call (`wave` stops at it), FFN parts smaller than the chunk
  (kWhole = the whole chunk), SP of per-layer buffers. A side op's collective is a separate op on main after it.
- A variant table is a second `Program`, picked per step (one `Program` holds one table). Build it from the same `buf`
  calls in the same order (the same ids), `init` both with the same `PComm` and main stream — each makes its own side
  streams, prefetch stream (`l2()`) and plan cache; `set_buf` goes to both when a buffer moves, `destroy` to both —
  then `pr.plan(M, mode)` → `pr.exec` / `pr.run` on the one the step takes. What the frame requires of it:
  - every rank picks the same table for a step — from the step's shape and kind and the patch state, never from a
    rank-local value (each plan issues its own collectives: they must pair up);
  - when one `GraphCache` serves both, the pick is in the caller's graph key unless the plan's key already holds what
    decides it (`Program::key` is of the plan — M, the mode, the lanes, the patch state — not of the table);
  - each table's plans are bitwise that table's own eager plan, nothing more: that the variant gives the base table's
    bits is the model's to show (its patch: patch_check, or an output hash a step).
  E.g. GLM-5.3 P4522: a one-sequence prefill step in lanes + SP runs a table whose SP gathers carry operands (above),
  every other step the base table.
- Traces (measurement, dev; off by default: no event is made, nothing is recorded; on, no synchronization is added).
  - `XX_COMM_TRACE_FILE=<path>` at start: Comm makes its timing events up front (`XX_COMM_TRACE_EVENTS`, default
    32768, at least 1024: a call takes 3, a join 2, a mark 1 — when they are used up recording stops, the calls run
    on) and writes `<path>.rank<r>` at close (no records: no file).
  - `XX_COMM_TRACE=<label>` (read at every asynchronous issue and every mark, so a test sets and clears it around a
    window; the label names the window in the records): while set, every asynchronous collective (P075 on: the
    `_async` calls and a plain call that goes behind outstanding tickets) is a record — when the caller's stream
    reaches it, when the comm stream takes it, when it ends — and every join of such a ticket another — the wait's
    start and end on the joining stream. A plain collective that runs on the caller's stream is no record.
  - `XX_OP_TRACE` (set and not `0`; read at each `Program::exec`): each op call's start and end, and each plan
    collective's issue (before / after it on main: a plain one runs between the two, an asynchronous one has its own
    record), as marks of their stream through `PComm::mark` — so only while `XX_COMM_TRACE` names a window. SP
    gathers and joins get no marks (they are records of their own).
  - A record is one line of 7 tab-separated fields: kind · label · name (a mark's op; else `-`) · value · three times
    in ms from the trace's first event (4 decimals; −1.0000: none). Kinds: `A` all-reduce bf16 · `F` all-reduce fp32 ·
    `R` reduce-scatter · `G` row gather · `E` row exchange · `T` all_to_all · `N` all_reduce_add_norm · `Z` put ·
    `?` a flat all-gather (0 bytes) — value = bytes (`E`: those of the gather it stands for), times = reached, taken,
    ended; `J` a join — value = its call's record number (the line, from 0), times = wait start, wait end; `M` a mark
    — value = ((layer + 2) · 100 + lane + 1) · 10 + c (layer −1: the pre ops, nlayers: the post ops; no lane: −1; c =
    0 an op's start, 1 its end, 2 / 3 before / after its plan collective), one time.
  - The records are made by the host code that issues a call, so a step replayed from a graph records nothing: trace
    eager steps (step graphs off for the traced steps) beside the graph-mode wall.
  - Tools (engine/tests): `pf_timeline.py` (a prefill chunk) and `dec_timeline.py` (a decode / verify step) run traced
    steps and leave each rank's record file; `timeline_an.py` (per rank and window: busy / idle by cause, the
    collectives) and `timeline_layer.py` (one layer of one window in time order) read the record files,
    `timeline_sum.py` sums up timeline_an.py's analysis.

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
  World N: `part(k, world)` = ⌈rows(k) / world⌉ (a rank's SP rows of lane k; `half` = world 2), `own(k, rank, world)`,
  `even(world)`. A model gathers its SP rows with the Comm's asynchronous gathers (`all_gather_rows_async`, pieces
  of `own(k, rank, world)` … `+ part(k, world)` rows) — core/program's kGather op builds the same pieces. The model
  keeps its per-layer phase order; it joins each ticket (`comm.join`) only where the rows are read.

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
  Fields: `th[2 … kSpecRuleMax]` (16 drafts at most; defaults 0.56 0.61 0.58 0.59 for drafts 2 … 5, then 0.59 — a
  model sets its own from its measured acceptance and costs; `XX_SPEC_TH="t2,t3,…"`, read when `Spec` is made,
  overrides `Spec::rule`), `fixed` (2: the drafts a round where the rule does not run — greedy sequences without
  P809, draft calls of more than `solo` sequences), `solo` (1); `next(qp, n, kmax)`: whether draft n + 1 follows n
  drafts. P809 `spec_greedy` (a model's patch, off unless its drafter applies it): greedy sequences of a call of
  ≤ `solo` sequences take the rule too — `next(qp, n, kmax, true)` with `qp` = each draft's argmax probability at
  temperature 1 (`kernels/sample` `greedy_conf_rows`) against `thg[2 …]` (defaults = `th`'s; `XX_SPEC_THG`;
  `Spec::rule_env()` applies both variables again after a model wrote its own thresholds) — any length is exact for
  greedy. The drafter applies it — a model's own chain, or `dsk::Drafter::draft` with `Switches::adapt` +
  `Switches::greedy` (below) — and a second drafter takes a rule of its own (`Switches::rule`; null: `Spec::rule`).
  The decision for a draft reads the drafts before it only: a stopping time, exact.
- `SpecPick` (a model with two drafters — 0 the default one, e.g. the checkpoint's own chain, 1 a block drafter; off =
  never constructed): which of them drafts a sequence's next round. One drafter a sequence a round; a round of several
  sequences may hold both (each drafts its own sequences, one verify step, the accept per slot with the q its drafts
  came from). Any choice is exact — the target verifies — and the choice is a function of the sequence's own rounds
  and of cost constants the model gives (table ms, no clock): the same on every rank and on every replay.
  - Calls: `init(slots)`; `round(slot, drafter, emitted, ms, full)` for every sequence of a round that verified drafts
    (never for copy rounds, caps to one row, constrained rows), with the drafter that drafted it, the tokens it
    emitted, the round's table ms for that sequence, and full = its drafter's full length was verified and every draft
    accepted; `next(slot)` → the drafter of its next round; `reset(slot)` at a new reply (the choice starts over).
  - Rule: a drafter's rate = emitted tokens / table ms over a window (sums decayed by 1 / 8 a round of that drafter).
    Start on 0. After `warm` (8) rounds, then every `period` (32), the other drafter gets a probe of `probe` (4)
    rounds: it takes over when its probe rate beats the active window's by `margin` (0.05), else the next probe comes
    after twice as many rounds (≤ `period_max`, 128; back to `period` after a takeover). Early probe: `up` (2) full
    rounds of the default in a row, at most one every `period` / 4 rounds. Fallback: drafter 1 active and its window
    below the default's last window by `margin` → the default at once. (Early probe and fallback: only after `probe`
    rounds of the active drafter since the last probe or switch.)
  - Counters a slot — `Slot::rounds[2]`, `probes`, `takeovers` — are totals (`reset` keeps them); a binding reports
    them in `spec_stats` (iface.md §1.2).
- `Spec::ndraft()`: the loop's drafts a round at most (the constructor's `ndraft`) = the stride of a slot's q rows in
  `qs` / `qc`. A model with two drafters sizes the loop by the longer one: the shorter drafter writes its q rows at
  this stride, and a `dsk::Drafter` writes at its own `drafts()` — so it must be the longer one (`ndraft()` =
  its `drafts()`). The server's side of the same size: `model.DRAFTS` (iface.md §2).

## core/drafter.h — the block drafter library (kernels/dsk)
`dsk::Drafter`: a drafter that proposes a block of tokens from the target's hidden rows, model-free. The model gives its
shape, its tensors, the target's hooks and its switches; the round loop reaches it through `SpecTarget::draft`. Sources
of the math: the headers (core/drafter.h, kernels/dsk/dsk.h, kernels/dsk/dfl2.h). The drafts only propose — the target
verifies — so the drafter's formats and rounding points are free; they are kept close to the maker's.
- A round. Context rows: every committed target row at position p (prompt chunks, plain and verify rows) → f =
  hidden_norm(fc(taps)), taps = the target's residual rows after its tap layers, concatenated [`ntaps` · hidden] —
  then per draft layer K = rope(k_norm(f · k_projᵀ), p) and V = f · v_projᵀ into that layer's cache row of p (no input
  norm). Block: anchor p = the position of `last`; rows j = 0 … block − 1 at p + j, row 0 the target's embedding of
  `last`, the others the mask token's; the layers (their K / V written at p … p + block − 1 first), the final norm,
  the target's head on the rows. No rollback: cache rows are addressed by position, and a rejected verify row or a
  block's own rows are rewritten before a later draft reads them.
- Kinds (`Config`; backbone `kQwen3`: pre-norm layers, GQA with per-head q / k RMSNorm + RoPE, SwiGLU, head
  dimension 128):
  - `Markov::kVanilla` — the dsk kind: a sequential chain, step i's logits = the head's row + a Markov bias of the
    previous token; greedy argmax, or a draw with the sequence's sampling whose q rows are kept for the accept;
    optional confidence head (`confidence`); `anchor_first`: every block row predicts (drafts = block), else rows
    1 … (block − 1 drafts).
  - `Markov::kSelector` — the DFlash2 kind (kernels/dsk/dfl2.h), no Markov head. Each rank's top candidates of the
    head's rows are gathered and merged — `kSelTop` (16) a draft position, larger logit first, ties to the lower id —,
    hp = hidden_projection(row), then scores S[t][p][c] for every (predecessor p, candidate c) pair of draft t from two
    codebook tables looked up by token id, and one walk from the anchor: greedy the largest S (ties: the lower token
    id); drawn softmax(S / T) over the candidates — temperature only —, the q row (−inf off the candidates) kept in
    `Spec::qs` for the accept. Drafts = block − 1 (rows 1 …). `load` checks: `sel_topk` = `kSelTop`, `mrank` a
    multiple of 16 up to `kSelRank` (256), `anchor_first` / `confidence` / `draw_trunc` off, `vocab_real` = `vocab`.
    P807's mask runs on the kVanilla chain's steps, not on the selector's (the verify rows are masked either way).
  - `conv_group` (> 0; DFlash2): two-tap grouped dynamic convolutions over the block rows around every layer's
    attention and MLP — x = norm(res) → coef = kernel_projection(x) → conv side 0 → the sublayer → its all-reduce →
    conv side 1 → the residual add; context rows pass no conv.
  - `window` (a sliding window: the cache is then a ring per slot), `causal`, and `row_window` (optional; non-causal
    with a window only): row j's first key is p + j − window + 1 — the row's own bound — in place of the anchor's
    p − window + 1.
- Weights: every matrix NVFP4 W4A16 through kernels/linear (≤ 64-row passes: the same per-row bits at any M), norms
  and the convs' base kernels bf16, the confidence head fp32. World W: q / kv heads, the MLP's intermediate and fc's
  output rows split by rank (bf16 all-reduces; fc: a row gather), the head's logits and the Markov bias by vocabulary
  part; the convs' projections, hidden_projection and the lookup tables whole on every rank.
- What a model provides:
  - `Config` (from the drafter checkpoint's config.json; the model checks it) and a `Source` — name → tensor under the
    checkpoint's own names (`st_source(file)` reads a safetensors file through `StFile` — core/drafter.h's one
    safetensors header parser for the engines' side files: drafters, adapters — BF16 / F32, NVFP4 as `<name>` U8
    codes + `<name>_scale` + `<name>_scale_2`); `Init::pre_cut`: the file is this rank's part already (else whole
    tensors, cut at load).
  - `Hooks::embed` (the target's embedding rows of B tokens, its collective included) and `Hooks::head` (this rank's
    vocabulary part of the head's logits of M rows: the target's head, or a draft copy of it).
  - The cache rows: `row_bytes()` a row and layer on this rank (K e4m3 by default or bf16, V bf16 by default — e4m3
    only when its values fit) — with a window a ring of `ring_rows()` rows a slot (core/cache `ring_kind`), else
    positional rows — handed over with `caches(views)`.
  - The tap rows of every committed row: `ctx(taps, pos, slot, s, sw)` after each step (taps [M][ntaps · hidden] bf16,
    ≤ `Init::ctx_rows` rows a call; `ctx_dev` with a device meta: graph-capturable), and `draft(seqs, spec, max_pos,
    s, sw)` from `SpecTarget::draft` — a sequence whose block would pass `max_pos` gets no drafts.
  - `Switches` per call (the library reads no patch name): `graph` (the drafting as a CUDA graph), `pdl`, `agree`
    (world > 1: every rank takes rank 0's drafts), `ctx_pin`, `adapt` (P684), `greedy` (P809) and `rule` (this
    drafter's own `SpecRule`). With `adapt`: a sampling sequence in a draft call of ≤ `solo` sequences keeps drafts
    while `SpecRule::next`; with `greedy` too a greedy one of such a call, on its drafts' argmax probabilities
    (each draft row's softmax at temperature 1 — the Markov kind gathers the row's vocabulary parts for it, the
    selector takes its walk row; `greedy_conf_rows`) against `thg`; every other one min(drafts, `fixed`) — the block
    is drafted whole either way, the rule saves verify rows. A new engine turns P809 on with P684 (the template's
    default): one rule for every temperature.
  - Limits: block ≤ 16, block · slots ≤ 64, block · (q heads a kv head) a multiple of 16 and ≤ 64, layers ≤ 8.
  E.g. GLM-5.3's second drafter (its patch P3301): the DFlash2 kind, 6 layers, 6 taps, block 8 → 7 drafts, window
  2048 with `row_window`, convs of group 16, a ring per slot; `SpecPick` (P3302) chooses between it and the
  checkpoint's own chain.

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
4. Drafter forward (its own, or the library's block drafter: core/drafter.h) + `SpecTarget` → `Spec`;
   `Caches::commit` in the target's commit. Every pass is a patch with the
   eager plan kept (patches.def), proven bitwise (patch_check; `engine/tests/test_frame.py` checks the frame itself on a
   synthetic model). Without the table: the core/step and core/lanes pieces by hand, as above.
