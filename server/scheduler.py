"""Scheduler (rank 0): the only thread that drives the engine. Requests wait for a slot; a slot keeps its sequence's
caches after the request ends so the next request can continue from them (prefix reuse): when the slot's history
(the tokens its caches hold) is a prefix of the new prompt, only the rest is read. The history is the prompt plus every
reply token but the last (the last one is never run). What a slot holds beyond its positional rows only moves forward
(MODEL: e.g. sliding-window rings, a sparse indexer's open group — whatever the model's caches hold that is not one
row per position), so a prompt that leaves the history part-way (the client did not send the last reply's
reasoning back, an agent rewrote an earlier message) needs a checkpoint (P146 prefix_ckpt, engine ckpt_*): a copy of
that state at one point of a slot's history. Checkpoints come from one set of server.checkpoints buffers all slots
share, kept by recency as a prefix cache is. A prompt's read takes one before its last row (at len − 1, the last row
then a step of its own: the same prompt sent again restores there and runs that one row), at the start of its last
message (MODEL: chat.msg_start, the tokens that open a message in the template — an edited or replaced last message),
CKPT_TAIL tokens before its end (the same text with another question at the end) and after a prefill chunk at least
server.checkpoint_every tokens past the slot's last one (a prompt that leaves the text further back). A planned point
inside a chunk ends that fill there (a prompt's rows give the same bits however the prompt is split over fill steps —
what reading on from a checkpoint relies on too) — or, with server.checkpoint_inside and an engine with fill_ckpt, the
fill reads on and the engine saves the state at that point (at most its own alignment below it) inside the step, the
bytes a fill ending there leaves; planned points closer than CKPT_GAP to the reuse start, to the
prompt's last row or to another of the slot's checkpoints are not taken. A checkpoint takes a free buffer, else it is
saved over the least recently used one (saved, restored or shared longest ago, whichever slot holds it; never a slot's
newest — a resent or edited prompt returns to the newest checkpoint below its end), the engine keeping that one's
chunks (no unmap / map); its chunks (the engine's ckpt_need, KV pool chunks) beyond the running requests'
reservations are given back for it as for a request (kvguard.ckpt_room): the chunk-end checkpoints, oldest first —
and for a prompt-end one (before the last row, a planned point: these are always kept) then the other idle slots'
caches and the other slots' prompt-end checkpoints, least recently used first; a chunk-end one that finds no room is
not taken. A slot's chunk-end checkpoints below a newer one keep one a doubling of position (the lowest in each
[checkpoint_every · 2^j, checkpoint_every · 2^(j+1))). Such a prompt restores the longest checkpoint of a free
slot at or below the common prefix (that slot's entries above it go) and reads the rest — or, when a busy slot holds a
longer one (the same text sent again while it is still read or answered), the free slot idle longest is emptied and
takes it over (engine ckpt_share: the positional caches below it are the busy slot's memory mapped again, as a prefix
cache's shared blocks — nothing read again, no second copy — only the chunks its own rows fall in copied); else the
slot idle longest starts over. A free slot's checkpoint is taken over the same way when restoring it in place would cut
another conversation's history (the prompt leaves that slot's last prompt ≥ CKPT_GAP before its end — the same system
prompt, tools or document — and an empty slot, or one idle longer, is free: _spare). The same bits as reading the
whole prompt.
Memory (kvguard.KvGuard, P125 kv_pool): the slots' caches come from one shared pool; a request is placed when the pool
can hold its prompt + min(max_tokens, server.output_reserve) beside the running requests' reservations (idle slots give
theirs back first), a reply takes more as it grows, and new requests wait while a node's MemAvailable is below
server.memory_floor_gib (the engine first gives back what it can rebuild, its optional mem_reclaim) — each at most
server.memory_wait_seconds, then it ends with an error (HTTP 503); running requests are never cut. A reply that
finds no room to grow ends with "length" — server.pool_full "preempt": it pauses, and when no running request can go on
the newest is preempted and read again later from the text it holds (_unblock, _preempt; its stream goes on).

Each loop iteration: at most one prefill chunk, then one decode step over every decoding sequence (Engine step +
sampling on the GPU: penalties, temperature, min_p, top-k, top-p — deterministic and batch-invariant; the Philox
counter of a draw is the new token's position, so a token never depends on what else ran with it). Prompts being
read share the chunks so a long one does not starve the others: a prompt whose rest fits in one chunk cuts in (the
fewest tokens left first) — it gets its first token after at most the chunk running now; prompts needing more chunks
take turns, one chunk each (the one served longest ago first) — server.prefill_shortest N: the fewest rows left first,
one that waited N chunks' worth of others' rows first. server.prefill_pack: the chosen prompt's piece shares
its call with the other prompts whose rest fits in a chunk (fewest left first) and whose next piece is of its kind —
fills in one fill(PROMPT) of several sequences, last rows in one LAST step (then each one's first token from its own
logit row) — while all the rows stay within a chunk; each prompt's pieces, checkpoints and tokens are the ones it gets
read alone (the engine gives a row the same bits whatever rows share its step); server.prefill_pack_rows: only prompts
with at most that many rows left join the chosen one's call. server.prefill_gather_ms (with
prefill_pack): prompts arriving together are read together — while the HTTP front still makes the prompt of a request
that came in (Scheduler.arrive, until its submit), no prompt's first read starts (the decode round runs; nothing
decoding: the loop waits for that submit), at most prefill_gather_ms after the first waiting prompt came and while a
slot is free for it — so a burst's first prompt is not read alone with the others waiting behind its step; and a
packed LAST step's first drafts come from one spec_draft, not a draft pass each. server.prefill_gather_idle_ms (with
prefill_pack): with nothing decoding, a new prompt's first read also waits until that long after the first waiting
prompt came, whether or not an arrival is pending (a burst spread wider than one request's rendering by the client's
link) — on its own or beside the window. Only the calls change (the same pieces, checkpoints, tokens and drafts). One
screen line per finished request.
Thinking: a budget (server setting or the request's) and the loop guard close the thinking by putting </think> in
place of the next token (it has not run yet, so nothing else changes). tool_choice required / named: the call's
opening tokens follow </think> at once (thinking on) or end the prompt (thinking off). A reply that opens its own blocks
(MODEL: chat.think_open, e.g. a message header before its thinking block) counts only inside its thinking blocks; with
MODEL: chat.think_answer, a thinking the server closed (or whose budget is spent) is not opened again — the opener of
another thinking block becomes the answer block's (else the model thinks on in a new block past the budget).

Draft rounds (decode.draft; block = the model's drafts a round, server/model.py DRAFTS): the decode step is
a speculative round over every decoding sequence — the drafts for each (made at the end of the previous round) are
verified in one target step, and each sequence emits the tokens the target accepts plus the target's own next one
(engine spec_round; the request's own sampling: greedy, or temperature / top_k / top_p / min_p with speculative
acceptance, penalties, its seed). The drafter reads the target's state at the row that produced the anchor (the
round's last token; MODEL: what the drafter reads is the engine's), so drafts always follow a target step of the same
sequence: a prompt's last chunk runs as a plain step whose last row gives the first token and the
first drafts (spec_begin; forced tool-call tokens likewise, _inject). A round verifies every draft (fixed depth), at most
cap − 1 of them. Every rule above holds token for token because a round
never emits past a point where the server could change or end the reply: its cap stops at max_tokens, at the context's
end, at the thinking budget's and the loop guard's first possible forced token, and at a draft that is an end token,
the one-call stop token or (tool_choice forcing pending) </think> — so a forced token is always the round's last, not
yet run, and a slot's history is exactly what plain decoding leaves.
P808 tool_grammar (a request with a grammar matcher, Req.gm — app.py, grammar.py): from its forced call opening on
(thinking off: the first draw; on: the draw after the injected opening) each draw of that sequence is made under the
matcher's next-token mask, sent with the step (spec_mask, used once by the slot's next draw: spec_begin, run, or a
draft round — there one mask a verify row along the drafts, up to the first draft the grammar refuses, Matcher.rows;
the round's cap stops there and at the grammar's end), and the drawn tokens fed to the matcher; no copy round runs for
it — the other sequences keep their drafts and their tokens. The matcher's end ends the constraint; a mask still
pending when the request ends is cleared.
tool_choice auto (Req.gm_arm): unconstrained until the model draws a call's opening token — a round's cap stops at a
draft that is one, so it is the round's last — then that call's rest under a new matcher, up to the call's end token
(a round's last too). A forced token has no target row that produced
it: the engine drops that sequence's drafts (spec_last) and its next round verifies none — one plain target step over
the forced token — whose row the drafts resume from. Greedy requests get plain decoding's tokens bit for bit.
How many drafts a round verifies: every one the drafter made, within the caps (the server does not shorten them; a
drafter's length rule is the engine's — P684 / P809, a cost table). A drafter that ends its own chain (MODEL: e.g. a
stopping rule on the drafts already drawn): a round's drafts (spec_drafts) are already the ones to verify — 1 … block
a sequence — and the rules above apply to them as they are; block (DRAFTS) is the chain's most.
Copy drafts (decode.copy, P168; copy_draft.py): a round with one decoding request whose reply repeats text its history
holds verifies the tokens that followed that text there instead (engine spec_copy: up to decode.copy_rows rows, each
drawn as plain decoding draws it) — under the same caps; rounds shared by several requests are the rounds above. A
copy that goes on makes no drafter drafts; the next draft round drafts from the copy's verify row (spec_draft).
decode.prediction (Req.pred, copy_draft.Pred; the HTTP front parses OpenAI's `prediction`): the client's expected reply
is a second copy source beside the history, in the same rounds under the same rules — never a prompt token, so placement,
reuse, checkpoints and the KV books do not see it; a request without one runs exactly as before.
/metrics' speculative counters (vLLM's names) are counted here: sequence-rounds that verified ≥ 1 draft, verified
drafts (the drafter's and copies), accepted ones (emitted − 1); the rounds of the warm-up (before the scheduler) are
not in them. Drafter rounds alone are also counted per draft position and per slot (accepted / verified), and by the
round's verify rows (the engine's GPU-timed round parts, spec_stats); copy rounds per request on its [req] line. What a
draft round verifies can be the engine's choice (the drafter's own rule, or optional drafter patches the model adds,
e.g. draft_gate — cut where Π σ(conf) falls below the gate; a patch not in patches.def is off), so every verified count
here is the engine's own: each sequence's drafts verified in the round (spec_verified), nothing redone in Python.
Round cost on this thread (the GPU idles meanwhile): one spec_round for all decoding sequences, per sequence the caps (an incremental loop guard: O(periods) a token, not a
scan of its 256-token tail), the round's tokens into the replies. Tokens for the HTTP thread (Req.push) are held
until just before the next long engine call (_flush), whose GIL release lets the HTTP thread do its token work while
the GPU runs instead of between two rounds; the switch interval (GIL_SWITCH_S) bounds what a GIL handover can still
take from this thread. While other requests decode, a prompt's chunk can be read in pieces of server.decode_chunk
rows (each ≥ MIN_PIECE rows, inside the chunk the base reads — past the decode path's rows the prefill kernels give a
row the same bits for any chunk size, the 11-28 rule), so the running replies wait one piece, not a whole chunk;
server.decode_rounds K: after a prompt call, while replies decode, K decode rounds run before the next prompt call
(1: one, the loop's own — each pass a prompt call and a round).

Engine calls: iface 1 (docs/iface.md, server/iface.py; the binding engine/tests/bind/engine.cpp) through link.Mirror
on rank 0 so every other rank replays them — positional arguments only; `peek` = rank 0's engine itself for reads that
change nothing. Every step names its kind (iface.PROMPT / LAST / INJECT / DECODE): the kernels are the binding's table.
  reset(slot) · fill(kind, ids, pos, slot, seq_start, next) · step(kind, ids, pos, slot, seq_start, all_logits, rows) ·
  run(kind, ids, pos, slot, seq_start, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres) → tokens ·
  pen_begin(slot, prompt) · pen_add(slot, toks) · sync(); step also keeps each sequence's last row's draft source
  (MODEL: what the drafter reads) for spec_begin. fill's next (a non-final prompt chunk: [the token after it]; else
  []): the drafter writes the chunk's last row at once, none held over to the next step, so a checkpoint taken
  after the chunk holds the drafter's state as that step expects (a binding without a drafter ignores it).
  spec_begin(slot, temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres, draft) → the first token, sampled from the
    last step's logits row lrow (counter = its position); draft: the drafts from that row's source at once.
  spec_round(slots, draft_next, caps) → per slot the emitted tokens: verifies min(len(drafts), cap − 1) drafts (0: the
    verify row alone), accepts, rolls back, keeps each sequence's accepted row's source, then (draft_next) drafts the
    next round from it. A sequence whose block would pass its cache rows gets no drafts (its next round verifies 0).
  spec_copy(slot, copy, cap, follow, draft_next) → emitted tokens: copy rows in place of drafts; no drafter drafts when
    every copied token and then follow (≥ 0) came out (spec_drafts empty; spec_draft later).
  spec_draft(slots) — drafts from the kept source (only for an anchor that source's row produced: after spec_copy).
  spec_last(slot, token) — the server put token in place of the last one: last = token, drafts dropped.
  peek.spec_drafts(slot) → the drafts the next round verifies (for the caps).
  peek.spec_verified() → per sequence of the last spec_round / spec_copy the drafts it verified (the engine's rule:
    the caps, prob drafts whole, a drafter's own stopping rule, draft_gate).
  peek.spec_stats(reset) → the engine's round totals (verified, accepted, rows, ms_verify / ms_draft / ms_accept /
    ms_commit; optional).
  ckpt_init(n) — n buffers all slots share · ckpt_save(slot, id) → bool (the slot's state at its history into buffer
  id, over what it held: its pool chunks kept when they fit; false: the buffer is empty) · ckpt_restore(slot, id) → q
  (the slot's own checkpoint; its buffers above q emptied; −1: going back below a shared prefix needs copies the pool
  has no chunks for — nothing changed) · ckpt_share(dst, id) → q (dst reset before; another slot's checkpoint: the
  positional chunks below q mapped again, the ones q's rows fall in copied; −1: no chunks for the copies) ·
  ckpt_drop(id) · peek.ckpt_on() · peek.ckpt_need(pos) → pool chunks of one checkpoint at history pos (the layout is the
  engine's) · peek.ckpt_chunks(id) → the chunks buffer id maps · fill_ckpt(kind, ids, pos, slot, seq_start, next, at,
  id) → q (optional, server.checkpoint_inside: a fill of one sequence that saves its state at q ≤ at into buffer id;
  −1: buffer id empty).
  kvguard: peek.kv_on / kv_total / kv_need / kv_held / kv_sole (chunks only that slot maps) / kv_shared(q) (chunks a
  share at q maps from the holder) / kv_copies(q) (chunks it copies) / kv_free, mem_free(), mem_reclaim() (optional:
  memory the engine rebuilds on its next use, given back below the floor).
  prompt_lp(row0, targets, top) → (lp, rank, ids, lps) (optional; Scheduler.lp_ok): the log-probabilities of the last
  step's rows — only for a request that asks (Req.lp, below). prompt_lp_next() (optional; an engine that skips some
  rows' work in a prompt step, e.g. DeepSeek-V4.1's bounded replay): called right before each prompt step of such a
  request — that step computes every row prompt_lp reads; an engine without it is called as before.
  peek.fill_more_rows() → R and fill_more(n) (optional; an engine that can leave out of a prompt fill the work only its
  slot's next prompt step reads, e.g. DeepSeek-V4.1's layers 20 … 39 under bounded replay — R 0: not now): fill_more
  right before a fill of one prompt whose end state nothing else reads (_open: no checkpoint there, no prompt
  log-probabilities) and whose next piece, its own and not packed, reads n ≥ R rows (_piece raises a decode_chunk cut to
  that); the chunk-end checkpoints P146's thinning would drop below the slot's next one are not taken there (the ones
  that stay are, and their fills run whole). A request that ends before that next piece leaves its slot at its newest
  checkpoint below (or empty: _settle). Without the call, or R 0, nothing changes.

Request fields the HTTP front sets (app.py), each off unless the request sends it:
  Req.lp (prompt log-probabilities, /v1/completions echo + logprobs / prompt_logprobs; an engine with prompt_lp): the
    prompt is read from position 0 whatever the slots hold (every row's hidden state is needed: no continuation, no
    checkpoint restored or shared), and right after each of its prompt steps the engine gives the rows' log-probabilities
    of the prompt's next tokens and their top Req.lp tokens (Req.lp_out; the prompt's last row has no target: its top
    tokens, read before the first token is drawn — Req.lp_gen marks a reply whose first token the HTTP front looks up
    there). Nothing else changes: the same steps, checkpoints and tokens.
  Req.salt (vLLM's cache_salt): a slot's history and checkpoints are reused only by a request with the salt they were
    written under (Slot.salt; None = no salt) — a prompt under another salt reads from 0 and reports no cached tokens.
  Req.ignore_eos (vLLM's): an end token is a token like any other — sent on, counted, the reply ends at max_tokens."""
import collections
import queue
import sys
import threading
import time

import iface
import qlog
from copy_draft import MIN_COPY, Copier

try:  # MODEL: server/media.py, a model with image / video inputs (chat.Prompt.media; the tower's rows fed by media.feed)
    import media
except ModuleNotFoundError as e:
    if e.name != "media":
        raise
    media = None
# MODEL (server/media.py, all optional): feed(eng, plan, c0, c1, slot=…) — the chunk's slot as well, for media state
# that is a slot's (e.g. rotary positions of its rows); idle(eng, budget_s) — the loop's gap: once a loop pass, after its
# steps, the media side runs pending work for about budget_s (e.g. a vision tower in slices on every rank through
# engine calls on eng, so replies keep flowing while a picture is encoded; feed finishes what is left) and returns
# whether work remains (the loop then does not wait for a request); place(eng, slot, plan) — a request took slot (its
# caches continued, restored, shared or reset; plan: its prompt's media plan, None for a prompt without media), before
# its first chunk: the slot's media state set — or cleared for a prompt without media (e.g. the rotary positions an
# earlier prompt's images left there); release(item) — a media item whose prompt rows are all fed lets go of its
# payload (the frame's rule without it: _release)
FEED_SLOT = media is not None and "slot" in __import__("inspect").signature(media.feed).parameters
MEDIA_IDLE = getattr(media, "idle", None) if media is not None else None
MEDIA_PLACE = getattr(media, "place", None) if media is not None else None
MEDIA_RELEASE = getattr(media, "release", None) if media is not None else None
MEDIA_IDLE_S = 0.25  # the media side's work a loop pass (its gap between steps)

LOOP_SPAN, LOOP_PERIOD = 256, 8  # loop guard: the last 256 thinking tokens repeat a pattern of ≤ 8 tokens
GIL_SWITCH_S = 0.0005  # Python's switch interval while the scheduler runs (default 5 ms: a GIL handover to the HTTP
                       # thread could hold the next round back that long)
PUSH_DELAY_S = 0.0002  # the pusher starts this long after a wake-up: the engine call has released the GIL by then
MIN_PIECE = 512        # server.decode_chunk: a prompt piece has at least this many rows (well above the decode-path
                       # rows, ≤ 128, so a piece runs the prefill kernels as the whole chunk does)
PLACE_RETRY_S = 0.05   # a request waiting to be placed while nothing runs is tried again this soon
GATHER_POLL_S = 0.002  # server.prefill_gather_ms: a held read (nothing ran) looks again this soon (a submit wakes it)
CKPT_TAIL = 1024       # P146: a checkpoint this many tokens before a prompt's end (the same text, another question)
CKPT_GAP = 512         # P146: planned checkpoints closer than this to the reuse start, the prompt's last row or another
                       # of the slot's checkpoints are not taken


def looping(tail):
    """Is the full tail (LOOP_SPAN tokens) periodic with a period of at most LOOP_PERIOD?"""
    if len(tail) < LOOP_SPAN:
        return False
    t = list(tail)
    return any(all(t[i] == t[i + p] for i in range(LOOP_SPAN - p)) for p in range(1, LOOP_PERIOD + 1))


def loop_room(tail):
    """How many more thinking tokens can come before the loop guard could fire, that token included: after j more, the
    full tail keeps the last LOOP_SPAN − j tokens it has now, so it can only be periodic once those already are (the
    longest periodic suffix now, over the periods ≤ LOOP_PERIOD)."""
    t, n, best = list(tail), len(tail), 0
    for p in range(1, LOOP_PERIOD + 1):
        k = min(p, n)
        while k < n and t[n - 1 - k] == t[n - 1 - k + p]:
            k += 1
        best = max(best, k)
    return max(1, LOOP_SPAN - best)


class Req:
    _n = 0

    def __init__(self, prompt, max_tokens, temp, top_k, top_p, seed, push, label=""):
        Req._n += 1
        self.id, self.label = Req._n, label
        self.prompt, self.max_tokens = prompt, max_tokens
        self.temp, self.top_k, self.top_p, self.seed = temp, top_k, top_p, seed
        self.push = push  # push(tokens: list[int], finish: str | None) from the scheduler thread
        self.cancelled = False
        self.slot = None
        self.state = "wait"  # wait → prefill → decode (⇄ inject) → done
        self.pf = 0  # next prompt position to run
        self.cached = 0
        self.last = None  # last emitted token (not yet run)
        self.n_out = 0
        self.t0, self.t_first = time.time(), None
        self.t_place = self.t_pf = self.t_sse = None  # timing marks (app.timing)
        self.t_chunk = 0.0  # when this request's last prefill chunk ran (prompts needing several chunks take turns)
        self.marks = []  # server.prefill_marks: (prompt position read, time) after each prefill chunk
        # thinking (set by the HTTP front for chat requests that think): budget in thinking tokens (None = none, 0 =
        # answer at once), tokens emitted while thinking, the last LOOP_SPAN of them (loop guard), why the server
        # closed the thinking (if it did)
        self.thinking, self.budget, self.n_think, self.forced = False, None, 0, None
        self.think_pre = True  # (Scheduler.think_open set: before a thinking block — its tokens are not counted)
        self.tail = collections.deque(maxlen=LOOP_SPAN)
        # runs[p]: how many thinking tokens in a row (ending at the newest) equal the one p before them — looping() /
        # loop_room() from these are the module functions over the tail, without scanning it
        self.runs = [0] * (LOOP_PERIOD + 1)
        # tool_choice required / named: force = the tokens to put right after </think> (thinking on),
        # prefix_out = the same tokens already appended to the prompt, emitted first (thinking off), stop_tok = end
        # the reply after this token (named, or parallel_tool_calls false)
        self.force, self.prefix_out, self.stop_tok, self.inj = None, None, None, None
        # P808: the call's grammar matcher (grammar.Matcher: mask() → bytes, accept(tokens) → bool, done) — active once
        # the forced opening is placed (force None); gm_pend: a mask was sent and no draw has used it yet; gm_arm
        # (tool_choice auto, grammar.Arm: trig, new()): no matcher until the model draws trig, then gm = a new one
        self.gm, self.gm_pend, self.gm_arm = None, False, None
        self.min_p, self.pen = 0.0, (1.0, 0.0, 0.0)  # min_p; (repetition, frequency, presence) penalties
        self.n_prompt = len(prompt)  # the prompt without tokens forced onto its end (tool_choice, thinking off)
        self.reuse = "reset"
        self.error = None  # why the server refused it (sent to the client)
        self.retry_after = None  # a refusal the client may retry: seconds (the HTTP front's Retry-After)
        self.t_low = None  # kvguard: when it began waiting while memory is below the floor (None: not waiting so)
        self.cp, self.cp_nodraft = None, False  # P168: copy state (copy_draft.State); a copy went on: no drafter drafts
        self.cpn = [0, 0, 0, 0]  # P168 copy rounds of this request: rounds, taken whole, rows verified, tokens emitted
        self.pred = None  # decode.prediction: the client's predicted reply (copy_draft.Pred) — a copy source only
        self.cend = None  # server.decode_chunk: the end of the prompt chunk being read in pieces
        # *opt* fill_more: the end its next piece reads at least — > pf while the slot's state at pf is open (its last
        # fill was marked: only that piece reads it); else ≤ pf
        self.more_to = 0
        self.ck_plan = []  # P146: planned checkpoint points of this read (last message start, CKPT_TAIL before the end)
        # prompt log-probabilities (the module docstring): lp = the top tokens a row (None: not asked), lp_gen: the
        # reply's first token's too, lp_out = [lp, rank, ids, lps] of the prompt's rows in order (engine prompt_lp)
        self.lp, self.lp_gen, self.lp_out = None, False, None
        self.salt = None         # cache_salt (None: none)
        self.ignore_eos = False  # an end token does not end the reply
        self.arr = None  # server.prefill_gather_ms: Scheduler.arrive's key (the HTTP front), cleared by submit
        self.adm = 0  # its placement's order (the newest placed: the largest)
        # server.prefill_shortest: other prompts' rows read while this prompt waited to be read on (since its last
        # read), and the most of them
        self.skips = self.skips_max = 0
        # server.pool_full preempt: its round is paused (the pool has no room for it to grow); preempted: times it went
        # back to the queue; prompt0 / cached0: its own prompt and reuse while the text it held is read again (prompt)
        self.paused, self.preempts, self.prompt0, self.cached0 = False, 0, None, 0

    @property
    def penalised(self):
        return self.pen != (1.0, 0.0, 0.0)

    def think_tok(self, t):
        """a thinking token into the loop guard's tail"""
        tail, runs, n = self.tail, self.runs, len(self.tail)
        for p in range(1, LOOP_PERIOD + 1):
            runs[p] = runs[p] + 1 if p <= n and tail[-p] == t else 0
        tail.append(t)

    def looping(self):
        """= looping(self.tail): the last LOOP_SPAN tokens are periodic with a period p ≤ LOOP_PERIOD (their
        LOOP_SPAN − p pairs p apart all equal)"""
        if len(self.tail) < LOOP_SPAN:
            return False
        r = self.runs
        return any(r[p] >= LOOP_SPAN - p for p in range(1, LOOP_PERIOD + 1))

    def loop_room(self):
        """= loop_room(self.tail): the longest periodic suffix of the tail is p + runs[p] for its period p"""
        n, r = len(self.tail), self.runs
        return max(1, LOOP_SPAN - max(min(n, p + r[p]) for p in range(1, LOOP_PERIOD + 1)))


class Slot:
    def __init__(self, i):
        self.i, self.hist, self.req, self.used = i, [], None, 0.0  # hist: the tokens the caches hold
        self.ck = {}  # P146: pool buffer → (history position, pool chunks) of the checkpoints this slot holds
        self.media = {}  # first row of each image / video-group run in hist → (digest, group) (feature rows share ids)
        self.salt = None  # the cache_salt its history and checkpoints were written under (Req.salt)
        self.plen = 0  # the prompt length of its last request (the rest of its history: that request's reply)


def _lcp(a, b):
    """length of the common prefix of two token lists (compared in blocks: list equality runs in C)"""
    n, k, B = min(len(a), len(b)), 0, 4096
    while k < n and a[k:k + B] == b[k:k + B]:
        k += B
    if k >= n:
        return n
    while k < n and a[k] == b[k]:
        k += 1
    return k


def _media_rows(P):
    """{first row of each feature run: (digest, group)} of a prompt with media (chat.Prompt.media), else {}"""
    pl = getattr(P, "media", None)
    return {sp.row: (pl.items[sp.item].digest, sp.group) for sp in pl.spans} if pl else {}


def _release(item):
    """the frame's rule for a fed media item (MODEL: media.release instead): every attribute holding a buffer — a numpy
    array, a torch tensor, bytes — is set to None (the decoded pixels / patches the request no longer needs: host memory
    is the GPU's on GB10); its digest, grid and the plan's spans stay (prefix reuse: _media_rows)"""
    for k, v in list(getattr(item, "__dict__", {}).items()):
        if isinstance(v, (bytes, bytearray, memoryview)) or hasattr(v, "nbytes"):
            setattr(item, k, None)


def _media_fed(pl, c1):
    """after the feed of a chunk ending at c1: the items of plan pl whose rows all lie below c1 let go of their payload
    (a request's rows are fed once — its read position only moves on, and a step that fails ends the request)"""
    end = {}
    for sp in pl.spans:
        end[sp.item] = max(end.get(sp.item, 0), sp.row + sp.n)
    for k, e in end.items():
        if e <= c1:
            (MEDIA_RELEASE or _release)(pl.items[k])


def _mlcp(s, P):
    """the common prefix of slot s's history and P, cut at the first feature run whose media differ (_lcp without
    media)"""
    c, rk = _lcp(s.hist, P), _media_rows(P)
    for row in set(rk) | set(s.media):
        if row < c and rk.get(row) != s.media.get(row):
            c = row
    return c


class Scheduler:
    """run() is the engine loop; call it on the thread that initialised the engine."""

    def __init__(self, eng, eos, slots, ctx, chunk, think_end=None, loop_guard=True, block=0, kv=None,
                 checkpoints=128, checkpoint_every=8192, prefill_marks=False, copy=False, copy_rows=64, copy_match=8,
                 prefill_shortest=0,
                 decode_chunk=0, msg_start=(), think_open=None, think_other=(),
                 think_answer=None, ckpt_align=1, ckpt_at_lcp=False, chunk_big=0, copy_shared=0, pack=False, ck_inside=False,
                 gather_ms=0, pack_rows=0, gather_idle_ms=0, decode_rounds=1, prediction=0):
        self.eng, self.eos, self.ctx, self.chunk = eng, set(eos), ctx, chunk
        # server.prefill_pack: the pieces of several prompts being read in one call (_pack; the engine gives a row the
        # same bits whatever rows share its step — docs/iface.md §1.3)
        self.pack = bool(pack)
        # server.prefill_pack_rows (with prefill_pack; 0 = no limit): a prompt joins another's call only while the rows
        # it has left are at most this many (_pack)
        self.pack_rows = max(0, int(pack_rows or 0))
        # server.prefill_gather_ms (with prefill_pack; s): a prompt's first read waits this long at most for the requests
        # the HTTP front is still making prompts for (_hold); _arr: arrive()'s key → its time, cleared by submit
        self.gather = max(0.0, float(gather_ms)) / 1e3 if self.pack else 0.0
        self._arr, self._an, self._held = {}, 0, False
        # server.prefill_gather_idle_ms (with prefill_pack; s): with nothing decoding, a fresh prompt's first read waits
        # this long after it came even with no arrival pending (_hold) — a burst whose requests come further apart than
        # one's rendering; on its own or beside the window
        self.gidle = max(0.0, float(gather_idle_ms or 0)) / 1e3 if self.pack else 0.0
        # server.checkpoint_inside: a planned checkpoint point saved inside the fill that reads past it (the engine's
        # optional fill_ckpt) instead of ending the fill there
        self.ck_in = bool(ck_inside) and hasattr(getattr(eng, "eng", eng), "fill_ckpt")
        # MODEL: server/model.py CKPT_ALIGN (default 1: no change) — prompt cuts (chunk ends, decode_chunk pieces, the
        # prompt-end checkpoint before the last rows, planned checkpoint points) at positions that are multiples of it,
        # so a restored prefix and a fresh prefill split the same row groups (e.g. GLM-5.3: the prefill attention's row
        # pairs 2k, 2k + 1 — model.cc step runs an unpaired row alone)
        self.align = max(1, int(ckpt_align))
        # MODEL: server/model.py CKPT_AT_LCP (default False: no change) — a request may restore a checkpoint AT the
        # common prefix of a slot's history and its prompt, not only below it (_ck_at): for a model whose caches at a
        # position hold nothing of the token there (no drafter row that reads the next token — an MTP layer does), e.g.
        # a generation prompt that ends in a token the next turn renders otherwise (DeepSeek-V4.1: "<think>" →
        # "</think>"), whose prompt-end checkpoint sits exactly at that common prefix
        self.at_lcp = bool(ckpt_at_lcp)
        # MODEL: server/model.py CHUNK_BIG (default 0: off) — a prompt chunk of up to this many rows (an engine that
        # takes it as one step when its memory allows, else as steps of server.chunk — the guaranteed size)
        self.pf_rows = max(chunk, int(chunk_big or 0))
        # server.decode_chunk: prompt rows a prefill step reads while other requests decode (0: the whole chunk)
        self.dchunk = max(MIN_PIECE, decode_chunk) if 0 < decode_chunk < chunk else 0
        # server.decode_rounds (≥ 1): loop passes a prompt call is at least apart while replies decode — the pass of a
        # prompt call runs one decode round, each pass without one another; 1 = a prompt call every pass (as before).
        # _dr: passes since the last prompt call, counted with that pass (starts full: a first prompt is not held)
        self.drounds = max(1, int(decode_rounds or 1))
        self._dr = self.drounds
        # server.prefill_shortest (0: prompts needing several chunks take turns): the prompt with the fewest rows left
        # is read next, one that waited this many chunks' worth of others' rows first (_next_prefill)
        self.shortest = max(0, int(prefill_shortest or 0))
        self._adm = 0  # placements so far (Req.adm)
        # (request, tokens, finish) for the HTTP thread, in order; pushed by the pusher thread while a long engine call
        # runs (_flush), or here when the loop waits / returns
        self._out, self._ev, self._lk, self._pusher = collections.deque(), threading.Event(), threading.Lock(), None
        self.kv = kv  # kvguard.KvGuard: pool admission and the memory watch (None: neither)
        self.think_end, self.loop_guard = think_end, loop_guard
        # MODEL: a protocol whose reply opens its own blocks (chat.think_open; None: the reply starts inside the
        # thinking): a thinking reply counts (budget, loop guard) only inside the blocks think_open opens; a block of
        # another kind (chat.think_other) ends its thinking; a thinking block closed by think_end lets another follow
        self.think_open, self.think_other = think_open, set(think_other or ())
        # MODEL: (with think_open) the answer block's opener, put in place of a thinking block's opener once the
        # server closed the thinking (budget, loop guard) or the budget is spent (None: another block may follow)
        self.think_answer = think_answer if think_open is not None else None
        self.block = block  # draft tokens per round (0 = plain decoding; the engine's draft_init has run)
        self.peek = getattr(eng, "eng", eng)  # reads that change nothing (the drafts) skip the command link
        # P168 copy drafts (decode.copy, with draft rounds): the matcher (rank 0 only; its drafts go as arguments)
        self.copy = Copier(copy_rows, copy_match, pred=bool(prediction)) if copy and block else None
        # decode.prediction (with copy drafts; app.py reads it): a prediction's tokens at most, 0 = the field ignored
        self.pred_max = max(0, int(prediction or 0)) if self.copy else 0
        # decode.copy_shared (the engine's optional spec_round_copy): copies in rounds of several requests too — the
        # engine's logit rows (each request's copy ≤ them / the round's requests − 1 tokens); 0 = rounds of one only
        self.copy_lr = int(copy_shared) if self.copy else 0
        self.slots = [Slot(i) for i in range(slots)]
        # P146 prefix_ckpt: the pool's buffers (server.checkpoints, all slots; 0 = none: a prompt leaving the history
        # part-way reads from 0), the prefill tokens between two chunk-end ones (checkpoint_every), the tokens that open
        # a message (the last message's start is a planned point); free buffers, buffer → its slot, its last use (LRU)
        on = checkpoints > 0 and bool(getattr(self.peek, "ckpt_on", lambda: False)())
        self.ck_n, self.ck_every = (checkpoints if on else 0), max(1, checkpoint_every)
        self.msg_start = set(msg_start or ())
        self.ck_free, self.ck_of, self.ck_t = list(range(self.ck_n - 1, -1, -1)), {}, {}
        self.marks = prefill_marks  # server.prefill_marks: each prefill chunk waited for, its end time kept
        if self.ck_n:
            self.eng.ckpt_init(self.ck_n)
        self.lp_ok = hasattr(self.peek, "prompt_lp")  # the engine's optional prompt_lp (the HTTP front reads it)
        self.lp_next = hasattr(self.peek, "prompt_lp_next")  # *opt*: the next step keeps every row for prompt_lp
        # *opt* fill_more_rows / fill_more: the rows a fill's next prompt step must read for the engine to leave work out
        # of that fill (R; 0: nothing now — read at each fill: a patch switched in process) — _open
        self.more = getattr(self.peek, "fill_more_rows", None)
        self.vstats = getattr(self.peek, "spec_stats", None)
        self.inbox = queue.Queue()
        self.waiting, self.running = [], []
        # running totals (also read by /metrics from the HTTP thread: plain int updates, no lock needed); drafts /
        # draft_tokens / accepted: vLLM's spec_decode_num_drafts / _num_draft_tokens / _num_accepted_tokens
        self.stats = {"requests": 0, "prompt": 0, "cached": 0, "out": 0, "drafts": 0, "draft_tokens": 0, "accepted": 0,
                      # drafter rounds only (not P168 copy rounds), per draft position i: sequence-rounds whose draft i
                      # was accepted (vLLM's spec_decode_num_accepted_tokens_per_pos) / verified
                      "acc_pos": [0] * block, "ver_pos": [0] * block,
                      "slot_pos": {}}  # the same by slot: [sequence-rounds, accepted × block, verified × block]
        # drafter rounds by verify rows (the engine's GPU-timed round parts, spec_stats): [rounds, sequences, verified
        # drafts, accepted drafts, ms verify, ms draft (the next round's drafts), ms accept + commit]
        self.vrows = {}
        # decode steps by sequences: [steps, ms inside the step, ms from this step's start to the next one's (only
        # when no prefill chunk ran in between), steps counted in that wall total]
        self.rstats = {}
        self._prev = None  # (B, start) of the last decode step, None after a prefill chunk
        # drafter rounds by (sequences, the most drafts a sequence verified): [rounds, emitted tokens, ms inside the
        # round, ms from this round's start to the next drafter round's (only when nothing else ran in between: no
        # prefill chunk, forced tokens or copy round), rounds counted in that wall total] (MODEL: model.metrics)
        self.kstats = {}
        self._prevk = None  # ((B, k), start) of the last drafter round, None after anything else
        self.ck_evicted = 0  # P146: checkpoints saved over or dropped for room (MODEL: model.metrics)
        # P146 /metrics: checkpoints saved, not saved for want of room, chunk-end ones dropped below a newer one
        self.ck_saved = self.ck_skipped = self.ck_thinned = 0
        self.ck_mid = set()  # P146: the buffers that hold chunk-end checkpoints (not a planned point / the last row)
        self._media_busy = False  # media.idle has work left (MODEL)
        self.draining, self.deadline, self.error = False, None, None

    def arrive(self):
        """(the HTTP thread) a request came in and its prompt is being made → a key for its Req.arr (submit clears it);
        server.prefill_gather_ms holds prompt reads back for it (_hold — one that never comes, e.g. a refused request,
        ages out with the window). None: no window."""
        if not self.gather:
            return None
        self._an += 1
        self._arr[self._an] = time.time()
        return self._an

    def submit(self, r):
        self.inbox.put(r)
        k = getattr(r, "arr", None)
        if k is not None:  # (after the put: the loop always sees the request or its arrival)
            self._arr.pop(k, None)

    # ---- stopping (called from other threads) ------------------------------------------------------------------
    def drain(self, deadline):
        """Stop when every request has ended; at `deadline` (time.time()) the rest are cut (finish as aborted). run()
        returns then. The loop is woken from a helper thread (a queue put must not run inside a signal handler)."""
        self.deadline = deadline
        self.draining = True
        self.inbox.put(None)

    def fail_all(self, msg):
        """The engine cannot go on (the other rank is gone): every request ends with an error."""
        self.error = msg
        for r in list(self.waiting) + list(self.running):
            r.push([], "error")
        while True:
            try:
                r = self.inbox.get_nowait()
            except queue.Empty:
                break
            if r is not None:
                r.push([], "error")

    def busy(self):
        return len(self.waiting) + len(self.running)

    def counts(self):
        return len(self.running), len(self.waiting) + self.inbox.qsize()

    def slot_status(self):
        """(slot, busy, tokens held) for /metrics"""
        return [(s.i, s.req is not None, len(s.hist)) for s in self.slots]

    # ---- slot choice and prefix reuse -------------------------------------------------------------------------
    def _place(self, r):
        """A free slot for r, by the most of the prompt its caches already hold: one whose whole history the prompt
        continues, or (P146) one's longest checkpoint at or below the common prefix of its history and the prompt
        (restored; a continuation wins a tie, then the slot idle longest); else a busy slot's longer such checkpoint,
        taken over by the free slot idle longest (emptied first; ckpt_share maps the busy slot's caches below it); else
        that slot starts over (also when the pool has no chunks for a restore's or a share's copies — admitted again
        for that — or, nothing running, cannot hold the request beside the checkpoint it would restore). False: no free
        slot yet (or no memory: kvguard); None: refused (it got its error). Image / video rows (a model with media):
        the common prefix ends at the first feature run whose media differ (their placeholder ids are the same; each
        slot keeps its runs)."""
        free = [s for s in self.slots if s.req is None]
        if not free:
            return False
        P = r.prompt
        # what a slot holds is reused only under the request's cache_salt, and not at all for prompt log-probabilities
        # (every row is read); without either field this is the rule above unchanged
        reuse = r.lp is None
        opts, cs = [], {}  # (positions kept, continuation, −used, slot, entry); slot → common prefix
        for s in free:
            if s.hist and reuse and s.salt == r.salt:
                c = cs[s.i] = _mlcp(s, P)
                if c == len(s.hist) < len(P):
                    opts.append((c, 1, -s.used, s.i, None))
                else:
                    q, k = self._ck_at(s, c, len(P), self.at_lcp)
                    if q:
                        opts.append((q, 0, -s.used, s.i, k))
        n, cont, _, i, k = max(opts) if opts else (0, 0, 0, 0, None)
        best, src = self.slots[i], None
        for s in self.slots:  # P146: a busy slot's checkpoint that holds more, taken over (its caches below it shared)
            if reuse and s.salt == r.salt and s.req is not None and s.ck and max(p for p, _ in s.ck.values()) > n:
                q, kk = self._ck_at(s, _mlcp(s, P), len(P), self.at_lcp)
                if q > n:
                    n, cont, src, k = q, 0, s, kk
        if not n or src is not None:
            best = min(free, key=lambda s: s.used)
        elif not cont:  # P146: a free slot's checkpoint — taken over by another free slot when restoring it would cut
            dst = self._spare(best, cs[best.i], free)  # another conversation's history (_spare)
            if dst is not None:
                best, src = dst, best
        if self.kv is not None:
            ok = self.kv.admit(self, r, best, n, src, k)
            if ok is False and src is not None and src.req is None:  # (no room beside the idle source's caches: its
                best, src = src, None                                 # checkpoint restored in place after all)
                ok = self.kv.admit(self, r, best, n, None, k)
            if ok is False and n and not self.running and not self.kv.low:
                # nothing runs that could give chunks back and what the slot keeps (its checkpoint restored) leaves no
                # room: it starts over (the pool holds any request alone) instead of waiting forever
                n = cont = 0
                src = k = None
                ok = self.kv.admit(self, r, best, 0)
            if not ok:
                return ok
        r.cached = 0
        if cont:
            r.cached, r.reuse = n, "continued"
        elif src is not None:
            self._reset(best)
            if self.eng.ckpt_share(best.i, k) == n:
                best.hist = src.hist[:n]
                best.media = {kk: v for kk, v in src.media.items() if kk < n}
                self.ck_t[k] = time.time()
                r.cached, r.reuse = n, f"shared from slot {src.i}"
            else:  # (−1: no chunks for its copies — the slot is empty, r admitted for the shared part: again)
                ok = self._readmit(r, best)
                if not ok:
                    return ok
        elif n:
            if self.eng.ckpt_restore(best.i, k) == n:
                best.hist = best.hist[:n]
                best.media = {kk: v for kk, v in best.media.items() if kk < n}
                for kk in [kk for kk, (p, _) in best.ck.items() if p > n]:  # (the engine emptied them)
                    self._ck_gone(best, kk)
                self.ck_t[k] = time.time()
                r.cached, r.reuse = n, "via checkpoint"
            else:  # (−1: no chunks for its copies, nothing changed — r admitted for the kept part: again, from 0)
                ok = self._readmit(r, best)
                if not ok:
                    return ok
                self._reset(best)
        else:
            self._reset(best)
        s = r.slot = best
        s.req, s.salt = r, r.salt
        s.plen = len(P if r.prompt0 is None else r.prompt0)
        self._adm += 1
        r.adm = self._adm
        r.pf = r.cached
        r.ck_plan = self._ck_plan(r, s)
        if MEDIA_PLACE is not None:  # MODEL: the slot's media state for this prompt (server/media.py place)
            MEDIA_PLACE(self.eng, s.i, getattr(P, "media", None))
        if r.penalised:
            self.eng.pen_begin(s.i, r.prompt[:r.n_prompt])
            if r.prompt0 is not None:  # (a preempted request read again: the tokens it generated count as before)
                self.eng.pen_add(s.i, list(P[len(r.prompt0):]))
        r.state, r.t_place = "prefill", time.time()
        return True

    def _readmit(self, r, s):
        """A restore or share that found no chunks for its copies (−1): r was admitted for the positions it would have
        kept — admitted again for slot s starting over (kvguard: False = wait, None = refused)."""
        return True if self.kv is None else self.kv.admit(self, r, s, 0)

    def _spare(self, s, c, free):
        """P146: a prompt that shares c positions with free slot s's history and would restore s's checkpoint in place
        → the free slot to take it over instead (ckpt_share from the idle s: its caches below the checkpoint mapped
        again, s keeps its whole history and checkpoints), or None (restore in place). Taken over when the prompt leaves
        s's last prompt at least CKPT_GAP before that prompt's end — another conversation that starts with the same text
        (system prompt, tool definitions, a document), whose read would otherwise cut s's history back to the shared
        part — into an empty free slot, else the free slot idle longest if it was idle longer than s (the order the
        pool gives idle slots back in). Closer to that end (that conversation's next turn without the last reply's
        reasoning, the same prompt again, an edited last message) or no such slot: in place, as before. The same
        tokens either way."""
        if min(s.plen, len(s.hist)) - c < CKPT_GAP:
            return None
        other = [x for x in free if x is not s]
        empty = [x for x in other if not x.hist and not x.ck]
        if empty:
            return min(empty, key=lambda x: x.used)
        o = min(other, key=lambda x: x.used, default=None)
        return o if o is not None and o.used < s.used else None

    def _reset(self, s):
        """slot s starts over (its caches and checkpoints back to the pool)"""
        self.eng.reset(s.i)
        for k in list(s.ck):  # (the engine emptied them)
            self._ck_gone(s, k)
        s.hist, s.media = [], {}

    def _settle(self, s):
        """*opt* fill_more: slot s's state at its history's end is open (a marked fill's next piece never ran — its
        request ended): back to its newest checkpoint below (ckpt_restore; its entries above gone), else it starts over —
        never continued from there"""
        q, k = self._ck_at(s, len(s.hist), len(s.hist) + 1) if self.ck_n else (0, None)
        if q and self.eng.ckpt_restore(s.i, k) == q:
            s.hist = s.hist[:q]
            s.media = {kk: v for kk, v in s.media.items() if kk < q}
            for kk in [kk for kk, (p, _) in s.ck.items() if p > q]:
                self._ck_gone(s, kk)
            self.ck_t[k] = time.time()
        else:
            self._reset(s)

    # ---- P146 prefix checkpoints --------------------------------------------------------------------------------
    @staticmethod
    def _ck_at(s, c, L, at=False):
        """(position, entry) of slot s's longest checkpoint a prompt of L tokens sharing c with its history can start
        from (< L: the prompt's last row still runs, for its logits), else (0, None). Below c, not at it: a drafter
        that reads the token after a row (an MTP layer's row q − 1 holds the token at q, written with the fill that
        ended there) restored at c would hold the history's token at c, not the prompt's — only its drafts differ, but
        a restore below c drafts what the cold read drafts too (the same seeded text)"""
        q, k = 0, None
        for kk, (p, _) in s.ck.items():
            if q < p and (p <= c if at else p < c) and p < L:  # (at: CKPT_AT_LCP, a request's placement)
                q, k = p, kk
        return q, k

    def _ck_gone(self, s, k):
        """buffer k of slot s is empty now (the engine's side done): back to the free ones"""
        del s.ck[k]
        self.ck_of.pop(k, None)
        self.ck_t.pop(k, None)
        self.ck_mid.discard(k)
        self.ck_free.append(k)

    def _ck_drop(self, s, k):
        self.eng.ckpt_drop(k)
        self._ck_gone(s, k)

    def _ck_lru(self, avoid=()):
        """the least recently used checkpoint (saved, restored or shared longest ago) of any slot but each slot's newest
        and `avoid` → (slot, buffer), or None"""
        newest = {max(s.ck.items(), key=lambda kv: kv[1][0])[0] for s in self.slots if s.ck}
        c = [(t, k) for k, t in self.ck_t.items() if k not in newest and k not in avoid]
        if not c:
            return None
        k = min(c)[1]
        return self.ck_of[k], k

    def _ck_take(self, s, mid=False):
        """A checkpoint of slot s at its history: a prompt-end one (before a prompt's last row, a planned point) or,
        mid, a prefill chunk's end — its buffer and chunks as _ck_buf finds them (a prompt-end one gets room as a
        request does; a chunk-end one only from older chunk-end ones); else none. Then s's chunk-end checkpoints below
        it are thinned (_ck_thin)."""
        q = len(s.hist)
        # (any length: a short prompt's end is where its next turn leaves the history — the template drops the
        # reply's reasoning unless thinking is preserved — and the chunks come back first when the pool is short)
        if not self.ck_n or q < 1 or any(p == q for p, _ in s.ck.values()):
            return
        k = self._ck_buf(self.peek.ckpt_need(q), s, not mid)
        if k is None:
            return
        if self.eng.ckpt_save(s.i, k):
            self._ck_new(s, k, q, mid)
        else:  # (the buffer is empty)
            self.ck_of.pop(k, None)
            self.ck_t.pop(k, None)
            self.ck_free.append(k)
            self.ck_skipped += 1

    def _ck_new(self, s, k, q, mid=False):
        """buffer k holds slot s's checkpoint at q now (the engine's save done): the books, then the thinning"""
        s.ck[k] = (q, self.peek.ckpt_chunks(k))
        self.ck_of[k], self.ck_t[k] = s, time.time()
        if mid:
            self.ck_mid.add(k)
        self.ck_saved += 1
        self._ck_thin(s, q)

    def _ck_thin(self, s, q):
        """P146: slot s's chunk-end checkpoints below its new one at q keep one a doubling of position — the lowest in
        each [checkpoint_every · 2^j, checkpoint_every · 2^(j+1)) — the others dropped: a long read keeps about
        log2(length / checkpoint_every) of them, not one every checkpoint_every (the planned and last-row ones stay)"""
        seen = set()
        for k, (p, _) in sorted(s.ck.items(), key=lambda e: e[1][0]):
            if k in self.ck_mid and p < q:
                j = (p // self.ck_every).bit_length()
                if j in seen:
                    self._ck_drop(s, k)
                    self.ck_thinned += 1
                seen.add(j)

    def _ck_buf(self, need, s, must=True):
        """a buffer for slot s's checkpoint of `need` pool chunks → its id, or None (counted skipped). The buffer: a
        free one, else the least recently used one (never a slot's newest: a resent or edited prompt returns to the
        newest checkpoint below its end; server.checkpoints is the count) saved over — taken out of its slot's books,
        the engine keeping its chunks (no unmap / map). The chunks beyond the running requests' reservations: given
        back as for a request (kvguard.ckpt_room: chunk-end checkpoints, oldest first; must — a prompt-end one — then
        the other idle slots' caches and the other slots' prompt-end checkpoints, least recently used first; never s's
        own nor a running request's reservation)."""
        k, v, back = None, None, 0
        if not self.ck_free:
            v = self._ck_lru()
            if v is None:
                self.ck_skipped += 1
                return None
            k, back = v[1], v[0].ck[v[1]][1]
        if self.kv is not None and not self.kv.ckpt_room(self, max(0, need - back), s, must, {k}):
            self.ck_skipped += 1
            return None
        if k is None or k in self.ck_free:  # (a free one — or the one to save over went with its idle slot's caches)
            return self.ck_free.pop()
        del v[0].ck[k]  # (saved over: the engine replaces it)
        self.ck_of.pop(k, None)
        self.ck_t.pop(k, None)
        self.ck_mid.discard(k)
        self.ck_evicted += 1
        return k

    def _ck_plan(self, r, s):
        """P146 points this read takes a checkpoint at besides its chunk ends and its last row: the start of its last
        message (the second-to-last message-opening token: the last opens the reply) and CKPT_TAIL before its end —
        each at least CKPT_GAP past the reuse start, before the last row and from the slot's other checkpoints"""
        if not self.ck_n:
            return []
        P, L = r.prompt, len(r.prompt)
        cand = [L - CKPT_TAIL]
        if self.msg_start and L - r.pf > 2 * CKPT_GAP:
            rev, hits = P[r.pf:][::-1], []  # (list.index: C speed)
            for t in self.msg_start:
                try:
                    j = rev.index(t)
                    hits.append(j)
                    hits.append(rev.index(t, j + 1))
                except ValueError:
                    pass
            if len(hits) >= 2:
                cand.append(L - 1 - sorted(hits)[1])
        have, want = [p for p, _ in s.ck.values()] + [r.pf, L - 1], []
        for d in sorted(x - x % self.align for x in cand):
            if r.pf + CKPT_GAP <= d <= L - 1 - CKPT_GAP and all(abs(d - h) >= CKPT_GAP for h in have + want):
                want.append(d)
        return want

    # ---- prefill ------------------------------------------------------------------------------------------------
    def _next_prefill(self, pf):
        """The prompt whose next chunk runs: one that finishes within a chunk cuts in (fewest left first); else the
        one whose last chunk ran longest ago. server.prefill_shortest N: the one with the fewest rows left (then the one
        placed first) — but a prompt that waited while N chunks' worth of other prompts' rows were read (since its own
        last read) goes first (the one that waited the most rows, then the one placed first): a long prompt that came
        first gets its first token as if read alone, and none waits more than about N chunks of others at a time
        (gr8's shortest-remaining-first with its aging cap, counted in rows: a prompt's short calls — a planned
        checkpoint's cut, its 1-row last step — count as what they read)."""
        if self.shortest:
            old = [r for r in pf if r.skips >= self.shortest * self.chunk]
            if old:
                return max(old, key=lambda r: (r.skips, -r.adm))
            return min(pf, key=lambda r: (len(r.prompt) - r.pf, r.adm))
        short = [r for r in pf if len(r.prompt) - r.pf <= self.chunk]
        if short:
            return min(short, key=lambda r: len(r.prompt) - r.pf)
        return min(pf, key=lambda r: r.t_chunk)

    def _packable(self, r):
        """server.prefill_pack: may r's next piece share a call — its rest fits in a chunk, and it has neither prompt
        log-probabilities (read step by step) nor media (fed by chunk), and its slot's state is not open (*opt*
        fill_more: the piece after a marked fill is read alone)"""
        return (len(r.prompt) - r.pf <= self.chunk and r.lp is None and not getattr(r.prompt, "media", None)
                and r.more_to <= r.pf)

    def _pack(self, pf, r):
        """server.prefill_pack: the prompts read with r (the _next_prefill choice) in one call → (requests, their
        pieces) or None (r alone): r first, then the other prompts whose rest fits in a chunk, fewest left first, whose
        next piece is of r's kind — a fill (rows before the prompt's end) or a LAST step (its last rows) — while all the
        pieces' rows stay within server.chunk (server.decode_chunk while others decode). Each piece is cut by the
        single-prompt rules (_piece: chunk ends, P146's planned points and prompt-end checkpoint, CKPT_ALIGN); no
        checkpoint is saved inside a packed fill. server.prefill_pack_rows: only prompts with at most that many rows
        left join r (r itself may have more) — a step of a few thousand rows already runs at the prefill's row rate, so
        a longer prompt taken along only makes r and the others in the call wait for its rows (their first tokens move
        to about the time the last of them would get its own read alone), while one step fewer saves only the step's
        fixed part."""
        if not self._packable(r):
            return None
        cap = self.dchunk if self.dchunk and any(x.state in ("decode", "inject") for x in self.running) else self.chunk
        p0 = self._piece(r, False)
        last = p0[1] == len(r.prompt)
        rs, pcs, n = [r], [p0], p0[1] - p0[0]
        lim = self.pack_rows or self.chunk
        for x in sorted((x for x in pf if x is not r and self._packable(x) and len(x.prompt) - x.pf <= lim),
                        key=lambda x: len(x.prompt) - x.pf):
            pc = self._piece(x, False)
            if (pc[1] == len(x.prompt)) == last and n + pc[1] - pc[0] <= cap:
                rs.append(x)
                pcs.append(pc)
                n += pc[1] - pc[0]
        return (rs, pcs) if len(rs) > 1 else None

    def _hold(self, pf):
        """server.prefill_gather_ms: hold the prompts' reads back this loop pass — while a request whose prompt the HTTP
        front is still making (arrive, not yet submitted) could join their first call: none of them read yet, a slot
        free for it, less than the window since the first of them came (its Req.t0). Arrivals older than the window are
        dropped (a request that never came). server.prefill_gather_idle_ms: with nothing decoding (every running
        request a prompt being read), also while less than that since the first of them came, arrival or not."""
        if not (self.gather or self.gidle) or any(r.pf > r.cached for r in pf):
            return False
        now = time.time()
        age = now - min(r.t0 for r in pf)
        if age >= max(self.gather, self.gidle) or all(s.req is not None for s in self.slots):
            return False
        if age < self.gidle and all(r.state == "prefill" for r in self.running):
            return True  # (idle: a burst's later requests may not have reached the server yet)
        if age >= self.gather or not self._arr:
            return False
        live = False
        for k, t in self._arr.copy().items():  # (a copy: the HTTP thread adds and clears entries)
            if now - t >= self.gather:
                self._arr.pop(k, None)
            else:
                live = True
        return live

    def _args(self, rs, ctrs):
        """run()'s per-sequence sampling arguments (positional: the command link forwards no keywords)"""
        return ([r.temp for r in rs], [r.top_k for r in rs], [r.top_p for r in rs], [r.min_p for r in rs],
                [r.seed for r in rs], ctrs, [r.pen[0] for r in rs], [r.pen[1] for r in rs], [r.pen[2] for r in rs])

    def _piece(self, r, inside=True):
        """The next piece of r's prompt → (c0, c1, end1, plan, ins): rows [c0, c1); end1: P146's checkpoint at
        len − 1 after it; plan: the planned checkpoint point it ends at (0: none); ins: the planned point saved inside
        the fill (server.checkpoint_inside, the engine's fill_ckpt; 0: none). Chunks of server.chunk rows from where it
        starts reading; with server.decode_chunk, while other requests decode, a piece of one (MIN_PIECE ≤ rows, the
        chunk's rest ≥ MIN_PIECE) — the chunk-end checkpoints only at a chunk's end, so the same steps' worth as reading
        it whole; a planned checkpoint point (P146) ends the fill there — or, inside (a fill of one prompt), is saved
        inside it (the fill then ends at the next planned point, if any). *opt* fill_more: the piece after a marked fill
        reads at least to r.more_to (a decode_chunk cut below it raised; _open checked that nothing else cuts below)."""
        P = r.prompt
        c0 = r.pf
        A = self.align

        def al(x):  # (a cut at the largest multiple of A ≤ x that is past c0; else x)
            y = x - x % A
            return y if y > c0 else x

        if r.cend is None or r.cend <= c0:
            r.cend = self._chunk_end(r, c0)
        c1 = r.cend
        if self.dchunk and c1 - c0 > self.dchunk and any(x.state in ("decode", "inject") for x in self.running):
            c1 = al(c0 + self.dchunk)
            if r.cend - c1 < MIN_PIECE:
                c1 = r.cend
        if c0 < r.more_to and c1 < r.more_to:  # *opt* fill_more (the cut's rule above, at more_to)
            c1 = r.more_to if r.cend - r.more_to >= MIN_PIECE else r.cend
        # P146: the prompt's last row runs as a step of its own, after a checkpoint at len(P) − 1 — the same prompt sent
        # again (and a next turn that leaves the history at this prompt's end) restores there and runs that one row
        # (a checkpoint at the prompt's end can't serve it: its last row must run again for its logits)
        end1 = self.ck_n and len(P) >= 2 and c1 == len(P)
        q = (len(P) - 1) - (len(P) - 1) % A  # (CKPT_ALIGN: the largest aligned point ≤ len(P) − 1; the rows after it run
        if end1 and q > c0:                  # as the last step — A 1: len(P) − 1)
            c1 = q
        # P146: a planned point inside the chunk or at its end: the fill ends there (a point is before the last row) —
        # server.checkpoint_inside: a point strictly inside the fill is saved inside it instead (the engine's fill_ckpt),
        # the fill then ending at the next planned point if there is one
        plan = min((d for d in r.ck_plan if c0 < d <= c1 and d < len(P) - 1), default=0)
        ins = 0
        if inside and plan and self.ck_in and plan < c1 < len(P):
            ins, plan = plan, min((d for d in r.ck_plan if plan < d <= c1 and d < len(P) - 1), default=0)
        if plan:
            c1, end1 = plan, False
        return c0, c1, end1, plan, ins

    def _chunk_end(self, r, c0):
        """the end of r's chunk that starts at c0: server.chunk (CHUNK_BIG) rows on, cut at CKPT_ALIGN (_piece's al)"""
        n = len(r.prompt)
        e = min(n, c0 + self.pf_rows)
        if e < n:
            y = e - e % self.align
            e = y if y > c0 else e
        return e

    def _cut(self, r, c0):
        """*opt* fill_more: the end of r's piece from c0 as _piece cuts it, decode_chunk aside and every planned point a
        cut (fill_ckpt aside) — no state changed"""
        P = r.prompt
        e = r.cend if r.cend is not None and r.cend > c0 else self._chunk_end(r, c0)
        if self.ck_n and len(P) >= 2 and e == len(P):
            q = (len(P) - 1) - (len(P) - 1) % self.align
            if q > c0:
                e = q
        return min([e] + [d for d in r.ck_plan if c0 < d <= e and d < len(P) - 1])

    def _open(self, r, c1, end1, plan, ins):
        """*opt* fill_more (an engine that can leave out of a fill the work only its slot's next prompt step reads): r's
        fill ending at c1 is marked when nothing else reads its end state — no checkpoint there (a planned point, the
        prompt-end one, or a chunk-end one that stays: P146's thinning keeps the lowest chunk-end checkpoint of each
        doubling of position, so one whose doubling holds one of the slot's already would be dropped below its next one
        and is not taken), no prompt log-probabilities, no fill_ckpt — and r's next piece, read alone (_packable), reads
        the engine's fill_more_rows R before any cut that stays (its chunk's end, a planned point, the prompt-end
        checkpoint; a decode_chunk cut is raised: _piece). → the end that piece reads at least (≥ c1 + R, at CKPT_ALIGN
        where it can be), 0: a plain fill"""
        R = int(self.more()) if self.more is not None else 0
        P, s = r.prompt, r.slot
        if R <= 0 or r.lp is not None or ins or plan or end1 or c1 >= len(P):
            return 0
        if self.ck_n and c1 == r.cend and c1 - max((p for p, _ in s.ck.values()), default=0) >= self.ck_every:
            j = (c1 // self.ck_every).bit_length()  # (_ck_thin's doublings)
            if not any(k in self.ck_mid and p < c1 and (p // self.ck_every).bit_length() == j
                       for k, (p, _) in s.ck.items()):
                return 0  # (a chunk-end checkpoint that stays: taken after a whole fill)
        e = self._cut(r, c1)
        if e - c1 < R:
            return 0
        return min(e, -(-(c1 + R) // self.align) * self.align)

    def _prefill_chunk(self, r):
        """The next piece of r's prompt (_piece), read alone: a fill — or its last rows: the first token"""
        s, P = r.slot, r.prompt
        c0, c1, end1, plan, ins = self._piece(r)
        n = c1 - c0
        self._flush()
        if getattr(P, "media", None):  # image / video rows of this chunk: the tower's embeddings (server/media.py)
            if FEED_SLOT:
                media.feed(self.eng, P.media, c0, c1, slot=s.i)
            else:
                media.feed(self.eng, P.media, c0, c1)
            s.media.update({k: v for k, v in _media_rows(P).items() if c0 <= k < c1})
            _media_fed(P.media, c1)
        if r.lp is not None and self.lp_next:  # (the step below runs every row: prompt_lp reads them)
            self.eng.prompt_lp_next()
        if c1 < len(P):
            # the next token goes with the chunk: the drafter writes its last row now (none held over), so a checkpoint
            # here holds the drafter's state as a later step from it expects (a restore = the cold read, drafts too)
            more = self._open(r, c1, end1, plan, ins)
            if ins:
                self._fill_inside(r, c0, c1, ins)
            else:
                if more:  # *opt* fill_more: only r's next piece (≥ more − c1 rows) reads this fill's end state
                    self.eng.fill_more(more - c1)
                self.eng.fill(iface.PROMPT, P[c0:c1], list(range(c0, c1)), [s.i], [0, n], [P[c1]])
            if r.lp is not None:
                self._lp_rows(r, c0, c1, P[c1])
            if self.marks:  # this chunk finished (rank 0's GPU only; the steps are in lockstep), then its time
                self.peek.sync()
            self._filled(r, c0, c1, end1, plan, time.time(), more)
            return
        if end1:
            self._ck_take(s)  # P146: at len(P) − 1 (the prompt's rest was one row: no fill before it)
        if self.block:  # draft rounds: a plain step (its logits row gathered), the first token and the first drafts from it
            self.eng.step(iface.LAST, P[c0:c1], list(range(c0, c1)), [s.i], [0, n], False, [])
            if r.lp is not None:  # (before the first drafts: a drafter may run through the step's buffers)
                self._lp_rows(r, c0, c1, -1)
            self._gm_send([r])
            t = self._begin(r)
        else:  # (the kernels of a LAST step are the binding's table, docs/iface.md §1.3)
            self._gm_send([r])
            t = self.eng.run(iface.LAST, P[c0:c1], list(range(c0, c1)), [s.i], [0, n], *self._args([r], [len(P)]))[0]
            if r.lp is not None:
                self._lp_rows(r, c0, c1, -1)
        self._first(r, c0, c1, t)

    def _filled(self, r, c0, c1, end1, plan, t, more=0):
        """the books after a fill of r's rows [c0, c1) (finished at t with server.prefill_marks): its history, the copy
        matcher, P146's checkpoints at the fill's end (a planned point, every checkpoint_every prefill tokens, len − 1)
        — none after a fill marked by *opt* fill_more (more: the end r's next piece reads at least, _open)"""
        s, P = r.slot, r.prompt
        if self.marks:
            r.marks.append((c1, t))
        s.hist += P[c0:c1]
        r.pf = c1
        if more:
            r.more_to = more
        if self.copy:
            self._copy_sync(s)
        if plan:
            r.ck_plan.remove(plan)
        if plan or end1 or (not more and self.ck_n and c1 == r.cend and
                            c1 - max((p for p, _ in s.ck.values()), default=0) >= self.ck_every):
            # P146: a planned point, every checkpoint_every prefill tokens (mid: a chunk-end one), and at len(P) − 1
            self._ck_take(s, mid=not (plan or end1))

    def _first(self, r, c0, c1, t):
        """the books after r's last rows [c0, c1) ran: its history, the first token t out (thinking, forcing)"""
        s = r.slot
        s.hist += r.prompt[c0:c1]
        r.pf = c1
        if self.copy:
            self._copy_sync(s)
        if r.prompt0 is not None:  # server.pool_full preempt: the text it held is read again — its next token now
            r.prompt, r.cached, r.prompt0 = r.prompt0, r.cached0, None
            r.t_pf = time.time()
        else:
            r.t_pf = r.t_first = time.time()
        if self.marks:
            r.marks.append((c1, r.t_pf))
        r.state = "decode"
        self._deliver(r, t)
        if self.block:
            self._forced(r, t)

    def _fill_inside(self, r, c0, c1, at):
        """server.checkpoint_inside: the fill of r's rows [c0, c1) that also saves the slot's state at the planned point
        `at` (c0 < at < c1) — the engine's fill_ckpt, at the largest point ≤ at its state allows — into a buffer taken
        as _ck_take takes one (none: a plain fill, the point dropped). The buffer counts as free until the engine says
        it holds the save (a refusal, or a KV pool full the call throws, leaves it empty)."""
        s, P = r.slot, r.prompt
        args = (iface.PROMPT, P[c0:c1], list(range(c0, c1)), [s.i], [0, c1 - c0], [P[c1]])
        r.ck_plan.remove(at)
        k = self._ck_buf(self.peek.ckpt_need(at), s)
        if k is None:
            self.eng.fill(*args)
            return
        self.ck_of.pop(k, None)
        self.ck_t.pop(k, None)
        self.ck_free.append(k)
        q = self.eng.fill_ckpt(*args, at, k)
        if q < 1:
            self.ck_skipped += 1
            return
        if any(p == q for p, _ in s.ck.values()):  # (the engine's point is one the slot holds already)
            self.eng.ckpt_drop(k)
            return
        self.ck_free.remove(k)
        self._ck_new(s, k, q)

    def _read_many(self, g):
        """server.prefill_pack: one call over several prompts' pieces (g = (requests, their _piece), all fills or all
        last pieces; slots, rows and next tokens in the requests' order): fill(PROMPT) — then each one's books and
        checkpoints as alone — or the LAST step (draft rounds: step, then each one's first token and drafts from its
        logit row: the step's rows are the sequences' last rows in order — server.prefill_gather_ms: the first tokens,
        then their drafts in one spec_draft, one draft pass instead of one each; plain decoding: run with each one's
        sampling)"""
        rs, pcs = g
        ids, pos, sl, ss, nx = [], [], [], [0], []
        for r, (c0, c1, *_) in zip(rs, pcs):
            ids += r.prompt[c0:c1]
            pos += range(c0, c1)
            sl.append(r.slot.i)
            ss.append(len(ids))
            if c1 < len(r.prompt):
                nx.append(r.prompt[c1])
        self._flush()
        if nx:
            self.eng.fill(iface.PROMPT, ids, pos, sl, ss, nx)
            if self.marks:
                self.peek.sync()
            t = time.time()
            for r, (c0, c1, end1, plan, _) in zip(rs, pcs):
                self._filled(r, c0, c1, end1, plan, t)
            return
        for r, (c0, c1, end1, _, _) in zip(rs, pcs):
            if end1:
                self._ck_take(r.slot)  # P146: at len(P) − 1 (the prompt's rest was one row: no fill before it)
        if self.block:
            self.eng.step(iface.LAST, ids, pos, sl, ss, False, [])
            self._gm_send(rs)
            if self.gather:  # server.prefill_gather_ms: their first drafts in one pass (each from its kept LAST row)
                toks = [self._begin(r, b, False) for b, r in enumerate(rs)]
                self.eng.spec_draft(sl)
            else:
                toks = [self._begin(r, b) for b, r in enumerate(rs)]
        else:
            self._gm_send(rs)
            toks = self.eng.run(iface.LAST, ids, pos, sl, ss, *self._args(rs, [len(r.prompt) for r in rs]))
        for r, (c0, c1, *_), t in zip(rs, pcs, toks):
            self._first(r, c0, c1, t)

    def _lp_rows(self, r, c0, c1, nxt):
        """Prompt log-probabilities of the rows [c0, c1) the last step read (engine prompt_lp, every rank): each row's
        target is the prompt's next token, the last row's nxt (the token after the chunk; −1 for the prompt's last row:
        no target — its top tokens are what the reply's first token is looked up in, Req.lp_gen)"""
        out = self.eng.prompt_lp(0, list(r.prompt[c0 + 1:c1]) + [nxt], r.lp)
        if r.lp_out is None:
            r.lp_out = [[], [], [], []]
        for acc, x in zip(r.lp_out, out):
            acc += x

    # ---- decode -------------------------------------------------------------------------------------------------
    def _round(self, rs):
        t0 = time.perf_counter()
        B = len(rs)
        if self._prev is not None:
            x = self.rstats[self._prev[0]]
            x[2] += 1e3 * (t0 - self._prev[1])
            x[3] += 1
        pos = [len(r.slot.hist) for r in rs]
        self._flush()
        self._gm_send(rs)
        toks = self.eng.run(iface.DECODE, [r.last for r in rs], pos, [r.slot.i for r in rs], list(range(B + 1)),
                            *self._args(rs, [p + 1 for p in pos]))
        x = self.rstats.setdefault(B, [0, 0.0, 0.0, 0])
        x[0] += 1
        x[1] += 1e3 * (time.perf_counter() - t0)
        self._prev = (B, t0)
        for r, t in zip(rs, toks):
            r.slot.hist.append(r.last)
            self._deliver(r, t)

    def _no_reopen(self, r):
        """r may not open another thinking block (think_answer set): the server closed its thinking or its budget is
        spent."""
        return self.think_answer is not None and bool(
            r.forced or (r.thinking and r.budget is not None and r.n_think >= r.budget))

    def _think(self, r, t):
        """Thinking budget / loop guard: t, or </think> in its place."""
        if t == self.think_open and self._no_reopen(r):  # (think_answer) the answer block's opener instead
            if r.thinking:
                r.thinking, r.forced = False, r.forced or "budget"
            return self.think_answer
        if r.thinking and self.think_end is not None:
            if self.think_open is not None and r.think_pre:  # between blocks: only a thinking block counts
                if t == self.think_open:
                    r.think_pre = False
                elif t in self.think_other:
                    r.thinking = False
            elif t == self.think_end:
                if self.think_open is None:
                    r.thinking = False
                else:
                    r.think_pre = True
            elif t in self.think_other:  # (a block of another kind opened inside an unclosed thinking block)
                r.thinking = False
            else:
                r.n_think += 1
                r.think_tok(t)
                why = ("budget" if r.budget is not None and r.n_think >= r.budget else
                       "loop" if self.loop_guard and r.looping() else None)
                if why and t not in self.eos:
                    t, r.thinking, r.forced = self.think_end, False, why
        return t

    def _deliver(self, r, t):
        """A new token t (not run yet): thinking budget / loop guard, tool_choice forcing, then out."""
        self._take(r, [t])

    def _take(self, r, toks):
        """New tokens, only the last one not run yet (a spec round's cap makes any token the server would change or end
        the reply on its last): thinking budget / loop guard, tool_choice forcing, then out."""
        out = [self._think(r, t) for t in toks]
        r.last = out[-1]
        if self._gm(r):  # P808: the drawn token(s) into the call's grammar (its mask chose them)
            r.gm_pend = False
            if not r.gm.accept(out):
                qlog.warn("grammar", f"#{r.id}: token(s) {out} outside the call's grammar — the rest is not constrained")
                r.gm = None
            elif r.gm.done:
                r.gm = None
        elif r.gm_arm is not None and r.force is None and r.gm_arm.trig in out:
            # P808 auto: the model opened a call (the round's last token, _cap) → its rest under the call's grammar
            m = r.gm_arm.new()
            rest = out[out.index(r.gm_arm.trig) + 1:]
            if not m.accept(rest):
                qlog.warn("grammar", f"#{r.id}: token(s) {rest} outside the call's grammar — this call is not constrained")
            elif not m.done:
                r.gm = m
        if r.force and not r.thinking and r.last == self.think_end:  # the call's opening follows </think> at once
            r.state, r.inj, r.force = "inject", list(r.force), None
        self._emit(r, out)

    # ---- P808 tool_grammar ------------------------------------------------------------------------------------------
    @staticmethod
    def _gm(r):
        """r decodes under its call grammar now (a matcher, and the forced opening placed)"""
        return r.gm is not None and r.force is None

    def _gm_send(self, rs, rows=None):
        """the next-token mask of each constrained sequence of rs, for the engine's next draw of its slot (rows: a draft
        round's, per sequence — its masks along its drafts, Matcher.rows)"""
        for k, r in enumerate(rs):
            if self._gm(r):
                self.eng.spec_mask(r.slot.i, b"".join(rows[k]) if rows is not None else r.gm.mask())
                r.gm_pend = True

    # ---- draft rounds -------------------------------------------------------------------------------------------
    def _begin(self, r, lrow=0, draft=True):
        """The last step's logits row lrow → r's first token (its sampling, counter = the token's position), then the
        drafts for its first round from that row (draft false: the caller's spec_draft makes them — a packed LAST step's
        sequences in one draft pass)."""
        if self.copy:
            self.copy.stop(r)
            r.cp_nodraft = False
        return self.eng.spec_begin(r.slot.i, r.temp, r.seed, lrow, r.top_k, r.top_p, r.min_p, r.pen[0], r.pen[1],
                                   r.pen[2], draft)

    def _forced(self, r, t):
        """The server put another token in place of t (a forced </think>): the engine's last token becomes that one
        and its drafts go (they followed t; no target row has produced the forced token) — the next round verifies
        none, and drafting resumes from its row."""
        if r.state == "decode" and r.last != t:
            self.eng.spec_last(r.slot.i, r.last)
            if self.copy:
                self.copy.stop(r)
                r.cp_nodraft = False

    def _cap(self, r, drafts, gm_rows=0):
        """Tokens r's next round may emit: up to max_tokens and the context's end (its rows stay below ctx), to the
        thinking budget's and the loop guard's first possible forced token, and to the first draft that would end the
        reply (an end token, the one-call stop token) or, with tool_choice forcing pending, close the thinking (draft i
        is emitted as token i + 1). drafts: the round's (the drafter's or a copy's). P808: while the sequence is
        constrained, to its gm_rows masked rows (Matcher.rows: up to the first draft the grammar refuses) and to a
        draft that ends the grammar (the call's end); tool_choice auto: to a draft that opens a call (its rest is
        constrained)."""
        gm = self._gm(r)
        if gm and gm_rows < 1:
            return 1
        cap = max(1, min(r.max_tokens - r.n_out, self.ctx - len(r.slot.hist)))
        if gm:
            cap = min(cap, gm_rows)
        if r.thinking and self.think_end is not None:
            if r.budget is not None:
                cap = min(cap, max(1, r.budget - r.n_think))
            if self.loop_guard:
                cap = min(cap, r.loop_room())
        end = self.think_end if r.force and r.thinking else None
        reopen = self.think_open if self._no_reopen(r) else None  # (a draft that would be replaced: the round's last)
        trig = r.gm_arm.trig if r.gm_arm is not None and r.gm is None else None  # P808 auto: a call's opening
        gend = r.gm.end if gm else None  # P808: the call's end (auto: free text after it)
        for i, d in enumerate(drafts[:cap - 1]):
            if d in self.eos or d == r.stop_tok or d == end or d == reopen or d == trig or d == gend:
                return i + 1
        return cap

    def _count(self, verified, toks):
        """/metrics' speculative counters for one sequence's round (verified drafts, its emitted tokens: the accepted
        ones + the target's own)"""
        if verified:
            st = self.stats
            st["drafts"] += 1
            st["draft_tokens"] += verified
            st["accepted"] += len(toks) - 1

    def _spec_round(self, rs):
        """One draft round over the decoding sequences: verify, accept, roll back, draft the next round. (P168: one
        request alone whose reply repeats its history: a copy round instead.)"""
        t0 = time.perf_counter()
        B = len(rs)
        if self._prev is not None:
            x = self.rstats[self._prev[0]]
            x[2] += 1e3 * (t0 - self._prev[1])
            x[3] += 1
        if self._prevk is not None:
            y = self.kstats[self._prevk[0]]
            y[3] += 1e3 * (t0 - self._prevk[1])
            y[4] += 1
        self._prevk = None
        if self.copy:
            if B == 1 and not self._gm(rs[0]) and self._copy_round(rs[0], t0):  # (P808: no copies while constrained)
                return
            nd = [r for r in rs if r.cp_nodraft]  # a copy that went on made no drafts: from its verify row now
            for r in nd:
                r.cp_nodraft = False
            if nd:
                self.eng.spec_draft([r.slot.i for r in nd])
        # decode.copy_shared: per sequence (source, copied tokens, follow, cap) or None — its round's rows in place
        # of its drafts
        cpx = self._copy_shared(rs) if self.copy_lr and B > 1 else None
        if cpx is not None and not any(cpx):
            cpx = None
        peek = self.peek
        ds = [list(peek.spec_drafts(r.slot.i)) for r in rs]
        gmr = [r.gm.rows(d) if self._gm(r) else None for r, d in zip(rs, ds)]  # P808: masks along the drafts
        caps = [self._cap(r, d, len(g) if g else 0) for r, d, g in zip(rs, ds, gmr)]
        if cpx:  # (a copying sequence: its own cap, from its copied tokens)
            caps = [x[3] if x else c for x, c in zip(cpx, caps)]
        e0 = self.vstats(False) if self.vstats else None
        self._flush()
        self._gm_send(rs, gmr)
        if cpx:
            outs = self.eng.spec_round_copy([r.slot.i for r in rs], True, caps, [x[1] if x else [] for x in cpx])
        else:
            outs = self.eng.spec_round([r.slot.i for r in rs], True, caps)
        nv = list(peek.spec_verified())  # the drafts each sequence verified (the engine's rule: caps, prob drafts, …)
        x = self.rstats.setdefault(B, [0, 0.0, 0.0, 0])
        x[0] += 1
        x[1] += 1e3 * (time.perf_counter() - t0)
        self._prev = (B, t0)
        kk = (B, max(nv, default=0))
        y = self.kstats.setdefault(kk, [0, 0, 0.0, 0.0, 0])
        y[0] += 1
        y[1] += sum(len(t) for t in outs)
        y[2] += 1e3 * (time.perf_counter() - t0)
        self._prevk = (kk, t0)
        if e0 is not None:  # the engine's GPU-timed round parts by verify rows
            e1 = self.vstats(False)
            de = {k: e1.get(k, 0) - e0.get(k, 0) for k in ("verified", "accepted", "rows", "ms_verify", "ms_draft",
                                                           "ms_accept", "ms_commit")}
            dv = int(de["verified"])
            y = self.vrows.setdefault(int(de["rows"]), [0, 0, 0, 0, 0.0, 0.0, 0.0])
            y[0] += 1
            y[1] += B
            y[2] += dv
            y[3] += int(de["accepted"])
            y[4] += de["ms_verify"]
            y[5] += de["ms_draft"]
            y[6] += de["ms_accept"] + de["ms_commit"]
        ap, vp, sa = self.stats["acc_pos"], self.stats["ver_pos"], self.stats["slot_pos"]
        for j, (r, k, toks) in enumerate(zip(rs, nv, outs)):
            self._count(k, toks)
            if cpx and cpx[j]:  # a copy in the shared round: the copy's books (as _copy_round), not the drafter's
                src, cop, follow, _cap = cpx[j]
                kc = len(cop)
                go = follow >= 0 and len(toks) == kc + 1 and toks[-1] == follow
                r.slot.hist.append(r.last)
                r.slot.hist += toks[:-1]
                self.copy.after(r, src, kc, toks, go)
                n = r.cpn
                n[0], n[1], n[2], n[3] = n[0] + 1, n[1] + (len(toks) == kc + 1), n[2] + kc + 1, n[3] + len(toks)
                self._take(r, toks)
                self._forced(r, toks[-1])
                continue
            for i in range(min(k, len(vp))):
                vp[i] += 1
            z = sa.setdefault(r.slot.i, [0] + [0] * (2 * len(ap)))  # [sequence-rounds, accepted / verified a position]
            z[0] += 1
            for i in range(min(k, len(ap))):
                z[1 + len(ap) + i] += 1
            for i in range(min(len(toks) - 1, len(ap))):
                ap[i] += 1
                z[1 + i] += 1
            r.slot.hist.append(r.last)
            r.slot.hist += toks[:-1]
            self._take(r, toks)
            self._forced(r, toks[-1])

    def _copy_shared(self, rs):
        """decode.copy_shared: for each sequence of a round of several, a copy as _copy_round proposes it — its
        (source, copied tokens, follow, cap), cut to the round's share of the engine's logit rows — or None (a draft
        sequence: no match, too short, or constrained)"""
        cp = self.copy
        wsh = min(cp.wmax, self.copy_lr // len(rs) - 1)  # (the round's rows ≤ the engine's logit rows)
        out = []
        for r in rs:
            t1 = time.perf_counter()
            m = cp.propose(r) if wsh >= MIN_COPY and not self._gm(r) else None  # (P808: no copies while constrained)
            k = 0
            if m:
                src, prop = m
                cap = self._cap(r, prop)
                k = min(len(prop) - 1, cap - 1, wsh)
            if not m or k < MIN_COPY:
                if m:
                    cp.stop(r)
                cp.t["miss"] += time.perf_counter() - t1
                cp.c["miss"] += 1
                out.append(None)
                continue
            cp.t["hit"] += time.perf_counter() - t1
            cp.c["hit"] += 1
            out.append((src, prop[:k], prop[k] if k + 1 < cap else -1, cap))
        return out

    def _copy_sync(self, s):
        t = time.perf_counter()
        self.copy.sync(s)
        self.copy.t["chunk"] += time.perf_counter() - t
        self.copy.c["chunk"] += 1

    def _copy_round(self, r, t0):
        """P168: r decodes alone — when its reply repeats its history (copy_draft.Copier), one round verifying the
        source's next tokens (cut to the round's cap) → True; else False (a draft round)."""
        cp, t1 = self.copy, time.perf_counter()
        m = cp.propose(r)  # (source, width + 1 tokens)
        if m:
            src, prop = m
            cap = self._cap(r, prop)
            k = min(len(prop) - 1, cap - 1)
        if not m or k < MIN_COPY:
            if m:
                cp.stop(r)
            cp.t["miss"] += time.perf_counter() - t1
            cp.c["miss"] += 1
            return False
        cp.t["hit"] += time.perf_counter() - t1
        cp.c["hit"] += 1
        # follow: the source's token after the copy — when the model's next token is it too, the copy goes on (the
        # engine makes no drafter drafts); not at the cap (the server may end the reply or change that token there)
        follow = prop[k] if k + 1 < cap else -1
        self._flush()
        toks = self.eng.spec_copy(r.slot.i, prop[:k], cap, follow, True)
        go = follow >= 0 and len(toks) == k + 1 and toks[-1] == follow
        r.cp_nodraft = go
        x = self.rstats.setdefault(1, [0, 0.0, 0.0, 0])
        x[0] += 1
        x[1] += 1e3 * (time.perf_counter() - t0)
        self._prev = (1, t0)
        self._count(k, toks)
        r.slot.hist.append(r.last)
        r.slot.hist += toks[:-1]
        cp.after(r, src, k, toks, go)
        n = r.cpn
        n[0], n[1], n[2], n[3] = n[0] + 1, n[1] + (len(toks) == k + 1), n[2] + k + 1, n[3] + len(toks)
        self._take(r, toks)
        self._forced(r, toks[-1])
        return True

    def _inject(self, r):
        """Forced tokens T after the last token: [last] + T[:-1] run like a prompt chunk, T[-1] is the new last.
        draft rounds: [last] + T in one step, whose last row gives the token after T and the drafts (as a prompt's last chunk)."""
        s, T = r.slot, r.inj
        p = len(s.hist)
        self._flush()
        if self.block:
            ids = [r.last] + T
            if r.penalised:  # a spec sequence's last token is counted with its round: here, with the forced ones
                self.eng.pen_add(s.i, ids)
            self.eng.step(iface.INJECT, ids, list(range(p, p + len(ids))), [s.i], [0, len(ids)], False, [])
            s.hist += ids
            self._gm_send([r])
            t = self._begin(r)
            r.state, r.inj = "decode", None
            self._emit(r, list(T))
            if r.state == "decode":
                self._deliver(r, t)
                self._forced(r, t)
            return
        ids = [r.last] + T[:-1]
        self.eng.fill(iface.INJECT, ids, list(range(p, p + len(ids))), [s.i], [0, len(ids)], [])
        s.hist += ids
        if r.penalised:  # forced tokens count as generated ones (the sampled ones were counted when drawn)
            self.eng.pen_add(s.i, T)
        r.last, r.state, r.inj = T[-1], "decode", None
        self._emit(r, list(T))

    def _emit(self, r, toks):
        if r.state == "done":
            return
        if r.prefix_out:  # tool_choice forcing, thinking off: the forced tokens ended the prompt; they go out first
            toks, r.prefix_out = list(r.prefix_out) + list(toks), None
        out, fin = [], None
        for t in toks:
            if t in self.eos and not r.ignore_eos:  # not sent, but a generated token (usage counts it, as vLLM)
                r.n_out += 1
                fin = "stop"
                break
            out.append(t)
            r.n_out += 1
            if t == r.stop_tok:  # one call, nothing after it
                fin = "stop"
                break
            if r.n_out >= r.max_tokens:
                fin = "length"
                break
        self._push(r, out, fin)
        if fin:
            self._finish(r, fin)

    def _push(self, r, toks, fin):
        """tokens / the finish for r's HTTP side, pushed (in order) by the next _flush"""
        self._out.append((r, toks, fin))

    def _flush(self, now=False):
        """The held pushes out: right before a long engine call the pusher thread is woken — it pushes while the
        engine runs (GIL released), so neither its pushes (each wakes the HTTP loop: a GIL release) nor the HTTP
        thread's token work fall between two rounds; now (the loop waits / returns, or no pusher): here."""
        if not self._out:
            return
        if now or self._pusher is None:
            with self._lk:
                self._drain()
        else:
            self._ev.set()

    def _drain(self):
        out = self._out
        while out:
            r, t, f = out.popleft()
            try:
                r.push(t, f)
            except Exception as e:  # (the HTTP loop is gone: shutting down)
                qlog.warn("req", f"#{r.id}: tokens not delivered ({e})", key="push")

    def _pushes(self):
        """the pusher thread"""
        while True:
            self._ev.wait()
            self._ev.clear()
            if self._pusher is None:
                return
            time.sleep(PUSH_DELAY_S)
            with self._lk:
                self._drain()

    def _pusher_on(self, on):
        if on and self._pusher is None:
            self._pusher = threading.Thread(target=self._pushes, daemon=True, name="push")
            self._pusher.start()
        elif not on and self._pusher is not None:
            t, self._pusher = self._pusher, None
            self._ev.set()
            t.join()
            self._flush(True)

    def _finish(self, r, why):
        if r.gm_pend:  # P808: a mask no draw used (the step before it ended the request): cleared
            r.gm_pend = False
            self.eng.spec_mask(r.slot.i, b"")
        r.gm = None
        r.state = "done"
        if r.prompt0 is not None:  # (ended while read again after a preemption: its own prompt in the books)
            r.prompt, r.cached, r.prompt0 = r.prompt0, r.cached0, None
        if r in self.running:
            self.running.remove(r)
        if r.more_to > r.pf:  # *opt* fill_more: its slot's state at r.pf open (the piece that reads it never ran)
            r.more_to = 0
            self._settle(r.slot)
        r.slot.req, r.slot.used = None, time.time()
        dt = time.time() - (r.t_first or time.time())
        tps = (r.n_out - 1) / dt if r.n_out > 1 and dt > 0 else 0.0
        st = self.stats
        st["requests"] += 1
        st["prompt"] += len(r.prompt)
        st["cached"] += r.cached
        st["out"] += r.n_out
        ttft = (r.t_first - r.t0) if r.t_first else float("nan")
        via = f" {r.reuse}" if r.cached else ""
        line = (f"#{r.id}{' ' + r.label if r.label else ''} · prompt {len(r.prompt):,} (reused {r.cached:,}{via}) · "
                f"first token {ttft:.2f} s · output {r.n_out:,} · {tps:.1f} tok/s · {why}"
                + (f" · placed after {r.t_place - r.t0:.2f} s" if r.t_place and r.t_place - r.t0 >= PLACE_RETRY_S
                   else "")
                + (f" · thinking closed ({r.forced})" if r.forced else "")
                + (f" · preempted {r.preempts}× (pool full)" if r.preempts else "")
                + (f" · copy {r.cpn[0]} rounds ({r.cpn[1]} whole, {r.cpn[3]:,} tokens of {r.cpn[2]:,} rows)"
                   if r.cpn[0] else "")
                + (f" · prediction {len(r.pred.c):,} tokens ({r.cp.pn if r.cp else 0:,} emitted from it)"
                   if r.pred is not None else ""))
        (qlog.ok if why in ("stop", "length") else qlog.warn)("req", line)
        if r.marks and r.t_place:  # server.prefill_marks: time to first token of a cold prompt of each length
            want = [L for L in (8192, 32768, 131072, 262144, 524288) if r.cached < L < r.marks[-1][0]] + [r.marks[-1][0]]
            pts = [next(m for m in r.marks if m[0] >= L) for L in want]
            ts = [r.t_place] + [t for _, t in r.marks]
            ms = sorted(1e3 * (b - a) for a, b in zip(ts, ts[1:]))  # each chunk's (piece's) wall ms
            qlog.info("prefill", f"#{r.id} read from {r.cached:,}: " + " · ".join(
                f"{p:,} {t - r.t_place:.1f} s ({(p - r.cached) / max(t - r.t_place, 1e-9):,.0f} tok/s)" for p, t in pts)
                + f" · {len(ms)} chunks, ms min {ms[0]:.0f} / median {ms[len(ms) // 2]:.0f} / max {ms[-1]:.0f}")

    # ---- loop ------------------------------------------------------------------------------------------------
    def run(self):
        """The engine loop. Returns after drain() once no request is left (or the deadline cut them)."""
        sys.setswitchinterval(GIL_SWITCH_S)
        self._pusher_on(True)
        try:
            self._loop()
        finally:
            self._pusher_on(False)

    def _loop(self):
        while True:
            try:
                # idle (nothing runs — requests waiting for memory too): wait for a request, the memory watch's
                # next read or a drain; else take what came without waiting
                block = not (self.running or self.draining or self._media_busy)
                # (a request waiting to be placed: retried within PLACE_RETRY_S — the memory watch alone would sleep
                # kv.poll_s before the next try)
                tmo = PLACE_RETRY_S if self.waiting else self.kv.poll_s if self.kv is not None else None
                if not block and self._held:  # server.prefill_gather_ms: the last pass held its read, nothing ran
                    block, tmo = True, GATHER_POLL_S
                if block:
                    self._flush(True)
                while True:  # (kvguard: idle, the loop still wakes for the memory watch)
                    r = self.inbox.get(block=block, timeout=tmo if block else None)
                    if r is not None:  # None: a wake-up (drain)
                        self.waiting.append(r)
                    block = False
            except queue.Empty:
                pass
            if self.kv is not None:
                self.kv.poll(self)
            if self.draining and time.time() >= self.deadline:
                for r in list(self.waiting) + list(self.running):
                    r.cancelled = True  # cut below, like a client that went away (finish: abort)
            for r in [r for r in self.waiting + self.running if r.cancelled and r.state != "done"]:
                if r in self.waiting:
                    self.waiting.remove(r)
                    r.state = "done"
                    self._push(r, [], "abort")
                else:
                    self._push(r, [], "abort")
                    self._finish(r, "abort")
            if self.draining and not (self.waiting or self.running):
                return
            if self.kv is not None:  # waiting while memory stays below the floor: at most memory_wait_seconds
                self.kv.overdue(self)
            # (server.pool_full preempt: nothing placed while a reply waits for room to grow — the room is its first)
            while self.waiting and not any(x.paused for x in self.running):
                got = self._place(self.waiting[0])
                if got is None:  # refused (it got its error)
                    self.waiting.pop(0)
                    continue
                if not got:
                    break
                self.running.append(self.waiting.pop(0))
            pf = [r for r in self.running if r.state == "prefill"]
            held = bool(pf) and self._hold(pf)  # server.prefill_gather_ms: requests on their way join the first read
            # server.decode_rounds: while replies decode, fewer than K passes since the last prompt call → a round only
            wait = bool(pf) and not held and self._dr < self.drounds and \
                any(x.state in ("decode", "inject") for x in self.running)
            if wait:
                pf = []
            self._dr += 1
            if pf and not held:
                self._dr = 1
                r = self._next_prefill(pf)
                g = self._pack(pf, r) if self.pack and len(pf) > 1 else None  # server.prefill_pack
                now = time.time()
                served = g[0] if g else (r,)
                rows = -sum(x.pf for x in served)
                for x in served:
                    x.t_chunk = now
                    x.skips = 0
                if g:
                    self._kv_call(self._read_many, g)
                else:
                    self._kv_call(self._prefill_chunk, r)
                rows += sum(x.pf for x in served)
                for x in pf:  # (server.prefill_shortest: the prompts this call passed over, by its rows)
                    if x not in served:
                        x.skips += rows
                        x.skips_max = max(x.skips_max, x.skips)
                self._prev = self._prevk = None
            inj = [r for r in self.running if r.state == "inject"]
            # (rows: [last] + T[:-1]; draft rounds [last] + T, then the drafts' block + 1 rows at the next anchor)
            ran = (bool(pf) or wait) and not held  # (a prompt held back for the rounds: not a pass where nothing ran)
            for r in self._kv_grow([(r, len(r.inj) + (2 + self.block if self.block else 0)) for r in inj]):
                self._kv_call(self._inject, r)
                self._prev = self._prevk = None
                ran = True
            # (rows: one a sequence; a draft round 1 + its drafts ≤ 1 + block, P168: a copy round ≤ copy_rows — then the
            # next drafts' block + 1 rows at the new anchor, written into the target's cache rows past the history)
            dec = [r for r in self.running if r.state == "decode"]
            v = max(1 + self.block, self.copy.wmax + 1) if self.copy and len(dec) == 1 else 1 + self.block
            if self.copy_lr and len(dec) > 1:  # (decode.copy_shared: a copy's share of the logit rows)
                v = max(v, min(self.copy.wmax, self.copy_lr // len(dec) - 1) + 1)
            n = v + 1 + self.block if self.block else 1
            dec = self._kv_grow([(r, n) for r in dec])
            if dec:
                self._kv_call(self._spec_round if self.block else self._round, dec)
            elif not ran and not held and any(x.paused for x in self.running):
                self._unblock()  # server.pool_full preempt: every running reply waits for room
            self._held = held and not (inj or dec)  # (nothing ran: the next pass waits for the submit, ≤ GATHER_POLL_S)
            if MEDIA_IDLE is not None:  # MODEL: the media side's gap (server/media.py idle)
                t0 = time.time()
                self._media_busy = bool(MEDIA_IDLE(self.eng, MEDIA_IDLE_S))
                if time.time() - t0 > 1e-3:  # it worked: not a decode interval (round stats)
                    self._prev = self._prevk = None

    # ---- memory (kvguard) ---------------------------------------------------------------------------------------
    def _unblock(self):
        """server.pool_full preempt: no running request could go on this pass (every reply's round paused for room, the
        pool's idle caches and checkpoints already given back) → the request placed last is preempted (_preempt), as
        vLLM and SGLang do — or, when it is the only one running (nothing else holds memory it could wait for) or
        cannot be read again (prompt log-probabilities, forced tokens pending, longer than the pool holds), ends with
        "length" as a full pool ended a reply before. Each pass then either runs something or has one request fewer
        running, so no request waits forever."""
        # (not a request with images / video: its pictures' pixels are let go once fed — server/media.py — and the
        # re-read prompt is a plain token list: its feature rows could not be read again; it ends with "length")
        cand = [x for x in self.running if x.state == "decode" and x.lp is None and len(x.slot.hist) + 2 <= self.kv.cap
                and not getattr(x.prompt if x.prompt0 is None else x.prompt0, "media", None)]
        newest = max(self.running, key=lambda x: x.adm)
        if len(self.running) > 1 and newest in cand:
            self._preempt(newest)
        else:
            self.kv.end_full(self, newest)

    def _preempt(self, r):
        """server.pool_full preempt: r (decoding, its round paused) leaves its slot for the front of the waiting queue,
        to be read again (recompute): the text it holds — prompt, the reply's tokens run so far and its last token (sent,
        not run yet) — as a prompt whose last step draws its next token from that token's row (the same counter as its
        round: the token's position), placed again as a request is (before any other; nothing is placed while a reply
        is paused). Its slot stays an idle slot's: cut back to its newest checkpoint (P146: the prompt's end, so the
        reply's rows go back to the pool at once and only they are read again — the rest only if the pool needs that
        room too), then given back as any idle slot's caches. Its sampling, seed, penalties (counted again at its
        placement), thinking, forcing, grammar and output state stay; its stream only pauses — no token twice, none
        missing."""
        s = r.slot
        if r.gm_pend:  # P808: a mask no draw used
            r.gm_pend = False
            self.eng.spec_mask(s.i, b"")
        if r.prompt0 is None:
            r.prompt0, r.cached0 = r.prompt, r.cached
        P0 = r.prompt0
        r.prompt = P0 + list(s.hist[len(P0):]) + [r.last]
        self.running.remove(r)
        s.req = None
        q, k = self._ck_at(s, len(s.hist), len(s.hist) + 1) if self.ck_n else (0, None)
        if q and self.eng.ckpt_restore(s.i, k) == q:  # (−1: no chunks for its copies — the slot kept whole)
            s.hist = s.hist[:q]
            s.media = {kk: v for kk, v in s.media.items() if kk < q}
            for kk in [kk for kk, (p, _) in s.ck.items() if p > q]:
                self._ck_gone(s, kk)
            self.ck_t[k] = time.time()
        s.used = time.time()  # (after its checkpoint's use: the pool gives that checkpoint back before the caches)
        r.slot, r.state, r.pf, r.cend, r.paused, r.kv_tok = None, "wait", 0, None, False, 0
        r.preempts += 1
        self.kv.preempts += 1
        self.waiting.insert(0, r)
        qlog.warn("req", f"#{r.id}: the cache memory is full — preempted at {r.n_out:,} tokens, read again when room "
                         f"frees ({len(r.prompt):,} tokens, the slot keeps {len(s.hist):,})", key=("kv preempt", r.id))

    def _kv_grow(self, items):
        """[(request, rows it is about to run)] → the requests that go on (kvguard: a reply past its reservation takes
        more, or ends with "length" when the pool is full — server.pool_full preempt: is paused, _unblock)"""
        return self.kv.grow(self, items) if self.kv is not None else [r for r, _ in items]

    def _kv_call(self, fn, arg):
        """fn(arg); with kvguard the engine's "KV pool full" ends that slot's request instead of the server"""
        return self.kv.call(self, fn, arg) if self.kv is not None else fn(arg)
