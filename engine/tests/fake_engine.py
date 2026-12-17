"""fake_engine.py — a Python stand-in for an engine binding that keeps every rule of iface 1 (docs/iface.md §1) without a
GPU, a checkpoint or torch: the server's GPU-free check (server/test_sched.py drives the real scheduler and kvguard on
it). Stdlib only.

The "model": a sequence's next token is a function of its own tokens only (batch-invariant, the same on every rank):
an induction rule — the token that followed the latest earlier occurrence of its last 4 tokens — else a hash of its
prefix (+ seed and position when it samples, T > 0). Prompts that repeat their own text are continued by copying (P168
copy rounds find them); other text gives hash tokens. Special ids below SPECIAL are never drawn by the hash.
The drafter: the model's own chain from the anchor, a draft wrong where a hash of (anchor, i) says so (then the chain
follows the wrong token), DRAFT_MISS of them on average — so rounds accept some drafts and reject others. mtp=True: an
MTP-style drafter whose row i holds the token after i as it was given (the next row's token, or fill's nxt — then
written at once, else held over to the next step); a checkpoint keeps those rows; the misses also hash them, so a
restore whose row q − 1 holds another prompt's token drafts differently from the cold read (the tokens stay the same).

Books kept like the real engines (and checked: a call that breaks the contract raises ContractError):
  - positions: every step's rows start at the slot's history and are consecutive; rows stay below ctx
  - the KV pool (P125, kv_pool_init): chunks of CHUNK tokens; a slot maps the chunks of every row it wrote (verify and
    draft rows past its history too, until a restore or reset gives them back); a checkpoint holds ckpt_need(q) chunks
    (its state + a copy of the chunk q falls in); ckpt_share maps the holder's chunks below q again (shared) and copies
    the one q falls in; a restore below a shared chunk copies it — no chunk free: −1, nothing changed. Too few chunks for
    a step: RuntimeError("KV pool full: … slot N …") before anything changed.
  - checkpoints (P146): n buffers all slots share (ckpt_init); save / restore / share / drop as §1.2
  - the speculative sequences (spec_begin … spec_last), caps, verified counts, stats
P808 spec_mask (*opt*): a slot's pending masks limit its next draw (run, spec_begin: one row; a round: row j by mask j,
the rows past the masks unmasked) to the allowed ids: the model's token when allowed, else the smallest allowed id (a
stand-in for a masked draw); used once by that draw, cleared by reset or an empty mask; gm_drawn counts the tokens
drawn under a mask. A copy round of a masked slot breaks the contract
(the server runs none for a constrained sequence).
fill_more (*opt*, `more` = R > 0; 0: fill_more_rows answers 0, the server marks nothing): a marked fill leaves its slot
open at its end; until a step of that slot alone (kind PROMPT / LAST, from that end, ≥ the promised rows — marked again
or not) closes it, any other step on it, a fill_ckpt point < R past it, or a ckpt_save of it breaks the contract;
reset / ckpt_restore / ckpt_share / set_history close it. The model's tokens do not depend on it (the stand-in keeps no
deep state): the contract is what the server is checked on.
Test knobs: `restore_fail` (the next n ckpt_restore / ckpt_share return −1 as if no chunk were free), `mem` (GiB that
mem_free reports for every rank), `reclaim` (GiB the next mem_reclaim gives back into mem), `log` (every call: (name,
args)), `contract` (the violations seen; raised too)."""
import copy as _copy
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "server"))
import iface  # noqa: E402

VOCAB = 32000
SPECIAL = 16          # ids < SPECIAL are never drawn by the hash rule (eos, </think>, … are chosen there by tests)
CHUNK = 16            # tokens a pool chunk
GIB_CHUNKS = 512      # chunks a GiB (2 MiB chunks)
DRAFT_MISS = 4        # one draft in DRAFT_MISS is wrong (hash of the anchor and the draft's index)
VERIFY_ROWS = 64
RW = 4 * (-(-VOCAB // 32))  # P808: bytes a mask row
PATCHES = {"kv_pool": True, "prefix_ckpt": True, "copy_draft": True}
PEEK = {"spec_drafts", "spec_conf", "spec_verified", "spec_stats", "ckpt_on", "ckpt_need", "ckpt_chunks", "ckpt_pos",
        "ckpt_slot", "kv_on", "kv_total", "kv_free", "kv_need", "kv_held", "kv_sole", "kv_shared", "kv_copies",
        "history", "patch_on", "info", "table", "spec_pos", "prof"}
M64 = (1 << 64) - 1


class ContractError(AssertionError):
    pass


def _mix(x):
    """splitmix64"""
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def lp_fake(p, g, top):
    """prompt_lp's stand-in values of the row at position p with target g → (lp, rank, top ids, their lps)"""
    return (-(1 + _mix(p * 131 + g) % 1000) / 100.0 if g >= 0 else float("nan"), 0,
            [SPECIAL + _mix(p + 7 * k) % (VOCAB - SPECIAL) for k in range(top)], [-(k + 1) / 4.0 for k in range(top)])


class _Slot:
    def __init__(self):
        self.toks = []     # history (the tokens its caches hold)
        self.ph = [0]      # ph[i] = hash of toks[:i]
        self.ix = {}       # 4-gram → end positions (exclusive) of its occurrences in toks, ascending
        self.chunks = []   # pool chunk ids by position (chunk j: rows [j·CHUNK, (j+1)·CHUNK))
        self.dr = []       # (mtp) the drafter's rows: the token after each position as given, None = held over

    def truncate(self, q):
        del self.toks[q:]
        del self.dr[q:]
        del self.ph[q + 1:]
        for g in list(self.ix):
            v = [e for e in self.ix[g] if e <= q]
            if v:
                self.ix[g] = v
            else:
                del self.ix[g]

    def extend(self, ids, nxt=()):
        if ids:
            if self.dr and self.dr[-1] is None:
                self.dr[-1] = ids[0]  # the held-over row: written by the next step's first token
            self.dr += list(ids[1:]) + [nxt[0] if nxt else None]
        for t in ids:
            self.toks.append(t)
            self.ph.append(_mix(self.ph[-1] * 31 + t + 1))
            n = len(self.toks)
            if n >= 4:
                self.ix.setdefault(tuple(self.toks[n - 4:n]), []).append(n)


class _Seq:
    """a speculative sequence (spec_begin): sampling, last token, the drafts the next round verifies"""

    def __init__(self, temp, seed, top_k, top_p, min_p, pen):
        self.temp, self.seed, self.top_k, self.top_p, self.min_p, self.pen = temp, seed, top_k, top_p, min_p, pen
        self.last, self.drafts, self.src_ok = None, [], False


class FakeEngine:
    def __init__(self, name="fake", patches=None, mtp=False, more=0):
        self.name, self.mtp, self.more = name, mtp, more
        self.patch0 = dict(PATCHES, **(patches or {}))
        self.log, self.contract = [], []
        self.restore_fail = 0
        self.mem = 100.0
        self.reclaim = 0.0
        self.delay = 0.0  # seconds every step / round takes (tests that need a request still running)
        self.cfg = None

    # ---- the contract's own checks -------------------------------------------------------------------------------
    def _bad(self, msg):
        self.contract.append(msg)
        raise ContractError(f"{self.name}: {msg}")

    def _rec(self, name, args):
        self.log.append((name, tuple(list(a) if isinstance(a, list) else _copy.deepcopy(a) if isinstance(a, dict)
                                     else a for a in args)))

    # ---- init / close ---------------------------------------------------------------------------------------------
    def init(self, cfg):
        self._rec("init", (cfg,))
        try:
            iface.check_cfg(cfg)
        except ValueError as e:
            self._bad(str(e))
        if self.cfg is not None:
            self._bad("init twice")
        self.cfg = dict(cfg)
        self.rank, self.world, self.ctx = cfg["rank"], cfg["world"], cfg["ctx"]
        self.slots = [_Slot() for _ in range(cfg["slots"])]
        self.ndraft = cfg["draft"]["n"] if cfg["draft"] else 0
        self.drafter = cfg["draft"]["kind"] if cfg["draft"] else None
        self.spec_on = False
        self.seqs = {}
        self.pen = {}
        self.patches = dict(self.patch0)
        self.pool_on = cfg["pool"] and self.patches["kv_pool"]
        self.total = 0 if self.pool_on else 1 << 40
        self.ref = {}           # chunk id → maps (slots and checkpoints)
        self.next_chunk = 0
        self.ck = None          # ckpt_init: [None | {slot, q, chunks (their own), shared (the slot's chunks below q)}]
        self.last_rows = []     # the last step's logit rows: (slot, position of the row)
        self.gmask = {}         # P808: slot → its pending masks (bytes: rows of RW)
        self.gm_drawn = {}      # P808: slot → tokens drawn under a mask (a test's check)
        self.open = {}          # fill_more: slot → (its open end, the rows promised after it)
        self.more_armed = 0     # fill_more: the next fill's mark (rows promised)
        self.verified, self.stats = [], self._zero()
        return {"iface": iface.IFACE, "world": self.world, "vocab": VOCAB, "verify_rows": VERIFY_ROWS,
                "drafts": self.ndraft}

    def close(self):
        self._rec("close", ())
        self.cfg = None

    @staticmethod
    def _zero():
        return {"rounds": 0, "seqs": 0, "rows": 0, "verified": 0, "accepted": 0, "emitted": 0, "ms_verify": 0.0,
                "ms_accept": 0.0, "ms_commit": 0.0, "ms_draft": 0.0}

    # ---- the model ------------------------------------------------------------------------------------------------
    def _next(self, s, extra, temp, seed):
        """the token after slot s's history + extra"""
        T, L = s.toks, len(s.toks)
        n = L + len(extra)

        def at(j):
            return T[j] if j < L else extra[j - L]
        if n >= 4:
            g = (at(n - 4), at(n - 3), at(n - 2), at(n - 1))
            best = -1
            for e in range(n - 1, max(4, L + 1) - 1, -1):  # occurrences that end inside extra (the latest first)
                if (at(e - 4), at(e - 3), at(e - 2), at(e - 1)) == g:
                    best = e
                    break
            if best < 0:
                v = s.ix.get(g)
                if v:
                    best = v[-1] if v[-1] < n else (v[-2] if len(v) > 1 else -1)
            if best >= 0:
                return at(best)
        h = s.ph[-1]
        for t in extra:
            h = _mix(h * 31 + t + 1)
        if temp > 0:
            h = _mix(h ^ _mix(seed * 1000003 + n))
        return SPECIAL + _mix(h) % (VOCAB - SPECIAL)

    def _draft(self, s, last, n, extra=()):
        """the drafter's n drafts after slot s's history + extra + [last]"""
        base = list(extra) + [last]
        out = []
        h = _mix(s.ph[-1] * 7 + len(s.toks) + len(base) + last)
        if self.mtp:  # the drafter's rows as given (the last held-over one: the anchor)
            h = _mix(h ^ (hash(tuple(last if x is None else x for x in s.dr)) & M64))
        for i in range(n):
            t = self._next(s, base + out, 0.0, 0)
            if _mix(h + i) % DRAFT_MISS == 0:
                t = SPECIAL + (t - SPECIAL + 1) % (VOCAB - SPECIAL)
            out.append(t)
        return out

    # ---- P808 masks ----------------------------------------------------------------------------------------------
    def spec_mask(self, slot, mask):
        """*opt*: the slot's next draw only among the ids whose bit is set (⌈VOCAB / 32⌉ little-endian uint32 words;
        b"" clears)"""
        self._rec("spec_mask", (slot, len(mask)))
        if not isinstance(mask, (bytes, bytearray)) or (mask and (len(mask) % RW or len(mask) // RW > self.ndraft + 1)):
            self._bad(f"spec_mask: slot {slot} masks of {len(mask) if hasattr(mask, '__len__') else mask!r} bytes")
        if not 0 <= slot < len(self.slots):
            self._bad(f"spec_mask: slot {slot}")
        if mask:
            self.gmask[slot] = bytes(mask)
        else:
            self.gmask.pop(slot, None)

    def _first_mask(self, slot):
        """a draw of one row (run, spec_begin): its pending mask, one row (the server sends rows for rounds only)"""
        m = self.gmask.pop(slot, None)
        if m is not None:
            if len(m) != RW:
                self._bad(f"slot {slot}: {len(m) // RW} mask rows for a draw of one row")
            self.gm_drawn[slot] = self.gm_drawn.get(slot, 0) + 1
        return m

    @staticmethod
    def _allow(m, t):
        """a masked draw: t when its bit is set, else the smallest allowed id (none: t)"""
        if m is None or (m[t >> 3] >> (t & 7)) & 1:
            return t
        return next((8 * i + b for i, x in enumerate(m) if x for b in range(8) if (x >> b) & 1), t)

    # ---- pool -----------------------------------------------------------------------------------------------------
    def _free(self):
        return self.total - len(self.ref)

    def _alloc(self):
        c = self.next_chunk
        self.next_chunk += 1
        self.ref[c] = 1
        return c

    def _unref(self, c):
        self.ref[c] -= 1
        if not self.ref[c]:
            del self.ref[c]

    def _need_rows(self, plan):
        """plan: [(slot index, rows written up to this position, exclusive)] → new chunks the step maps"""
        need = 0
        for i, e in plan:
            need += max(0, -(-e // CHUNK) - len(self.slots[i].chunks))
        return need

    def _map(self, plan, what):
        need = self._need_rows(plan)
        if self.pool_on and need > self._free():
            i = next(i for i, e in plan if -(-e // CHUNK) > len(self.slots[i].chunks))
            raise RuntimeError(f"KV pool full: {what} needs {need} chunks, {self._free()} free · slot {i} of it")
        for i, e in plan:
            s = self.slots[i]
            while len(s.chunks) < -(-e // CHUNK):
                s.chunks.append(self._alloc())

    # ---- steps ----------------------------------------------------------------------------------------------------
    def _rows(self, kind, ids, pos, slot, ss, kinds, what, nxt=()):
        if self.delay:
            time.sleep(self.delay)
        if kind not in kinds:
            self._bad(f"{what}: kind {kind} ({'/'.join(iface.KINDS[k] for k in kinds)} only)")
        if len(ids) != len(pos) or len(ss) != len(slot) + 1 or ss[0] != 0 or ss[-1] != len(ids):
            self._bad(f"{what}: ids {len(ids)} pos {len(pos)} slot {slot} seq_start {ss}")
        if len(set(slot)) != len(slot):
            self._bad(f"{what}: a slot twice {slot}")
        for b, i in enumerate(slot):
            s = self.slots[i]
            p = pos[ss[b]:ss[b + 1]]
            if not p or p[0] != len(s.toks) or p != list(range(p[0], p[0] + len(p))):
                self._bad(f"{what}: slot {i} rows {p[:3]}…{p[-1:]} (history {len(s.toks)})")
            if p[-1] >= self.ctx:
                self._bad(f"{what}: slot {i} row {p[-1]} ≥ ctx {self.ctx}")
        armed, self.more_armed = self.more_armed, 0  # (fill_more: this call only — consumed even when it throws)
        if armed and (what != "fill" or kind != iface.PROMPT or len(slot) != 1):
            self._bad(f"{what}: kind {kind}, {len(slot)} sequence(s) after fill_more (a fill of one prompt)")
        for b, i in enumerate(slot):
            o = self.open.get(i)
            if o is not None and (len(slot) != 1 or kind not in (iface.PROMPT, iface.LAST) or pos[0] != o[0] or
                                  len(ids) < o[1]):
                self._bad(f"{what}: slot {i} open at {o[0]} (fill_more({o[1]})): kind {kind}, {len(slot)} sequence(s), "
                          f"rows {pos[ss[b]]} … +{ss[b + 1] - ss[b]}")
        self._map([(i, pos[ss[b + 1] - 1] + 1) for b, i in enumerate(slot)], f"{what} ({len(ids)} rows)")
        for b, i in enumerate(slot):
            self.slots[i].extend(ids[ss[b]:ss[b + 1]], nxt[b:b + 1])
            self.seqs.pop(i, None)  # (a step leaves the round loop: spec_begin starts it again)
            self.open.pop(i, None)
        if armed:
            self.open[slot[0]] = (pos[-1] + 1, armed)
        self.step_rows = [(i, p) for b, i in enumerate(slot) for p in pos[ss[b]:ss[b + 1]]]  # (prompt_lp's rows)
        self.lp_step, self.lp_armed = getattr(self, "lp_armed", False), False  # (prompt_lp_next: this step marked)

    def fill_more_rows(self):
        """*opt*: R, the rows a marked fill's next step reads at least (the `more` knob; 0: none now)"""
        return self.more

    def fill_more(self, n):
        """*opt*: the next call is a fill of one prompt whose end only the slot's next prompt step (≥ n rows) reads"""
        self._rec("fill_more", (n,))
        if self.more <= 0 or n < self.more or self.more_armed:
            self._bad(f"fill_more({n}): R {self.more}" + (" — twice before a fill" if self.more_armed else ""))
        self.more_armed = n

    def prompt_lp_next(self):
        """*opt*: the next step keeps every row for prompt_lp (an engine that skips rows' work in a prompt step) — the
        stand-in marks the step; a prompt_lp after a step it did not mark breaks the contract"""
        self._rec("prompt_lp_next", ())
        self.lp_armed = True

    def prompt_lp(self, row0, targets, top):
        """*opt*: the last step's rows row0 … → (lp, rank, ids, lps), a stand-in's values (lp_fake): the target's
        log-probability a hash of (position, target); the top tokens hashes of the position — the first one of a
        slot's newest row is the model's own next token (what a greedy draw after the step gives)"""
        self._rec("prompt_lp", (row0, targets, top))
        if not getattr(self, "lp_step", False):
            self._bad("prompt_lp after a step prompt_lp_next did not mark")
        rows = getattr(self, "step_rows", [])
        n = len(targets) if isinstance(targets, list) else 0
        if n < 1 or row0 < 0 or row0 + n > len(rows) or not 0 <= top <= 20:
            self._bad(f"prompt_lp: rows {row0} … {row0 + n} of the last step's {len(rows)}, top {top}")
        lp, rank, ids, lps = [], [], [], []
        for (i, p), g in zip(rows[row0:row0 + n], targets):
            s = self.slots[i]
            x = lp_fake(p, g, top)
            if top and p == len(s.toks) - 1:
                x[2][0] = self._next(s, [], 0.0, 0)
            lp.append(x[0])
            rank.append(x[1])
            ids += x[2]
            lps += x[3]
        return lp, rank, ids, lps

    def fill(self, kind, ids, pos, slot, ss, nxt):
        self._rec("fill", (kind, ids, pos, slot, ss, nxt))
        if not isinstance(nxt, list) or (nxt and len(nxt) != len(slot)):
            self._bad(f"fill: next {nxt!r} for {len(slot)} sequence(s)")
        self._rows(kind, ids, pos, slot, ss, (iface.PROMPT, iface.INJECT), "fill", nxt)
        self.last_rows = []

    def fill_ckpt(self, kind, ids, pos, slot, ss, nxt, at, k):
        """*opt* server.checkpoint_inside: fill of one sequence that saves its state at `at` (inside its rows: the
        scheduler's planned point — this stand-in saves it as given) into buffer k → at; −1: no pool chunks for it
        (buffer k empty). Throws as fill does (KV pool full: buffer k emptied first)."""
        self._rec("fill_ckpt", (kind, ids, pos, slot, ss, nxt, at, k))
        self._id(k, "fill_ckpt")
        if kind != iface.PROMPT or len(slot) != 1 or not pos or not pos[0] < at < pos[-1] + 1:
            self._bad(f"fill_ckpt: kind {kind}, slots {slot}, point {at} not inside rows {pos[:1]}…{pos[-1:]}")
        o = self.open.get(slot[0])
        if self.more_armed or (o is not None and at - o[0] < self.more):
            self._bad(f"fill_ckpt: slot {slot[0]} point {at} — fill_more mark {self.more_armed}, open {o}")
        try:
            self.fill(kind, ids, pos, slot, ss, nxt)
        except RuntimeError:
            self._ck_free(k)
            raise
        s = self.slots[slot[0]]
        need = self.ckpt_need(at)
        old = self.ck[k]
        if self.pool_on and need > self._free() + (len(old["chunks"]) if old else 0):
            self._ck_free(k)
            return -1
        self._ck_free(k)
        # (the drafter's rows below at, row at − 1 holding the token at `at`: what a fill ending there with it leaves)
        self.ck[k] = {"slot": slot[0], "q": at, "chunks": [self._alloc() for _ in range(need)], "dr": list(s.dr[:at])}
        return at

    def step(self, kind, ids, pos, slot, ss, all_logits, rows):
        self._rec("step", (kind, ids, pos, slot, ss, all_logits, rows))
        self._rows(kind, ids, pos, slot, ss, (iface.PROMPT, iface.LAST, iface.INJECT, iface.DECODE, iface.VERIFY),
                   "step")
        if all_logits:
            R = [(i, p) for b, i in enumerate(slot) for p in pos[ss[b]:ss[b + 1]]]
        elif rows:
            R = [next((slot[b], pos[r]) for b in range(len(slot)) if ss[b] <= r < ss[b + 1]) for r in rows]
        else:
            R = [(i, pos[ss[b + 1] - 1]) for b, i in enumerate(slot)]
        self.last_rows = R
        for i in slot:
            self.seqs.pop(i, None)
        return [[float(i), float(p)] for i, p in R]  # (small: the server reads spec_begin's row, not these)

    def run(self, kind, ids, pos, slot, ss, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres):
        self._rec("run", (kind, ids, pos, slot, ss, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres))
        B = len(slot)
        if not all(len(x) == B for x in (temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres)):
            self._bad("run: per-sequence lists of another length")
        self._rows(kind, ids, pos, slot, ss, (iface.LAST, iface.DECODE), "run")
        out = []
        for b, i in enumerate(slot):
            s = self.slots[i]
            if ctr[b] != len(s.toks):
                self._bad(f"run: slot {i} counter {ctr[b]} ≠ the new token's position {len(s.toks)}")
            if (rep[b], freq[b], pres[b]) != (1.0, 0.0, 0.0) and i not in self.pen:
                self._bad(f"run: slot {i} penalties without pen_begin")
            out.append(self._allow(self._first_mask(i), self._next(s, [], temp[b], seed[b])))
            self.seqs.pop(i, None)
        self.last_rows = []
        return out

    def verify(self, ids, pos, slot, ss):
        return self.step(iface.VERIFY, ids, pos, slot, ss, True, [])

    def reset(self, slot):
        self._rec("reset", (slot,))
        s = self.slots[slot]
        for c in s.chunks:
            self._unref(c)
        s.chunks = []
        s.truncate(0)
        self.seqs.pop(slot, None)
        self.pen.pop(slot, None)
        self.gmask.pop(slot, None)
        self.open.pop(slot, None)
        if self.ck:
            for k, e in enumerate(self.ck):
                if e and e["slot"] == slot:
                    self._ck_free(k)

    def pen_begin(self, slot, prompt):
        self._rec("pen_begin", (slot, prompt))
        self.pen[slot] = list(prompt)

    def pen_add(self, slot, toks):
        self._rec("pen_add", (slot, toks))
        if slot in self.pen:
            self.pen[slot] += list(toks)

    # ---- speculative rounds ---------------------------------------------------------------------------------------
    def draft_init(self, kind, args):
        self._rec("draft_init", (kind, args))
        if self.drafter is not None and kind != self.drafter:
            self._bad(f"draft_init: kind {kind!r}, init declared {self.drafter!r}")
        if not isinstance(args, dict):
            self._bad(f"draft_init: args {args!r} (a dict)")
        if not self.ndraft:
            self._bad("draft_init without cfg.draft")
        self.spec_on = True
        return {"drafts": self.ndraft}

    def _spec(self, what):
        if not self.spec_on:
            self._bad(f"{what} before draft_init")

    def _seq(self, slot, what):
        q = self.seqs.get(slot)
        if q is None:
            self._bad(f"{what}: slot {slot} has no speculative sequence (spec_begin)")
        return q

    def _drafts_for(self, i, q):
        """the next round's drafts from the anchor q.last (none when its block would pass the rows)"""
        s = self.slots[i]
        if len(s.toks) + 1 + self.ndraft > self.ctx:
            q.drafts = []
            return 0
        q.drafts = self._draft(s, q.last, self.ndraft)
        return len(s.toks) + 1 + self.ndraft  # (rows the drafter writes, exclusive end)

    def spec_begin(self, slot, temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres, draft):
        self._rec("spec_begin", (slot, temp, seed, lrow, top_k, top_p, min_p, rep, freq, pres, draft))
        self._spec("spec_begin")
        if not 0 <= lrow < len(self.last_rows) or self.last_rows[lrow][0] != slot:
            self._bad(f"spec_begin: slot {slot} row {lrow} of the last step's {self.last_rows}")
        s = self.slots[slot]
        if self.last_rows[lrow][1] != len(s.toks) - 1:
            self._bad(f"spec_begin: row {self.last_rows[lrow]} is not slot {slot}'s last ({len(s.toks)})")
        if draft and len(s.toks) + 1 + self.ndraft <= self.ctx:
            self._map([(slot, len(s.toks) + 1 + self.ndraft)], "spec_begin drafts")
        q = self.seqs[slot] = _Seq(temp, seed, top_k, top_p, min_p, (rep, freq, pres))
        q.last = self._allow(self._first_mask(slot), self._next(s, [], temp, seed))
        if draft:
            self._drafts_for(slot, q)
        q.src_ok = True
        return q.last

    def _verify(self, items, draft, what):
        """items: [(slot, rows to verify, cap)] → emitted tokens a sequence. draft(i, out): the next round's drafts are
        drawn for that sequence. Every outcome is computed first, the pool mapped for all of it, then the books change
        (KV pool full: nothing changed)."""
        if self.delay:
            time.sleep(self.delay)
        res = []
        gm = {i: self.gmask.pop(i) for i, _, _ in items if i in self.gmask}  # (taken at the call's start)
        for i, d, cap in items:
            s, q = self.slots[i], self.seqs[i]
            out = []
            rows = [gm[i][k:k + RW] for k in range(0, len(gm[i]), RW)] if i in gm else []  # P808: row j's mask
            for j in range(len(d) + 1):
                t = self._allow(rows[j] if j < len(rows) else None, self._next(s, [q.last] + d[:j], q.temp, q.seed))
                out.append(t)
                if j == len(d) or t != d[j]:
                    break
            if cap and len(out) > cap:
                out = out[:cap]
            if rows:
                self.gm_drawn[i] = self.gm_drawn.get(i, 0) + min(len(out), len(rows))
            new = len(s.toks) + len(out)  # history after: + [last] + out[:-1]
            dr = draft(i, out) and new + 1 + self.ndraft <= self.ctx
            res.append((i, d, out, dr, max(len(s.toks) + 1 + len(d), new + 1 + self.ndraft if dr else 0)))
        self._map([(i, e) for i, _, _, _, e in res], what)
        st = self.stats
        st["rounds"] += 1
        self.verified = []
        for i, d, out, dr, _ in res:
            s, q = self.slots[i], self.seqs[i]
            self.verified.append(len(d))
            st["seqs"] += 1
            st["rows"] += 1 + len(d)
            st["verified"] += len(d)
            st["accepted"] += len(out) - 1
            st["emitted"] += len(out)
            s.extend([q.last] + out[:-1])
            q.last, q.drafts, q.src_ok = out[-1], [], True
            if dr:
                q.drafts = self._draft(s, q.last, self.ndraft)
        return [out for _, _, out, _, _ in res]

    def spec_round(self, slots, draft_next, caps):
        self._rec("spec_round", (slots, draft_next, caps))
        self._spec("spec_round")
        if caps and len(caps) != len(slots):
            self._bad(f"spec_round: caps {caps} for slots {slots}")
        items = []
        for b, i in enumerate(slots):
            q = self._seq(i, "spec_round")
            cap = caps[b] if caps else 0
            if cap < 0:
                self._bad(f"spec_round: cap {cap}")
            d = q.drafts[:cap - 1] if cap else list(q.drafts)
            if len(self.slots[i].toks) + 1 + len(d) > self.ctx:
                self._bad(f"spec_round: slot {i} verify rows past ctx")
            items.append((i, d, cap))
        return self._verify(items, lambda i, out: draft_next, "spec_round")

    def spec_copy(self, slot, copy, cap, follow, draft_next):
        self._rec("spec_copy", (slot, copy, cap, follow, draft_next))
        self._spec("spec_copy")
        self._seq(slot, "spec_copy")
        if slot in self.gmask:
            self._bad(f"spec_copy: slot {slot} has a grammar mask (P808: no copy round while constrained)")
        if cap and len(copy) > cap - 1:
            self._bad(f"spec_copy: {len(copy)} copied rows, cap {cap}")
        if len(copy) + 1 > VERIFY_ROWS:
            self._bad(f"spec_copy: {len(copy) + 1} rows > {VERIFY_ROWS}")
        # the copy goes on (every copied token, then follow, came out): no drafter drafts (spec_draft later)
        return self._verify([(slot, list(copy), cap)], lambda i, out: draft_next and not (
            follow >= 0 and len(out) == len(copy) + 1 and out[-1] == follow), "spec_copy")[0]

    def spec_round_copy(self, slots, draft_next, caps, copies):
        """*opt* (decode.copy_shared): spec_round with copies[b] (not empty) verified in place of sequence b's drafts"""
        self._rec("spec_round_copy", (slots, draft_next, caps, copies))
        self._spec("spec_round_copy")
        if len(copies) != len(slots) or (caps and len(caps) != len(slots)):
            self._bad(f"spec_round_copy: caps {caps}, copies of {len(copies)} for slots {slots}")
        items = []
        for b, i in enumerate(slots):
            q = self._seq(i, "spec_round_copy")
            cap = caps[b] if caps else 0
            if copies[b]:
                if i in self.gmask:
                    self._bad(f"spec_round_copy: slot {i} has a grammar mask (P808: no copy while constrained)")
                if cap and len(copies[b]) > cap - 1:
                    self._bad(f"spec_round_copy: {len(copies[b])} copied rows, cap {cap}")
                d = list(copies[b])
            else:
                d = q.drafts[:cap - 1] if cap else list(q.drafts)
            if len(self.slots[i].toks) + 1 + len(d) > self.ctx:
                self._bad(f"spec_round_copy: slot {i} verify rows past ctx")
            items.append((i, d, cap))
        if sum(1 + len(d) for _, d, _ in items) > self.cfg["logit_rows"]:
            self._bad(f"spec_round_copy: {sum(1 + len(d) for _, d, _ in items)} rows > logit_rows "
                      f"{self.cfg['logit_rows']}")
        return self._verify(items, lambda i, out: draft_next, "spec_round_copy")

    def spec_draft(self, slots):
        self._rec("spec_draft", (slots,))
        self._spec("spec_draft")
        for i in slots:
            q = self._seq(i, "spec_draft")
            if not q.src_ok:
                self._bad(f"spec_draft: slot {i} has no kept source (its anchor was replaced: spec_last)")
            e = len(self.slots[i].toks) + 1 + self.ndraft
            if e <= self.ctx:
                self._map([(i, e)], "spec_draft")
            self._drafts_for(i, q)

    def spec_last(self, slot, tok):
        self._rec("spec_last", (slot, tok))
        q = self._seq(slot, "spec_last")
        q.last, q.drafts, q.src_ok = tok, [], False

    def spec_drafts(self, slot):
        return list(self._seq(slot, "spec_drafts").drafts)

    def spec_conf(self, slot):
        return []

    def spec_verified(self):
        return list(self.verified)

    def spec_stats(self, reset):
        st = dict(self.stats)
        if reset:
            self.stats = self._zero()
        return st

    # ---- checkpoints (P146) ---------------------------------------------------------------------------------------
    def ckpt_on(self):
        return bool(self.patches["prefix_ckpt"])

    def ckpt_init(self, n):
        self._rec("ckpt_init", (n,))
        if self.ck is not None:
            self._bad("ckpt_init twice")
        self.ck = [None] * n

    def _id(self, k, what):
        if self.ck is None or not 0 <= k < len(self.ck):
            self._bad(f"{what}: buffer {k} ({'no ckpt_init' if self.ck is None else len(self.ck)})")

    def ckpt_need(self, q):
        return 1 + (1 if q % CHUNK else 0)  # its state + a copy of the chunk q falls in

    def _ck_free(self, k):
        e = self.ck[k]
        if e:
            for c in e["chunks"]:
                self._unref(c)
            self.ck[k] = None

    def ckpt_save(self, slot, k):
        self._rec("ckpt_save", (slot, k))
        self._id(k, "ckpt_save")
        if slot in self.open:  # (the engine answers false; the server never asks: no checkpoint at a marked fill's end)
            self._bad(f"ckpt_save: slot {slot} open at {self.open[slot][0]} (fill_more)")
        s = self.slots[slot]
        q = len(s.toks)
        need = self.ckpt_need(q)
        old = self.ck[k]
        back = len(old["chunks"]) if old else 0
        if self.pool_on and need > self._free() + back:
            self._ck_free(k)
            return False
        self._ck_free(k)
        self.ck[k] = {"slot": slot, "q": q, "chunks": [self._alloc() for _ in range(need)], "dr": list(s.dr)}
        return True

    def ckpt_restore(self, slot, k):
        self._rec("ckpt_restore", (slot, k))
        self._id(k, "ckpt_restore")
        e = self.ck[k]
        if not e or e["slot"] != slot:
            self._bad(f"ckpt_restore: buffer {k} is not slot {slot}'s ({e and e['slot']})")
        s, q = self.slots[slot], e["q"]
        if q > len(s.toks):
            self._bad(f"ckpt_restore: checkpoint at {q} above slot {slot}'s history {len(s.toks)}")
        j = q // CHUNK
        copy = q % CHUNK and j < len(s.chunks) and self.ref[s.chunks[j]] > 1  # a shared chunk q's rows fall in
        if self.restore_fail or (self.pool_on and copy and self._free() < 1):
            self.restore_fail = max(0, self.restore_fail - 1)
            return -1
        keep = -(-q // CHUNK)
        for c in s.chunks[keep:]:
            self._unref(c)
        del s.chunks[keep:]
        if copy:
            self._unref(s.chunks[j])
            s.chunks[j] = self._alloc()
        s.truncate(q)
        s.dr = list(e["dr"])  # the drafter's rows as saved (its row q − 1 too)
        self.open.pop(slot, None)
        for kk, x in enumerate(self.ck):
            if x and x["slot"] == slot and x["q"] > q:
                self._ck_free(kk)
        self.seqs.pop(slot, None)
        return q

    def ckpt_share(self, dst, k):
        self._rec("ckpt_share", (dst, k))
        self._id(k, "ckpt_share")
        e = self.ck[k]
        if not e:
            self._bad(f"ckpt_share: buffer {k} is empty")
        d, src, q = self.slots[dst], self.slots[e["slot"]], e["q"]
        if d.toks or d.chunks:
            self._bad(f"ckpt_share: slot {dst} not reset before")
        if dst == e["slot"]:
            self._bad("ckpt_share: a slot's own checkpoint (ckpt_restore)")
        part = 1 if q % CHUNK else 0
        if self.restore_fail or (self.pool_on and part > self._free()):
            self.restore_fail = max(0, self.restore_fail - 1)
            return -1
        for c in src.chunks[:q // CHUNK]:
            self.ref[c] += 1
            d.chunks.append(c)
        if part:
            d.chunks.append(self._alloc())
        d.extend(src.toks[:q])
        d.dr = list(e["dr"])
        self.open.pop(dst, None)
        self.seqs.pop(dst, None)
        return q

    def ckpt_drop(self, k):
        self._rec("ckpt_drop", (k,))
        self._id(k, "ckpt_drop")
        self._ck_free(k)

    def ckpt_chunks(self, k):
        e = self.ck[k] if self.ck else None
        return len(e["chunks"]) if e else 0

    def ckpt_pos(self, k):
        e = self.ck[k] if self.ck else None
        return e["q"] if e else -1

    def ckpt_slot(self, k):
        e = self.ck[k] if self.ck else None
        return e["slot"] if e else -1

    # ---- the pool's books (P125) ----------------------------------------------------------------------------------
    def kv_pool_init(self, reserve_gib, max_gib, warm):
        self._rec("kv_pool_init", (reserve_gib, max_gib, warm))
        if not self.pool_on:
            return 0
        room = max(0.0, self.mem - reserve_gib)
        gib = min(room, max_gib) if max_gib > 0 else room
        self.total = int(gib * GIB_CHUNKS)
        return self.total

    def kv_on(self):
        return self.pool_on

    def kv_total(self):
        return self.total if self.pool_on else 0

    def kv_free(self):
        return self._free() if self.pool_on else 0

    def kv_need(self, t):
        return -(-int(t) // CHUNK)

    def kv_held(self, s):
        return len(self.slots[s].chunks)

    def kv_sole(self, s):
        return sum(1 for c in self.slots[s].chunks if self.ref[c] == 1)

    def kv_shared(self, q):
        return int(q) // CHUNK

    def kv_copies(self, q):
        return 1 if int(q) % CHUNK else 0

    def mem_free(self):
        self._rec("mem_free", ())
        return [float(self.mem)] * self.world

    def mem_reclaim(self):
        """*opt*: the memory the engine rebuilds on its next use given back (the `reclaim` knob) → GiB"""
        self._rec("mem_reclaim", ())
        g, self.reclaim = float(self.reclaim), 0.0
        self.mem += g
        return g

    # ---- diagnostics ----------------------------------------------------------------------------------------------
    def history(self, s):
        return len(self.slots[s].toks)

    def set_history(self, s, n):
        self._rec("set_history", (s, n))
        self.slots[s].truncate(n)
        self.open.pop(s, None)

    def patch(self, n, on):
        self._rec("patch", (n, on))
        if n not in self.patches:
            self._bad(f"patch: unknown patch {n!r}")
        self.patches[n] = bool(on)

    def patch_on(self, n):
        if n not in self.patches:  # (the real engines stop here: patches.cc)
            self._bad(f"patch_on: unknown patch {n!r}")
        return self.patches[n]

    def sync(self):
        pass

    def sync_mode(self, m):
        self._rec("sync_mode", (m,))

    def prof(self):
        return []

    # ---- tests -----------------------------------------------------------------------------------------------------
    def tokens(self, s):
        return list(self.slots[s].toks)

    def books(self):
        """the pool's own consistency: every mapped chunk counted (slots + checkpoints) → (used, total)"""
        cnt = {}
        for s in self.slots:
            for c in s.chunks:
                cnt[c] = cnt.get(c, 0) + 1
        for e in self.ck or ():
            for c in (e["chunks"] if e else ()):
                cnt[c] = cnt.get(c, 0) + 1
        if cnt != self.ref:
            self._bad(f"pool books: maps {len(cnt)} chunks, the books {len(self.ref)}")
        return len(self.ref), self.total
