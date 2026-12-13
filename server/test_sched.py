#!/usr/bin/env python3
"""test_sched.py — the scheduler and kvguard on the fake engine (engine/tests/fake_engine.py, iface 1): the server's
check without a GPU, a checkpoint, torch, numpy or uvicorn (Python ≥ 3.11, stdlib; in the plus tree's common/ or an
exported engine). python3 server/test_sched.py [-v] [scene …] → exit 0 = every scene
passed (an expected failure, XFAIL, names a known bug and does not fail the run; one that passes is reported).

Scenes:
  same     greedy and seeded tokens are the same for plain decoding, draft rounds and draft + copy rounds (two requests
           at once), also with copies in shared rounds (decode.copy_shared); copy rounds ran
  pack     server.prefill_pack: five prompts at once share fills and LAST steps (several sequences a call, ≤ chunk
           rows); each request's tokens, drafts (MTP-style drafter), checkpoints and reuse = reading alone (plain,
           draft, draft + copy rounds)
  gather   server.prefill_gather_ms: five requests that came in together (arrive, then submitted 4 ms apart), idle and
           while a reply decodes — one fill + one LAST step of all five, their first drafts by one spec_draft (not the
           first prompt alone); tokens, drafts and checkpoints = without the window; a lone request does not wait, an
           arrival that never comes holds a read the window at most
  inside   server.checkpoint_inside: the planned point inside a fill saved by fill_ckpt (one prompt fill, not two), the
           same tokens, drafts and restore point as cutting the fill; a refused save leaves its buffer free
  b1       a long session in one slot (prefill chunks with checkpoints, P146) whose own checkpoints fill the pool: every
           turn is placed and continues its history; an edited turn restores a checkpoint
  b2       ckpt_restore and ckpt_share answering −1: the request is placed again and read from 0, the same tokens
  e2       a pool smaller than the context: a reply that outgrows it ends with "length", a prompt it can never hold is
           refused, two growing replies share it — no deadlock, no "KV pool full" from the engine
  place    a request waiting for the one slot is placed ≤ 0.2 s after the slot frees (PLACE_RETRY_S); with MemFree
           below the floor requests wait and are placed when it comes back
  forced   thinking budget, loop guard and tool_choice forcing: </think> at the budget (plain and draft rounds; the
           engine's spec_last), the call's tokens after it; a thinking loop (a 5-token pattern, one token) is closed
           at its 256th token in plain, draft and draft + copy rounds, the same reply
  grammar  P808 tool_grammar (a stand-in matcher): tool_choice forcing with the call's grammar — thinking off (the
           forced opening ends the prompt) and on (after </think>), plain and draft rounds: the reply is exactly the
           grammar's call, each constrained token drawn under its mask (spec_mask right before the draw; a round one
           mask a verify row: constrained rounds verify drafts), no copy round while constrained, a request beside it
           keeps the tokens it has alone; no mask left pending;
           tool_choice auto: a call the model opens itself — the round stops at the opening, the call's rest is the
           grammar's, then free text and draft rounds again
  drain    drain(): a running and a waiting request are cut at the deadline, run() returns
  world3   world 3 through link.hello / Mirror / replay over socketpairs: every worker's engine calls = rank 0's
           mirrored ones, the reads rank 0 makes alone are peeks only; mem_free has 3 values
  world4   the same with 4 ranks (a ring's world)
  media    a model's media hooks (a stand-in server/media.py): place for every placement (its plan, or None — the slot's
           media state cleared), feed before each chunk of a prompt with media (its slot), idle once a loop pass (work
           left keeps the loop from waiting); a second picture behind the same tokens is not reused past its first row;
           the drafter rounds by (sequences, depth) and the checkpoints saved over (kstats, ck_evicted) counted
  mfree    the frame's media memory: an item's payload let go after the chunk with its last row (never before a feed
           that reads it), its digest kept — the same picture again is reused past its rows; a request over
           server.max_media_tokens gets a 400 from the HTTP front
  sse      the HTTP side (server/app.py through stand-ins for fastapi and the chat module, draft rounds): a reply that
           opens with two tokens the parser hides — with max_tokens 1 the stream still shows its first token (the role
           chunk comes with it, not before the prefill; vLLM's), usage counts every generated token (vLLM's)
  lp       /v1/completions prompt log-probabilities through the HTTP front (the engine's optional prompt_lp): vLLM's
           two forms (echo + logprobs, prompt_logprobs) — shape and values over a prompt of several chunks, read from 0;
           a request that does not ask answers as before and makes no prompt_lp call; an engine without the call, a
           stream, max_tokens > 1 with echo, logprobs alone and the chat endpoint keep the 400; cache_salt (another
           salt reads from 0, the same one reuses) and ignore_eos (the reply goes on past an end token); plain decoding
           and draft rounds
  reclaim  memory below the floor: the engine's mem_reclaim is called (once when the watch turns low, again while a
           request waits) and the waiting request is placed when it brings the memory back (no 503); a [mem] line
  mem503   memory below the floor that does not come back: a waiting request ends after server.memory_wait_seconds
           with HTTP 503 + Retry-After (a stream: an error event), naming the node's MemAvailable and the floor; the
           request already running goes on
  norecl   an engine without mem_reclaim: the same wait, then 503; placed again once the memory is back
  ckroom   P146 in a pool full of idle slots' caches and checkpoints (Ergo's sizes, checkpoints growing with their
           position up to rings' size, 8 slots): a prompt-end checkpoint makes room as a request does — a long prompt
           sent twice and every warm request of a cold / warm series 8K … 256K reuse len − 1, the same tokens; chunk-end
           checkpoints thinned
Every scene also checks the fake engine's contract (positions, kinds, caps, pool books) and kvguard's throws == 0."""
import contextlib
import os
import random
import socket
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "engine", "tests"), os.path.join(ROOT, "tools")]
if not os.path.exists(os.path.join(ROOT, "plus.toml")):  # the plus tree's common/ (no engine names): a stand-in
    names = types.ModuleType("names")
    names.SHORT = names.STEM = names.PROJECT = "fake"
    names.METRIC, names.ENV = "fake_", "FAKE"
    names.env = lambda k: f"FAKE_{k}"
    sys.modules["names"] = names
sys.modules["media"] = None  # (a model's server/media.py needs numpy / its tower: the fake engine has no media)
import qlog  # noqa: E402

VERBOSE = "-v" in sys.argv
LINES = []


def _out(tag, msg, color=""):
    LINES.append(f"[{tag}] {msg}")
    if VERBOSE:
        sys.stdout.write(f"    [{tag}] {msg}\n")


qlog._out = _out

import fake_engine  # noqa: E402
import iface  # noqa: E402
import link  # noqa: E402
import settings  # noqa: E402

settings.patch_names = lambda root=None: dict(fake_engine.PATCHES)  # (the fake's patches.def)
from fake_engine import FakeEngine  # noqa: E402
from kvguard import KvGuard  # noqa: E402
from scheduler import Req, Scheduler  # noqa: E402

EOS, THINK_END, MSG = 2, 3, 7  # ids < fake_engine.SPECIAL: never drawn by the model's hash
CALL = [5, 6]                  # a tool call's opening tokens (tool_choice forcing)
CALL_END = 9                   # a tool call's end token (P808 scene)
WAIT_S = 20.0


def text(n, seed):
    rg = random.Random(seed)
    return [rg.randrange(fake_engine.SPECIAL, fake_engine.VOCAB) for _ in range(n)]


def chat(n, seed, msgs=3):
    """n tokens of a chat: messages opened by MSG"""
    out, k = [], max(1, n // msgs)
    for i in range(msgs):
        out += [MSG] + text(k - 1, seed * 100 + i)
    return out[:n]


class Client:
    def __init__(self, prompt, max_tokens, temp=0.0, seed=0, **attrs):
        self.out, self.fin, self.ev, self.t_fin, self.th = [], None, threading.Event(), None, None
        self.r = Req(list(prompt), max_tokens, temp, 0, 1.0, seed, self.push)
        for k, v in attrs.items():
            setattr(self.r, k, v)

    def push(self, toks, fin):
        self.out += toks
        if fin:
            self.fin, self.t_fin = fin, time.time()
            self.ev.set()

    def wait(self, s=WAIT_S):
        t0 = time.time()
        while not self.ev.wait(0.02):
            if self.th is not None and not self.th.is_alive() and not self.ev.is_set():
                raise AssertionError(f"request #{self.r.id}: the scheduler thread died (traceback above)")
            if time.time() - t0 > s:
                raise AssertionError(f"request #{self.r.id} not finished after {s:.0f} s (state {self.r.state}, "
                                     f"{len(self.out)} tokens) — deadlock?")
        return self


class Run:
    """one engine (or rank 0 of a mirrored world) + KvGuard + Scheduler running on its own thread"""

    def __init__(self, slots=2, ctx=8192, chunk=256, block=0, copy=False, pool_gib=1.0, checkpoints=16, every=1024,
                 reserve=512, floor=4.0, decode_chunk=0, eng=None, mirror=None, world=2, poll_s=0.05, wait_s=30.0,
                 align=1, big=0, copy_shared=False, pack=False, inside=False, mtp=False, gather=0):
        self.eng = eng or FakeEngine("rank0", mtp=mtp)
        if self.eng.cfg is None:
            logit = max(slots * (block + 1), 64 if copy else 0)
            self.eng.init(iface.cfg("/models/fake", "/work/table.tsv", 0, world, "10.0.0.1", 29000, slots, ctx,
                                    max(chunk, logit), logit, True, {"kind": "fake", "n": block} if block else None))
        m = mirror or self.eng
        if block:
            m.draft_init("fake", {})
        m.kv_pool_init(1.0, float(pool_gib), True)
        self.kv = KvGuard(self.eng, ctx, reserve, floor, world, wait_s=wait_s)
        self.kv.poll_s = poll_s
        self.s = Scheduler(m, [EOS], slots, ctx, chunk, think_end=THINK_END, loop_guard=True, block=block, kv=self.kv,
                           checkpoints=checkpoints, checkpoint_every=every, copy=copy, copy_rows=64, copy_match=8,
                           decode_chunk=decode_chunk, msg_start=(MSG,), ckpt_align=align, chunk_big=big,
                           copy_shared=self.eng.cfg["logit_rows"] if copy_shared else 0, pack=pack,
                           ck_inside=inside, gather_ms=gather)
        self.t = threading.Thread(target=self.s.run, daemon=True, name="sched")
        self.t.start()

    def ask(self, prompt, max_tokens, **kw):
        c = Client(prompt, max_tokens, **kw)
        c.th = self.t
        self.s.submit(c.r)
        return c

    def stop(self, after=5.0):
        self.s.drain(time.time() + after)
        self.t.join(after + 5.0)
        if self.t.is_alive():
            raise AssertionError("the scheduler did not return after drain()")
        if self.eng.contract:
            raise AssertionError(f"engine contract: {self.eng.contract[:3]}")
        if self.kv.throws:
            raise AssertionError(f"the engine threw KV pool full {self.kv.throws}× (kvguard's books were wrong)")
        self.eng.books()

    def calls(self, name):
        return [a for n, a in self.eng.log if n == name]


def diff(x, y):
    """the first index where two token lists differ"""
    return next((j for j, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ---- scenes ----------------------------------------------------------------------------------------------------------
def scene_same():
    """greedy / seeded tokens: plain = draft rounds = draft + copy rounds (= with copies in shared rounds)"""
    X = text(300, 1)
    P1 = X + X[:40]          # repeats its own text: the model copies on (P168 finds it)
    P2 = chat(500, 2)        # no repeats: hash tokens
    want = {}
    for mode, kw in (("plain", {}), ("draft", {"block": 4}), ("copy", {"block": 4, "copy": True}),
                     ("copy_shared", {"block": 4, "copy": True, "copy_shared": True})):
        R = Run(**kw)
        cs = [R.ask(P1, 200), R.ask(P2, 150), R.ask(P2, 120, temp=0.8, seed=11)]
        got = [c.wait().out for c in cs]
        R.stop()
        for i, c in enumerate(cs):
            check(c.fin == "length", f"{mode}: request {i} ended {c.fin}")
        if mode == "copy":
            check(R.calls("spec_copy"), "copy: no spec_copy round ran")
        if mode == "copy_shared":  # (decode.copy_shared: the copy prompt copies while the others decode beside it)
            check(any(any(c) for _, _, _, c in R.calls("spec_round_copy")), "copy_shared: no shared copy round ran")
        if mode != "plain":
            st = R.eng.stats
            check(R.calls("spec_round") and 0 < st["accepted"] < st["verified"],
                  f"{mode}: spec rounds {len(R.calls('spec_round'))}, accepted {st['accepted']} of {st['verified']}")
        if "plain" in want:
            for i in range(3):
                check(got[i] == want["plain"][i], f"{mode}: request {i} tokens differ from plain decoding at "
                      f"{diff(got[i], want['plain'][i])}")
        want[mode] = got
    check(want["plain"][0][:50] == (X[40:] + X)[:50], "the copy prompt was not continued by copying")


def scene_b1():
    """a long session's own checkpoints fill the pool: every turn is placed and continues"""
    R = Run(slots=2, chunk=64, every=64, checkpoints=64, pool_gib=0.25, reserve=64)  # 128 chunks = 2,048 tokens
    P = chat(300, 3)
    hist = []
    for turn in range(8):
        sent = P
        c = R.ask(P, 40).wait()
        check(c.fin == "length", f"turn {turn}: {c.fin}")
        if turn:
            check(c.r.reuse == "continued" and c.r.cached == len(hist),
                  f"turn {turn}: reuse {c.r.reuse} {c.r.cached} (history {len(hist)})")
        hist = P + c.out[:-1]
        P = P + c.out + chat(150, 10 + turn, 1)
        if len(P) + 64 > R.kv.max_tokens():
            break
    R.eng.books()
    saves = R.calls("ckpt_save")
    over = len(saves) - len({k for _, k in saves})  # saved over an older one (LRU) …
    drops = len(R.calls("ckpt_drop"))               # … or dropped for room
    check(len(saves) >= 16 and over + drops > 0,
          f"the checkpoints never filled the pool: {len(saves)} saves, {over} over older ones, {drops} drops")
    # an edited last message: back to a checkpoint below it
    E = sent[:len(sent) - 120] + chat(100, 99, 1)
    c = R.ask(E, 20).wait()
    check(c.fin == "length" and c.r.reuse == "via checkpoint", f"edited turn: {c.fin} {c.r.reuse} {c.r.cached}")
    R.stop()


def scene_b2():
    """restore / share answering −1: placed again, read from 0, the same tokens"""
    R = Run(slots=2, chunk=128, every=4096, checkpoints=8)
    P = chat(700, 4)
    a = R.ask(P, 30).wait()
    R.eng.restore_fail = 1
    b = R.ask(P, 30).wait()  # the same prompt: restore at len − 1 → −1 → from 0
    check(b.fin == "length" and b.out == a.out, f"restore −1: {b.fin}, tokens equal {b.out == a.out}")
    check(b.r.cached == 0, f"restore −1: reused {b.r.cached} ({b.r.reuse})")
    check(any(n == "ckpt_restore" for n, _ in R.eng.log), "no ckpt_restore was tried")
    c = R.ask(P, 30).wait()  # now it restores
    check(c.r.reuse == "via checkpoint" and c.out == a.out, f"restore: {c.r.reuse} {c.r.cached}")
    # share: a busy slot holds the checkpoint (a long reply), the same prompt again → ckpt_share −1 → from 0
    Q = chat(900, 5)
    long = R.ask(Q, 3000)
    t0 = time.time()
    while len(long.out) < 5 and time.time() - t0 < WAIT_S:
        time.sleep(0.005)
    R.eng.restore_fail = 1
    d = R.ask(Q, 20).wait()
    long.r.cancelled = True
    long.wait()
    check(any(n == "ckpt_share" for n, _ in R.eng.log), "no ckpt_share was tried (the busy slot's checkpoint)")
    check(d.fin == "length" and d.r.cached == 0, f"share −1: {d.fin} {d.r.reuse} {d.r.cached}")
    check(d.out == long.out[:20], "share −1: tokens differ from the same prompt's")
    R.stop()


def scene_e2():
    """a pool smaller than the context"""
    R = Run(slots=2, ctx=8192, chunk=256, pool_gib=0.125, reserve=128)  # 64 chunks = 1,024 tokens
    cap = R.kv.max_tokens()
    check(cap < 8192, f"max_tokens {cap}")
    a = R.ask(chat(700, 6), 4000).wait()
    check(a.fin == "length" and 0 < len(a.out) < 4000, f"outgrowing reply: {a.fin} after {len(a.out)}")
    b = R.ask(chat(cap + 10, 7), 10).wait()
    check(b.fin == "error" and b.r.error, f"a prompt over the pool: {b.fin}")
    c, d = R.ask(chat(400, 8), 4000), R.ask(chat(400, 9), 4000)
    c.wait(), d.wait()
    check(c.fin == "length" and d.fin == "length", f"two growing replies: {c.fin} {d.fin}")
    check(R.kv.full_ends >= 2, f"full ends {R.kv.full_ends}")
    e = R.ask(chat(300, 10), 50).wait()  # the pool is usable again
    check(e.fin == "length" and len(e.out) == 50, f"after: {e.fin} {len(e.out)}")
    R.stop()


def scene_place():
    """the waiting request takes the freed slot at once; MemFree below the floor holds requests back"""
    R = Run(slots=1, poll_s=0.1)
    a, b = R.ask(chat(400, 11), 60), R.ask(chat(400, 12), 20)
    a.wait(), b.wait()
    gap = b.r.t_place - a.t_fin
    check(gap < 0.2, f"placed {gap:.3f} s after the slot freed (PLACE_RETRY_S {0.05})")
    R.eng.mem = 1.0  # below the floor (4 GiB)
    time.sleep(0.3)
    c = R.ask(chat(300, 13), 10)
    time.sleep(0.4)
    check(c.r.state == "wait" and not c.out, f"low memory: state {c.r.state}")
    R.eng.mem = 100.0
    c.wait()
    check(c.fin == "length", f"after the memory came back: {c.fin}")
    check(len(R.kv.free_gib) == 2, f"mem_free values {R.kv.free_gib}")
    R.stop()


def scene_forced():
    """thinking budget / loop guard / tool_choice forcing"""
    loops = {}
    for block, copy in ((0, False), (4, False), (4, True)):
        R = Run(block=block, copy=copy)
        # (budget n: n − 1 thinking tokens, then </think> in place of the n-th)
        a = R.ask(chat(300, 14), 30, thinking=True, budget=7).wait()
        check(a.out[6] == THINK_END and THINK_END not in a.out[:6] and len(a.out) == 30,
              f"block {block}: budget → {a.out[:10]}")
        check(a.r.forced == "budget", f"block {block}: forced {a.r.forced}")
        b = R.ask(chat(300, 15), 30, thinking=True, budget=5, force=list(CALL)).wait()
        check(b.out[4] == THINK_END and b.out[5:7] == CALL, f"block {block}: tool forcing → {b.out[:9]}")
        loop = [MSG] + text(5, 16) * 80  # the model repeats a 5-token pattern: the guard closes the thinking
        c = R.ask(loop, 400, thinking=True).wait()
        check(c.r.forced == "loop" and THINK_END in c.out, f"block {block}: loop guard → forced {c.r.forced}")
        # the same loops alone in plain, draft and draft + copy rounds (P168: the repetition comes out of copy rounds,
        # their caps at the guard's first possible token): </think> in place of the 256th thinking token each time,
        # the same reply — a one-token loop too (a word repeated)
        d = R.ask([MSG] + text(40, 17) + [text(1, 18)[0]] * 8, 400, thinking=True).wait()
        for name, x in (("5-token", c), ("one-token", d)):
            check(x.r.forced == "loop" and x.out.index(THINK_END) == 255 and x.r.n_think == 256,
                  f"block {block} copy {copy}: {name} loop → forced {x.r.forced}, </think> at "
                  f"{x.out.index(THINK_END) if THINK_END in x.out else None}, {x.r.n_think} thinking tokens")
            check(not copy or x.r.cpn[3] >= 200, f"{name} loop: copy rounds gave {x.r.cpn[3]} tokens ({x.r.cpn})")
            want = loops.setdefault(name, x.out)
            check(x.out == want, f"block {block} copy {copy}: {name} loop's reply differs at {diff(x.out, want)}")
        if block:
            check(R.calls("spec_last"), "draft rounds: no spec_last after a forced </think>")
            check(R.calls("step") and any(a[0] == iface.INJECT for a in R.calls("step")), "no step(INJECT)")
        else:
            check(any(a[0] == iface.INJECT for a in R.calls("fill")), "plain: no fill(INJECT)")
        R.stop()


class FakeGM:
    """a stand-in for grammar.Matcher (P808): the call must be exactly seq (its forced opening first — taken at once, as
    the app does), then `end`; the mask allows the next one only; rows(drafts) as Matcher.rows"""

    def __init__(self, seq, end, force):
        self.seq, self.end, self.i, self.done = list(seq), end, 0, False
        check(self.accept(force), "FakeGM: the forced opening does not fit")

    def _mask(self, i):
        t = self.seq[i] if i < len(self.seq) else self.end
        w = bytearray(fake_engine.RW)
        w[t >> 3] |= 1 << (t & 7)  # (little-endian words: bit t & 31 of word t >> 5 = bit t & 7 of byte t >> 3)
        return bytes(w)

    def mask(self):
        return self._mask(self.i)

    def rows(self, drafts):
        out, i = [self._mask(self.i)], self.i
        for d in drafts:
            if self.done or d != (self.seq[i] if i < len(self.seq) else self.end) or i == len(self.seq):
                break  # (refused, or the end taken: nothing constrained after it)
            i += 1
            out.append(self._mask(i))
        return out

    def accept(self, toks):
        for t in toks:
            if self.done:
                return False
            if self.i < len(self.seq) and t == self.seq[self.i]:
                self.i += 1
            elif self.i == len(self.seq) and t == self.end:
                self.done = True
            else:
                return False
        return True


def scene_grammar():
    """P808: tool_choice forcing under a call grammar"""
    body = text(10, 40) + [CALL_END]
    P, Q = chat(300, 41), chat(400, 42)
    for block, copy in ((0, False), (4, True)):
        alone = Run(block=block, copy=copy)
        free = alone.ask(Q, 40, temp=0.7, seed=5).wait().out
        alone.stop()
        R = Run(block=block, copy=copy)
        # thinking off, one call (named): the prompt ends with the forced opening, the reply stops at the call's end
        g1 = FakeGM(CALL + body, EOS, CALL)
        a = R.ask(P + CALL, 60, prefix_out=list(CALL), n_prompt=len(P), stop_tok=CALL_END, gm=g1)
        b = R.ask(Q, 40, temp=0.7, seed=5)  # beside it: its own tokens and drafts
        a.wait(), b.wait()
        check(a.out == CALL + body and a.fin == "stop", f"block {block}: thinking off → {a.out[:16]} · {a.fin}")
        check(b.out == free, f"block {block}: the request beside it differs at {diff(b.out, free)}")
        # thinking on, calls then the end (required): </think> at the budget, the opening injected, the call, then EOS;
        # alone, its call repeating its prompt's text (P168 would copy it: no copy round while constrained; the drafts
        # follow it: masked rounds verify them)
        C = chat(300, 43)
        body2 = C[100:116] + [CALL_END]
        g2 = FakeGM(CALL + body2, EOS, CALL)
        c = R.ask(C, 80, thinking=True, budget=5, force=list(CALL), gm=g2).wait()
        check(c.out[4] == THINK_END and c.out[5:] == CALL + body2 and c.fin == "stop",
              f"block {block}: thinking on → {c.out[:20]} · {c.fin}")
        # tool_choice auto: the model opens a call itself (its prompt has pre, the opening, a call that goes wrong after
        # 5 tokens: induction copies it); the round stops at the opening, the call's rest is the grammar's (its first 5
        # tokens the model's own: masked rounds verify their drafts), then free text with drafts again
        base, pre, junk = chat(300, 44), text(5, 45), text(8, 46)
        core = junk[:5] + text(5, 47)
        A = base + pre + [CALL[0]] + junk + [CALL_END] + text(20, 48) + base[-4:]
        arm = FakeArm(CALL[0], core, CALL_END)
        n0 = len(R.eng.log)
        d = R.ask(A, 60, gm_arm=arm).wait()
        want = pre + [CALL[0]] + core + [CALL_END]
        check(d.out[:len(want)] == want and len(d.out) == 60,
              f"block {block}: auto → {d.out[:len(want) + 2]} (want {want})")
        check(len(arm.made) == 1 and arm.made[0].done, f"block {block}: auto: {[m.done for m in arm.made]}")
        if block:  # after the call: rounds verify drafts again
            log = R.eng.log[n0:]
            k = max(i for i, (n, _) in enumerate(log) if n == "spec_mask")
            check(any(n == "spec_round" and a[2][0] > 1 for n, a in log[k + 1:]),
                  f"block {block}: auto: no draft round after the call")
        # every constrained token drawn under its mask: a's body, c's body and EOS, d's call after the opening
        n = len(body) + len(body2) + 1 + len(core) + 1
        check(sum(R.eng.gm_drawn.values()) == n, f"block {block}: {R.eng.gm_drawn} masked draws for {n} tokens")
        draws = ("spec_begin", "spec_round", "run") if block else ("run",)
        pend, wide = {}, 0  # slot → the spec_mask call's index; each must be used by the next draw of that slot
        for k, (n, args) in enumerate(R.eng.log):
            if n == "spec_mask":
                check(args[1] == 0 or args[0] not in pend, f"block {block}: a second mask before a draw ({k})")
                if args[1]:
                    pend[args[0]] = k
                else:
                    pend.pop(args[0], None)
            elif n in draws:
                sl = args[0] if n == "spec_round" else [args[0]] if n == "spec_begin" else args[3]
                for j, i in enumerate(sl):
                    if pend.pop(i, None) is not None and n == "spec_round":
                        wide += args[2][j] > 1
        check(not pend and not R.eng.gmask, f"block {block}: masks left pending {pend} {R.eng.gmask}")
        check(not block or wide, f"block {block}: no constrained round verified drafts")
        R.stop()


class FakeArm:
    """a stand-in for grammar.Arm (P808 tool_choice auto): new() → a FakeGM that took the opening, the call core, end"""

    def __init__(self, trig, core, end):
        self.trig, self.core, self.end, self.made = trig, list(core), end, []

    def new(self):
        self.made.append(FakeGM([self.trig] + self.core, self.end, [self.trig]))
        return self.made[-1]


def scene_drain():
    """cut at the deadline"""
    R = Run(slots=1)
    R.eng.delay = 0.002  # (a reply that would run for minutes)
    a = R.ask(chat(300, 17), 100000)
    b = R.ask(chat(300, 18), 10)
    t0 = time.time()
    while not a.out and time.time() - t0 < WAIT_S:
        time.sleep(0.005)
    R.s.drain(time.time() + 0.2)
    a.wait(), b.wait()
    R.t.join(5.0)
    check(not R.t.is_alive(), "run() did not return after the deadline")
    check(a.fin == "abort" and b.fin == "abort", f"cut: {a.fin} {b.fin}")
    R.stop()


def scene_world(W):
    """W ranks: the workers replay exactly rank 0's mirrored calls"""
    pairs = [socket.socketpair() for _ in range(W - 1)]
    workers, done = [], {}
    dig = {"settings": "s", "sources": "x"}

    def worker(r, sock):
        e = FakeEngine(f"rank{r}")
        f = link.hello(sock, r, dig)
        e.init(iface.cfg("/models/fake", "/work/table.tsv", r, W, "10.0.0.1", 29000, 2, 8192, 256, 10, True,
                         {"kind": "fake", "n": 4}))
        done[r] = (e, link.replay(e, link.reader(f)))

    for r, (a, b) in enumerate(pairs, 1):
        t = threading.Thread(target=worker, args=(r, b), daemon=True)
        t.start()
        workers.append(t)
    socks = [a for a, _ in pairs]
    link.hello(socks, 0, dig)
    e0 = FakeEngine("rank0")
    e0.init(iface.cfg("/models/fake", "/work/table.tsv", 0, W, "10.0.0.1", 29000, 2, 8192, 256, 10, True,
                      {"kind": "fake", "n": 4}))
    m = link.Mirror(e0, socks)
    R = Run(eng=e0, mirror=m, block=4, copy=True, world=W, checkpoints=8, chunk=128)
    X = text(200, 19)
    cs = [R.ask(X + X[:30], 80), R.ask(chat(600, 20), 60, temp=0.7, seed=3)]
    for c in cs:
        c.wait()
    c = R.ask(chat(600, 20), 20).wait()  # the same prompt again: a checkpoint
    check(c.r.reuse == "via checkpoint", f"resend: {c.r.reuse}")
    R.stop()
    m.close()
    for t in workers:
        t.join(10.0)
    check(len(done) == W - 1, "a worker did not finish its replay")
    mirrored = [x for x in e0.log if x[0] not in fake_engine.PEEK and x[0] != "init"]
    for r, (e, n) in sorted(done.items()):
        theirs = [x for x in e.log if x[0] != "init"]
        check(not e.contract, f"rank {r} contract: {e.contract[:2]}")
        check(n == len(theirs), f"rank {r}: replay counted {n}, the engine saw {len(theirs)}")
        if theirs != mirrored:
            i = diff(theirs, mirrored)
            raise AssertionError(f"rank {r}: call {i} differs: {theirs[i:i + 1]} vs rank 0 {mirrored[i:i + 1]} "
                                 f"({len(theirs)} vs {len(mirrored)} calls)")
        check(e.tokens(0) == e0.tokens(0) and e.tokens(1) == e0.tokens(1), f"rank {r}: slot histories differ")
    check(any(x[0] == "spec_copy" for x in mirrored) and any(x[0] == "ckpt_restore" for x in mirrored),
          f"world {W}: no copy round or restore was mirrored")
    check(len(R.kv.free_gib) == W, f"mem_free values {R.kv.free_gib}")


def scene_ckdraft():
    """P146 restore with an MTP-style drafter (its row q − 1 holds the token after q as the earlier prompt had it): a
    prompt that leaves the history exactly at a checkpoint (A's last-row checkpoint, A[:-1] + other text) restores a
    lower one, and its rounds draft what the cold read drafts — the same tokens either way"""
    A = chat(2400, 21, msgs=4)
    B = A[:-1] + text(40, 22)

    def run(prompts):
        eng = FakeEngine("rank0", mtp=True)
        drafts, f = [], eng._draft
        eng._draft = lambda s, last, n, extra=(): drafts.append(f(s, last, n, extra)) or drafts[-1]
        R = Run(slots=1, block=4, eng=eng)
        out = []
        for p in prompts:
            n0 = len(drafts)
            c = R.ask(p, 80).wait()
            out.append((c, drafts[n0:]))
        R.stop()
        return out

    (_, _), (warm, dw) = run([A, B])
    [(cold, dc)] = run([B])
    check(warm.r.reuse == "via checkpoint" and 0 < warm.r.cached < len(A) - 1,
          f"B: reuse {warm.r.reuse} {warm.r.cached} (a checkpoint below the common prefix {len(A) - 1})")
    check(warm.out == cold.out, f"B's tokens differ from the cold read at {diff(warm.out, cold.out)}")
    check(dw == dc, f"B's drafts differ from the cold read's (round {diff(dw, dc)} of {len(dc)})")


def scene_media():
    """the media hooks (place / feed / idle) through a stand-in media module"""
    import scheduler as S
    log, work = [], [3]

    class M:
        @staticmethod
        def place(eng, slot, plan):
            log.append(("place", slot, plan))

        @staticmethod
        def feed(eng, plan, c0, c1, slot=None):
            log.append(("feed", slot, c0, c1))

        @staticmethod
        def idle(eng, budget_s):
            log.append(("idle",))
            work[0] = max(0, work[0] - 1)
            return work[0] > 0

    def pic(ids, digest, row, n):
        p = Prompt(ids)
        p.media = types.SimpleNamespace(items=[types.SimpleNamespace(digest=digest)],
                                        spans=[types.SimpleNamespace(item=0, group=0, row=row, n=n)])
        return p

    class Prompt(list):
        media = None

        def __add__(self, other):
            q = Prompt(list.__add__(self, other))
            q.media = self.media
            return q

    saved = S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE
    S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE = M, True, M.idle, M.place
    try:
        R = Run(slots=1, chunk=128, block=4, checkpoints=4)
        P = chat(600, 31)
        pa, pb = pic(P, "x", 200, 64), pic(P, "y", 200, 64)  # the same ids, another picture at row 200
        a, b = Client(pa, 30), Client(pb, 30)
        for x, p in ((a, pa), (b, pb)):  # (Req keeps the Prompt itself, as the HTTP front gives it)
            x.r.prompt, x.th = p, R.t
            R.s.submit(x.r)
            x.wait()
        c = R.ask(chat(300, 32), 30).wait()          # no media
        R.stop()
    finally:
        S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE = saved
    pl = [x for x in log if x[0] == "place"]
    check(len(pl) == 3 and pl[0][2] is not None and pl[1][2] is not None and pl[2][2] is None,
          f"place calls {[(x[1], x[2] is not None) for x in pl]}")
    fd = [x for x in log if x[0] == "feed"]
    check(fd and all(x[1] == 0 for x in fd) and fd[0][2] == 0, f"feed calls {fd[:3]}")
    check(b.r.cached <= 200, f"the second picture reused {b.r.cached} rows (past its row 200)")
    check(sum(1 for x in log if x[0] == "idle") >= 3 and work[0] == 0, f"idle calls / work left {work[0]}")
    check(R.s.kstats and all(len(v) == 5 and v[0] > 0 for v in R.s.kstats.values()), f"kstats {R.s.kstats}")
    check(a.fin == b.fin == c.fin == "length", f"finishes {a.fin} {b.fin} {c.fin}")


def scene_mfree():
    """the frame's media memory: an item's payload is let go after the chunk with its last row (scheduler._media_fed,
    the default _release: buffers → None, the digest kept) and never before a feed that reads it; the same picture sent
    again is still reused past its rows (the digest); the HTTP front's cap on a request's media rows
    (server.max_media_tokens → chat.media_tokens): a 400"""
    import asyncio
    import scheduler as S
    seen = []  # (c0, c1, the payload there) for every chunk that touches a picture's rows

    class M:
        @staticmethod
        def feed(eng, plan, c0, c1):
            for sp in plan.spans:
                if c0 < sp.row + sp.n and sp.row < c1:
                    seen.append((c0, c1, plan.items[sp.item].px is not None))

    class Prompt(list):
        media = None

    def pic(ids, digest, row, n):
        p = Prompt(ids)
        p.media = types.SimpleNamespace(items=[types.SimpleNamespace(digest=digest, grid=(1, 1, n), px=bytearray(n))],
                                        spans=[types.SimpleNamespace(item=0, group=0, row=row, n=n)])
        return p

    saved = S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE, S.MEDIA_RELEASE
    S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE, S.MEDIA_RELEASE = M, False, None, None, None
    try:
        R = Run(slots=1, chunk=128, block=4, checkpoints=4)
        P = chat(600, 33)
        pa, pb = pic(P, "x", 200, 300), pic(P, "x", 200, 300)  # rows 200 … 499 over chunks 128 … 512; then again
        a, b = Client(pa, 20), Client(pb, 20)
        for x, p in ((a, pa), (b, pb)):
            x.r.prompt, x.th = p, R.t
            R.s.submit(x.r)
            x.wait()
        R.stop()
    finally:
        S.media, S.FEED_SLOT, S.MEDIA_IDLE, S.MEDIA_PLACE, S.MEDIA_RELEASE = saved
    ia, ib = pa.media.items[0], pb.media.items[0]
    check(len(seen) >= 3 and all(x[2] for x in seen), f"feeds over the picture {seen} (the payload there at each)")
    check(ia.px is None and ia.digest == "x" and ia.grid == (1, 1, 300), f"after its prefill: payload {ia.px is not None}"
          f", digest {ia.digest!r}, grid {ia.grid}")
    check(b.r.cached >= 500 and ib.px is None, f"the same picture again: reused {b.r.cached} (want past row 500), "
                                               f"payload let go {ib.px is None}")

    class Chat:  # the HTTP side: a render with media whose plan holds 300 rows, against a cap of 256
        defaults, media_tokens = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}, 256

        def template_kwargs(self, b):
            return {}

        def render(self, msgs, tl, thinking, level, kw):
            return types.SimpleNamespace(reasoning=False, media=({"type": "image_url"},))

        def encode_chat(self, rd):
            return pic(text(600, 34), "z", 200, 300)

    with _app(object) as A:
        R = Run(slots=1, block=4)
        app = A.build(Chat(), R.s, "fake/model", 8192)
        resp = asyncio.run(app.routes["/v1/chat/completions"](_HttpReq({"messages": [{"role": "user", "content": "x"}],
                                                                       "max_tokens": 4})))
        R.stop()
    body = __import__("json").dumps(resp.body)
    check(resp.status_code == 400 and "server.max_media_tokens" in body, f"cap: {resp.status_code} {body[:160]}")


class _HttpReq:
    """a request body for the stand-in HTTP front"""

    def __init__(self, b):
        self.b = __import__("json").dumps(b).encode()

    async def body(self):
        return self.b

    async def is_disconnected(self):
        return False


@contextlib.contextmanager
def _app(parser):
    """server/app.py imported with stand-ins for fastapi and the chat module (no uvicorn, no tokenizer): → the module;
    the stand-in FastAPI's routes are app.routes[path], a response's .status_code / .body"""
    import importlib
    import io

    class FastAPI:
        def __init__(self):
            self.routes = {}

        def post(self, path):
            return lambda fn: self.routes.setdefault(path, fn)
        get = post

    class Resp:
        def __init__(self, body=None, status_code=200, media_type=None, headers=None):
            self.body, self.status_code, self.headers = body, status_code, dict(headers or {})

    fa, far, cm = (types.ModuleType(n) for n in ("fastapi", "fastapi.responses", "chat"))
    fa.FastAPI, fa.Request = FastAPI, object
    far.JSONResponse = far.PlainTextResponse = far.StreamingResponse = Resp
    cm.Detok, cm.Parser, cm.TemplateError = object, parser, type("TemplateError", (Exception,), {})
    cm.normalize_messages, cm.normalize_tools = (lambda m: m), (lambda t: None)
    cm.thinking_mode = lambda b: (False, None)
    stand = {"fastapi": fa, "fastapi.responses": far, "chat": cm, "app": None}
    try:
        import model  # noqa: F401  (an exported engine's server/model.py: stdlib; the plus tree's common/ has none)
    except ImportError:
        stand["model"] = types.ModuleType("model")
    saved = {k: sys.modules.get(k) for k in stand}
    sys.modules.update({k: v for k, v in stand.items() if v is not None})
    sys.modules.pop("app", None)
    try:
        A = importlib.import_module("app")
        A.open = lambda *a, **kw: io.StringIO()  # (build's timing log: /work/results/serve/timing.log)
        yield A
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def scene_sse():
    """the stream's first chunk and usage on a reply whose first tokens the parser hides (Inkling-2's
    <|message_model|> <|content_text|>): the role chunk comes with the first generated token; completion_tokens = every
    generated token (hidden ones and the end token too), max_tokens counting them all"""
    import asyncio
    import json
    HID = (8, 9)  # the reply's framing (ids < SPECIAL): the stand-in parser hides them

    class Parser:
        def __init__(self, *a, **kw):
            pass

        def feed(self, toks, final=False):
            return [("content", f"{t} ") for t in toks if t not in HID]

    class Chat:
        defaults, prompt = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}, []

        def template_kwargs(self, b):
            return {}

        def render(self, msgs, tl, thinking, level, kw):
            return types.SimpleNamespace(reasoning=False, media=())

        def encode_chat(self, rd):
            return list(self.prompt)

    HttpReq = _HttpReq
    with _app(Parser) as A:
        R = Run(slots=1, block=4)
        begin = R.eng.spec_begin

        def slow_begin(*a):  # the first token comes 0.3 s after the request: a role chunk sent at once shows
            time.sleep(0.3)
            return begin(*a)
        R.eng.spec_begin = slow_begin
        reqs, submit = [], R.s.submit
        R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
        ch = Chat()
        app = A.build(ch, R.s, "fake/model", 8192)
        body = text(5, 42)  # the answer's text: the model continues the prompt's copy (the induction rule)
        ch.prompt = text(40, 41) + text(4, 43) + list(HID) + body + [EOS] + text(20, 44) + text(4, 43)

        async def ask(mt, stream=True):
            b = {"messages": [{"role": "user", "content": "x"}], "max_tokens": mt, "temperature": 0, "seed": 1,
                 "stream": stream, "stream_options": {"include_usage": True}}
            resp = await app.routes["/v1/chat/completions"](HttpReq(b))
            if not stream:
                return resp
            out = []
            async for line in resp.body:
                if line.startswith("data: {"):
                    out.append((time.time(), json.loads(line[6:])))
            return out

        async def main():
            return await ask(1), await ask(50), await ask(50, stream=False)
        one, full, whole = asyncio.run(main())
        R.stop()
    for name, got, r, n, fin, txt in (("max_tokens 1", one, reqs[0], 1, "length", ""),
                                      ("to its end", full, reqs[1], len(HID) + len(body) + 1, "stop",
                                       "".join(f"{t} " for t in body))):
        deltas = [c["choices"][0] for _, c in got if c["choices"]]
        usage = next((c["usage"] for _, c in got if c.get("usage")), {})
        t_role = next((t for t, c in got if c["choices"] and c["choices"][0]["delta"].get("role")), None)
        check(deltas and deltas[0]["delta"] == {"role": "assistant", "content": ""},
              f"{name}: the first chunk is not the role chunk: {deltas[:1]}")
        check(t_role is not None and r.t_first is not None and t_role >= r.t_first,
              f"{name}: the role chunk came {(t_role or 0) - (r.t_first or 0):+.3f} s from the first token (before it)")
        check(sum(1 for d in deltas if "role" in d["delta"]) == 1, f"{name}: role chunks {deltas}")
        check(deltas[-1]["finish_reason"] == fin and "".join(d["delta"].get("content") or "" for d in deltas) == txt,
              f"{name}: finish {deltas[-1]['finish_reason']} (want {fin}), content "
              f"{''.join(d['delta'].get('content') or '' for d in deltas)!r} (want {txt!r})")
        check(usage.get("completion_tokens") == n, f"{name}: completion_tokens {usage.get('completion_tokens')}, want "
                                                   f"{n} (every generated token: hidden, text, end)")
    msg = whole["choices"][0]["message"]
    check(msg["content"] == "".join(f"{t} " for t in body) and whole["usage"]["completion_tokens"] == len(HID) +
          len(body) + 1, f"not streamed: content {msg['content']!r} · usage {whole['usage']}")


# ---- prompt log-probabilities, cache_salt, ignore_eos ---------------------------------------------------------------
class _NoLp(FakeEngine):
    """a binding without the optional prompt_lp"""

    def __getattribute__(self, n):
        if n == "prompt_lp":
            raise AttributeError(n)
        return super().__getattribute__(n)


class _IdChat:
    """the stand-in chat module for /v1/completions: a token's text is its id and a space"""
    defaults = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}

    def encode(self, text):
        return [int(x) for x in text.split()]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"{t} " for t in ids)

    def template_kwargs(self, b):  # (the chat endpoint: one fixed prompt)
        return {}

    def render(self, msgs, tl, thinking, level, kw):
        return types.SimpleNamespace(reasoning=False, media=())

    def encode_chat(self, rd):
        return [20, 21, 22]


def scene_lp():
    """/v1/completions prompt log-probabilities through the HTTP front (vLLM's two forms: echo + logprobs,
    prompt_logprobs): the response's shape and values (the fake engine's prompt_lp rows in prompt order over several
    chunks), the prompt read from 0 and nothing reused; requests that do not ask are answered as before and make no
    prompt_lp call; an engine without the call, a stream, max_tokens > 1 with echo, logprobs without echo and the chat
    endpoint keep the 400; cache_salt and ignore_eos"""
    import asyncio
    import json
    from fake_engine import lp_fake

    def post(app, b, path="/v1/completions"):
        return asyncio.run(app.routes[path](_HttpReq(b)))

    def err(resp, text, name):
        e = (resp.body or {}).get("error", {}) if not isinstance(resp, dict) and isinstance(resp.body, dict) else {}
        check(getattr(resp, "status_code", 200) == 400 and text in e.get("message", ""),
              f"{name}: want 400 with {text!r}, got {getattr(resp, 'status_code', 200)} {e.get('message', resp)!r:.160}")

    P = text(700, 61)  # (chunk 256: two fills of 256, one of 187, the last row's step)
    n = len(P)
    with _app(_TextParser) as A:
        for block in (0, 4):
            R = Run(slots=2, block=block)
            reqs, submit = [], R.s.submit
            R.s.submit = lambda r: (reqs.append(r), submit(r))[1]
            app = A.build(_IdChat(), R.s, "fake/model", 8192)
            plain = {"prompt": P, "max_tokens": 6, "temperature": 0}
            a0 = post(app, plain)
            check(isinstance(a0, dict) and set(a0["choices"][0]) == {"index", "text", "finish_reason", "logprobs"} and
                  a0["choices"][0]["logprobs"] is None and not R.calls("prompt_lp"),
                  f"block {block}: a request that does not ask: {a0 if not isinstance(a0, dict) else a0['choices'][0]}")
            # echo + logprobs 2 (the site's first form, with top 2)
            e = post(app, {"prompt": P, "max_tokens": 1, "temperature": 0, "echo": True, "logprobs": 2})
            check(isinstance(e, dict), f"block {block}: echo form → {getattr(e, 'status_code', '')} {getattr(e, 'body', '')}")
            c, r = e["choices"][0], reqs[-1]
            L, gen = c["logprobs"], r.slot.hist[n:n + 1] or [r.last]
            want = [None] + [lp_fake(i, P[i + 1], 2)[0] for i in range(n - 1)]
            check(r.cached == 0 and e["usage"]["prompt_tokens"] == n and e["usage"]["prompt_tokens_details"] ==
                  {"cached_tokens": 0}, f"block {block}: echo form reused {r.cached} of a prompt a slot held")
            check(len(L["tokens"]) == len(L["token_logprobs"]) == len(L["top_logprobs"]) == len(L["text_offset"]) == n + 1
                  and L["token_logprobs"][:n] == want and L["tokens"][:3] == [f"{t} " for t in P[:3]],
                  f"block {block}: echo form: {len(L['tokens'])} tokens (want {n + 1}); first values "
                  f"{L['token_logprobs'][:3]} (want {want[:3]})")
            check(L["top_logprobs"][0] is None and len(L["top_logprobs"][5]) == 3 and
                  list(L["top_logprobs"][5].items())[0] == (f"{P[5]} ", want[5]) and
                  L["text_offset"][2] == len(f"{P[0]} {P[1]} "),
                  f"block {block}: echo form: top_logprobs[5] {L['top_logprobs'][5]} · offsets {L['text_offset'][:3]}")
            # (the reply's first token: the last row's most likely one — the fake's greedy draw)
            check(L["token_logprobs"][n] == -0.25 and c["text"] == "".join(f"{t} " for t in P + gen) and
                  c["finish_reason"] == "length" and "prompt_logprobs" not in c,
                  f"block {block}: echo form: the reply's token {L['tokens'][n]!r} {L['token_logprobs'][n]} (want −0.25)")
            calls = R.calls("prompt_lp")
            check([len(x[1]) for x in calls] == [256, 256, n - 513, 1] and all(x[0] == 0 and x[2] == 2 for x in calls)
                  and calls[0][1] == P[1:257] and calls[-1][1] == [-1],
                  f"block {block}: prompt_lp calls {[(x[0], len(x[1]), x[2]) for x in calls]}")
            # prompt_logprobs 0 (the site's second form); the reply goes on (max_tokens 5)
            k0 = len(calls)
            p = post(app, {"prompt": P, "max_tokens": 5, "temperature": 0, "prompt_logprobs": 0})
            c, r = p["choices"][0], reqs[-1]
            PL = c["prompt_logprobs"]
            check(r.cached == 0 and c["logprobs"] is None and len(PL) == n and PL[0] is None and
                  all(len(x) == 1 for x in PL[1:]) and PL[7] == {str(P[7]): {"logprob": want[7], "rank": None,
                                                                             "decoded_token": f"{P[7]} "}},
                  f"block {block}: prompt_logprobs 0: {len(PL)} rows, [7] = {PL[7] if len(PL) > 7 else None}")
            check(c["text"] == a0["choices"][0]["text"][:len(c["text"])] and p["usage"]["completion_tokens"] == 5 and
                  len(R.calls("prompt_lp")) == k0 + 4 and R.calls("prompt_lp")[-1][2] == 0,
                  f"block {block}: prompt_logprobs: reply {c['text']!r} (the plain reply starts {a0['choices'][0]['text']!r})")
            p3 = post(app, {"prompt": P[:40], "max_tokens": 1, "prompt_logprobs": 3})["choices"][0]["prompt_logprobs"]
            check(len(p3) == 40 and len(p3[9]) == 4 and [v["rank"] for v in p3[9].values()] == [None, 1, 2, 3],
                  f"block {block}: prompt_logprobs 3: [9] = {p3[9]}")
            json.dumps([e, p], allow_nan=False)
            # the same prompt, not asking: it continues what the last request's slot holds
            a1 = post(app, plain)
            check(reqs[-1].cached > 0 and a1["choices"][0] == a0["choices"][0],
                  f"block {block}: after the log-probability requests a plain one reused {reqs[-1].cached}, reply "
                  f"{a1['choices'][0]['text']!r} (before: {a0['choices'][0]['text']!r})")
            # refused
            err(post(app, {"prompt": P, "max_tokens": 1, "echo": True, "logprobs": 1, "stream": True}),
                "unavailable with stream", "stream")
            err(post(app, {"prompt": P, "max_tokens": 4, "echo": True, "logprobs": 1}), "max_tokens must be 1", "max_tokens 4")
            err(post(app, {"prompt": P, "max_tokens": 1, "logprobs": 1}), "logprobs are unavailable", "logprobs alone")
            err(post(app, {"prompt": P, "max_tokens": 1, "prompt_logprobs": 21}), "greater than max allowed", "top 21")
            err(post(app, {"prompt": P, "max_tokens": 1, "cache_salt": ""}), "cache_salt", "empty salt")
            err(post(app, {"messages": [{"role": "user", "content": "x"}], "max_tokens": 1, "prompt_logprobs": 0},
                     "/v1/chat/completions"), "prompt_logprobs are unavailable", "chat")
            # cache_salt: a prompt under another salt reads from 0; the same salt again reuses
            Q = text(600, 62)
            got = []
            for salt in ("a", "b", "b", None, None):
                post(app, dict({"prompt": Q, "max_tokens": 2, "temperature": 0}, **({"cache_salt": salt} if salt else {})))
                got.append(reqs[-1].cached)
            check(got[0] == 0 and got[1] == 0 and got[2] > 0 and got[3] == 0 and got[4] > 0,
                  f"block {block}: cache_salt a, b, b, none, none → cached {got} (want 0, 0, > 0, 0, > 0)")
            # ignore_eos: the model copies its prompt's text past an end token
            body = text(5, 63)
            E = text(40, 64) + text(4, 65) + body + [EOS] + text(20, 66) + text(4, 65)
            x = post(app, {"prompt": E, "max_tokens": 12, "temperature": 0})
            y = post(app, {"prompt": E, "max_tokens": 12, "temperature": 0, "ignore_eos": True})
            check(x["choices"][0]["finish_reason"] == "stop" and x["usage"]["completion_tokens"] == len(body) + 1 and
                  y["choices"][0]["finish_reason"] == "length" and y["usage"]["completion_tokens"] == 12 and
                  y["choices"][0]["text"].startswith(x["choices"][0]["text"] + f"{EOS} "),
                  f"block {block}: ignore_eos: without {x['choices'][0]['finish_reason']} {x['usage']['completion_tokens']} · "
                  f"with {y['choices'][0]['finish_reason']} {y['usage']['completion_tokens']} {y['choices'][0]['text']!r}")
            R.stop()
        R = Run(slots=1, eng=_NoLp("rank0"))
        app = A.build(_IdChat(), R.s, "fake/model", 8192)
        err(post(app, {"prompt": P, "max_tokens": 1, "echo": True, "logprobs": 1}), "logprobs are unavailable",
            "no prompt_lp: echo form")
        err(post(app, {"prompt": P, "max_tokens": 1, "prompt_logprobs": 0}), "prompt_logprobs are unavailable",
            "no prompt_lp: prompt_logprobs")
        ok = post(app, {"prompt": P[:50], "max_tokens": 3})
        check(isinstance(ok, dict) and ok["choices"][0]["logprobs"] is None, "no prompt_lp: a plain request")
        R.stop()


# ---- memory below the floor: reclaim, a bounded wait, then 503 -------------------------------------------------------
class _TextParser:
    """the stand-in parser: every token as content"""

    def __init__(self, *a, **kw):
        pass

    def feed(self, toks, final=False):
        return [("content", f"{t} ") for t in toks]


class _TextChat:
    """the stand-in chat module's renderer: every request is the same prompt"""
    defaults = {"temperature": 0.0, "top_k": -1, "top_p": 1.0}

    def __init__(self, prompt):
        self.prompt = list(prompt)

    def template_kwargs(self, b):
        return {}

    def render(self, msgs, tl, thinking, level, kw):
        return types.SimpleNamespace(reasoning=False, media=())

    def encode_chat(self, rd):
        return list(self.prompt)


def _http(app, stream=False, mt=8):
    """one chat request through the stand-in HTTP front → (the response — streamed: (response, its data events) —,
    seconds it took)"""
    import asyncio
    import json
    b = {"messages": [{"role": "user", "content": "x"}], "max_tokens": mt, "temperature": 0, "stream": stream}

    async def go():
        resp = await app.routes["/v1/chat/completions"](_HttpReq(b))
        if not stream:
            return resp
        return resp, [json.loads(x[6:]) async for x in resp.body if x.startswith("data: {")]
    t0 = time.time()
    out = asyncio.run(go())
    return out, time.time() - t0


def _refused(resp, dt, wait_s, mem, name):
    """resp: the HTTP front's 503 for a request refused after wait_s below the floor (4 GiB), the memory mem"""
    err = (resp.body or {}).get("error", {}) if isinstance(resp.body, dict) else {}
    msg = err.get("message", "")
    check(resp.status_code == 503 and err.get("code") == 503 and resp.headers.get("Retry-After") == "1",
          f"{name}: HTTP {resp.status_code} {err} · headers {resp.headers} (want 503, Retry-After 1)")
    check(f"MemAvailable rank0 {mem:.1f}" in msg and "floor of 4 GiB" in msg and "server.memory_floor_gib" in msg,
          f"{name}: the message does not name the memory and the floor: {msg!r}")
    check(wait_s <= dt < wait_s + 2.0, f"{name}: answered after {dt:.2f} s (memory_wait_seconds {wait_s})")


def scene_reclaim():
    """low memory → mem_reclaim → placed when it brings the memory back"""
    R = Run(slots=1, wait_s=5.0)
    R.kv.reclaim_s = 0.1
    R.eng.mem = 3.0  # below the floor (4 GiB); nothing to give back yet
    time.sleep(0.3)
    n = len(R.calls("mem_reclaim"))
    check(R.kv.low and n == 1, f"low {R.kv.low}, mem_reclaim ×{n} (want 1: the watch turned low, no request waits)")
    c = R.ask(chat(300, 53), 20)
    time.sleep(0.3)
    check(c.r.state == "wait" and not c.out, f"low memory: state {c.r.state}")
    R.eng.reclaim = 2.0  # what the engine can rebuild (its graphs): the next reclaim brings 5 GiB
    c.wait()
    check(c.fin == "length" and len(c.out) == 20 and c.r.t_place is not None, f"after the reclaim: {c.fin} {len(c.out)}")
    check(not R.kv.low and R.kv.refused == 0 and R.eng.mem == 5.0 and len(R.calls("mem_reclaim")) >= 2,
          f"low {R.kv.low} · refused {R.kv.refused} · mem {R.eng.mem} · mem_reclaim ×{len(R.calls('mem_reclaim'))}")
    check(any("[mem] reclaim · freed rank0 +2.00 · rank1 +2.00 GiB" in x and "above the floor" in x for x in LINES),
          "no [mem] reclaim line with the GiB freed per rank and the memory after")
    R.stop()


def scene_mem503():
    """low memory that does not come back: 503 + Retry-After after memory_wait_seconds; the running request goes on"""
    with _app(_TextParser) as A:
        R = Run(slots=2, wait_s=0.5)
        R.eng.delay = 0.002  # (a reply that runs for the whole scene)
        a = R.ask(chat(300, 51), 100000)
        t0 = time.time()
        while not a.out and time.time() - t0 < WAIT_S:
            time.sleep(0.005)
        R.eng.mem = 1.0  # below the floor; mem_reclaim gives nothing back
        time.sleep(0.3)
        check(R.kv.low, "the watch did not turn low")
        app = A.build(_TextChat(chat(200, 52)), R.s, "fake/model", 8192)
        resp, dt = _http(app)
        _refused(resp, dt, 0.5, 1.0, "not streamed")
        (resp, evs), dt = _http(app, stream=True)
        e = evs[-1].get("error", {}) if evs else {}
        check(e.get("code") == 503 and "MemAvailable rank0 1.0" in e.get("message", "") and 0.5 <= dt,
              f"streamed: events {evs[-2:]} after {dt:.2f} s (want an error event, code 503)")
        check(a.fin is None and a.r.state == "decode" and a.out, f"the running request: {a.fin} {a.r.state}")
        check(R.kv.refused == 2 and len(R.calls("mem_reclaim")) == 1,
              f"refused {R.kv.refused} · mem_reclaim ×{len(R.calls('mem_reclaim'))} (want 2 · 1)")
        check(sum(1 for x in LINES if x.startswith("[mem] #") and "503" in x) == 2, "no [mem] line per refused request")
        a.r.cancelled = True
        a.wait()
        R.eng.mem = 100.0
        R.stop()


class _NoReclaim(FakeEngine):
    """a binding without the optional mem_reclaim"""

    def __getattribute__(self, n):
        if n == "mem_reclaim":
            raise AttributeError(n)
        return super().__getattribute__(n)


def scene_noreclaim():
    """an engine without mem_reclaim: the wait, then 503; placed once the memory is back"""
    with _app(_TextParser) as A:
        R = Run(slots=1, wait_s=0.3, eng=_NoReclaim("rank0"))
        R.kv.reclaim_s = 0.0
        R.eng.mem = 2.0
        time.sleep(0.2)
        app = A.build(_TextChat(chat(200, 54)), R.s, "fake/model", 8192)
        resp, dt = _http(app)
        _refused(resp, dt, 0.3, 2.0, "no mem_reclaim")
        check(R.kv.reclaims == 0 and not R.calls("mem_reclaim"), f"reclaims {R.kv.reclaims}")
        R.eng.mem = 100.0
        time.sleep(0.2)
        resp, dt = _http(app)
        check(isinstance(resp, dict) and resp["choices"][0]["finish_reason"] == "length",
              f"memory back: {getattr(resp, 'status_code', '')} {getattr(resp, 'body', resp)}")
        R.stop()


def scene_align():
    """server/model.py CKPT_ALIGN = 2 (GLM-5.3's prefill row pairs): every prompt cut — chunk ends, the prompt-end
    checkpoint before the last rows, planned points — at an even position; the same tokens as without it"""
    P1 = chat(1001, 41)                      # odd length: the prompt-end point is the even one below len − 1
    P2 = chat(777, 42)
    got = {}
    for A in (1, 2):
        R = Run(slots=2, chunk=256, every=256, checkpoints=16, align=A)
        c1 = R.ask(P1, 30).wait()
        c2 = R.ask(P2, 30).wait()
        nxt = P1 + c1.out + chat(301, 43, 1)  # a next turn on the same slot, then an edited one (a checkpoint below)
        c3 = R.ask(nxt, 20).wait()
        c4 = R.ask(nxt[:len(nxt) - 150] + chat(91, 44, 1), 20).wait()
        R.stop()
        got[A] = [c.out for c in (c1, c2, c3, c4)]
        if A == 2:
            fills = [a for a in R.calls("fill") if a[0] == iface.PROMPT]  # (INJECT fills: decode-kind rows)
            check(fills, "align: no prompt chunks ran")
            for kind, ids, pos, slot, ss, nxt_ in fills:
                check((pos[-1] + 1) % 2 == 0, f"align: a prompt chunk ends at odd {pos[-1] + 1} (start {pos[0]})")
            lasts = [a for n, a in R.eng.log if n in ("step", "run") and a[0] == iface.LAST]
            for a in lasts:
                check(len(a[1]) <= 2, f"align: a prompt's last step of {len(a[1])} rows (at {a[2][0]})")
            check(c3.r.reuse == "continued" and c4.r.reuse == "via checkpoint",
                  f"align: reuse {c3.r.reuse} / {c4.r.reuse}")
    for i in range(4):
        check(got[1][i] == got[2][i], f"align: request {i} tokens differ from CKPT_ALIGN 1 at {diff(got[1][i], got[2][i])}")


def scene_big():
    """server/model.py CHUNK_BIG (an engine that takes bigger prompt steps when it can): prompt chunks of up to
    CHUNK_BIG rows, cut at CKPT_ALIGN, the same tokens and reuse as server.chunk alone"""
    P1 = chat(1501, 51)
    got = {}
    for big in (0, 512):
        R = Run(slots=2, chunk=256, every=256, checkpoints=16, align=2, big=big)
        c1 = R.ask(P1, 30).wait()
        nxt = P1 + c1.out + chat(901, 52, 1)
        c2 = R.ask(nxt, 20).wait()
        R.stop()
        got[big] = [c1.out, c2.out]
        fills = [a for a in R.calls("fill") if a[0] == iface.PROMPT]
        top = max(len(a[1]) for a in fills)
        check(top == (big or 256), f"big {big}: the largest prompt chunk {top} rows")
        check(all((a[2][-1] + 1) % 2 == 0 for a in fills), f"big {big}: a prompt chunk ends at an odd position")
        check(c2.r.reuse == "continued", f"big {big}: reuse {c2.r.reuse}")
    for i in range(2):
        check(got[0][i] == got[512][i], f"big: request {i} tokens differ from CHUNK_BIG 0 at {diff(got[0][i], got[512][i])}")


def _drafts_by_slot(eng):
    """record the fake drafter's drafts per slot (its _draft wrapped) → {slot: [drafts, …]}"""
    out, f = {}, eng._draft

    def rec(s, last, n, extra=()):
        d = f(s, last, n, extra)
        out.setdefault(eng.slots.index(s), []).append(d)
        return d
    eng._draft = rec
    return out


def scene_pack():
    """server.prefill_pack: prompts arriving together share calls — fills of several sequences (each with its own next
    token) and LAST steps of several (each one's first token from its own logit row; plain decoding: one run) — and every
    request gets the tokens, drafts (an MTP-style drafter: its rows per sequence), checkpoints and reuse it gets with
    each prompt read alone; plain decoding, draft rounds, draft + copy rounds"""
    Ps = [chat(140, 61), chat(300, 62), chat(700, 63), chat(1700, 64, msgs=4), text(90, 65) * 2]
    kws = [{}, {}, {"temp": 0.8, "seed": 5}, {}, {}]
    E = Ps[3][:-200] + chat(150, 66, 1)  # the 1,700-token chat with another end: a checkpoint of its read restored
    got = {}
    for mode, kw in (("plain", {}), ("draft", {"block": 4, "mtp": True}), ("copy", {"block": 4, "copy": True})):
        for pack in (False, True):
            R = Run(slots=5, chunk=2048, checkpoints=32, pack=pack, **kw)
            dr = _drafts_by_slot(R.eng)
            R.eng.delay = 0.01  # (a step takes a while: the prompts are all there when the first is read)
            cs = [R.ask(p, 60, **k) for p, k in zip(Ps, kws)]
            for c in cs:
                c.wait()
            e = R.ask(E, 30).wait()
            R.stop()
            for i, c in enumerate(cs + [e]):
                check(c.fin == "length", f"{mode} pack {pack}: request {i} ended {c.fin}")
            check(e.r.reuse == "via checkpoint" and e.r.cached > 0, f"{mode} pack {pack}: resend {e.r.reuse} {e.r.cached}")
            got[pack] = ([c.out for c in cs + [e]], e.r.cached, dr, sorted(p for p, _ in R.s.slots[3].ck.values()))
            fills = [a for a in R.calls("fill") if a[0] == iface.PROMPT]
            lasts = [a for n, a in R.eng.log if n in ("step", "run") and a[0] == iface.LAST]
            many = [a for a in fills + lasts if len(a[3]) > 1]
            if not pack:
                check(not many, f"{mode}: a call of several prompts with prefill_pack off")
                continue
            check(any(len(a[3]) > 1 for a in fills) and any(len(a[3]) > 1 for a in lasts),
                  f"{mode}: packed fills {sum(len(a[3]) > 1 for a in fills)}, last steps {sum(len(a[3]) > 1 for a in lasts)}")
            check(all(len(a[1]) <= 2048 for a in fills), f"{mode}: a packed fill of {max(len(a[1]) for a in fills)} rows")
        a, b = got[False], got[True]
        for i in range(len(a[0])):
            check(b[0][i] == a[0][i], f"{mode}: request {i} tokens differ from reading alone at {diff(b[0][i], a[0][i])}")
        check(b[1] == a[1] and b[3] == a[3], f"{mode}: checkpoints {b[3]} / reuse {b[1]} (alone: {a[3]} / {a[1]})")
        if mode == "draft":
            check(b[2] == a[2], "draft: the drafter's drafts differ from reading alone (slot "
                  f"{next((s for s in a[2] if a[2][s] != b[2].get(s)), '?')})")


def scene_gather():
    """server.prefill_gather_ms (with prefill_pack): a burst of five requests that came in together (Scheduler.arrive
    for each, then submitted 4 ms apart as the HTTP front hands them over) — with the window the first prompt is not read
    alone: one fill and one LAST step of all five, their first drafts by one spec_draft (spec_begin without drafts);
    also while another reply decodes (its rounds run while the read waits); every request's tokens, drafts (MTP-style
    drafter) and checkpoints = without the window (the first read alone, today's calls); plain decoding and draft
    rounds. A lone request does not wait; an arrival that never comes holds a read the window at most."""
    Ps = [chat(140 + 7 * i, 80 + i) for i in range(5)]
    A = chat(200, 90)  # the reply already running (busy)
    for mode, kw in (("draft", {"block": 4, "mtp": True}), ("plain", {})):
        for busy in (False, True):
            got = {}
            for g in (0, 300):
                R = Run(slots=6, chunk=2048, checkpoints=32, pack=True, gather=g, **kw)
                dr = _drafts_by_slot(R.eng) if kw else {}
                R.eng.delay = 0.01  # (a step takes a while)
                a = R.ask(A, 150) if busy else None
                while a is not None and not a.out:
                    time.sleep(0.005)
                n0 = len(R.eng.log)
                keys = [R.s.arrive() for _ in Ps]
                check((keys[0] is None) == (g == 0), f"{mode} gather {g}: arrive → {keys[0]}")
                cs = []
                for p, k in zip(Ps, keys):
                    cs.append(R.ask(p, 40, arr=k))
                    time.sleep(0.004)
                for c in cs + ([a] if a else []):
                    c.wait()
                R.stop()
                tag, sl = f"{mode} {'busy' if busy else 'idle'} gather {g}", sorted(c.r.slot.i for c in cs)
                log = R.eng.log[n0:]
                fills = [x for n, x in log if n == "fill" and x[0] == iface.PROMPT and set(x[3]) <= set(sl)]
                lasts = [x for n, x in log if n in ("step", "run") and x[0] == iface.LAST]
                if g:
                    check(len(fills) == 1 and sorted(fills[0][3]) == sl and len(lasts) == 1 and sorted(lasts[0][3]) == sl,
                          f"{tag}: fills {[x[3] for x in fills]}, LAST steps {[x[3] for x in lasts]} (one each of {sl})")
                else:
                    check(len(fills) > 1 and (busy or len(fills[0][3]) == 1),
                          f"{tag}: fills {[x[3] for x in fills]} (without the window: the burst in several fills, idle "
                          "the first prompt alone)")
                if kw:
                    begins = [x for n, x in log if n == "spec_begin"]
                    one = [x[0] for n, x in log if n == "spec_draft"]
                    check(all(x[-1] == (not g) for x in begins) and (sorted(sl) in [sorted(s) for s in one]) == bool(g),
                          f"{tag}: spec_begin drafts {[x[-1] for x in begins]}, spec_draft {one}")
                got[g] = ([c.out for c in cs] + ([a.out] if a else []), dr,
                          [sorted(p for p, _ in R.s.slots[i].ck.values()) for i in sl])
                for i, c in enumerate(cs):
                    check(c.fin == "length", f"{tag}: request {i} ended {c.fin}")
            x, y = got[0], got[300]
            for i in range(len(x[0])):
                check(x[0][i] == y[0][i], f"{mode} busy {busy}: request {i} tokens differ at {diff(x[0][i], y[0][i])}")
            check(x[1] == y[1], f"{mode} busy {busy}: the drafts differ (slot "
                  f"{next((s for s in x[1] if x[1][s] != y[1].get(s)), '?')})")
            check(x[2] == y[2], f"{mode} busy {busy}: checkpoints {y[2]} (without the window {x[2]})")
    # a lone request reads at once; an arrival that never comes (a refused request) holds a read ≤ the window
    R = Run(slots=2, chunk=2048, pack=True, gather=300, block=4)
    k = R.s.arrive()
    c = R.ask(Ps[0], 4, arr=k).wait()
    lone = c.r.t_first - c.r.t0
    R.s.arrive()
    d = R.ask(Ps[1], 4).wait()
    late = d.r.t_first - d.r.t0
    R.stop()
    check(lone < 0.15, f"a lone request's first token after {lone:.3f} s (the window 0.3 s)")
    check(0.25 <= late < 1.0, f"a read behind an arrival that never came: first token after {late:.3f} s (window 0.3)")


def scene_inside():
    """server.checkpoint_inside: a planned checkpoint inside a fill is saved there by the engine (fill_ckpt) instead of
    ending the fill — one prompt step fewer, the same checkpoint points, tokens and drafts (MTP-style drafter); an edited
    resend restores it; a save the pool has no chunks for leaves the buffer free"""
    A = chat(1800, 71, msgs=4)  # (planned: 776 = L − 1,024; its last message's start is too close to keep)
    B = A[:-300] + chat(200, 72, 1)
    got = {}
    for inside in (False, True):
        R = Run(slots=2, chunk=4096, checkpoints=16, block=4, inside=inside, mtp=True)
        dr = _drafts_by_slot(R.eng)
        a = R.ask(A, 40).wait()
        na = sum(1 for x in R.calls("fill") if x[0] == iface.PROMPT)
        b = R.ask(B, 40).wait()
        R.stop()
        got[inside] = (a.out, b.out, b.r.cached, dr)
        check(b.r.reuse == "via checkpoint" and b.r.cached == len(A) - 1024,
              f"inside {inside}: resend {b.r.reuse} {b.r.cached} (the point {len(A) - 1024})")
        ins = R.calls("fill_ckpt")
        check(bool(ins) == inside and na == (1 if inside else 2),
              f"inside {inside}: {len(ins)} fill_ckpt, A read in {na} prompt fill(s)")
    x, y = got[False], got[True]
    check(x[0] == y[0] and x[1] == y[1], f"inside: tokens differ ({diff(x[0], y[0])}, {diff(x[1], y[1])})")
    check(x[3] == y[3], "inside: the drafts differ from cutting the fill")
    # the engine refuses the save (−1, its buffer emptied): the buffer free in the books, the prompt read on
    R = Run(slots=1, chunk=4096, checkpoints=4, inside=True)
    f = R.eng.fill_ckpt

    def refuse(*a):
        f(*a)
        R.eng._ck_free(a[-1])
        return -1
    R.eng.fill_ckpt = refuse
    c = R.ask(A, 10).wait()
    R.stop()
    held = sorted(p for p, _ in R.s.slots[0].ck.values())
    check(c.fin == "length" and held == [len(A) - 1] and len(R.s.ck_free) == 3,
          f"refused save: {c.fin}, checkpoints {held}, free buffers {len(R.s.ck_free)} of 4")


class _RingCk(FakeEngine):
    """a checkpoint that grows with its position up to rings' size (Ergo: 48 sliding rings × 1 KiB × min(q, 576) +
    5 drafter rings × 768 B × min(q, 32,896), 2 MiB chunks) — up to 2.3 × the positional KV of checkpoint_every tokens"""
    def ckpt_need(self, q):
        return -(-(48 * 1024 * min(q, 576) + 5 * 768 * min(q, 32896)) // (2 << 20))


def scene_ckroom():
    """P146 prompt-end checkpoints in a pool full of idle slots' caches and checkpoints (Ergo's sizes: 256-token
    chunks, 5,067 of them, 8 slots, checkpoints up to 74 chunks): a checkpoint makes room as a request does (chunk-end
    checkpoints first, then idle slots' caches, then other slots' prompt-end checkpoints) — a long prompt sent twice
    reuses len − 1, and so does every warm request of a cold / warm series 8K · 32K · 64K · 128K · 256K (the bench's
    order); the same tokens; chunk-end checkpoints below a newer one thinned to one a doubling"""
    old = fake_engine.CHUNK
    fake_engine.CHUNK = 256
    try:
        eng = _RingCk("rank0")
        R = Run(slots=8, ctx=1 << 20, chunk=4096, pool_gib=5067 / fake_engine.GIB_CHUNKS, checkpoints=128, every=8192,
                reserve=32768, eng=eng)
        seed, bad, short = 300, [], [0]
        room = R.kv.ckpt_room

        def counted(sched, need, *a):  # (the checkpoints that found the pool short: room had to be given back)
            short[0] += eng.kv_free() - R.kv.promised(sched) < need
            return room(sched, need, *a)
        R.kv.ckpt_room = counted
        for n in (8192, 8192, 8192, 8192, 7666, 3568, 2512, 3059, 3122, 1931, 1313, 1295, 1331, 1310, 1323):
            seed += 1  # short chats with long replies: idle slots' caches and checkpoints fill the pool
            R.ask(text(130, seed), n).wait(120)

        def pair(L, tag):
            nonlocal seed
            seed += 1
            P = text(L, seed)
            a = R.ask(P, 8).wait(120)
            b = R.ask(P, 8).wait(120)
            if b.r.reuse != "via checkpoint" or b.r.cached != L - 1 or b.out != a.out:
                bad.append(f"{tag} {L // 1024}K: {b.r.reuse} {b.r.cached:,} (want {L - 1:,}), same tokens "
                           f"{b.out == a.out}")

        for L in (8192, 32768, 65536):
            for _ in range(3):
                pair(L, "fill")
        pair(196608, "(i)")  # a long prompt twice, the pool full
        for L in (8192, 32768, 65536, 131072, 262144):  # (ii) the bench's series
            for _ in range(2):
                pair(L, "(ii)")
        R.stop()
        check(short[0], "no checkpoint found the pool short (the scene did not fill it)")
        check(not bad, f"{len(bad)} warm request(s) not from len − 1: " + "; ".join(bad[:4]))
        mids = [sorted(p for k, (p, _) in s.ck.items() if k in R.s.ck_mid) for s in R.s.slots]
        check(all(len(m) <= 7 for m in mids), f"chunk-end checkpoints not thinned: {max(mids, key=len)}")
        check(R.s.ck_saved and R.s.ck_evicted, f"counters: saved {R.s.ck_saved}, evicted {R.s.ck_evicted}")
    finally:
        fake_engine.CHUNK = old


SCENES = {"align": scene_align, "big": scene_big, "same": scene_same, "pack": scene_pack, "gather": scene_gather, "inside": scene_inside, "b1": scene_b1, "b2": scene_b2, "e2": scene_e2, "place": scene_place,
          "forced": scene_forced, "grammar": scene_grammar, "drain": scene_drain, "world3": lambda: scene_world(3),
          "world4": lambda: scene_world(4), "ckdraft": scene_ckdraft, "media": scene_media, "mfree": scene_mfree,
          "sse": scene_sse, "lp": scene_lp, "reclaim": scene_reclaim, "mem503": scene_mem503, "norecl": scene_noreclaim, "ckroom": scene_ckroom}
XFAIL = {}  # scene → the known bug it shows (one line)


def main():
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SCENES)
    bad = 0
    t00 = time.time()
    for n in want:
        LINES.clear()
        t0 = time.time()
        try:
            SCENES[n]()
            ok, why = True, ""
        except AssertionError as e:
            ok, why = False, str(e)
        dt = time.time() - t0
        if n in XFAIL:
            print(f"{'XPASS' if ok else 'XFAIL'} {n:7s} {dt:5.1f} s · {XFAIL[n]}" + (f" · {why}" if why else ""))
        else:
            print(f"{'ok   ' if ok else 'FAIL '} {n:7s} {dt:5.1f} s" + (f" · {why}" if why else ""))
            bad += not ok
        if not ok and not VERBOSE:
            for line in LINES[-8:]:
                print(f"      {line}")
    print(f"{len(want) - bad}/{len(want)} scenes passed · {time.time() - t00:.1f} s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
