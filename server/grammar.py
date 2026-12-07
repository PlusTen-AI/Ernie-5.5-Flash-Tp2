"""grammar.py — P808 tool_grammar (rank 0): tool_choice required / named decoded under the call's grammar, as vLLM does
(structured outputs with xgrammar: the tool's parameters JSON schema; required = any of the request's tools, named =
that one); tool_choice auto: each call the model opens itself, from its opening token to its end token (Guide.arm —
vLLM's token-triggered call tags: free text unconstrained, a call's frame and arguments JSON held to the grammar). The
model gives the call's frame (MODEL, *opt*: its chat's call_grammar(tools, named, one, auto) → an xgrammar
structural tag that starts at the call's first token — the first of chat.force_ids —, grammar_vocab() → (each token
id's bytes for xgrammar's raw vocabulary, the end ids)); this file compiles it (cached by xgrammar per tag) and gives
each request a Matcher that has already taken the forced call opening. The scheduler then sends the matcher's
next-token bitmask with each draw of that sequence (engine spec_mask: ⌈vocab / 32⌉ int32 words a row, bit id & 31 of
word id >> 5; a draft round: one a verify row along the drafts, Matcher.rows) and feeds it each drawn token; the
matcher's end (an end token taken) ends the constraint.
xgrammar is optional: an image without it (every engine but the ones whose Dockerfile installs it) has the feature off
(make → None and why)."""
import json
import time

try:
    import xgrammar as xgr
    WHY = ""
except Exception as e:  # noqa: BLE001  (not installed, or a dependency missing: the feature is off)
    xgr, WHY = None, f"{type(e).__name__}: {e}"


def version():
    try:
        from importlib.metadata import version as v
        return v("xgrammar")
    except Exception:  # noqa: BLE001
        return "?"


def make(chat, vocab, eng):
    """→ (Guide or None, the log line's words). vocab: the engine's (init facts) — the logit row's width."""
    if xgr is None:
        return None, f"off · xgrammar is not importable ({WHY})"
    if not (callable(getattr(chat, "call_grammar", None)) and callable(getattr(chat, "grammar_vocab", None))):
        return None, "off · the model's chat has no call grammar (call_grammar / grammar_vocab)"
    if not hasattr(eng, "spec_mask"):
        return None, "off · the engine binding has no spec_mask"
    t0 = time.time()
    g = Guide(chat, int(vocab))
    return g, f"xgrammar {version()} · vocabulary {int(vocab):,} · {time.time() - t0:.1f} s"


class Guide:
    def __init__(self, chat, vocab):
        enc, stop = chat.grammar_vocab()
        if len(enc) > vocab:
            raise ValueError(f"grammar vocabulary of {len(enc)} tokens > the engine's {vocab}")
        self.chat, self.vocab = chat, vocab
        self.info = xgr.TokenizerInfo(list(enc), vocab_type=xgr.VocabType.RAW, vocab_size=vocab,
                                      stop_token_ids=sorted(int(t) for t in stop))
        self.comp = xgr.GrammarCompiler(self.info, cache_enabled=True)

    def matcher(self, tools, named, one, force):
        """tools: the request's (normalized) tool list; named: the tool's name or None (required); one: a single call
        (named, or parallel_tool_calls false); force: the call's opening tokens the server places (taken at once).
        ValueError: the grammar does not compile (the request is refused, as vLLM refuses it)."""
        tag = self.chat.call_grammar(tools, named, one)
        try:
            cg = self.comp.compile_structural_tag(json.dumps(tag, ensure_ascii=False))
        except Exception as e:  # noqa: BLE001  (xgrammar's InvalidJSONError / InvalidStructuralTagError / RuntimeError)
            raise ValueError(f"the tool call's grammar cannot be built from the tools' parameters: {e}") from e
        m = Matcher(cg, self.vocab)
        if not m.accept(force):
            raise ValueError("the forced call opening does not fit the call's grammar (server/chat_model.py)")
        return m

    def arm(self, tools):
        """tool_choice auto (vLLM: the model's parser at its default --tool-strict-level; Ergo's is function): nothing
        constrained until the model opens a call itself (chat.call, drawn), then that call's rest up to its end token
        (chat.call_end) under chat.call_grammar(tools, None, True, auto=True); then free again, armed for the next call.
        Compiled here once (the request's prep); the scheduler takes a fresh Matcher at each opening (Arm.new)."""
        try:
            cg = self.comp.compile_structural_tag(json.dumps(self.chat.call_grammar(tools, None, True, auto=True),
                                                             ensure_ascii=False))
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"the tool call's grammar cannot be built from the tools' parameters: {e}") from e
        a = Arm(cg, self.vocab, int(self.chat.call), int(self.chat.call_end))
        a.new()  # the opening fits (else the model's hook is wrong: refused here, not mid-reply)
        return a


class Arm:
    """tool_choice auto: the compiled call grammar; trig = the call's opening token (the scheduler cuts a round there),
    new() → a Matcher that has taken it and ends at the call's end token."""

    def __init__(self, cg, vocab, trig, end):
        self.cg, self.vocab, self.trig, self.end = cg, vocab, trig, end

    def new(self):
        m = Matcher(self.cg, self.vocab, self.end)
        if not m.accept([self.trig]):
            raise ValueError("the call opening does not fit the call's grammar (server/chat_model.py)")
        return m


class Matcher:
    """One request's grammar state (the scheduler's thread only, once handed over). end: a token that ends it
    (tool_choice auto: the call's end — free text may follow); else its grammar's own end (an end token taken)."""

    def __init__(self, cg, vocab, end=None):
        self.m = xgr.GrammarMatcher(cg)
        self.buf = xgr.allocate_token_bitmask(1, vocab)  # int32 [1, ⌈vocab / 32⌉] (CPU)
        self.done, self.end = False, end

    def mask(self):
        """the next token's allowed ids: ⌈vocab / 32⌉ little-endian int32 words (bytes)"""
        self.m.fill_next_token_bitmask(self.buf, 0)
        return self.buf.numpy().tobytes()

    def rows(self, drafts):
        """a draft round's masks: row 0's (now), row j's after drafts[:j] — up to the first draft the grammar refuses
        (no masked draw can accept it: the rows after it never emit) or the grammar's end (an end token, the call's
        end: nothing constrained after it) → [bytes] a row; the matcher is left where it was (rolled back)"""
        out, n = [self.mask()], 0
        for d in drafts:
            w = out[-1][4 * (d >> 5):4 * (d >> 5) + 4]
            if len(w) < 4 or not (int.from_bytes(w, "little") >> (d & 31)) & 1 or not self.m.accept_token(int(d)):
                break
            n += 1
            if self.m.is_terminated() or (self.end is not None and int(d) == self.end):
                break
            out.append(self.mask())
        if n:
            self.m.rollback(n)
        return out

    def accept(self, toks):
        """take the drawn tokens; False: one does not fit (the caller drops the constraint)"""
        for t in toks:
            if self.done or not self.m.accept_token(int(t)):
                return False
            self.done = self.m.is_terminated() or (self.end is not None and int(t) == self.end)
        return True
