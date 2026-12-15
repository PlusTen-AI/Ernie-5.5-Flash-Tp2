"""conc_prof.py — step_prof.py --seqs: draft rounds of B sequences at once, ms per round, per phase and per stage, and
the verify step by width. Called from step_prof.py (its arguments):
  XX_TREE=<t> XX_GPU_LOCK=1 tools/tp2.sh conc python3 engine/tests/step_prof.py --seqs 1,4 [--ctx 8192] [--reps 8]
      [--variants 'base=;x=-name;d3@4,prose=fixed=3'] [--staged-variant x] [--content prose=<file.json>,code]
      [--turns 4]
max(seqs) slots, each prefilled to --ctx (a filler rotated per slot — --prompts' doc_long — + one thinking + code
request rendered by the server's own template path, server/chat.py), the first token and drafts drawn with the serving
sampling (generation_config.json, as the server's defaults); then for each B:
  [round]  the first B slots' rounds (spec_round: verify [last, drafts] of every sequence in one step, accept, commit,
           draft the next round), per --variants entry: host wall median / mean, the phases (core/spec.h SpecStats,
           cudaEvents), tokens a round a sequence, the emitted-length histogram, tok/s (all B sequences)
  [parts]  the same rounds with every stage synchronized (sync mode 2): verify parts by op, summed per stage of
           tools/floor_model.py (STAGES / PARTS) when it exists, and the drafting parts (DRAFT_PREFIXES)
then, for each B, after all rounds (the slots rewound to their histories, nothing committed):
  [width]  a verify-kind step of B sequences × n rows (n = 1 … DRAFTS + 1; R = B·n rows, all logits, the slots'
           generated tokens): wall median of --reps, and its synchronized parts as a [parts] line labelled w<n>
           (tools/floor.py --prof reads both kinds of [parts] lines: M = R / B)
  [table]  one line per (B, variant)
Content matters: a repeated prompt drafts far better than real text — the filler only sets the context, the request
decides the acceptance (thinking + code, the common decode kind). Rank 0 prints.
--content C,…   the contents, each in turn in one run (every line of a content labelled <name>/…; without it: the one
                unlabelled code content above): 'code' = the code request on doc_long; 'name=FILE' = FILE's json (a
                path relative to the tree root, or absolute): "request" (the user message; none: the code request),
                "filler" (text, or a list of paragraphs joined by blank lines; tokenized here by the server's tokenizer;
                none: doc_long), "thinking" (false: the request without thinking, as a client's enable_thinking
                false; none: CHAT_THINKING) and "sampling" ({temperature, top_k, top_p} over the serving sampling, e.g.
                {"temperature": 0} for a greedy copy of a content beside it). Each content: the slots reset and prefilled again, then its rounds and parts; the width
                steps on the first content only.
--variants      'name[@scope]=toggles;…', each on top of the defaults: toggles '+patch,-patch', 'th=a,b,…' (the stopping
                thresholds of drafts 2, 3, … — the binding's spec_rule th, the built ones restored after) and 'fixed=N' (the
                binding's spec_rule: core/spec.h SpecRule.fixed, the drafts a sequence in rounds of more than rule.solo
                sequences and in greedy ones — P684); 'solo=N' (the binding's spec_rule: SpecRule.solo, the rule in
                rounds of ≤ N sequences); 'ths=a/b/…' (a binding with spec_th_seqs: P684's threshold by round size — of
                rounds of 1, 2, … sequences, the last for larger ones; 'ths=0': none); 'dfl=auto|mtp|dflash' (an engine with a second drafter: the
                binding's dfl_force — its chooser, or every sequence on one drafter; with any dfl= variant the others
                run auto; a [pick] line follows each [round] line: sequence-rounds, rows and tokens by drafter);
                'copy=R' (the server's copy drafts beside the drafter — server/copy_draft.py's matcher with
                decode.copy_rows R and the default decode.copy_match, driven as the scheduler drives it: a round whose
                reply repeats its history verifies the copied tokens instead, engine spec_copy / spec_draft; --replies:
                a [copy] line follows the [replies] line; the rounds of B > 1 sequences: decode.copy_shared — each
                sequence's copy cut to logit rows / B − 1 tokens, the binding's spec_round_copy — and a [copy] line
                follows the [round] line); 'dth=0' / 'dth=NAME' / 'dth=t2/t3/…' (--replies, a binding
                with dfl_th — a block drafter's own stopping thresholds: all 0 = every draft verified through the
                rule's pieces, or core/spec.h's formula on the acceptance rates variant NAME measured earlier in this
                run — th_j = θ / r_j, r_j = a_j / a_{j−1} from NAME's emitted-length histogram (all contents), θ the
                model's constant (server/model.py DTH_THETA); a variant without dth runs the built thresholds; the
                rates are counts, the same on every rank); a binding with
                spec_qp: a [calib] line a variant and content — the drafts reached by their q probability and the
                share accepted;
                scope 'B,…,content,…' (numbers: B values, names: contents) — the
                variant runs only there (e.g. 'base=;d3@4,prose=fixed=3': d3 only in prose's B 4 rounds).
--reps-at B=N,… the timed rounds of those B values (others: --reps), e.g. '1=96' — one sequence's rounds vary more
                (default: none)
--turns K       a B's variants measured in turns of K rounds each, round robin until each has --reps (every turn after
                one uncounted round: the drafts in hand were made under the variant before), so the variants read the
                same stretch of the generation; 0 (default): one variant after the other.
--replies N     (default 0: off; --seqs with 1) instead of all the above, every variant on fresh replies, one sequence
                at a time in slot 0 — a short chat request as a client sends it: for each variant, each content in
                turn, each of the content's requests: the slot reset, the prompt prefilled (the filler up to --ctx,
                then the request — --ctx 0: the request alone), the first token drawn (seed 1 + the request's index)
                and draft rounds until N tokens (the last round capped, as the server's max_tokens) or an end token
                (generation_config eos); one uncounted reply first (the variant's graphs). A content FILE may name
                "requests" (a list — each a user text or a list of chat messages; none: its one request), "warm" (the
                uncounted reply's request; none: the first request), "effort" (a named reasoning effort as the server
                maps it; none: the template's default) and "sampling" ({temperature, top_k, top_p} over the serving
                sampling). Lines: [reply] per reply (tok/s = its tokens after the first over the time after the first
                — a streaming client's decode rate; a hash of its token ids: greedy replies of two variants that
                only change the drafts must show the same one), [replies] per variant and content (tok/s mean, lowest – highest
                of its replies; rows, wall and phases, tokens a round over all of them), [pick] with a second drafter.
                No staged parts, width steps or tables.
MODEL: server/model.py DRAFT_PREFIXES (the drafter's stage names), CHAT_THINKING (the request's thinking switch), the
verify-kind step (the binding's verify(ids, pos, slot, seq_start) when it has one, else step(VERIFY, …): a step the
engine schedules as a verify — P530), spec_rule (fixed=N / solo=N variants only), spec_th_seqs (ths= only). Engine calls: iface 1 (docs/iface.md)."""
import collections
import hashlib
import importlib.util
import json
import os
import statistics
import time

import types

import ext
import iface  # (server/iface.py)
import model as M  # (server/model.py: step_prof.py puts server/ on the path)
import torch  # noqa: F401  (the extension needs torch loaded)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CODE = ("Write a Python function `monthly_report(path)` that reads a CSV file of bank transactions (columns: date in "
        "YYYY-MM-DD, account, amount) and returns, for every account, the total per month and the largest single "
        "transaction. Use type hints, skip and count malformed rows instead of failing, and add two short pytest "
        "tests.")
# MODEL: server/model.py DRAFT_PREFIXES — the stage names (chk points) of the drafter's forward start with one of these
DRAFT_PREFIXES = tuple(getattr(M, "DRAFT_PREFIXES", ("draft.",)))
# MODEL: server/model.py CHAT_THINKING — the request's thinking decision (the template's top level when on)
CHAT_THINKING = getattr(M, "CHAT_THINKING", True)


def floor_block():
    """tools/floor_model.py (STAGES / PARTS: step_prof's part names → stages), or None"""
    p = os.path.join(ROOT, "tools", "floor_model.py")
    if not os.path.exists(p):
        return None
    spec = importlib.util.spec_from_file_location("floor_model", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def request(model_dir, text=None, ch=None, thinking=None):
    """a thinking request (default: the code one) as the server renders it (server/chat.py), and the serving sampling
    (thinking False: without thinking)"""
    if ch is None:
        from chat import Chat
        ch = Chat(model_dir)
    th = CHAT_THINKING if thinking is None else bool(thinking) and CHAT_THINKING
    ids = ch.encode_chat(ch.render([{"role": "user", "content": text or CODE}], thinking=th))
    return ids, ch.defaults


def contents(spec, model_dir, doc_long):
    """--content → [(name, request ids, filler ids)] and the serving sampling; '' → one unlabelled content: the code
    request on doc_long (the default)"""
    from chat import Chat
    ch = Chat(model_dir)
    if not spec:
        return [("", request(model_dir, ch=ch)[0], doc_long)], ch.defaults
    out = []
    for it in [x.strip() for x in spec.split(",") if x.strip()]:
        name, _, path = it.partition("=")
        name = name.strip()
        if not name or any(c in name for c in "/@ ") or name.isdigit() or name in [x[0] for x in out]:
            raise SystemExit(f"--content {it}: a name of its own (no '/', '@', space; not a number), then =FILE")
        if not path:
            if name != "code":
                raise SystemExit(f"--content {it}: 'code' (the built-in request on doc_long) or {name}=FILE")
            out.append((name, request(model_dir, ch=ch)[0], doc_long))
            continue
        with open(path if os.path.isabs(path) else os.path.join(ROOT, path)) as f:
            j = json.load(f)
        fl = j.get("filler")
        if isinstance(fl, list):
            fl = "\n\n".join(fl)
        out.append((name, request(model_dir, j.get("request"), ch, j.get("thinking"))[0],
                    ch.encode(fl) if fl else doc_long))
        if j.get("sampling"):  # (rounds: this content's sampling over the serving one — e.g. T 0 beside it)
            SAMPLING[name] = j["sampling"]
    return out, ch.defaults


SAMPLING = {}  # contents(): a content FILE's "sampling" ({temperature, top_k, top_p}) by content name


def reply_sets(spec, model_dir, cont, dflt):
    """--replies: the contents of contents() with their requests → ([(name, [request ids, …], the uncounted reply's
    request ids, filler ids, (T, top_k, top_p), effort or None)], the end tokens). A content FILE's "requests" (each a
    user text or a list of chat messages; none: its one request), "warm", "effort" (server/chat.py EFFORT_LEVEL → the
    template's level; none: the template's default) and "sampling" (over dflt, the serving sampling)."""
    import chat
    ch = chat.Chat(model_dir)
    files = {}
    for it in [x.strip() for x in spec.split(",") if x.strip()]:
        name, _, path = it.partition("=")
        if path:
            with open(path if os.path.isabs(path) else os.path.join(ROOT, path)) as f:
                files[name.strip()] = json.load(f)
    out = []
    for name, _ids, fill in cont:
        j = files.get(name, {})
        eff = j.get("effort")
        if eff is not None and eff not in chat.EFFORT_LEVEL:
            raise SystemExit(f"--content {name}: effort {eff!r} (one of {', '.join(chat.EFFORT_LEVEL)})")
        kw = {} if eff is None else {"level": chat.EFFORT_LEVEL[eff]}

        def enc(x, kw=kw):
            msgs = [{"role": "user", "content": x}] if isinstance(x, str) else x
            return ch.encode_chat(ch.render(msgs, thinking=CHAT_THINKING, **kw))
        reqs = [enc(x) for x in (j.get("requests") or [j.get("request") or CODE])]
        s = dict(dflt, **(j.get("sampling") or {}))
        tk = int(s.get("top_k", -1) or 0)
        out.append((name, reqs, enc(j["warm"]) if j.get("warm") else reqs[0], fill,
                    (float(s.get("temperature", 1.0)), max(tk, 0), float(s.get("top_p", 1.0))), eff))
    return out, set(ch.eos)


def toggles(spec):
    """'+a,-b' → [(a, True), (b, False)]"""
    out = []
    for t in spec.split(","):
        t = t.strip()
        if t:
            out.append((t.lstrip("+-"), not t.startswith("-")))
    return out


DFL = {"auto": -1, "mtp": 0, "dflash": 1}  # 'dfl=': the binding's dfl_force (a second drafter's chooser / one drafter)
COPY_MATCH = 8  # 'copy=R': decode.copy_match's default (serve.toml)


def variants_of(spec):
    """--variants 'name[@scope]=toggles;…' → [(name, scope set or None, patch toggles, fixed drafts or None, thresholds
    or None, dfl_force value or None, copy rows or None, dth or None, solo or None, thresholds by round size or None)]
    — 'th=a,b,…' takes the numbers after it (drafts 2, 3, …); 'dfl=auto|mtp|dflash'; 'copy=R'; 'solo=N'; 'ths=a/b/…'"""
    out = []
    for v in spec.split(";"):
        if v.strip():
            head, _, body = v.partition("=")
            name, _, sc = head.strip().partition("@")
            ts, th, in_th = [], None, False
            for t in (x.strip() for x in body.split(",")):
                if t.startswith("th="):
                    th, in_th, t = [], True, t[len("th="):]
                if in_th:
                    try:
                        th.append(float(t))
                        continue
                    except ValueError:
                        in_th = False
                ts.append(t)
            fx = [int(t[len("fixed="):]) for t in ts if t.startswith("fixed=")]
            df = [t[len("dfl="):] for t in ts if t.startswith("dfl=")]
            if df and df[-1] not in DFL:
                raise SystemExit(f"--variants {name.strip()}: dfl={df[-1]} (auto | mtp | dflash)")
            cr = [int(t[len("copy="):]) for t in ts if t.startswith("copy=")]
            dt = [t[len("dth="):] for t in ts if t.startswith("dth=")]
            so = [int(t[len("solo="):]) for t in ts if t.startswith("solo=")]
            tz = [[float(x) for x in t[len("ths="):].split("/")] for t in ts if t.startswith("ths=")]
            out.append((name.strip(), {x.strip() for x in sc.split(",") if x.strip()} or None,
                        toggles(",".join(t for t in ts if not t.startswith(("fixed=", "dfl=", "copy=", "dth=", "solo=",
                                                                             "ths=")))),
                        fx[-1] if fx else None, th, DFL[df[-1]] if df else None, cr[-1] if cr else None,
                        dt[-1] if dt else None, so[-1] if so else None, tz[-1] if tz else None))
    return out


def runs_at(var, B, lab):
    """a variant's scope: the B values (numbers) and the contents (names) it runs at (none named: all)"""
    sc = var[1]
    if not sc:
        return True
    bs = {x for x in sc if x.isdigit()}
    cs = sc - bs
    return (not bs or str(B) in bs) and (not cs or lab in cs)


def main(a, say):
    if not M.DRAFTS:
        raise SystemExit("--seqs needs the drafter (server/model.py DRAFTS > 0)")
    mb = floor_block()
    seqs = [int(x) for x in a.seqs.split(",")]
    S = max(seqs)
    NR = 1 + M.DRAFTS  # rows a sequence verifies a round at most
    CH = a.chunk
    LR = max(NR * S, 64)  # server/main.py: max(slots × (drafts + 1), …)
    E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, a.ctx + CH, CH, LR))
    m0 = E.mem_free()
    ext.after_init(E, M)  # MODEL: server/model.py INIT_CALLS, then draft_init(DRAFTER, draft_args)
    m1 = E.mem_free()
    say(f"[mem] {S} slots, ctx {a.ctx + CH}, logit_rows {LR} · MemFree GiB rank0/rank1 after load "
        f"{m0[0]:.1f}/{m0[1]:.1f} · after the init calls and draft_init {m1[0]:.1f}/{m1[1]:.1f}")
    d, = ext.prompts(a.prompts, ("doc_long",))
    cont, dflt = contents(a.content, a.model, d)  # [(name, request ids, filler ids)]
    T = float(dflt.get("temperature", 1.0))
    tk = int(dflt.get("top_k", -1) or 0)
    tk = tk if tk > 0 else 0
    tp = float(dflt.get("top_p", 1.0))
    T0, tk0, tp0 = T, tk, tp
    variants = variants_of(a.variants)
    names_c = {x[0] for x in cont}
    for var in variants:
        bad = sorted(x for x in (var[1] or ()) if not x.isdigit() and x not in names_c)
        if bad:
            raise SystemExit(f"--variants {var[0]}: scope {','.join(bad)} names no --content")
        if var[3] is not None and not 1 <= var[3] <= M.DRAFTS:
            raise SystemExit(f"--variants {var[0]}: fixed={var[3]} (1 … {M.DRAFTS}: server/model.py DRAFTS)")
    if a.staged_variant and a.staged_variant not in [v[0] for v in variants]:
        raise SystemExit(f"--staged-variant {a.staged_variant}: not a --variants name")
    if any(v[3] is not None or v[4] is not None or v[8] is not None for v in variants) and not hasattr(E, "spec_rule"):
        raise SystemExit("--variants fixed=N / th=… / solo=N: this engine's binding has no spec_rule (core/spec.h "
                         "SpecRule)")
    if any(v[9] is not None for v in variants) and not hasattr(E, "spec_th_seqs"):
        raise SystemExit("--variants ths=…: this engine's binding has no spec_th_seqs (P684 by round size)")
    # the rule's solo / thresholds by round size as built (only read when a variant sets them), restored before every
    # variant without them
    solo0 = int(E.spec_rule([], 0, 0)[1]) if any(v[8] is not None for v in variants) else None
    ths0 = list(E.spec_th_seqs([])) if any(v[9] is not None for v in variants) else None
    # the thresholds as built (drafts 2 …; only read when a variant sets them), restored before every variant
    th0 = list(E.spec_rule([], 0, 0)[2:]) if any(v[4] is not None for v in variants) else None
    # the drafts rule's fixed count as built (only read when a variant sets it: spec_rule → [fixed, solo, th …])
    fixed0 = int(E.spec_rule([], 0, 0)[0]) if any(v[3] is not None for v in variants) else None
    # dfl=: only when a variant names it (the binding's dfl_force; a variant without it runs the chooser, auto)
    dfl_on = any(v[5] is not None for v in variants)
    if dfl_on and not hasattr(E, "dfl_force"):
        raise SystemExit("--variants dfl=…: this engine's binding has no dfl_force (no second drafter)")
    if any(v[6] for v in variants) and not getattr(a, "replies", 0) and max(seqs) > 1 and \
            not hasattr(E, "spec_round_copy"):
        raise SystemExit("--variants copy=R in rounds of B > 1: the binding's spec_round_copy (decode.copy_shared)")
    # dth=: a block drafter's thresholds (the binding's dfl_th; the built ones kept for the variants without it)
    dth_on = any(v[7] is not None for v in variants)
    if dth_on and not (hasattr(E, "dfl_th") and getattr(a, "replies", 0)):
        raise SystemExit("--variants dth=…: the fresh replies' (--replies), with a binding that has dfl_th")
    dth0 = list(E.dfl_th([])) if dth_on else None
    dth_hist = {}  # variant → its emitted-length histogram over every content (draft rounds)

    def dth_of(spec):
        """'0' → all 0; a variant's name → the formula on its histogram (the docstring)"""
        if spec == "0":
            return [0.0] * len(dth0)
        if "/" in spec:  # the thresholds themselves, t2/t3/… (the last one repeated)
            t = [float(x) for x in spec.split("/")]
            return (t + [t[-1]] * len(dth0))[:len(dth0)]
        h = dth_hist.get(spec)
        if not h or sum(h[1:]) < 1:
            raise SystemExit(f"--variants dth={spec}: variant {spec} has not run before this one")
        th0 = getattr(M, "DTH_THETA", 0.38)
        R = float(sum(h[1:]))
        acc = [sum(h[j + 1:]) / R for j in range(1, len(h) - 1)]  # a_1 …: rounds that emitted ≥ j + 1 tokens
        nb = next((j for j, x in enumerate(acc) if x <= 0), len(acc))  # the drafts it verified (its block)
        r = [acc[j] / acc[j - 1] for j in range(1, nb)]  # r_2 … r_nb
        th = [min(0.99, round(th0 / max(x, 1e-3), 2)) for x in r]
        return (th + [th[-1]] * len(dth0))[:len(dth0)]

    BASE = ("", None, [], None, None, None, None, None, None, None)
    cpz = {"rq": {}, "cp": {}}  # copy=R in rounds: per slot its history / last token (a request as the matcher sees it)

    def prefill(lab, code, d):
        t0 = time.perf_counter()
        T, tk, tp = T0, tk0, tp0  # the serving sampling, or the content FILE's "sampling" over it
        if lab in SAMPLING:
            s = dict(dflt, **SAMPLING[lab])
            T, tk, tp = float(s.get("temperature", 1.0)), max(int(s.get("top_k", -1) or 0), 0), float(s.get("top_p", 1.0))
        for b in range(S):  # each slot its own filler (rotated) + the thinking request
            r = (997 * b) % len(d)
            fill = (d[r:] + d[:r]) * (a.ctx // len(d) + 2)
            ids = fill[:max(0, a.ctx - len(code))] + code
            n_all = len(ids)
            E.reset(b)
            for c0 in range(0, n_all, CH):
                n = min(CH, n_all - c0)
                if c0 + n < n_all:  # (as the server's prompt chunks: the token after it goes along)
                    E.fill(iface.PROMPT, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], [ids[c0 + n]])
                else:
                    E.step(iface.LAST, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], False, [])
            t0b = E.spec_begin(b, T, 1000 + b, 0, tk, tp, 0.0, 1.0, 0.0, 0.0, True)
            cpz["rq"][b] = types.SimpleNamespace(slot=types.SimpleNamespace(i=b, hist=list(ids)), last=t0b, cp=None,
                                                 nodraft=False)
        cpz["cp"] = {}  # copy=R: a matcher per R (its index per slot), made at the first round that needs it
        fx["drafted"] = fx["now"]
        E.sync()
        m3 = E.mem_free()
        say(f"[mem] after {S} × {a.ctx}-token prefills ({time.perf_counter() - t0:.0f} s; request {len(code)} tokens) "
            f"{m3[0]:.1f}/{m3[1]:.1f} GiB · sampling T {T} top_k {tk} top_p {tp}" +
            (f" · content {lab} (filler {len(d)} tokens)" if lab else ""))

    defaults = {}
    for var in variants:
        for p, _on in var[2]:
            defaults.setdefault(p, E.patch_on(p))
    fx = {"now": fixed0, "drafted": fixed0}  # the fixed count in effect / the one the drafts in hand were made under

    def apply(var):
        for p, w in defaults.items():
            E.patch(p, w)
        for p, w in var[2]:
            E.patch(p, w)
        want = var[3] if var[3] is not None else fixed0
        if want != fx["now"]:
            E.spec_rule([], want, 0)
            fx["now"] = want
        if th0 is not None:  # (th=: the built thresholds, then the variant's)
            E.spec_rule(th0, 0, 0)
            if var[4]:
                E.spec_rule(var[4], 0, 0)
        if solo0 is not None:  # (solo=: the variant's, the built one without it)
            E.spec_rule([], 0, var[8] if var[8] is not None else solo0)
        if ths0 is not None:  # (ths=: the variant's, the built ones without it; [0] clears)
            E.spec_th_seqs(var[9] if var[9] is not None else (ths0 or [0.0]))
        if dfl_on:  # (dfl=: the variant's drafter mode, auto without one)
            E.dfl_force(var[5] if var[5] is not None else -1)
        if dth_on:  # (dth=: the variant's thresholds, the built ones without it)
            E.dfl_th(dth_of(var[7]) if var[7] is not None else dth0)

    if getattr(a, "replies", 0):  # --replies N: fresh replies, one sequence at a time (the docstring)
        N = a.replies
        if 1 not in seqs:
            raise SystemExit("--replies: one sequence at a time (--seqs with 1)")
        sets, eos = reply_sets(a.content, a.model, cont, dflt)
        for name, reqs, warm, _fill, _smp, _eff in sets:
            if max(a.ctx, max(len(x) for x in reqs + [warm])) + N + NR > a.ctx + CH:
                raise SystemExit(f"--replies {N}: content {name or 'code'}'s prompt + reply + a round's rows are over "
                                 f"the slot's {a.ctx + CH} positions (--ctx + --chunk)")

        def reply(ids, fill, smp, seed, cpr=None):
            """a fresh reply in slot 0 → (its tokens, s after the first token, emitted tokens by draft round, the
            rounds' stats, prompt tokens, the copy rounds' (verified, emitted) — cpr: copy drafts with that many rows
            at most, as server/scheduler.py's _spec_round / _copy_round drive them)"""
            ctx = (fill * (a.ctx // max(1, len(fill)) + 2))[:max(0, a.ctx - len(ids))] + ids
            E.reset(0)
            for c0 in range(0, len(ctx), CH):
                k = min(CH, len(ctx) - c0)
                if c0 + k < len(ctx):  # (as the server's prompt chunks: the token after it goes along)
                    E.fill(iface.PROMPT, ctx[c0:c0 + k], list(range(c0, c0 + k)), [0], [0, k], [ctx[c0 + k]])
                else:
                    E.step(iface.LAST, ctx[c0:c0 + k], list(range(c0, c0 + k)), [0], [0, k], False, [])
            out = [E.spec_begin(0, smp[0], seed, 0, smp[1], smp[2], 0.0, 1.0, 0.0, 0.0, True)]
            E.spec_stats(True)
            ns, cps = [], []
            qcal = calib is not None and hasattr(E, "spec_qp")
            rlog = []  # --reply-dump: a round = [kind (c copy / d draft), tokens before it, drafts in hand, drafts
            #            verified, tokens emitted, the engine's sequence-rounds by drafter after it (a second drafter),
            #            the largest logit of each verify row whose input was kept (hex floats)]

            def note(kind, n0, dh, toks):
                if dump is not None:
                    s9 = E.spec_stats(False)
                    # the verify rows' largest logit (rows whose input was kept: the reply's positions n0 … — the
                    # same bits in every variant of a batch-invariant engine)
                    lg = E.spec_logits()[:len(toks)]
                    rlog.append([kind, n0, dh, list(E.spec_verified())[0], len(toks),
                                 [s9.get("pick_rounds_mtp", 0), s9.get("pick_rounds_dflash", 0)],
                                 [float(x).hex() for x in lg.max(dim=1).values.tolist()]])
            cp = rq = None
            nodraft = False
            if cpr:  # the server's matcher on this slot's history (the prompt indexed as after its chunks)
                from copy_draft import MIN_COPY, Copier
                cp = Copier(cpr, COPY_MATCH)
                rq = types.SimpleNamespace(slot=types.SimpleNamespace(i=0, hist=list(ctx)), last=out[0], cp=None)
                cp.sync(rq.slot)
            t0 = time.perf_counter()
            while len(out) < N and out[-1] not in eos:
                cap = N - len(out)
                toks = None
                if cp:
                    rq.last = out[-1]
                    m = cp.propose(rq)  # (source, width + 1 tokens)
                    kc = 0
                    if m:
                        src, prop = m
                        # (the scheduler's cap: to the first copied token that would end the reply)
                        c2 = next((i + 1 for i, x in enumerate(prop[:cap - 1]) if x in eos), cap)
                        kc = min(len(prop) - 1, c2 - 1)
                    if not m or kc < MIN_COPY:
                        if m:
                            cp.stop(rq)
                        if nodraft:  # a copy that went on made no drafts: from its verify row now
                            nodraft = False
                            E.spec_draft([0])
                    else:
                        follow = prop[kc] if kc + 1 < c2 else -1
                        toks = E.spec_copy(0, prop[:kc], c2, follow, True)
                        note("c", len(out), kc, toks)
                        nodraft = follow >= 0 and len(toks) == kc + 1 and toks[-1] == follow
                        rq.slot.hist.append(rq.last)
                        rq.slot.hist += toks[:-1]
                        cp.after(rq, src, kc, toks, nodraft)
                        cps.append((kc, len(toks)))
                if toks is None:
                    qps = list(E.spec_qp(0)) if qcal else []
                    dh = len(E.spec_drafts(0)) if dump is not None else 0
                    toks = E.spec_round([0], True, [cap])[0]
                    note("d", len(out), dh, toks)
                    ns.append(len(toks))
                    if len(toks) < cap:  # (a round the cap cut says nothing about its last drafts)
                        for j, qv in enumerate(qps[:len(toks)]):  # draft j + 1 was reached: drafts ≤ j accepted
                            b = calib[min(9, int(qv * 10))]
                            b[0] += 1
                            b[1] += len(toks) - 1 > j
                    if cp:
                        rq.slot.hist.append(out[-1])
                        rq.slot.hist += toks[:-1]
                k = next((i + 1 for i, x in enumerate(toks) if x in eos), len(toks))
                out += toks[:k]
            dt = time.perf_counter() - t0
            if dump is not None:
                dump.append({"tokens": out, "rounds": rlog})
            return out, dt, ns, E.spec_stats(True), len(ctx), cps

        for var in variants:
            for name, reqs, warm, fill, smp, eff in sets:
                if not runs_at(var, 1, name):
                    continue
                apply(var)
                lab = f"{name}/{var[0]}" if name else var[0]
                if var[7] is not None and var[7] != "0" and "/" not in var[7]:
                    say(f"[dth] {lab}: thresholds of drafts 2 … from variant {var[7]}'s rates: " +
                        " ".join(f"{x:.2f}" for x in dth_of(var[7])))
                calib = dump = None
                reply(warm, fill, smp, 1, var[6])  # uncounted (the variant's graphs captured)
                dump = [] if getattr(a, "reply_dump", "") and a.rank == 0 else None
                calib = [[0, 0] for _ in range(10)]  # by the draft's q probability (tenths): reached, accepted
                st, hist, rates, secs, lens, cps = {}, [0] * (NR + 1), [], 0.0, [], []
                for i, ids in enumerate(reqs):
                    out, dt, ns, s1, n_p, c1 = reply(ids, fill, smp, 1 + i, var[6])
                    cps += c1
                    if dump:
                        os.makedirs(a.reply_dump, exist_ok=True)
                        with open(os.path.join(a.reply_dump, f"{name}_{var[0]}_{i}.json"), "w") as f:
                            json.dump(dump.pop(), f)
                    for key, x in s1.items():
                        st[key] = st.get(key, 0.0) + x
                    for k in ns:
                        hist[min(k, NR)] += 1
                    rates.append((len(out) - 1) / dt if dt > 0 else 0.0)
                    secs += dt
                    lens.append(n_p)
                    say(f"[reply] B 1 {lab} #{i}: prompt {n_p} tokens · {len(out)} tokens "
                        f"({'end token' if out[-1] in eos else 'length'}) · {len(ns) + len(c1)} rounds · {dt:.2f} s after the "
                        f"first token · {rates[-1]:.1f} tok/s · tokens sha256 "
                        f"{hashlib.sha256(','.join(map(str, out)).encode()).hexdigest()[:16]}")
                R = max(1.0, st.get("rounds", 0.0))
                say(f"[replies] B 1 {lab}: {len(reqs)} replies of ≤ {N} tokens · prompt {min(lens)}–{max(lens)} tokens "
                    f"(--ctx {a.ctx}) · T {smp[0]} top_k {smp[1]} top_p {smp[2]} · effort {eff or 'the template default'}"
                    f" · tok/s mean {statistics.mean(rates):.1f} (lowest {min(rates):.1f} – highest {max(rates):.1f}) · "
                    f"rows/round {st['rows'] / R:.1f} · round wall mean {secs * 1e3 / R:.2f} ms (verify "
                    f"{st['ms_verify'] / R:.2f} · accept {st['ms_accept'] / R:.2f} · commit {st['ms_commit'] / R:.2f} · "
                    f"draft {st['ms_draft'] / R:.2f}) · tokens/round {st['emitted'] / max(1.0, st['seqs']):.2f} (drafts "
                    f"accepted {st['accepted'] / max(1.0, st['verified']):.3f}; emitted 1…{NR}: "
                    f"{'/'.join(str(x) for x in hist[1:])})")
                if "pick_rounds_mtp" in st:  # a second drafter (the binding's keys): the sequence-rounds by drafter
                    pm, pd = st["pick_rounds_mtp"], st["pick_rounds_dflash"]
                    say(f"[pick] B 1 {lab}: sequence-rounds MTP {pm:.0f} (rows {st['pick_rows_mtp'] / max(1, pm):.2f}"
                        f" · tokens {st['pick_tokens_mtp'] / max(1, pm):.2f} a round) · DFlash2 {pd:.0f} (rows "
                        f"{st['pick_rows_dflash'] / max(1, pd):.2f} · tokens {st['pick_tokens_dflash'] / max(1, pd):.2f} a "
                        f"round) · probes {st['pick_probes']:.0f} · takeovers {st['pick_takeovers']:.0f}")
                dh = dth_hist.setdefault(var[0], [0] * (NR + 1))
                for e in range(NR + 1):
                    dh[e] += hist[e]
                if any(b[0] for b in calib):
                    say(f"[calib] B 1 {lab}: drafts reached by their q probability (0.0–0.1 … 0.9–1.0): reached "
                        f"{'/'.join(str(b[0]) for b in calib)} · accepted "
                        f"{'/'.join(f'{b[1] / b[0]:.2f}' if b[0] else '—' for b in calib)}")
                if var[6]:  # copy=R: the copy rounds among the rounds above (the histogram counts draft rounds only)
                    nc, R = len(cps), max(1.0, st.get("rounds", 0.0))
                    say(f"[copy] B 1 {lab}: copy rounds {nc} of {R:.0f} rounds (≤ {var[6]} rows, match {COPY_MATCH})"
                        + (f" · rows {sum(k + 1 for k, _ in cps) / nc:.2f} · tokens {sum(e for _, e in cps) / nc:.2f} a "
                           f"copy round · taken whole {sum(e == k + 1 for k, e in cps)} · draft rounds "
                           f"{R - nc:.0f}: tokens {(st['emitted'] - sum(e for _, e in cps)) / max(1.0, R - nc):.2f} a "
                           f"round" if nc else ""))
        E.close()
        return

    gen_toks = collections.defaultdict(list)  # slot → its emitted tokens (the width steps' tokens)

    def copies(sl, cpr):
        """copy=R: each sequence's copy as the scheduler offers it (B = 1: _copy_round; B > 1: decode.copy_shared's
        _copy_shared, cut to logit rows / B − 1) → (the matcher, [(source, tokens, follow) or None])"""
        from copy_draft import MIN_COPY, Copier
        cp = cpz["cp"].get(cpr)
        if cp is None:
            cp = cpz["cp"][cpr] = Copier(cpr, COPY_MATCH)
        w = cp.wmax if len(sl) == 1 else min(cp.wmax, LR // len(sl) - 1)
        out = []
        for b in sl:
            rq = cpz["rq"][b]
            st = getattr(rq, "cps", {}).get(cpr)  # (each R its own state on the request)
            rq.cp = st
            m = cp.propose(rq) if w >= MIN_COPY else None
            if not hasattr(rq, "cps"):
                rq.cps = {}
            rq.cps[cpr] = rq.cp
            k = min(len(m[1]) - 1, w) if m else 0
            if not m or k < MIN_COPY:
                if m:
                    cp.stop(rq)
                out.append(None)
                continue
            out.append((m[0], m[1][:k], m[1][k]))
        return cp, out

    def rounds(sl, n, hist=None, cpr=None, cst=None):
        ws = []
        for _ in range(n):
            t = time.perf_counter()  # (the matcher's host time counts, as in the server's round)
            cp, cx = copies(sl, cpr) if cpr else (None, None)
            if cx is not None and not any(cx):
                cx = None
            if cpr:  # a solo copy that went on made no drafts: from its verify row now, unless it copies on
                nd = [b for j, b in enumerate(sl) if cpz["rq"][b].nodraft and not (cx and cx[j])]
                for b in nd:
                    cpz["rq"][b].nodraft = False
                if nd:
                    E.spec_draft(nd)
            if cx and len(sl) == 1:
                src, cop, follow = cx[0]
                out = [E.spec_copy(sl[0], cop, 0, follow, True)]
            elif cx:
                for b, x in zip(sl, cx):
                    cpz["rq"][b].nodraft = False
                out = E.spec_round_copy(sl, True, [], [x[1] if x else [] for x in cx])
            else:
                out = E.spec_round(sl, True, [])
            ws.append((time.perf_counter() - t) * 1e3)
            for j, (b, toks) in enumerate(zip(sl, out)):
                gen_toks[b].extend(toks)
                rq = cpz["rq"][b]
                rq.slot.hist.append(rq.last)
                rq.slot.hist += toks[:-1]
                rq.last = toks[-1]
                if cx and cx[j]:  # a copy: the matcher's books (as the scheduler's)
                    src, cop, follow = cx[j]
                    go = len(toks) == len(cop) + 1 and toks[-1] == follow
                    rq.cp = rq.cps[cpr]
                    cp.after(rq, src, len(cop), toks, go)
                    rq.nodraft = go and len(sl) == 1
                    if cst is not None:
                        cst[0] += 1
                        cst[1] += len(cop) + 1
                        cst[2] += len(toks)
                        cst[3] += len(toks) == len(cop) + 1
                elif hist is not None:
                    hist[min(len(toks), NR)] += 1
            fx["drafted"] = fx["now"]
        if cpr:  # (the drafts in hand for the next variant: a copy that went on made none)
            nd = [b for b in sl if cpz["rq"][b].nodraft]
            for b in nd:
                cpz["rq"][b].nodraft = False
            if nd:
                E.spec_draft(nd)
        return ws

    reps_at = {int(k): int(v) for k, v in (x.split("=") for x in getattr(a, "reps_at", "").split(",") if x.strip())}

    def reps(B):  # the timed rounds of B sequences (--reps-at, else --reps)
        return reps_at.get(B, a.reps)

    def measure(sl, vs):
        """the rounds of the slots sl under each variant of vs → [(name, walls, histogram, stats)]"""
        if a.turns <= 0 or len(vs) < 2:  # one after the other
            out = []
            for var in vs:
                apply(var)
                rounds(sl, 6, cpr=var[6])  # warm (graphs captured)
                E.spec_stats(True)
                hist, cst = [0] * (NR + 1), [0, 0, 0, 0]
                ws = rounds(sl, reps(len(sl)), hist, var[6], cst)
                out.append((var[0], ws, hist, E.spec_stats(True), cst))
            return out
        acc = [(var, [], [0] * (NR + 1), {}, [reps(len(sl))], [0, 0, 0, 0]) for var in vs]
        for var in vs:  # warm each (its graphs captured)
            apply(var)
            rounds(sl, 6, cpr=var[6])
        while any(x[4][0] for x in acc):
            for var, ws, hist, st, left, cst in acc:
                k = min(a.turns, left[0])
                if k:
                    apply(var)
                    rounds(sl, 1, cpr=var[6])  # (its drafts were made under the variant before: not counted)
                    E.spec_stats(True)
                    ws += rounds(sl, k, hist, var[6], cst)
                    for key, x in E.spec_stats(True).items():
                        st[key] = st.get(key, 0.0) + x
                    left[0] -= k
        return [(var[0], ws, hist, st, cst) for var, ws, hist, st, _, cst in acc]

    def split(pr, n):
        """prof rows → (verify parts, drafting parts) by name, ms per call"""
        v, dr = collections.OrderedDict(), collections.OrderedDict()
        for what, line, ms, cnt in sorted(pr, key=lambda x: x[1]):
            g = dr if what.startswith(DRAFT_PREFIXES) else v
            g[what] = g.get(what, 0.0) + ms / n
        return v, dr

    def parts_line(B, lbl, rows, v):
        if mb is not None:
            g = collections.OrderedDict((k, 0.0) for k in mb.STAGES)
            g["other"] = 0.0
            for k, ms in v.items():
                g[mb.PARTS.get(k, "other")] += ms
            grp = " · ".join(f"{k} {x:.2f}" for k, x in g.items() if x or k != "other")
        else:
            grp = "no tools/floor_model.py"
        return (f"[parts] B {B} {lbl} verify (synchronized, {rows:.1f} rows, sum {sum(v.values()):.2f} ms): {grp} || " +
                " · ".join(f"{k} {x:.3f}" for k, x in v.items()))

    def staged(sl, n):
        if fx["drafted"] != fx["now"]:  # the drafts in hand were made under another fixed count: one round first
            rounds(sl, 1)
        E.sync_mode(2)
        E.prof()
        E.spec_stats(True)
        rounds(sl, n)
        E.sync()
        pr = E.prof()
        st = E.spec_stats(True)
        E.sync_mode(0)
        v, dr = split(pr, n)
        return v, dr, st["rows"] / n

    def wall(f, n):
        ws = []
        for _ in range(n):
            E.sync()
            t = time.perf_counter()
            f()
            E.sync()
            ws.append((time.perf_counter() - t) * 1e3)
        return statistics.median(ws)

    def widths(lab, L):
        """verify-kind steps by width (after every round of the content: the slots stay at their histories, nothing
        is committed) → vms"""
        hs = [E.history(b) for b in range(S)]
        # (the binding's verify(ids, pos, slot, seq_start) when it has one, else step(VERIFY): a step the engine
        # schedules as a verify — P530)
        vstep = E.verify if hasattr(E, "verify") else (lambda i, p, s, ss: E.step(iface.VERIFY, i, p, s, ss, True, []))

        def verify(slots, n):
            toks = [gen_toks[b][-NR:] if len(gen_toks[b]) >= NR else [1000 + 37 * b + j for j in range(NR)]
                    for b in slots]

            def f():
                for b in slots:
                    E.set_history(b, hs[b])
                vstep(sum((toks[i][:n] for i in range(len(slots))), []),
                      sum((list(range(hs[b], hs[b] + n)) for b in slots), []), slots,
                      [n * i for i in range(len(slots) + 1)])
            return f

        for B in seqs:
            sl = list(range(B))
            line = []
            for n in range(1, NR + 1):
                f = verify(sl, n)
                f()
                f()  # (a new shape: eager, captured, replayed)
                w = wall(f, a.reps)
                E.sync_mode(2)
                E.prof()
                for _ in range(2):
                    f()
                E.sync()
                v, _ = split(E.prof(), 2)
                E.sync_mode(0)
                vms.setdefault(B, {})[B * n] = w
                line.append(f"{n}: {w:.2f}")
                say(f"[width] B {B} × {n} rows (R {B * n}){' ' + lab if lab else ''}: wall {w:.2f} ms")
                say(parts_line(B, L(f"w{n}"), B * n, v))
            say(f"[width] B {B} verify ms by rows a sequence{' (' + lab + ')' if lab else ''} — " + " · ".join(line))

    table, phases, vms = [], {}, {}  # vms: B → {total rows R: ms} (the width steps, first content)
    vmap = {v[0]: v for v in variants}
    for ci, (lab, code, dl) in enumerate(cont):
        def L(x, lab=lab):  # a line's label: <content>/<x> (no --content: x)
            return f"{lab}/{x}" if lab else x
        gen_toks.clear()
        prefill(lab, code, dl)
        for B in seqs:
            sl = list(range(B))
            for name, ws, hist, st, cst in measure(sl, [v for v in variants if runs_at(v, B, lab)]):
                R = st["rounds"]
                tok = st["emitted"] / st["seqs"]
                rm, mean = statistics.median(ws), statistics.mean(ws)
                row = dict(B=B, var=L(name), rows=st["rows"] / R, wall=rm, mean=mean, verify=st["ms_verify"] / R,
                           accept=st["ms_accept"] / R, commit=st["ms_commit"] / R, draft=st["ms_draft"] / R, tok=tok,
                           tps=B * tok / mean * 1e3, acc=st["accepted"] / max(1, st["verified"]))
                table.append(row)
                if ci == 0 and B not in phases:
                    phases[B] = row
                say(f"[round] B {B} {L(name)}: rows/round {row['rows']:.1f} · round wall median {rm:.2f} mean "
                    f"{mean:.2f} ms (verify {row['verify']:.2f} · accept {row['accept']:.2f} · commit "
                    f"{row['commit']:.2f} · draft {row['draft']:.2f}) · tokens/round/seq {tok:.2f} (drafts accepted "
                    f"{row['acc']:.3f}; emitted 1…{NR}: {'/'.join(str(x) for x in hist[1:])}) · {row['tps']:.1f} tok/s "
                    f"(all {B}) · walls {'/'.join(f'{x:.0f}' for x in ws)}")
                if vmap[name][6]:  # copy=R: the sequence-rounds that copied (the histogram counts the others)
                    sr = max(1.0, st["seqs"])
                    say(f"[copy] B {B} {L(name)}: copying sequence-rounds {cst[0]} of {sr:.0f} (≤ "
                        f"{vmap[name][6] if B == 1 else min(vmap[name][6], LR // B)} rows a sequence, match {COPY_MATCH})"
                        + (f" · rows {cst[1] / cst[0]:.2f} · tokens {cst[2] / cst[0]:.2f} a copy · taken whole {cst[3]} · "
                           f"the other sequence-rounds: tokens {(st['emitted'] - cst[2]) / max(1.0, sr - cst[0]):.2f}"
                           if cst[0] else ""))
                if "pick_rounds_mtp" in st:  # a second drafter (the binding's keys): the sequence-rounds by drafter
                    pm, pd = st["pick_rounds_mtp"], st["pick_rounds_dflash"]
                    say(f"[pick] B {B} {L(name)}: sequence-rounds MTP {pm:.0f} (rows {st['pick_rows_mtp'] / max(1, pm):.2f}"
                        f" · tokens {st['pick_tokens_mtp'] / max(1, pm):.2f} a round) · DFlash2 {pd:.0f} (rows "
                        f"{st['pick_rows_dflash'] / max(1, pd):.2f} · tokens {st['pick_tokens_dflash'] / max(1, pd):.2f} a "
                        f"round) · probes {st['pick_probes']:.0f} · takeovers {st['pick_takeovers']:.0f}")
            apply(BASE)
            sv = vmap.get(a.staged_variant)
            for lbl, var in [("defaults", BASE)] + ([(a.staged_variant, sv)]
                                                    if sv and B == S and runs_at(sv, B, lab) else []):
                apply(var)
                v, dr, rows = staged(sl, 3)
                say(parts_line(B, L(lbl), rows, v))
                say(f"[parts] B {B} {L(lbl)} drafting (synchronized, sum {sum(dr.values()):.2f} ms): " +
                    " · ".join(f"{k} {x:.3f}" for k, x in dr.items()))
                apply(BASE)
        if ci == 0:
            widths(lab, L)
    say(f"[table] B · {'content/' if cont[0][0] else ''}variant · rows · round ms (mean) · verify · draft · "
        f"accept+commit · tok/round/seq · tok/s")
    for r in table:
        say(f"[table] {r['B']} · {r['var']} · {r['rows']:.1f} · {r['mean']:.2f} · {r['verify']:.2f} · {r['draft']:.2f} · "
            f"{r['accept'] + r['commit']:.2f} · {r['tok']:.2f} · {r['tps']:.1f}")
    E.close()
