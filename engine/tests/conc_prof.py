"""conc_prof.py — step_prof.py --seqs: draft rounds of B sequences at once, ms per round, per phase and per stage, and
the verify step by width. Called from step_prof.py (its arguments):
  XX_TREE=<t> XX_GPU_LOCK=1 tools/tp2.sh conc python3 engine/tests/step_prof.py --seqs 1,4 [--ctx 8192] [--reps 8]
      [--variants 'base=;x=-name'] [--staged-variant x]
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
  [vcost]  serve.toml decode.verify_ms by total rows R (P230 VerifyCost): measured R, linear between them; draft_ms per B
  [table]  one line per (B, variant)
Content matters: a repeated prompt drafts far better than real text — the filler only sets the context, the request
decides the acceptance (thinking + code, the common decode kind). Rank 0 prints.
MODEL: server/model.py DRAFT_PREFIXES (the drafter's stage names), CHAT_THINKING (the request's thinking switch), the
verify-kind step (the binding's verify(ids, pos, slot, seq_start) when it has one, else step(VERIFY, …): a step the
engine schedules as a verify — P530). Engine calls: iface 1 (docs/iface.md)."""
import collections
import importlib.util
import os
import statistics
import time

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


def request(model_dir):
    """the thinking + code request as the server renders it (server/chat.py), and the serving sampling"""
    from chat import Chat
    ch = Chat(model_dir)
    ids = ch.encode_chat(ch.render([{"role": "user", "content": CODE}], thinking=CHAT_THINKING))
    return ids, ch.defaults


def toggles(spec):
    """'+a,-b' → [(a, True), (b, False)]"""
    out = []
    for t in spec.split(","):
        t = t.strip()
        if t:
            out.append((t.lstrip("+-"), not t.startswith("-")))
    return out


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
    code, dflt = request(a.model)
    T = float(dflt.get("temperature", 1.0))
    tk = int(dflt.get("top_k", -1) or 0)
    tk = tk if tk > 0 else 0
    tp = float(dflt.get("top_p", 1.0))
    d, = ext.prompts(a.prompts, ("doc_long",))
    t0 = time.perf_counter()
    for b in range(S):  # each slot its own filler (doc_long rotated) + the thinking + code request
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
        E.spec_begin(b, T, 1000 + b, 0, tk, tp, 0.0, 1.0, 0.0, 0.0, True)
    E.sync()
    m3 = E.mem_free()
    say(f"[mem] after {S} × {a.ctx}-token prefills ({time.perf_counter() - t0:.0f} s; request {len(code)} tokens) "
        f"{m3[0]:.1f}/{m3[1]:.1f} GiB · sampling T {T} top_k {tk} top_p {tp}")
    variants = []
    for v in a.variants.split(";"):
        if v.strip():
            name, _, spec = v.partition("=")
            variants.append((name.strip(), toggles(spec)))
    defaults = {}
    for _, tg in variants:
        for p, _on in tg:
            defaults.setdefault(p, E.patch_on(p))

    def apply(tg):
        for p, w in defaults.items():
            E.patch(p, w)
        for p, w in tg:
            E.patch(p, w)

    gen_toks = collections.defaultdict(list)  # slot → its emitted tokens (the width steps' tokens)

    def rounds(sl, n, hist=None):
        ws = []
        for _ in range(n):
            t = time.perf_counter()
            out = E.spec_round(sl, True, [])
            ws.append((time.perf_counter() - t) * 1e3)
            for b, toks in zip(sl, out):
                gen_toks[b].extend(toks)
                if hist is not None:
                    hist[min(len(toks), NR)] += 1
        return ws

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

    table, phases = [], {}
    for B in seqs:
        sl = list(range(B))
        for name, tg in variants:
            apply(tg)
            rounds(sl, 6)  # warm (graphs captured)
            E.spec_stats(True)
            hist = [0] * (NR + 1)
            ws = rounds(sl, a.reps, hist)
            st = E.spec_stats(True)
            R = st["rounds"]
            tok = st["emitted"] / st["seqs"]
            rm, mean = statistics.median(ws), statistics.mean(ws)
            row = dict(B=B, var=name, rows=st["rows"] / R, wall=rm, mean=mean, verify=st["ms_verify"] / R,
                       accept=st["ms_accept"] / R, commit=st["ms_commit"] / R, draft=st["ms_draft"] / R, tok=tok,
                       tps=B * tok / mean * 1e3, acc=st["accepted"] / max(1, st["verified"]))
            table.append(row)
            if name == variants[0][0]:
                phases[B] = row
            say(f"[round] B {B} {name}: rows/round {row['rows']:.1f} · round wall median {rm:.2f} mean {mean:.2f} ms "
                f"(verify {row['verify']:.2f} · accept {row['accept']:.2f} · commit {row['commit']:.2f} · draft "
                f"{row['draft']:.2f}) · tokens/round/seq {tok:.2f} (drafts accepted {row['acc']:.3f}; emitted 1…{NR}: "
                f"{'/'.join(str(x) for x in hist[1:])}) · {row['tps']:.1f} tok/s (all {B}) · walls "
                f"{'/'.join(f'{x:.0f}' for x in ws)}")
        apply([])
        for lbl, tg in [("defaults", [])] + ([(a.staged_variant, dict(variants)[a.staged_variant])]
                                              if a.staged_variant and B == S else []):
            apply(tg)
            v, dr, rows = staged(sl, 3)
            say(parts_line(B, lbl, rows, v))
            say(f"[parts] B {B} {lbl} drafting (synchronized, sum {sum(dr.values()):.2f} ms): " +
                " · ".join(f"{k} {x:.3f}" for k, x in dr.items()))
            apply([])
    # verify-kind steps by width (after every round: the slots stay at their histories, nothing is committed)
    hs = [E.history(b) for b in range(S)]
    # (the binding's verify(ids, pos, slot, seq_start) when it has one, else step(VERIFY): a step the engine schedules
    # as a verify — P530)
    vstep = E.verify if hasattr(E, "verify") else (lambda i, p, s, ss: E.step(iface.VERIFY, i, p, s, ss, True, []))

    def verify(slots, n):
        toks = [gen_toks[b][-NR:] if len(gen_toks[b]) >= NR else [1000 + 37 * b + j for j in range(NR)] for b in slots]

        def f():
            for b in slots:
                E.set_history(b, hs[b])
            vstep(sum((toks[i][:n] for i in range(len(slots))), []),
                  sum((list(range(hs[b], hs[b] + n)) for b in slots), []), slots, [n * i for i in range(len(slots) + 1)])
        return f

    def wall(f, n):
        ws = []
        for _ in range(n):
            E.sync()
            t = time.perf_counter()
            f()
            E.sync()
            ws.append((time.perf_counter() - t) * 1e3)
        return statistics.median(ws)

    vms = {}  # B → {total rows R: ms}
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
            say(f"[width] B {B} × {n} rows (R {B * n}): wall {w:.2f} ms")
            say(parts_line(B, f"w{n}", B * n, v))
        say(f"[width] B {B} verify ms by rows a sequence — " + " · ".join(line))
    # the table: from R = S (every slot in the round) on the B = S points, below it the smaller B's
    pts = dict(vms[S])
    for B in sorted(vms):
        for R, w in vms[B].items():
            if R < min(vms[S]):
                pts.setdefault(R, w)
    Rs = sorted(pts)
    tab = []
    for R in range(1, max(Rs) + 1):
        lo = max([x for x in Rs if x <= R], default=Rs[0])
        hi = min([x for x in Rs if x >= R], default=Rs[-1])
        tab.append(pts[lo] if hi == lo else pts[lo] + (pts[hi] - pts[lo]) * (R - lo) / (hi - lo))
    say(f"[vcost] decode.verify_ms (R = 1 … {len(tab)}; measured R {','.join(str(x) for x in Rs)}, linear between) = "
        f"[{', '.join(f'{x:.1f}' for x in tab)}] · draft_ms by B: " +
        " · ".join(f"B {B} {phases[B]['draft']:.2f}" for B in seqs))
    say("[table] B · variant · rows · round ms (mean) · verify · draft · accept+commit · tok/round/seq · tok/s")
    for r in table:
        say(f"[table] {r['B']} · {r['var']} · {r['rows']:.1f} · {r['mean']:.2f} · {r['verify']:.2f} · {r['draft']:.2f} · "
            f"{r['accept'] + r['commit']:.2f} · {r['tok']:.2f} · {r['tps']:.1f}")
    E.close()
