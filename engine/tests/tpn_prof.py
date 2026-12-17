#!/usr/bin/env python3
"""tpn_prof.py — engine/tests/step_prof.py in the run's world (tools/tpn.sh: the ring of site.local.sh NODES), its
arguments as they are (--seqs: conc_prof's draft rounds; --verify / --prefill-at: the group profile). Through
tools/tpn.sh (appends --rank; the head's address as XX_HEAD_IP), inside the site's GPU lock:
  tools/pair.sh ABCD tools/tpn.sh prof python3 engine/tests/tpn_prof.py --seqs 1,4 --ctx 8192 --pool 5
What it adds to step_prof.py (whose init is world 2: ext.init_cfg's default): init's cfg with the run's world and this
rank's cables (ext.run_world: XX_PEER_IPS, XX_LINKS), --head-ip from XX_HEAD_IP, this rank's tensor table
(ext.rank_table: tools/tensor_table.py --world W of its own node's checkpoint folder), and with --pool G the server's KV
pool (kv_pool_init(G, cap, warm) right after the init calls and draft_init: the serving shape; G and cap default to
the model's serving settings server.memory_free_gib / kv_pool_gib — settings.pool_args —, --pool with no number takes
memory_free_gib, --pool-cap C sets the cap, 0 = none). Under tools/tp2.sh (no
XX_PEER_IPS) it is world 2 and step_prof.py's own --head-ip stays.
--prompts FILE:KEY  doc_long = that key's list of a json in the tree (every rank the same tokens: the source tree's
file — e.g. a model's engine/tests/<prompts>.json:<key>), written for step_prof as {"doc_long": …}; a plain file or
none: step_prof's own (tools/ref's prompts.json on each node).
Decode content (--seqs; root CLAUDE.md §4: decode on prose and on code, thinking on, serving sampling): --content
prose,code by default when the model has engine/tests/prose_prompt.json — conc_prof.py's contents in turn in one run,
each line labelled prose/… or code/… ('prose' = that file: a long-essay request + its own prose filler; 'code' =
conc_prof's code request on doc_long); without that file conc_prof's default (code). 'name=FILE' as conc_prof.py.
--base-rows N  the engine's step buffers for N rows at most (init max_rows ≤ N) — a longer prefill chunk (e.g. the group
profile's --pf-rows 8192) then runs as the server's would: as sub-steps of N, or as one step when the model has a
patch for it (MODEL: e.g. a step from the KV pool's arena, switched on through XX_PATCHES).
--dfl-check  (MODEL: an engine with a second drafter — the binding's dfl_force and spec_stats' pick_rounds_* keys) its
minimum exactness check in the measuring process, before the rounds (every rank the same calls; a failure stops the
run): greedy draft rounds == plain greedy decoding with each drafter forced, then sampled rounds in each mode.
--then <args>: after this run, a second load in the same start with <args> (each part its own process, run in turn on
every rank; --rank, which tools/tpn.sh appends, goes to both) — e.g. the draft rounds, then the prefill group profile.
The trace of a step or chunk (where its wall goes): engine/tests/dec_timeline.py, pf_timeline.py."""
import json
import os
import runpy
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import names  # noqa: E402

argv = sys.argv[1:]
if "--help" in argv or "-h" in argv or "--rank" not in argv:  # (tools/tpn.sh appends --rank)
    print(__doc__)
    sys.exit(0 if ("--help" in argv or "-h" in argv) else 2)
rank = int(argv[argv.index("--rank") + 1])
if "--then" in argv:  # two loads in one start: each part in its own process, in turn
    i = argv.index("--then")
    for part in (argv[:i], argv[i + 1:]):
        while "--rank" in part:
            j = part.index("--rank")
            part = part[:j] + part[j + 2:]
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), *part, "--rank", str(rank)]).returncode
        if rc:
            sys.exit(rc)
    sys.exit(0)


def take(flag, n=1):
    """argv without `flag` and its n values → its values (None: not given)"""
    global argv
    if flag not in argv:
        return None
    i = argv.index(flag)
    v = argv[i + 1:i + 1 + n]
    argv = argv[:i] + argv[i + 1 + n:]
    return v


W, LINKS = ext.run_world()
def _num(flag):  # the number after flag, None when flag is absent or bare
    if flag not in argv:
        return None
    i = argv.index(flag)
    try:
        return float(argv[i + 1])
    except (IndexError, ValueError):
        return None


use_pool = "--pool" in argv
pool_rs, pool_cap = _num("--pool"), _num("--pool-cap")
model = argv[argv.index("--model") + 1] if "--model" in argv else f"/models/{names.CKPT}"
PROSE = os.path.join(HERE, "prose_prompt.json")  # MODEL: the prose content, when the model has one
if "--seqs" in argv:  # the decode content: prose and code by default (with the model's prose file); 'prose' → that file
    if "--content" not in argv and os.path.exists(PROSE):
        argv += ["--content", "prose,code"]
    if "--content" in argv:
        i = argv.index("--content") + 1
        argv[i] = ",".join(f"prose={PROSE}" if x.strip() == "prose" else x for x in argv[i].split(","))
table = ext.rank_table(model, rank, W, "prof")
extra = ["--table", table]
hip = os.environ.get(names.env("HEAD_IP"), "")
if hip:  # (tools/tpn.sh; tools/tp2.sh appends its own --head-ip)
    extra += ["--head-ip", hip]
pr = take("--prompts")
if pr:
    if ":" in pr[0] and not os.path.isfile(pr[0]):  # FILE:KEY → a prompts file step_prof reads (every rank the same)
        p = f"/tmp/{names.SHORT}-prof-prompts-{rank}.json"
        with open(p, "w") as f:
            json.dump({"doc_long": ext.doc_tokens(pr[0])}, f)
        extra += ["--prompts", p]
    else:
        extra += ["--prompts", pr[0]]

_cfg, _after = ext.init_cfg, ext.after_init
base_rows = int(take("--base-rows")[0]) if "--base-rows" in argv else 0


def init_cfg(*a, **k):
    k["world"], k["links"] = W, LINKS
    if base_rows:  # (ext.init_cfg's positional max_rows: index 8)
        if len(a) > 8:
            a = a[:8] + (min(a[8], base_rows),) + a[9:]
        elif "max_rows" in k:
            k["max_rows"] = min(k["max_rows"], base_rows)
    if use_pool:
        if len(a) > 11:
            a = a[:11] + (True,) + a[12:]
        else:
            k["pool"] = True
    return _cfg(*a, **k)


dfl_check = take("--dfl-check", 0) is not None


def _dfl_check(E, M):
    """greedy draft rounds == plain greedy decoding (32 tokens after doc_long) with the second drafter forced and with
    the first forced (the binding's dfl_force: 1 / 0; a reply's first drafts are always the first drafter's), then 12
    sampled rounds of every slot in each mode — they must run; the accepted share and the tokens by slot are printed
    (the serving sampling: generation_config.json, as the server's defaults)"""
    import iface  # noqa: E402  (server/)
    from chat import Chat  # noqa: E402  (server/)
    say = (lambda x: print(x, flush=True)) if rank == 0 else (lambda x: None)
    if not hasattr(E, "dfl_force") or "pick_rounds_mtp" not in E.spec_stats(False):
        raise SystemExit(f"[dfl-check] no second drafter loaded (the binding's dfl_force; switched on by "
                         f"{names.env('PATCHES')} when the model has it as a patch)")
    ids = ext.doc_tokens(extra[extra.index("--prompts") + 1] if "--prompts" in extra else "")
    T, N = len(ids), 32
    import settings  # noqa: E402  (server/: step_prof's --chunk default, serve.toml server.chunk)
    CH = int(argv[argv.index("--chunk") + 1]) if "--chunk" in argv else settings.defaults(ROOT)[0]["server"]["chunk"]
    S = max(int(x) for x in argv[argv.index("--seqs") + 1].split(",")) if "--seqs" in argv else 1
    d = Chat(model).defaults
    temp, tp = float(d.get("temperature", 1.0)), float(d.get("top_p", 1.0))
    tk = max(0, int(d.get("top_k", -1) or 0))

    def prefill(b, toks):
        E.reset(b)
        lg = None
        for c0 in range(0, T, CH):
            c1 = min(T, c0 + CH)
            lg = E.step(iface.LAST if c1 == T else iface.PROMPT, toks[c0:c1], list(range(c0, c1)), [b], [0, c1 - c0],
                        False, [])
        return lg

    tok = int(prefill(0, ids)[-1].float().argmax())
    plain = []
    for i in range(N):
        plain.append(tok)
        tok = int(E.step(iface.DECODE, [tok], [T + i], [0], [0, 1], False, [])[0].argmax())
    plain.append(tok)
    ok = True
    for mode, name in ((1, "second drafter"), (0, f"first drafter ({M.DRAFTER})")):
        E.dfl_force(mode)
        prefill(0, ids)
        E.spec_stats(True)
        spec = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
        rounds = 0
        while len(spec) < N + 1:
            spec += E.spec_round([0], True, [])[0]
            rounds += 1
        st = E.spec_stats(True)
        same = spec[:N + 1] == plain
        ok = ok and same
        say(f"[dfl-check] greedy, {name} forced: {rounds} rounds → {len(spec)} tokens · identical to plain greedy: {same}"
            f" · drafts accepted {st['accepted'] / max(1, st['verified']):.3f} · sequence-rounds first "
            f"{st['pick_rounds_mtp']:.0f} / second {st['pick_rounds_dflash']:.0f}")
        if not same:
            say(f"[dfl-check]   plain {plain}")
            say(f"[dfl-check]   spec  {spec[:N + 1]}")
    if not ok:
        raise SystemExit("[dfl-check] FAILED: greedy draft rounds differ from plain greedy decoding")
    sl = list(range(S))
    for b in sl:  # each slot its own rotation of the prompt, sampled
        r = (997 * b) % T
        prefill(b, ids[r:] + ids[:r])
        E.spec_begin(b, temp, 1000 + b, 0, tk, tp, 0.0, 1.0, 0.0, 0.0, True)
    for mode, name in ((0, "first"), (1, "second"), (-1, "chooser")):
        E.dfl_force(mode)
        E.spec_round(sl, True, [])  # (its drafts were made under the mode before)
        E.spec_stats(True)
        em = [0] * S
        for _ in range(12):
            for b, toks in zip(sl, E.spec_round(sl, True, [])):
                em[b] += len(toks)
        st = E.spec_stats(True)
        say(f"[dfl-check] sampled (T {temp} top_k {tk} top_p {tp}), {S} sequences × 12 rounds, {name}: tokens a round a "
            f"sequence {st['emitted'] / max(1, st['seqs']):.2f} · rows a round {st['rows'] / max(1, st['rounds']):.1f} · "
            f"drafts accepted {st['accepted'] / max(1, st['verified']):.3f} · tokens by slot {em} · sequence-rounds first "
            f"{st['pick_rounds_mtp']:.0f} / second {st['pick_rounds_dflash']:.0f}")
    E.dfl_force(-1)
    for b in sl:
        E.reset(b)
    E.spec_stats(True)
    say("[dfl-check] passed")


def after_init(E, M, draft=True):
    r = _after(E, M, draft)
    if use_pool:
        import settings  # noqa: E402  (server/)
        rs, cp = settings.pool_args(ROOT, pool_rs, pool_cap)  # the served pool (an explicit --pool / --pool-cap wins)
        n = E.kv_pool_init(rs, cp, True)
        mf = E.mem_free()  # a collective (every rank's MemAvailable): every rank calls it, not only the one that prints
        if rank == 0:
            print(f"[tpnp] world {W} · KV pool {n} chunks · {n * 2 / 1024:.2f} GiB a rank ≈ "
                  f"{n * 2 ** 21 / (M.TOKEN_BYTES or 1.0) / 1e6:.2f}M tokens · MemAvailable by rank "
                  f"{['%.1f' % x for x in mf]} GiB", flush=True)
    if dfl_check:
        _dfl_check(E, M)
    return r


ext.init_cfg, ext.after_init = init_cfg, after_init
for f in ("--pool", "--pool-cap"):  # (step_prof's own --pool: only its plain mode reads it)
    if f in argv:
        take(f, 1 if _num(f) is not None else 0)
sys.argv = [os.path.join(HERE, "step_prof.py")] + argv + extra
runpy.run_path(sys.argv[0], run_name="__main__")
