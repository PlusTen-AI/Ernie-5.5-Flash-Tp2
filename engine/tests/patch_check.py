#!/usr/bin/env python3
"""patch_check.py — base vs patches, bitwise: one TP2 run of the engine per patch state; rank 0 saves the logits /
tokens of each stage to <out>/<label>.pt and, with --cmp, compares them bitwise to an earlier run's file.
  XX_TREE=<t> tools/tp2.sh pc python3 engine/tests/patch_check.py --label base --base
  XX_TREE=<t> tools/tp2.sh pc python3 engine/tests/patch_check.py --label all --cmp /work/results/patch-check/base.pt
--base: every patch of patches.def off (XX_PATCHES set before the engine reads it) except the '+name' entries of
XX_PATCHES (a base with a by-design change on, e.g. a drafter switch); else XX_PATCHES / the defaults.
Same calls in every run. Stages (the common ones; their sizes are SHAPE's, the model's hook may change them):
  long   slot 0: a 6000-row step (logits of 12 rows around 2048 / 4096 and the end; long_chunk: steps of that many rows)
  c1/c2  slot 1: a 4096-row chunk, then a 1000-row chunk (8 logit rows each)
  dec    slot 1: 12 greedy decode steps through step() (logits), then 4 through run() (greedy) → tokens
  r5     slot 1: one 5-row step, all logits · r16: slot 1 (10 rows) + slot 0 (6 rows) in one step, all logits (kind
         SHAPE verify: LAST, or VERIFY for a binding whose verify-shaped steps take the decode kernels by kind)
  draft  greedy spec_begin + 3 spec_rounds on slot 1 (tokens; the last verify's logits when the binding has the
         optional spec_logits), draft_at on slot 0 (MODEL:
         when the binding has it)
  copy   a copy round of up to 20 tokens on slot 1 (VERIFY_ROWS − 1 when server/model.py caps a verify; P168
         copy_draft on), then two rounds
  sampled  rounds on slot 0 at temp 0.9, its own seed · ckpt: P146, a checkpoint of slot 1 restored, the same rows again
  vcost  (--vcost N; --vcost-only: this stage alone) P230 verify_cost on vs off in this one run (the patch is the
         server's VerifyCost, driven here as scheduler.py drives it): slot 0 generates N tokens from each prompt of
         --prompts-gen (its rows past prompts.json's prompt: the reference's generation, matched for information) by
         draft rounds, every draft verified vs the cost lengths, greedy and at the serving default T 0.9 — greedy tokens
         must be identical; per run mean round ms (wall, the choice included), tokens / round, verify rows / round,
         the engine's phase ms; with the patch: round ms by verify rows (the cost table's check)
MODEL: engine/tests/patch_check_model.py, optional (without it: the above as it is) — module-level functions, each
optional, called in this order:
  args(ap)                  the model's options (and set_defaults of the common ones, e.g. its --prompts)
  patches(a, cur)           XX_PATCHES before the engine reads it (cur: the value so far, --base applied; None: unset);
                            returns the new value, or None to leave it
  loaded(E, a, say)         after the module loads, before init: its checks (SystemExit to stop); returns {key: tensor}
                            saved first in the file (e.g. a patch state the comparison needs)
  shape(a)                  {key: value} over SHAPE (init's slots / ctx / logit_rows / draft, the stages' sizes)
  stages(a, S)              the stage list: names from STAGES and the model's own functions f(R) (R: E, a, S, M, res,
                            say, T0, T1, p — slot 1's next position — as the common stages leave them)
  comparable(res, ref, path, say)  --cmp: False = not compared (the reason said; exit 1)"""
import argparse
import json
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server"))
import iface  # noqa: E402
import names  # noqa: E402

H = None  # the model's hook (module docstring)
if os.path.exists(os.path.join(HERE, "patch_check_model.py")):
    import patch_check_model as H  # noqa: E402


def hook(name):
    return getattr(H, name, None) if H else None


ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29691)
ap.add_argument("--label", required=True)
ap.add_argument("--base", action="store_true")
ap.add_argument("--cmp", default="")
ap.add_argument("--out", default="/work/results/patch-check")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="", help="prompts.json (MODEL: tools/ref writes it; default: the first of "
                "/work/results/ref/prompts.json, /work/ref/prompts.json that exists)")
ap.add_argument("--prompts-gen", default="", help="default: prompts_gen.json in the first of /work/results/ref, "
                "/work/ref that has it")
ap.add_argument("--vcost", type=int, default=0)
ap.add_argument("--vcost-only", action="store_true")
if hook("args"):
    H.args(ap)
a = ap.parse_args()
PATCHES = names.env("PATCHES")
if a.base:
    defs = open(os.path.join(HERE, "..", "src", "model", "patches.def")).read()
    keep = [x.strip() for x in os.environ.get(PATCHES, "").split(",") if x.strip().startswith("+")]
    pat = rf"^{names.ENV}_PATCH\(\d+,\s*(\w+),"  # patches.def's entries (XX_PATCH(num, name, …))
    os.environ[PATCHES] = ",".join(["-" + n for n in re.findall(pat, defs, re.M)] + keep)
if hook("patches"):
    v = H.patches(a, os.environ.get(PATCHES))
    if v is not None:
        os.environ[PATCHES] = v
import ext  # noqa: E402
import torch  # noqa: E402

a.prompts, a.prompts_gen = ext.ref_path(a.prompts), ext.ref_path(a.prompts_gen, "prompts_gen.json")
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-run{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
res = dict(H.loaded(E, a, say) or {}) if hook("loaded") else {}
import model as M  # noqa: E402

# the sizes (MODEL: patch_check_model.shape over these): init (ext.init_cfg: max_rows = long; draft: cfg.draft and
# draft_init after init, as the server), the long prefill, slot 1's chunks, the kind of r5 / r16
SHAPE = {"slots": 2, "ctx": 8192, "logit_rows": 64, "draft": True,
         "long": 6000, "long_rows": [0, 1, 2046, 2047, 2048, 2049, 4095, 4096, 4097, 5000, 5998, 5999], "long_chunk": 0,
         "c2": 1000, "c1_rows": [0, 511, 512, 2047, 2048, 3071, 3072, 4095], "c2_rows": [0, 1, 63, 64, 500, 997, 998, 999],
         "verify": iface.LAST}
S = dict(SHAPE, **(H.shape(a) if hook("shape") else {}))
LONG = S["long"]
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S["slots"], S["ctx"], LONG, S["logit_rows"],
                    draft=S["draft"]))
# the server's calls after init (MODEL: server/model.py INIT_CALLS, e.g. host tables; then the drafter's draft_init)
ext.after_init(E, M, draft=S["draft"])


def vcost_stage(N):
    """P230: every draft vs the cost lengths (module docstring, stage vcost)"""
    import statistics
    import time
    root = os.path.dirname(os.path.dirname(HERE))
    sys.path[:0] = [os.path.join(root, "server"), os.path.join(root, "tools")]
    import settings
    from scheduler import VerifyCost
    dec = settings.defaults(root)[0]["decode"]  # serve.toml < serve.model.toml
    gc = json.load(open(os.path.join(a.model, "generation_config.json")))
    eos = set(gc["eos_token_id"] if isinstance(gc["eos_token_id"], list) else [gc["eos_token_id"]])
    G, PR = json.load(open(a.prompts_gen)), json.load(open(a.prompts))
    names = [k[:-4] for k in G if k.endswith("_gen") and k[:-4] in PR]
    got = {}
    for temp in (0.0, 0.9):
        for mode in ("all", "cost"):
            vc = VerifyCost(M.DRAFTS, dec["verify_ms"], dec["draft_ms"]) if mode == "cost" else None  # learns across prompts
            for nm in names:
                g, L = G[nm + "_gen"], len(PR[nm])
                E.reset(0)
                E.step(iface.LAST, g[:L], list(range(L)), [0], [0, L], False, [])
                toks = [E.spec_begin(0, temp, 11, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
                E.spec_stats(True)
                wall, rows, byr = [], [], {}
                while len(toks) < N and toks[-1] not in eos:
                    t0 = time.perf_counter()
                    d = list(E.spec_drafts(0))
                    cap = N - len(toks)
                    for i, x in enumerate(d[:cap - 1]):
                        if x in eos:
                            cap = i + 1
                            break
                    if vc:
                        cf = list(E.spec_conf(0))
                        n = min(len(d), cap - 1)
                        cap = min(cap, vc.lengths([(n, vc.est(cf, n))])[0] + 1)
                    o = E.spec_round([0], True, [cap])[0]
                    k = min(len(d), cap - 1)
                    if vc:
                        vc.tick()
                        vc.learn(cf, d, k, o)
                    ms = (time.perf_counter() - t0) * 1e3
                    wall.append(ms), rows.append(k + 1), byr.setdefault(k + 1, []).append(ms)
                    toks += o
                for i, t in enumerate(toks):
                    if t in eos:
                        toks = toks[:i + 1]
                        break
                st = E.spec_stats(True)
                R = len(wall)
                ref = g[L:]
                same_ref = next((i for i, (x, y) in enumerate(zip(toks, ref)) if x != y), min(len(toks), len(ref)))
                got[(temp, mode, nm)] = toks
                res[f"vcost_{temp}_{mode}_{nm}"] = torch.tensor(toks)
                say(f"[vcost] T {temp} {mode:4s} {nm:9s}: {len(toks)} tokens in {R} rounds · {sum(wall) / R:.2f} ms a "
                    f"round (median {statistics.median(wall):.2f}) · {(len(toks) - 1) / R:.2f} tokens / round · "
                    f"{sum(rows) / R:.2f} verify rows / round · {sum(wall) / (len(toks) - 1):.2f} ms / token · engine "
                    f"verify {st['ms_verify'] / R:.2f} accept {st['ms_accept'] / R:.2f} commit {st['ms_commit'] / R:.2f}"
                    f" draft {st['ms_draft'] / R:.2f} ms · = reference generation for {same_ref}/{len(ref)}")
                if vc:
                    say("[vcost]   round ms by verify rows: " + " · ".join(
                        f"{r}: {statistics.median(v):.2f} ({len(v)})" for r, v in sorted(byr.items())))
            if vc:
                say(f"[vcost]   T {temp}: sequence-rounds by verified drafts 0 … {M.DRAFTS} {vc.k}")
    for nm in names:
        same = got[(0.0, "all", nm)] == got[(0.0, "cost", nm)]
        say(f"[vcost] greedy {nm}: tokens patch on = off {'IDENTICAL' if same else 'DIFFERENT'}")
        res[f"vcost_same_{nm}"] = torch.tensor([int(same)])


def save():
    if R0:
        os.makedirs(a.out, exist_ok=True)
        torch.save(res, os.path.join(a.out, f"{a.label}.pt"))


if a.vcost:
    vcost_stage(a.vcost)
if a.vcost_only:
    E.close()
    save()
    sys.exit(0)


d, t = ext.prompts(a.prompts, ("doc_long", "en_tools"))
# the run's state the stages share (the model's stages too): the texts, slot 1's next position p
R = types.SimpleNamespace(E=E, a=a, S=S, M=M, res=res, say=say, T0=(d * (LONG // len(d) + 2))[:LONG + 6],
                          T1=(t * (8000 // len(t) + 2))[:8000], p=0)


def st_long(R):
    """slot 0: LONG rows in one step, or long_chunk-row steps (the same rows' logits)"""
    ch = S["long_chunk"] or LONG
    E.reset(0)
    parts = []
    for c0 in range(0, LONG, ch):
        c1 = min(LONG, c0 + ch)
        parts.append(E.step(iface.LAST, R.T0[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False,
                            [r - c0 for r in S["long_rows"] if c0 <= r < c1]).cpu())
    res["long"] = parts[0] if len(parts) == 1 else torch.cat(parts)


def st_c1(R):
    E.reset(1)
    res["c1"] = E.step(iface.LAST, R.T1[:4096], list(range(4096)), [1], [0, 4096], False, S["c1_rows"]).cpu()
    R.p = 4096


def st_c2(R):
    n = S["c2"]
    res["c2"] = E.step(iface.LAST, R.T1[4096:4096 + n], list(range(4096, 4096 + n)), [1], [0, n], False,
                       S["c2_rows"]).cpu()
    R.p = 4096 + n


def st_dec(R):
    p = R.p
    tok = int(res["c2"][-1].argmax())
    toks, dl = [tok], []
    for i in range(16):
        if i < 12:
            lg = E.step(iface.DECODE, [tok], [p], [1], [0, 1], False, []).cpu()
            dl.append(lg)
            tok = int(lg[0].argmax())
        else:
            tok = E.run(iface.DECODE, [tok], [p], [1], [0, 1], [0.0], [0], [1.0], [0.0], [1], [p + 1], [1.0], [0.0],
                        [0.0])[0]
        toks.append(tok)
        p += 1
    res["dec"] = torch.cat(dl)
    res["dec_tokens"] = torch.tensor(toks)
    say(f"[chk] greedy tokens {toks}")
    R.p = p


def st_r5(R):
    p = R.p
    res["r5"] = E.step(S["verify"], R.T1[p:p + 5], list(range(p, p + 5)), [1], [0, 5], True, []).cpu()
    R.p = p + 5


def st_r16(R):
    p = R.p
    res["r16"] = E.step(S["verify"], R.T1[p:p + 10] + R.T0[LONG:LONG + 6],
                        list(range(p, p + 10)) + list(range(LONG, LONG + 6)), [1, 0], [0, 10, 16], True, []).cpu()
    R.p = p + 10


def st_draft(R):
    """slot 1's last row is the source; three greedy rounds"""
    first = E.spec_begin(1, 0.0, 7, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    out = [first]
    for _ in range(3):
        out += E.spec_round([1], True, [])[0]
    res["draft_tokens"] = torch.tensor(out)
    if hasattr(E, "spec_logits"):  # optional in iface 1 (Inkling's binding has none: the tokens only)
        res["draft_logits"] = E.spec_logits().cpu()
    if hasattr(E, "draft_at"):  # MODEL: drafts from a plain slot's last row (a drafter that drafts only in rounds: none)
        res["draft0"] = torch.tensor(E.draft_at(0, int(res["r16"][-1].argmax()), LONG + 6))
    say(f"[chk] draft tokens {out}" + (f" · drafts at slot 0 {res['draft0'].tolist()}" if "draft0" in res else ""))


def st_copy(R):
    """a long copy round on slot 1 (20 copied tokens: > 13 rows, the rollback of rejected rows; MODEL: server/model.py
    VERIFY_ROWS when a sequence verifies fewer rows a step, e.g. a recurrent state's per-row records), two rounds after"""
    cp = []
    if E.patch_on("copy_draft"):
        nc = min(20, getattr(M, "VERIFY_ROWS", 21) - 1)
        cp = E.spec_copy(1, R.T1[100:100 + nc], 0, -1, True)
        res["copy_tokens"] = torch.tensor(cp)
        if hasattr(E, "spec_logits"):
            res["copy_logits"] = E.spec_logits().cpu()
    out = []
    for _ in range(2):
        out += E.spec_round([1], True, [])[0]
    res["after_copy"] = torch.tensor(out)
    say(f"[chk] copy {cp} · after {out}")


def st_sampled(R):
    """sampled rounds on slot 0 (temp 0.9, its own seed)"""
    p0 = E.history(0)
    E.step(iface.DECODE, [int(res["r16"][-1].argmax())], [p0], [0], [0, 1], False, [])
    s0 = [E.spec_begin(0, 0.9, 1234, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    for _ in range(3):
        s0 += E.spec_round([0], True, [])[0]
    res["sampled_tokens"] = torch.tensor(s0)
    say(f"[chk] sampled {s0}")


def st_ckpt(R):
    """P146: a checkpoint of slot 1, ten rows, back to the checkpoint, the same ten rows again — bitwise the same"""
    if not E.ckpt_on():
        return
    E.ckpt_init(2)
    q = E.history(1)
    # init's pool holds the slots' contexts + a few chunks, not a checkpoint of a model with large per-slot states (e.g.
    # GLM-5.3-Flash's KDA state + DFlash2 ring, ~46 chunks): the pool grows by what the checkpoint lacks (the server
    # sizes its pool by memory and checks ckpt_need against the free chunks itself)
    lack = E.ckpt_need(q) - E.kv_free()
    if lack > 0:
        E.kv_pool_init(4.0, (E.kv_total() + lack) * 2 / 1024, False)
    assert E.ckpt_save(1, 0)
    a1 = E.step(iface.LAST, R.T1[q:q + 10], list(range(q, q + 10)), [1], [0, 10], True, []).cpu()
    E.ckpt_restore(1, 0)
    a2 = E.step(iface.LAST, R.T1[q:q + 10], list(range(q, q + 10)), [1], [0, 10], True, []).cpu()
    res["ckpt"] = a1
    say(f"[chk] checkpoint restore: the same rows again bitwise {torch.equal(a1.view(torch.int32), a2.view(torch.int32))}")


STAGES = {"long": st_long, "c1": st_c1, "c2": st_c2, "dec": st_dec, "r5": st_r5, "r16": st_r16, "draft": st_draft,
          "copy": st_copy, "sampled": st_sampled, "ckpt": st_ckpt}
for st in (H.stages(a, S) if hook("stages") else list(STAGES)):
    (STAGES[st] if isinstance(st, str) else st)(R)
E.close()

if R0:
    save()
    say(f"[chk] saved {a.out}/{a.label}.pt (patches: {os.environ.get(PATCHES, 'defaults')[:60]}…): " +
        " · ".join(f"{k} {tuple(v.shape)}" for k, v in res.items()))
    if a.cmp:
        ref = torch.load(a.cmp)
        if hook("comparable") and not H.comparable(res, ref, a.cmp, say):
            sys.exit(1)
        bad = 0
        for k, v in res.items():
            if k not in ref:
                say(f"[chk] {k}: not in {a.cmp} (that run had the path off)")
                continue
            w = ref[k]
            if v.dtype == torch.float32:
                same = v.shape == w.shape and torch.equal(v.view(torch.int32), w.view(torch.int32))
                if same:
                    say(f"[chk] {k}: bitwise identical ({v.shape[0]} rows)")
                elif v.shape != w.shape:  # e.g. a draft gate verifies fewer rows: the logits kept differ in count
                    bad += 1
                    say(f"[chk] {k}: DIFFERENT shape {tuple(v.shape)} vs {tuple(w.shape)}")
                else:
                    bad += 1
                    v2, w2 = v.reshape(v.shape[0], -1), w.reshape(w.shape[0], -1)  # (a 1-D value: a row each)
                    rows = (v2.view(torch.int32) != w2.view(torch.int32)).any(1).nonzero().flatten().tolist()
                    say(f"[chk] {k}: DIFFERENT rows {rows} · max |Δ| {(v - w).abs().max().item():.3g} · "
                        f"argmax equal {bool((v2.argmax(1) == w2.argmax(1)).all())}")
            else:
                same = torch.equal(v, w)
                bad += not same
                say(f"[chk] {k}: {'identical' if same else 'DIFFERENT'} {v.tolist()} vs {w.tolist()}")
        say(f"[chk] {'ALL BITWISE IDENTICAL' if not bad else f'{bad} stages differ'}")
