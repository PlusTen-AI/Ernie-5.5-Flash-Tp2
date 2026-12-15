#!/usr/bin/env python3
"""patch_check.py — base vs patches, bitwise: one run of the engine per patch state (TP2, or the ring); rank 0 saves the
logits / tokens of each stage to <out>/<label>.pt and, with --cmp, compares them bitwise to an earlier run's file.
  XX_TREE=<t> tools/tp2.sh pc python3 engine/tests/patch_check.py --label base --base
  XX_TREE=<t> tools/tp2.sh pc python3 engine/tests/patch_check.py --label all --cmp /work/results/patch-check/base.pt
  tools/pair.sh ABCD tools/tpn.sh pc python3 engine/tests/patch_check.py --label all     (world > 2)
World: ext.run_world() — 2 under tools/tp2.sh; under tools/tpn.sh / server/control.py pair the launcher's world and this
rank's cables (XX_PEER_IPS, XX_LINKS), --head-ip from XX_HEAD_IP, and (--table left at its default) this rank's tensor
table of its rank folder (ext.rank_table: tools/tensor_table.py --world W).
--base: every patch of patches.def off (XX_PATCHES set before the engine reads it) except the '+name' entries of
XX_PATCHES (a base with a by-design change on, e.g. a drafter switch) and, at world > 2, P001 rdma_ar (the ring has no
other transport); else XX_PATCHES / the defaults.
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
         (bitwise, in this run: a difference fails the run, compared or not, and is saved as ckpt_restored — a key the
         golden record does not have)
MODEL: engine/tests/patch_check_model.py, optional (without it: the above as it is) — module-level functions, each
optional, called in this order:
  args(ap)                  the model's options (and set_defaults of the common ones, e.g. its --prompts)
  patches(a, cur)           XX_PATCHES before the engine reads it (cur: the value so far, --base applied; None: unset);
                            returns the new value, or None to leave it (a.world: the run's world)
  loaded(E, a, say)         after the module loads, before init: its checks (SystemExit to stop); returns {key: tensor}
                            saved first in the file (e.g. a patch state the comparison needs)
  shape(a)                  {key: value} over SHAPE (init's slots / ctx / logit_rows / draft / pool / max_rows, the
                            stages' sizes)
  inited(E, a, say)         after init and the server's after-init calls (e.g. the KV pool as the server makes it)
  stages(a, S)              the stage list: names from STAGES and the model's own functions f(R) (R: E, a, S, M, res,
                            say, T0, T1, p — slot 1's next position — as the common stages leave them)
  comparable(res, ref, path, say)  --cmp: False = not compared (the reason said; exit 1)
A stage's own check that fails in this run (e.g. the checkpoint restore) appends its reason to R.fail; the run exits 1
then. --cmp: a key in either file only (the other run had that path off, or a stage is missing) is reported — a key the
compared file has and this run lacks counts as MISSING; every difference exits 1."""
import argparse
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


import ext  # noqa: E402  (no engine yet: the build and init below read XX_PATCHES)

WORLD, LINKS = ext.run_world()
TABLE = "/work/cache/table.tsv"
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""),
                help="the head's address (tools/tp2.sh passes it; tools/tpn.sh: XX_HEAD_IP)")
ap.add_argument("--port", type=int, default=29691)
ap.add_argument("--label", required=True)
ap.add_argument("--base", action="store_true")
ap.add_argument("--cmp", default="")
ap.add_argument("--out", default="/work/results/patch-check")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default=TABLE, help="world > 2, left at this default: this rank's table (ext.rank_table)")
ap.add_argument("--prompts", default="", help="prompts.json (MODEL: tools/ref writes it; default: the first of "
                "/work/results/ref/prompts.json, /work/ref/prompts.json that exists)")
if hook("args"):
    H.args(ap)
a = ap.parse_args()
a.world = WORLD
if not a.head_ip:
    raise SystemExit(f"[chk] no --head-ip and no {names.env('HEAD_IP')}")
if WORLD > 2 and a.table == TABLE:
    a.table = ext.rank_table(a.model, a.rank, WORLD, "pc")
PATCHES = names.env("PATCHES")
if a.base:
    defs = open(os.path.join(HERE, "..", "src", "model", "patches.def")).read()
    keep = [x.strip() for x in os.environ.get(PATCHES, "").split(",") if x.strip().startswith("+")]
    keep += ["+rdma_ar"] if WORLD > 2 else []  # (the ring's only transport)
    pat = rf"^{names.ENV}_PATCH\(\d+,\s*(\w+),"  # patches.def's entries (XX_PATCH(num, name, …))
    os.environ[PATCHES] = ",".join(["-" + n for n in re.findall(pat, defs, re.M)] + keep)
if hook("patches"):
    v = H.patches(a, os.environ.get(PATCHES))
    if v is not None:
        os.environ[PATCHES] = v
import torch  # noqa: E402

a.prompts = ext.ref_path(a.prompts)
R0 = a.rank == 0


def say(*x):
    if R0:
        print(*x, flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-run{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
res = dict(H.loaded(E, a, say) or {}) if hook("loaded") else {}
import model as M  # noqa: E402

# the sizes (MODEL: patch_check_model.shape over these): init (ext.init_cfg: max_rows = long, or max_rows when set — the
# long prefill then runs in long_chunk steps; draft: cfg.draft and draft_init after init, as the server; pool: cfg.pool,
# the test calls kv_pool_init itself, e.g. in inited), the long prefill, slot 1's chunks, the kind of r5 / r16
SHAPE = {"slots": 2, "ctx": 8192, "logit_rows": 64, "draft": True, "pool": False, "max_rows": 0,
         "long": 6000, "long_rows": [0, 1, 2046, 2047, 2048, 2049, 4095, 4096, 4097, 5000, 5998, 5999], "long_chunk": 0,
         "c2": 1000, "c1_rows": [0, 511, 512, 2047, 2048, 3071, 3072, 4095], "c2_rows": [0, 1, 63, 64, 500, 997, 998, 999],
         "verify": iface.LAST}
S = dict(SHAPE, **(H.shape(a) if hook("shape") else {}))
LONG = S["long"]
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S["slots"], S["ctx"],
                    min(LONG, S["max_rows"] or LONG), S["logit_rows"], draft=S["draft"], pool=S["pool"], world=WORLD,
                    links=LINKS))
# the server's calls after init (MODEL: server/model.py INIT_CALLS, e.g. host tables; then the drafter's draft_init)
ext.after_init(E, M, draft=S["draft"])
if hook("inited"):
    H.inited(E, a, say)


def save():
    if R0:
        os.makedirs(a.out, exist_ok=True)
        torch.save(res, os.path.join(a.out, f"{a.label}.pt"))


d, t = ext.prompts(a.prompts, ("doc_long", "en_tools"))
# the run's state the stages share (the model's stages too): the texts, slot 1's next position p
R = types.SimpleNamespace(E=E, a=a, S=S, M=M, res=res, say=say, T0=(d * (LONG // len(d) + 2))[:LONG + 6],
                          T1=(t * (8000 // len(t) + 2))[:8000], p=0, fail=[])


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
        d0 = E.draft_at(0, int(res["r16"][-1].argmax()), LONG + 6)
        if isinstance(d0, tuple):  # (a binding that returns (drafts, confidences), e.g. ERNIE's: the drafts)
            d0 = d0[0]
        res["draft0"] = torch.tensor(d0)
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
    same = torch.equal(a1.view(torch.int32), a2.view(torch.int32))
    if not same:  # (a key only a failing run has: the golden record fails too)
        res["ckpt_restored"] = a2
        R.fail.append("checkpoint restore: the rows again differ")
    say(f"[chk] checkpoint restore: the same rows again bitwise {same}" + ("" if same else " — FAILED"))


STAGES = {"long": st_long, "c1": st_c1, "c2": st_c2, "dec": st_dec, "r5": st_r5, "r16": st_r16, "draft": st_draft,
          "copy": st_copy, "sampled": st_sampled, "ckpt": st_ckpt}
for st in (H.stages(a, S) if hook("stages") else list(STAGES)):
    (STAGES[st] if isinstance(st, str) else st)(R)
E.close()

if R0:
    save()
    say(f"[chk] saved {a.out}/{a.label}.pt (patches: {os.environ.get(PATCHES, 'defaults')[:60]}…): " +
        " · ".join(f"{k} {tuple(v.shape)}" for k, v in res.items()))
    for f in R.fail:
        say(f"[chk] FAILED in this run: {f}")
    bad = len(R.fail)
    if a.cmp:
        ref = torch.load(a.cmp)
        if hook("comparable") and not H.comparable(res, ref, a.cmp, say):
            sys.exit(1)
        for k in ref:
            if k not in res:
                bad += 1
                say(f"[chk] {k}: MISSING (in {a.cmp}, not in this run)")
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
    if bad:
        if not a.cmp:
            say(f"[chk] {bad} check(s) FAILED")
        sys.exit(1)
