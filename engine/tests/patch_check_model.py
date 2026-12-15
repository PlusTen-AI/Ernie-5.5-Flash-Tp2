"""ERNIE's part of engine/tests/patch_check.py (its hook, docs/iface.md §2). Same calls in every run except the long
prefill of slot 0 (--long one: one 16384-row step; chunks: four 4096-row steps). The common stages at ERNIE's sizes:
  long   slot 0: 16384 positions (logits of 16 rows around the lane / part bounds)
  c1     slot 1: a 4096-row chunk (8 rows around the 1024-row lane bounds)
  c2     slot 1: a 3000-row chunk on top (8 rows around its lane bounds 768 / 1536 / 2240)
  dec    slot 1: 12 greedy decode steps through step() (logits), then 4 through run() (greedy; P800 when on) → tokens
  r5     slot 1: one 5-row step, all logits · r16: slot 1 (10 rows) + slot 0 (6 rows) in one 16-row step, all logits
and its own:
  w64    (--wide: 16 slots, 128 logit rows) slots 2 … 15 prefilled (600 + 211·s tokens each), then a verify-shaped step
         of 8 sequences × 8 rows (slots 0 … 7, all logits: B = 8 at block 7)
  w32    (--wide --w32) first the same over slots 0 … 3: 32 rows (B = 4; the later stages' positions move by 8)
  w128   the same over all 16 slots: 128 rows (B = 16) — the mid-M decode kernels (P2705 – P772, P1012) and their bases
  draft  the common stages with the drafter made at init as the server makes it (cfg.draft {dspark, 7}, then
  copy   draft_init(dspark, draft_args(None)): block 7, gate 0): greedy spec_begin + 3 rounds on slot 1, draft_at on
  sampled slot 0 (its drafts; the binding's confidences are not saved), a copy round + two rounds (P168), rounds on
  ckpt   slot 0 at T 0.9, P146's checkpoint restored and the same rows again (bitwise in the run, or it fails)
  dsp    (--dspark) slots 0 / 1 reset: one 2601-row step of both (1500 + 1101 rows: lanes, the last one odd; 10 logit
         rows around the lane / sequence bounds), then greedy drafts + confidences (depth 7) at both anchors — the
         draft's context rows of that step
--base keeps the drafting patches that are not bitwise against their off state by design on in both runs (KEEP below);
their state is saved (keep_state) and --cmp refuses a file whose state differs.
Step kinds as the server's (iface 1, server/iface.py; the binding's kind table): long, c1, c2 and dsp's step are LAST
(prefill kernels), the --wide fills PROMPT; dec and its run() DECODE; r5, r16, w32, w64, w128 VERIFY (verify-shaped
steps on the decode kernels); the drafts decode steps.
Prefill-rule patches (pf_rule.py, rule of 2026-11-28: their own accumulation order, not the base's bits) cannot be
checked here. --pf off (default) | on forces all of them to that state in this run, after E55_PATCHES (the last token
wins), and saves the state with the stages (pf_state): --cmp refuses a file whose prefill-rule state differs (every
stage after a prefill differs then). So a run compares the other patches bitwise with the prefill-rule kernels held
off, or held on (--pf on in both runs: also the prefill-rule kernels' own chunk-size invariance, --long one vs chunks);
the prefill-rule patches themselves pass engine/tests/gate.py --pf both (the reference at the noise floor) and
engine/tests/pf_check.py (determinism, chunk / checkpoint invariance, decode kind untouched) instead."""
import iface
import pf_rule

PF = pf_rule.names()
LONG = 16384
# on in the base too — not bitwise against their off state by design (the drafting stages):
KEEP = (
    "block_verify",  # P016: the same distribution, other sampled tokens
    "copy_draft",    # P168: the copy round exists only with it
    "draft_lm4",     # P801: the drafts' head copy (other drafts, the same accepted text)
    "markov8",       # P3100: the Markov bias's MXFP8 copy (other drafts, the same accepted text)
)


def args(ap):
    ap.add_argument("--long", choices=["one", "chunks"], required=True)
    ap.add_argument("--dspark", action="store_true", help="also the dsp stage (after the others)")
    ap.add_argument("--wide", action="store_true", help="16 slots / 128 logit rows and the w64 / w128 stages (both runs)")
    ap.add_argument("--w32", action="store_true", help="with --wide: first a w32 stage (4 sequences × 8 rows: B = 4)")
    ap.add_argument("--pf", choices=["off", "on"], default="off", help="the prefill-rule patches held at this state")
    ap.set_defaults(prompts="/work/results/ref/v3/prompts.json")


def patches(a, cur):
    """E55_PATCHES with the prefill-rule patches forced to --pf (before the engine reads it: its first patch lookup);
    --base: KEEP on as well"""
    v = pf_rule.env(a.pf == "on", PF, cur or "")
    return ",".join([v] + ["+" + n for n in KEEP]).strip(",") if a.base else v


def loaded(E, a, say):
    import os
    import torch
    st = [int(E.patch_on(n)) for n in PF]
    if st != [int(a.pf == "on")] * len(PF):
        raise SystemExit(f"[chk] prefill-rule patches {PF} are {st}, not --pf {a.pf}")
    ks = [int(E.patch_on(n)) for n in KEEP]
    if ks != [1] * len(KEEP):
        raise SystemExit(f"[chk] the by-design drafting patches {KEEP} are {ks}: they must be on in both runs")
    say(f"[chk] prefill-rule patches {PF} held {a.pf} · by-design ones held on: {', '.join(KEEP)} · "
        f"E55_PATCHES={os.environ['E55_PATCHES']}")
    return {"pf_state": torch.tensor(st, dtype=torch.int32), "keep_state": torch.tensor(ks, dtype=torch.int32)}


def shape(a):
    return {"slots": 16 if a.wide else 2, "ctx": LONG + 64, "logit_rows": 128 if a.wide else 16, "draft": True,
            "long": LONG, "long_chunk": 4096 if a.long == "chunks" else 0,
            "long_rows": [0, 1, 2047, 2048, 4095, 4096, 6143, 6144, 8191, 8192, 10239, 10240, 12287, 12288, 16382, 16383],
            "c2": 3000, "c1_rows": [0, 1023, 1024, 2047, 2048, 3071, 3072, 4095],
            "c2_rows": [0, 767, 768, 1535, 1536, 2239, 2240, 2999], "verify": iface.VERIFY}


def wide(R):
    """verify-shaped steps of 4 (--w32), 8 and 16 sequences × 8 rows (decode kind), every sequence at its own position"""
    E, T0, T1 = R.E, R.T0, R.T1
    hist = {0: LONG + 6, 1: R.p}
    for sl in range(2, 16):
        n = 600 + 211 * sl
        src = (T0 if sl % 2 else T1)[sl * 101:sl * 101 + n + 16]
        E.reset(sl)
        E.fill(iface.PROMPT, src[:n], list(range(n)), [sl], [0, n], [])
        hist[sl] = n
    for B in ((4,) if R.a.w32 else ()) + (8, 16):
        ids, pos, ss = [], [], [0]
        for sl in range(B):
            h0 = hist[sl]
            ids += (T0 if sl % 2 else T1)[(h0 + 37 * sl) % 6000:(h0 + 37 * sl) % 6000 + 8]
            pos += list(range(h0, h0 + 8))
            ss.append(ss[-1] + 8)
            hist[sl] = h0 + 8
        R.res[f"w{8 * B}"] = E.step(iface.VERIFY, ids, pos, list(range(B)), ss, True).cpu()
    R.say(f"[chk] wide done ({'w32, ' if R.a.w32 else ''}w64, w128)")


def dsp(R):
    """DSpark: one 2601-row step of slots 0 / 1, then drafts + confidences at both anchors"""
    import torch
    E, T0, T1, res = R.E, R.T0, R.T1, R.res  # (DSpark made at init: ext.after_init's draft_init)
    E.reset(0)
    E.reset(1)
    n0, n1 = 1500, 1101
    res["dsp"] = E.step(iface.LAST, T0[:n0] + T1[:n1], list(range(n0)) + list(range(n1)), [0, 1], [0, n0, n0 + n1],
                        False, [0, 639, 640, 1279, 1280, 1499, 1500, 1919, 1920, 2600]).cpu()
    for sl, (seq, n) in enumerate([(T0, n0), (T1, n1)]):
        dr, cf = E.draft_at(sl, seq[n], n, 7)
        res[f"dsp_draft{sl}"] = torch.tensor(dr)
        res[f"dsp_conf{sl}"] = torch.tensor([cf], dtype=torch.float32)
    R.say(f"[chk] dsp drafts {res['dsp_draft0'].tolist()} · {res['dsp_draft1'].tolist()}")


def draft_wide(R):
    """the common draft stage (patch_check.py st_draft: the same calls, keys and line) after wide, on the slots' own last
    rows of w128 (the last step): slot 1's first token from its row 15, slot 0's drafts at its history with its greedy
    token from row 7 — wide took slot 0 on from LONG + 6, st_draft's anchor"""
    import torch
    E, res = R.E, R.res
    out = [E.spec_begin(1, 0.0, 7, 15, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    for _ in range(3):
        out += E.spec_round([1], True, [])[0]
    res["draft_tokens"] = torch.tensor(out)
    res["draft_logits"] = E.spec_logits().cpu()
    res["draft0"] = torch.tensor(E.draft_at(0, int(res["w128"][7].argmax()), E.history(0))[0])
    R.say(f"[chk] draft tokens {out} · drafts at slot 0 {res['draft0'].tolist()}")


def stages(a, S):
    # --wide: wide right after r16 (the golden's order) — its steps continue slot 0 at LONG + 6 and slot 1 where r16
    # left it, while the common draft / copy / sampled / ckpt stages move them on (before them, every --wide run
    # stopped: "slot 0 continues at 16390, history is 16395"); the draft stage then as draft_wide (st_draft's slot-0
    # anchor is LONG + 6)
    if a.wide:
        return (["long", "c1", "c2", "dec", "r5", "r16", wide, draft_wide, "copy", "sampled", "ckpt"] +
                ([dsp] if a.dspark else []))
    return ["long", "c1", "c2", "dec", "r5", "r16", "draft", "copy", "sampled", "ckpt"] + ([dsp] if a.dspark else [])


def comparable(res, ref, path, say):
    """--cmp: only a file of the same prefill-rule state (older files without pf_state: all off then) and the same
    by-design drafting state"""
    import torch
    theirs = ref.get("keep_state")
    if theirs is None or not torch.equal(theirs, res["keep_state"]):
        say(f"[chk] NOT COMPARED: the by-design drafting patches {KEEP} were "
            f"{None if theirs is None else theirs.tolist()} in {path}, {res['keep_state'].tolist()} here")
        return False
    theirs = ref.get("pf_state", torch.zeros(len(PF), dtype=torch.int32))
    if not torch.equal(theirs, res["pf_state"]):
        say(f"[chk] NOT COMPARED: prefill-rule patches {PF} were {theirs.tolist()} in {path}, "
            f"{res['pf_state'].tolist()} here — every stage after a prefill differs by the prefill rule, not bitwise; "
            f"run both with the same --pf (those patches pass gate.py --pf both and pf_check.py instead)")
        return False
    if "pf_state" not in ref:
        say(f"[chk] {path} has no pf_state: taken as all off")
    return True
