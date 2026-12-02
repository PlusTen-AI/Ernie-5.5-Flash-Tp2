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
  dsp    (--dspark) after dspark_init, slots 0 / 1 reset: one 2601-row step of both (1500 + 1101 rows: lanes, the last
         one odd; 10 logit rows around the lane / sequence bounds), then greedy drafts + confidences (depth 7) at both
         anchors — the draft's context rows of that step
No drafter at init (cfg.draft None, no draft_init): the common draft / copy / sampled / ckpt stages are not run.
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


def args(ap):
    ap.add_argument("--long", choices=["one", "chunks"], required=True)
    ap.add_argument("--dspark", action="store_true", help="also the dsp stage (after the others)")
    ap.add_argument("--wide", action="store_true", help="16 slots / 128 logit rows and the w64 / w128 stages (both runs)")
    ap.add_argument("--w32", action="store_true", help="with --wide: first a w32 stage (4 sequences × 8 rows: B = 4)")
    ap.add_argument("--pf", choices=["off", "on"], default="off", help="the prefill-rule patches held at this state")
    ap.set_defaults(prompts="/work/results/ref/v3/prompts.json")


def patches(a, cur):
    """E55_PATCHES with the prefill-rule patches forced to --pf (before the engine reads it: its first patch lookup)"""
    return pf_rule.env(a.pf == "on", PF, cur or "")


def loaded(E, a, say):
    import os
    import torch
    st = [int(E.patch_on(n)) for n in PF]
    if st != [int(a.pf == "on")] * len(PF):
        raise SystemExit(f"[chk] prefill-rule patches {PF} are {st}, not --pf {a.pf}")
    say(f"[chk] prefill-rule patches {PF} held {a.pf} · E55_PATCHES={os.environ['E55_PATCHES']}")
    return {"pf_state": torch.tensor(st, dtype=torch.int32)}


def shape(a):
    return {"slots": 16 if a.wide else 2, "ctx": LONG + 64, "logit_rows": 128 if a.wide else 16, "draft": False,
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
    E, T0, T1, res = R.E, R.T0, R.T1, R.res
    E.draft_init("dspark", {"block": 7})  # (DSpark made; no cost tables, no pool)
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


def stages(a, S):
    return ["long", "c1", "c2", "dec", "r5", "r16"] + ([wide] if a.wide else []) + ([dsp] if a.dspark else [])


def comparable(res, ref, path, say):
    """--cmp: only a file of the same prefill-rule state (older files without pf_state: all off then)"""
    import torch
    theirs = ref.get("pf_state", torch.zeros(len(PF), dtype=torch.int32))
    if not torch.equal(theirs, res["pf_state"]):
        say(f"[chk] NOT COMPARED: prefill-rule patches {PF} were {theirs.tolist()} in {path}, "
            f"{res['pf_state'].tolist()} here — every stage after a prefill differs by the prefill rule, not bitwise; "
            f"run both with the same --pf (those patches pass gate.py --pf both and pf_check.py instead)")
        return False
    if "pf_state" not in ref:
        say(f"[chk] {path} has no pf_state: taken as all off")
    return True
