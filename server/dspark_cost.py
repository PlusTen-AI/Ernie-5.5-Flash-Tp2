"""P805 verify_joint's round-cost table (decode.verify = "cost") for a model whose server/model.py draft_args gives the
engine one (DSpark: Ergo, ERNIE): ms of a draft round by sequences B and verify rows R — measured (R, ms) points per B,
linear between them and along the end segments past them, a B between two measured ones linear between them — plus the
rest of a round (context rows, accept, commit, the next drafts) by B. Stdlib only, no side effects (server/model.py and
the engine tests import it with server/ on the path)."""


def lerp(pts, x):
    """y at x on the polyline through pts ((x, y), … by x), extended along its end segments"""
    if len(pts) == 1:
        return pts[0][1]
    i = 1
    while i < len(pts) - 1 and x > pts[i][0]:
        i += 1
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def round_cost(slots, rmax, verify, rest):
    """ms of a round for B = 1 … slots sequences and R = 0 … rmax verify rows, flattened [B][R] (the engine's
    spec_round_cost; R < B cannot happen: ms(B, B) there). verify: {B: ((R, ms), …)}, rest: ((B, ms), …)"""
    bs, out = sorted(verify), []
    for B in range(1, slots + 1):
        lo = max([b for b in bs if b <= B], default=bs[0])
        hi = min([b for b in bs if b >= B], default=bs[-1])
        w = 0.0 if hi == lo else (B - lo) / (hi - lo)
        e = lerp(sorted(rest), B)
        for R in range(rmax + 1):
            r = max(R, B)
            out.append((1 - w) * lerp(verify[lo], r) + w * lerp(verify[hi], r) + e)
    return out


def rmax_of(slots, drafts, copy_rows=0):
    """the table's verify rows at most: every slot's drafts + 1 — or a shared round's copies when the model lets them
    reach the logit rows (MODEL: copy_rows, 0 none — ERNIE's decode.copy_shared)"""
    return max(slots * (drafts + 1), copy_rows)


def check_verify(v):
    """decode.verify is "cost" or "gate" (ValueError else)"""
    if v not in ("cost", "gate"):
        raise ValueError(f"decode.verify must be \"cost\" or \"gate\", got {v!r}")


def verify_note(v, gate):
    """the start line's words for how a round's drafts are verified: "cost" — P805 chooses the round's lengths together
    by the cost table; "gate" — P803, each sequence by decode.gate"""
    return "verify lengths by cost (P805)" if v == "cost" else f"verify gate {float(gate)} a sequence (P803)"
