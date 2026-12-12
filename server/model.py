"""ERNIE-5.5-Flash's part of the server process (server/main.py and engine/tests read it; the rest of server/ is
model-independent, docs/iface.md §2). Import has no side effects, stdlib only."""

# the banner's engine name
NAME = "baidu/ERNIE-5.5-Flash-Preview"

# the model's positions (YaRN factor 16 × 65,536); server.context must be within it
MAX_CONTEXT = 1048576

# ranks the engine builds for (its kernels split by two: vocabulary halves, the DSA position split, column halves)
WORLDS = (2,)

# DSpark (the checkpoint's bundled draft, model.mtp.*): drafts a round — the block: decode.drafts (serve.model.toml;
# 0.7.0's decode.block), 1 … 15 in the engine, default 7 (DRAFTS: also the tests'); every slot verifies up to
# drafts + 1 rows a round. Near a slot's end the engine drafts fewer (its binding: max(1, min(block, ctx − position))).
DRAFTS = 7
DRAFTS_RANGE = (1, 15)
DRAFTER = "dspark"

# rows of one sequence in one verify step at most: a copy round's (decode.copy_rows ≤ 64; a DSpark round's ≤ 16)
VERIFY_ROWS = 64

# a sampling sequence's drafts are drawn from the draft's distribution (spec_accept / P016 block_verify on the rows
# they were drawn from)
PROB_DRAFTS = True

# no engine calls between init and draft_init
INIT_CALLS = ()

# tests (engine/tests: ext.prompts): tools/ref/prompts.py writes prompts.json — its v3 place (0.7.0's tests' default)
PROMPTS_FALLBACK = "/work/results/ref/v3/prompts.json"
# tests (engine/tests/conc_prof.py): the draft's passes have no chk points of their own; the template thinks
DRAFT_PREFIXES = ()
CHAT_THINKING = True
# tests (engine/tests/step_prof.py's group profile, group_prof.py): the stage groups by stage name prefix (model.cc chk
# names, the first match) and the prefill lanes variable --lanes sets (E55_LANES: P075 lanes per part; 1 = one lane)
# (the op tables' collectives: their stages are "<op> coll" — model/layer.cc)
PROF_GROUPS = [("collectives", ("comm_", "embed coll", "hca.a coll", "hca.b coll", "hca.core coll", "dsa.a coll",
                                "dsa.b coll", "dsa.sel coll", "dsa.core coll", "dense coll", "dense.tp coll", "moe.a coll",
                                "moe.ex coll", "shared coll")),
               ("attention", ("hca_", "dsa_", "vha_", "mul_bf16", "sigmoid")), ("FP8 GEMM", ("f8_forward", "act")),
               ("bf16 GEMM", ("lin_forward",)), ("MoE", ("moe_",)),
               ("mHC", ("mhc_",)), ("norms / FFN act", ("rmsnorm", "situ", "add_bf16")),
               ("head / logits", ("hc_head", "lm_head", "logits"))]
LANES_ENV = "LANES"

# P805 verify_joint (decode.verify = "cost"): ms of a DSpark round, measured 2026-11-25 on TP2 at context ≈ 9.4K: the
# verify target step by sequences B and total rows R — (R, ms) points (B = 1: step_prof --verify; B = 4: sampled rounds),
# linear in R between them and along the end segments past them — and the rest of a round (the draft's context rows,
# accept, commit, the next drafts at depth 7, the scheduler: start to start less the target step, sampled rounds at
# T 1.0 / top_p 0.95) by B. B = 8 and 16 measured too (2026-11-28); a B between two measured ones is linear between them.
ROUND_VERIFY_MS = {1: ((1, 32.0), (4, 43.3), (8, 57.1)),
                   4: ((4, 48.9), (8, 65.6), (12, 77.9), (16, 90.8), (24, 113.3), (32, 128.5)),
                   # B = 8 / 16 (0.6.0, round cost with P2705–P772 + P1012, ≈ 9.6K context)
                   8: ((8, 66.3), (16, 92.3), (24, 110.2), (32, 129.3), (48, 162.3), (64, 181.7)),
                   16: ((16, 94.8), (32, 133.3), (48, 160.4), (64, 184.2), (96, 231.0), (128, 255.8))}
ROUND_REST_MS = ((1, 5.9), (4, 11.0), (8, 17.0), (16, 26.6))


def _lerp(pts, x):
    """y at x on the polyline through pts ((x, y), … by x), extended along its end segments"""
    if len(pts) == 1:
        return pts[0][1]
    i = 1
    while i < len(pts) - 1 and x > pts[i][0]:
        i += 1
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def round_cost(slots, rmax, verify=None, rest=None):
    """ms of a DSpark round for B = 1 … slots sequences and R = 0 … rmax verify rows, flattened [B][R] (the engine's
    spec_round_cost; R < B cannot happen: ms(B, B) there)"""
    verify, rest = verify or ROUND_VERIFY_MS, rest or ROUND_REST_MS
    bs, out = sorted(verify), []
    for B in range(1, slots + 1):
        lo = max([b for b in bs if b <= B], default=bs[0])
        hi = min([b for b in bs if b >= B], default=bs[-1])
        w = 0.0 if hi == lo else (B - lo) / (hi - lo)
        e = _lerp(sorted(rest), B)
        for R in range(rmax + 1):
            r = max(R, B)
            out.append((1 - w) * _lerp(verify[lo], r) + w * _lerp(verify[hi], r) + e)
    return out


def draft_args(S):
    """draft_init's args (the engine binding, engine/tests/bind/engine.cpp): block, the verify gate and P805's tables —
    0.7.0's scheduler settings. decode.verify "cost" (P805): the round cost table and B = 1's by verified drafts, gate
    −1 (the engine chooses the round's lengths together); "gate" (P803): decode.gate a sequence. S None (tests,
    engine/tests/ext.after_init): the block only — every draft verified (gate 0), no tables."""
    if S is None:
        return {"block": DRAFTS, "gate": 0.0}
    dc, slots = S["decode"], S["server"]["slots"]
    n = dc.get("drafts", DRAFTS)  # the block (decode.drafts)
    if dc["verify"] not in ("cost", "gate"):
        raise ValueError(f"decode.verify must be \"cost\" or \"gate\", got {dc['verify']!r}")
    if dc["verify"] == "gate":
        return {"block": n, "gate": float(dc["gate"])}
    # (decode.copy_shared: a shared round's copies reach the logit rows — max(slots × (drafts + 1), copy_rows))
    rmax = max(slots * (n + 1), dc["copy_rows"] if dc.get("copy") and dc.get("copy_shared") else 0)
    tab = round_cost(slots, rmax)
    return {"block": n, "gate": -1.0, "round_cost": tab, "rmax": rmax, "cost": tab[1:n + 2]}


def verify_note(S):
    """the start line's words for how a round's drafts are verified (main.py): decode.verify "cost" — P805 chooses the
    round's lengths together by the cost table; "gate" — P803, each sequence by decode.gate"""
    dc = S["decode"]
    return ("verify lengths by cost (P805)" if dc["verify"] == "cost"
            else f"verify gate {float(dc['gate'])} a sequence (P803)")

def init_extra(S):
    """init's cfg.extra: none."""
    return {}


# memory per rank (the start check in main.py). A rank takes ENGINE_GIB (measured 2026-11-24, mem_report.py at 4 slots
# × 64K, chunk 4096, DSpark: MemFree drop over init + dspark_init + the first steps, 88.4 GiB on the larger rank, less
# those slots' 1.2 GiB of caches) + 1.5 GiB per 4096 chunk rows above 4096 (estimate: activations / FFN scratch)
ENGINE_GIB = 87.2
CHUNK_GIB = 1.5
# a token on one rank: 6 DSA caches × (656 + 68) B / 2 (split by position between the ranks) + 37 HCA compressed rows
# × 584 B / 128
TOKEN_BYTES = 6 * 724 / 2 + 37 * 584 / 128
# a slot's fixed state on one rank: 37 × (the 128-row window + the compressor's 128 × 1024 fp32 state)
SLOT_BYTES = 37 * (128 * 584 + 128 * 4096)
# tools/tensor_table.py blocks
MEM_GROUPS = [("experts", ("expert",)), ("hca", ("hca",)), ("dsa + indexer", ("dsa", "dsa_indexer")),
              ("shared + router + moe_proj + dense", ("shared", "router", "moe_proj", "dense")), ("mhc", ("hc",)),
              ("embed + lm_head + head", ("embed", "lm_head", "head")),
              ("draft", ("mtp", "mtp_hca", "mtp_dsa", "mtp_hc", "mtp_expert", "mtp_shared", "mtp_router",
                         "mtp_moe_proj", "mtp_dense"))]

# no other weight sets
VARIANTS = {}
SHARED = {}
# MemAvailable (GiB) a node needs before a start (./start.sh check): the rank's weights + a working KV pool
NEED_MEM_GIB = 100
WEIGHT_GLOBS = ("*.safetensors",)


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows."""
    return ENGINE_GIB + max(0, chunk - 4096) * CHUNK_GIB / 4096


# checks/server_check.py: text only; no off switch of the template's own beyond the common ones (enable_thinking false,
# reasoning_effort none); a next turn reads the first prompt again but its last row (the template writes an earlier
# reply without its reasoning)
MEDIA = ()
IMAGE_ROWS = 0
THINK_OFF = ()
REUSE_SHORT = 1
