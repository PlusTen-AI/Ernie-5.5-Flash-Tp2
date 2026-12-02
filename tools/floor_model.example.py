"""floor model block — the model-specific part of tools/floor.py. Copy to tools/floor_model.py and fill it in for the
engine's model; floor.py itself stays as is. Everything here is a placeholder for a generic MoE model with a dense
first layer, GQA attention and an MTP-style draft: replace the names, counts and sizes with the model's own (from its
config, docs/model.md, the tensor table's blocks, the engine's collective calls and step_prof's part names).

Hooks floor.py reads:
  NAME, STAGES                  label; stage order of the printed table (= step_prof's groups)
  TOP_K                         routed experts a token
  DRAFT_ROWS                    rows a sequence of the draft's main pass (default rows of draft uses)
  PARTS, DRAFT_STAGE            step_prof part name → stage (verify lines); the stage of every drafting part
  uses(row)                     a table row → list of uses (below)
  distinct_experts(m, B, E, k)  optional: expected distinct experts a layer for B sequences of m rows (below: the
                                measured DISTINCT table, else independent uniform routing)
  extra(step, M, B, ctx)        cache / attention / collective terms a rank, beyond the table's weights
A use: dict(step "verify" | "draft" (default verify), stage, kind "w" weight read once a pass (default) | "x" routed
expert (needs expert=(layer, id)) | "g" gathered rows (per_token rows a token), reps (times the pass reads it, default
1), rows ("M" = the verify rows a sequence, or a number a sequence), scale (bytes factor, e.g. a lower-bit copy the
engine reads instead))."""
import re

NAME = "example-moe"
STAGES = ["linears", "moe experts", "attention", "collectives", "norms", "head", "drafting"]
TOP_K = 8                  # placeholder: routed experts a token
DRAFT_ROWS = 1             # placeholder: one MTP row a sequence a draft step
N_DRAFT = 3                # placeholder: draft steps a round
LAYERS, KV_HEADS, HEAD_DIM = 48, 8, 128   # placeholder attention shape
KV_ROW = 2 * KV_HEADS * HEAD_DIM * 2      # K + V, bf16, a token a layer (all heads)
H, VOCAB = 4096, 151936                   # placeholder hidden size, vocabulary
TP = 2

# step_prof part names → stage (the names the engine's stage marks print)
PARTS = {"qkv": "linears", "o proj": "linears", "router": "linears", "shared": "linears", "dense mlp": "linears",
         "experts": "moe experts", "attn core": "attention", "attn ar": "collectives", "moe ar": "collectives",
         "norms": "norms", "head + lm_head": "head"}
DRAFT_STAGE = "drafting"

VERIFY_STAGE = {"attn": "linears", "dense": "linears", "router": "linears", "shared": "linears", "norm": "norms",
                "lm_head": "head"}


def uses(r):
    b, part = r["block"], r["part"]
    if b == "vit":
        return []
    if b == "expert":  # part like experts.<id>.<proj>
        return [dict(stage="moe experts", kind="x", expert=(r["layer"], int(re.match(r"experts\.(\d+)\.", part).group(1))))]
    if b == "embed":
        return [dict(stage="norms", kind="g"), dict(step="draft", stage="drafting", kind="g", reps=N_DRAFT)]
    if b == "lm_head":  # the draft steps reuse the target head
        return [dict(stage="head"), dict(step="draft", stage="drafting", reps=N_DRAFT)]
    if b.startswith("draft"):
        return [dict(step="draft", stage="drafting", reps=N_DRAFT)]
    if b in VERIFY_STAGE:
        return [dict(stage=VERIFY_STAGE[b])]
    raise SystemExit(f"[floor] {r['name']}: block {b} has no use")


# Measured distinct experts a layer (mean over the MoE layers) by the pass's rows T = m · B, on real text of the decode
# kind (thinking + code) at the shapes profiled (e.g. B sequences × DRAFTS + 1 rows): count the routed ids the engine's
# MoE plan holds (a test binding) or the reference dump's top-k ids. Independent uniform routing overstates it — real
# routing overlaps (one engine: ~1.5× the measured experts at 24 rows, so a floor above the measured step). Empty: the
# uniform estimate.
DISTINCT = {}  # placeholder: {1: 8.0, 6: 40.0, 24: 120.0, 64: 200.0}


def _uniform(T, E, k):
    return E * (1 - (1 - k / E) ** T)


def distinct_experts(m, B, E, k):
    """DISTINCT, linear between its points; outside them the uniform curve scaled to the nearest point"""
    T = m * B
    if not DISTINCT:
        return _uniform(T, E, k)
    xs = sorted(DISTINCT)
    if T <= xs[0] or T >= xs[-1]:
        x = xs[0] if T <= xs[0] else xs[-1]
        return min(E, DISTINCT[x] * _uniform(T, E, k) / _uniform(x, E, k))
    lo = max(x for x in xs if x <= T)
    hi = min(x for x in xs if x >= T)
    return DISTINCT[lo] if hi == lo else DISTINCT[lo] + (DISTINCT[hi] - DISTINCT[lo]) * (T - lo) / (hi - lo)


def extra(step, M, B, ctx):
    """per rank: KV bytes at the context (heads split over TP), attention FLOPs, the step's collectives"""
    out = []
    if step == "verify":
        T = M * B
        out.append(dict(stage="attention", what="KV rows", bytes=LAYERS * B * (ctx + M) * KV_ROW / TP,
                        flops=LAYERS * T * (ctx + M) * 2 * 2 * (32 // TP) * HEAD_DIM))  # placeholder 32 q heads
        for what, n, per_row in [("attn ar", LAYERS, H * 2), ("moe ar", LAYERS, H * 2)]:
            out.append(dict(stage="collectives", what=what, calls=n, link=n * T * per_row))
        out.append(dict(stage="head", what="logits gather", calls=1, link=T * VOCAB // TP * 4))
    else:
        out.append(dict(stage="drafting", what="draft KV + collectives", bytes=N_DRAFT * B * ctx * KV_ROW / TP,
                        calls=N_DRAFT * 3, link=N_DRAFT * B * (2 * H * 2 + VOCAB // TP * 4)))
    return out
