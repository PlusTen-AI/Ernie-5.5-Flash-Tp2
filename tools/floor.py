#!/usr/bin/env python3
"""floor.py — per-stage floor of a decode / verify step and of a drafting pass (TP = --world, per rank), from the loader's
tensor table and a step shape; optionally next to the stages step_prof measured. Stdlib only, no GPU.

  python3 tools/floor.py --table /work/cache/table.tsv [--model-block tools/floor_model.py]
      [--rows 1,4,6] [--seqs 4] [--ctx 8192] [--world 2] [--prof <file with step_prof output>]
      [--bw 273] [--tflops 90] [--link 20] [--lat 8] [--detail]

  --rows   verify widths M of one sequence (B = 1), one table each
  --seqs   B values: B sequences × --conc-rows (default 6) rows each, one table each
  --ctx    each sequence's context (tokens before the step)
  --prof   read step_prof's printed lines ("[prof] verify N rows @ P: … parts (…): name ms · …", "[prof] drafting
           (N drafts) @ P … parts (…): …" and the older "[prof] <Draft> drafting …", conc mode's "[parts] B n <label>
           verify (synchronized, R rows, …): groups || name ms · …" and "[parts] B n <label> drafting (…): …";
           anywhere in the file, e.g. pasted into a .md): floors for exactly those shapes (--rows / --seqs ignored;
           conc lines take --ctx), and the measured ms per stage beside them. Measured parts are synchronized per
           stage (~tens of µs each), so a stage made of many tiny parts reads high; the wall ratio is the honest one.
  --detail every use (block / stage) with its bytes, instead of the stages only

Per rank and stage: bytes read from DRAM, tensor-core FLOPs, collective calls and the bytes each rank sends; then
  floor ms = max(bytes / --bw, FLOPs / --tflops) + calls × --lat + sent bytes / --link
(memory and compute overlap inside a stage; collectives sit serially between kernels at decode sizes). The step floor
is the stage sum. A rank's bytes follow the table's tp rule; the larger rank is shown (the step waits for it).
  weights        read once per pass (a draft pass that repeats a weight n times reads it n times: no L2 reuse at
                 these sizes); FLOPs 2 × rows × elements
  routed experts the expected number of distinct experts touched by the pass's rows (model block: distinct_experts,
                 default independent uniform routing E·(1 − (1 − k/E)^T)) × the mean expert bytes of that layer
  gathered rows  table rows looked up per token (embedding, hashed tables): rows × row bytes
  model extras   the model block's extra(): KV / indexer cache bytes at the context, attention FLOPs, collectives
Not counted: activations (at decode sizes they live in L2), KV writes, launch / host time.

Hardware (GB10, one node; override per run):
  --bw 273      LPDDR5X peak, GB/s (streaming kernels measure 220–237 GB/s, so a well-tuned stage sits near 1.2×)
  --tflops 90   dense fp16 / bf16 mma.sync rate, measured elsewhere at ~81–90 TFLOPS per node (not re-measured here)
  --link 20     GB/s a rank sends over the two CX7 rails (assumed; large all-reduces measured 14–17 GB/s alone)
  --lat 8       µs per small collective call (RDMA one-shot: ~2 µs GPU → doorbell, 4–6 µs to the peer's GPU, ~1 µs to
                the next kernel; measured with the transport's probe)
The model-specific part (which tensors are which stage, routing top-k, cache bytes per token, the collectives of a
step, step_prof's part names) is the model block: tools/floor_model.py (copy tools/floor_model.example.py)."""
import argparse
import collections
import importlib.util
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
FLOAT = {"BF16", "F16", "F32", "F64", "F8_E4M3", "F8_E5M2"}


WORLD = 2  # ranks (--world)

def load_block(path):
    spec = importlib.util.spec_from_file_location("floor_model", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_table(path):
    rows = []
    with open(path) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for ln in f:
            r = dict(zip(hdr, ln.rstrip("\n").split("\t")))
            r["dims"] = [int(x) for x in r["shape"].split("x")] if r["shape"] != "-" else []
            r["nbytes"] = int(r["nbytes"])
            rows.append(r)
    return rows


def rank_bytes(r, rk):
    """bytes rank rk holds of this tensor, by the table's tp rule (the loader's grammar: rep · skip · own:k · d<k> (col,
    row) · heads:G:<n><r|s>,… · rng:a,b,c · seg:a,b,… · csf:<rule> — counted at the stored size)"""
    tp, d, n = r["tp"], r["dims"], r["nbytes"]
    if tp.startswith("csf:"):
        tp = tp[4:]
    if tp == "skip":
        return 0
    if tp == "rep":
        return n
    if tp.startswith("own:"):
        return n if int(tp[4:]) == rk else 0
    if re.fullmatch(r"d\d", tp) or tp in ("col", "row") or tp.startswith("seg:"):
        return n // WORLD
    if tp.startswith("heads:"):
        _, g, fl = tp.split(":")
        g, fl = int(g), [(int(x[:-1]), x[-1]) for x in fl.split(",")]
        return sum(k * (g if s == "r" else g // WORLD) for k, s in fl) * (n // d[0])
    if tp.startswith("rng:"):
        a = [int(x) for x in tp[4:].split(",")]
        return (a[rk + 1] - a[rk]) * (n // d[0])
    raise SystemExit(f"[floor] {r['name']}: unknown tp rule {tp}")


def elements(r):
    """weight elements a row of activations meets (whole tensor): an EXL3 trellis [in/16, out/16, 16K] → in · out; a
    float matrix → its size; vectors, integer tables → 0"""
    d = r["dims"]
    if r["name"].endswith(".trellis") and r.get("lin", "-") != "-" and len(d) == 3:
        return d[0] * 16 * d[1] * 16
    if r["dtype"] in FLOAT and len(d) >= 2:
        return math.prod(d)
    return 0


def uniform_distinct(T, E, k):
    return E * (1 - (1 - k / E) ** T)


class Acc:
    """per-stage sums for one rank"""

    def __init__(self):
        self.s = collections.defaultdict(lambda: dict(bytes=0.0, flops=0.0, calls=0.0, link=0.0))
        self.detail = collections.defaultdict(float)  # (stage, what) → bytes

    def add(self, stage, what="", **kv):
        for k, v in kv.items():
            self.s[stage][k] += v
        if kv.get("bytes"):
            self.detail[(stage, what)] += kv["bytes"]


def norm_use(u, step, mb):
    u = dict(u)
    u.setdefault("step", "verify")
    u.setdefault("kind", "w")
    u.setdefault("reps", 1.0)
    u.setdefault("scale", 1.0)
    u.setdefault("rows", "M" if u["step"] == "verify" else getattr(mb, "DRAFT_ROWS", 1))
    u.setdefault("per_token", 1)
    return u if u["step"] == step else None


def pass_floor(mb, table, step, M, B, ctx):
    """→ {stage: dict(bytes, flops, calls, link)} of the larger rank, and the per-use detail"""
    per_rank = []
    for rk in range(WORLD):
        A = Acc()
        experts = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0, None]))
        for r in table:
            for u in mb.uses(r):
                u = norm_use(u, step, mb)
                if u is None:
                    continue
                rows = (M if u["rows"] == "M" else u["rows"]) * B  # rows of this pass (all sequences)
                b = rank_bytes(r, rk) * u["scale"]
                frac = rank_bytes(r, rk) / r["nbytes"] if r["nbytes"] else 0.0
                el = elements(r) * frac * u["scale"]
                if u["kind"] == "w":
                    A.add(u["stage"], r["block"], bytes=b * u["reps"], flops=2 * rows * el * u["reps"])
                elif u["kind"] == "g":
                    A.add(u["stage"], r["block"], bytes=rows * u["per_token"] * (r["nbytes"] / r["dims"][0]) * u["reps"])
                elif u["kind"] == "x":  # routed expert: grouped per (layer, expert)
                    lay, e = u["expert"]
                    ex = experts[(u["stage"], lay)][e]
                    ex[0] += b
                    ex[1] += el
                    ex[2] = rows / B  # rows per sequence of this pass
                else:
                    raise SystemExit(f"[floor] use kind {u['kind']}")
        k = mb.TOP_K
        for (stage, lay), ex in experts.items():
            E = len(ex)
            mean_b = sum(v[0] for v in ex.values()) / E
            mean_el = sum(v[1] for v in ex.values()) / E
            m = next(iter(ex.values()))[2]
            dist = getattr(mb, "distinct_experts", None)
            D = dist(m, B, E, k) if dist else uniform_distinct(m * B, E, k)
            A.add(stage, "routed experts", bytes=D * mean_b, flops=2 * m * B * k * mean_el)
        for x in mb.extra(step, M, B, ctx):
            A.add(x["stage"], x.get("what", "extra"), **{k2: x.get(k2, 0.0) for k2 in ("bytes", "flops", "calls", "link")})
        per_rank.append(A)
    stages = set().union(*(A.s for A in per_rank))
    out = {}
    for st in stages:  # the larger rank per stage
        out[st] = max((A.s[st] for A in per_rank), key=lambda v: v["bytes"] + v["link"])
    detail = collections.defaultdict(float)
    for A in per_rank:
        for k2, v in A.detail.items():
            detail[k2] = max(detail[k2], v)
    return out, detail


def stage_ms(v, a):
    mem = v["bytes"] / (a.bw * 1e9) * 1e3
    tc = v["flops"] / (a.tflops * 1e12) * 1e3
    return max(mem, tc) + v["calls"] * a.lat * 1e-3 + v["link"] / (a.link * 1e9) * 1e3, "mem" if mem >= tc else "tc"


def parse_parts(s):
    """'name 1.23 · other name 0.5' → {name: ms}"""
    out = collections.OrderedDict()
    for p in s.split(" · "):
        p = p.strip()
        m = re.match(r"(.+?)\s+(-?[\d.]+)$", p)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def read_prof(path, ctx):
    """→ list of (label, step, M, B, ctx, wall or None, {part: ms})"""
    got, seen = [], set()
    for ln in open(path):
        m = re.search(r"\[prof\] verify (\d+) rows? @ (\d+): wall ([\d.]+) ms · parts \([^)]*\): (.*)$", ln)
        if m:
            M, P = int(m.group(1)), int(m.group(2))
            got.append((f"verify M {M} × B 1 @ {P}", "verify", M, 1, P, float(m.group(3)), parse_parts(m.group(4))))
            continue
        m = re.search(r"\[prof\] (?:\S+ )?drafting[^@]*@ (\d+): wall ([\d.]+) ms · parts \([^)]*\): (.*)$", ln)
        if m:
            P = int(m.group(1))
            got.append((f"drafting B 1 @ {P}", "draft", 0, 1, P, float(m.group(2)), parse_parts(m.group(3))))
            continue
        m = re.search(r"\[parts\] B (\d+) (\S+) verify \(synchronized, ([\d.]+) rows[^)]*\): .*?\|\| (.*)$", ln)
        if m:
            B, R = int(m.group(1)), float(m.group(3))
            got.append((f"verify B {B} ({m.group(2)}, {R:.1f} rows) @ {ctx}", "verify", R / B, B, ctx, None,
                        parse_parts(m.group(4))))
            continue
        m = re.search(r"\[parts\] B (\d+) (\S+) drafting \([^)]*\): (.*)$", ln)
        if m:
            B = int(m.group(1))
            got.append((f"drafting B {B} ({m.group(2)}) @ {ctx}", "draft", 0, B, ctx, None, parse_parts(m.group(3))))
    out = []
    for g in got:  # a shape printed twice (a repeated paste): the first
        if g[0] not in seen:
            seen.add(g[0])
            out.append(g)
    return out


def measured_by_stage(mb, step, parts):
    g = collections.OrderedDict()
    for name, ms in parts.items():
        st = getattr(mb, "DRAFT_STAGE", "drafting") if step == "draft" else mb.PARTS.get(name, "other")
        g[st] = g.get(st, 0.0) + ms
    return g


def report(mb, table, a, label, step, M, B, ctx, wall=None, parts=None):
    fl, detail = pass_floor(mb, table, step, M, B, ctx)
    meas = measured_by_stage(mb, step, parts) if parts else None
    order = [s for s in mb.STAGES if s in fl or (meas and s in meas)]
    order += [s for s in list(fl) + list(meas or {}) if s not in order]
    print(f"[floor] {label} — per rank: DRAM {a.bw:g} GB/s · TC {a.tflops:g} TFLOPS · link {a.link:g} GB/s + "
          f"{a.lat:g} µs a call")
    hdr = f"  {'stage':16s} {'MB read':>8s} {'GFLOP':>7s} {'calls':>5s} {'sent MB':>7s} {'floor ms':>8s}"
    if meas is not None:
        hdr += f" {'measured':>8s} {'× floor':>7s}"
    print(hdr)
    tf = tm = 0.0
    for st in order:
        v = fl.get(st, dict(bytes=0, flops=0, calls=0, link=0))
        ms, bound = stage_ms(v, a)
        tf += ms
        line = (f"  {st:16s} {v['bytes'] / 1e6:8.1f} {v['flops'] / 1e9:7.2f} {v['calls']:5.0f} {v['link'] / 1e6:7.2f} "
                f"{ms:8.2f}" + ("" if bound == "mem" or not ms else " tc"))
        if meas is not None:
            x = meas.get(st)
            tm += x or 0.0
            line += f" {x:8.2f} {x / ms:6.2f}×" if x is not None and ms else f" {x if x is not None else '-':>8}"
        print(line)
    tot = f"  {'sum':16s} {'':8s} {'':7s} {'':5s} {'':7s} {tf:8.2f}"
    if meas is not None:
        tot += f" {tm:8.2f} {tm / tf:6.2f}×" + (f" (wall {wall:.2f} ms = {wall / tf:.2f}×)" if wall else "")
    print(tot)
    if a.detail:
        for (st, what), b in sorted(detail.items(), key=lambda x: (order.index(x[0][0]) if x[0][0] in order else 99,
                                                                   -x[1])):
            print(f"    {st:16s} {what:24s} {b / 1e6:9.2f} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default="/work/cache/table.tsv")
    ap.add_argument("--model-block", default=os.path.join(HERE, "floor_model.py"))
    ap.add_argument("--rows", default="1,4,6")
    ap.add_argument("--seqs", default="")
    ap.add_argument("--conc-rows", type=float, default=6, help="--seqs: rows per sequence")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--prof", default="")
    ap.add_argument("--bw", type=float, default=273.0)
    ap.add_argument("--tflops", type=float, default=90.0)
    ap.add_argument("--link", type=float, default=20.0)
    ap.add_argument("--lat", type=float, default=8.0)
    ap.add_argument("--world", type=int, default=2, help="ranks (the table's TP)")
    ap.add_argument("--detail", action="store_true")
    a = ap.parse_args()
    global WORLD
    WORLD = a.world
    mb = load_block(a.model_block)
    table = [r for r in read_table(a.table) if r["tp"] != "skip"]
    print(f"[floor] {getattr(mb, 'NAME', '?')}: {len(table)} tensors from {a.table} · model block {a.model_block}")
    if a.prof:
        shapes = read_prof(a.prof, a.ctx)
        if not shapes:
            raise SystemExit(f"[floor] no step_prof lines in {a.prof}")
        for label, step, M, B, ctx, wall, parts in shapes:
            report(mb, table, a, label, step, M, B, ctx, wall, parts)
        return
    for M in [int(x) for x in a.rows.split(",") if x]:
        report(mb, table, a, f"verify M {M} × B 1 @ {a.ctx}", "verify", M, 1, a.ctx)
    report(mb, table, a, f"drafting B 1 @ {a.ctx}", "draft", 0, 1, a.ctx)
    for B in [int(x) for x in a.seqs.split(",") if x]:
        report(mb, table, a, f"verify M {a.conc_rows:g} × B {B} @ {a.ctx}", "verify", a.conc_rows, B, a.ctx)
        report(mb, table, a, f"drafting B {B} @ {a.ctx}", "draft", 0, B, a.ctx)


if __name__ == "__main__":
    sys.exit(main())
