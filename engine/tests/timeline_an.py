#!/usr/bin/env python3
"""timeline_an.py <dir> [--kinds SPEC] [--line-gbps 200] — the analysis of engine/tests/pf_timeline.py's output (any
machine with the files: python3 and the folder, no GPU, no engine): per rank (every comm.rank<R> in <dir>) and chunk
(rank<R>.chunks.json), from the trace (comm.rank<R>: XX_COMM_TRACE's collectives and joins, XX_OP_TRACE's op points)
and the link sampler (rank<R>.link.tsv + .ports; optional):
  wall / busy        the chunk's trace span and the main + side streams' op time (union of the op intervals)
  idle               the rest: waiting on a join of a collective (idle_coll, by the collective's kind and issuing op)
                     or host gaps (idle_host)
  collectives        count, bytes, time by kind (A all-reduce, F fp32 all-reduce, R reduce-scatter, G gather,
                     E row exchange, T all-to-all, N all-reduce + norm, Z put: core/comm.h), queueing before the comm
                     stream takes one
  overlap            compute × collectives, compute × link (ports busy), the link's time at half its line rate or more
  link               per port: GB, active ms, wire ms at --line-gbps (a port's line rate a direction), GB/s while active
  layers             per layer: span, busy, idle, the waits by collective, ms by op; its kind (below)
Writes <dir>/analysis.json (read by timeline_sum.py) and prints one line per rank and chunk. Layer kinds: --kinds
'name=a-b[/step],c;name2=…' (the first entry a layer matches; e.g. 'dense=0-2;full=6-74/4'), and every layer no entry
names by the trace: layers whose traced op names are the same set form one kind (k1, k2, … in the order of their first
layer; layer −1 = the step's pre ops: "pre"); the kinds and their layers are printed and stored. Op codes:
core/program.cc XX_OP_TRACE — ((layer + 2) · 100 + lane + 1) · 10 + (0 start, 1 end; 2 / 3 a plain collective's)."""
import argparse
import bisect
import collections
import glob
import json
import os
import re
import statistics

COLL_SKIP = set("MJ")  # trace records that are not a collective: M an op point, J a join's wait


def union(iv):
    out = []
    for s, e in sorted(iv):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def tot(u):
    return sum(e - s for s, e in u)


def inter(u, v):
    i = j = 0
    t = 0.0
    while i < len(u) and j < len(v):
        s, e = max(u[i][0], v[j][0]), min(u[i][1], v[j][1])
        if e > s:
            t += e - s
        if u[i][1] < v[j][1]:
            i += 1
        else:
            j += 1
    return t


def read_trace(path):
    """comm.rank<R> → [(kind, label, what, v, t0, t1, t2)] (core/comm.cc trace_write: ms from the first event)"""
    recs = []
    with open(path) as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 7:
                recs.append((p[0], p[1], p[2], int(p[3]), float(p[4]), float(p[5]), float(p[6])))
    return recs


def op_spans(rr):
    """a window's records → its ops [(start, end, name, layer, lane)] (marks 0 → 1) and plain collectives on the main
    stream [(start, end, name, layer, lane)] (marks 2 → 3), each sorted by start"""
    ops, plain, open_ = [], [], {}
    for r in rr:
        if r[0] != "M":
            continue
        name, code, t = r[2], r[3], r[4]
        key, ph = (name, code // 10), code % 10
        if ph in (0, 2):
            open_[key, ph] = t
        elif (key, ph - 1) in open_:
            L, lane = code // 1000 - 2, (code // 10) % 100 - 1
            (ops if ph == 1 else plain).append((open_.pop((key, ph - 1)), t, name, L, lane))
    return sorted(ops), sorted(plain)


def parse_kinds(spec):
    """'name=a-b/s,c;…' → [(name, set of layers)]"""
    out = []
    for ent in [x.strip() for x in (spec or "").split(";") if x.strip()]:
        name, _, rng = ent.partition("=")
        ls = set()
        for part in [x.strip() for x in rng.split(",") if x.strip()]:
            m = re.fullmatch(r"(-?\d+)(?:-(\d+)(?:/(\d+))?)?", part)
            if not m:
                raise SystemExit(f"--kinds {ent}: '{part}' is not a, a-b or a-b/step")
            a0 = int(m.group(1))
            ls |= set(range(a0, int(m.group(2)) + 1, int(m.group(3) or 1))) if m.group(2) else {a0}
        if not name.strip() or not ls:
            raise SystemExit(f"--kinds {ent}: name=layers")
        out.append((name.strip(), ls))
    return out


def ranges(ls):
    """[0, 1, 2, 6] → '0-2, 6'"""
    out, ls = [], sorted(ls)
    for x in ls:
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ", ".join(f"{a}-{b}" if b > a else f"{a}" for a, b in out)


def kinds_of(layer_ops, spec=""):
    """{layer: set of op names} (from the trace) + --kinds → ({layer: kind}, {kind: {"layers": [...], "ops": [...]}})"""
    given = parse_kinds(spec)
    kind, sig = {}, {}
    for L in sorted(layer_ops):
        k = next((n for n, ls in given if L in ls), None)
        if k is None:
            k = "pre" if L == -1 else sig.setdefault(frozenset(layer_ops[L]), f"k{len(sig) + 1}")
        kind[L] = k
    legend = {}
    for L, k in sorted(kind.items()):
        d = legend.setdefault(k, {"layers": [], "ops": set()})
        d["layers"].append(L)
        d["ops"] |= layer_ops[L]
    return kind, {k: {"layers": d["layers"], "ops": sorted(d["ops"])} for k, d in legend.items()}


def analyse(D, R, chunks, recs, line, kind):
    """one rank's chunks → [record] (the module docstring's fields)"""
    lp = os.path.join(D, f"rank{R}.link.tsv")
    ports, link = [], []
    if os.path.exists(lp + ".ports") and os.path.exists(lp):
        with open(lp + ".ports") as f:
            ports = f.read().split()
        with open(lp) as f:
            for ln in f:
                p = ln.split()
                if len(p) == len(ports) + 1:
                    link.append((int(p[0]), [int(x) * 4 for x in p[1:]]))
    by = collections.defaultdict(list)
    for k, r in enumerate(recs):
        by[r[1]].append((k, r))
    res = []
    for ck in chunks:
        lab = ck.get("label", f"p{ck['pos']}c{ck['i']}")
        rr = by.get(lab, [])
        ops = op_spans([r for _, r in rr])[0]
        if not ops:
            continue
        colls = {k: r for k, r in rr if r[0] not in COLL_SKIP}
        joins = [r for _, r in rr if r[0] == "J"]
        t0 = min(o[0] for o in ops)
        t1 = max(o[1] for o in ops)
        wall = t1 - t0
        cu = union([(o[0], o[1]) for o in ops])
        busy = tot(cu)
        # the issuing op of each collective: the last op ending at or before its issue point (main reaches it)
        ends = sorted((o[1], o) for o in ops)
        ev = [e for e, _ in ends]

        def issuer(t):
            q = bisect.bisect_right(ev, t + 1e-4) - 1
            return ends[q][1] if q >= 0 else None
        cinfo = {}
        for k, r in colls.items():
            op = issuer(r[4])
            cinfo[k] = {"kind": r[0], "bytes": r[3], "issue": r[4], "start": r[5], "end": r[6],
                        "op": op[2] if op else "?", "L": op[3] if op else -9, "lane": op[4] if op else -9}
        mu = union([(c["start"], c["end"]) for c in cinfo.values()])
        # idle on the streams: join waits (collective), the rest host gaps
        edges = [t0] + [x for iv in cu for x in iv] + [t1]
        g = union([[g0, g1] for g0, g1 in zip(edges[0::2], edges[1::2]) if g1 > g0])
        wait_iv = [(j[4], j[5], j[3]) for j in joins if j[5] > j[4]]
        wu = union([(x, y) for x, y, _ in wait_iv])
        idle = wall - busy
        idle_coll = inter(g, wu)
        wcause = collections.Counter()  # waits by collective kind / issuing op
        for x, y, v in wait_iv:
            c = cinfo.get(v)
            wcause[f"{c['op']}:{c['kind']}" if c else "?"] += inter([[x, y]], g)
        # per layer
        layers = collections.defaultdict(lambda: {"ops": collections.Counter(), "t0": 1e18, "t1": -1})
        for s, e, nm, L, lane in ops:
            d = layers[L]
            d["ops"][nm] += e - s
            d["t0"] = min(d["t0"], s)
            d["t1"] = max(d["t1"], e)
        Ls = sorted(layers)
        lay = {}
        for q, L in enumerate(Ls):
            d = layers[L]
            nxt = layers[Ls[q + 1]]["t0"] if q + 1 < len(Ls) else t1
            win = [[d["t0"], nxt]]
            wc = collections.Counter()
            for x, y, v in wait_iv:
                c = cinfo.get(v)
                ov = inter([[max(x, d["t0"]), min(y, nxt)]], g) if min(y, nxt) > max(x, d["t0"]) else 0
                if ov:
                    wc[f"{c['op']}:{c['kind']}" if c else "?"] += ov
            lay[L] = {"kind": kind.get(L, "?"), "span": nxt - d["t0"], "busy": inter(win, cu), "idle": inter(win, g),
                      "wait_coll": sum(wc.values()), "waits": dict(wc), "ops": dict(d["ops"])}
        # link: CLOCK_MONOTONIC aligned to the trace's ms by the chunk's host start ↔ its first op start
        off_ms = t0 - ck["t0"] / 1e6
        ls = [(t / 1e6 + off_ms, v) for t, v in link if t0 - 5 <= t / 1e6 + off_ms <= t1 + 5]
        bins = []
        for (ta, va), (tb, vb) in zip(ls, ls[1:]):
            b0, b1 = max(ta, t0), min(tb, t1)
            if b1 <= b0:
                continue
            fr = (b1 - b0) / (tb - ta)
            bins.append((b0, b1, [(y - x) * fr for x, y in zip(va, vb)]))
        lk = {}
        for p, nm in enumerate(ports):
            byt = sum(d[p] for _, _, d in bins)
            act = sum(b1 - b0 for b0, b1, d in bins if d[p] > 0)
            lk[nm] = {"GB": byt / 1e9, "active_ms": act, "wire_ms": byt / line * 1e3,
                      "GBs_active": byt / 1e9 / (act / 1e3) if act else 0.0}
        lon = union([(b0, b1) for b0, b1, d in bins if sum(d) > 0])
        lmin = union([(b0, b1) for b0, b1, d in bins if max(d) > 0.5 * line * (b1 - b0) / 1e3])
        res.append({
            "pos": ck["pos"], "i": ck["i"], "arm": ck.get("arm", "defaults"), "rows": ck.get("rows"),
            "host_wall": ck["wall_ms"], "wall": wall, "busy": busy, "idle": idle, "idle_coll": idle_coll,
            "idle_host": idle - idle_coll, "idle_by_wait": dict(wcause.most_common(30)),
            "comm_busy": tot(mu), "ops": len(ops), "colls": len(cinfo), "joins": len(joins), "join_wait_ms": tot(wu),
            "coll_bytes": sum(c["bytes"] for c in cinfo.values()),
            "coll_by_kind": {k: [sum(1 for c in cinfo.values() if c["kind"] == k),
                                 sum(c["bytes"] for c in cinfo.values() if c["kind"] == k) / 1e9,
                                 tot(union([(c["start"], c["end"]) for c in cinfo.values() if c["kind"] == k]))]
                             for k in sorted({c["kind"] for c in cinfo.values()})},
            "queue_ms": sum(max(0.0, c["start"] - c["issue"]) for c in cinfo.values()),
            "overlap_comm": {"both": inter(cu, mu), "compute_only": busy - inter(cu, mu),
                             "comm_only": tot(mu) - inter(cu, mu), "neither": wall - busy - tot(mu) + inter(cu, mu)},
            "overlap_link": {"both": inter(cu, lon), "compute_only": busy - inter(cu, lon),
                             "link_only": tot(lon) - inter(cu, lon),
                             "neither": wall - busy - tot(lon) + inter(cu, lon),
                             "link_half_rate_ms": tot(lmin),
                             "bin_ms": statistics.median([b1 - b0 for b0, b1, _ in bins]) if bins else 0},
            "link": lk, "layers": lay,
            "ops_by_name": dict(collections.Counter({nm: sum(e - s for s, e, n2, _, _ in ops if n2 == nm)
                                                    for nm in {o[2] for o in ops}}).most_common()),
        })
    return res


def main():
    ap = argparse.ArgumentParser(description="pf_timeline.py's output → <dir>/analysis.json (module docstring)")
    ap.add_argument("dir")
    ap.add_argument("--kinds", default="", help="layer kinds 'name=a-b[/step],c;…' (else by the trace's op names)")
    ap.add_argument("--line-gbps", type=float, default=200.0, help="a port's line rate a direction, Gb/s")
    a = ap.parse_args()
    D, line = a.dir, a.line_gbps * 1e9 / 8
    ranks = sorted(int(m.group(1)) for m in (re.fullmatch(r"comm\.rank(\d+)", os.path.basename(p))
                                             for p in glob.glob(os.path.join(D, "comm.rank*"))) if m)
    if not ranks:
        raise SystemExit(f"{D}: no comm.rank<R> (pf_timeline.py's trace)")
    data = {}
    for R in ranks:
        with open(os.path.join(D, f"rank{R}.chunks.json")) as f:
            rec = json.load(f)
        # (a chunk's rows: its own, else the run's)
        chunks = [dict(c, rows=c.get("rows") or rec.get("rows")) for c in rec["chunks"]]
        data[R] = (chunks, read_trace(os.path.join(D, f"comm.rank{R}")))
    layer_ops = collections.defaultdict(set)  # the kinds: every rank's and window's ops a layer
    for chunks, recs in data.values():
        labs = {c.get("label", f"p{c['pos']}c{c['i']}") for c in chunks}
        for s, e, nm, L, lane in op_spans([r for r in recs if r[1] in labs])[0]:
            layer_ops[L].add(nm)
    kind, legend = kinds_of(layer_ops, a.kinds)
    out = {R: analyse(D, R, chunks, recs, line, kind) for R, (chunks, recs) in data.items()}
    with open(os.path.join(D, "analysis.json"), "w") as f:
        json.dump({"ranks": out, "kinds": legend}, f)
    print(f"world {len(ranks)} (ranks {ranks}) · layer kinds: " +
          " · ".join(f"{k} = layers {ranges(d['layers'])}" for k, d in legend.items()))
    for R, res in out.items():
        for r in res:
            print(f"rank{R} p{r['pos']} [{r['arm']}] c{r['i']}: host {r['host_wall']:.0f} trace {r['wall']:.0f} · busy "
                  f"{r['busy']:.0f} · idle {r['idle']:.0f} (coll {r['idle_coll']:.0f}, host {r['idle_host']:.0f}) · comm "
                  f"{r['comm_busy']:.0f} · ops {r['ops']} colls {r['colls']} joins {r['joins']}")


if __name__ == "__main__":
    main()
