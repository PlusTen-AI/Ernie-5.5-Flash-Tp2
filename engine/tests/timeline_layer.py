#!/usr/bin/env python3
"""timeline_layer.py <comm.rank<R>> <window> <layer | kind> [--kinds SPEC] — one layer of one traced window in time
order (any machine with the file, python3 only): its ops (name, lane, start → end, ms; a plain collective on the main
stream as "coll"), the asynchronous collectives issued in it (kind, MB, issue / taken by the comm stream / end, the
queue and wire ms; record number) and the joins that waited over 0.05 ms (for which record, how long), in ms from the
layer's first op. The trace: XX_COMM_TRACE_FILE.rank<R> of engine/tests/pf_timeline.py (windows p<pos>c<i>,
p<pos>s<k>c<i>, p<pos>e<k>c<i>, p<pos>bc<i>) or dec_timeline.py (d<B>x<n>s<i>). The layer: a number (−1: the step's
pre ops), or a kind name — the first layer of that kind in the window — from --kinds ('name=a-b[/step],c;…', as
timeline_an.py) or, without it, the trace's own kinds (k1, k2, …: layers with the same op names; timeline_an.py prints
which layers each holds)."""
import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from timeline_an import COLL_SKIP, kinds_of, op_spans, read_trace  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("trace", help="comm.rank<R> (XX_COMM_TRACE_FILE.rank<R>)")
ap.add_argument("window", help="the window label, e.g. p8192c1 or d4x4s3")
ap.add_argument("layer", help="a layer number, or a kind name (--kinds, else the trace's k1, k2, …)")
ap.add_argument("--kinds", default="", help="layer kinds 'name=a-b[/step],c;…' (timeline_an.py)")
a = ap.parse_args()
recs = read_trace(a.trace)
idx = [(n, r) for n, r in enumerate(recs) if r[1] == a.window]  # (n: the record number a join names)
if not idx:
    raise SystemExit(f"{a.trace}: no window {a.window} (windows: {', '.join(sorted({r[1] for r in recs})[:20])} …)")
ops, plain = op_spans([r for _, r in idx])
try:
    L = int(a.layer)
except ValueError:
    lops = collections.defaultdict(set)
    for s, e, nm, layer, lane in op_spans(recs)[0]:  # (the kinds from every window's ops, as timeline_an.py)
        lops[layer].add(nm)
    kind = kinds_of(lops, a.kinds)[0]
    hit = sorted({o[3] for o in ops if kind.get(o[3]) == a.layer})
    if not hit:
        raise SystemExit(f"no layer of kind {a.layer} in {a.window} (kinds: {', '.join(sorted(set(kind.values())))})")
    L = hit[0]
mine = [o for o in ops + plain if o[3] == L]
if not mine:
    raise SystemExit(f"no op of layer {L} in {a.window}")
lo, hi = min(o[0] for o in mine), max(o[1] for o in mine)
print(f"{a.window} layer {L} span {hi - lo:.2f} ms")
rows = []
for s, e, nm, layer, lane in ops:
    if layer == L:
        rows.append((s, f"op   {nm:<14} lane{lane}  {s - lo:7.2f} → {e - lo:7.2f}  ({e - s:5.2f})"))
for s, e, nm, layer, lane in plain:
    if layer == L:
        rows.append((s, f"coll {nm:<14} lane{lane}  {s - lo:7.2f} → {e - lo:7.2f}  ({e - s:5.2f})  (plain, main stream)"))
for n, (k, _, _, v, x, y, z) in idx:
    if k not in COLL_SKIP and lo - 1 <= x <= hi:
        rows.append((x, f"{k}    {v / 1e6:7.2f} MB  issue {x - lo:7.2f}  taken {y - lo:7.2f}  end {z - lo:7.2f}  "
                        f"(queue {y - x:5.2f}, wire {z - y:5.2f})  #{n}"))
    elif k == "J" and lo <= x <= hi and y - x > 0.05:
        rows.append((x, f"J    waits #{v} from {x - lo:7.2f} to {y - lo:7.2f}  ({y - x:5.2f})"))
for _, s in sorted(rows, key=lambda t: t[0]):
    print(s)
