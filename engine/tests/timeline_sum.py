#!/usr/bin/env python3
"""timeline_sum.py <dir> — timeline_an.py's analysis (<dir>/analysis.json of a pf_timeline.py run) summed up: per
position and arm, medians over the chunks (chunk 0 of each arm dropped: the warm one) of every rank — the host wall,
the trace's wall, busy, idle (waiting on collectives / host gaps), the collectives' time; the idle time by the
collective waited for (issuing op : kind), the ms by op; an arm whose steps have more rows than the defaults' chunk
(pf_timeline --big-rows) also per the defaults' rows. Then per position, each arm against the defaults: the ops whose
ms (per the defaults' rows) moved most. Any machine with the file (python3 only)."""
import collections
import json
import os
import statistics
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: timeline_sum.py <dir with analysis.json> (engine/tests/timeline_an.py)")
with open(os.path.join(sys.argv[1], "analysis.json")) as f:
    A = json.load(f)
rows = collections.defaultdict(list)
for R, res in A["ranks"].items():
    for r in res:
        if r["i"] > 0:
            rows[(r["pos"], r.get("arm", "defaults"))].append(r)
med = statistics.median
base = {pos: med([r["rows"] for r in rs if r.get("rows")] or [0]) for (pos, arm), rs in rows.items() if arm == "defaults"}
ops_of = {}
for (pos, arm), rs in sorted(rows.items()):
    br = base.get(pos) or 0
    nr = med([r["rows"] for r in rs if r.get("rows")] or [br])
    k = nr / br if br and nr else 1.0  # (the arm's rows per the defaults' chunk)
    m = {x: med([r[x] for r in rs]) for x in ("host_wall", "wall", "busy", "idle", "idle_coll", "idle_host", "comm_busy")}
    w = collections.Counter()
    for r in rs:
        for n, v in r["idle_by_wait"].items():
            w[n] += v / len(rs)
    o = collections.Counter()
    for r in rs:
        for n, v in r["ops_by_name"].items():
            o[n] += v / len(rs)
    ops_of[(pos, arm)] = {n: v / k for n, v in o.items()}
    per = f" per {br:.0f} rows" if br else ""
    print(f"p{pos} [{arm}] n {len(rs)}: host wall {m['host_wall']:.0f} · trace {m['wall']:.0f} · busy {m['busy']:.0f} · "
          f"idle {m['idle']:.0f} (coll {m['idle_coll']:.0f}, host {m['idle_host']:.0f}) · comm {m['comm_busy']:.0f}" +
          (f" ||{per}: wall {m['host_wall'] / k:.0f} busy {m['busy'] / k:.0f} idle {m['idle'] / k:.0f}"
           if k != 1.0 else ""))
    print("   idle by wait: " + ", ".join(f"{n} {v / k:.0f}" for n, v in w.most_common(8)))
    print(f"   ops (ms{per}): " + ", ".join(f"{n} {v:.0f}" for n, v in sorted(ops_of[(pos, arm)].items(),
                                                                           key=lambda t: -t[1])[:14]))
for pos in sorted({p for p, _ in ops_of}):
    b = ops_of.get((pos, "defaults"))
    for (p, arm), v in sorted(ops_of.items()):
        if p != pos or arm == "defaults" or not b:
            continue
        d = {n: v.get(n, 0) - b.get(n, 0) for n in set(b) | set(v)}
        print(f"p{pos} [{arm}] − defaults, ms per {base.get(pos) or 0:.0f} rows: " +
              ", ".join(f"{n} {x:+.0f}" for n, x in sorted(d.items(), key=lambda t: -abs(t[1]))[:10]))
