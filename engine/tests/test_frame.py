#!/usr/bin/env python3
"""test_frame.py — core/program + core/cache on a synthetic model (tests/bind/frame.cpp): one eager == derived
bitwise check each for a decode step (side streams, L2 prefetch windows, graph parts: first sight, capture, replay), a
verify step (4 sequences × 4 rows, state pages committed) and a prefill chunk (1024 rows in 4 lanes: tickets, deferred
lanes; TP2 also sequence parallel + reduce-scatter), the same chunk in the wavefront order (PMode::wave: the plan must
differ from phase-major) and both orders' wall. Compared: logits, the residual, the cache rows, the pooled rows and
the live state pages the step wrote. Between runs every slot goes back to its checkpoint (core/cache P146 restore).
  one GPU:  tools/agent.sh frame --gpu python3 engine/tests/test_frame.py
  TP2:      XX_TREE=frame tools/tp2.sh frame python3 engine/tests/test_frame.py   (adds --rank R --head-ip IP)
--plans: print the derived plans (no GPU work beyond setup) · --build: compile the binding only."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default="")
ap.add_argument("--port", type=int, default=29695)
ap.add_argument("--plans", action="store_true")
ap.add_argument("--build", action="store_true")
a = ap.parse_args()
import ext  # noqa: E402
import torch  # noqa: E402

SRC = ["src/core/program.cc", "src/core/cache.cc", "src/core/kv_pool.cc", "src/core/step.cc", "src/core/stage.cc",
       "src/core/lanes.cc", "src/core/comm.cc", "src/core/weights.cc", "src/model/patches.cc",
       "src/kernels/linear/linear.cu", "src/kernels/misc/misc.cu", "src/kernels/comm/rdma_ar.cu"]
world = 2 if a.head_ip else 1
log = f"/work/dev/frame/build-frame{a.rank}.log" if os.path.isdir("/work/dev/frame") else f"/tmp/build-frame{a.rank}.log"
try:
    E = ext.load("frame", SRC, log=log, ldflags=ext.ENGINE_LDFLAGS)
except Exception as x:  # noqa: BLE001
    print(f"[frame] build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {log}")
    sys.exit(1)
if a.build:
    print(f"[frame] build OK · log {log}")
    sys.exit(0)
E.init(world, a.rank, a.head_ip, a.port)
E.setup()
tag = f"[frame] rank{a.rank} · world {world}"
if a.plans:
    for c in ("dec", "verify", "prefill", "prefill.wave"):
        print(f"{tag} · {c}: {E.info(c, True)}")
    E.close()
    sys.exit(0)

bad = 0
for c in ("dec", "verify", "prefill", "prefill.wave"):  # (.wave: the lanes in PMode::wave's wavefront order)
    e = E.run(c, False)
    ds = [E.run(c, True) for _ in range(1 if c.startswith("prefill") else 3)]  # graphs: first sight, capture, replay
    diff = [k for d in ds for k in e if not e[k].equal(d[k])]
    lg, rr = e["logits"].view(torch.float32), e["resid"].view(torch.bfloat16).float()
    live = bool(lg.abs().max() > 0) and bool(lg.isfinite().all()) and bool(rr.isfinite().all())
    ok = not diff and live
    bad += not ok
    what = "BITWISE" if not diff else "DIFFER in " + ",".join(sorted(set(diff)))
    print(f"{tag} · {c}: eager == derived {what} (logits / residual {'finite' if live else 'NOT finite'}, max |logit| {float(lg.abs().max()):.3g}, max |resid| {float(rr.abs().max()):.3g}) · {E.info(c, False)}",
          flush=True)
# the wavefront plan must really move calls (else the bitwise case above proves nothing about it)
pa, pb = (E.info(c, True).split("\n")[1:] for c in ("prefill", "prefill.wave"))
moved = sum(1 for x, y in zip(pa, pb) if x != y)
if len(pa) != len(pb) or not moved:
    print(f"{tag} · prefill.wave: plan lines {len(pb)} vs {len(pa)}, {moved} at another place — "
          f"{'the same order as phase-major: NOT exercised' if not moved else ''}", flush=True)
    bad += not moved
else:
    print(f"{tag} · prefill.wave: {moved} of {len(pa)} plan lines at another place than phase-major", flush=True)
# the prefill chunk's wall, lanes phase-major vs wavefront (interleaved runs, median of 7 after one warm run each; a
# synthetic model: hidden 256, stand-in collectives — the order's effect on a real model is that model's measurement)
ms = {"prefill": [], "prefill.wave": []}
for c in ms:
    E.run(c, True)
for _ in range(7):
    for c in ms:
        E.run(c, True)
        ms[c].append(E.last_ms())
med = {c: sorted(v)[len(v) // 2] for c, v in ms.items()}
print(f"{tag} · prefill wall (median of 7): lanes {med['prefill']:.3f} ms · wavefront {med['prefill.wave']:.3f} ms",
      flush=True)
E.close()
print(f"{tag} · {'OK' if not bad else f'{bad} case(s) FAILED'}", flush=True)
sys.exit(1 if bad else 0)
