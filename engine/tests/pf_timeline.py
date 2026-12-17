#!/usr/bin/env python3
"""pf_timeline.py — where a prefill chunk's wall goes, measured as served: one sequence, the KV pool, the drafter, the
current defaults, the run's world (tools/tpn.sh: the ring; tools/tp2.sh: two ranks). At each --pos, after a fill from 0:
--chunks chunks of --rows rows (default serve.toml server.chunk) at that position (the slot rewound before each). The
engine's own trace, dev-only (env, default off, nothing else changes): XX_COMM_TRACE / _FILE / _EVENTS (core/comm:
every asynchronous collective — when the main stream reaches it, when the comm stream takes it, when it ends — and
every join's wait, as CUDA events) and XX_OP_TRACE (core/program: each call's start and end as points of its stream in
the same trace), the window named p<pos>c<i> for each chunk only. Host CLOCK_MONOTONIC stamps a chunk; beside it a
sampler process reads every RDMA port's port_xmit_data (sysfs, bytes / 4) in a loop with CLOCK_MONOTONIC stamps (a
port's tx = the neighbour's rx). Through tools/tpn.sh (appends --rank; the head's address as XX_HEAD_IP), or
tools/tp2.sh (appends --rank --head-ip):
  tools/pair.sh ABCD tools/tpn.sh pft python3 engine/tests/pf_timeline.py [--pos 8192,131072] [--prompts FILE:KEY]
Writes <--out>/rank<R>.chunks.json (the chunks: label, arm, rows, host stamps, wall), rank<R>.link.tsv (+ .ports) and
the trace <--out>/comm.rank<R> (at close). Read by engine/tests/timeline_an.py <out> (per rank and chunk: busy / idle by
cause, collectives, link use, per layer → <out>/analysis.json), then timeline_sum.py <out> (medians per position and
arm) and timeline_layer.py <out>/comm.rank<R> <window> <layer> (one layer's ops and collectives in time order).
--prompts     doc_long's tokens (ext.doc_tokens): 'FILE:KEY' of a json in the tree (every rank the same tokens), else
              tools/ref's prompts.json (default) or a file with prompt_ids.
--ab-pf S     ('+p,-q;+r', as group_prof's): at each position the defaults and each patch set in turn, chunk by chunk
              (E.patch at run time, restored after each chunk), windows p<pos>c<i> (defaults) and p<pos>s<k>c<i> (set k,
              from 1).
--ab-env S    ('RING_BULK_BLOCKS=4;RING_BULK_BLOCKS=8', names without the engine prefix; ',' joins several of one arm):
              the same for environment switches the engine reads as it runs — set for the chunk, removed after —
              windows p<pos>e<k>c<i>.
Every chunk prints a hash of its output hidden rows when the binding has one (hidden_hash: e.g. FNV-1a 64 of the final
norm rows): the arms start from the same slot state, so an arm that changes no bits prints the defaults' hash (compared
at the end).
--big-rows N  then at each position --chunks steps of N rows, with --big-patch NAME switched on for them when given
              (MODEL: a patch that runs a longer step as one, e.g. from the KV pool's arena — without it the engine runs
              the step as its own sub-steps), windows p<pos>bc<i>.
MODEL: nothing model-specific here: the binding's hidden_hash is optional, patch names come from the command line
(checked against engine/src/model/patches.def)."""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import settings  # noqa: E402
import torch  # noqa: E402

SV = settings.defaults(ROOT)[0]["server"]
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""),
                help="rank 0's address (default XX_HEAD_IP: tools/tpn.sh; tools/tp2.sh appends --head-ip)")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--prompts", default="", help="doc_long: FILE:KEY (a json in the tree) or a prompts.json (ext.doc_tokens)")
ap.add_argument("--pos", default="8192,131072")
ap.add_argument("--chunks", type=int, default=5)
ap.add_argument("--rows", type=int, default=SV["chunk"], help="rows a chunk (default serve.toml server.chunk)")
ap.add_argument("--pool", type=float, default=None, help="the KV pool with this many GiB kept free (default: the "
                "model's serving server.memory_free_gib — settings.pool_args)")
ap.add_argument("--pool-cap", type=float, default=None, help="the KV pool's GiB at most (default: the serving "
                "server.kv_pool_gib; 0 = no cap)")
ap.add_argument("--out", default="/work/results/pf_timeline")
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--sampler-cpu", type=int, default=8, help="the link sampler's CPU")
ap.add_argument("--events", type=int, default=400000, help="the trace's CUDA events (made at init)")
ap.add_argument("--ab-pf", default="", help="patch sets beside the defaults, ';'-separated ('+p,-q;+r')")
ap.add_argument("--ab-env", default="", help="environment arms beside the defaults, ';'-separated ('RING_BULK_BLOCKS=4')")
ap.add_argument("--big-rows", type=int, default=0, help="an arm of steps of this many rows (0: none)")
ap.add_argument("--big-patch", default="", help="--big-rows: the patch switched on for those steps (MODEL; none: the "
                "defaults)")
a = ap.parse_args()
R0 = a.rank == 0
if not a.head_ip:
    raise SystemExit(f"no head address: {names.env('HEAD_IP')} or --head-ip (tools/tpn.sh / tools/tp2.sh pass it)")
os.makedirs(a.out, exist_ok=True)
POS = [int(x) for x in a.pos.split(",") if x]
SETS = [[(t.lstrip("+-"), not t.startswith("-")) for t in (x.strip() for x in q.split(",")) if t]
        for q in a.ab_pf.split(";") if q.strip()]
ENVS = [[(t.split("=", 1)[0].strip(), t.split("=", 1)[1].strip()) for t in q.split(",") if "=" in t]
        for q in a.ab_env.split(";") if q.strip()]
known = settings.patch_names(ROOT)  # (the binding stops on a patch name it does not have)
bad = sorted({n for st in SETS for n, _ in st} - set(known)) + ([a.big_patch] if a.big_patch and a.big_patch not in known
                                                                  else [])
if bad:
    raise SystemExit(f"not a patch of this engine (engine/src/model/patches.def): {', '.join(bad)}")
# the arms of a chunk: (window tag, patches [(name, on)], environment [(name, value)], its name)
ARMS = [("", [], [], "defaults")]
ARMS += [(f"s{k + 1}", st, [], ",".join(("+" if on else "-") + n for n, on in st)) for k, st in enumerate(SETS)]
ARMS += [(f"e{k + 1}", [], ev, ",".join(f"{n}={v}" for n, v in ev)) for k, ev in enumerate(ENVS)]
CH = a.rows
W, LINKS = ext.run_world()

# the link sampler (its own process, its own CPU: the engine's host threads and the ring's proxy keep theirs)
ports = []
for d in sorted(os.listdir("/sys/class/infiniband")) if os.path.isdir("/sys/class/infiniband") else []:
    p = f"/sys/class/infiniband/{d}/ports/1/counters/port_xmit_data"
    if os.path.exists(p):
        ports.append((d, p))
SAMPLER = r"""
import os, sys, time
os.sched_setaffinity(0, {int(sys.argv[1])})
paths = sys.argv[3:]
fds = [os.open(p, os.O_RDONLY) for p in paths]
out = open(sys.argv[2], "w", buffering=1 << 20)
stop = sys.argv[2] + ".stop"
n = 0
while True:
    t = time.monotonic_ns()
    v = []
    for fd in fds:
        os.lseek(fd, 0, 0)
        v.append(os.read(fd, 64).strip().decode())
    out.write(str(t) + "\t" + "\t".join(v) + "\n")
    n += 1
    if n % 64 == 0 and os.path.exists(stop):
        break
out.close()
"""
link_tsv = os.path.join(a.out, f"rank{a.rank}.link.tsv")
if os.path.exists(link_tsv + ".stop"):
    os.remove(link_tsv + ".stop")
with open(link_tsv + ".ports", "w") as f:
    f.write("\t".join(d for d, _ in ports) + "\n")
sp = subprocess.Popen([sys.executable, "-c", SAMPLER, str(a.sampler_cpu), link_tsv] + [p for _, p in ports])

# the trace (read by core/comm at init: its events made up front; the window switched a chunk at a time below)
os.environ[names.env("COMM_TRACE_FILE")] = os.path.join(a.out, "comm")
os.environ[names.env("COMM_TRACE_EVENTS")] = str(a.events)
os.environ[names.env("OP_TRACE")] = "1"
os.environ[names.env("COMM_TRACE")] = ""
# the engine as served (the run's world, this rank's cables and tensor table, the KV pool, the drafter)
table = ext.rank_table(a.model, a.rank, W, "pft")
ctx = max(POS) + max(CH, a.big_rows) + 256
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, a.head_ip, a.port, 1, ctx, CH, 64, pool=True, world=W, links=LINKS))
ext.after_init(E, M)
n = E.kv_pool_init(*settings.pool_args(ROOT, a.pool, a.pool_cap), True)  # the served pool
HH = hasattr(E, "hidden_hash")  # MODEL: the binding's hash of the last step's output hidden rows (optional)
base = ext.doc_tokens(a.prompts)
ids = (base * (ctx // len(base) + 2))[:ctx]
if R0:
    print(f"[pf] world {W} · pool {n} chunks · ports {[d for d, _ in ports]} · positions {POS} · {a.chunks} chunks of "
          f"{CH} rows · arms {[x[3] for x in ARMS]}" + ("" if HH else " · no hidden_hash in the binding: bits not "
                                                       "compared"), flush=True)


def timed(lab, rows, pos):
    """one chunk of `rows` rows at `pos` in the trace window `lab`: (t0, t1) host CLOCK_MONOTONIC ns"""
    E.set_history(0, pos)
    torch.cuda.synchronize()
    os.environ[names.env("COMM_TRACE")] = lab  # (the trace's window: this chunk)
    t0 = time.monotonic_ns()
    E.fill(iface.PROMPT, ids[pos:pos + rows], list(range(pos, pos + rows)), [0], [0, rows], [ids[pos + rows]])
    torch.cuda.synchronize()
    t1 = time.monotonic_ns()
    os.environ[names.env("COMM_TRACE")] = ""
    return t0, t1


rec = {"rank": a.rank, "world": W, "rows": CH, "ports": [d for d, _ in ports], "chunks": []}
for pos in POS:
    E.reset(0)
    for c0 in range(0, pos, CH):  # the fill from 0, as the server's prompt chunks (the next token goes along)
        c1 = min(pos, c0 + CH)
        E.fill(iface.PROMPT, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], [ids[c1]])
    torch.cuda.synchronize()
    for i in range(a.chunks):
        for k, (tag, st, ev, arm) in enumerate(ARMS):
            was = [(p, E.patch_on(p)) for p, _ in st]
            for p, on in st:
                E.patch(p, on)
            for v, x in ev:
                os.environ[names.env(v)] = x
            lab = f"p{pos}{tag}c{i}"
            t0, t1 = timed(lab, CH, pos)
            hh = E.hidden_hash(CH) if HH else None  # (after the chunk's wall: the output hidden rows of all its rows)
            for p, on in was:
                E.patch(p, on)
            for v, _ in ev:
                os.environ.pop(names.env(v), None)
            rec["chunks"].append({"pos": pos, "i": i, "set": k, "arm": arm, "rows": CH, "label": lab, "t0": t0,
                                  "t1": t1, "wall_ms": (t1 - t0) / 1e6, "hidden_hash": hh})
            if R0:
                print(f"[pf] chunk at {pos:,} [{arm}] #{i}: {(t1 - t0) / 1e6:.0f} ms" +
                      (f" · hidden rows {hh}" if HH else ""), flush=True)
    if R0 and HH:  # the arms' bits: every chunk of an arm against the defaults' (the same slot state, the same rows)
        hs = {}
        for c in rec["chunks"]:
            if c["pos"] == pos and c.get("hidden_hash"):
                hs.setdefault(c["arm"], set()).add(c["hidden_hash"])
        ref = hs.get("defaults", set())
        for arm, v in hs.items():
            same = len(ref) == 1 and v == ref
            print(f"[pf] bits at {pos:,} [{arm}]: " + (f"= the defaults ({next(iter(ref))})" if same and arm != "defaults"
                  else f"one hash over its chunks ({next(iter(v))})" if arm == "defaults" and len(v) == 1
                  else f"DIFFER — {sorted(v)} vs the defaults {sorted(ref)}"), flush=True)
    BR, BP = a.big_rows, a.big_patch
    for i in range(a.chunks if BR else 0):  # the big-step arm: one step of BR rows (BP on when named)
        was = E.patch_on(BP) if BP else None
        if BP:
            E.patch(BP, True)
        lab = f"p{pos}bc{i}"
        t0, t1 = timed(lab, BR, pos)
        if BP:
            E.patch(BP, was)
        arm = f"+{BP} {BR}" if BP else f"{BR} rows"
        rec["chunks"].append({"pos": pos, "i": i, "set": -1, "arm": arm, "rows": BR, "label": lab, "t0": t0, "t1": t1,
                              "wall_ms": (t1 - t0) / 1e6})
        if R0:
            print(f"[pf] step of {BR} rows at {pos:,} [{arm}] #{i}: {(t1 - t0) / 1e6:.0f} ms", flush=True)
open(link_tsv + ".stop", "w").close()
sp.wait(timeout=60)
with open(os.path.join(a.out, f"rank{a.rank}.chunks.json"), "w") as f:
    json.dump(rec, f, indent=1)
E.close()
