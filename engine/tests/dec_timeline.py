#!/usr/bin/env python3
"""dec_timeline.py — where a decode verify step's wall goes, measured as served: max(B) slots, the KV pool (and its
step graph set when the model has one), the drafter loaded (not run), the run's world (tools/tpn.sh: the ring;
tools/tp2.sh: two ranks). Each slot prefilled with conc_prof's content (--content: its request after its filler,
rotated per slot, --ctx tokens, the server's template path); then per --shapes entry B×n (B sequences of n rows, kind
VERIFY, all logits; the slots rewound to the prompt's end before every step):
  graph   --steps steps as served (P201 step graphs where the cache has the shape, else eager): host wall each
  eager   the same steps with P201 step_graph off (the same plan, launched call by call): host wall each
  traced  the eager steps with the trace (XX_COMM_TRACE / _FILE / _EVENTS: the asynchronous collectives and joins;
          XX_OP_TRACE: each op's start / end and each plan collective's (+ 2 / + 3) as points of its stream), window
          d<B>x<n>s<i>
  nodes   (a binding with graph_stats) the step's graph node count (graph_stats' node total before / after the shape
          is captured: --graph-set NAME off for it — MODEL: a patch that freezes the step graphs to a serving set; the
          LRU cache then captures any shape at its second sight — else the graphs dropped first by mem_reclaim): the
          kernels, copies and event nodes a step launches
A step graph replays no host code, so the trace cannot see inside one: the traced arm is the eager one. Through
tools/tpn.sh (appends --rank; the head's address as XX_HEAD_IP), or tools/tp2.sh (appends --rank --head-ip):
  tools/pair.sh ABCD tools/tpn.sh dec python3 engine/tests/dec_timeline.py [--shapes 1x1,1x6,4x4] [--prompts FILE:KEY]
Writes <--out>/rank<R>.steps.json (per shape: the walls of each arm, the node count) and the trace <--out>/comm.rank<R>
(at close): engine/tests/timeline_layer.py <out>/comm.rank<R> d<B>x<n>s<i> <layer> prints one layer of a traced step.
--content C   conc_prof.py's content (the first of the list): 'code' (its code request on doc_long), name=FILE (a json
              with request and filler); default 'prose' = engine/tests/prose_prompt.json when the model has it, else code.
--prompts     doc_long's tokens (ext.doc_tokens): 'FILE:KEY' of a json in the tree (every rank the same tokens), else
              tools/ref's prompts.json (default) or a file with prompt_ids.
--idx-lists FILE (print only, before the steps; MODEL: a binding with set_taps / taps and an index-list tap): slot 0's
              last prompt chunk again with taps — per selecting layer and --idx-lane lane the pair unions of the index
              lists (|list(2k) ∪ list(2k + 1)|: a gathered pair kernel's work), lane 0's lists saved (int16, −1 none);
              --idx-tap the tap's name ([layers, rows, K] int32), --idx-layers the tap's layers' numbers (labels)."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import conc_prof  # noqa: E402  (its contents: request + filler through the server's template)
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import settings  # noqa: E402
import torch  # noqa: E402

SV = settings.defaults(ROOT)[0]["server"]
PROSE = os.path.join(HERE, "prose_prompt.json")  # MODEL: the prose content, when the model has one
ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""),
                help="rank 0's address (default XX_HEAD_IP: tools/tpn.sh; tools/tp2.sh appends --head-ip)")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--prompts", default="", help="doc_long: FILE:KEY (a json in the tree) or a prompts.json (ext.doc_tokens)")
ap.add_argument("--content", default="prose" if os.path.exists(PROSE) else "code",
                help="conc_prof's content: code, prose (engine/tests/prose_prompt.json) or name=FILE")
ap.add_argument("--shapes", default="1x1,1x6,4x4", help="B×n: B sequences of n verify rows")
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--chunk", type=int, default=SV["chunk"], help="prefill rows a step (default serve.toml server.chunk)")
ap.add_argument("--pool", type=float, default=None, help="the KV pool with this many GiB kept free (default: the "
                "model's serving server.memory_free_gib — settings.pool_args)")
ap.add_argument("--pool-cap", type=float, default=None, help="the KV pool's GiB at most (default: the serving "
                "server.kv_pool_gib; 0 = no cap)")
ap.add_argument("--graph-set", default="", help="MODEL: the patch that freezes the step graphs to a serving set (off for "
                "the node count)")
ap.add_argument("--out", default="/work/results/dec_timeline")
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--events", type=int, default=500000, help="the trace's CUDA events (made at init)")
ap.add_argument("--idx-lists", default="", help="(print only) slot 0's last prompt chunk's index lists: pair unions a "
                "selecting layer and lane, lane 0's lists saved to this file (rank 0)")
ap.add_argument("--idx-rows", type=int, default=256, help="tapped rows a pass of --idx-lists")
ap.add_argument("--idx-tap", default="sel", help="--idx-lists: the tap holding the index lists ([layers, rows, K])")
ap.add_argument("--idx-layers", default="", help="--idx-lists: the tap's layers' numbers, e.g. 0,1,2,6 (default: 0, 1, …)")
ap.add_argument("--idx-lane", type=int, default=1024, help="--idx-lists: rows a lane")
a = ap.parse_args()
R0 = a.rank == 0
if not a.head_ip:
    raise SystemExit(f"no head address: {names.env('HEAD_IP')} or --head-ip (tools/tpn.sh / tools/tp2.sh pass it)")
os.makedirs(a.out, exist_ok=True)
SH = [tuple(int(v) for v in x.split("x")) for x in a.shapes.split(",") if x]
S = max(b for b, _ in SH)
CH = a.chunk
known = settings.patch_names(ROOT)
if a.graph_set and a.graph_set not in known:
    raise SystemExit(f"--graph-set {a.graph_set}: not a patch of this engine (engine/src/model/patches.def)")
SG = "step_graph" in known  # P201 (the frame's): without it every step runs eagerly
W, LINKS = ext.run_world()

os.environ[names.env("COMM_TRACE_FILE")] = os.path.join(a.out, "comm")
os.environ[names.env("COMM_TRACE_EVENTS")] = str(a.events)
os.environ[names.env("OP_TRACE")] = "1"
os.environ[names.env("COMM_TRACE")] = ""
table = ext.rank_table(a.model, a.rank, W, "dect")
LR = max((1 + M.DRAFTS) * S, 64)  # (server/main.py's logit rows)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, table, a.rank, a.head_ip, a.port, S, a.ctx + CH, CH, LR, pool=True, world=W,
                    links=LINKS))
ext.after_init(E, M)
npool = E.kv_pool_init(*settings.pool_args(ROOT, a.pool, a.pool_cap), True)  # the served pool
doc_long = ext.doc_tokens(a.prompts)
spec = a.content.strip()
if spec == "prose":
    spec = f"prose={PROSE}"
cont, _ = conc_prof.contents(spec, a.model, doc_long)
_, code, filler = cont[0]
vids = []
for b in range(S):  # conc_prof's prefill: each slot its own rotation of the filler + the request
    r = (997 * b) % len(filler)
    fill = (filler[r:] + filler[:r]) * (a.ctx // len(filler) + 2)
    ids = fill[:max(0, a.ctx - len(code))] + code
    n_all = len(ids)
    E.reset(b)
    for c0 in range(0, n_all, CH):
        n = min(CH, n_all - c0)
        if c0 + n < n_all:
            E.fill(iface.PROMPT, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], [ids[c0 + n]])
        else:
            E.step(iface.LAST, ids[c0:c0 + n], list(range(c0, c0 + n)), [b], [0, n], False, [])
    vids.append(fill[a.ctx - len(code):a.ctx - len(code) + 16])  # (the verify rows: filler tokens after the prompt's)
P = n_all
torch.cuda.synchronize()
if R0:
    print(f"[dec] world {W} · pool {npool} chunks · {S} slots prefilled to {P} tokens ({cont[0][0] or 'code'}, request "
          f"{len(code)}) · shapes {SH} · {a.steps} steps an arm", flush=True)

if a.idx_lists:
    if not (hasattr(E, "set_taps") and hasattr(E, "taps")):
        raise SystemExit("--idx-lists: this engine's binding has no set_taps / taps")
    # (print only: slot 0's last prompt chunk again, eager with taps — the same lists and KV rows — in --idx-rows blocks
    # of rows (a tapped row holds the model's tap buffers); per selecting layer and lane the pair unions
    # |list(2k) ∪ list(2k + 1)|, lane 0's lists saved (int16 positions, −1 none) by rank 0)
    LN = a.idx_lane
    r0 = (P - 1) // CH * CH
    fill0 = (filler * (a.ctx // len(filler) + 2))[:max(0, a.ctx - len(code))] + code
    rows_all = P - r0
    union = {}  # (tap layer index, lane) → [pair unions]
    lane0 = []
    K = 0
    for q0 in range(0, rows_all, a.idx_rows):
        E.set_taps(list(range(q0, min(rows_all, q0 + a.idx_rows))))
        E.set_history(0, r0)
        E.step(iface.LAST, fill0[r0:P], list(range(r0, P)), [0], [0, P - r0], False, [])
        tp = E.taps()
        if a.idx_tap not in tp:
            raise SystemExit(f"--idx-tap {a.idx_tap}: not a tap of this engine ({', '.join(sorted(tp))})")
        sel = tp[a.idx_tap]  # [layers, rows, K] int32
        K = sel.shape[2]
        if R0:
            s = torch.sort(torch.cat([sel[:, 0::2], sel[:, 1::2]], dim=2), dim=2).values
            u = (s[:, :, 1:] != s[:, :, :-1]).sum(2) + 1 - (s[:, :, 0] < 0).int()  # (−1 is not a position)
            for L in range(u.shape[0]):
                for k, x in enumerate(u[L].tolist()):
                    union.setdefault((L, (q0 + 2 * k) // LN), []).append(x)
            if q0 < LN:
                lane0.append(sel.to(torch.int16).cpu())
        del sel, tp
    E.set_taps([])
    torch.cuda.empty_cache()
    if R0:
        nl = max(L for L, _ in union) + 1
        lab = [int(x) for x in a.idx_layers.split(",") if x] or list(range(nl))
        if len(lab) != nl:
            raise SystemExit(f"--idx-layers: {len(lab)} numbers for the tap's {nl} layers")
        torch.save({"layers": lab, "rows_from": r0, "lists": torch.cat(lane0, dim=1)[:, :LN]}, a.idx_lists)
        for fi, L in enumerate(lab):
            print(f"[dec] idx pairs L{L}: " + " · ".join(
                f"lane {k} mean {sum(v) / len(v):.0f} max {max(v)}" for k in range(-(-rows_all // LN))
                for v in [union.get((fi, k), [0])]) + f" (|list(2k) ∪ list(2k+1)| of {2 * K})", flush=True)
        print(f"[dec] lane 0's lists (rows {r0}…{r0 + LN - 1}, {nl} layers) → {a.idx_lists}", flush=True)


def step(B, n):
    for b in range(B):
        E.set_history(b, P)
    E.step(iface.VERIFY, [t for v in vids[:B] for t in v[:n]], [q for _ in range(B) for q in range(P, P + n)],
           list(range(B)), [b * n for b in range(B + 1)], True, [])


def walls(B, n, k, label=None):
    out = []
    for i in range(k):
        torch.cuda.synchronize()
        if label:
            os.environ[names.env("COMM_TRACE")] = f"{label}s{i}"
        t0 = time.monotonic_ns()
        step(B, n)
        torch.cuda.synchronize()
        t1 = time.monotonic_ns()
        if label:
            os.environ[names.env("COMM_TRACE")] = ""
        out.append((t1 - t0) / 1e6)
    return out


rec = {"rank": a.rank, "world": W, "pos": P, "shapes": []}
for B, n in SH:
    lab = f"d{B}x{n}"
    walls(B, n, 2)  # (warm: the shape's plan / graph in place)
    g = walls(B, n, a.steps)
    if SG:
        E.patch("step_graph", False)
    walls(B, n, 2)
    e = walls(B, n, a.steps)
    t = walls(B, n, a.steps, lab)
    if SG:
        E.patch("step_graph", True)
    nodes = None
    if SG and hasattr(E, "graph_stats") and (a.graph_set or hasattr(E, "mem_reclaim")):
        if a.graph_set:  # (the node count: this shape captured by the LRU cache at its second sight)
            gs = E.patch_on(a.graph_set)
            E.patch(a.graph_set, False)
            walls(B, n, 1)
            n0 = E.graph_stats()["nodes"]
            walls(B, n, 1)
            nodes = E.graph_stats()["nodes"] - n0
            E.patch(a.graph_set, gs)
        else:  # (the step graphs dropped — iface mem_reclaim — then this shape captured again within two sights)
            E.mem_reclaim()
            n0 = E.graph_stats()["nodes"]
            walls(B, n, 2)
            nodes = E.graph_stats()["nodes"] - n0
    rec["shapes"].append({"B": B, "n": n, "label": lab, "graph_ms": g, "eager_ms": e, "traced_ms": t, "nodes": nodes})
    if R0:
        med = lambda v: sorted(v[1:])[len(v[1:]) // 2]  # noqa: E731
        print(f"[dec] {B}×{n} rows: wall graph {med(g):.1f} · eager {med(e):.1f} · traced {med(t):.1f} ms (median of "
              f"{a.steps - 1})" + (f" · graph nodes {nodes}" if nodes is not None else ""), flush=True)
with open(os.path.join(a.out, f"rank{a.rank}.steps.json"), "w") as f:
    json.dump(rec, f, indent=1)
E.close()
