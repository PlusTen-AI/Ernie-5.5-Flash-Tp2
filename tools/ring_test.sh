#!/bin/bash
# ring_test.sh build | loop <i> [N] | run | clean — (Mac, development) the ring transport's test
# (engine/tests/test_ring.cu: bits against a CPU reference and between ranks, µs a call) on the ring's nodes, one rank
# per node in a container. Not part of the serving recipe; this site's names come from the environment only:
#   RING_JUMP   how this Mac reaches the hop node by ssh (rank 0's node)
#   RING_NODES  the ring in rank order, as the hop node reaches each by ssh ("-" = the hop node itself), e.g.
#               "- node-b node-c node-d" — ranks 0 1 2 3, the cables 0–1, 1–2, 2–3, 3–0
#   RING_WORK   an absolute work folder, the same path on every node (made here, removed by `clean`)
#   RING_IMAGE  an image with nvcc and rdma-core, present on every node under the same ID (checked)
#   RING_LABEL  container label project=… and name prefix (default plus-ring) · RING_PORT (29610) · RING_OUT (logs on
#               this Mac, default results/ring/<time>) · RING_GUARD_SWAP (optional: a model proxy's /running that
#               must be empty) · RING_GUARD_WAIT (s, default 0: how long to wait for other containers to end)
# build   sources → the hop node, nvcc in the image there (no GPU), the binary → every node
# loop    protocol check on node i: N ranks (default 4) as threads on its GPU (8 blocks a call each), every rail looped back on the
#         node's two rails toward its next neighbour (no cables, no timing)
# run     the link probe (each node's RDMA interfaces; neighbours by shared subnets, rails in subnet order; each
#         rail checked by `ip route get <peer>` on the node → interface → RDMA device; the GID is the engine's search),
#         then every rank: ranks 1 … N−1 detached, rank 0 in front; any rank failing or a time limit takes all down
# clean   this label's containers and RING_WORK on every node
# GPU runs (loop, run) go through the site's pair lock by the caller (e.g. tools/pair.sh ABCD common/tools/ring_test.sh run).
set -uo pipefail
cd "$(dirname "$0")/.." && . tools/names.sh  # (an engine export: the build's names and its patches.def)
: "${RING_JUMP:?}" "${RING_NODES:?}" "${RING_WORK:?}" "${RING_IMAGE:?}"
LABEL=${RING_LABEL:-plus-ring}; PORT=${RING_PORT:-29610}
case $RING_WORK in /*) ;; *) echo "[ring] RING_WORK must be absolute"; exit 2 ;; esac
read -r -a NODES <<<"$RING_NODES"; N=${#NODES[@]}
[ "$N" -ge 3 ] || { echo "[ring] RING_NODES: 3 or more nodes"; exit 2; }
on() {  # on <i> <cmd> — run on node i (stdin closed)
  local n=${NODES[$1]}
  if [ "$n" = - ]; then ssh -n -o BatchMode=yes "$RING_JUMP" "$2"
  else ssh -n -o BatchMode=yes "$RING_JUMP" "ssh -n -o BatchMode=yes $n $(printf %q "$2")"; fi
}
on_in() {  # on_in <i> <cmd> — the same with this script's stdin passed on
  local n=${NODES[$1]}
  if [ "$n" = - ]; then ssh -o BatchMode=yes "$RING_JUMP" "$2"
  else ssh -o BatchMode=yes "$RING_JUMP" "ssh -o BatchMode=yes $n $(printf %q "$2")"; fi
}
say() { echo "[ring] $*"; }
die() { echo "[ring] $*"; exit 1; }

# the node's RDMA-backed IPv4 interfaces, or (with peer addresses) the route to each: dev, src, RDMA device
PROBE='
import json, os, subprocess, sys
def hca(dev):
    p = f"/sys/class/net/{dev}/device/infiniband"
    h = sorted(os.listdir(p)) if os.path.isdir(p) else []
    return h[0] if h else ""
if len(sys.argv) < 2:
    out = []
    for dev in sorted(os.listdir("/sys/class/net")):
        h = hca(dev)
        a = subprocess.run(["ip", "-4", "-o", "addr", "show", "dev", dev], capture_output=True, text=True).stdout.split()
        if not h or "inet" not in a:
            continue
        ip, pre = a[a.index("inet") + 1].split("/")
        st = open(f"/sys/class/infiniband/{h}/ports/1/state").read().split(":")[-1].strip()
        out.append({"dev": dev, "hca": h, "ip": ip, "prefix": int(pre), "state": st})
else:
    out = []
    for peer in sys.argv[1:]:
        r = subprocess.run(["ip", "-o", "route", "get", peer], capture_output=True, text=True).stdout.split()
        dev = r[r.index("dev") + 1] if "dev" in r else ""
        src = r[r.index("src") + 1] if "src" in r else ""
        out.append({"peer": peer, "dev": dev, "src": src, "hca": hca(dev) if dev else ""})
print(json.dumps(out))
'
probe_all() {  # → $T/links.<r> per rank ("next=…;prev=…"), $T/loop.<i> (hca,hca ip,ip toward next)
  local i
  for ((i = 0; i < N; i++)); do
    on_in $i "python3 - " <<<"$PROBE" > "$T/if.$i" || die "probe on node $i failed"
  done
  python3 - "$T" "$N" <<'EOF' || die "no ring found in the interfaces (see $T/if.*)"
import ipaddress, json, sys
T, N = sys.argv[1], int(sys.argv[2])
nodes = [json.load(open(f"{T}/if.{i}")) for i in range(N)]
def net(e): return ipaddress.IPv4Network(f"{e['ip']}/{e['prefix']}", strict=False)
def shared(a, b):  # rails of the cable a–b: subnets on both, in subnet order (the same order at both ends)
    out = []
    for x in nodes[a]:
        for y in nodes[b]:
            if x["state"] == "ACTIVE" and y["state"] == "ACTIVE" and net(x) == net(y) and x["ip"] != y["ip"]:
                out.append((net(x), x, y))
    return [(x, y) for _, x, y in sorted(out, key=lambda t: t[0])]
for r in range(N):
    nx, pv = shared(r, (r + 1) % N), shared(r, (r - 1) % N)
    if not nx or not pv or len(nx) != len(pv):
        sys.exit(f"node {r}: {len(nx)} rails toward next, {len(pv)} toward prev")
    json.dump({"next": [[x["ip"], y["ip"]] for x, y in nx], "prev": [[x["ip"], y["ip"]] for x, y in pv]},
              open(f"{T}/pairs.{r}", "w"))
    with open(f"{T}/loop.{r}", "w") as f:
        f.write(",".join(x["hca"] for x, _ in nx) + " " + ",".join(x["ip"] for x, _ in nx) + "\n")
EOF
  for ((i = 0; i < N; i++)); do  # the route to each neighbour address: interface → RDMA device, source = our rail
    local peers; peers=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(" ".join(p for s in ("next","prev") for _,p in d[s]))' "$T/pairs.$i")
    on_in $i "python3 - $peers" <<<"$PROBE" > "$T/route.$i" || die "route probe on node $i failed"
    python3 - "$T" "$i" > "$T/links.$i" <<'EOF' || die "node $i: a neighbour is not routed over its cable (see $T/route.$i)"
import json, sys
T, i = sys.argv[1], sys.argv[2]
d, rt = json.load(open(f"{T}/pairs.{i}")), {x["peer"]: x for x in json.load(open(f"{T}/route.{i}"))}
side = []
for s in ("next", "prev"):
    rails = []
    for ip, peer in d[s]:
        x = rt[peer]
        if x["src"] != ip or not x["hca"]:
            sys.exit(f"route to {peer}: dev {x['dev']} src {x['src']} (expected source {ip})")
        rails.append(f"{x['hca']}/{ip}/{peer}")
    side.append(s + "=" + "+".join(rails))
print(";".join(side))
EOF
  done
}

same_image() {  # the image on every node, one ID
  local i id0 id
  id0=$(on 0 "docker image inspect -f '{{.Id}}' $RING_IMAGE" 2>/dev/null) || die "$RING_IMAGE missing on node 0"
  for ((i = 1; i < N; i++)); do
    id=$(on $i "docker image inspect -f '{{.Id}}' $RING_IMAGE" 2>/dev/null)
    [ "$id" = "$id0" ] || die "$RING_IMAGE differs or is missing on node $i (${id:-none} vs $id0)"
  done
}
guard() {  # guard [i] — nothing else on the GPUs (node i, or every node): no other containers, the model proxy idle
  local i c
  local t0=$SECONDS said=""
  for i in ${1:-$(seq 0 $((N - 1)))}; do
    while c=$(on $i "docker ps --format '{{.Names}}'" | grep -v "^$LABEL-" | tr '\n' ' '); [ -n "$c" ]; do
      [ $((SECONDS - t0)) -lt "${RING_GUARD_WAIT:-0}" ] || die "node $i runs containers: ${c}— not starting"
      [ -n "$said" ] || { say "node $i runs containers: ${c}— waiting ≤ ${RING_GUARD_WAIT}s"; said=1; }
      sleep 15
    done
  done
  if [ -n "${RING_GUARD_SWAP:-}" ]; then
    c=$(on 0 "curl -s -m 5 $RING_GUARD_SWAP/running") || die "model proxy check failed"
    python3 -c 'import json,sys; d=json.loads(sys.argv[1]); r=d.get("running", d) if isinstance(d, dict) else d; sys.exit(1 if r else 0)' "$c" \
      || die "model proxy has models running: $c"
  fi
}
DOCK="--label project=$LABEL --user 1000:1000 -e HOME=/tmp --gpus all --ipc=host --network host --device /dev/infiniband"
DOCK="$DOCK --cap-add IPC_LOCK --ulimit memlock=-1:-1 -v $RING_WORK:/work -w /work -e ${N_ENV}_RDMA_TIMEOUT_S=30 -e ${N_ENV}_RING_BOOT_S=120"
down() { local i; for ((i = 0; i < N; i++)); do on $i "docker rm -f $(printf "$LABEL-r%d " $(seq 0 $((N - 1)))) $LABEL-loop >/dev/null 2>&1"; done; }

T=$(mktemp -d "${TMPDIR:-/tmp}/ring.XXXXXX"); trap 'rm -rf "$T"' EXIT
cmd=${1:-}; shift || true
case $cmd in
  build)
    same_image
    on 0 "mkdir -p $RING_WORK/src/engine/tests $RING_WORK/bin" || die "mkdir on node 0"
    rsync -a --delete --exclude '__pycache__' engine/src "$RING_JUMP:$RING_WORK/src/engine/" \
      && rsync -a engine/tests/test_ring.cu "$RING_JUMP:$RING_WORK/src/engine/tests/" || die "copy to node 0 failed"
    on 0 "docker run --rm --name $LABEL-build --label project=$LABEL --user 1000:1000 -e HOME=/tmp -v $RING_WORK:/work \
      -w /work/src $RING_IMAGE nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a --expt-relaxed-constexpr \
      -lineinfo -DPLUS_NS=$N_SHORT -DPLUS_ENVP=$N_ENV -D${N_ENV}_PATCH=PLUS_PATCH -I engine/src engine/src/kernels/comm/ring.cu \
      engine/src/model/patches.cc engine/tests/test_ring.cu -libverbs -o /work/bin/test_ring" || die "build failed"
    for ((i = 1; i < N; i++)); do
      n=${NODES[$i]}
      on 0 "ssh -n -o BatchMode=yes $n 'mkdir -p $RING_WORK/bin' && rsync -a -e 'ssh -o BatchMode=yes' $RING_WORK/bin/test_ring $n:$RING_WORK/bin/" \
        || die "binary → node $i failed"
    done
    say "built · $(on 0 "ls -la $RING_WORK/bin/test_ring" | awk '{print $5}') B on $N nodes"
    ;;
  loop)
    i=${1:?node}; R=${2:-4}
    guard $i; probe_all
    read -r h a < "$T/loop.$i"
    say "loop on node $i · $R ranks · rails $h ($a)"
    on $i "docker rm -f $LABEL-loop >/dev/null 2>&1; timeout 300 docker run --rm --name $LABEL-loop $DOCK -e ${N_ENV}_RING_BLOCKS=8 -e ${N_ENV}_RING_BULK_BLOCKS=8 $RING_IMAGE \
      /work/bin/test_ring --loop $R --hca $h --ip $a --port $PORT"
    rc=$?; on $i "docker rm -f $LABEL-loop >/dev/null 2>&1"; exit $rc
    ;;
  run)
    guard; same_image; probe_all
    OUT=${RING_OUT:-results/ring/$(date +%Y%m%d-%H%M%S)}; mkdir -p "$OUT"
    for ((i = 0; i < N; i++)); do say "rank $i · $(cat "$T/links.$i")"; cp "$T/links.$i" "$OUT/links.$i"; done
    down
    trap 'down; rm -rf "$T"' EXIT; trap 'exit 130' INT TERM
    for ((i = N - 1; i >= 1; i--)); do
      on $i "docker run -d --name $LABEL-r$i $DOCK $RING_IMAGE /work/bin/test_ring --rank $i --world $N \
        --links '$(cat "$T/links.$i")' --port $PORT >/dev/null" || die "rank $i did not start"
    done
    on 0 "timeout 600 docker run --name $LABEL-r0 $DOCK $RING_IMAGE /work/bin/test_ring --rank 0 --world $N \
      --links '$(cat "$T/links.0")' --port $PORT" 2>&1 | tee "$OUT/rank0.log"
    rc=${PIPESTATUS[0]}
    for ((i = 1; i < N; i++)); do
      on $i "timeout 60 docker wait $LABEL-r$i >/dev/null 2>&1; docker logs $LABEL-r$i 2>&1; exit \$(docker inspect -f '{{.State.ExitCode}}' $LABEL-r$i 2>/dev/null || echo 1)" \
        > "$OUT/rank$i.log"
      r=$?; [ $r = 0 ] || { say "rank $i exit $r · tail:"; tail -5 "$OUT/rank$i.log"; rc=1; }
    done
    say "logs $OUT"; exit $rc
    ;;
  clean)
    down
    for ((i = 0; i < N; i++)); do
      on $i "rm -rf '$RING_WORK' && (rmdir '$(dirname "$RING_WORK")' 2>/dev/null; true)" && say "node $i · $RING_WORK removed"
    done
    ;;
  *) echo "usage: ring_test.sh build | loop <i> [N] | run | clean"; exit 2 ;;
esac
