#!/bin/bash
# preflight.sh [--need-gib N] [--allow-own] [--node A|B|AB] — before any GPU work or build: access, site guards (the
# model proxy idle, this pair on hold), GPU/containers idle, weights, work dir, CX7, base image. --allow-own: this
# project's containers may be running. --node: which nodes must be idle (default AB; A = the head, B = the worker —
# the site's pair, site.local.sh PAIR, e.g. C and D). Runs on the Mac (through JUMP when set), read-only.
set -uo pipefail
cd "$(dirname "$0")/.." && . tools/qlog.sh && . tools/dev.sh
NEED=100; OWN=0; NODES=AB
while [ $# -gt 0 ]; do case $1 in --need-gib) NEED=$2; shift 2;; --allow-own) OWN=1; shift;; --node) NODES=$2; shift 2;; *) shift;; esac; done
Q=$MODELS/$CKPT
# the checkpoint's weight files (MODEL: server/model.py WEIGHT_GLOBS, as ./start.sh check counts them; default *.safetensors)
GL=$(python3 -c 'import sys; sys.path.insert(0, "server"); import model; print(" ".join(getattr(model, "WEIGHT_GLOBS", ("*.safetensors",))))' 2>/dev/null)
GL=${GL:-*.safetensors}
# cluster.weights_on (XX_CLUSTER_WEIGHTS_ON > serve.local.toml > serve.model.toml > serve.toml; read by line here — the
# Mac's python may have no tomllib): "rank" = each node holds only its own rank's part (rank.json beside the files), so
# A (rank 0) and B (rank 1) are each checked against their own rank.json instead of against each other
WO=$(penv CLUSTER_WEIGHTS_ON)
[ -n "$WO" ] || WO=$(python3 -c 'import re, sys
v = "both"
for f in sys.argv[1:]:
    sec = ""
    try:
        lines = open(f).read().splitlines()
    except OSError:
        continue
    for x in lines:
        x = x.split("#", 1)[0].strip()
        m = re.fullmatch(r"\[\s*([^\]]+?)\s*\]", x)
        if m:
            sec = m.group(1)
        m = re.fullmatch(r"weights_on\s*=\s*\"([^\"]*)\"", x)
        if m and sec == "cluster":
            v = m.group(1)
print(v)' serve.toml serve.model.toml serve.local.toml 2>/dev/null)
NODE='
echo host=$(hostname)
echo cont=$(docker ps --format "{{.Names}}:{{.Label \"project\"}}" | tr "\n" " ")
echo apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | tr "\n" " " | tr -d ",")
echo util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
echo mem=$(awk "/MemAvailable/{printf \"%d\",\$2/1048576}" /proc/meminfo)
echo idx=$(md5sum < '$Q'/model.safetensors.index.json 2>/dev/null | cut -c1-8)
echo shards=$(cd '$Q' 2>/dev/null && ls '"$GL"' 2>/dev/null | wc -l)
echo sbytes=$(cd '$Q' 2>/dev/null && stat -c %s '"$GL"' 2>/dev/null | awk "{s+=\$1} END{print s+0}")
echo rank=$(cd '$Q' 2>/dev/null && python3 -c "import json, os
j = json.load(open(\"rank.json\"))
b = [f for f, v in j[\"files\"].items() if not os.path.isfile(f) or os.path.getsize(f) != v[0]]
print(j[\"rank\"], j[\"world\"], len(b), len(j[\"files\"]), sum(v[0] for v in j[\"files\"].values()) >> 30,
      (j[\"source\"] + \"/\" + j[\"rules\"] + \"/\" + j[\"files\"][\"config.json\"][1][:8]).replace(\" \", \"_\"))" 2>/dev/null)
echo work=$([ -w '$WORK' ] && echo ok || echo missing)
echo disk=$(df -BG --output=avail '$(dirname "$WORK")' 2>/dev/null | tail -1 | tr -dc 0-9)
echo base=$(docker images -q nvcr.io/nvidia/pytorch:26.07-py3 | cut -c1-12)
'
CX='for ip in '"${WORKER_CX[*]}"'; do ping -c1 -W1 -M do -s 8972 $ip >/dev/null 2>&1 && echo "cx_$ip=ok" || echo "cx_$ip=fail"; done'
P="{ $NODE $CX; } | sed 's/^/A_/'; ssh -n -o ConnectTimeout=8 -o BatchMode=yes $WORKER $(printf %q "$NODE") | sed 's/^/B_/'"
if [ -n "$JUMP" ]; then R=$(ssh -o ConnectTimeout=8 -o BatchMode=yes "$JUMP" "ssh -o ConnectTimeout=8 -o BatchMode=yes $HEAD $(printf %q "$P")" 2>/dev/null)
else R=$(ssh -o ConnectTimeout=8 -o BatchMode=yes "$HEAD" "$P" 2>/dev/null); fi
v() { grep -m1 "^$1=" <<< "$R" | cut -d= -f2-; }
[ "$(v A_host)" = "$HEAD_HOSTNAME" ] || bad "pre access" "$HN unreachable${JUMP:+ (through $JUMP)}"
[ "$(v B_host)" = "$WORKER_HOSTNAME" ] || bad "pre access" "$WN unreachable (through $HN)"
ok "pre access" "$HN · $WN${JUMP:+ (through $JUMP)}"
if [ -n "${GUARD_SWAP:-}" ]; then
  run=$(curl -s -m 8 ${GUARD_KEY:+-H "Authorization: Bearer $GUARD_KEY"} "$GUARD_SWAP/running" | python3 -c 'import json,sys; print(len(json.load(sys.stdin).get("running") or []))' 2>/dev/null)
  [ "$run" = 0 ] || bad "pre model proxy" "$GUARD_SWAP /running: ${run:-no answer} model(s) — must be empty"
  ok "pre model proxy" "nothing running"
fi
if [ -n "${GUARD_ROUTER:-}" ]; then
  h=$(curl -s -m 8 ${GUARD_KEY:+-H "Authorization: Bearer $GUARD_KEY"} "$GUARD_ROUTER/router/status" | python3 -c '
import json,sys; p={x["pair"]:x for x in json.load(sys.stdin)["pairs"]}; print("yes" if "'"$GUARD_PAIR"'" in (p["'"$GUARD_PAIR"'"].get("hold") or []) else "no")' 2>/dev/null)
  [ "$h" = yes ] || bad "pre hold" "$GUARD_PAIR is not on hold (${h:-no answer}) — hold the pair first (the site's router lock)"
  ok "pre hold" "$GUARD_PAIR on hold"
fi
for n in A B; do
  L=$([ $n = A ] && echo "$HN" || echo "$WN")
  c=$(v ${n}_cont); f=$(tr ' ' '\n' <<< "$c" | grep . | grep -v ":$N_PROJECT\$" | cut -d: -f1 | paste -sd, -)
  o=$(tr ' ' '\n' <<< "$c" | grep ":$N_PROJECT\$" | cut -d: -f1 | paste -sd, -)
  [ -z "$f" ] || bad "pre containers $L" "foreign containers running: $f"
  [[ $NODES == *$n* ]] || { ok "pre GPU $L" "not needed · no foreign containers"; continue; }
  [ -z "$o" ] || [ $OWN = 1 ] || bad "pre containers $L" "this project's containers still running: $o"
  [ $OWN = 1 ] && { ok "pre GPU $L" "no foreign containers · this project ${o:-none}"; continue; }
  a=$(v ${n}_apps); u=$(v ${n}_util); m=$(v ${n}_mem)
  [ -z "$a" ] || bad "pre GPU $L" "GPU processes running: $a"
  [ "${u:-100}" -lt 5 ] || bad "pre GPU $L" "utilization ${u}%"
  [ "${m:-0}" -ge "$NEED" ] || bad "pre GPU $L" "free memory ${m} GiB (need ${NEED})"
  ok "pre GPU $L" "idle · utilization ${u}% · ${m} GiB free"
done
if [ "$WO" = rank ]; then  # each node its own rank's part: rank, its files at their sizes, one split on both
  for n in A B; do
    L=$([ $n = A ] && echo "$HN" || echo "$WN"); want=$([ $n = A ] && echo 0 || echo 1)
    read -r rk w nb nf gb src <<< "$(v ${n}_rank)"
    [ -n "$rk" ] || bad "pre weights" "$L: no rank part at $Q (cluster.weights_on rank: rank.json beside the files)"
    [ "$rk" = "$want" ] || bad "pre weights" "$L: $Q is rank $rk of $w, this node is rank $want"
    [ "$nb" = 0 ] || bad "pre weights" "$L: $nb of $nf files of rank.json missing or of another size"
  done
  [ "$(v A_rank | cut -d' ' -f2,6)" = "$(v B_rank | cut -d' ' -f2,6)" ] \
    || bad "pre weights" "${HN}·$WN parts of another split (rank.json world / source / rules / config)"
  read -r _ w _ nf gb src <<< "$(v A_rank)"
  ok "pre weights" "rank parts (cluster.weights_on rank) · $HN rank 0 · $WN rank 1 of $w · $nf files · ~$gb GiB each · $src"
else
[ "$(v A_shards)" -gt 0 ] 2>/dev/null && [ "$(v A_shards)" = "$(v B_shards)" ] \
  || bad "pre weights" "shard count $HN $(v A_shards) / $WN $(v B_shards) (MODEL: the checkpoint's shard count, equal on both)"
[ "$(v A_idx)" = "$(v B_idx)" ] && [ -n "$(v A_idx)" ] && [ "$(v A_sbytes)" = "$(v B_sbytes)" ] \
  || bad "pre weights" "${HN}·$WN differ · index $(v A_idx)/$(v B_idx) · bytes $(v A_sbytes)/$(v B_sbytes)"
ok "pre weights" "$(v A_shards) shards · $(( $(v A_sbytes) / 1073741824 )) GiB · index $(v A_idx) · $HN=$WN"
fi
for n in A B; do
  L=$([ $n = A ] && echo "$HN" || echo "$WN")
  [ "$(v ${n}_work)" = ok ] || bad "pre work dir $L" "$WORK missing or not writable"
  [ "$(v ${n}_disk)" -ge 300 ] || bad "pre work dir $L" "disk free $(v ${n}_disk) GB (need 300)"
done
ok "pre work dir" "$HN $(v A_disk) GB · $WN $(v B_disk) GB free"
for ip in "${WORKER_CX[@]}"; do [ "$(v A_cx_$ip)" = ok ] || bad "pre CX7" "${HN}→$WN jumbo ping failed ($ip)"; done
ok "pre CX7" "${HN}→$WN jumbo ping OK on both rails"
for n in A B; do [ -n "$(v ${n}_base)" ] || bad "pre image" "nvcr.io/nvidia/pytorch:26.07-py3 missing on $([ $n = A ] && echo "$HN" || echo "$WN")"; done
ok "pre image" "base $(v A_base) on $HN · $WN"
