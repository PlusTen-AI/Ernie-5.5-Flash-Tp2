#!/bin/bash
# tpn.sh <name> <cmd...> — (Mac, development) the same command on every node of a ring (world = the length of
# site.local.sh NODES: the head first, then each worker in cable order as the head reaches it by ssh), one rank per
# node in its <image>:dev container — tools/tp2.sh's shape for world > 2, run by the server's own launcher on the head
# (server/control.py pair): the repo → <work>/src on the head and from there to every worker, the ring's cables probed
# (each rank's XX_LINKS, the head's address it reaches as XX_HEAD_IP, no NCCL), ranks N−1 … 1 detached, rank 0 last;
# a rank exiting non-zero or the time limit (XX_TPN_TIMEOUT s, default 1800) stops them all; containers removed after.
# "--rank R" is appended. Rank 0's screen lines print here; every rank's log → <work>/results/runs/tp<N>-<name>-<time>/
# on the head. XX_TPN_MODELS=0: no checkpoint folder mounted (a test without weights), else MODELS at /models (read
# only). Wrap it in the site's GPU lock (e.g. tools/pair.sh ABCD … for four nodes). Every node's GPU lock (the one
# tools/agent.sh --gpu takes: <work>/cache/gpu.lock, then gpu.share exclusive) is taken before any rank starts, in NODES
# order (head first — the order tools/tp2.sh takes A, B), and held for the whole run: no single-GPU run on a node
# overlaps a ring run. Every rank runs the head's <image>:dev — copied hop by hop to a node without it or with another
# build (server/control.py build_image: ~25 GB, minutes, under these locks).
set -uo pipefail
cd "$(dirname "$0")/.." && . tools/qlog.sh && . tools/dev.sh
n=${1:?name}; shift
[ $# -gt 0 ] || bad tpn "usage: tools/tpn.sh <name> <cmd...>"
[[ $n =~ ^[a-z0-9-]+$ ]] || bad tpn "name: lowercase letters, digits, -"
[ -n "${NODES+x}" ] && [ "${#NODES[@]}" -ge 3 ] || bad tpn "site.local.sh NODES: the ring's nodes, head first (3 or more)"
W=${#NODES[@]}
X=(--exclude .git --exclude .claude --exclude .venv --exclude '__pycache__' --exclude .DS_Store --exclude /ref
   --exclude /results --exclude /.work --exclude build --exclude CLAUDE.md --exclude tools/site.local.sh)
on A "mkdir -p $WORK/src" && hsync -a --delete "${X[@]}" ./ "$HEAD:$WORK/src/" || bad tpn "copy to ${HN} failed"
workers=$(IFS=,; echo "${NODES[*]:1}")
sets=(--set "cluster.world=$W" --set "cluster.nodes=$workers" --set cluster.worker= --set cluster.worker_addr=
      --set "paths.work=$WORK" --set "paths.weights=$MODELS/$CKPT")
mp=--models-parent
[ "$(penv TPN_MODELS)" = 0 ] && mp=--no-models
to=$(penv TPN_TIMEOUT)
cmd="$(printf '%q ' "$@")"
nd() {  # nd <index in NODES> <cmd>: the command on that node (a worker through the head)
  if [ "$1" = 0 ]; then to_head "$2"; else to_head "ssh -n -o BatchMode=yes ${NODES[$1]} $(printf %q "$2")"; fi; }
# the locks: each held by a sleep in a process group of its own (setsid; its id in $lk.g), so the release — also of a
# lock still waited for (stopped while queued) — ends the whole chain
lk=/tmp/$N_STEM-tpnlk-$n-$$ held=()
release() { local i; for i in ${held[@]+"${held[@]}"}; do
  nd "$i" "test -s $lk.g && kill -- -\$(cat $lk.g) 2>/dev/null; rm -f $lk $lk.g"; done; }
# stopped: every rank's container removed (the runner on the head may outlive this ssh), then the locks released
trap release EXIT
trap 'for i in "${!NODES[@]}"; do nd "$i" "docker rm -f $N_STEM-$n" >/dev/null 2>&1; done; exit 130' INT TERM
for i in "${!NODES[@]}"; do
  held+=("$i")
  nd "$i" "mkdir -p $WORK/cache && rm -f $lk $lk.g && { setsid bash -c 'echo \$\$ > $lk.g; exec flock $WORK/cache/gpu.lock \
    flock -x $WORK/cache/gpu.share bash -c \"echo 1 > $lk; exec sleep 14400\"' </dev/null >/dev/null 2>&1 & } &&
    until test -s $lk; do sleep 2; test -s $lk.g && ! kill -0 \$(cat $lk.g) 2>/dev/null && exit 1; done; test -s $lk" \
    || bad tpn "GPU lock on ${NODES[$i]} failed"
done
ok tpn "GPU locks held · ${NODES[*]}"
to_head "cd $WORK/src && env ${N_ENV}_CONTAINER=$N_CONTAINER-dev $(pass_env) python3 server/control.py pair $n \
  --timeout ${to:-1800} $mp $(printf '%q ' "${sets[@]}") -- $cmd"
