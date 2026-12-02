#!/bin/bash
# tpn.sh <name> <cmd...> — (Mac, development) the same command on every node of a ring (world = the length of
# site.local.sh NODES: the head first, then each worker in cable order as the head reaches it by ssh), one rank per
# node in its <image>:dev container — tools/tp2.sh's shape for world > 2, run by the server's own launcher on the head
# (server/control.py pair): the repo → <work>/src on the head and from there to every worker, the ring's cables probed
# (each rank's XX_LINKS, the head's address it reaches as XX_HEAD_IP, no NCCL), ranks N−1 … 1 detached, rank 0 last;
# a rank exiting non-zero or the time limit (XX_TPN_TIMEOUT s, default 1800) stops them all; containers removed after.
# "--rank R" is appended. Rank 0's screen lines print here; every rank's log → <work>/results/runs/tp<N>-<name>-<time>/
# on the head. XX_TPN_MODELS=0: no checkpoint folder mounted (a test without weights), else MODELS at /models (read
# only). Wrap it in the site's GPU lock (e.g. tools/pair.sh ABCD … for four nodes).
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
to_head "cd $WORK/src && env ${N_ENV}_CONTAINER=$N_CONTAINER-dev $(pass_env) python3 server/control.py pair $n \
  --timeout ${to:-1800} $mp $(printf '%q ' "${sets[@]}") -- $cmd"
