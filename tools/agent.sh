#!/bin/bash
# agent.sh <name> [--gpu] <cmd...> — (Mac, development) one private sandbox per parallel worker: the repo (Mac) →
# <work>/dev/<name>/src on A, then → B over CX7; <cmd> runs on the agent's home node in an <image>:dev container (cwd =
# that src, test extensions cached in <work>/dev/<name>/ext). Home node: A for the names in site.local.sh AGENT_HOME_A,
# else B — an agent compiles and times on one node (the extension cache is per node), and the two GPUs serve two halves
# of the agents at once. --gpu: wait for the node's GPU lock first, so only one timed GPU run at a time per node
# (compiles need no lock: build first without --gpu, then run the test with --gpu — the module is reused).
# XX_NODE=A|B|any (default: the home node): any, with --gpu, runs on whichever node's GPU lock frees first (B is tried
# first); without --gpu, any means the home node. A is used for single-GPU tests only while the pair is locked for
# development. XX_NODE=<a node of site.local.sh NODES, as the head reaches it> (e.g. a ring's third node): that node is
# the home — the sandbox copied there from the head, the run in its <image>:dev (it must have one: tools/tpn.sh copies
# the head's), its own <work>/cache/gpu.lock and gpu.share, the same mounts; its --clean takes the same XX_NODE.
# tools/watch.sh looks at the pair's two nodes only. Use another pair's node only while that pair is locked for you.
# Output streams here. Sandboxes are removed with: tools/agent.sh <name> --clean (or all: tools/agent.sh all --clean).
set -uo pipefail
cd "$(dirname "$0")/.." && . tools/qlog.sh && . tools/dev.sh
n=${1:?name}; shift
[[ $n =~ ^[a-z0-9-]+$ ]] || bad agent "name: lowercase letters, digits, -"
D=$WORK/dev/$n
in_nodes() { local i; [ -n "${NODES+x}" ] || return 1  # a worker of NODES (reached through the head)
  for ((i = 1; i < ${#NODES[@]}; i++)); do [ "${NODES[$i]}" = "$1" ] && return 0; done; return 1; }
onn() { case $1 in A|B|"$HN"|"$WN") on "$1" "$2" ;; *) to_head "ssh -n -o BatchMode=yes $1 $(printf %q "$2")" ;; esac; }
if [ "${1:-}" = --clean ]; then
  [ "$n" = all ] && D=$WORK/dev
  x=$(penv NODE); in_nodes "$x" && { onn "$x" "rm -rf ${D:?}" && ok agent "removed $D on $x"; exit; }
  on A "rm -rf ${D:?}" && on B "rm -rf ${D:?}" && ok agent "removed $D on $HN · $WN"
  exit
fi
# --gpu (a timed run): the GPU lock and the node's gpu.share exclusive — no build (gpu.share shared) runs beside a
# measurement on that node (compiles took CPU and memory bandwidth from timed runs: noisy ms)
lock=""; [ "${1:-}" = --gpu ] && { lock="flock $WORK/cache/gpu.lock flock -x $WORK/cache/gpu.share"; shift; }
[ $# -gt 0 ] || bad agent "no command"
X=(--exclude .git --exclude .claude --exclude .venv --exclude '__pycache__' --exclude .DS_Store --exclude /ref
   --exclude /results --exclude /.work --exclude build --exclude CLAUDE.md --exclude tools/site.local.sh)
home=B; for x in ${AGENT_HOME_A:-}; do [ "$x" = "$n" ] && home=A; done
node=$(penv NODE); node=${node:-$home}; [ -z "$lock" ] && [ "$node" = any ] && node=$home
case $node in A|B|"$HN"|"$WN"|any) to=$WORKER tn=$WN ;;
  *) in_nodes "$node" || bad agent "${N_ENV}_NODE=$node: A, B, any or a node of site.local.sh NODES"
     to=$node tn=$node ;; esac
on A "mkdir -p $D/src" && hsync -a --delete "${X[@]}" ./ "$HEAD:$D/src/" || bad agent "copy to $HN failed"
on A "ssh -n -o BatchMode=yes $to 'mkdir -p $D/src $D/ext' && rsync -a --delete -e 'ssh -o BatchMode=yes' $D/src/ $to:$D/src/" \
  || bad agent "copy ${HN}→$tn failed"
cmd="$(printf '%q ' "$@")"
# unlocked runs hold the node's gpu.share lock shared: a server window (integrator) takes it exclusive, and they wait
[ -z "$lock" ] && lock="flock -s $WORK/cache/gpu.share"
on A "mkdir -p $D/ext"
run() {  # run <node> <lock prefix>
  local pt; pt=$(penv PATCHES)
  onn "$1" "$2 docker run --rm --name $N_STEM-agent-$n-$$ --label project=$N_PROJECT --user 1000:1000 -e HOME=/tmp \
  -e HF_HOME=/tmp/hf -e ${N_ENV}_EXT_CACHE=/work/dev/$n/ext ${pt:+-e ${N_ENV}_PATCHES=$pt} --gpus all \
  -v $WORK:/work -v $MODELS:/models:ro -w /work/dev/$n/src $N_IMAGE:dev $cmd"
}
if [ "$node" != any ]; then run "$node" "$lock"; exit; fi
# any: take the first free GPU lock (flock -n exits 75 when the lock is held), B first; poll every 10 s
while :; do
  for nd in B A; do
    run "$nd" "flock -n -E 75 $WORK/cache/gpu.lock flock -x $WORK/cache/gpu.share"; rc=$?
    [ $rc = 75 ] || exit $rc
  done
  sleep 10
done
