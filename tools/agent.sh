#!/bin/bash
# agent.sh <name> [--gpu] <cmd...> — (Mac, development) one private sandbox per parallel worker: the repo (Mac) →
# <work>/dev/<name>/src on A, then → B over CX7; <cmd> runs on the agent's home node in an <image>:dev container (cwd =
# that src, test extensions cached in <work>/dev/<name>/ext). Home node: A for the names in site.local.sh AGENT_HOME_A,
# else B — an agent compiles and times on one node (the extension cache is per node), and the two GPUs serve two halves
# of the agents at once. --gpu: wait for the node's GPU lock first, so only one timed GPU run at a time per node
# (compiles need no lock: build first without --gpu, then run the test with --gpu — the module is reused).
# XX_NODE=A|B|any (default: the home node): any, with --gpu, runs on whichever node's GPU lock frees first (B is tried
# first); without --gpu, any means the home node. A is used for single-GPU tests only while the pair is locked for
# development.
# Output streams here. Sandboxes are removed with: tools/agent.sh <name> --clean (or all: tools/agent.sh all --clean).
set -uo pipefail
cd "$(dirname "$0")/.." && . tools/qlog.sh && . tools/dev.sh
n=${1:?name}; shift
[[ $n =~ ^[a-z0-9-]+$ ]] || bad agent "name: lowercase letters, digits, -"
D=$WORK/dev/$n
if [ "${1:-}" = --clean ]; then
  [ "$n" = all ] && D=$WORK/dev
  on A "rm -rf ${D:?}" && on B "rm -rf ${D:?}" && ok agent "removed $D on $HN · $WN"
  exit
fi
# --gpu (a timed run): the GPU lock and the node's gpu.share exclusive — no build (gpu.share shared) runs beside a
# measurement on that node (compiles took CPU and memory bandwidth from timed runs: noisy ms)
lock=""; [ "${1:-}" = --gpu ] && { lock="flock $WORK/cache/gpu.lock flock -x $WORK/cache/gpu.share"; shift; }
[ $# -gt 0 ] || bad agent "no command"
X=(--exclude .git --exclude .claude --exclude .venv --exclude '__pycache__' --exclude .DS_Store --exclude /ref
   --exclude /results --exclude /.work --exclude build --exclude CLAUDE.md --exclude tools/site.local.sh)
on A "mkdir -p $D/src" && hsync -a --delete "${X[@]}" ./ "$HEAD:$D/src/" || bad agent "copy to $HN failed"
on A "ssh -n -o BatchMode=yes $WORKER 'mkdir -p $D/src $D/ext' && rsync -a --delete -e 'ssh -o BatchMode=yes' $D/src/ $WORKER:$D/src/" \
  || bad agent "copy ${HN}→$WN failed"
cmd="$(printf '%q ' "$@")"
home=B; for x in ${AGENT_HOME_A:-}; do [ "$x" = "$n" ] && home=A; done
node=$(penv NODE); node=${node:-$home}; [ -z "$lock" ] && [ "$node" = any ] && node=$home
# unlocked runs hold the node's gpu.share lock shared: a server window (integrator) takes it exclusive, and they wait
[ -z "$lock" ] && lock="flock -s $WORK/cache/gpu.share"
on A "mkdir -p $D/ext"
run() {  # run <node> <lock prefix>
  local pt; pt=$(penv PATCHES)
  on "$1" "$2 docker run --rm --name $N_STEM-agent-$n-$$ --label project=$N_PROJECT --user 1000:1000 -e HOME=/tmp \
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
