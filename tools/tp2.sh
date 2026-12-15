#!/bin/bash
# tp2.sh <name> <cmd...> — (Mac, development) the same command on both ranks: A = rank 0 (head), B = rank 1 (the
# site's pair: site.local.sh PAIR, AB or CD; reached through JUMP when set — tools/dev.sh), each in its own <image>:dev
# container (host network, RDMA devices; NCCL over the CX7 rails read at start with
# server/settings.py probe, nothing stored). "--rank R --head-ip <A's CX7 address>" is appended (XX_TP2_HEAD_ENV=1:
# "--rank R" and the address as XX_HEAD_IP). Rank 0's output
# streams here; both ranks' logs → <work>/results/runs/tp2-<name>-<time>/ on A. Containers are removed at the end.
# Exit 0 only when both ranks' commands exited 0 (else 1).
set -uo pipefail
# one TP2 run at a time from this Mac (parallel agents, private copies included): two engines on A would not fit in
# its memory, and A is the site's hub — every run waits here for the previous one (lockf removes the file afterwards)
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.." && . tools/qlog.sh && . tools/dev.sh
# XX_TREE=<name>: a private tree instead — the Mac repo → <work>/dev/<name>/src on A and B (as tools/agent.sh), run
# there (cwd /work/dev/<name>/src, extensions cached in /work/dev/<name>/ext); <work>/src is not touched. The copy and
# the engine module's build (both nodes at once, no GPU lock) happen BEFORE waiting for the TP2 lock, so the queue holds
# only load + run and a tree that does not build never takes a turn. The builds hold each node's gpu.share shared (as
# tools/agent.sh's unlocked runs): a server window (gpu.share exclusive) makes them wait.
SRC=/work/src
TREE=$(penv TREE)
if [ -n "$TREE" ]; then
  [[ $TREE =~ ^[a-z0-9-]+$ ]] || bad tp2 "${N_ENV}_TREE: lowercase letters, digits, -"
  D=$WORK/dev/$TREE; SRC=/work/dev/$TREE/src
fi
copy_tree() {
  on A "mkdir -p $D/src $D/ext" && hsync -a --delete "${SYNC_X[@]}" ./ "$HEAD:$D/src/" || bad tp2 "copy to $HN failed"
  on A "ssh -n -o BatchMode=yes $WORKER 'mkdir -p $D/src $D/ext' && rsync -a --delete -e 'ssh -o BatchMode=yes' $D/src/ $WORKER:$D/src/" \
    || bad tp2 "copy ${HN}→$WN failed"
}
if [ -z "$(penv TP2_LOCKED)" ]; then
  if [ -n "$TREE" ]; then
    copy_tree
    pre() { on "$1" "flock -s $WORK/cache/gpu.share docker run --rm --name $N_STEM-pre-$TREE-$1-$$ --label project=$N_PROJECT --user 1000:1000 -e HOME=/tmp \
      -e HF_HOME=/tmp/hf --gpus all -v $WORK:/work -w $SRC -e ${N_ENV}_EXT_CACHE=/work/dev/$TREE/ext $N_IMAGE:dev \
      python3 engine/tests/build.py /work/dev/$TREE/build-$1.log"; }
    # stopped here (pair.sh's hold ends with it): the build containers go too, not left running on the nodes
    trap 'for x in A B; do on $x "docker rm -f $N_STEM-pre-$TREE-$x-$$" >/dev/null 2>&1; done; exit 130' INT TERM
    pre A > /tmp/.${N_STEM}_pre_A.$$ 2>&1 & pa=$!; pre B > /tmp/.${N_STEM}_pre_B.$$ 2>&1 & pb=$!
    wait $pa; ra=$?; wait $pb; rb=$?
    trap - INT TERM
    tail -1 /tmp/.${N_STEM}_pre_A.$$; rm -f /tmp/.${N_STEM}_pre_A.$$ /tmp/.${N_STEM}_pre_B.$$
    [ $ra = 0 ] && [ $rb = 0 ] || bad tp2 "build failed ($HN $ra · $WN $rb) · logs <work>/dev/$TREE/build-{A,B}.log"
  fi
  exec env "${N_ENV}_TP2_LOCKED=1" "${N_ENV}_TP2_COPIED=1" lockf -t 14400 "${TMPDIR:-/tmp}/$N_STEM-tp2$([ "$PAIR" = AB ] || echo "-$PAIR").lock" "$SELF" "$@"
fi
# a run queued by the previous version of this script (copied nothing before the lock): copy now, build in the run
[ -n "$TREE" ] && [ -z "$(penv TP2_COPIED)" ] && copy_tree
n=${1:?name}; shift
# XX_SYNC_FILES="a b …": copy only these repo paths (scripts) to <work>/src on A and B, leaving the engine sources (and
# the module built from them) as they are — for runs that must not pick up other work in progress on the Mac
SYNC_FILES=$(penv SYNC_FILES)
if [ -n "$TREE" ]; then
  :
elif [ -n "$SYNC_FILES" ]; then
  for f in $SYNC_FILES; do [ -f "$f" ] || bad tp2 "${N_ENV}_SYNC_FILES: $f not found"; done
  hsync -aR $SYNC_FILES "$HEAD:$WORK/src/" || bad tp2 "copy to $HN failed"
  on A "cd $WORK/src && rsync -aR -e 'ssh -o BatchMode=yes' $SYNC_FILES $WORKER:$WORK/src/" || bad tp2 "copy ${HN}→$WN failed"
else
  tools/sync.sh >/dev/null || bad tp2 "sync failed"
fi
rails() { python3 -c 'import json,sys; r=json.loads(sys.argv[1]); assert r; print(" ".join(x["ip"] for x in r))' "$1" 2>/dev/null; }
H=$(on A "python3 - probe ${WORKER_CX[*]}" < server/settings.py) || bad tp2 "probe on $HN failed"
hip=$(rails "$H") || bad tp2 "probe on $HN found no rails"
# B through A without `ssh -n` (on B), so settings.py reaches it on stdin
W=$(to_head "ssh -o BatchMode=yes $WORKER $(printf %q "python3 - probe $hip")" < server/settings.py) \
  || bad tp2 "probe on $WN failed"
rails "$W" >/dev/null || bad tp2 "probe on $WN found no rails"
envs() { python3 -c '
import json, sys
r = json.loads(sys.argv[1])
e = {"NCCL_IB_DISABLE": "0", "NCCL_IB_HCA": ",".join(x["hca"] for x in r), "NCCL_IB_GID_INDEX": str(r[0]["gid"]),
     "NCCL_IB_ROCE_VERSION_NUM": "2", "NCCL_IB_ADDR_FAMILY": "AF_INET", "NCCL_SOCKET_IFNAME": r[0]["dev"],
     "NCCL_CUMEM_ENABLE": "0", "NCCL_NVLS_ENABLE": "0", "NCCL_IGNORE_CPU_AFFINITY": "1"}
if len(r) > 1: e.update(NCCL_IB_MERGE_NICS="1", NCCL_CROSS_NIC="1")
print(" ".join(f"-e {k}={v}" for k, v in e.items()))' "$1"; }
head_ip=${hip%% *}
ok tp2 "rails $HN $(python3 -c 'import json,sys; print(",".join(x["hca"] for x in json.loads(sys.argv[1])))' "$H") · $WN $(python3 -c 'import json,sys; print(",".join(x["hca"] for x in json.loads(sys.argv[1])))' "$W") · head $head_ip"
ts=$(date +%Y%m%d-%H%M%S); RUN=$WORK/results/runs/tp2-$n-$ts
C="$N_STEM-tp2-$n"
common="--label project=$N_PROJECT --user 1000:1000 -e HOME=/tmp -e HF_HOME=/tmp/hf --gpus all --ipc=host --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 -v $WORK:/work -v $MODELS:/models:ro -w $SRC${TREE:+ -e ${N_ENV}_EXT_CACHE=/work/dev/$TREE/ext}"
pass=""; for v in ${N_ENV}_PATCHES ${N_ENV}_SYNC NCCL_DEBUG CUDA_LAUNCH_BLOCKING; do [ -n "${!v:-}" ] && pass="$pass -e $v=${!v}"; done
cmd="$(printf '%q ' "$@")"
# XX_GPU_LOCK=1: A's and B's GPU locks (tools/agent.sh --gpu) are both taken BEFORE either rank starts (A first, then
# B — one order everywhere), held by a sleep on each node for the whole run and released on exit. Starting rank 1 under
# B's lock while rank 0 still waited for A's let rank 1's 300 s bootstrap time out.
lk=""
if [ "$(penv GPU_LOCK)" = 1 ]; then
  lk=/tmp/$N_STEM-tp2lk-$n-$$.pid
  hold() { on "$1" "rm -f $lk; nohup flock $WORK/cache/gpu.lock flock -x $WORK/cache/gpu.share bash -c 'echo \$\$ > $lk; exec sleep 14400' >/dev/null 2>&1 &
    until test -s $lk; do sleep 2; done"; }
  release() { for x in A B; do on $x "test -s $lk && kill \$(cat $lk) 2>/dev/null; rm -f $lk"; done; }
  trap release EXIT; trap 'exit 130' INT TERM
  hold A || bad tp2 "GPU lock on $HN failed"
  hold B || bad tp2 "GPU lock on $WN failed"
  ok tp2 "GPU locks $HN · $WN held"
fi
# XX_TP2_HEAD_ENV=1: the head's address as XX_HEAD_IP in the environment (the launcher's way, server/control.py pair)
# instead of "--head-ip" — for a command that takes --rank alone (e.g. a model's own reference run)
harg="--head-ip $head_ip"
# stopped during the run: both ranks' containers removed (rank 1's is detached, rank 0's outlives its ssh)
trap 'for x in A B; do on $x "docker rm -f $C" >/dev/null 2>&1; done; exit 130' INT TERM
[ "$(penv TP2_HEAD_ENV)" = 1 ] && { harg=""; pass="$pass -e ${N_ENV}_HEAD_IP=$head_ip"; }
on B "docker rm -f $C >/dev/null 2>&1; docker run -d --name $C $common $(envs "$W") $pass $N_IMAGE:dev $cmd --rank 1 $harg >/dev/null" \
  || bad tp2 "rank 1 did not start"
# rank 1 exiting non-zero (or its container gone) stops rank 0, which would otherwise wait in a collective for a peer
# that is no longer there — holding the pair (checked every 5 s while rank 0 runs)
watch_r1() {
  local st
  while sleep 5; do
    st=$(on B "docker inspect -f '{{.State.Running}} {{.State.ExitCode}}' $C 2>/dev/null") || st=gone
    case $st in
      "true "*) ;;
      "false 0") return ;;
      *) warn tp2 "rank 1 ${st:-gone} — stopping rank 0"; on A "docker stop -t 5 $C >/dev/null 2>&1"; return ;;
    esac
  done
}
watch_r1 & wp=$!
trap 'kill $wp 2>/dev/null; for x in A B; do on $x "docker rm -f $C" >/dev/null 2>&1; done; exit 130' INT TERM
on A "set -o pipefail; mkdir -p $RUN; docker rm -f $C >/dev/null 2>&1; docker run --name $C $common $(envs "$H") $pass $N_IMAGE:dev $cmd --rank 0 $harg 2>&1 | tee $RUN/rank0.log"
rc=$?
kill $wp 2>/dev/null; wait $wp 2>/dev/null
# the ranks' exit codes from their containers (rank 0's pipe status is tee's on a shell without pipefail)
r0=$(on A "docker inspect -f {{.State.ExitCode}} $C 2>/dev/null")
R1=/tmp/.${N_STEM}_r1.$$
on B "docker wait $C >/dev/null 2>&1; docker logs $C" > $R1 2>&1; on A "cat > $RUN/rank1.log" < $R1; rm -f $R1
r1=$(on B "docker inspect -f {{.State.ExitCode}} $C 2>/dev/null")
on A "docker rm -f $C >/dev/null 2>&1"; on B "docker rm -f $C >/dev/null 2>&1"
[ "${r1:-1}" = 0 ] || warn tp2 "rank 1 exit ${r1:-?} · log $RUN/rank1.log"
[ "${r0:-$rc}" = 0 ] && [ "$rc" = 0 ] || warn tp2 "rank 0 exit ${r0:-?} (pipe $rc) · log $RUN/rank0.log"
t tp2 "logs $RUN"
# the run's exit code: 0 only when both ranks exited 0
[ "${r0:-$rc}" = 0 ] && [ "$rc" = 0 ] && [ "${r1:-1}" = 0 ] || exit 1
