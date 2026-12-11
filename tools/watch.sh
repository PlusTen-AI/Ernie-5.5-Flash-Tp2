#!/bin/bash
# watch.sh — (Mac, development) the parallel-agent queue on the head (A) and the worker (B) — the site's pair
# (site.local.sh PAIR; through JUMP when set) — every 60 s, read-only.
# Prints one line only when something needs a look, so it can run as a monitor beside many agents:
#   ORPHAN        a node-side waiter or container of tools/agent.sh / tools/tp2.sh whose Mac caller is gone (it would
#                 still run later, with nobody reading it)
#   STALE LOCK    an extension build lock (<work>/dev/<name>/ext/<module>/lock) older than 15 min: an interrupted build
#                 left it (the next build of that module removes it: engine/tests/ext.py) or a build runs that long
#   TP2 run       started / finished clean / FAILED? (<work>/results/runs/tp2-*): clean = no failure line in either
#                 rank's log and both ranks' containers exited 0 (the nodes' docker events: a script that stops with
#                 a plain message, e.g. SystemExit, prints no failure line)
#   LEFTOVER      a container of this project that exited or never started
#   LOW MEMORY    MemAvailable < 5 GiB on a node
#   LONG RUN      a container (not the dev server) up an hour or more
#   WINDOW        a server window (gpu.share held exclusive) held 30 min or more, every 15 min; and its release
#   REPEATS       container starts of one agent / tree / node since the watch started (or since $1, epoch s): 8, 16, …
# Run: tools/watch.sh [since-epoch]  (state in ${TMPDIR:-/tmp}/<short>-watch; delete it to start counting afresh)
set -uo pipefail
cd "$(dirname "$0")/.." && . tools/dev.sh
S="${TMPDIR:-/tmp}/$N_STEM-watch"; mkdir -p "$S"; touch "$S/seen"
SINCE=${1:-$(date +%s)}
once() { grep -qxF "$1" "$S/seen" || { echo "$1" >> "$S/seen"; echo "$2"; }; }
P="$N_STEM-(agent|pre)-[a-z0-9-]+"
snap_cmd="ps -eo pid,etimes,args | grep -E '$P' | grep -v grep | grep -oE '^ *[0-9]+ +[0-9]+|$P' | paste - - ;
  docker ps -a --filter label=project=$N_PROJECT --format '{{.Names}}|{{.Status}}|{{.RunningFor}}';
  awk '/MemAvailable/{print \"mem\", int(\$2/1048576)}' /proc/meminfo;
  find $WORK/dev -maxdepth 4 -name lock -path '*/ext/*' -mmin +15 2>/dev/null | sed 's/^/lock /';
  ps -eo etimes,args | grep 'flock $WORK/cache/gpu.share' | grep -v -- ' -s ' | grep -v grep | awk 'NR==1{print \"window\", int(\$1/60)}'"
ev_cmd="docker events --since $SINCE --until 0s --filter event=start --filter label=project=$N_PROJECT --format '{{.Actor.Attributes.name}}'"
held=0
# a failure line in a rank's log: tracebacks, errors, red qlog lines (fail / bad: [cuda] … also without colour), …
FAIL='Traceback|Error|error:|FAILED|Killed|OOM|out of memory|\[31m|\[cuda\]|timed out'
# exits <run folder name> <end, epoch s>: each rank's container exit code — the last `die` of <stem>-tp2-<name> on its
# node (A rank 0, B rank 1; tools/tp2.sh removes the containers, the daemon's events keep the codes) between the run's
# start (the folder's time stamp, this Mac's clock) and its end (rank1.log written): "rank0 <code> rank1 <code>", ? when
# the events no longer have it
exits() {
  local n t t0 c nd out=""
  t=${1#tp2-}; n=${t%-*-*}; t=${t#"$n"-}
  t0=$(date -j -f %Y%m%d-%H%M%S "$t" +%s 2>/dev/null || date -d "${t:0:8} ${t:9:2}:${t:11:2}:${t:13:2}" +%s 2>/dev/null)
  for nd in A B; do
    c=""
    [ -n "$t0" ] && c=$(on $nd "docker events --since $t0 --until $(($2 + 2)) --filter event=die --filter label=project=$N_PROJECT --format '{{.Actor.Attributes.name}} {{.Actor.Attributes.exitCode}}'" 2>/dev/null |
      awk -v c="$N_STEM-tp2-$n" '$1 == c {x = $2} END {print x}')
    out="$out rank$([ $nd = A ] && echo 0 || echo 1) ${c:-?}"
  done
  echo "${out# }"
}
while true; do
  for nd in A B; do
    L=$([ $nd = A ] && echo "$HN" || echo "$WN")
    snap=$(on $nd "$snap_cmd" 2>/dev/null) || { once "ssh-$nd-$(date +%H%M)" "[watch] ssh to $L failed $(date +%H:%M)"; continue; }
    win=""
    while IFS= read -r l; do
      [ -z "$l" ] && continue
      nm=$(grep -oE "$P" <<<"$l" | head -1)
      if [ -n "$nm" ]; then
        mp=${nm##*-}
        [[ $mp =~ ^[0-9]+$ ]] && ! ps -p "$mp" >/dev/null 2>&1 && once "orphan-$nd-$nm" "[watch] ORPHAN on $L: $nm (Mac caller $mp gone) — $l"
      fi
      case "$l" in
        mem\ *) m=${l#mem }; [ "$m" -lt 5 ] && once "mem-$nd-$(date +%H%M)" "[watch] LOW MEMORY on $L: ${m} GiB available" ;;
        lock\ *) once "lock-$nd-${l#lock }" "[watch] STALE LOCK on $L (> 15 min): ${l#lock } — a killed build's (the next build removes it) or a build that long" ;;
        window\ *) win=${l#window } ;;
        *'|Exited'*|*'|Created'*|*'|Dead'*)  # once per node, container, state word and exit code (not the age text)
          st=${l#*|}; st=${st%%|*}; ec=""; [[ $st =~ \(([0-9-]+)\) ]] && ec=${BASH_REMATCH[1]}
          once "left-$nd-${l%%|*}-${st%% *}-$ec" "[watch] LEFTOVER container on $L: $l" ;;
      esac
      if [[ $l == "$N_STEM-"*'|Up '* ]] && [[ $l != "$N_CONTAINER"* ]] && [[ $l =~ (hour|day) ]]; then
        once "long-$nd-${l%%|*}-$(date +%H)" "[watch] LONG RUN on $L: $l"
      fi
    done <<<"$snap"
    if [ $nd = A ]; then
      if [ -n "$win" ]; then
        held=1; [ "$win" -ge 30 ] && once "win-$SINCE-$((win / 15))" "[watch] WINDOW held ${win} min (GPU runs and compiles wait)"
      elif [ $held = 1 ]; then
        held=0; echo "[watch] WINDOW released $(date +%H:%M)"
      fi
    fi
  done
  # TP2 runs: new run folders on A; a run is finished when rank 1's log exists (tools/tp2.sh writes it at the end)
  for d in $(on A "ls -dt $WORK/results/runs/tp2-* 2>/dev/null | head -6" 2>/dev/null); do
    b=$(basename "$d"); grep -qxF "done-$b" "$S/seen" && continue
    if ! grep -qxF "start-$b" "$S/seen"; then
      echo "start-$b" >> "$S/seen"
      # a run older than the watch is not announced (its result is read below once)
      [ "$(on A "stat -c %Y $d" 2>/dev/null || echo 0)" -ge "$SINCE" ] && echo "[watch] TP2 run started: $b"
    fi
    r=$(on A "test -f $d/rank1.log && echo FIN \$(stat -c %Y $d/rank1.log); grep -hE '$FAIL' $d/rank0.log $d/rank1.log 2>/dev/null | head -3" 2>/dev/null)
    if grep -q '^FIN' <<<"$r"; then
      echo "done-$b" >> "$S/seen"
      [ "$(on A "stat -c %Y $d" 2>/dev/null || echo 0)" -ge "$SINCE" ] || continue
      e=$(grep -v '^FIN' <<<"$r" | cut -c1-200 | tr '\n' ' ')
      end=$(grep '^FIN' <<<"$r" | head -1 | awk '{print $2}')
      x=$(exits "$b" "${end:-$(date +%s)}")
      nz=$(grep -oE 'rank[01] [0-9]+' <<<"$x" | grep -v ' 0$' | sed 's/ / exit /' | tr '\n' ' ')
      if [ -n "$e$nz" ]; then echo "[watch] TP2 run FAILED? $b: $nz$e"
      elif [[ $x == *'?'* ]]; then echo "[watch] TP2 run finished, no failure line (exit codes not found: $x): $b"
      else echo "[watch] TP2 run finished clean: $b"; fi
    fi
  done
  # repeats: container starts per agent / tree / node since SINCE (the trailing Mac pid stripped)
  { on A "$ev_cmd" 2>/dev/null; on B "$ev_cmd" 2>/dev/null; } | sed -E 's/-[0-9]+$//' | sort | uniq -c |
    while read -r c nm; do [ "$c" -ge 8 ] && once "rep-$SINCE-$nm-$((c / 8))" "[watch] REPEATS: $nm started $c times"; done
  sleep 60
done
