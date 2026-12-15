# dev.sh — (Mac, development, this site only — not part of the public recipe) reach the nodes. Sourced: defines
# `on A|B <cmd>` (A = the head, B = the worker, reached through the head; the pair's own letters work too, e.g. on C|D
# for a pair named CD), to_head <cmd> (ssh to the head, stdin passed on), hsync <rsync args> (rsync with the head as
# $HEAD:path), HN / WN (the head's / worker's letter for messages) and HEAD_REPO, and the engine's names
# (tools/names.sh: N_SHORT, N_ENV, …, penv). site.local.sh PAIR (AB | CD) names the pair; JUMP (optional) is a host
# this machine reaches that reaches the head (a pair not reachable from here directly) — empty: the head directly.
. "$(dirname "${BASH_SOURCE[0]}")/names.sh"
_SITE="$(dirname "${BASH_SOURCE[0]}")/site.local.sh"  # this site's addresses (git ignores it; see site.local.sh.example)
[ -f "$_SITE" ] || { echo "$_SITE missing — copy tools/site.local.sh.example to tools/site.local.sh and fill it in" >&2; exit 1; }
. "$_SITE"
PAIR=${PAIR:-AB}; JUMP=${JUMP:-}
[[ $PAIR =~ ^[A-Z][A-Z]$ ]] || { echo "$_SITE: PAIR=$PAIR (two node letters, e.g. AB or CD)" >&2; exit 1; }
HN=${PAIR:0:1}; WN=${PAIR:1:1}
HEAD_REPO=$WORK/src
to_head() {
  if [ -n "$JUMP" ]; then ssh -o BatchMode=yes "$JUMP" "ssh -o BatchMode=yes $HEAD $(printf %q "$1")"
  else ssh -o BatchMode=yes "$HEAD" "$1"; fi; }
hsync() {
  if [ -n "$JUMP" ]; then rsync -e "ssh -o BatchMode=yes $JUMP ssh -o BatchMode=yes" "$@"; else rsync "$@"; fi; }
# what a copy of the repo to the nodes leaves out (sync.sh, agent.sh, tp2.sh, tpn.sh: hsync "${SYNC_X[@]}" …; the
# server's start copy has its own list, server/control.py SYNC_EXCLUDE)
SYNC_X=(--exclude .git --exclude .claude --exclude .venv --exclude '__pycache__' --exclude .DS_Store --exclude /ref
        --exclude /results --exclude /.work --exclude build --exclude CLAUDE.md --exclude tools/site.local.sh)
on() { case $1 in
    A|"$HN") to_head "$2" ;;
    B|"$WN") to_head "ssh -n -o BatchMode=yes $WORKER $(printf %q "$2")" ;;
    *) echo "on A|B <cmd> (or $HN|$WN)" >&2; return 2 ;;
  esac; }
pass_env() { local v e=""; for v in ${N_ENV}_CONTAINER ${N_ENV}_COMMIT ${N_ENV}_PATCHES ${N_ENV}_SYNC ${N_ENV}_RDMA_INIT \
  ${N_ENV}_RDMA_TIMEOUT_S CUDA_LAUNCH_BLOCKING NCCL_DEBUG; do
  [ -n "${!v:-}" ] && e="$e $v=$(printf %q "${!v}")"; done; echo "$e"; }
# Run: tools/dev.sh start|restart|stop|status|logs [args] — drives ./start.sh on the head as the development server
# (container <container>-dev, so a deployed <container> is never touched from here); start/restart run
# tools/preflight.sh (site guards) and tools/sync.sh first. Engine switches set here (XX_PATCHES, …) are passed on.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -uo pipefail
  cd "$(dirname "$0")/.." && . tools/qlog.sh
  printf -v "${N_ENV}_COMMIT" '%s' "$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)$(git diff --quiet HEAD 2>/dev/null || echo ' +modified')"
  printf -v "${N_ENV}_CONTAINER" '%s' "$N_CONTAINER-dev"
  cmd=${1:-}; shift
  case "$cmd" in
    start) tools/preflight.sh $(penv PRE) || exit 1; tools/sync.sh || exit 1 ;;
    restart) tools/preflight.sh --allow-own || exit 1; tools/sync.sh || exit 1 ;;
    stop|status|logs) ;;
    *) bad dev "usage: tools/dev.sh start|restart|stop|status|logs [args]" ;;
  esac
  on A "cd $HEAD_REPO && env $(pass_env) ./$([ "$cmd" = stop ] && echo stop.sh || echo "start.sh $cmd") ${*:+$(printf '%q ' "$@")}"
fi
