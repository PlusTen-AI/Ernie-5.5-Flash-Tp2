# sync.sh — copy the repo (Mac) to <work>/src on the head (through site.local.sh JUMP when set), then head → worker over
# CX7. rsync --delete inside src only.
set -euo pipefail
cd "$(dirname "$0")/.." && . tools/qlog.sh && . tools/dev.sh
on A "mkdir -p $WORK/src" && hsync -a --delete "${SYNC_X[@]}" ./ "$HEAD:$WORK/src/" || bad sync "copy to $HN failed"
on A "ssh -n -o BatchMode=yes $WORKER 'mkdir -p $WORK/src' && rsync -a --delete -e 'ssh -o BatchMode=yes' $WORK/src/ $WORKER:$WORK/src/" \
  || bad sync "copy ${HN}→$WN failed"
n=$(on B "find $WORK/src -type f | wc -l")
rev=$(git rev-parse --short HEAD 2>/dev/null || echo no-commit)$(git diff --quiet HEAD 2>/dev/null || echo ' +modified')
ok sync "${HN}·$WN src · ${n} files · $rev"
