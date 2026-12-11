#!/bin/bash
# sass_check.sh <object | folder>… — (inside the build container: it needs the CUDA toolkit's cuobjdump; no GPU) every
# kernel's SASS of the given object files, or of a build folder's (its *.o; a folder without any: its *.so — e.g. the
# engine extension's <work>/cache/ext/engine, an agent's <work>/dev/<name>/ext/engine), disassembled with
# cuobjdump -sass: every kernel that contains an LDL.LU (a local-memory reload of a spilled value) is listed with its
# symbol (demangled when c++filt is there) and its count. A listing, not a verdict: kernels with LDL.LU run in every
# engine (10 of 773 in a shipped build), but on sm_121a one kernel whose spilled MMA operand was reloaded this way
# inside its K loop died on every SM with Xid 13 — so look at a NEW or CHANGED kernel that shows up here before its
# first GPU start (compare with the listing of the build before the change), and make test variants separate
# compile-time instances (a runtime switch that spills one variant puts the reload in the kernel that is run).
# --strict as the first argument makes any listed kernel a failure (for a build that is known to have none). E.g.,
# after a compile without the GPU lock (tools/agent.sh <name> python3 engine/tests/build.py):
#   tools/agent.sh <name> tools/sass_check.sh /work/dev/<name>/ext/engine
# Exit 0: listed (or none) · 1: --strict and kernels with LDL.LU · 2: usage, a missing file, no device code, cuobjdump failed.
set -uo pipefail
strict=0; [ "${1:-}" = --strict ] && { strict=1; shift; }
[ $# -gt 0 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
DUMP=${CUOBJDUMP:-$(command -v cuobjdump || echo /usr/local/cuda/bin/cuobjdump)}
[ -x "$DUMP" ] || { echo "[sass] cuobjdump not found ($DUMP): run inside the build container" >&2; exit 2; }
DEM=cat; command -v c++filt >/dev/null && DEM=c++filt
files=()
for p in "$@"; do
  if [ -d "$p" ]; then
    n0=${#files[@]}
    while IFS= read -r f; do files+=("$f"); done < <(find "$p" -type f -name '*.o' | sort)
    [ ${#files[@]} -gt "$n0" ] || while IFS= read -r f; do files+=("$f"); done < <(find "$p" -type f -name '*.so' | sort)
    [ ${#files[@]} -gt "$n0" ] || { echo "[sass] $p: no *.o or *.so" >&2; exit 2; }
  elif [ -f "$p" ]; then files+=("$p")
  else echo "[sass] $p: no such file or folder" >&2; exit 2; fi
done
bad=0 kern=0 dev=0
for f in "${files[@]}"; do
  out=$("$DUMP" -sass "$f" 2>&1); rc=$?
  grep -q 'does not contain device code' <<<"$out" && continue
  [ $rc = 0 ] || { echo "[sass] cuobjdump -sass $f failed (exit $rc): $(head -3 <<<"$out")" >&2; exit 2; }
  dev=$((dev + 1))
  # per kernel ("Function : <symbol>" opens one): its LDL.LU count → "<count> <symbol>" for each kernel that has any
  res=$(awk '/Function : /{ if (fn != "" && n > 0) print n, fn; fn = $0; sub(/.*Function : */, "", fn); n = 0; k++; next }
             /LDL\.LU/{ n++ } END{ if (fn != "" && n > 0) print n, fn; print "#kernels", k + 0 }' <<<"$out")
  kern=$((kern + $(sed -n 's/^#kernels //p' <<<"$res")))
  while read -r c sym; do
    [ -n "$c" ] || continue
    bad=$((bad + 1))
    echo "[sass] LDL.LU ×$c  $($DEM <<<"$sym")  ($f)"
  done < <(grep -v '^#kernels' <<<"$res")
done
[ $dev -gt 0 ] || { echo "[sass] no device code in ${files[*]}" >&2; exit 2; }
if [ $bad -gt 0 ]; then
  echo "[sass] $bad of $kern kernels with LDL.LU reloads ($dev files)$([ $strict = 1 ] && echo " — FAILED (--strict)")"
  exit $strict
fi
echo "[sass] ok: no LDL.LU in $kern kernels ($dev files)"
