# names.sh — (sourced by the tools) the engine's names from plus.toml at the repo root: N_SHORT, N_ENV, N_PROJECT,
# N_SERVED, N_CKPT, N_IMAGE, N_CONTAINER, N_STEM (optional `stem`, else short: the stem of helper containers, lock and
# temp files) (server/names.py reads the same file). `penv KEY` prints the value of the
# environment variable <env>_KEY (empty when unset). plus.toml's lines are read as key = "value" (sed).
_PT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/plus.toml"
[ -f "$_PT" ] || { echo "$_PT missing (the engine's names)" >&2; exit 1; }
_pn() { sed -n "s/^$1[[:space:]]*=[[:space:]]*\"\([^\"]*\)\".*/\1/p" "$_PT" | head -1; }
N_SHORT=$(_pn short) N_ENV=$(_pn env) N_PROJECT=$(_pn project) N_SERVED=$(_pn served) N_CKPT=$(_pn ckpt)
N_IMAGE=$(_pn image) N_CONTAINER=$(_pn container)
for _v in N_SHORT N_ENV N_PROJECT N_SERVED N_CKPT N_IMAGE N_CONTAINER; do
  [ -n "${!_v}" ] || { echo "$_PT: no $(printf %s "${_v#N_}" | tr A-Z a-z) = \"…\" line" >&2; exit 1; }
done
N_STEM=$(_pn stem); N_STEM=${N_STEM:-$N_SHORT}
penv() { local v="${N_ENV}_$1"; printf '%s' "${!v:-}"; }
