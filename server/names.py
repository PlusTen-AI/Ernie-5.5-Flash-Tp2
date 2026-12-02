"""The engine's names: plus.toml at the repo root, one file a model (what each name is: there). The server, the host
control, the tests and the build read them here; the shell tools read the same file (tools/names.sh), the C++ gets
them from the build (engine/tests/ext.py: -DPLUS_NS / -DPLUS_ENVP, engine/src/core/names.h). Stdlib only, no side
effects but reading that file (Python >= 3.11: tomllib)."""
import os
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("short", "env", "project", "served", "ckpt", "image", "container")


def load(root=ROOT):
    """{key: value} of root/plus.toml (every KEYS entry a non-empty string)."""
    with open(os.path.join(root, "plus.toml"), "rb") as f:
        n = tomllib.load(f)
    miss = [k for k in KEYS if not isinstance(n.get(k), str) or not n[k]]
    if miss:
        raise SystemExit(f"{os.path.join(root, 'plus.toml')}: no {', '.join(miss)}")
    return n


_N = load()
SHORT, ENV, PROJECT, SERVED, CKPT, IMAGE, CONTAINER = (_N[k] for k in KEYS)
LABEL = f"project={PROJECT}"  # the label of every container and image of this engine
METRIC = f"{SHORT}_"          # the prefix of the engine's own /metrics names
# optional: the name stem of what the engine shows or leaves outside its code — /v1/models owned_by <stem>-engine, the
# download folder .<stem>-download, helper and development containers, lock and temp files <stem>-… (default: short;
# an engine whose public names predate plus.toml keeps its own, e.g. ernie55 beside the namespace e55)
STEM = _N.get("stem") or SHORT
# optional: common engine sources (repo-relative, e.g. engine/src/core/cache.cc) this engine's build leaves out — a
# frame part the model does not use (engine/tests/ext.py engine_sources, engine/CMakeLists.txt)
BUILD_SKIP = tuple(_N.get("build_skip", ()))


def env(key):
    """The environment variable's name: env("PATCHES") → "<env>_PATCHES"."""
    return f"{ENV}_{key}"
