"""Build/load test bindings: one torch extension per kernel family (tests/bind/<family>.cpp + engine/src/kernels/<family>.cu
[+ extra sources]). Built inside the dev container; cache in /work/cache/ext (project). Compiler noise goes to the build log."""
import contextlib
import io
import os
import sys

from torch.utils import cpp_extension

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # engine/
if os.path.join(os.path.dirname(ROOT), "server") not in sys.path:
    sys.path.append(os.path.join(os.path.dirname(ROOT), "server"))
import names as nm  # noqa: E402  (plus.toml)

CACHE = os.environ.get(nm.env("EXT_CACHE"), "/work/cache/ext")
# the names the C++ reads (engine/src/core/names.h): the namespace, the environment prefix, patches.def's entry macro
NAMES = [f"-DPLUS_NS={nm.SHORT}", f"-DPLUS_ENVP={nm.ENV}", f"-D{nm.ENV}_PATCH=PLUS_PATCH"]
FLAGS = ["-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_121a,code=sm_121a", "-lineinfo", "-std=c++17"] + NAMES
_mods = {}


def engine_sources():
    """All engine sources, like CMakeLists: src/core/*.cc, src/model/*.cc, src/kernels/<family>/*.cu (patches included),
    less plus.toml's build_skip (common frame sources the model does not use; each must be one of them)."""
    import glob
    pats = ("src/core/*.cc", "src/model/*.cc", "src/kernels/*/*.cu")
    srcs = sorted(os.path.relpath(f, ROOT) for p in pats for f in glob.glob(os.path.join(ROOT, p)))
    skip = {os.path.relpath(s, "engine") for s in nm.BUILD_SKIP}
    bad = sorted(skip - set(srcs))
    if bad:
        raise SystemExit(f"plus.toml build_skip: {', '.join('engine/' + b for b in bad)} is not an engine source")
    return [s for s in srcs if s not in skip]


ENGINE_LDFLAGS = ["-lnccl", "-libverbs", "-lcuda"]  # what the whole engine links against (as CMakeLists)


def init_cfg(M, model, table, rank, head_ip, port, slots, ctx, max_rows, logit_rows, draft=True, pool=False, world=2,
             links=""):
    """iface 1 init's cfg (server/iface.py) as server/main.py builds it: draft = the model's drafter declared at init
    when the model drafts and the test wants it ({kind: MODEL: server/model.py DRAFTER, n: DRAFTS}), pool (the test
    calls kv_pool_init before its steps, as the server with P125 on), extra = server/model.py init_extra(None) (tests
    have no settings). M = server/model.py."""
    import iface
    d = {"kind": M.DRAFTER, "n": M.DRAFTS} if draft and M.DRAFTS else None
    return iface.cfg(model, table, rank, world, head_ip, port, slots, ctx, max_rows, logit_rows, pool, d, links,
                     M.init_extra(None))


def after_init(E, M, draft=True):
    """The server's calls after init, in its order (docs/iface.md §1.4): MODEL: server/model.py INIT_CALLS, then the
    drafter's draft_init(DRAFTER, draft_args(None)) when the model drafts and the test wants it."""
    for f in M.INIT_CALLS:
        getattr(E, f)()
    if draft and M.DRAFTS:
        return E.draft_init(M.DRAFTER, M.draft_args(None))
    return None


def prompts(path, names=("doc_long", "en_tools")):
    """The test texts' token ids, one list per name: tools/ref's prompts.json ({name: ids}), or a file with one
    "prompt_ids" list instead (MODEL: a reference without prompts.json — e.g. its dump's meta.json, passed as --prompts,
    or server/model.py PROMPTS_FALLBACK when `path` is missing), which then stands for every name."""
    import json
    if not os.path.exists(path):
        import model
        fb = getattr(model, "PROMPTS_FALLBACK", "")
        if not fb or not os.path.exists(fb):
            raise SystemExit(f"{path} missing: write it with tools/ref (MODEL), or pass --prompts <json with prompt_ids>")
        path = fb
    with open(path) as f:
        d = json.load(f)
    if not all(n in d for n in names) and "prompt_ids" not in d:
        raise SystemExit(f"{path}: neither {', '.join(names)} nor prompt_ids")
    return [d[n] if n in d else d["prompt_ids"] for n in names]


def _inputs(family, sources=()):
    """What a family's module is built from: its binding, its sources, every engine header and the bindings' headers
    (tests/bind/*.h: iface_bind.h)."""
    import glob
    return [os.path.join(ROOT, "tests", "bind", f"{family}.cpp")] + [os.path.join(ROOT, s) for s in sources] + \
        sorted(f for p in ("*.h", "*.cuh") for f in glob.glob(os.path.join(ROOT, "src", "**", p), recursive=True)) + \
        sorted(glob.glob(os.path.join(ROOT, "tests", "bind", "*.h")))


def _hashes(files):
    import hashlib
    out = {}
    for f in files:
        with open(f, "rb") as h:
            out[os.path.relpath(f, ROOT)] = hashlib.sha256(h.read()).hexdigest()
    return out


def _changed(family, files):
    """The inputs whose content differs from the last build's (inputs.json beside the module; all of them when it is
    missing). ninja rebuilds by modification time, and rsync keeps each file's time from the Mac, so a change older
    than the last build would otherwise be skipped: these files get the current time before the build."""
    import json
    try:
        with open(os.path.join(CACHE, family, "inputs.json")) as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = None
    now = _hashes(files)
    return [f for f in files if old is None or old.get(os.path.relpath(f, ROOT)) != now[os.path.relpath(f, ROOT)]], now


def stale(family, sources=()):
    """Why load() will compile: "first build" (nothing built here yet), "sources changed" (a source or header whose
    content differs from the last build's), or None (the cached module is used)."""
    so = os.path.join(CACHE, family, f"{nm.SHORT}_{family}.so")
    if not os.path.exists(so):
        return "first build"
    return "sources changed" if _changed(family, _inputs(family, sources))[0] else None


def load(family, sources=(), log=None, ldflags=()):
    """family: name of tests/bind/<family>.cpp; sources: engine-relative paths (e.g. 'src/kernels/hc.cu')."""
    if family in _mods:
        return _mods[family]
    os.makedirs(os.path.join(CACHE, family), exist_ok=True)
    srcs = [os.path.join(ROOT, "tests", "bind", f"{family}.cpp")] + [os.path.join(ROOT, s) for s in sources]
    changed, hashes = _changed(family, _inputs(family, sources))
    for f in changed:  # newer than any object built from it, whatever time rsync gave it
        os.utime(f, None)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            m = cpp_extension.load(name=f"{nm.SHORT}_{family}", sources=srcs,
                                   extra_include_paths=[os.path.join(ROOT, "src")],
                                   extra_cflags=["-O3", "-std=c++17"] + NAMES, extra_cuda_cflags=FLAGS,
                                   build_directory=os.path.join(CACHE, family), extra_ldflags=list(ldflags),
                                   with_cuda=True, verbose=True)
    finally:
        if log:
            with open(log, "a") as f:
                f.write(buf.getvalue())
    import json
    with open(os.path.join(CACHE, family, "inputs.json"), "w") as f:  # what this module was built from
        json.dump(hashes, f)
    _mods[family] = m
    return m
