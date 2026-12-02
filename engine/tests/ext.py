"""Build/load test bindings: one torch extension per kernel family (tests/bind/<family>.cpp + engine/src/kernels/<family>.cu
[+ extra sources]). Built inside the dev container; cache in /work/cache/ext (project). Compiler noise goes to the build log."""
import contextlib
import io
import os

from torch.utils import cpp_extension

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # engine/
CACHE = os.environ.get("E55_EXT_CACHE", "/work/cache/ext")
FLAGS = ["-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_121a,code=sm_121a", "-lineinfo", "-std=c++17"]
_mods = {}


def engine_sources():
    """All engine sources, like CMakeLists: src/core/*.cc, src/model/*.cc, src/kernels/<family>/*.cu (patches included)."""
    import glob
    pats = ("src/core/*.cc", "src/model/*.cc", "src/kernels/*/*.cu")
    return sorted(os.path.relpath(f, ROOT) for p in pats for f in glob.glob(os.path.join(ROOT, p)))


ENGINE_LDFLAGS = ["-lnccl", "-libverbs", "-lcuda"]  # what the whole engine links against (as CMakeLists)


def _inputs(family, sources=()):
    """What a family's module is built from: its binding, its sources and every engine header."""
    import glob
    return [os.path.join(ROOT, "tests", "bind", f"{family}.cpp")] + [os.path.join(ROOT, s) for s in sources] + \
        sorted(f for p in ("*.h", "*.cuh") for f in glob.glob(os.path.join(ROOT, "src", "**", p), recursive=True))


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
    so = os.path.join(CACHE, family, f"e55_{family}.so")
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
            m = cpp_extension.load(name=f"e55_{family}", sources=srcs, extra_include_paths=[os.path.join(ROOT, "src")],
                                   extra_cflags=["-O3", "-std=c++17"], extra_cuda_cflags=FLAGS,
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
