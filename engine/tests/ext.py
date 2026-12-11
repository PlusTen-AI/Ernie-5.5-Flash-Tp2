"""Build/load test bindings: one torch extension per kernel family (tests/bind/<family>.cpp + engine/src/kernels/<family>.cu
[+ extra sources]). Built inside the dev container; cache in /work/cache/ext (project). Compiler noise goes to the build log.
Rebuilds follow what each object's compile read (ninja's deps log: -MMD / nvcc -MD); a file whose content changed since
the last build gets the current time first, since the copies keep the Mac's times (_changed). A build holds an flock
beside torch's lock file, so the lock a killed build left is removed by the next build (_build_lock)."""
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
# where the reference writes prompts.json (MODEL: tools/ref): the tests' default is the first of these that exists
REF_DIRS = ("/work/results/ref", "/work/ref")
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


def run_world():
    """(world, links) of the run a test is started in: 1 + the workers' addresses its launcher passes (XX_PEER_IPS —
    tools/tpn.sh, server/control.py pair) and this rank's cables (XX_LINKS, world > 2); else (2, "") — tools/tp2.sh
    passes neither."""
    peers = [x for x in os.environ.get(nm.env("PEER_IPS"), "").split(",") if x]
    return (len(peers) + 1 if peers else 2), os.environ.get(nm.env("LINKS"), "")


def rank_table(model, rank, world, tag="test"):
    """This rank's tensor table of `model` as server/control.py makes it (tools/tensor_table.py, --world W when W > 2;
    each rank from the checkpoint folder on its own node) → /tmp/<short>-<tag>-table-<rank>.tsv (its path)."""
    import subprocess
    out = f"/tmp/{nm.SHORT}-{tag}-table-{rank}.tsv"
    subprocess.run([sys.executable, os.path.join(os.path.dirname(ROOT), "tools", "tensor_table.py"), model, out] +
                   (["--world", str(world)] if world > 2 else []), check=True, stdout=subprocess.DEVNULL)
    return out


def doc_tokens(spec=""):
    """doc_long's token ids: 'FILE:KEY' = that key's list in a json file (a path relative to the tree root, or absolute
    — a tree file gives every rank the same tokens, e.g. a model's engine/tests/<prompts>.json:<key>), else
    prompts(spec)'s doc_long (tools/ref's prompts.json, or a file with prompt_ids)."""
    import json
    path, _, key = spec.rpartition(":")
    if path and key:
        p = path if os.path.isabs(path) else os.path.join(os.path.dirname(ROOT), path)
        if os.path.isfile(p):
            with open(p) as f:
                d = json.load(f)
            if key not in d:
                raise SystemExit(f"{path}: no key {key}")
            return d[key]
    return prompts(spec, ("doc_long",))[0]


def ref_path(path="", name="prompts.json"):
    """path when given, else <dir>/name of the first REF_DIRS that has it (else the first: then ext.prompts takes the
    model's PROMPTS_FALLBACK or says what is missing)."""
    if path:
        return path
    return next((p for p in (os.path.join(d, name) for d in REF_DIRS) if os.path.exists(p)),
                os.path.join(REF_DIRS[0], name))


def prompts(path, names=("doc_long", "en_tools")):
    """The test texts' token ids, one list per name: tools/ref's prompts.json ({name: ids}; path "" = ref_path's
    default), or a file with one "prompt_ids" list instead (MODEL: a reference without prompts.json — e.g. its dump's
    meta.json, passed as --prompts, or server/model.py PROMPTS_FALLBACK when `path` is missing), which then stands for
    every name."""
    import json
    path = ref_path(path)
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


def _deps(family):
    """The tree files the last build's compiles read (ninja's deps log through `ninja -n -t deps`: -n opens the logs
    read-only), e.g. a header outside src/ and tests/bind/. [] before the first build or without ninja."""
    import subprocess
    d = os.path.join(CACHE, family)
    if not os.path.exists(os.path.join(d, ".ninja_deps")):
        return []
    try:
        out = subprocess.run(["ninja", "-n", "-t", "deps"], cwd=d, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    tree = os.path.dirname(ROOT) + os.sep
    return sorted({os.path.normpath(x) for x in (ln.strip() for ln in out.splitlines() if ln.startswith("    "))
                   if os.path.normpath(x).startswith(tree)})


def _inputs(family, sources=()):
    """What a family's module is built from: its binding, its sources, every file under src/ and tests/bind/ (headers,
    patches.def: anything a compile may include) and any other tree file its last build's compiles read (_deps)."""
    import glob
    own = [os.path.join(ROOT, "tests", "bind", f"{family}.cpp")] + [os.path.join(ROOT, s) for s in sources]
    tree = sorted(f for d in ("src", os.path.join("tests", "bind"))
                  for f in glob.glob(os.path.join(ROOT, d, "**", "*"), recursive=True) if os.path.isfile(f))
    out, seen = [], set()
    for f in own + tree + _deps(family):
        f = os.path.normpath(f)
        if f not in seen and os.path.isfile(f):
            seen.add(f)
            out.append(f)
    return out


def _hashes(files):
    import hashlib
    out = {}
    for f in files:
        with open(f, "rb") as h:
            out[os.path.relpath(f, ROOT)] = hashlib.sha256(h.read()).hexdigest()
    return out


def _changed(family, files):
    """The inputs whose content differs from the last build's (inputs.json beside the module; all of them when it is
    missing). ninja rebuilds by modification time (each object after the files its compile read: the deps log), and
    rsync keeps each file's time from the Mac, so a change older than the last build would otherwise be skipped: these
    files get the current time before the build. A file the last build did not record (new, or not followed before) is
    left to ninja's times: an object reads it only through a source or header that changed, which is touched."""
    import json
    try:
        with open(os.path.join(CACHE, family, "inputs.json")) as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = None
    now = _hashes(files)
    k = {f: os.path.relpath(f, ROOT) for f in files}
    return [f for f in files if old is None or old.get(k[f], now[k[f]]) != now[k[f]]], now


def stale(family, sources=()):
    """Why load() will compile: "first build" (nothing built here yet), "sources changed" (a source or header whose
    content differs from the last build's), or None (the cached module is used)."""
    so = os.path.join(CACHE, family, f"{nm.SHORT}_{family}.so")
    if not os.path.exists(so):
        return "first build"
    return "sources changed" if _changed(family, _inputs(family, sources))[0] else None


@contextlib.contextmanager
def _build_lock(family):
    """torch's build lock is a plain file (<cache>/<family>/lock, its FileBaton: made by the builder, removed when the
    build ends), so a builder killed in the middle (a stopped launcher) leaves it and every later build of the module
    waits for it forever. Every build here holds an flock on <cache>/<family>/build.flock around torch's (the kernel
    drops an flock with its process, a killed one too; the containers of one node share the cache folder): a torch
    lock found under this flock has no living builder — it is removed with one line and the build goes on. Two builds
    of one cache still run one after the other, as with torch's lock alone."""
    import fcntl
    d = os.path.join(CACHE, family)
    with open(os.path.join(d, "build.flock"), "a") as fl:
        fcntl.flock(fl, fcntl.LOCK_EX)
        lk = os.path.join(d, "lock")
        if os.path.exists(lk):
            with contextlib.suppress(FileNotFoundError):
                os.remove(lk)
            print(f"[build] {family}: the lock of an interrupted build removed ({lk})", flush=True)
        yield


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
        with _build_lock(family), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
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
