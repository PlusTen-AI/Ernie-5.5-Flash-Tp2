"""iface 1 — the fixed engine interface's version, step kinds and init config (docs/iface.md; the C++ twin:
engine/src/core/iface.h). The server, the tests and the fake engine (engine/tests/fake_engine.py) read it. Stdlib only,
no side effects."""

IFACE = 1

# what rows a step holds (the kernels that run them are the binding's table, docs/iface.md §1.4)
PROMPT = 0  # fill: a prompt chunk that is not the prompt's last
LAST = 1    # step / run: a prompt's last rows
INJECT = 2  # fill / step: forced tokens
DECODE = 3  # step / run: one row a sequence
VERIFY = 4  # step (tests): a verify step that keeps its records for commit()
KINDS = ("prompt", "last", "inject", "decode", "verify")

# init(cfg): every key, its type (the binding reads them by name; extra is the model's own dict, draft None or a dict)
CFG_KEYS = {"model": str, "table": str, "rank": int, "world": int, "head_ip": str, "port": int, "slots": int,
            "ctx": int, "max_rows": int, "logit_rows": int, "pool": bool, "draft": (dict, type(None)),
            "links": str, "extra": dict}
# init's facts: what the server checks / sizes from (a binding may add keys)
FACT_KEYS = ("iface", "world", "vocab", "verify_rows", "drafts")


def cfg(model, table, rank, world, head_ip, port, slots, ctx, max_rows, logit_rows, pool=False, draft=None,
        links="", extra=None):
    """init's config dict. draft: None (no drafter) or {"kind": model.DRAFTER, "n": drafts a round}; links: world > 2,
    the rank's rails to its ring neighbours (core/transport.h parse_links); extra: the model's (server/model.py
    init_extra)."""
    c = {"model": model, "table": table, "rank": int(rank), "world": int(world), "head_ip": head_ip, "port": int(port),
         "slots": int(slots), "ctx": int(ctx), "max_rows": int(max_rows), "logit_rows": int(logit_rows),
         "pool": bool(pool), "draft": draft, "links": links, "extra": dict(extra or {})}
    check_cfg(c)
    return c


def check_cfg(c):
    for k, t in CFG_KEYS.items():
        if k not in c:
            raise ValueError(f"init cfg: no {k}")
        if not isinstance(c[k], t) or (t is int and isinstance(c[k], bool)):
            raise ValueError(f"init cfg: {k} = {c[k]!r} ({type(c[k]).__name__})")
    if not 0 <= c["rank"] < c["world"]:
        raise ValueError(f"init cfg: rank {c['rank']} of world {c['world']}")
    d = c["draft"]
    if d is not None and (not isinstance(d.get("kind"), str) or not isinstance(d.get("n"), int) or d["n"] < 1):
        raise ValueError(f"init cfg: draft {d!r} (None or {{kind: str, n: int ≥ 1}})")


def check_facts(f, world):
    """init's facts: the binding's interface version must be this one, and its world the one asked for."""
    if not isinstance(f, dict) or f.get("iface") != IFACE:
        got = f.get("iface") if isinstance(f, dict) else type(f).__name__
        raise RuntimeError(f"engine interface {got}, the server speaks iface {IFACE} — rebuild the engine module")
    if f.get("world") != world:
        raise RuntimeError(f"engine world {f.get('world')}, asked {world}")
    miss = [k for k in FACT_KEYS if k not in f]
    if miss:
        raise RuntimeError(f"engine facts without {', '.join(miss)}")
