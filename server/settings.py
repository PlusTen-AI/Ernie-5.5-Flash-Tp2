"""Settings and link probe. Stdlib only: runs on the host (./start.sh, Python >= 3.11) and in the container.

Settings: serve.toml (every common setting with its default, in git) < serve.model.toml (the model's defaults and
its own keys, in git) < serve.local.toml (these machines, not in git) < environment XX_<SECTION>_<KEY> < command line
`--set section.key=value`. Unknown sections or keys are errors. serve.model.toml's [alias] table ("old.key" =
"new.key") keeps old keys working in serve.local.toml, the environment and --set (a new key may be a patch:
"patches.<name>", for an old server switch that is a patch now). Every [paths] value: ~ expanded.

Link probe (run on each node at every start, nothing is stored): from an address on the direct CX7 link, the route to
it gives this node's interface and address, sysfs gives the RDMA device on that interface and its RoCE v2 GID entry
for that IPv4 address. A second rail is the other half of the same CX7 port (same NIC image GUID, same physical port
name — GB10 exposes each CX7 port as two RDMA devices) when it is up with an IPv4 address. The worker probes the
head's rail addresses in order, so rail k on both nodes is the same wire.

Ring probe (world > 2: nodes in a ring, each cabled to the next and the previous one only): every node lists its
RDMA-backed IPv4 interfaces (ifaces); two neighbours' cable = the subnets both have, up, in subnet order (rail k = the
k-th subnet at both ends); every node then checks that the route to each neighbour address leaves through that rail
(routes: interface → RDMA device, source = the rail's address). ring_rails / ring_links turn that into each rank's
XX_LINKS (docs/iface.md §4: next=<hca>/<ip>/<peer>+…;prev=…; the GID is the engine's search by address).

CLI: settings.py show | get <section.key> | probe <addr>... [--rails N] [--gid N] | ifaces | routes <addr>...
(probe, ifaces and routes print JSON)"""
import ipaddress
import json
import os
import re
import subprocess
import sys
import tomllib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SettingsError(Exception):
    pass


def version(root=REPO):
    """The engine's version: the first `## x.y.z` heading of CHANGELOG.md at the repo root."""
    try:
        with open(os.path.join(root, "CHANGELOG.md")) as f:
            for line in f:
                m = re.match(r"##\s+(\d+\.\d+\.\d+)", line)
                if m:
                    return m.group(1)
    except OSError:
        pass
    return "?"


def _typed(default, raw, where):
    """Parse a string from the environment / command line by the default's type."""
    try:
        if isinstance(default, bool):
            v = raw.strip().lower()
            if v in ("1", "true", "on", "yes"):
                return True
            if v in ("0", "false", "off", "no"):
                return False
            raise ValueError
        if isinstance(default, int):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
        if isinstance(default, list):
            return [x.strip() for x in raw.split(",") if x.strip()]
        return raw
    except ValueError:
        raise SettingsError(f"{where}: '{raw}' is not a {type(default).__name__}") from None


def env_prefix(root=REPO):
    """The engine's environment prefix (plus.toml env, server/names.py; imported here, not at the top: the link probe
    runs this file alone on a node)."""
    import names
    return names.load(root)["env"]


def patch_names(root=REPO):
    """name -> default, from engine/src/model/patches.def (its XX_PATCH(…) entries, XX = the environment prefix)."""
    out = {}
    pat = re.compile(rf"\s*{env_prefix(root)}_PATCH\(\s*\d+\s*,\s*(\w+)\s*,\s*(true|false)")
    with open(os.path.join(root, "engine", "src", "model", "patches.def")) as f:
        for line in f:
            m = pat.match(line)
            if m:
                out[m.group(1)] = m.group(2) == "true"
    return out


def patch_on(eng, name, known=None):
    """eng.patch_on(name) for a patch this engine's patches.def has; False for any other name (an engine stops on a
    name it does not know — docs/iface.md §1.1). known: patch_names() when the caller has it."""
    known = patch_names() if known is None else known
    return name in known and bool(eng.patch_on(name))


def _toml(path, where):
    with open(path, "rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise SettingsError(f"{where}: {e}") from None


def defaults(root=REPO):
    """(every setting's default for this model, its aliases): serve.toml < serve.model.toml. A model key or section
    that serve.toml lacks is the model's own; one it has keeps its type. aliases: {"old.key": ("sec", "key")}."""
    s = _toml(os.path.join(root, "serve.toml"), "serve.toml")
    mp = os.path.join(root, "serve.model.toml")
    m = _toml(mp, "serve.model.toml") if os.path.exists(mp) else {}
    raw = m.pop("alias", {})
    for sec, kv in m.items():
        if not isinstance(kv, dict):
            raise SettingsError(f"serve.model.toml: {sec} is not a section")
        if sec == "patches":
            raise SettingsError("serve.model.toml: [patches] — a patch's default is engine/src/model/patches.def")
        d = s.setdefault(sec, {})
        for k, v in kv.items():
            if k in d and type(d[k]) is float and type(v) is int:
                v = float(v)  # (a whole number where the default is a float: the same value)
            if k in d and type(v) is not type(d[k]):
                raise SettingsError(f"serve.model.toml: {sec}.{k} must be a {type(d[k]).__name__}, got {v!r}")
            d[k] = v
    alias = {}
    for old, new in raw.items():
        if not isinstance(new, str) or new.count(".") != 1 or old.count(".") != 1:
            raise SettingsError(f"serve.model.toml: [alias] \"{old}\" = {new!r} (\"section.key\" = \"section.key\")")
        sec, k = new.split(".")
        if sec == "patches" and k not in patch_names(root):  # (an old server switch that is a patch now)
            raise SettingsError(f"serve.model.toml: [alias] {old} → unknown patch {new} (engine/src/model/patches.def)")
        if sec != "patches" and (sec not in s or k not in s[sec]):
            raise SettingsError(f"serve.model.toml: [alias] {old} → unknown setting {new}")
        alias[old] = (sec, k)
    return s, alias


def load(root=REPO, overrides=(), env=None):
    """Effective settings as {section: {key: value}}. overrides: ["section.key=value", ...]."""
    env = os.environ if env is None else env
    s, alias = defaults(root)
    known = patch_names(root)

    def merge(src, where):
        for sec, kv in src.items():
            if not isinstance(kv, dict):
                raise SettingsError(f"{where}: unknown section [{sec}] (known: {', '.join(s)})")
            for k, v in kv.items():
                if f"{sec}.{k}" in alias:  # an old key (serve.model.toml [alias])
                    sec2, k2 = alias[f"{sec}.{k}"]
                else:
                    sec2, k2 = sec, k
                    if sec not in s:
                        raise SettingsError(f"{where}: unknown section [{sec}] (known: {', '.join(s)})")
                if sec2 == "patches":
                    if k2 not in known:
                        raise SettingsError(f"{where}: unknown patch '{k2}' (see engine/src/model/patches.def)")
                    if not isinstance(v, bool):
                        raise SettingsError(f"{where}: patches.{k2} must be true or false")
                elif k2 not in s[sec2]:
                    raise SettingsError(f"{where}: unknown key {sec}.{k} (known: {', '.join(s[sec2])})")
                else:
                    if type(s[sec2][k2]) is float and type(v) is int:
                        v = float(v)  # (a whole number where the default is a float: the same value)
                    if type(v) is not type(s[sec2][k2]):
                        raise SettingsError(f"{where}: {sec}.{k} must be a {type(s[sec2][k2]).__name__}, got {v!r}")
                    s[sec2][k2] = v

    local = os.path.join(root, "serve.local.toml")
    if os.path.exists(local):
        merge(_toml(local, "serve.local.toml"), "serve.local.toml")
    ep = env_prefix(root)
    for (sec, k), e, name in env_values(s, alias, ep, env):
        s[sec][k] = _typed(s[sec].get(k, True), e, name)  # (patches: an alias's old name, a bool)
    for o in overrides:
        if "=" not in o or "." not in o.split("=", 1)[0]:
            raise SettingsError(f"--set {o}: expected section.key=value")
        key, raw = o.split("=", 1)
        sec, k = alias.get(key, key.split(".", 1))
        if sec == "patches":
            merge({sec: {k: _typed(True, raw, f"--set {o}")}}, "--set")
        elif sec in s and k in s[sec]:
            s[sec][k] = _typed(s[sec][k], raw, f"--set {o}")
        else:
            raise SettingsError(f"--set {o}: unknown setting {key}")
    sv = s["server"]
    if not 1 <= sv["slots"] <= 16:
        raise SettingsError(f"server.slots must be 1 … 16 (the engine's verify step: ≤ 128 rows), got {sv['slots']}")
    if sv["decode_chunk"] < 0:
        raise SettingsError(f"server.decode_chunk must be ≥ 0, got {sv['decode_chunk']}")
    if sv["decode_rounds"] < 1:
        raise SettingsError(f"server.decode_rounds must be ≥ 1, got {sv['decode_rounds']}")
    if sv["prefill_gather_idle_ms"] < 0:
        raise SettingsError(f"server.prefill_gather_idle_ms must be ≥ 0, got {sv['prefill_gather_idle_ms']}")
    if sv["prefill_shortest"] < 0:
        raise SettingsError(f"server.prefill_shortest must be ≥ 0, got {sv['prefill_shortest']}")
    if sv["pool_full"] not in ("end", "preempt"):
        raise SettingsError(f'server.pool_full must be "end" or "preempt", got {sv["pool_full"]!r}')
    c = s["cluster"]
    if c["world"] < 2:
        raise SettingsError(f"cluster.world must be ≥ 2, got {c['world']}")
    if c["nodes"] and c["worker"]:
        raise SettingsError("cluster.nodes and cluster.worker are both set — one of them (worker: world 2 only)")
    if c["nodes"] and len(c["nodes"]) != c["world"] - 1:
        raise SettingsError(f"cluster.nodes: {len(c['nodes'])} worker(s) for cluster.world {c['world']} "
                            f"(world − 1 = {c['world'] - 1})")
    if c["node_addrs"] and len(c["node_addrs"]) != len(c["nodes"]):
        raise SettingsError(f"cluster.node_addrs: {len(c['node_addrs'])} address(es) for {len(c['nodes'])} "
                            "cluster.nodes (one address a worker)")
    # (world > 2 without cluster.nodes loads, as world 2 without cluster.worker does — a model's default world may be 4
    # before serve.local.toml names the nodes; ./start.sh check / start say what is missing)
    p = s["paths"]
    for k, v in p.items():  # every path-like value: ~ expanded (keys of a model's own included)
        if isinstance(v, str) and v:
            p[k] = os.path.expanduser(v)
    for k in ("weights", "work"):
        if p[k]:
            p[k] = os.path.normpath(os.path.join(root, p[k]))
    return s


def pool_args(root=REPO, reserve=None, cap=None):
    """kv_pool_init's (reserve_gib, max_gib) as the server passes them (server/main.py): server.memory_free_gib and
    server.kv_pool_gib in the settings' precedence (load: serve.toml < serve.model.toml < serve.local.toml <
    environment); a value given (not None: a tool's own argument) wins. The measurement tools' pool is then the served
    one (e.g. a model's kv_pool_gib cap), not every byte past the reserve."""
    sv = load(root)["server"]
    return (float(sv["memory_free_gib"]) if reserve is None else float(reserve),
            float(sv["kv_pool_gib"]) if cap is None else float(cap))


def env_values(s, alias, ep, env):
    """[((section, key), value, variable name)] of XX_<SECTION>_<KEY> set in env — an alias's old name too (the
    current name wins when both are set)."""
    out, seen = [], set()
    for sec, kv in s.items():
        if sec == "patches":
            continue
        for k in kv:
            name = f"{ep}_{sec.upper()}_{k.upper()}"
            if env.get(name) is not None:
                out.append(((sec, k), env[name], name))
                seen.add((sec, k))
    for old, (sec, k) in alias.items():  # (an alias to a patch too: the old server switch's variable)
        o1, o2 = old.split(".")
        name = f"{ep}_{o1.upper()}_{o2.upper()}"
        if (sec, k) not in seen and env.get(name) is not None:
            out.append(((sec, k), env[name], name))
    return out


def env_sets(root=REPO, env=None):
    """The XX_<SECTION>_<KEY> variables set in env (old alias names included) as ["section.key=value", …] — the
    launcher passes them to the containers as --set (server.api_key excepted: it goes as its own variable)."""
    env = os.environ if env is None else env
    s, alias = defaults(root)
    return [f"{sec}.{k}={v}" for (sec, k), v, _ in env_values(s, alias, env_prefix(root), env)
            if (sec, k) != ("server", "api_key")]


def patches_env(s, root=REPO, overrides=(), env=None):
    """The patch switches as one XX_PATCHES value ("+a,-b"; empty = all defaults; the engine takes the last word for a
    name) in the settings' precedence: the [patches] section from the files (serve.local.toml), then a XX_PATCHES set in
    the environment, then the patches the overrides set (--set, and XX_<SECTION>_<KEY> of an alias to a patch) — so
    --set > environment > serve.local.toml for a patch as for any other key."""
    env = os.environ if env is None else env
    _, alias = defaults(root)
    over = {}
    for o in overrides:
        key, raw = o.split("=", 1)
        sec, k = alias.get(key, key.split(".", 1))
        if sec == "patches":
            over[k] = _typed(True, raw, f"--set {o}")
    fmt = lambda d: ",".join(("+" if v else "-") + k for k, v in d.items())  # noqa: E731
    files = {k: v for k, v in s["patches"].items() if k not in over}
    return ",".join(x for x in (fmt(files), env.get(f"{env_prefix(root)}_PATCHES", ""), fmt(over)) if x)


def worker_addrs(s):
    """The (first) worker's CX7 address(es): cluster.worker_addr, else the host part of cluster.worker (cluster.nodes:
    its first entry's address)."""
    if s["cluster"]["nodes"]:
        return list(workers(s)[0][1])
    a = list(s["cluster"]["worker_addr"])
    if not a and s["cluster"]["worker"]:
        a = [s["cluster"]["worker"].rsplit("@", 1)[-1]]
    return a


def workers(s):
    """The worker ranks 1 … world − 1 in rank order as [(ssh target, [CX7 addresses])]: cluster.nodes / node_addrs
    (an address a worker; empty = the host part of its nodes entry), or for world 2 cluster.worker / worker_addr. []
    while none is set."""
    c = s["cluster"]
    if c["nodes"]:
        addrs = list(c["node_addrs"]) or [n.rsplit("@", 1)[-1] for n in c["nodes"]]
        return [(n, [a]) for n, a in zip(c["nodes"], addrs)]
    if not c["worker"]:
        return []
    a = list(c["worker_addr"]) or [c["worker"].rsplit("@", 1)[-1]]
    return [(c["worker"], a)]


# ---- link probe --------------------------------------------------------------------------------------------------
class ProbeError(Exception):
    pass


def _read(path, default=""):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def _route(addr):
    """(interface, source address) of the direct route to addr."""
    try:
        ipaddress.IPv4Address(addr)
    except ValueError:
        raise ProbeError(f"'{addr}' is not an IPv4 address (cluster.worker_addr takes CX7 IPv4 addresses)") from None
    r = subprocess.run(["ip", "-o", "route", "get", addr], capture_output=True, text=True)
    w = r.stdout.split()
    if r.returncode or "dev" not in w:
        raise ProbeError(f"no route to {addr}: {(r.stderr or r.stdout).strip()}")
    if w[0] == "local":
        raise ProbeError(f"{addr} is this node's own address")
    if "via" in w:
        raise ProbeError(f"{addr} is reached through a gateway ({w[w.index('via') + 1]}), not a direct CX7 link")
    return w[w.index("dev") + 1], w[w.index("src") + 1] if "src" in w else None


def _ipv4(dev):
    """[(address, prefix length)] of an interface."""
    r = subprocess.run(["ip", "-o", "-4", "addr", "show", "dev", dev], capture_output=True, text=True)
    return [(m.group(1), int(m.group(2))) for m in re.finditer(r"inet (\d+\.\d+\.\d+\.\d+)/(\d+)", r.stdout)]


def _hca_of(dev):
    d = f"/sys/class/net/{dev}/device/infiniband"
    try:
        h = sorted(os.listdir(d))
    except OSError:
        h = []
    return h[0] if h else None


def _netdev_of(hca):
    try:
        return sorted(os.listdir(f"/sys/class/infiniband/{hca}/device/net"))[0]
    except (OSError, IndexError):
        return None


def _gid(hca, dev, ip, want=-1):
    """Index of the RoCE v2 GID entry of hca port 1 holding ip (IPv4-mapped) on dev."""
    p = f"/sys/class/infiniband/{hca}/ports/1"
    mapped = ipaddress.IPv6Address("::ffff:" + ip).exploded
    try:
        idx = sorted(int(i) for i in os.listdir(f"{p}/gids"))
    except OSError:
        raise ProbeError(f"{hca}: no GID table in sysfs") from None
    for i in idx:
        if want >= 0 and i != want:
            continue
        g = _read(f"{p}/gids/{i}")
        t = _read(f"{p}/gid_attrs/types/{i}")
        n = _read(f"{p}/gid_attrs/ndevs/{i}")
        if g == mapped and "v2" in t and n == dev:
            return i
    if want >= 0:
        raise ProbeError(f"{hca}: GID index {want} is not the RoCE v2 entry of {ip} on {dev} (cluster.gid_index)")
    raise ProbeError(f"{hca}: no RoCE v2 GID entry for {ip} on {dev} — is RoCE v2 enabled on this interface?")


def _rail(dev, ip, why, gid=-1):
    hca = _hca_of(dev)
    if not hca:
        raise ProbeError(f"{dev} ({why}) has no RDMA device — set cluster.worker_addr to the worker's CX7 address")
    st = _read(f"/sys/class/infiniband/{hca}/ports/1/state")
    if "ACTIVE" not in st:
        raise ProbeError(f"{hca} on {dev} ({why}) is not active: {st or 'unknown state'}")
    pre = dict(_ipv4(dev)).get(ip)
    if pre is None:
        raise ProbeError(f"{dev} has no IPv4 address {ip}")
    return {"hca": hca, "dev": dev, "ip": ip, "prefix": pre, "gid": _gid(hca, dev, ip, gid),
            "mtu": int(_read(f"/sys/class/net/{dev}/mtu", "0"))}


def _siblings(hca):
    """Other RDMA devices on the same CX7 port (same NIC image GUID and physical port name), up, with IPv4."""
    base = "/sys/class/infiniband"
    guid = _read(f"{base}/{hca}/sys_image_guid")
    ppn = _read(f"/sys/class/net/{_netdev_of(hca)}/phys_port_name")
    out = []
    for h in sorted(os.listdir(base)):
        n = _netdev_of(h)
        if h == hca or not n or _read(f"{base}/{h}/sys_image_guid") != guid:
            continue
        if _read(f"/sys/class/net/{n}/phys_port_name") != ppn or "ACTIVE" not in _read(f"{base}/{h}/ports/1/state"):
            continue
        a = _ipv4(n)
        if a:
            out.append((n, a[0][0]))
    return out


def probe(targets, rails=0, gid=-1):
    """Rails of this node toward targets (addresses on the peer). One target: the routed device + its siblings
    (rails = 0: all, 1: only the routed one). Several targets: one rail per target, in that order."""
    if not targets:
        raise ProbeError("no CX7 address given (cluster.worker_addr)")
    out = []
    for t in targets:
        dev, src = _route(t)
        out.append(_rail(dev, src, f"route to {t}", gid))
    if len(targets) == 1 and rails != 1:
        for n, ip in _siblings(out[0]["hca"]):
            out.append(_rail(n, ip, f"sibling of {out[0]['hca']}", gid))
    if rails > 0:
        out = out[:rails]
    if len({r["hca"] for r in out}) < len(out):
        raise ProbeError("two rails on the same RDMA device: " + ", ".join(r["hca"] for r in out))
    return out


def ifaces():
    """This node's RDMA-backed interfaces with an IPv4 address: [{dev, hca, ip, prefix, state, mtu}] (ring probe)."""
    out = []
    for dev in sorted(os.listdir("/sys/class/net")):
        hca = _hca_of(dev)
        if not hca:
            continue
        st = _read(f"/sys/class/infiniband/{hca}/ports/1/state").split(":")[-1].strip()
        for ip, pre in _ipv4(dev):
            out.append({"dev": dev, "hca": hca, "ip": ip, "prefix": pre, "state": st,
                        "mtu": int(_read(f"/sys/class/net/{dev}/mtu", "0"))})
    return out


def routes(peers):
    """The route to each address: [{peer, dev, src, hca, via}] (ring probe; '' where there is none)."""
    out = []
    for p in peers:
        r = subprocess.run(["ip", "-o", "route", "get", p], capture_output=True, text=True).stdout.split()
        dev = r[r.index("dev") + 1] if "dev" in r else ""
        out.append({"peer": p, "dev": dev, "src": r[r.index("src") + 1] if "src" in r else "",
                    "hca": (_hca_of(dev) or "") if dev else "", "via": r[r.index("via") + 1] if "via" in r else ""})
    return out


def _net(e):
    return ipaddress.IPv4Network(f"{e['ip']}/{e['prefix']}", strict=False)


def ring_rails(nodes, names=None):
    """nodes[r] = ifaces() of rank r's node, ranks in ring order (r's neighbours: r ± 1 mod N). → per rank
    {"next": [(mine, theirs), …], "prev": […]}: the rails of the cable to each neighbour (interface dicts of both ends) —
    the subnets both have, up (ACTIVE), in subnet order, so rail k is the same wire at both ends. ProbeError when a
    rank has no cable to a neighbour or a different rail count toward its two neighbours (a node out of ring order)."""
    n = len(nodes)
    names = names or [f"rank {r}" for r in range(n)]
    if n < 3:
        raise ProbeError(f"a ring takes 3 or more nodes, got {n}")

    def cable(a, b):
        out = []
        for x in nodes[a]:
            for y in nodes[b]:
                if "ACTIVE" in x["state"] and "ACTIVE" in y["state"] and _net(x) == _net(y) and x["ip"] != y["ip"]:
                    out.append((_net(x), x, y))
        return [(x, y) for _, x, y in sorted(out, key=lambda t: t[0])]
    out = []
    for r in range(n):
        nx, pv = cable(r, (r + 1) % n), cable(r, (r - 1) % n)
        if not nx or not pv or len(nx) != len(pv):
            raise ProbeError(f"{names[r]}: {len(nx)} rail(s) toward the next node {names[(r + 1) % n]}, {len(pv)} toward "
                             f"the previous {names[(r - 1) % n]} — cluster.nodes must list the nodes in cable order "
                             "(each cabled to the next, the last to the head)")
        if {x["hca"] for x, _ in nx} & {x["hca"] for x, _ in pv}:
            raise ProbeError(f"{names[r]}: one RDMA device toward both neighbours ({', '.join(x['hca'] for x, _ in nx)})")
        out.append({"next": nx, "prev": pv})
    return out


def ring_links(rails, rts, gid=-1, name="this node"):
    """One rank's XX_LINKS from its ring_rails entry and its node's routes() to every neighbour address: each route must
    leave through the rail (no gateway, source = the rail's address, an RDMA device). gid ≥ 0: appended to every rail
    (cluster.gid_index), else the engine finds the RoCE v2 entry of the address."""
    rt = {x["peer"]: x for x in rts}
    side = []
    for s in ("next", "prev"):
        rr = []
        for x, y in rails[s]:
            t = rt.get(y["ip"], {})
            if t.get("via") or t.get("src") != x["ip"] or t.get("hca") != x["hca"]:
                raise ProbeError(f"{name}: the route to {y['ip']} leaves by {t.get('dev') or '?'} ({t.get('src') or '?'}"
                                 f"{', via ' + t['via'] if t.get('via') else ''}), not the rail {x['dev']} {x['ip']}")
            rr.append(f"{x['hca']}/{x['ip']}/{y['ip']}" + (f"/{gid}" if gid >= 0 else ""))
        side.append(s + "=" + "+".join(rr))
    return ";".join(side)


def same_wire(a, b):
    """Rails a (one node) and b (the other) are on one subnet."""
    na = ipaddress.IPv4Network(f"{a['ip']}/{a['prefix']}", strict=False)
    return ipaddress.IPv4Address(b["ip"]) in na


def main(argv):
    if not argv or argv[0] not in ("show", "get", "probe", "ifaces", "routes"):
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    try:
        if argv[0] == "probe":
            rails, gid, addrs, i = 0, -1, [], 1
            while i < len(argv):
                if argv[i] in ("--rails", "--gid"):
                    v = int(argv[i + 1])
                    rails, gid = (v, gid) if argv[i] == "--rails" else (rails, v)
                    i += 2
                else:
                    addrs.append(argv[i])
                    i += 1
            print(json.dumps(probe(addrs, rails, gid)))
            return 0
        if argv[0] == "ifaces":
            print(json.dumps(ifaces()))
            return 0
        if argv[0] == "routes":
            print(json.dumps(routes(argv[1:])))
            return 0
        s = load()
        if argv[0] == "show":
            print(json.dumps(s, indent=1))
        else:
            sec, k = argv[1].split(".", 1)
            v = s[sec][k]
            print(",".join(v) if isinstance(v, list) else str(v).lower() if isinstance(v, bool) else v)
        return 0
    except (SettingsError, ProbeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
