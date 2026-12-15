"""Host-side control of the server. Runs on the head node (rank 0) and reaches the workers (rank 1 … world − 1:
cluster.worker for world 2, else cluster.nodes) by ssh. Stdlib only (Python >= 3.11 on the host). ./start.sh and
./stop.sh call it. A model runs on the worlds its server/model.py WORLDS lists; everything here is per rank.
World 2: one pair, its two CX7 rails (NCCL + RDMA). World > 2: a ring (cluster.nodes in cable order, the last cabled
back to the head) — every rank's rails to its two neighbours probed at each start (settings.ring_rails), the engine's
ring transport, the command link and the ranks' rendezvous over the addresses ssh reaches (not the cables: the head
has none to the ranks across the ring), and big copies (image, checkpoint, repo) hop by hop over the cables
(data_ssh).

  start [--set section.key=value ...]   copy the repo to the worker, read the link on both nodes, build the image
                                        and the tensor table if missing (first start), start both ranks, wait until
                                        /health answers
  restart                               stop, then start
  check                                 everything start needs, one line each (nothing is changed)
  download [<variant>] [--dry-run]      the checkpoint from Hugging Face into paths.weights on the head (none =
                                        paths.weights_repo @ weights_revision; a variant: one of server/model.py
                                        VARIANTS, in its own repository or paths.weights_repo), copied to the worker
                                        (cluster.weights_on "head" / "worker": fetched on that node, the other one
                                        gets only the small files)
                                        (HF_TOKEN used if set); model.SHARED files are hardlinked from a sibling
                                        checkpoint folder that has them; then the files model.download_extra(S)
                                        names (a setting's, e.g. an option's adapter) beside the weight files;
                                        --dry-run: what it would do, nothing fetched or changed
                                        (cluster.weights_on "rank": the model's own download, if it has one —
                                        model.download_rank; its words are the model's)
  stop                                  both ranks down; their logs are kept in <work>/results/serve/ for 7 days
  status                                containers and /health
  logs [N]                              rank 0's last N screen lines
  pair NAME [--timeout S] [--models-parent | --no-models] -- CMD...
        (development) run CMD (+ --rank R) on every rank in the image with the same link setup (ranks N−1 … 1
        first, rank 0 last; one failing or the time limit stops all), keep the logs in
        <work>/results/runs/tp<N>-NAME-<time>/ (world > 2: the head's image copied first to a node without it)"""
import hashlib
import ipaddress
import json
import os
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "tools")]
import model  # noqa: E402  (MODEL: the model's hooks; stdlib only)
import names  # noqa: E402
import qlog  # noqa: E402
import settings  # noqa: E402

LABEL = names.LABEL
SERVE = os.environ.get(names.env("CONTAINER")) or names.CONTAINER  # model-tp<nodes>-engine; the development server
# runs as <container>-dev (XX_CONTAINER), so it never touches a server the model proxy started from the deployed copy
# The development server (tools/dev.sh: a -dev container) runs each node's development image <image>:dev (the one the
# development tools use), never built, tagged or copied here; the deployed server the <image>:<Dockerfile sha> one
DEV = SERVE.endswith("-dev")
PASS_ENV = (names.env("RDMA_INIT"), names.env("RDMA_TIMEOUT_S"), names.env("SYNC"), "CUDA_LAUNCH_BLOCKING",
            "NCCL_DEBUG", names.env("RDMA_CPU"), names.env("RING_CPU"), names.env("RING_BOOT_S"),
            names.env("RING_BLOCKS"))  # if set here
SYNC_EXCLUDE = (".git", ".claude", ".venv", "__pycache__", ".DS_Store", "results/raw", "build")
SCREEN = r"^(.\[36m)?\[[^]]+\]"  # the `[tag] line` screen lines in a container log
KEEP_DAYS = 7  # a run's saved logs (rank<R>-, timing-, http-, build<R>-<time>.log) are removed after this many days
# MODEL (server/model.py, what each is: there): the download variants, the files they share with the checkpoint, the
# MemAvailable a start needs, the checkpoint's weight files (shell globs in its folder)
VARIANTS = getattr(model, "VARIANTS", {})
SHARED = getattr(model, "SHARED", {})
NEED_MEM_GIB = getattr(model, "NEED_MEM_GIB", 0)
WEIGHT_GLOBS = " ".join(getattr(model, "WEIGHT_GLOBS", ("*.safetensors",)))
PARTIAL = f".{names.STEM}-download"  # in a checkpoint folder while ./start.sh download fills it (a rerun resumes there)
# MODEL (server/model.py EXTRA_FILES, optional): files from another repo beside the checkpoint (fetched with it, checked
# by sha256, mounted read-only, named to the engine in an environment variable, a patch off on a node without it)
EXTRA = getattr(model, "EXTRA_FILES", ())
# MODEL (server/model.py download_extra(S), optional): files a setting asks for inside the checkpoint folder (e.g. an
# option's adapter) → [(repo, revision, file, dest relative to the checkpoint folder, sha256 or None)], [] = none; fetched
# by ./start.sh download as the checkpoint is (in the image, on the node(s) with its weight files)
DOWNLOAD_EXTRA = getattr(model, "download_extra", None)
# MODEL (server/model.py download_rank(ctl, args), optional): ./start.sh download of a model whose nodes each hold only
# their own rank's part (cluster.weights_on "rank") — the model's own fetch, cut and placing; ctl = this Ctl (settings,
# the nodes, the copy path, the image, the weights check), args = the words after `download` (--set taken out) → the
# exit code. Without the hook such a model's download says that its parts are cut by the model's split tool
DOWNLOAD_RANK = getattr(model, "download_rank", None)


def q(s):
    return shlex.quote(str(s))


class Ctl:
    def __init__(self, overrides):
        # XX_<SECTION>_<KEY> from this shell (an old alias name too) → --set for the containers (the API key goes as -e)
        self.overrides = settings.env_sets(REPO) + list(overrides)
        self.S = settings.load(REPO, self.overrides)
        c, p = self.S["cluster"], self.S["paths"]
        # ranks: 0 = this node, 1 … world − 1 = the workers in rank order (ssh targets)
        self.world = c["world"]
        self.ranks, self.wranks = tuple(range(self.world)), tuple(range(1, self.world))
        self.workers = {i + 1: w for i, (w, _) in enumerate(settings.workers(self.S))}
        self.worker = self.workers.get(1, "")  # (world 2: the worker)
        self.repo = {0: REPO, **{r: p["worker_repo"] or REPO for r in self.wranks}}
        w = p["work"]
        self.work = {r: (self.repo[r] + w[len(REPO):]) if r and w.startswith(REPO + os.sep) else w for r in self.ranks}
        self.both = "both" if self.world == 2 else f"all {self.world}"  # (messages)
        # cluster.weights_on: the one node with the checkpoint's weight files (None: every node has its own copy);
        # "rank": every node has only its own rank's part (per_rank)
        wo = c["weights_on"]
        if wo not in ("both", "head", "worker", "rank") or (wo in ("head", "worker") and self.world != 2):
            qlog.fail("settings", f"cluster.weights_on {wo!r}: \"both\", \"head\", \"worker\" or \"rank\"" +
                      (" — world > 2 takes \"both\" or \"rank\"" if self.world != 2 else ""))
        self.holder = {"both": None, "head": 0, "worker": 1, "rank": None}[wo]
        self.per_rank = wo == "rank"
        self.rails, self.links = {}, {}  # rank → its rails (link()); world > 2: rank → its XX_LINKS value
        # world > 2 (link_ring): the cables a rank (settings.ring_rails), each worker's command-link address and the
        # head's address on the route to it (XX_HEAD_IP of that rank: its rendezvous with rank 0)
        self.ring, self.link_addr, self.head_for = None, {}, {}
        with open(os.path.join(REPO, "docker", "Dockerfile"), "rb") as f:
            img = p["image"] or names.IMAGE
            self.tag = f"{img}:dev" if DEV else f"{img}:{hashlib.sha256(f.read()).hexdigest()[:8]}"
        self.host = socket.gethostname()

    # ---- shell on either node ------------------------------------------------------------------------------------
    def sh(self, rank, cmd, timeout=None):
        a = ["bash", "-c", cmd] if rank == 0 else \
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", self.workers.get(rank, ""), cmd]
        try:
            return subprocess.run(a, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(a, 124, "", f"timed out after {timeout} s")

    def node(self, rank):
        return self.host if rank == 0 else self.workers.get(rank, "")

    def workers_txt(self):
        """the workers for a message: 'rank 1 <host>' (world 2), else 'ranks 1 … N <h1>, <h2>, …'"""
        return (f"rank 1 {self.worker}" if self.world == 2 else
                f"ranks 1 … {self.world - 1} {', '.join(self.node(r) for r in self.wranks)}")

    def commit(self):
        """This checkout's commit (+modified when tracked files differ); XX_COMMIT from the shell wins (a copy
        without .git, as in development); '' when unknown."""
        if os.environ.get(names.env("COMMIT")):
            return os.environ[names.env("COMMIT")]
        try:
            r = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
            if r.returncode:
                return ""
            d = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True)
            return r.stdout.strip() + (" +modified" if d.stdout.strip() else "")
        except OSError:
            return ""

    def require(self):
        c, p = self.S["cluster"], self.S["paths"]
        miss = [k for k, v in (("cluster.worker" if self.world == 2 else "cluster.nodes", self.worker),
                               ("paths.weights", p["weights"])) if not v]
        if miss:
            qlog.fail("start", f"set {' and '.join(miss)} in serve.local.toml (see serve.local.toml.example)")
        if not os.path.isfile(os.path.join(p["weights"], "config.json")):
            qlog.fail("start", f"no checkpoint at {p['weights']} (paths.weights)")
        for rk in self.wranks:
            r = self.sh(rk, "true", timeout=20)
            if r.returncode:
                qlog.fail("start", f"ssh {self.node(rk)} failed: {r.stderr.strip()[-200:]} "
                                   f"({'cluster.worker' if self.world == 2 else 'cluster.nodes'}; key login needed)")

    def sync(self):
        """Copy this repo to every worker (rsync --delete inside the repo folder only, never the work folder)."""
        for wr in self.wranks:
            dst, n = self.repo[wr], self.node(wr)
            r = self.sh(wr, f"test ! -e {q(dst)} || test -z \"$(ls -A {q(dst)})\" || test -f {q(dst)}/start.sh")
            if r.returncode:
                qlog.fail("sync", f"{n}:{dst} exists and is not this repo — set paths.worker_repo")
            ex = list(SYNC_EXCLUDE)
            for rk in (0, wr):
                if self.work[rk].startswith(self.repo[rk] + os.sep):
                    ex.append("/" + os.path.relpath(self.work[rk], self.repo[rk]))
            self.sh(wr, f"mkdir -p {q(dst)}")
            sa, t = self.data_ssh(wr)
            a = ["rsync", "-a", "--delete", "-e", shlex.join(sa)] + [f"--exclude={e}" for e in ex] + \
                [REPO + "/", f"{t}:{dst}/"]
            r = subprocess.run(a, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode:
                qlog.fail("sync", f"copy to {n}:{dst} failed: {r.stderr.strip()[-300:]}")

    def link(self):
        """Rails on both nodes (rail k of the head and of the worker on one subnet). World > 2: link_ring."""
        c = self.S["cluster"]
        if self.world != 2:
            return self.link_ring()
        try:
            head = settings.probe(settings.worker_addrs(self.S), c["rails"], c["gid_index"])
        except settings.ProbeError as e:
            qlog.fail("link", f"{self.host}: {e}")
        # the probe runs on the worker from this file through ssh stdin: nothing has to be on the worker yet
        with open(os.path.join(HERE, "settings.py")) as f:
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", self.worker,
                                f"python3 - probe {' '.join(h['ip'] for h in head)} --rails {len(head)} "
                                f"--gid {c['gid_index']}"], stdin=f, capture_output=True, text=True, timeout=30)
        if r.returncode:
            qlog.fail("link", f"{self.worker}: {(r.stderr or r.stdout).strip().removeprefix('error: ')}")
        wk = json.loads(r.stdout)
        if len(wk) != len(head):
            qlog.fail("link", f"{len(head)} rails on {self.host}, {len(wk)} on {self.worker}")
        for k, (h, w) in enumerate(zip(head, wk)):
            if not settings.same_wire(h, w):
                qlog.fail("link", f"rail {k}: {h['ip']}/{h['prefix']} and {w['ip']} are not on one subnet")
        for rails, n in ((head, self.host), (wk, self.worker)):
            if len({x["gid"] for x in rails}) > 1:
                qlog.warn("link", f"{n}: GID index differs between rails ({[x['gid'] for x in rails]}); NCCL uses "
                                  f"{rails[0]['gid']} for all — set cluster.gid_index or cluster.rails = 1")
        self.rails = {0: head, 1: wk}
        return head, wk

    def probe_json(self, rank, *args):
        """settings.py <args> on that node (a worker: the file through ssh stdin, nothing has to be there) → its JSON."""
        with open(os.path.join(HERE, "settings.py")) as f:
            a = [sys.executable, os.path.join(HERE, "settings.py"), *args] if rank == 0 else \
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", self.workers[rank],
                 "python3 - " + " ".join(q(x) for x in args)]
            try:
                r = subprocess.run(a, stdin=f if rank else subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
            except subprocess.TimeoutExpired:
                qlog.fail("link", f"{self.node(rank)}: the probe did not answer in 30 s")
        if r.returncode:
            qlog.fail("link", f"{self.node(rank)}: {(r.stderr or r.stdout).strip().removeprefix('error: ')[-200:]}")
        return json.loads(r.stdout)

    def ssh_conf(self, target):
        """(the name ssh keeps the host key under, port, host name) of an ssh target as this node's ssh resolves it."""
        r = subprocess.run(["ssh", "-G", target], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        kv = dict(x.split(" ", 1) for x in r.stdout.splitlines() if " " in x)
        host = kv.get("hostname", target.rsplit("@", 1)[-1])
        return kv.get("hostkeyalias", host), kv.get("port", "22"), host

    def addr_of(self, target):
        """The IPv4 address of an ssh target's host (its HostName, resolved here)."""
        h = self.ssh_conf(target)[2]
        try:
            return str(ipaddress.IPv4Address(h))
        except ValueError:
            try:
                return socket.gethostbyname(h)
            except OSError:
                qlog.fail("link", f"cannot resolve {h} (ssh {target}) — set cluster.node_addrs")

    def link_ring(self):
        """World > 2: every node's RDMA interfaces → the ring's cables (settings.ring_rails, nodes in cluster order), each
        rank's routes to its neighbours checked on its node → self.links (XX_LINKS a rank), self.rails (a rank's rails
        toward the next node, with the peer address: messages and MTU pings), self.ring. Then the addresses off the
        cables: each worker's command-link address (cluster.node_addrs, else its ssh host) and the head's address on
        the route to it (that rank's XX_HEAD_IP: its rendezvous with rank 0)."""
        c = self.S["cluster"]
        nm = [self.node(r) for r in self.ranks]
        try:
            ring = settings.ring_rails([self.probe_json(r, "ifaces") for r in self.ranks], nm)
            for r in self.ranks:
                peers = [y["ip"] for sd in ("next", "prev") for _, y in ring[r][sd]]
                self.links[r] = settings.ring_links(ring[r], self.probe_json(r, "routes", *peers), c["gid_index"], nm[r])
                self.rails[r] = [dict(x, peer=y["ip"]) for x, y in ring[r]["next"]]
        except settings.ProbeError as e:
            qlog.fail("link", str(e))
        self.ring = ring
        for r, (w, a) in zip(self.wranks, settings.workers(self.S)):
            addr = a[0] if c["node_addrs"] else self.addr_of(w)
            src = settings.routes([addr])[0]["src"]  # (on this node: the head)
            if not src:
                qlog.fail("link", f"no route from {self.host} to {self.node(r)} ({addr})")
            self.link_addr[r], self.head_for[r] = addr, src
        self.head_for[0] = self.head_for[1]

    def data_ssh(self, rank, fast=False):
        """(ssh argv without the target, the target) for big copies to worker `rank` (image, checkpoint, tensor table,
        repo). World 2: the worker's ssh target (fast: the AES-GCM cipher). World > 2: over the ring's cables, hop by hop
        from the head the shorter way round — each hop to the node's address on the cable it comes in by (HostName),
        checked against the host key ssh knows the node by (HostKeyAlias), the hops before it as its ProxyCommand
        (ssh -W): the head's own login on every hop, nothing to set up on the nodes, never over the LAN."""
        fc = ["-c", "aes128-gcm@openssh.com"] if fast else []
        if self.world == 2:
            return ["ssh", "-o", "BatchMode=yes"] + fc, self.node(rank)
        if self.ring is None:
            self.link()
        N, R = self.world, self.ring
        path = [(j, R[j - 1]["next"][0][1]["ip"]) for j in range(1, rank + 1)] if rank <= N - rank else \
               [(j, R[(j + 1) % N]["prev"][0][1]["ip"]) for j in range(N - 1, rank - 1, -1)]
        argv = None
        for j, a in path:
            key, port, _ = self.ssh_conf(self.workers[j])
            hop = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-c", "aes128-gcm@openssh.com"]
            if argv:
                hop += ["-o", "ProxyCommand=" + shlex.join(argv + ["-W", f"{a}:{port}"])]
            argv = hop + ["-o", f"HostName={a}", "-o", f"HostKeyAlias={key}", self.workers[j]]
        return argv[:-1], argv[-1]

    def data_path(self, rank):
        """data_ssh's route for messages: 'A → B → C' addresses (world > 2)."""
        if self.world == 2:
            return self.node(rank)
        N, R = self.world, self.ring
        hops = [R[j - 1]["next"][0][1]["ip"] for j in range(1, rank + 1)] if rank <= N - rank else \
               [R[(j + 1) % N]["prev"][0][1]["ip"] for j in range(N - 1, rank - 1, -1)]
        return " → ".join(hops)

    def link_line(self):
        if self.world > 2:  # the ring: every cable's rail 0 (rank → next), the rail count, the smallest MTU
            nr = len(self.rails[0])
            return (f"ring of {self.world} · {nr} rail{'s' if nr > 1 else ''} a cable · " + " · ".join(
                f"{self.node(r)} {self.rails[r][0]['ip']} → {self.node((r + 1) % self.world)} {self.rails[r][0]['peer']}"
                for r in self.ranks) + f" · MTU {min(x['mtu'] for r in self.ranks for x in self.rails[r])}")
        h, w = self.rails[0], self.rails[1]
        return (f"{len(h)} rail{'s' if len(h) > 1 else ''} · " +
                " · ".join(f"{a['hca']} {a['ip']} ↔ {b['hca']} {b['ip']}" for a, b in zip(h, w)) +
                f" · GID {h[0]['gid']}/{w[0]['gid']} · MTU {h[0]['mtu']}")

    # ---- containers ----------------------------------------------------------------------------------------------
    def ids(self, rank):
        r = self.sh(rank, "echo $(id -u):$(id -g)")
        return r.stdout.strip()

    def run(self, rank, name, cmd, models_parent=False):
        p = self.S["paths"]
        work, repo, w = self.work[rank], self.repo[rank], p["weights"]
        mounts = ["-v", f"{work}:/work"]
        mk = [f"{work}/results/serve"]
        if os.path.normpath(os.path.join(work, "src")) != os.path.normpath(repo):
            mounts += ["-v", f"{repo}:/work/src"]
            mk.append(f"{work}/src")  # the mount point, made by us (not by docker as root)
        if models_parent is not None:  # (None: no checkpoint mounted — a development run without weights)
            mounts += ["-v", f"{os.path.dirname(w)}:/models:ro"] if models_parent else \
                      ["-v", f"{w}:/models/{os.path.basename(w)}:ro"]
        rails = self.rails[rank]
        if self.world == 2:  # NCCL over the pair's rails; the command link and the bootstrap on them too
            env = {"HOME": "/tmp", "HF_HOME": "/tmp/hf", "NCCL_IB_DISABLE": "0",
                   "NCCL_IB_HCA": ",".join(r["hca"] for r in rails)}
            if len(rails) > 1:
                env.update(NCCL_IB_MERGE_NICS="1", NCCL_CROSS_NIC="1")
            env.update(NCCL_IB_GID_INDEX=str(rails[0]["gid"]), NCCL_IB_ROCE_VERSION_NUM="2",
                       NCCL_IB_ADDR_FAMILY="AF_INET", NCCL_SOCKET_IFNAME=rails[0]["dev"],
                       GLOO_SOCKET_IFNAME=rails[0]["dev"], NCCL_CUMEM_ENABLE="0", NCCL_NVLS_ENABLE="0",
                       NCCL_IGNORE_CPU_AFFINITY="1",
                       **{names.env("HEAD_IP"): self.rails[0][0]["ip"], names.env("PEER_IP"): self.rails[1][0]["ip"],
                          names.env("PEER_IPS"): ",".join(self.rails[x][0]["ip"] for x in self.wranks),
                          names.env("IMAGE"): self.tag, names.env("COMMIT"): self.commit(),
                          names.env("LOG_HOST"): f"{work}/results/serve"})
        else:  # the ring (no NCCL): this rank's links, the head's address it reaches, the workers' command links
            env = {"HOME": "/tmp", "HF_HOME": "/tmp/hf", names.env("LINKS"): self.links[rank],
                   names.env("HEAD_IP"): self.head_for[rank],
                   names.env("PEER_IPS"): ",".join(self.link_addr[x] for x in self.wranks),
                   names.env("IMAGE"): self.tag, names.env("COMMIT"): self.commit(),
                   names.env("LOG_HOST"): f"{work}/results/serve"}
        pc = self.S["cluster"]["proxy_cpu"]
        if pc != -2:  # the transport's proxy thread on that core (world 2: rdma_ar's, world > 2: the ring's)
            env[names.env("RDMA_CPU" if self.world == 2 else "RING_CPU")] = str(pc)
        if self.holder is not None and models_parent is not None:  # cluster.weights_on: the files on one node only —
            # it serves the spans, the other one reads them (core/weights.cc), on the holder's CX7 address
            env[names.env("WEIGHTS_SERVE" if rank == self.holder else "WEIGHTS_FROM")] = \
                f"{self.rails[self.holder][0]['ip']}:{self.S['cluster']['weights_port']}"
        xm, xe, xoff = self.extras(rank)  # MODEL: EXTRA_FILES
        mounts += xm
        env.update(xe)
        # (serve.local.toml's [patches] < a XX_PATCHES in this shell < --set — the engine takes a name's last word; a
        # patch whose file this node lacks off whatever was set)
        pt = ",".join(x for x in (settings.patches_env(self.S, REPO, self.overrides), *xoff) if x)
        if pt:
            env[names.env("PATCHES")] = pt
        for k in PASS_ENV:
            if os.environ.get(k):
                env[k] = os.environ[k]
        ak = names.env("SERVER_API_KEY")
        key = ["-e", ak] if rank == 0 and os.environ.get(ak) else []  # value from env
        a = ["docker", "run", "-d", "--init", "--name", name, "--label", LABEL, "--user", self.ids(rank),
             "--gpus", "all", "--ipc=host", "--network", "host", "--device", "/dev/infiniband", "--cap-add", "IPC_LOCK",
             "--ulimit", "memlock=-1:-1", "--log-driver", "json-file", "--log-opt", "max-size=50m",
             "--log-opt", "max-file=2", *mounts, "-w", "/work/src", *key]  # a running container's log: ≤ 2 × 50 MB
        for k, v in env.items():
            a += ["-e", f"{k}={v}"]
        a += [self.tag, *cmd, "--rank", str(rank)]
        r = self.sh(rank, f"mkdir -p {' '.join(q(x) for x in mk)} && docker rm -f {name} >/dev/null 2>&1; "
                          + " ".join(q(x) for x in a))
        if r.returncode:
            qlog.fail("start", f"{self.node(rank)}: docker run failed: {r.stderr.strip()[-300:]}")

    def extra_path(self, e):
        """An EXTRA_FILES entry's file on the nodes: paths.<path_key>, else <weights>/../<dir>/<file>."""
        p = self.S["paths"]
        return p.get(e["path_key"]) or os.path.join(os.path.dirname(p["weights"].rstrip("/")), e["dir"], e["file"])

    def extras(self, rank):
        """EXTRA_FILES on this node: (mounts, env, patches off) — a present file mounted alone (read-only) at
        <mount>/<name> and named in XX_<env>; a missing one turns its patch off (said once)."""
        mounts, env, off = [], {}, []
        for e in EXTRA:
            f = self.extra_path(e)
            if self.sh(rank, f"test -f {q(f)}").returncode == 0:
                mounts += ["-v", f"{f}:{e['mount']}/{os.path.basename(f)}:ro"]
                env[names.env(e["env"])] = f"{e['mount']}/{os.path.basename(f)}"
            else:
                if rank == 0 and f"-{e['patch']}" not in off:  # one line a patch (optional "tag": the line's tag)
                    qlog.warn(e.get("tag", "start"), f"{e['what']} {f} not found — patches.{e['patch']} off ({e['off']})")
                if f"-{e['patch']}" not in off:
                    off.append(f"-{e['patch']}")
        return mounts, env, off

    def download_extra(self, e):
        """An EXTRA_FILES entry at extra_path on every node (with the source repo's LICENSE and NOTICE beside it when
        that folder has none), checked by sha256."""
        repo, rev, name, oid = e["repo"], e["rev"], e["file"], e["sha256"]
        f = self.extra_path(e)
        d, tmp = os.path.dirname(f), f".{names.STEM}-dl"

        def good(r):
            return self.sh(r, f"echo $(sha256sum < {q(f)} 2>/dev/null | cut -c1-64)").stdout.strip() == oid
        if not good(0):
            qlog.info("download", f"{e['what']} {repo} @ {rev[:7]} {name} ({e['bytes'] / 2**20:.0f} MiB) → {f}")
            os.makedirs(d, exist_ok=True)
            code = ("import os, shutil\n"
                    "from huggingface_hub import snapshot_download\n"
                    f"snapshot_download({repo!r}, revision={rev!r}, local_dir='/d/{tmp}', "
                    f"allow_patterns=[{name!r}, 'LICENSE', 'NOTICE'])\n"
                    f"os.replace('/d/{tmp}/{name}', '/d/' + {os.path.basename(f)!r})\n"
                    "for x in ('LICENSE', 'NOTICE'):\n"
                    f"    if os.path.exists('/d/{tmp}/' + x) and not os.path.exists('/d/' + x):\n"
                    f"        os.replace('/d/{tmp}/' + x, '/d/' + x)\n"
                    f"shutil.rmtree('/d/{tmp}')\n")
            a = ["docker", "run", "--rm", "--label", LABEL, "--user", self.ids(0), "-e", "HOME=/tmp", "-e", "HF_HOME=/tmp/hf",
                 "-v", f"{d}:/d"] + (["-e", "HF_TOKEN"] if os.environ.get("HF_TOKEN") else []) + \
                [self.tag, "python3", "-c", code]
            r = subprocess.run(a, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode or not good(0):
                qlog.fail("download", f"{e['what']}: " + ("download failed: " + (r.stderr or r.stdout).strip()[-200:]
                                                         if r.returncode else "sha256 differs from " + oid[:12]))
            if not os.path.exists(os.path.join(d, "SOURCE")):
                with open(os.path.join(d, "SOURCE"), "w") as s:
                    s.write(f"{repo} @ {rev} — {name} only ({e['note']})\n")
        for wr in self.wranks:
            if good(wr):
                continue
            n = self.node(wr)
            self.sh(wr, f"mkdir -p {q(d)}")
            side = [os.path.join(d, x) for x in ("LICENSE", "NOTICE", "SOURCE") if os.path.exists(os.path.join(d, x))]
            r = subprocess.run(["rsync", "-a", "-e", "ssh -o BatchMode=yes", f, f"{n}:{d}/"],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if side and not r.returncode:  # the notes beside it only where that folder has none
                subprocess.run(["rsync", "-a", "--ignore-existing", "-e", "ssh -o BatchMode=yes", *side, f"{n}:{d}/"],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if r.returncode or not good(wr):
                qlog.fail("download", f"{e['what']} copy to {n} failed: {(r.stderr or 'sha256 differs').strip()[-200:]}")
        qlog.ok("download", f"{e['what']} on {self.both} nodes · {f} · sha256 {oid[:12]}")

    def state(self, rank, name):
        """'' (none) | running | exited (+ code)"""
        r = self.sh(rank, f"docker inspect -f '{{{{.State.Status}}}} {{{{.State.ExitCode}}}}' {name} 2>/dev/null")
        return r.stdout.strip()

    def screen(self, rank, name, n=None, pat=SCREEN):
        r = self.sh(rank, f"docker logs {name} 2>&1 | grep -aE {q(pat)}" + (f" | tail -{n}" if n else ""))
        return r.stdout.rstrip()

    def keep_logs(self, rank, name, folder):
        """docker logs → <work>/results/<folder>/rank<R>-<time>.log on that node, and the run's own files beside it
        moved to <name>-<time>.log — the head's timing.log (one line per request) and http.log (uvicorn's lines), the
        rank's engine build log build<R>.log; saved logs there older than KEEP_DAYS days are removed. → the path"""
        d, t = f"{self.work[rank]}/results/{folder}", time.strftime('%Y%m%d-%H%M%S')
        f = f"{d}/rank{rank}-{t}.log"
        mv = "".join(f"if [ -f {q(f'{d}/{x}.log')} ]; then mv {q(f'{d}/{x}.log')} {q(f'{d}/{x}-{t}.log')}; fi; "
                     for x in ("timing", "http", f"build{rank}"))
        self.sh(rank, f"mkdir -p {q(d)} && docker logs {name} > {q(f)} 2>&1; {mv}"
                      f"find {q(d)} -maxdepth 1 -type f \\( -name 'rank[0-9]-*.log' -o -name 'timing-*.log' "
                      f"-o -name 'http-*.log' -o -name 'build[0-9]-*.log' \\) -mmin +{KEEP_DAYS * 1440} -delete")
        return f

    def busy(self):
        """Requests waiting or running (from /health), None if it does not answer."""
        sv = self.S["server"]
        h = "127.0.0.1" if sv["host"] in ("0.0.0.0", "") else sv["host"]
        try:
            with urllib.request.urlopen(f"http://{h}:{sv['port']}/health", timeout=2) as r:
                return json.loads(r.read()).get("busy")
        except (OSError, ValueError):
            return None

    def health(self, timeout=2):
        sv = self.S["server"]
        h = "127.0.0.1" if sv["host"] in ("0.0.0.0", "") else sv["host"]
        try:
            with urllib.request.urlopen(f"http://{h}:{sv['port']}/health", timeout=timeout) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code
        except (OSError, ValueError):
            return 0

    # ---- first start: image and tensor table ----------------------------------------------------------------------
    def weights_id(self, rank):
        """index + config checksums, shard count and bytes of the checkpoint on that node ('' if missing). The shards:
        WEIGHT_GLOBS in the checkpoint folder (MODEL: model.WEIGHT_GLOBS, default *.safetensors)."""
        w = q(self.S["paths"]["weights"])
        sh = WEIGHT_GLOBS if WEIGHT_GLOBS == "*.safetensors" else f"$(ls {WEIGHT_GLOBS} 2>/dev/null)"
        r = self.sh(rank, f"cd {w} 2>/dev/null && echo $(md5sum < model.safetensors.index.json | cut -c1-8) "
                          f"$(md5sum < config.json | cut -c1-8) $(ls {WEIGHT_GLOBS} 2>/dev/null | wc -l) "
                          f"$(stat -c %s {sh} 2>/dev/null | awk '{{s+=$1}} END{{print s+0}}')")
        return r.stdout.strip() if r.returncode == 0 else ""

    def rank_part(self, rank):
        """cluster.weights_on "rank": the folder at paths.weights on that node → (problem or '', its rank.json + 'md5').
        rank.json (the model's split tool writes it beside the files: rank, world, source, rules, files {name: [bytes,
        sha256], a subfolder's as <sub>/<name>, e.g. a drafter in draft/) must name this node's rank and world, and every
        file it lists be there at its size, with no other weight file (WEIGHT_GLOBS) beside them (the bytes: sha256sum -c
        SHA256SUMS in the folder)."""
        import fnmatch
        r = self.sh(rank, f"cd {q(self.S['paths']['weights'])} 2>/dev/null && cat rank.json && echo @@@ && "
                          "md5sum < rank.json | cut -c1-8 && find . -type f -printf '%P %s\\n'", timeout=30)
        if r.returncode or "\n@@@\n" not in r.stdout:
            return "no rank part (rank.json)" if self.sh(rank, f"test -d {q(self.S['paths']['weights'])}").returncode == 0 \
                else "missing", {}
        js, rest = r.stdout.split("\n@@@\n", 1)
        try:
            j = json.loads(js)
            files = {k: int(v[0]) for k, v in j["files"].items()}
        except (ValueError, KeyError, TypeError, IndexError):
            return "rank.json unreadable", {}
        lines = rest.splitlines()
        j["md5"] = lines[0].strip() if lines else ""
        have = dict(x.rsplit(" ", 1) for x in lines[1:] if " " in x)
        miss = [f for f, n in files.items() if have.get(f) != str(n)]
        extra = [f for f in have if f not in files and any(fnmatch.fnmatch(f, g) for g in WEIGHT_GLOBS.split())]
        if (j.get("rank"), j.get("world")) != (rank, self.world):
            return f"rank.json is rank {j.get('rank')} of {j.get('world')}, this node is rank {rank} of {self.world}", j
        if miss or extra:
            return (f"{len(miss)} file(s) missing or of another size, e.g. {miss[0]}" if miss else
                    f"{extra[0]} is not in rank.json"), j
        return "", j

    def ckpt(self):
        """The checkpoint on the nodes → (ok, h = the rank whose files count, {rank: weights_id}). cluster.weights_on
        "both": the same files on every node; "head" / "worker": that node has the weight files, every other one the
        same index and config (its small files: the server reads the tokenizer and template on the head); "rank": each
        node its own rank's part (rank_part), all cut from one source by the same rules (ids: rank_part's line)."""
        if self.per_rank:
            parts = {r: self.rank_part(r) for r in self.ranks}

            def key(j):
                return (j.get("source"), j.get("source_sha256sums"), j.get("rules"),
                        (j.get("files", {}).get("config.json") or [0, ""])[1])
            ids = {}
            for r, (bad, j) in parts.items():
                if not bad and key(j) != key(parts[0][1]):
                    bad = f"another split than {self.node(0)}'s (rank.json source / rules / config.json)"
                ids[r] = (f"! {bad}" if bad else
                          f"rank {r}/{self.world} · {len(j['files'])} files · "
                          f"{sum(int(v[0]) for v in j['files'].values()) / 2**30:.1f} GiB · rank.json {j['md5']}")
            self.split_of = f"{parts[0][1].get('source', '?')} · {parts[0][1].get('rules', '?')}"
            return all(not ids[r].startswith("!") for r in self.ranks), 0, ids
        ids = {r: self.weights_id(r) for r in self.ranks}
        h = self.holder or 0
        full = len(ids[h].split()) == 4 and int(ids[h].split()[2]) > 0
        if self.holder is None:
            return full and all(ids[r] == ids[h] for r in self.ranks), h, ids
        return full and all(ids[r].split()[:2] == ids[h].split()[:2] for r in self.ranks), h, ids

    def ckpt_txt(self, ok, h, ids):
        """ckpt()'s result for a line: index · config · shards · size and where, or each node's state."""
        p = self.S["paths"]
        if self.per_rank:
            if not ok:
                return " · ".join(f"{self.node(r)}: {ids[r].lstrip('! ')}" for r in self.ranks) + \
                    f" — needs each node's own rank part at paths.weights (rank.json: that node's rank of world " \
                    f"{self.world}, one source and rules on all; the model's split tool makes them)"
            return (f"{p['weights']} · each node its own rank's part (cluster.weights_on rank) · " +
                    " · ".join(f"{self.node(r)} {ids[r].split(' · ')[2]}" for r in self.ranks) + f" · {self.split_of}")
        if not ok:
            want = (f"the same files at paths.weights on {'both' if self.world == 2 else 'every node'}"
                    if self.holder is None else f"the weight files on {self.node(h)}, the same index and config on "
                                                f"{self.node(1 - h)} (cluster.weights_on {self.S['cluster']['weights_on']})")
            return " · ".join(f"{self.node(r)}: {ids[r] or 'missing'}" for r in self.ranks) + f" — needs {want}"
        i, c, n, b = ids[h].split()
        where = (f"same on {'both' if self.world == 2 else 'all'}" if self.holder is None else
                 f"on {self.node(h)} · {self.node(1 - h)} reads its half from it (cluster.weights_on "
                 f"{self.S['cluster']['weights_on']})")
        return f"{p['weights']} · index {i} · config {c} · {n} shards · {int(b) / 2**30:.0f} GiB · {where}"

    def prepare(self):
        """First start: the image where it is missing (images()), the tensor table when it is missing or the checkpoint
        changed."""
        self.images()
        self.table()

    def images(self):
        """The image every rank runs: the deployed one built / copied where it is missing (build_image); the development
        image (the dev tools build it) never built here — world 2 each node's own, world > 2 the head's on every node
        (the dev tools make it on the head and the pair's worker only: copied hop by hop to a node without it or with
        another build)."""
        if DEV:
            miss = [self.node(r) for r in self.ranks if not self.image_id(r)]
            if miss and (self.world == 2 or self.host in miss):
                qlog.fail("setup", f"development image {self.tag} missing on {', '.join(miss)} (built by the dev "
                                   "tools)")
            if self.world == 2:
                return
        self.build_image()

    def image_id(self, rank):
        """The image's ID on that node ('' if it has none)."""
        r = self.sh(rank, f"docker image inspect -f '{{{{.Id}}}}' {self.tag} 2>/dev/null")
        return r.stdout.strip() if r.returncode == 0 else ""

    def build_image(self, ranks=None):
        """The image: built once on the head where it is missing; each worker then gets the head's image (docker save |
        load over its ssh address) when it has none or another build of the same tag — every rank runs the very same
        image."""
        ranks = self.ranks if ranks is None else ranks
        if not self.image_id(0):
            qlog.info("setup", f"building image {self.tag} on {self.host} (first start: pulls nvcr.io/nvidia/pytorch, "
                               "~25 GB, can take 10–30 min)")
            log = f"{self.work[0]}/results/setup/image-{time.strftime('%Y%m%d-%H%M%S')}.log"
            r = self.sh(0, f"mkdir -p {q(os.path.dirname(log))} && cd {q(self.repo[0])}/docker && docker build "
                           f"--label {LABEL} -t {self.tag} -f Dockerfile . > {q(log)} 2>&1")
            if r.returncode or not self.image_id(0):
                qlog.fail("setup", f"{self.host}: image build failed · {log}")
            qlog.ok("setup", f"image {self.tag} built on {self.host}")
        h = self.image_id(0)
        for wr in (x for x in ranks if x):
            n, w = self.node(wr), self.image_id(wr)
            if w == h:
                continue
            qlog.info("setup", f"image {self.tag} → {n} ({'replacing another build of the same tag' if w else 'not there'}"
                               " · ~25 GB over the link, a few minutes" +
                               (f" · {self.data_path(wr)}" if self.world > 2 else "") + ")")
            t0 = time.time()
            sa, t = self.data_ssh(wr, fast=True)  # (world > 2: over the ring's cables, hop by hop)
            r = subprocess.run(["bash", "-c", f"set -o pipefail; docker save {q(self.tag)} | {shlex.join(sa + [t])} "
                                              "docker load"],
                               capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if r.returncode or self.image_id(wr) != h:
                qlog.fail("setup", f"copy of the image to {n} failed: {(r.stderr or r.stdout).strip()[-200:]}")
            if w:  # the worker's own build, now untagged; kept if a container still uses it
                self.sh(wr, f"docker rmi {w} >/dev/null 2>&1")
            qlog.ok("setup", f"image {self.tag} on {n} = the head's · {time.time() - t0:.0f} s")

    def table_rel(self):
        """The checkpoint's tensor table under <work>/results (one per checkpoint folder: switching between checkpoints
        does not rebuild it)."""
        return f"tables/{os.path.basename(self.S['paths']['weights'].rstrip('/'))}.tsv"

    def table(self):
        """The tensor table for this checkpoint (stdlib only; on the node with the weight files — the head unless
        cluster.weights_on is "worker" — then copied to the other ranks; "rank": each node's own, from its own part);
        made again when the checkpoint or tools/tensor_table.py changed. World > 2: tensor_table.py --world N."""
        ok, h, ids = self.ckpt()
        if not ok:
            qlog.fail("setup", "the checkpoint differs between the nodes: " + self.ckpt_txt(ok, h, ids))
        # the checkpoint and the table's generator: a changed tools/tensor_table.py (e.g. the draft's model.mtp.* rows
        # placed) makes the table again
        with open(os.path.join(REPO, "tools", "tensor_table.py"), "rb") as f:
            gen = hashlib.sha256(f.read()).hexdigest()[:8]
        wa = "" if self.world == 2 else f" --world {self.world}"  # (world 2: the tables as they always were)
        stamp = f"{ids[h]} {self.S['paths']['weights']} table {gen}{wa}"
        tbl = {r: f"{self.work[r]}/results/{self.table_rel()}" for r in self.ranks}
        have = {r: self.sh(r, f"test -s {q(tbl[r])} && cat {q(tbl[r])}.stamp 2>/dev/null").stdout.strip() for r in self.ranks}
        if self.per_rank:  # each node's table from its own part (the files, offsets and expert names differ per rank)
            made = []
            for rk in self.ranks:
                st = f"{ids[rk]} {self.S['paths']['weights']} table {gen}{wa}"
                if have[rk] == st:
                    continue
                py = q(sys.executable) if rk == 0 else "python3"
                r = self.sh(rk, f"mkdir -p {q(os.path.dirname(tbl[rk]))} && {py} {q(self.repo[rk])}/tools/tensor_table.py "
                                f"{q(self.S['paths']['weights'])} {q(tbl[rk])}{wa} && echo {q(st)} > {q(tbl[rk])}.stamp")
                if r.returncode:
                    qlog.fail("setup", f"{self.node(rk)}: tensor table failed: {(r.stdout + r.stderr).strip()[-300:]}")
                made.append(self.node(rk))
            if made:
                qlog.ok("setup", f"tensor table of each node's own part · made on {', '.join(made)}")
            return
        if have[h] != stamp:
            qlog.info("setup", "tensor table for this checkpoint" + (f" (on {self.node(h)}: the weight files are there)"
                                                                    if h else ""))
            if h == 0:
                os.makedirs(os.path.dirname(tbl[0]), exist_ok=True)
                r = subprocess.run([sys.executable, os.path.join(REPO, "tools", "tensor_table.py"),
                                    self.S["paths"]["weights"], tbl[0], *wa.split()], capture_output=True, text=True)
                if not r.returncode:
                    with open(tbl[0] + ".stamp", "w") as f:
                        f.write(stamp + "\n")
            else:  # the worker's copy of this repo (./start.sh synced it), its python3
                r = self.sh(h, f"mkdir -p {q(os.path.dirname(tbl[h]))} && python3 {q(self.repo[h])}/tools/tensor_table.py "
                               f"{q(self.S['paths']['weights'])} {q(tbl[h])}{wa} && echo {q(stamp)} > {q(tbl[h])}.stamp")
            if r.returncode:
                qlog.fail("setup", f"tensor table failed: {(r.stdout + r.stderr).strip()[-300:]}")
        if any(have[r] != stamp for r in self.ranks):
            if h:  # made on the worker: to the head first
                sa, t = self.data_ssh(h)
                os.makedirs(os.path.dirname(tbl[0]), exist_ok=True)
                for f in (tbl[h], tbl[h] + ".stamp"):
                    r = subprocess.run(["rsync", "-a", "-e", shlex.join(sa), f"{t}:{f}", f"{os.path.dirname(tbl[0])}/"],
                                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
                    if r.returncode:
                        qlog.fail("setup", f"copying the tensor table from {self.node(h)} failed: {r.stderr.strip()[-200:]}")
            for wr in (x for x in self.wranks if x != h):
                self.sh(wr, f"mkdir -p {q(os.path.dirname(tbl[wr]))}")
                sa, t = self.data_ssh(wr)
                r = subprocess.run(["rsync", "-a", "-e", shlex.join(sa), tbl[0], tbl[0] + ".stamp",
                                    f"{t}:{os.path.dirname(tbl[wr])}/"], capture_output=True, text=True)
                if r.returncode:
                    qlog.fail("setup", f"copying the tensor table to {self.node(wr)} failed: {r.stderr.strip()[-200:]}")
            qlog.ok("setup", f"tensor table · {self.host} and {', '.join(self.node(r) for r in self.wranks)}")

    def check(self):
        """Everything start needs, one line each; nothing is changed. Exit 1 if anything is missing."""
        bad = []

        def line(ok, what, msg):
            (qlog.ok if ok is True else qlog.warn if ok is None else qlog.error)("check", f"{what} · {msg}")
            if ok is False:
                bad.append(what)
        c, p, sv = self.S["cluster"], self.S["paths"], self.S["server"]
        ws = ", ".join(self.node(r) for r in self.wranks if self.node(r)) or "(cluster.nodes not set)"
        wk = (f"worker {c['worker'] or '(cluster.worker not set)'}" if self.world == 2 and not c["nodes"] else
              f"world {self.world} · workers {ws}")
        line(bool(self.worker), "settings", f"{wk} · weights "
                                            f"{p['weights'] or '(paths.weights not set)'} · work {p['work']}")
        if bad:
            return 1
        worlds = getattr(model, "WORLDS", (2,))
        if self.world not in worlds:  # (the other lines still run: the nodes, the ring)
            line(False, "model", f"world {self.world}: this model's engine runs on {' / '.join(map(str, worlds))} ranks "
                                 "(server/model.py WORLDS)")
        for wr in self.wranks:
            r = self.sh(wr, "python3 -c 'import sys; print(sys.version.split()[0]); sys.exit(sys.version_info < (3, 11))'",
                        timeout=20)
            line(r.returncode == 0, "ssh", f"{self.node(wr)}: " + (f"python {r.stdout.strip()}" if r.returncode == 0 else
                                                                    (r.stderr.strip() or r.stdout.strip())[-160:]))
        if "ssh" in bad:
            return 1
        try:
            self.link()
            ok = True
        except SystemExit:
            ok = False
        if not ok:
            bad.append("link")
        elif self.world == 2:
            pings = []
            for h, w in zip(self.rails[0], self.rails[1]):
                big = min(h["mtu"], w["mtu"]) - 28
                rr = self.sh(0, f"ping -c1 -W1 -M do -s {big} -I {h['dev']} {w['ip']} >/dev/null 2>&1")
                pings.append(rr.returncode == 0)
            line(all(pings), "link", self.link_line() + f" · ping at MTU {'ok' if all(pings) else 'FAILED'}")
        else:  # the ring: every cable's every rail pinged at the MTU from its lower end (rank → next)
            fail = []
            for r in self.ranks:
                for (h, w) in self.ring[r]["next"]:
                    big = min(h["mtu"], w["mtu"]) - 28
                    rr = self.sh(r, f"ping -c1 -W1 -M do -s {big} -I {h['dev']} {w['ip']} >/dev/null 2>&1", timeout=20)
                    if rr.returncode:
                        fail.append(f"{self.node(r)} → {w['ip']}")
            line(not fail, "link", self.link_line() + " · ping at MTU " + ("ok on every rail" if not fail else
                                                                          "FAILED " + ", ".join(fail)))
            for wr in self.wranks:  # big copies (image, checkpoint) take the cables: the ssh hops must work
                sa, t = self.data_ssh(wr)
                try:
                    rr = subprocess.run(sa + [t, "true"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                        timeout=40)
                    ok, why = rr.returncode == 0, (rr.stderr.strip().splitlines() or [""])[-1][-160:]
                except subprocess.TimeoutExpired:
                    ok, why = False, "no answer in 40 s"
                line(ok, f"copy path {self.node(wr)}", f"ssh over the cables {self.host} → {self.data_path(wr)}" +
                     ("" if ok else f" FAILED: {why}"))
        running = {r: self.state(r, SERVE).startswith("running") for r in self.ranks}
        for r in self.ranks:
            n = self.node(r)
            d = self.sh(r, "docker info --format '{{.ServerVersion}}' 2>&1; command -v nvidia-container-cli nvidia-ctk")
            ok = d.returncode == 0 and "nvidia" in d.stdout
            line(ok, f"docker {n}", f"Docker {d.stdout.split()[0]} · NVIDIA container toolkit" if ok else
                 (d.stdout + d.stderr).strip()[-160:] + " (needs Docker for this user and the NVIDIA container toolkit)")
            iid = self.image_id(r)
            if DEV and (r == 0 or self.world == 2):  # (world > 2: a worker gets the head's — images(), below)
                line(bool(iid), f"image {n}", self.tag + (f" · {iid[7:19]} (this node's development image)" if iid
                                                          else " — missing (built by the dev tools)"))
            elif r == 0:
                line(True if iid else None, f"image {n}", self.tag + ("" if iid else " — built here on the first start"))
            else:
                h = self.image_id(0)
                line(True if iid and iid == h else None, f"image {n}", self.tag + (
                    " · the head's" if iid and iid == h else " — another build; the head's replaces it on the next start"
                    if iid else " — copied from the head on the first start"))
            if running[r]:
                line(True, f"GPU {n}", "used by this server (running)")
                continue
            g = self.sh(r, "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1; "
                           "awk '/MemAvailable/{printf \"mem %d\\n\", $2/1048576}' /proc/meminfo")
            apps = [x for x in g.stdout.splitlines() if x.strip() and not x.startswith("mem ")]
            mem = int(([x for x in g.stdout.splitlines() if x.startswith("mem ")] or ["mem 0"])[0].split()[1])
            line(not apps and mem >= NEED_MEM_GIB, f"GPU {n}", f"{'no other GPU processes' if not apps else 'in use: ' + '; '.join(apps)}"
                 f" · MemAvailable {mem} GiB" + (f" (needs ~{NEED_MEM_GIB}: the weights and the KV pool)" if NEED_MEM_GIB else ""))
        if any(running.values()):
            line(None, "server", "running on " + ", ".join(self.node(r) for r in self.ranks if running[r]) +
                 f" · /health {self.health() or 'no answer'}")
            busy = self.busy()
            if busy == 0:  # idle server: its CPU use should stay near zero (a few % of one core at most)
                cpu = {r: self.sh(r, f"docker stats --no-stream --format '{{{{.CPUPerc}}}}' {SERVE}").stdout.strip()
                       for r in self.ranks if running[r]}
                hi = [r for r, v in cpu.items() if float(v.rstrip("%") or 0) > 3.0]
                line(not hi, "idle CPU", " · ".join(f"{self.node(r)} {v}" for r, v in cpu.items()) + " (idle; ≤ 3% each)")
        else:
            # world > 2: every rank listens on nccl_port + 1 (the ring's bootstrap with its neighbours) and, with a second
            # ring (P714 comm2), on nccl_port + 17
            ring = [c["nccl_port"] + 1, c["nccl_port"] + 17] if self.world > 2 else []
            ports = {0: [sv["port"], c["nccl_port"], c["nccl_port"] + 1] + ring[1:],
                     **{r: [c["link_port"]] + ring for r in self.wranks}}
            if self.holder is not None:  # cluster.weights_on: the node with the files serves the other's reads there
                ports[self.holder].append(c["weights_port"])
            for r, ps in ports.items():
                used = self.sh(r, " ".join(f"ss -Htln 'sport = :{x}' | grep -q . && echo {x};" for x in ps)).stdout.split()
                line(not used, f"ports {self.node(r)}", f"{', '.join(map(str, ps))} " +
                     ("free" if not used else f"in use: {', '.join(used)}"))
        ok, h, ids = self.ckpt()
        line(ok, "weights", self.ckpt_txt(ok, h, ids))
        seen = {}  # MODEL: EXTRA_FILES entries with "check" (the line's name) — one line a name; missing is not an error
        for e in EXTRA:
            if e.get("check"):
                seen.setdefault(e["check"], []).append(e)
        for what, es in seen.items():
            miss = [self.node(r) for r in self.ranks
                    if any(self.sh(r, f"test -f {q(self.extra_path(e))}").returncode for e in es)]
            d = os.path.dirname(self.extra_path(es[0]))
            line(None if miss else True, what, f"{d} · " + (f"present on {self.both} nodes" if not miss else
                 f"missing on {', '.join(miss)} → {es[0]['off']} (patches.{es[0]['patch']} off; ./start.sh download "
                 "fetches it)"))
        if bad:
            qlog.error("check", f"not ready: {', '.join(bad)}")
        else:
            qlog.ok("check", "all good — the server is running" if any(running.values()) else "ready to start")
        return 1 if bad else 0

    def link_shared(self, rank, w, dry=False):
        """SHARED files (the same in every variant) into checkpoint folder w on that node: kept when
        w has the file at its size, else hardlinked from a sibling folder (<w>/../*) whose copy has the size and the
        sha256 (read with O_DIRECT). → {name: 'have' | 'link <source>' | '' (not found)}; dry: no
        hashing, no link ('candidate <source>')."""
        out = {}
        parent = os.path.dirname(w.rstrip("/"))
        for name, (size, oid) in SHARED.items():
            act = "echo \"candidate $f\"" if dry else (
                f"s=$(dd if=\"$f\" iflag=direct bs=16M status=none | sha256sum | cut -c1-64); "
                f"[ \"$s\" = {oid} ] && mkdir -p {q(os.path.dirname(w + '/' + name))} && "
                f"ln \"$f\" {q(w + '/' + name)} && echo \"link $f\"")
            r = self.sh(rank, f"if [ \"$(stat -c %s {q(w + '/' + name)} 2>/dev/null)\" = {size} ]; then echo have; else "
                              f"for d in {q(parent)}/*/; do f=\"$d\"{q(name)}; [ \"${{d%/}}\" != {q(w.rstrip('/'))} ] && "
                              f"[ \"$(stat -c %s \"$f\" 2>/dev/null)\" = {size} ] || continue; {act} && break; done; fi")
            out[name] = (r.stdout.strip().splitlines() or [""])[-1]
        return out

    def ckpt_copy(self, src, dst, w, small=False, ex=()):
        """rsync checkpoint folder w from rank src to rank dst (one of them the head; small: without the weight files,
        WEIGHT_GLOBS — for a node that reads them over the link, cluster.weights_on). → '' or the error."""
        ex = [*ex, f"--exclude=/{PARTIAL}"] + ([f"--exclude={g}" for g in WEIGHT_GLOBS.split()] if small else [])
        if src == 0:
            self.sh(dst, f"mkdir -p {q(w)}")
            sa, t = self.data_ssh(dst, fast=self.world > 2)
            a = ["rsync", "-a", *ex, "-e", shlex.join(sa), w + "/", f"{t}:{w}/"]
        else:  # (world 2: the worker's folder to the head)
            os.makedirs(w, exist_ok=True)
            sa, t = self.data_ssh(src)
            a = ["rsync", "-a", *ex, "-e", shlex.join(sa), f"{t}:{w}/", w + "/"]
        r = subprocess.run(a, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        return r.stderr.strip()[-200:] if r.returncode else ""

    def download(self, only=None, variant=None, dry=False):
        """The checkpoint into paths.weights (variant: one of VARIANTS, else paths.weights_repo @ weights_revision), on the
        node with the weight files (the head; the worker with cluster.weights_on "worker"), then copied to the others —
        all of it, or with weights_on "head" / "worker" its small files only (config, tokenizer, template). only: a file
        pattern (e.g. config.json) — fetch just that, to try the whole path (revision lookup, download, copy,
        comparison) without the whole checkpoint. dry: say what would be done; nothing is fetched, linked or copied.
        cluster.weights_on "rank": nothing here (each node's part is cut from the whole checkpoint by the model's split
        tool)."""
        p = self.S["paths"]
        if self.per_rank:
            qlog.fail("download", "cluster.weights_on \"rank\": each node holds only its own rank's part, cut from the whole "
                                  "checkpoint by the model's split tool (README) — download the whole checkpoint with "
                                  "weights_on \"head\" or \"both\" into another folder, then split it")
        w, repo, rev = p["weights"].rstrip("/"), p["weights_repo"], p["weights_revision"]
        hr, small = self.holder or 0, self.holder is not None  # where it is fetched; the others get the small files only
        hn, others = self.node(hr), [r for r in self.ranks if r != (self.holder or 0)]
        if variant:  # (its own repository when it names one)
            rev, repo = VARIANTS[variant][1], (VARIANTS[variant][3:] or (repo,))[0]
        known = next((k for k, v in VARIANTS.items() if rev and v[1].startswith(rev)), None)
        if not repo or not rev:
            qlog.fail("download", "set paths.weights_repo and weights_revision (serve.model.toml: the checkpoint's)")
        what = f"{repo} @ {rev[:7]}" + (f" ({VARIANTS[known][0]}, ~{VARIANTS[known][2]} GiB)" if known else "")
        if not w:
            qlog.fail("download", "set paths.weights in serve.local.toml (where the checkpoint goes, same path on "
                                  f"{self.both} nodes)")
        has = self.sh(hr, f"test -f {q(w)}/config.json && test ! -e {q(w)}/{PARTIAL}").returncode == 0
        src = os.path.join(w, "SOURCE")
        srctxt = self.sh(hr, f"cat {q(src)} 2>/dev/null").stdout
        if has and variant and srctxt and rev[:7] not in srctxt:
            qlog.fail("download", f"{w} holds another checkpoint ({srctxt.strip()[:120]}) — set paths.weights to "
                                  f"a folder for the {variant} weights")
        if dry:
            qlog.info("download", f"dry run · nothing is fetched or changed · {what}" + (
                f" · the weight files on {hn}, the small files on the other node (cluster.weights_on)" if small else ""))
            for r in self.ranks:
                st = self.sh(r, f"if [ -f {q(w)}/{PARTIAL} ]; then echo partial; elif [ -f {q(w)}/config.json ]; then "
                                f"echo checkpoint; elif [ -z \"$(ls -A {q(w)} 2>/dev/null)\" ]; then echo empty; else echo "
                                f"not-empty; fi", timeout=20)
                if st.returncode:
                    qlog.warn("download", f"{self.node(r)}: not reachable ({st.stderr.strip()[-120:]})")
                    continue
                sh = self.link_shared(r, w, dry=True) if known else {}
                qlog.info("download", f"{self.node(r)}: {w} · {st.stdout.strip()}" + "".join(
                    f" · {n}: {v or 'downloaded (no sibling folder has it)'}" for n, v in sh.items()))
                for e in EXTRA:  # MODEL: EXTRA_FILES
                    f = self.extra_path(e)
                    ok = self.sh(r, f"echo $(sha256sum < {q(f)} 2>/dev/null | cut -c1-64)").stdout.strip() == e["sha256"]
                    qlog.info("download", f"{self.node(r)}: {e['what']} {f} · " + ("present" if ok else
                                          f"would fetch from {e['repo']} @ {e['rev'][:7]}"))
            self.download_hook(dry=True)  # MODEL: download_extra(S)
            return
        linked = {}
        if only or not has:
            if self.sh(hr, f"test -n \"$(ls -A {q(w)} 2>/dev/null)\" && test ! -e {q(w)}/{PARTIAL}").returncode == 0:
                qlog.fail("download", f"{w} exists{' on ' + hn if hr else ''}, is not empty and has no config.json — "
                                      "choose an empty folder")
            self.build_image((0, hr) if hr else (0,))
            self.sh(hr, f"mkdir -p {q(w)} && touch {q(w)}/{PARTIAL}")
            if known and not only:
                qlog.info("download", f"{hn}: looking for {', '.join(SHARED)} in {os.path.dirname(w)}/*/")
                linked = {n: v for n, v in self.link_shared(hr, w).items() if v}
                for n, v in linked.items():
                    qlog.ok("download", f"{hn}: {n} · {'already here' if v == 'have' else v + ' (hardlink, same sha256)'}")
            log = f"{self.work[0]}/results/setup/download-{time.strftime('%Y%m%d-%H%M%S')}.log"
            qlog.info("download", f"{what} → {hn + ':' if hr else ''}{w}" + (f" ({only})" if only else " (the rest)" if linked
                                                                           else "") + f" · log {log}")
            t0 = time.time()
            if self.hf_fetch(hr, w, repo, rev, log, allow=[only] if only else None, ignore=[*linked, PARTIAL]):
                qlog.fail("download", f"failed · {log} (run it again to resume)")
            if not only:
                txt = (f"{repo} @ {rev}" + (f" ({VARIANTS[known][0]})" if known else "") +
                       "".join(f"; {n} hardlinked from {v[5:]}" for n, v in linked.items() if v.startswith("link")) + "\n")
                self.sh(hr, f"printf '%s' {q(txt)} > {q(src)} && rm -f {q(w)}/{PARTIAL}")
            qlog.ok("download", f"{hn}: done · {time.time() - t0:.0f} s")
        else:
            qlog.info("download", f"{hn}: {w} already has a checkpoint")
        if only:  # a trial: copy what came, compare checksums, done
            err = "".join(self.ckpt_copy(hr, r, w, small=small) for r in others)
            nw = "".join(f" ! -name {q(g)}" for g in WEIGHT_GLOBS.split()) if small else ""
            sums = {k: self.sh(k, f"cd {q(w)} && find . -type f ! -name {PARTIAL}{nw} | sort | xargs md5sum").stdout.strip()
                    for k in self.ranks}
            if err or not sums[hr] or any(sums[k] != sums[hr] for k in others):
                qlog.fail("download", f"trial copy / comparison failed: {err} · {sums}")
            qlog.ok("download", f"trial ok · {len(sums[hr].splitlines())} file(s) on {self.both} nodes · "
                                f"{' · '.join(x.split()[1] + ' ' + x.split()[0][:8] for x in sums[hr].splitlines())}")
            return
        for wr in others:
            if not small and self.weights_id(wr) == self.weights_id(0):
                continue
            ex, n = [], self.node(wr)
            if known and not small:  # the worker's own sibling folders first: a shared file found there is not sent
                for f, v in self.link_shared(wr, w).items():
                    if v:
                        ex.append(f"--exclude=/{f}")
                        qlog.ok("download", f"{n}: {f} · {'already there' if v == 'have' else v + ' (hardlink)'}")
            if small and DOWNLOAD_EXTRA:  # (download_extra's files stay where the weight files are, as they do)
                ex += [f"--exclude=/{x[3]}" for x in DOWNLOAD_EXTRA(self.S) or ()]
            qlog.info("download", f"copying {'the small files (config, tokenizer, template) ' if small else ''}to {n}:{w}" +
                      (f" ({self.data_path(wr)})" if self.world > 2 else ""))
            err = self.ckpt_copy(hr, wr, w, small=small, ex=ex)
            if err:
                qlog.fail("download", f"copy to {n} failed: {err}")
        ok, h, ids = self.ckpt()
        if not ok:
            qlog.fail("download", "the nodes differ: " + self.ckpt_txt(ok, h, ids))
        qlog.ok("download", (f"checkpoint on {self.both} nodes" if not small else
                             f"checkpoint on {self.node(h)} · its small files on {self.node(1 - h)}") +
                f" · {ids[h].split()[2]} shards · {int(ids[h].split()[3]) / 2**30:.0f} GiB")
        for e in EXTRA:  # MODEL: EXTRA_FILES
            self.download_extra(e)
        self.download_hook()  # MODEL: download_extra(S)

    def hf_fetch(self, hr, d, repo, rev, log, allow=None, ignore=None, moves=()):
        """snapshot_download of repo @ rev (a full commit, or a prefix looked up in its branches) into folder d on rank
        hr — in the image, never on the host (HF_TOKEN from this shell if set; to a worker on stdin, never on a command
        line); moves: (fetched path, name in d) renamed once it is there. Output to log, a progress line every 30 s.
        → the return code."""
        code = ("import os, shutil, sys\n"
                "from huggingface_hub import HfApi, snapshot_download\n"
                f"repo, pre = {repo!r}, {rev!r}\n"
                "api = HfApi()\n"
                "rev = pre if len(pre) == 40 else next((c.commit_id for b in api.list_repo_refs(repo).branches\n"
                "    for c in api.list_repo_commits(repo, revision=b.name) if c.commit_id.startswith(pre)), None)\n"
                "if not rev: sys.exit(f'no commit {pre} in {repo}')\n"
                "print('revision', rev, flush=True)\n"
                f"snapshot_download(repo, revision=rev, local_dir='/m', allow_patterns={allow!r}, "
                f"ignore_patterns={ignore!r})\n"
                "shutil.rmtree('/m/.cache', ignore_errors=True)\n"
                f"for a, b in {list(moves)!r}:\n"
                "    os.replace('/m/' + a, '/m/' + b)\n")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        tok = os.environ.get("HF_TOKEN", "")
        a = ["docker", "run", "--rm", "--label", LABEL, "--user", self.ids(hr), "-e", "HOME=/tmp", "-e", "HF_HOME=/tmp/hf",
             "-v", f"{d}:/m"] + (["-e", "HF_TOKEN"] if tok else []) + [self.tag, "python3", "-c", code]
        if hr:  # on the worker: the same over ssh, the token (if any) on stdin — never on a command line
            a = ["ssh", "-o", "BatchMode=yes", self.workers[hr],
                 ("read -r HF_TOKEN; export HF_TOKEN; " if tok else "") + shlex.join(a)]
        with open(log, "w") as f:
            pr = subprocess.Popen(a, stdout=f, stderr=subprocess.STDOUT,
                                  stdin=subprocess.PIPE if hr and tok else subprocess.DEVNULL)
        if hr and tok:
            pr.stdin.write((tok + "\n").encode())
            pr.stdin.close()
        t0, shown = time.time(), time.time()
        while pr.poll() is None:
            time.sleep(1)
            if time.time() - shown >= 30:  # a progress line every 30 s
                shown = time.time()
                got = (int(self.sh(hr, f"du -sb {q(d)} | cut -f1").stdout.strip() or 0) if hr else
                       sum(os.path.getsize(os.path.join(p, x)) for p, _, fs in os.walk(d) for x in fs)) / 2**30
                qlog.info("download", f"{got:.1f} GiB · {time.time() - t0:.0f} s")
        return pr.returncode

    def download_hook(self, dry=False):
        """The files model.download_extra(S) names (a setting's, e.g. an option's adapter; [] or no hook: nothing, no
        line) into the checkpoint folder where its weight files are — fetched on that node (the head; the worker with
        cluster.weights_on "worker"), copied to the others only with weights_on "both"; a file already there with its
        sha256 (none given: present) is kept. dry: what it would do."""
        fs = list(DOWNLOAD_EXTRA(self.S) or ()) if DOWNLOAD_EXTRA else []
        if not fs:
            return
        w = self.S["paths"]["weights"].rstrip("/")
        hr = self.holder or 0
        ranks = (hr,) if self.holder is not None else self.ranks

        def good(r, dest, oid):
            f = q(os.path.join(w, dest))
            if oid is None:
                return self.sh(r, f"test -s {f}").returncode == 0
            return self.sh(r, f"echo $(sha256sum < {f} 2>/dev/null | cut -c1-64)").stdout.strip() == oid
        if dry:
            for r in ranks:
                for repo, rev, name, dest, oid in fs:
                    qlog.info("download", f"{self.node(r)}: {os.path.join(w, dest)} · " + (
                        "present" if good(r, dest, oid) else f"would fetch {name} from {repo} @ {rev[:7]}"))
            return
        todo = [x for x in fs if not good(hr, x[3], x[4])]
        groups = {}  # (repo, revision, folder) → its files: one fetch each
        for x in todo:
            groups.setdefault((x[0], x[1], os.path.dirname(x[3])), []).append(x)
        if groups:
            self.build_image((0, hr) if hr else (0,))
        for (repo, rev, sub), xs in groups.items():
            d = os.path.join(w, sub) if sub else w
            log = f"{self.work[0]}/results/setup/download-extra-{time.strftime('%Y%m%d-%H%M%S')}.log"
            qlog.info("download", f"{repo} @ {rev[:7]} {', '.join(x[2] for x in xs)} → "
                                  f"{self.node(hr) + ':' if hr else ''}{d} · log {log}")
            self.sh(hr, f"mkdir -p {q(d)}")
            t0 = time.time()
            if self.hf_fetch(hr, d, repo, rev, log, allow=[x[2] for x in xs], ignore=None,
                             moves=[(x[2], os.path.basename(x[3])) for x in xs if x[2] != os.path.basename(x[3])]):
                qlog.fail("download", f"failed · {log} (run it again to resume)")
            bad = [x[3] for x in xs if not good(hr, x[3], x[4])]
            if bad:
                qlog.fail("download", f"{', '.join(bad)}: sha256 differs from the one expected · {log}")
            qlog.ok("download", f"{self.node(hr)}: done · {time.time() - t0:.0f} s")
        for wr in (r for r in ranks if r != hr):  # (weights_on "both": fetched on the head, copied over the link)
            miss = [x[3] for x in fs if not good(wr, x[3], x[4])]
            if not miss:
                continue
            n = self.node(wr)
            sa, t = self.data_ssh(wr, fast=self.world > 2)
            for dest in miss:
                f = os.path.join(w, dest)
                self.sh(wr, f"mkdir -p {q(os.path.dirname(f))}")
                r = subprocess.run(["rsync", "-a", "-e", shlex.join(sa), f, f"{t}:{f}"],
                                   stdin=subprocess.DEVNULL, capture_output=True, text=True)
                if r.returncode:
                    qlog.fail("download", f"copy of {dest} to {n} failed: {r.stderr.strip()[-200:]}")
            bad = [x[3] for x in fs if not good(wr, x[3], x[4])]
            if bad:
                qlog.fail("download", f"{n}: {', '.join(bad)} differs after the copy")
        qlog.ok("download", f"{', '.join(x[3] for x in fs)} in {w} on " +
                (f"{self.both} nodes" if self.holder is None else self.node(hr)) + (" · present" if not todo else "") +
                " · " + ", ".join(f"{os.path.basename(x[3])} sha256 {x[4][:12]}" for x in fs if x[4]))

    # ---- commands ------------------------------------------------------------------------------------------------
    def start(self):
        self.require()
        st = {r: self.state(r, SERVE) for r in self.ranks}
        if any(s.startswith("running") for s in st.values()):
            qlog.fail("start", "already running (" + ", ".join(f"{self.node(r)} {s.split()[0]}" for r, s in st.items()
                                                            if s) + ") — ./start.sh restart, or ./stop.sh")
        for r, s in st.items():
            if s:  # a stopped container from an earlier run: keep its log, remove it
                qlog.info("start", f"{self.node(r)}: earlier run's log kept · {self.keep_logs(r, SERVE, 'serve')}")
                self.sh(r, f"docker rm -f {SERVE} >/dev/null 2>&1")
            self.clear_build_locks(r)
        self.sync()
        self.link()
        self.prepare()
        sv = self.S["server"]
        qlog.info("start", f"link · {self.link_line()}")
        cmd = ["python3", "/work/src/server/main.py", "--model",
               f"/models/{os.path.basename(self.S['paths']['weights'])}", "--table", f"/work/results/{self.table_rel()}"] + \
              [x for o in self.overrides for x in ("--set", o)]
        for wr in self.wranks:
            self.run(wr, SERVE, cmd)
        self.run(0, SERVE, cmd)
        c = self.commit()
        qlog.info("start", f"plus {settings.version()}{' · ' + c if c else ''} · rank 0 {self.host} · "
                           f"{self.workers_txt()} · image {self.tag} · loading (the first start on a machine also "
                           "compiles the engine)")
        t0 = time.time()
        while self.health() != 200:  # any rank gone → all down
            for r in self.ranks:
                s = self.state(r, SERVE)
                if not s.startswith("running"):
                    if s:
                        print(self.screen(r, SERVE, 6, SCREEN + "|Error|error"))
                    self.down(quiet=True)
                    qlog.fail("start", f"{self.node(r)}: rank {r} stopped ({s or 'gone'}) — {self.both} ranks are down; "
                                       f"logs in {self.work[r]}/results/serve/")
            if time.time() - t0 > sv["start_timeout"]:
                self.down(quiet=True)
                qlog.fail("start", f"not ready in {sv['start_timeout']} s (server.start_timeout) — {self.both} ranks are "
                                   "down")
            time.sleep(3)
        print(self.screen(0, SERVE, pat=r"^(.\[36m)?\[(build|engine|comm|rdma|link|serve)\]"))
        qlog.ok("start", f"ready · {time.time() - t0:.0f} s · http://{self.host}:{sv['port']}/v1")

    def down(self, quiet=False):
        """Every rank down: SIGTERM to rank 0 (it drains, then closes the link — the workers then leave by themselves),
        a worker stopped if it is still there after 30 s; logs kept, containers removed, leftovers checked. Safe to
        repeat; a worker that cannot be reached is reported and the others are still stopped."""
        drain = self.S["server"]["drain_seconds"]
        reach = {wr: self.sh(wr, "true", timeout=20).returncode == 0 for wr in self.wranks}
        for wr in self.wranks:
            if not reach[wr]:
                qlog.warn("stop", f"{self.node(wr)} not reachable — stopping " +
                          ("the head only" if self.world == 2 else "the others"))
        ranks = (0,) + tuple(wr for wr in self.wranks if reach[wr])
        st = {r: self.state(r, SERVE) for r in ranks}
        base = {r: self.others(r, SERVE if st[r] else None) for r in ranks}  # (what is not this server's, now)
        if st[0].startswith("running"):
            if not quiet:
                qlog.info("stop", f"stopping · running requests get up to {drain} s (server.drain_seconds)")
            t0 = time.time()
            self.sh(0, f"docker stop -t {drain + 30} {SERVE} >/dev/null")
            if not quiet:
                qlog.info("stop", f"rank 0 down · {time.time() - t0:.0f} s")
        t0 = time.time()
        for wr in ranks[1:]:
            if not st[wr].startswith("running"):
                continue
            while self.state(wr, SERVE).startswith("running") and time.time() - t0 < 30:
                time.sleep(1)
            if self.state(wr, SERVE).startswith("running"):
                qlog.warn("stop", f"rank {wr} still running 30 s after rank 0 — stopping it")
                self.sh(wr, f"docker stop -t 10 {SERVE} >/dev/null")
        kept = []
        for r in ranks:
            if st[r]:
                kept.append(f"{self.node(r)}:{self.keep_logs(r, SERVE, 'serve')}")
                self.sh(r, f"docker rm -f {SERVE} >/dev/null 2>&1")
            self.clear_build_locks(r)
        left, mem = [], []
        for r in ranks:
            x, free = self.leftovers(r, base=base[r])
            left += [f"{self.node(r)} {y}" for y in x]
            mem.append(f"{self.node(r)} {free}")
        if left:
            qlog.warn("stop", "left over: " + "; ".join(left))
        if not quiet:
            qlog.ok("stop", (f"{self.both} ranks down" if len(ranks) == self.world else "head down" if len(ranks) == 1
                             else f"{len(ranks)} of {self.world} ranks down") + " · nothing left over (container, GPU, "
                    f"processes, ports, /dev/shm, RDMA, checkpoint pages) · {' · '.join(mem)} · logs {', '.join(kept)}"
                    if kept and not left else ("nothing was running" if not kept else "down (see above)"))

    LEFT = r"""
import ctypes, ctypes.util, glob, os, sys
libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PG = os.sysconf("SC_PAGE_SIZE")
def resident(f):  # bytes of f in the page cache (mincore over a read-only mapping; nothing is read)
    n = os.path.getsize(f)
    if not n:
        return 0
    fd = os.open(f, os.O_RDONLY)
    try:
        a = libc.mmap(None, n, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if a in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), f)
        v = ctypes.create_string_buffer((n + PG - 1) // PG)
        libc.mincore(a, n, v)
        libc.munmap(a, n)
        return sum(b & 1 for b in v.raw) * PG
    finally:
        os.close(fd)
# the checkpoint folder's weight files at any depth (WEIGHT_GLOBS' subfolders, a drafter folder inside it) and the
# files named after it (EXTRA_FILES: a drafter beside the checkpoint)
files = sorted(set(glob.glob(os.path.join(sys.argv[1], "**", "*.safetensors"), recursive=True) +
                   [f for f in sys.argv[2:] if os.path.isfile(f)]))
before = sum(resident(f) for f in files)
if before:
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
print(before, sum(resident(f) for f in files) if before else 0)
"""

    def clear_build_locks(self, rank):
        """The engine build's lock files (<work>/cache/ext/<module>/lock) with this server's container gone: a rank
        stopped in the middle of its build leaves one, and the next start's build on that node would wait for it
        forever."""
        n = self.sh(rank, f"ls {self.work[rank]}/cache/ext/*/lock 2>/dev/null | wc -l; "
                          f"rm -f {self.work[rank]}/cache/ext/*/lock", timeout=20).stdout.split()
        if n and n[0] != "0":
            qlog.info("build", f"{self.node(rank)}: {n[0]} lock of an interrupted engine build removed")

    # What is on a node now, without what belongs to the container whose full ID is argv[1] (empty: none): GPU
    # processes, this user's server processes (server/main.py), this user's NCCL / CUDA files in /dev/shm (one the
    # container's processes map or hold open is its), RDMA queue pairs of a process (by QP number) — JSON lists.
    OTHERS = r"""
import glob, json, os, subprocess, sys
cid, uid, ours = sys.argv[1], os.getuid(), set()
def pid(p):
    return int(p.split("/")[2])
def text(p, mode="r"):
    try:
        with open(p, mode) as f:
            return f.read()
    except OSError:
        return "" if mode == "r" else b""
def run(a):
    try:
        return subprocess.run(a, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
if cid:
    ours = {pid(p) for p in glob.glob("/proc/[0-9]*/cgroup") if cid in text(p)}
gpu = {int(x) for x in run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).split() if x.isdigit()}
srv, needle = set(), b"server" + b"/main.py"  # (split: this probe's own command line holds its text)
for p in glob.glob("/proc/[0-9]*/cmdline"):
    try:
        if os.stat(p).st_uid == uid and needle in text(p, "rb"):
            srv.add(pid(p))
    except OSError:
        pass
qp = set()
for line in run(["rdma", "resource", "show", "qp"]).splitlines():
    w = line.split()
    n = w[w.index("pid") + 1] if "pid" in w[:-1] else ""
    if n.isdigit() and "lqpn" in w[:-1] and len(w) > 1 and int(n) not in ours:
        qp.add(w[0] + "/" + w[1] + "/" + w[w.index("lqpn") + 1])
held = set()
for p in ours:
    held |= {x.rsplit("/", 1)[1] for x in text(f"/proc/{p}/maps").split() if x.startswith("/dev/shm/")}
    for fd in glob.glob(f"/proc/{p}/fd/*"):
        try:
            t = os.readlink(fd)
        except OSError:
            continue
        if t.startswith("/dev/shm/"):
            held.add(t.rsplit("/", 1)[1])
shm = set()
for f in glob.glob("/dev/shm/nccl*") + glob.glob("/dev/shm/cuda*"):
    try:
        if os.stat(f).st_uid == uid and os.path.basename(f) not in held:
            shm.add(os.path.basename(f))
    except OSError:
        pass
print(json.dumps({"g": sorted(gpu - ours), "p": sorted(srv - ours), "s": sorted(shm), "q": sorted(qp)}))
"""

    def others(self, rank, name=None):
        """OTHERS on that node: what is there now that is not container `name`'s (None: no container of ours — e.g.
        before a pair run starts) → {kind: set}, or None when the probe gave nothing (then leftovers counts it all, as
        before). A leftover is then only what was not there or was this container's: another GPU job, another engine's
        server, its /dev/shm files and queue pairs are not counted (one that starts between the two looks is)."""
        cid = self.sh(rank, f"docker inspect -f '{{{{.Id}}}}' {name} 2>/dev/null").stdout.strip() if name else ""
        try:
            return {k: set(v) for k, v in json.loads(self.sh(rank, f"python3 -c {q(self.OTHERS)} {q(cid)}",
                                                             timeout=60).stdout).items()}
        except ValueError:
            return None

    def leftovers(self, rank, name=SERVE, base=None):
        """What a stopped server (or pair run: its container `name`) could leave on a node: its container, GPU
        processes, server processes, listening ports (HTTP, NCCL bootstrap, RDMA all-reduce, command link), NCCL / CUDA
        files in /dev/shm, user RDMA queue pairs, and the checkpoint's pages in the page cache (the checkpoint folder's
        weight files at any depth and EXTRA_FILES; the engine drops them after loading; any still cached are dropped
        here). base: others() from before the stop / run — GPU processes, server processes, /dev/shm files and queue
        pairs that were there then and not this run's are not counted (None: every one on the node is). → (problems,
        "N GiB free")"""
        sv, cl = self.S["server"], self.S["cluster"]
        ports = [sv["port"], cl["nccl_port"], cl["nccl_port"] + 1, cl["link_port"]]
        if self.world > 2:  # (P714 comm2: the second ring's bootstrap)
            ports.append(cl["nccl_port"] + 17)
        sport = " or ".join(f"sport = :{p}" for p in ports)
        probe = (f"echo c=$(docker ps -aq --filter name=^{name}$ | wc -l); "
                 f"echo l=$(ss -ltnH '( {sport} )' 2>/dev/null | wc -l); "
                 "echo m=$(awk '/MemAvailable/{printf \"%d\", $2/1048576}' /proc/meminfo)")
        out = dict(x.split("=", 1) for x in self.sh(rank, probe, timeout=30).stdout.split() if "=" in x)
        names = {"c": "container", "g": "GPU processes", "p": "server processes", "l": "listening ports",
                 "s": "/dev/shm files", "q": "RDMA queue pairs"}
        now = self.others(rank)
        if now is None:
            out.update(g="?", p="?", s="?", q="?")
        else:
            out.update({k: str(len(v - (base or {}).get(k, set()))) for k, v in now.items()})
        bad = [f"{v} {names[k]}" for k, v in out.items() if k in names and v.strip() not in ("0", "")]
        ex = " ".join(q(self.extra_path(e)) for e in EXTRA)
        pc = self.sh(rank, f"python3 -c {q(self.LEFT)} {q(self.S['paths']['weights'])} {ex}", timeout=120).stdout.split()
        if len(pc) == 2:
            b, a = (int(x) / 2**30 for x in pc)
            if a > 0.05:
                bad.append(f"checkpoint pages {a:.1f} GiB in the page cache")
            elif b > 0.05:
                qlog.info("stop", f"{self.node(rank)}: checkpoint pages {b:.1f} GiB were in the page cache — dropped")
        else:
            bad.append("page cache not measured")
        return bad, f"{out.get('m', '?')} GiB free"

    def status(self):
        for r in self.ranks:
            s = self.sh(r, f"docker ps -a --filter name=^{SERVE}$ --format '{{{{.Status}}}}'").stdout.strip()
            qlog.info("status", f"rank {r} {self.node(r)}: {s or 'no container'}")
        h = self.health()
        (qlog.ok if h == 200 else qlog.warn)("status", f"/health {h or 'no answer'}")

    def logs(self, n):
        print(self.screen(0, SERVE, n))

    def pair(self, name, cmd, timeout, models_parent):
        """(development: tools/tp2.sh's shape for any world — tools/tpn.sh) CMD + --rank R on every rank: ranks
        N−1 … 1 detached, rank 0 last; a rank exiting non-zero or the time limit stops them all; logs →
        <work>/results/runs/tp<N>-NAME-<time>/ on the head."""
        cname = f"{names.STEM}-{name}"
        tag = f"tp{self.world}"
        self.sync()
        self.link()
        self.images()
        logd = f"{self.work[0]}/results/runs/{tag}-{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        self.sh(0, f"mkdir -p {q(logd)}")
        base = {r: self.others(r) for r in self.ranks}  # (what is on the nodes before the run: not its leftovers)
        for r in sorted(self.ranks, reverse=True):
            self.run(r, cname, cmd, models_parent)
        qlog.info(tag, f"{name} · rank 0 {self.host} · {self.workers_txt()} · {self.link_line()}")
        t0 = time.time()
        while True:
            st = {r: self.state(r, cname) for r in self.ranks}
            if not any(x.startswith("running") for x in st.values()):
                break
            bad = [r for r, x in st.items() if not x.startswith("running") and x.split()[-1:] != ["0"]]
            over = time.time() - t0 > timeout
            if bad or over:
                qlog.warn(tag, (f"rank {bad[0]} {st[bad[0]] or 'gone'}" if bad else f"over {timeout} s") +
                          f" — stopping {self.both}")
                for r in self.ranks:
                    self.sh(r, f"docker stop -t 5 {cname} >/dev/null 2>&1")
                break
            time.sleep(2)
        rc = {r: (self.state(r, cname).split() or ["gone"])[-1] for r in self.ranks}
        self.sh(0, f"docker logs {cname} > {q(logd)}/rank0.log 2>&1; docker rm -f {cname} >/dev/null")
        for wr in self.wranks:
            with open(f"{logd}/rank{wr}.log", "w") as f:
                subprocess.run(["ssh", "-o", "BatchMode=yes", self.node(wr), f"docker logs {cname} 2>&1"], stdout=f,
                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self.sh(wr, f"docker rm -f {cname} >/dev/null")
        print(self.sh(0, f"grep -aE {q(SCREEN)} {q(logd)}/rank0.log").stdout.rstrip(), flush=True)
        left = [f"{self.node(r)} {y}" for r in self.ranks for y in self.leftovers(r, cname, base[r])[0]]
        if left:  # (as ./stop.sh checks a server's ranks)
            qlog.warn(tag, "left over: " + "; ".join(left))
        else:
            qlog.ok(tag, f"nothing left over on {self.both} nodes (containers, GPU, processes, ports, /dev/shm, RDMA)")
        if any(rc[r] != "0" for r in self.ranks):
            for wr in self.wranks:
                if rc[wr] != "0" or rc[0] != "0":
                    print(self.sh(0, f"grep -aE {q(SCREEN + '|Error|error')} {q(logd)}/rank{wr}.log | tail -3").stdout.rstrip(),
                          flush=True)
            qlog.fail(tag, "exit codes " + " · ".join(f"rank {r} {rc[r]}" for r in self.ranks) + f" · logs {logd}")
        qlog.ok(tag, f"done · logs {logd}")


def main(argv):
    over, rest = [], []
    i = 0
    while i < len(argv):
        if argv[i] == "--":
            rest += argv[i:]
            break
        if argv[i] == "--set" and i + 1 < len(argv):
            over.append(argv[i + 1])
            i += 2
            continue
        rest.append(argv[i])
        i += 1
    cmd = rest[0] if rest else "start"
    try:
        c = Ctl(over)
    except settings.SettingsError as e:
        qlog.fail("start", str(e))
    if cmd == "start":
        c.start()
    elif cmd == "restart":
        c.down()
        c.start()
    elif cmd == "stop":
        c.down()
    elif cmd == "check":
        return c.check()
    elif cmd == "download":
        if c.per_rank and DOWNLOAD_RANK:  # MODEL: download_rank(ctl, args)
            return DOWNLOAD_RANK(c, rest[1:]) or 0
        variant = [x for x in rest[1:] if x in VARIANTS]
        bad = [x for x in rest[1:] if not x.startswith("--") and x not in VARIANTS and
               not (rest.index(x) > 0 and rest[rest.index(x) - 1] == "--only")]
        if bad:
            qlog.fail("download", f"unknown weights {bad[0]!r}: one of {', '.join(VARIANTS)} (server/control.py VARIANTS)")
        c.download(rest[rest.index("--only") + 1] if "--only" in rest else None, variant[0] if variant else None,
                   "--dry-run" in rest)
    elif cmd == "status":
        c.status()
    elif cmd == "logs":
        c.logs(int(rest[1]) if len(rest) > 1 else 40)
    elif cmd == "pair":
        if "--" not in rest or len(rest) < 2:
            qlog.fail("tp2", "usage: control.py pair NAME [--timeout S] [--models-parent | --no-models] -- CMD...")
        name, opts, run = rest[1], rest[2:rest.index("--")], rest[rest.index("--") + 1:]
        to = int(opts[opts.index("--timeout") + 1]) if "--timeout" in opts else 1800
        c.pair(name, run, to, None if "--no-models" in opts else "--models-parent" in opts)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
