"""The command link (iface 1, docs/iface.md §1.1 / §3). Every rank must make the same engine calls in the same order
(every step has collectives), and only rank 0 runs the scheduler. Rank 0 sends each call (name, args) over one TCP
connection per other rank (world − 1; world 2 on the CX7 link, world > 2 on the addresses the head reaches the workers
at — cluster.node_addrs or their ssh hosts: the head has no cable to the ranks across a ring) before making it itself;
every other rank replays the stream.
Results are not sent back: every rank computes the same logits and draws the same tokens (sampling keys depend only on
seed and position), so a worker needs nothing from rank 0 but the calls. The link is opened before the engine loads:
the ranks first compare their settings and sources (hello). Any rank gone stops them all.
Frames: 4-byte length + pickle (both ends are this file; a worker binds that one address only)."""
import os
import pickle
import queue
import socket
import struct
import sys
import threading
import time

import qlog



# a RuntimeError of an engine call that ends one request, not the process (every rank throws it at the same call, before
# the call changed anything): "KV pool full · slot N …" (P125) and "request error · slot N: …" (a model's refusal, e.g.
# DeepSeek-V4.1's prompt_lp past its bounded replay) — kvguard.call ends slot N's request on rank 0, the workers go on
REQUEST_ERRORS = ("KV pool full", "request error")

def _frame(obj):
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return struct.pack("<I", len(b)) + b


def _send(s, obj):
    s.sendall(_frame(obj))


def _recv(f):
    h = f.read(4)
    if len(h) < 4:
        return None
    return pickle.loads(f.read(struct.unpack("<I", h)[0]))


def _alive(s):
    """A peer whose machine or cable is gone sends no FIN: keepalive probes (idle 5 s, every 2 s, 3 misses) and a 15 s
    limit on unacknowledged sends end the connection, so the watchers below see it within ~20 s."""
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, v in (("TCP_KEEPIDLE", 5), ("TCP_KEEPINTVL", 2), ("TCP_KEEPCNT", 3), ("TCP_USER_TIMEOUT", 15000)):
        if hasattr(socket, opt):
            s.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), v)


def connect(peer, port, timeout=600, rank=1):
    """Rank 0: connect to one worker rank (retries while it starts)."""
    t0 = time.time()
    while True:
        try:
            s = socket.create_connection((peer, port), timeout=5)
            break
        except OSError:
            if time.time() - t0 > timeout:
                qlog.fail("link", f"rank {rank} at {peer}:{port} not reachable ({timeout} s)")
            time.sleep(0.5)
    _alive(s)
    s.settimeout(None)
    qlog.ok("link", f"connected to rank {rank} {peer}:{port} · {time.time() - t0:.1f} s")
    return s


def connect_all(peers, port, timeout=600):
    """Rank 0: one connection per worker rank (peers[i] = rank i + 1's address), in rank order."""
    return [connect(p, port, timeout, i + 1) for i, p in enumerate(peers)]


def accept(bind, port):
    """A worker: wait for rank 0 on this node's address (XX_PEER_IPS: world 2 its CX7 one)."""
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind((bind, port))
    ls.listen(1)
    s, addr = ls.accept()
    ls.close()
    _alive(s)
    qlog.ok("link", f"rank 0 {addr[0]} connected on {bind}:{port}")
    return s


def hello(s, rank, digest):
    """Every rank: compare digests (settings, patches, sources). A mismatch stops all with the differing parts.
    Rank 0: s = its connections (a list, or one socket); a worker: its connection — returns the link's reader (the
    worker keeps reading calls from it)."""
    if rank == 0:
        for i, x in enumerate(s if isinstance(s, (list, tuple)) else [s]):
            _send(x, ("__hello__", digest))
            r = _recv(x.makefile("rb"))
            if r != ("__ok__",):
                qlog.fail("link", f"rank {i + 1} runs with different {r[1] if r else 'settings (link closed)'} — "
                                  "same repo and serve.local.toml on every node?")
    else:
        f = s.makefile("rb")
        r = _recv(f)
        if not r or r[0] != "__hello__":
            qlog.fail("link", "rank 0 closed the link before hello")
        diff = [k for k in digest if digest[k] != r[1].get(k)]
        _send(s, ("__ok__",) if not diff else ("__diff__", ", ".join(diff)))
        if diff:
            qlog.fail("link", f"rank 0 runs with different {', '.join(diff)} — same repo and serve.local.toml on both?")
        return f


def gone(msg):
    """The other rank is gone: say so and leave at once — this rank may be stuck in a collective with it, and the
    process exit releases the GPU, NCCL and RDMA resources."""
    qlog.error("link", msg)
    sys.stdout.flush()
    os._exit(1)


def watch(s, closing, on_gone):
    """Rank 0: a worker sends nothing after hello, so a read returns only when its link closes. Unless we are closing
    it ourselves, call on_gone() (in that watcher thread). s: the connections (a list, or one socket)."""
    def run(x, r):
        try:
            d = x.recv(1)
        except OSError:
            d = b""
        if not closing.is_set():
            on_gone(f"rank {r} is gone (link closed)" if not d else f"rank {r} sent unexpected data")
    for i, x in enumerate(s if isinstance(s, (list, tuple)) else [s]):
        threading.Thread(target=run, args=(x, i + 1), daemon=True, name=f"link-watch{i + 1}").start()


def reader(f):
    """A worker: a thread reads rank 0's calls into a queue (so a dropped link is seen even while the main thread is
    inside an engine call). Ends with ("__close__", ()) on a clean close; leaves the process if the link drops."""
    calls = queue.Queue()

    def run():
        while True:
            try:
                m = _recv(f)
            except (OSError, EOFError, pickle.UnpicklingError):
                m = None
            if m is None:
                gone("rank 0 is gone (link dropped) — stopping")
            calls.put(m)
            if m[0] == "__close__":
                return
    threading.Thread(target=run, daemon=True, name="link-read").start()
    return calls


class Mirror:
    """Rank 0: eng.<call>(...) through m.<call>(...) — forwarded to every other rank (one pickle, sent on each
    connection in rank order), then run here. s: the connections (a list, or one socket)."""

    def __init__(self, eng, s):
        self.eng, self.s = eng, list(s) if isinstance(s, (list, tuple)) else [s]

    def __getattr__(self, name):
        fn = getattr(self.eng, name)

        def call(*args):
            b = _frame((name, args))
            for x in self.s:
                x.sendall(b)
            return fn(*args)
        return call

    def close(self):
        b = _frame(("__close__", ()))
        for x in self.s:
            x.sendall(b)
            x.close()


def replay(eng, calls):
    """A worker: run rank 0's calls (from reader()) until it closes the link. Returns the number of calls."""
    n = 0
    while True:
        name, args = calls.get()
        if name == "__close__":
            return n
        try:
            getattr(eng, name)(*args)
        except RuntimeError as e:  # a request error (REQUEST_ERRORS above: the shared KV pool full, an engine's own
            # refusal of one request's call): rank 0 got the same at the same call, ends that request and goes on
            if not str(e).startswith(REQUEST_ERRORS):
                raise
        n += 1
