"""The server's own reads of checkpoint files (a model part it loads itself, e.g. a vision tower) on a node without them
(cluster.weights_on "head" / "worker"): the engine's span protocol (engine/src/core/weights.cc) from the node with them,
whose engine serves its tensor table's files while it runs; XX_WEIGHTS_FROM=ip:port (the launcher sets it on the other
node). tensors(path, keys) is safetensors' safe_open(path).get_tensor for each key: this node's file when the variable
is unset, else the same bytes over the link."""
import json
import os
import socket
import struct

import names

MAGIC = 0x31505350  # "PSP1"; request <IIQQ magic, path length, offset, length> + path; answer <IiQ magic, error, length>
ERRORS = {1: "not in a tensor table there (the same checkpoint and table on both?)", 2: "cannot open it there",
          3: "beyond the file there (another checkpoint at that path?)"}


def source():
    """ip:port of the node with the checkpoint's files; '' when this node has them."""
    return os.environ.get(names.env("WEIGHTS_FROM"), "")


class _Link:
    def __init__(self, addr):
        host, port = addr.rsplit(":", 1)
        self.addr, self.s = addr, socket.create_connection((host, int(port)), timeout=600)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def read(self, path, off, n):
        p = path.encode()
        self.s.sendall(struct.pack("<IIQQ", MAGIC, len(p), off, n) + p)
        magic, err, ln = struct.unpack("<IiQ", self._recv(16))
        if magic != MAGIC or err:
            raise OSError(f"{path} @{off}+{n} from {self.addr}: " + ERRORS.get(err, f"bad answer {magic:#x} {err}"))
        return self._recv(ln)

    def _recv(self, n):
        b = bytearray(n)
        v, got = memoryview(b), 0
        while got < n:
            k = self.s.recv_into(v[got:], n - got)
            if not k:
                raise OSError(f"the read from {self.addr} broke off (the other rank stopped?)")
            got += k
        return b


def tensors(path, keys):
    """{key: CPU tensor} of safetensors file `path` (as the engine sees it: both nodes mount the checkpoint at the same
    container path)."""
    import torch
    addr = source()
    if not addr:
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as h:
            return {k: h.get_tensor(k) for k in keys}
    dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "I8": torch.int8,
          "U8": torch.uint8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool,
          "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2}
    if hasattr(torch, "float8_e8m0fnu"):
        dt["F8_E8M0"] = torch.float8_e8m0fnu
    ln = _Link(addr)
    try:
        n = struct.unpack("<Q", ln.read(path, 0, 8))[0]
        hdr = json.loads(bytes(ln.read(path, 8, n)))
        out = {}
        for k in keys:
            e = hdr[k]
            b0, b1 = e["data_offsets"]
            out[k] = (torch.frombuffer(ln.read(path, 8 + n + b0, b1 - b0), dtype=dt[e["dtype"]]).reshape(e["shape"])
                      if b1 > b0 else torch.empty(e["shape"], dtype=dt[e["dtype"]]))
        return out
    finally:
        ln.s.close()
