"""SwarmNet's own link between pipeline stages: plain TCP, identical on Windows and Linux.

Replaces torch.distributed/gloo, whose Windows build (libuv only) and Linux build (tcp only)
can't talk to each other.

Layout for N stages (rank 0 .. N-1), with base = the job's port:
  * chain:   rank r+1 connects to rank r on port base + r. Activations go forward on these links,
             gradients come back on them. Each PC only ever talks to its neighbours.
  * control: every rank > 0 also connects to rank 0 on port base. Small agreements
             (pause?, gradient norm, skip-this-step?) go through rank 0.
So the last stage never accepts connections: it only dials out.

Every message is a frame: 4-byte header length, 8-byte payload length, a JSON header, then
raw bytes. Only tensors of the expected shape and type are accepted, sizes are capped, and a
connection must first say which job and rank it belongs to, so a stray or hostile connection
is dropped instead of being read as data. Nothing here ever runs or saves what it receives.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from typing import Callable

import numpy as np

MAX_HEADER = 64 * 1024
MAX_PAYLOAD = 2 * 1024 ** 3           # 2 GB: far above any activation block we send
CONNECT_MINUTES = 10                  # other stages may still be downloading/loading the model
IO_TIMEOUT_S = 30 * 60                # a slow stage can take a while per micro-batch; never hang forever
_FRAME = struct.Struct("!IQ")

DTYPES = {"float16": np.float16, "float32": np.float32, "int64": np.int64, "int8": np.int8}


class LinkError(RuntimeError):
    pass


# ---------------------------------------------------------------- framing

def _recv_exact(sock: socket.socket, n: int, who: str) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        try:
            k = sock.recv_into(view[got:], min(n - got, 4 * 1024 * 1024))
        except socket.timeout:
            raise LinkError(f"{who} sent nothing for a long time; it has probably stopped") from None
        except OSError as e:
            raise LinkError(f"lost the connection to {who} ({e})") from None
        if k == 0:
            raise LinkError(f"{who} closed the connection (it stopped or crashed; its own log says why)")
        got += k
    return buf


def send_frame(sock: socket.socket, header: dict, payload: bytes | memoryview = b"", who: str = "peer") -> None:
    h = json.dumps(header, separators=(",", ":")).encode()
    try:
        sock.sendall(_FRAME.pack(len(h), len(payload)) + h)
        if len(payload):
            sock.sendall(payload)
    except OSError as e:
        raise LinkError(f"lost the connection to {who} ({e})") from None


def recv_frame(sock: socket.socket, who: str = "peer") -> tuple[dict, bytearray]:
    hl, pl = _FRAME.unpack(_recv_exact(sock, _FRAME.size, who))
    if hl > MAX_HEADER or pl > MAX_PAYLOAD:
        raise LinkError(f"{who} sent an oversized message ({hl} + {pl} bytes); refusing it")
    try:
        header = json.loads(bytes(_recv_exact(sock, hl, who)))
    except ValueError:
        raise LinkError(f"{who} sent something that isn't a SwarmNet message") from None
    if not isinstance(header, dict):
        raise LinkError(f"{who} sent something that isn't a SwarmNet message")
    payload = _recv_exact(sock, pl, who) if pl else bytearray()
    return header, payload


def _tune(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, 8 * 1024 * 1024)
        except OSError:
            pass
    sock.settimeout(IO_TIMEOUT_S)


# ---------------------------------------------------------------- the pipeline link

class Pipe:
    """Connections of one stage to its neighbours and to rank 0."""

    def __init__(self, rank: int, world: int, addrs: list[str], base_port: int, key: str,
                 status: Callable[[str], None] | None = None, connect_minutes: float = CONNECT_MINUTES,
                 pins: list[str] | None = None, tunnel=None, allow: tuple | None = None,
                 owns_tunnel: bool = True):
        """pins[r], when set, is stage r's mesh pin: that stage is reached through `tunnel` (a MeshLink:
        pipe_allow / pipe_open), so it can be on any network. This is the first choice. If a stage also has
        an address (it is on this network) and the tunnel can't reach it, the address is tried as a fallback.
        A stage with only an address is reached by it, as before."""
        if len(addrs) != world:
            raise ValueError(f"need {world} stage addresses, got {len(addrs)}")
        if pins is not None and len(pins) != world:
            raise ValueError(f"need {world} stage pins, got {len(pins)}")
        self.peers = [p or "" for p in (pins or [""] * world)]
        self.tunnel = tunnel
        # allow: (ports, pins) already given to the mesh program for several links at once (it keeps one list per run);
        # owns_tunnel: whether closing this link also closes the tunnel for the run.
        self.allow, self.owns_tunnel = allow, owns_tunnel
        if any(self.peers[r] for r in range(world) if r != rank) and tunnel is None:
            raise ValueError("stages on the mesh need a tunnel")
        self.rank, self.world, self.addrs, self.base, self.key = rank, world, addrs, base_port, key
        self.status = status or (lambda msg: None)
        self.prev: socket.socket | None = None     # link to rank-1 (we dialed it)
        self.next: socket.socket | None = None     # link to rank+1 (it dialed us)
        self.ctrl: socket.socket | None = None     # rank > 0: our control link to rank 0
        self.ctrl_peers: dict[int, socket.socket] = {}   # rank 0: control links from everyone
        self._listener: socket.socket | None = None
        if world > 1:
            self._connect(connect_minutes * 60)

    # -- names for messages
    def _who(self, r: int) -> str:
        return f"stage {r} ({'over the mesh' if self.peers[r] else self.addrs[r]})"

    # -- setup
    def _connect(self, budget_s: float) -> None:
        deadline = time.time() + budget_s
        expect: list[tuple[int, str]] = []
        if self.rank < self.world - 1:
            expect.append((self.rank + 1, "chain"))
        if self.rank == 0:
            expect += [(r, "ctrl") for r in range(1, self.world)]
        accepted: dict[tuple[int, str], socket.socket] = {}
        err: list[BaseException] = []
        acc_thread = None
        if expect:
            port = self.base + self.rank
            ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):        # Windows: don't share the port
                ls.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            others = [self.peers[r] for r in range(self.world) if r != self.rank]
            lan_too = any(self.addrs[r] for r in range(self.world) if r != self.rank)
            mesh_only = all(others) and not lan_too
            if any(others) and self.allow is None:
                # Mesh peers reach this port through the tunnel, which dials loopback; allow only them.
                self.tunnel.pipe_allow([port], [p for p in others if p])
            try:
                ls.bind(("127.0.0.1" if mesh_only else "0.0.0.0", port))
            except OSError as e:
                raise LinkError(f"port {port} on this PC is already in use ({e}); "
                                "an old training process may still be running") from None
            ls.listen(16)
            ls.settimeout(1.0)
            self._listener = ls
            print(f"[swarmnet] stage {self.rank}: listening on port {port}", flush=True)
            acc_thread = threading.Thread(target=self._accept_loop, args=(set(expect), accepted, deadline, err),
                                          daemon=True)
            acc_thread.start()
        if self.rank > 0:
            self.prev = self._dial(self.rank - 1, "chain", deadline)
            self.ctrl = self._dial(0, "ctrl", deadline)
        if acc_thread:
            while acc_thread.is_alive():
                missing = [r for r, _ in set(expect) - set(accepted)]
                if missing:
                    self.status(f"waiting for stage(s) {', '.join(map(str, sorted(set(missing))))} to connect")
                acc_thread.join(3)
            if err:
                raise err[0]
            self.next = accepted.get((self.rank + 1, "chain"))
            self.ctrl_peers = {r: s for (r, kind), s in accepted.items() if kind == "ctrl"}
            self._listener.close()
            self._listener = None
        self.barrier()
        print(f"[swarmnet] stage {self.rank}: all {self.world} stages connected", flush=True)

    def _accept_loop(self, expect: set, accepted: dict, deadline: float, err: list) -> None:
        try:
            while set(accepted) != expect:
                if time.time() > deadline:
                    missing = sorted({r for r, _ in expect - set(accepted)})
                    raise LinkError(
                        f"stage(s) {', '.join(map(str, missing))} never connected to this PC on port "
                        f"{self.base + self.rank} ({', '.join(self.addrs[r] for r in missing)}). Check that "
                        "SwarmNet is running there and that this PC's firewall lets them in "
                        "(Windows: scripts\\allow-firewall.cmd in SwarmNet's folder; Ubuntu: `sudo ufw status`).")
                try:
                    s, peer = self._listener.accept()
                except socket.timeout:
                    continue
                try:
                    s.settimeout(10)
                    h, _ = recv_frame(s, f"{peer[0]}")
                    r, kind = h.get("rank"), h.get("kind")
                    if (h.get("hello") != "swarmnet-pipe" or h.get("key") != self.key
                            or (r, kind) not in expect or (r, kind) in accepted):
                        send_frame(s, {"ok": False, "why": "not part of this training run"})
                        s.close()
                        continue
                    _tune(s)
                    send_frame(s, {"ok": True})
                    accepted[(r, kind)] = s
                except (LinkError, OSError):
                    s.close()
        except BaseException as e:
            err.append(e)

    def _dial(self, r: int, kind: str, deadline: float) -> socket.socket:
        host, port = self.addrs[r], self.base + r
        last = ""
        tunnel_fails = 0                              # a stage on this network is tried directly after a few misses
        while time.time() < deadline:
            try:
                s = None
                if self.peers[r] and not (host and tunnel_fails >= 3):
                    lp = self.tunnel.pipe_open(self.peers[r], port)
                    try:
                        if not lp:
                            raise OSError("the mesh program has no route to that stage yet")
                        s = socket.create_connection(("127.0.0.1", lp), timeout=20)
                    except OSError:
                        tunnel_fails += 1
                        if not host:
                            raise
                        s = None                      # it is also on this network: try it directly below
                if s is None:
                    s = socket.create_connection((host, port), timeout=5)
            except OSError as e:
                last = str(e)
                self.status(f"can't reach {self._who(r)} on port {port} yet ({last[:60]})")
                time.sleep(2)
                continue
            try:
                s.settimeout(15)
                send_frame(s, {"hello": "swarmnet-pipe", "key": self.key, "rank": self.rank, "kind": kind})
                h, _ = recv_frame(s, self._who(r))
                if not h.get("ok"):
                    s.close()
                    raise LinkError(f"{self._who(r)} refused this stage: {h.get('why', '')} "
                                    "(it's probably on a different launch; the coordinator will restart both)")
                _tune(s)
                print(f"[swarmnet] stage {self.rank}: connected to {self._who(r)} port {port} ({kind})", flush=True)
                return s
            except LinkError:
                raise
            except OSError as e:
                s.close()
                last = str(e)
                if self.peers[r]:
                    tunnel_fails += 1             # the forwarder took the call but the far end wasn't there
                time.sleep(2)
        raise LinkError(f"couldn't reach {self._who(r)} on port {port} for {CONNECT_MINUTES} minutes ({last}). "
                        "Is SwarmNet running there, and does its firewall allow incoming connections?")

    # -- tensors along the chain (numpy arrays; torch wrappers live in the trainer)
    def send_array(self, direction: str, arr: np.ndarray, tag: str) -> None:
        sock, r = (self.next, self.rank + 1) if direction == "next" else (self.prev, self.rank - 1)
        arr = np.ascontiguousarray(arr)
        send_frame(sock, {"tag": tag, "dtype": arr.dtype.name, "shape": list(arr.shape)},
                   memoryview(arr).cast("B"), self._who(r))

    def recv_array(self, direction: str, tag: str, shape: tuple, dtype: str) -> np.ndarray:
        sock, r = (self.next, self.rank + 1) if direction == "next" else (self.prev, self.rank - 1)
        h, buf = recv_frame(sock, self._who(r))
        if h.get("tag") != tag or h.get("dtype") != dtype or tuple(h.get("shape", ())) != tuple(shape):
            raise LinkError(f"{self._who(r)} sent {h.get('tag')} {h.get('dtype')}{h.get('shape')} but this "
                            f"stage expected {tag} {dtype}{list(shape)}; the stages are out of step")
        np_dtype = DTYPES[dtype]
        if len(buf) != int(np.prod(shape)) * np.dtype(np_dtype).itemsize:
            raise LinkError(f"{self._who(r)} sent the wrong amount of data for {tag}")
        return np.frombuffer(buf, dtype=np_dtype).reshape(shape)

    # -- small agreements through rank 0
    def all_reduce(self, values: list[float], op: str) -> list[float]:
        vals = [float(v) for v in values]
        if self.world == 1:
            return vals
        if self.rank == 0:
            rows = [vals]
            for r in sorted(self.ctrl_peers):
                h, _ = recv_frame(self.ctrl_peers[r], self._who(r))
                got = h.get("v")
                if h.get("op") != op or not isinstance(got, list) or len(got) != len(vals):
                    raise LinkError(f"{self._who(r)} is out of step (sent {h.get('op')} with {got})")
                rows.append([float(x) for x in got])
            fn = {"max": max, "min": min, "sum": sum}[op]
            out = [fn(col) for col in zip(*rows)]
            for r in sorted(self.ctrl_peers):
                send_frame(self.ctrl_peers[r], {"op": op, "v": out}, who=self._who(r))
            return out
        send_frame(self.ctrl, {"op": op, "v": vals}, who=self._who(0))
        h, _ = recv_frame(self.ctrl, self._who(0))
        if h.get("op") != op or len(h.get("v") or []) != len(vals):
            raise LinkError(f"{self._who(0)} is out of step")
        return [float(x) for x in h["v"]]

    # -- star exchange through rank 0 (used by low-communication training)
    def ctrl_send(self, header: dict, payload: bytes | memoryview = b"") -> None:
        send_frame(self.ctrl, header, payload, self._who(0))

    def ctrl_recv(self) -> tuple[dict, bytearray]:
        return recv_frame(self.ctrl, self._who(0))

    def hub_recv(self, r: int) -> tuple[dict, bytearray]:
        return recv_frame(self.ctrl_peers[r], self._who(r))

    def hub_send(self, r: int, header: dict, payload: bytes | memoryview = b"") -> None:
        send_frame(self.ctrl_peers[r], header, payload, self._who(r))

    def set_timeout(self, seconds: float) -> None:
        """Low-communication rounds are long; let the control links wait that long for each other."""
        for s in [self.ctrl, *self.ctrl_peers.values()]:
            if s is not None:
                s.settimeout(seconds)

    def barrier(self) -> None:
        self.all_reduce([0.0], "max")

    def close(self) -> None:
        for s in [self.prev, self.next, self.ctrl, *self.ctrl_peers.values(), self._listener]:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        if self.tunnel is not None and any(self.peers) and self.owns_tunnel:
            self.tunnel.pipe_close()
