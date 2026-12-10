"""Joining the dashboard over the libp2p mesh, for PCs that can't reach it directly.

A PC on another home network can't open the dashboard's address. Instead its node agent hands the
same heartbeat it would send over HTTP to its own local mesh program (127.0.0.1), which carries it
to the dashboard PC over ``/swarmnet/node/1.0.0``. This file has both ends:

  * ``MeshLink``: the node agent's side (talks to the local mesh program).
  * ``clean_mesh_heartbeat`` / ``filter_mesh_response``: the dashboard's side. Whatever arrives over
    the mesh is treated as untrusted data: it is checked and trimmed before the coordinator uses it,
    and the answer sent back is limited to settings. A PC that joined over the internet is never
    handed a training job, a split-model slice, a mesh command or a code update, and the dashboard
    never reads or runs anything but this JSON.

Nothing here runs code received from the network.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .throttle import NodeSettings

MESH_API = "http://127.0.0.1:8472"
MAX_HEARTBEAT = 128 * 1024          # same cap as the mesh program enforces
MAX_RESPONSE = 64 * 1024
NODE_ID = re.compile(r"^[0-9a-f]{6,32}$")
RESPONSE_KEYS = ("settings", "clear_exit")          # all that a mesh-joined PC is ever told


def mesh_dir(home: Path) -> Path:
    return Path(home) / "mesh"


# ---------------------------------------------------------------- the owner's internet-sharing choice
# One small file per PC, read at run time, so a service installed before the feature existed needs no
# edited flags: ``host`` (this dashboard accepts PCs that join over the internet) and ``link`` (this PC
# shares itself with a dashboard on another network). Both default to OFF.
def internet_path(home: Path) -> Path:
    return Path(home) / "internet.json"


def read_internet(home: Path) -> dict:
    try:
        raw = json.loads(internet_path(home).read_text())
    except (OSError, ValueError):
        raw = {}
    raw = raw if isinstance(raw, dict) else {}
    return {"host": raw.get("host") is True, "link": raw.get("link") is True}


def write_internet(home: Path, host: bool | None = None, link: bool | None = None) -> dict:
    """Change one or both choices (None keeps it) and return the result."""
    cur = read_internet(home)
    if host is not None:
        cur["host"] = bool(host)
    if link is not None:
        cur["link"] = bool(link)
    p = internet_path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur))
    tmp.replace(p)
    return cur


def read_token(home: Path) -> str:
    try:
        return (mesh_dir(home) / "api_token").read_text().strip()
    except OSError:
        return ""


# ---------------------------------------------------------------- the PC that joins (node agent)
class MeshLink:
    """The node agent's way to the dashboard through the local mesh program."""

    def __init__(self, home: Path, api: str = MESH_API, log=print):
        self.home = Path(home)
        self.api = api.rstrip("/")
        self.log = log
        self.path = ""                        # "direct" or "relay": how the last heartbeat travelled
        self.last_error = ""
        self._warned = 0.0

    def _request(self, method: str, path: str, body: bytes | None = None, timeout: float = 15.0):
        token = read_token(self.home)
        if not token:
            raise OSError("the mesh program has not started yet")
        req = urllib.request.Request(self.api + path, data=body, method=method, headers={
            "X-SwarmNet-Token": token, "Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)

    def coordinator_found(self) -> bool:
        try:
            with self._request("GET", "/coordinator", timeout=2) as r:
                info = json.loads(r.read(4096) or b"{}")
        except Exception:
            return False
        self.path = str(info.get("path") or "")
        return bool(info.get("found"))

    def heartbeat(self, hb: dict) -> dict | None:
        """Send one heartbeat; the dashboard's (trimmed) answer, or None if it can't be reached now."""
        body = json.dumps(hb, separators=(",", ":")).encode()
        if len(body) > MAX_HEARTBEAT:                    # drop the bulky part rather than lose the PC
            hb = {k: v for k, v in hb.items() if k != "logs"}
            body = json.dumps(hb, separators=(",", ":")).encode()
        try:
            with self._request("POST", "/node/heartbeat", body) as r:
                self.path = r.headers.get("X-SwarmNet-Path", self.path)
                data = json.loads(r.read(MAX_RESPONSE + 1))
            self.last_error = ""
            return data if isinstance(data, dict) else None
        except urllib.error.HTTPError as e:
            self.last_error = (e.read(300) or b"").decode("utf-8", "replace").strip() or f"HTTP {e.code}"
        except Exception as e:
            self.last_error = str(e)
        if time.time() - self._warned > 60:
            self._warned = time.time()
            self.log(f"coordinator unreachable over the mesh: {self.last_error}")
        return None


# ---------------------------------------------------------------- the dashboard PC (coordinator)
def peer_pin(peer_id: str) -> str:
    """A short fingerprint of the sender's mesh identity. The dashboard keeps this, not the raw ID."""
    return hashlib.sha256(("swarmnet-peer-pin|" + peer_id).encode()).hexdigest()[:16]


def _clip(v, n: int, multiline: bool = False) -> str:
    keep = "\n\t" if multiline else ""
    return "".join(c for c in str(v) if (c >= " " and c != "\x7f") or c in keep)[:n]


def _num(v, default=0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if f == f and abs(f) < 1e12 else default       # no NaN / inf


def _opt_num(v):
    return None if v is None else _num(v)


def clean_mesh_heartbeat(hb) -> dict:
    """Rebuild a heartbeat that arrived over the mesh from known fields only, with checked types.

    Nothing else is kept, so a member can't plant unexpected fields in the dashboard. Raises
    ValueError if it can't be used."""
    if not isinstance(hb, dict):
        raise ValueError("heartbeat must be a JSON object")
    nid = hb.get("node_id")
    if not isinstance(nid, str) or not NODE_ID.match(nid):
        raise ValueError("bad node_id")
    out: dict = {
        "node_id": nid,
        "name": _clip(hb.get("name") or nid, 40) or nid,
        "owner": _clip(hb.get("owner") or "", 40) or "local",
        "version": _clip(hb.get("version", ""), 20), "os": _clip(hb.get("os", ""), 80),
        "code_hash": _clip(hb.get("code_hash", ""), 80), "update_state": "",
        "simulated": bool(hb.get("simulated")), "presence_only": bool(hb.get("presence_only")),
        "graphify": bool(hb.get("graphify")),
        # Addresses of a PC on another network mean nothing here, and are not recorded.
        "ip": "", "ts_ip": "", "via": "mesh",
        "own_mb": _num(hb.get("own_mb")), "other_mb": _num(hb.get("other_mb")),
        "user_idle_s": _num(hb.get("user_idle_s")),
        # Never a job, a split slice or a mesh command on this channel.
        "trainer": {"key": None, "running": False, "status": {}, "last_exit": None},
        "serve_status": {"state": "off"},
        "settings": {},
        "mesh": {"built": True, "joined": True, "swarm": ""},
    }
    g = hb.get("gpu")
    if g is not None:
        if not isinstance(g, dict) or "total_mb" not in g:
            raise ValueError("bad gpu")
        from .gpu_capability import GpuCapability
        cap = GpuCapability.from_dict(g.get("capability") if isinstance(g.get("capability"), dict) else None, g)
        out["gpu"] = {"name": _clip(g.get("name", ""), 80), "total_mb": _num(g["total_mb"]),
                      "used_mb": _num(g.get("used_mb")), "free_mb": _num(g.get("free_mb")),
                      "util_pct": _num(g.get("util_pct")), "temp_c": _opt_num(g.get("temp_c")),
                      "power_w": _opt_num(g.get("power_w")), "vendor": cap.vendor,
                      "backend": cap.backend, "capability": cap.to_dict()}
    else:
        out["gpu"] = None
    from .gpu_capability import CpuCapability
    out["cpu"] = CpuCapability.from_dict(hb.get("cpu") if isinstance(hb.get("cpu"), dict) else None).to_dict()
    p = hb.get("power") if isinstance(hb.get("power"), dict) else {}
    out["power"] = {"on_ac": p.get("on_ac") if isinstance(p.get("on_ac"), bool) else None,
                    "battery_pct": _opt_num(p.get("battery_pct"))}
    sg = hb.get("sleep_guard") if isinstance(hb.get("sleep_guard"), dict) else {}
    out["sleep_guard"] = {"held": bool(sg.get("held")), "lid": bool(sg.get("lid")),
                          "available": bool(sg.get("available", True)), "error": _clip(sg.get("error", ""), 120)}
    t = hb.get("throttle") if isinstance(hb.get("throttle"), dict) else {}
    state = t.get("state") if t.get("state") in ("full", "gentle", "paused") else "paused"
    out["throttle"] = {"state": state, "duty": _num(t.get("duty")), "reason": _clip(t.get("reason", ""), 200),
                       "evict": bool(t.get("evict"))}
    st = hb.get("settings") if isinstance(hb.get("settings"), dict) else {}
    out["settings"] = NodeSettings.from_dict(st).to_dict() if st else {}
    logs = hb.get("logs")
    if isinstance(logs, dict):
        out["logs"] = {"trainer": "", "agent": _clip(logs.get("agent", ""), 20000, True), "ts": _num(logs.get("ts"))}
    return out


def filter_mesh_response(resp: dict) -> dict:
    """What a PC that joined over the mesh may be told: its settings, and whether to clear an old exit."""
    out = {k: resp.get(k) for k in RESPONSE_KEYS if k in resp}
    out["assignment"] = None
    out["hold"] = None
    out["serve"] = None
    out["mesh_action"] = None
    out["update"] = None
    return out
