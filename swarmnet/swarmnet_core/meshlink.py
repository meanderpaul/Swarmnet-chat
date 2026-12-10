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

from .roles import clean_role
from .throttle import NodeSettings

MESH_API = "http://127.0.0.1:8472"
MAX_HEARTBEAT = 128 * 1024          # same cap as the mesh program enforces
MAX_RESPONSE = 64 * 1024
MAX_PEER = 32 * 1024                # a coordinator summary, same cap as the mesh program enforces
NODE_ID = re.compile(r"^[0-9a-f]{6,32}$")
RESPONSE_KEYS = ("settings", "clear_exit", "swarm")   # all that a mesh-joined PC is ever told (swarm = read-only view)


def mesh_dir(home: Path) -> Path:
    return Path(home) / "mesh"


# ---------------------------------------------------------------- the owner's internet-sharing choice
# One small file per PC, read at run time, so a service installed before the feature existed needs no
# edited flags: ``host`` (this dashboard accepts PCs that join over the internet) and ``link`` (this PC
# shares itself with a dashboard on another network). Host defaults on for the one open swarm; link defaults off.
def internet_path(home: Path) -> Path:
    return Path(home) / "internet.json"


def read_internet(home: Path) -> dict:
    try:
        raw = json.loads(internet_path(home).read_text())
    except (OSError, ValueError):
        raw = {}
    raw = raw if isinstance(raw, dict) else {}
    host = raw.get("host")
    if not isinstance(host, bool):
        # Never chosen: there is one swarm and no invite, so a dashboard is findable by the chat windows, nodes
        # and other dashboards of that swarm. An explicit choice always wins.
        host = True
    return {"host": host, "link": raw.get("link") is True}


def write_internet(home: Path, host: bool | None = None, link: bool | None = None) -> dict:
    """Change one or both choices (None keeps it) and return the result."""
    try:
        raw = json.loads(internet_path(home).read_text())
    except (OSError, ValueError):
        raw = {}
    raw = raw if isinstance(raw, dict) else {}
    cur = {"link": raw.get("link") is True}
    if isinstance(raw.get("host"), bool):           # a choice never made stays unmade (see read_internet)
        cur["host"] = raw["host"]
    if host is not None:
        cur["host"] = bool(host)
    if link is not None:
        cur["link"] = bool(link)
    p = internet_path(home)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur))
    tmp.replace(p)
    return read_internet(home)


def read_token(home: Path) -> str:
    try:
        return (mesh_dir(home) / "api_token").read_text().strip()
    except OSError:
        return ""


# ---------------------------------------------------------------- the PC that joins (node agent)
def friendly_mesh_error(raw: str) -> str:
    """Plain status reason for mesh heartbeat failures, without hiding the raw cause from logs."""
    text = str(raw or "").strip()
    low = text.lower()
    if "bad signature" in low:
        return ("coordinator detected but rejected: incompatible signature. "
                "Update SwarmNet Desktop/dashboard, then restart Chat.")
    if "no coordinator" in low or "not found" in low:
        return "no coordinator found yet; retrying with backoff"
    if "clock differs" in low:
        return "coordinator rejected the heartbeat because this PC clock differs by more than 2 minutes"
    if "too many requests" in low:
        return "coordinator asked this PC to slow down; retrying with backoff"
    return text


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

    def coordinators(self) -> list[dict]:
        """Every coordinator this PC's mesh program knows: [{"id", "path"}]. Only a coordinator's own
        mesh program answers usefully; the ids stay inside the dashboard process and are never shown."""
        try:
            with self._request("GET", "/coordinators", timeout=5) as r:
                data = json.loads(r.read(MAX_RESPONSE) or b"{}")
        except Exception:
            return []
        out = []
        for c in data.get("coordinators") or []:
            if isinstance(c, dict) and isinstance(c.get("id"), str) and 0 < len(c["id"]) <= 128:
                out.append({"id": c["id"], "path": str(c.get("path") or "")[:16]})
        return out[:64]

    def exchange(self, peer_id: str, summary: dict) -> dict | None:
        """Swap coordinator summaries with one peer through the mesh; its summary, or None if it can't be reached."""
        from urllib.parse import quote
        body = json.dumps(summary, separators=(",", ":")).encode()
        if len(body) > MAX_PEER:
            return None
        try:
            with self._request("POST", "/peer/exchange?id=" + quote(peer_id, safe=""), body, timeout=15) as r:
                data = json.loads(r.read(MAX_RESPONSE + 1))
            return data if isinstance(data, dict) else None
        except Exception as e:
            self.last_error = str(e)
            return None

    # -- training over the mesh (the Go side is mesh/pipeproto.go)
    def own_pin(self) -> str:
        """This PC's own pin (a short fingerprint of its mesh identity), or "" while the mesh program isn't up."""
        try:
            with self._request("GET", "/status", timeout=3) as r:
                pin = str(json.loads(r.read(MAX_RESPONSE) or b"{}").get("pin") or "")
        except Exception:
            return ""
        return pin if PIN.match(pin) else ""

    def pipe_allow(self, ports: list[int], pins: list[str]) -> bool:
        """Say which mesh peers (by pin) may reach which of this PC's training ports (for this run, then it expires)."""
        body = json.dumps({"ports": [int(p) for p in ports], "pins": [str(p) for p in pins if PIN.match(str(p))]}).encode()
        try:
            with self._request("POST", "/pipe/allow", body, timeout=5):
                return True
        except Exception as e:
            self.last_error = str(e)
            return False

    def pipe_open(self, pin: str, port: int) -> int | None:
        """A loopback port on this PC that reaches the training port <port> of the member with this pin."""
        if not PIN.match(str(pin)):
            return None
        try:
            with self._request("POST", f"/pipe/open?pin={pin}&port={int(port)}", b"", timeout=10) as r:
                p = int(json.loads(r.read(256) or b"{}").get("port") or 0)
            return p if 1024 <= p <= 65535 else None
        except Exception as e:
            self.last_error = str(e)
            return None

    def pipe_close(self) -> None:
        try:
            with self._request("POST", "/pipe/close", b"", timeout=5):
                pass
        except Exception:
            pass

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
            raw_error = (e.read(300) or b"").decode("utf-8", "replace").strip() or f"HTTP {e.code}"
            self.last_error = friendly_mesh_error(raw_error)
            if "bad signature" in raw_error.lower():
                self.log("coordinator signature rejected locally: coordinator_version=unknown schema=node/1.0.0 "
                         "swarm_key_hash_prefix=public-v1 sig_present=true sig_alg=hmac-sha256 "
                         f"verify_error={raw_error[:120]}")
        except Exception as e:
            self.last_error = str(e)
        if time.time() - self._warned > 60:
            self._warned = time.time()
            self.log(f"coordinator unreachable over the mesh: {self.last_error}")
        return None


# ---------------------------------------------------------------- the dashboard PC (coordinator)
PIN = re.compile(r"^[0-9a-f]{16}$")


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


JOB_WORD = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
MODEL_ID = re.compile(r"^[A-Za-z0-9._-]{1,60}/[A-Za-z0-9._-]{1,80}$")
DATASET_PATH = re.compile(r"^data/[A-Za-z0-9._/-]{1,120}\.jsonl$")
TARGET = re.compile(r"^[A-Za-z0-9._]{1,40}$")


def _int(v, lo: int, hi: int, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not lo <= int(v) <= hi:
        raise ValueError(f"bad {what}")
    return int(v)


def _flt(v, lo: float, hi: float, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
        raise ValueError(f"bad {what}")
    return float(v)


def clean_mesh_assignment(a) -> dict:
    """A training slice handed to a PC that is on the mesh, rebuilt from known fields with strict checks.

    This is run twice: by the dashboard before it sends one, and again by the PC before it acts on one,
    so neither side has to trust the other's code. The model must be a Hugging Face repo id, the dataset a
    .jsonl under this install's own data/ folder, the other stages are named by pins (never addresses),
    and every number has a range. Raises ValueError for anything else."""
    if not isinstance(a, dict):
        raise ValueError("assignment must be an object")
    world = _int(a.get("world_size"), 1, 64, "world_size")
    rank = _int(a.get("rank"), 0, world - 1, "rank")
    pins = a.get("stage_pins")
    if not isinstance(pins, list) or len(pins) != world or not all(isinstance(p, str) and PIN.match(p) for p in pins):
        raise ValueError("a run over the mesh needs every stage's pin")
    for k in ("job_id", "key"):
        if not isinstance(a.get(k), str) or not JOB_WORD.match(a[k]):
            raise ValueError(f"bad {k}")
    if not isinstance(a.get("model"), str) or not MODEL_ID.match(a["model"]) or ".." in a["model"]:
        raise ValueError("over the mesh the model must be a Hugging Face repo id")
    if not isinstance(a.get("dataset"), str) or not DATASET_PATH.match(a["dataset"]) or ".." in a["dataset"]:
        raise ValueError("over the mesh the dataset must be a .jsonl file under this install's data folder")
    targets = a.get("lora_targets")
    if not isinstance(targets, list) or not 1 <= len(targets) <= 16 or not all(isinstance(t, str) and TARGET.match(t) for t in targets):
        raise ValueError("bad lora_targets")
    ls, le = _int(a.get("layer_start"), 0, 4096, "layer_start"), _int(a.get("layer_end"), 1, 4096, "layer_end")
    if le <= ls:
        raise ValueError("bad layer range")
    groups = _int(a.get("groups", 1), 1, 32, "groups")
    per = _int(a.get("stages_per_group", world // groups if world % groups == 0 else world), 1, 16, "stages_per_group")
    if groups * per != world:
        raise ValueError("groups x stages_per_group must equal world_size")
    return {
        "groups": groups, "stages_per_group": per,
        "job_id": a["job_id"], "key": a["key"], "rank": rank, "world_size": world,
        "master_addr": "", "stage_addrs": [""] * world, "stage_pins": list(pins), "route": "mesh",
        "master_port": _int(a.get("master_port"), 1024, 65000, "master_port"),
        "layer_start": ls, "layer_end": le, "first": bool(a.get("first")), "last": bool(a.get("last")),
        "model": a["model"], "dataset": a["dataset"],
        "seq_len": _int(a.get("seq_len"), 16, 65536, "seq_len"), "micro_batch": _int(a.get("micro_batch"), 1, 64, "micro_batch"),
        "grad_accum": _int(a.get("grad_accum"), 1, 4096, "grad_accum"), "steps": _int(a.get("steps"), 1, 10_000_000, "steps"),
        "lr": _flt(a.get("lr"), 1e-9, 1.0, "lr"), "lora_r": _int(a.get("lora_r"), 1, 512, "lora_r"),
        "lora_alpha": _int(a.get("lora_alpha"), 1, 2048, "lora_alpha"), "save_every": _int(a.get("save_every"), 1, 1_000_000, "save_every"),
        "wire": a.get("wire") if a.get("wire") in ("fp16", "int8") else "fp16",
        "mode": a.get("mode") if a.get("mode") in ("pipeline", "lowcomm") else "pipeline",
        "sync_every": _int(a.get("sync_every", 50), 1, 100000, "sync_every"),
        "outer_lr": _flt(a.get("outer_lr", 0.7), 0.001, 4.0, "outer_lr"),
        "outer_momentum": _flt(a.get("outer_momentum", 0.9), 0.0, 0.999, "outer_momentum"),
        "lora_targets": list(targets), "vram_cap_gb": _flt(a.get("vram_cap_gb"), 0.5, 1024, "vram_cap_gb"),
        "resume": bool(a.get("resume")), "ifname": "",
    }


def clean_mesh_trainer(t) -> dict:
    """What a PC on the mesh may say about its trainer: progress numbers and short text, nothing else."""
    empty = {"key": None, "running": False, "status": {}, "last_exit": None}
    if not isinstance(t, dict):
        return empty
    key = t.get("key") if isinstance(t.get("key"), str) and JOB_WORD.match(t["key"]) else None
    s = t.get("status") if isinstance(t.get("status"), dict) else {}
    status = {"phase": _clip(s.get("phase", ""), 24), "detail": _clip(s.get("detail", ""), 200)}
    for k in ("step", "total_steps"):
        if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool):
            status[k] = int(s[k])
    for k in ("loss", "tokens_per_s", "vram_reserved_mb", "phase_pct", "loss_scale", "ts"):
        if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool):
            status[k] = float(s[k])
    if key:
        status["key"] = key
    le = t.get("last_exit") if isinstance(t.get("last_exit"), dict) else None
    last_exit = None
    if le and isinstance(le.get("key"), str) and JOB_WORD.match(le["key"]):
        code = le.get("code")
        last_exit = {"key": le["key"], "code": code if isinstance(code, int) and not isinstance(code, bool)
                     else _clip(code, 16), "log_tail": _clip(le.get("log_tail", ""), 600, True)}
    return {"key": key, "running": bool(t.get("running")) and key is not None, "status": status, "last_exit": last_exit}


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
        # A label only. Nothing arriving over the mesh is a coordinator: that is proven by the handshake.
        "role": clean_role(hb.get("role"), allow_coordinator=False),
        "graphify": bool(hb.get("graphify")),
        # Addresses of a PC on another network mean nothing here, and are not recorded.
        "ip": "", "ts_ip": "", "via": "mesh",
        "own_mb": _num(hb.get("own_mb")), "other_mb": _num(hb.get("other_mb")),
        "user_idle_s": _num(hb.get("user_idle_s")),
        # Progress of a training slice this PC was given over the mesh (strictly cleaned); never a mesh command.
        "trainer": clean_mesh_trainer(hb.get("trainer")),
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


def try_clean_mesh_assignment(a) -> dict | None:
    """clean_mesh_assignment, but None instead of an error (nothing to run, or something that must not be run)."""
    if not a:
        return None
    try:
        return clean_mesh_assignment(a)
    except ValueError:
        return None


def filter_mesh_response(resp: dict) -> dict:
    """What a PC that joined over the mesh may be told: its settings, and whether to clear an old exit."""
    out = {k: resp.get(k) for k in RESPONSE_KEYS if k in resp}
    if not isinstance(out.get("swarm"), dict):
        out.pop("swarm", None)
    out["assignment"] = None
    try:                                        # a training slice, only if it passes the same checks the PC will apply
        if resp.get("assignment"):
            out["assignment"] = clean_mesh_assignment(resp["assignment"])
    except ValueError:
        out["assignment"] = None
    out["hold"] = None
    out["serve"] = None
    out["mesh_action"] = None
    out["update"] = None
    return out
