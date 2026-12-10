"""Node agent: runs on every PC. Later this is the miner.

Every couple of seconds it reads the GPU, decides how hard it may work (throttle.py),
tells its trainer process through a small JSON file, and sends a heartbeat to the
coordinator. The coordinator answers with this node's settings and its work
assignment; the agent starts, stops or restarts the trainer to match.
"""

from __future__ import annotations

import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from pathlib import Path

from . import __version__, updates
from .gpu import make_monitor, NoGpuMonitor, SimulatedMonitor
from .gpu_capability import detect_cpu_capability
from .idle import user_idle_seconds
from . import meshlink
from .meshlink import MESH_API, MeshLink
from .roles import own_role
from .power import SleepGuard, read_power
from .serving import Serving
from .test_isolation import require_ci_isolation
from .throttle import NodeSettings, Throttle, PAUSED

HEARTBEAT_S = 2.0
AGENT_LOG_LINES = 150
TRAINER_LOG_BYTES = 12000


def state_dir(name: str) -> Path:
    base = Path(os.environ.get("SWARMNET_HOME", Path.home() / ".swarmnet"))
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json_atomic(path: Path, data: dict) -> None:
    from .fsutil import atomic_write_text
    atomic_write_text(path, json.dumps(data))


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def lan_ip_towards(url: str) -> str:
    host = urllib.parse.urlparse(url).hostname or "8.8.8.8"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((host, 9))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def interface_for_ip(ip: str) -> str:
    """Name of the network adapter that holds `ip` (e.g. 'wlp2s0' on Ubuntu, 'Wi-Fi' on Windows).

    Shown in the agent log so it's clear which network the training link uses.
    """
    try:
        import psutil
        for name, addrs in psutil.net_if_addrs().items():
            if any(getattr(a, "address", None) == ip for a in addrs):
                return name
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            out = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True, timeout=5).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) > 3 and parts[3].split("/")[0] == ip:
                    return parts[1]
        except Exception:
            pass
    return ""


def running_process_names() -> list[str]:
    try:
        import psutil
        return [p.info["name"] or "" for p in psutil.process_iter(["name"])]
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        names = []
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    names.append((d / "comm").read_text().strip())
                except OSError:
                    pass
        return names
    return []


CODE_DIR = Path(__file__).resolve().parent


def code_stamp() -> float:
    """Newest modification time of SwarmNet's own code, to notice updates."""
    t = 0.0
    for f in list(CODE_DIR.glob("*.py")) + list((CODE_DIR / "trainer").glob("*.py")):
        try:
            t = max(t, f.stat().st_mtime)
        except OSError:
            pass
    return t


def _raise_interrupt(*_):
    raise KeyboardInterrupt


class Node:
    def __init__(self, coordinator: str, name: str, gpu_index: int = 0,
                 simulate: bool = False, sim_vram_gb: float = 8.0, mesh_link: bool = False):
        require_ci_isolation(launch="SwarmNet node agent")
        # coordinator: the dashboard's address, or "mesh" to reach it only through the libp2p mesh
        # (a PC on another network). mesh_link: also fall back to the mesh when the address stops
        # answering. Both are the owner's choice, made at setup: this PC then shares over the internet.
        self.mesh_only = coordinator.strip().lower() == "mesh"
        self.coordinator = "" if self.mesh_only else coordinator.rstrip("/")
        self.name = name
        self.simulate = simulate
        self.dir = state_dir(name)
        ident = read_json(self.dir / "identity.json")
        if not ident.get("node_id"):
            ident = {"node_id": uuid.uuid4().hex[:10]}
            write_json_atomic(self.dir / "identity.json", ident)
        self.node_id = ident["node_id"]
        # Who owns this PC. Everyone's own PCs share one owner name; in a public swarm this
        # becomes the owner's account/key, so each miner sees only their own machines.
        self.owner = os.environ.get("SWARMNET_OWNER") or ident.get("owner") or "local"
        self.monitor = make_monitor(gpu_index, simulate, sim_vram_gb * 1024, allow_missing=True)
        saved = read_json(self.dir / "settings.json")
        if "vram_cap_gb" not in saved:
            # First run: default to the card's size minus 1.5 GB for the desktop and games.
            r = self.monitor.read()
            if r:
                saved["vram_cap_gb"] = round(max(1.0, r.total_mb / 1024 - 1.5) * 4) / 4
        self.settings = NodeSettings.from_dict(saved)
        write_json_atomic(self.dir / "settings.json", self.settings.to_dict())
        self.throttle = Throttle()
        self.proc: subprocess.Popen | None = None
        self.proc_key: str | None = None
        self.baseline_used_mb: float | None = None   # GPU memory in use just before our trainer started
        self.last_exit: dict | None = None
        self.evicted_key: str | None = None
        self.paths = {k: self.dir / f"{k}.json" for k in ("throttle", "status", "assignment")}
        self.log_path = self.dir / "trainer.log"
        self._names_cache: tuple[float, list[str]] = (0.0, [])
        self.ip = lan_ip_towards(self.coordinator)
        self.ts_ip, self._ts_checked = "", 0.0
        self.agent_log: deque[str] = deque(maxlen=AGENT_LOG_LINES)
        self._log_sig: tuple = ()
        self.guard = SleepGuard()
        self.has_assignment = False
        self.code_hash = updates.code_hash()
        self.offered: set[str] = set()
        self.update_failed: dict[str, float] = {}
        self.update_state = ""
        self.restart_requested = False
        home = Path(os.environ.get("SWARMNET_HOME", Path.home() / ".swarmnet"))
        self.serving = Serving(home, self.dir, name, self.log)
        self.serve_block = ""
        self.other_mb = 0.0                      # VRAM other apps hold (see tick)
        self.home, self.mesh_link_flag = home, bool(mesh_link)
        self.link = None
        self._refresh_link()
        self.transport = "mesh" if self.mesh_only else "lan"
        self.presence_only = os.environ.get("SWARMNET_PRESENCE_ONLY") == "1" or isinstance(self.monitor, NoGpuMonitor)
        if isinstance(self.monitor, NoGpuMonitor):
            self.log("no supported GPU found: staying online as a chat-only presence node")
        self.last_heartbeat_ok = 0.0
        self.last_heartbeat_error = ""
        self.lan_fail = 0                        # heartbeats in a row the dashboard's address didn't answer
        self.lan_probe_at = 0.0
        self.heartbeat_failures = 0
        self.next_heartbeat_at = 0.0

    # ---------- trainer process ----------
    def _start_trainer(self, assignment: dict) -> None:
        self._stop_trainer("restart")
        write_json_atomic(self.paths["assignment"], assignment)
        try:
            self.paths["status"].unlink()
        except OSError:
            pass
        module = ("swarmnet_core.trainer.sim_trainer" if self.simulate
                  else "swarmnet_core.trainer.lowcomm_trainer" if assignment.get("mode") == "lowcomm"
                  else "swarmnet_core.trainer.stage_trainer")
        cmd = ([sys.executable, "--run-module", module] if getattr(sys, "frozen", False)
               else [sys.executable, "-u", "-m", module]) + [
               "--assignment", str(self.paths["assignment"]),
               "--status-file", str(self.paths["status"]),
               "--throttle-file", str(self.paths["throttle"]),
               "--work-dir", str(self.dir / "work")]
        env = dict(os.environ)
        env["SWARMNET_HOME"] = str(self.home)
        env["SWARMNET_MESH_API"] = os.environ.get("SWARMNET_MESH_API") or MESH_API
        if self.coordinator:
            self.ip = lan_ip_towards(self.coordinator)    # Wi-Fi may have handed out a new address
        ifname = assignment.get("ifname") or interface_for_ip(self.ip)
        self.log(f"training traffic on network adapter {ifname or '(auto)'} ({self.ip})")
        log = open(self.log_path, "ab")
        log.write(f"\n==== {time.ctime()} start {assignment.get('job_id')} rank {assignment.get('rank')} ====\n".encode())
        log.flush()
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        root = Path(os.environ.get("SWARMNET_CHAT_APP_DIR") or Path(__file__).resolve().parent.parent)
        try:
            r = self.monitor.read()
            self.baseline_used_mb = r.used_mb if r else None
        except Exception:
            self.baseline_used_mb = None
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(root), env=env, **kwargs)
        self.proc_key = assignment["key"]
        self.last_exit = None
        self.log(f"started trainer for {assignment.get('job_id')} (rank {assignment.get('rank')}, pid {self.proc.pid})")

    def _stop_trainer(self, why: str) -> None:
        if not self.proc:
            return
        if self.proc.poll() is None:
            self.log(f"stopping trainer ({why})")
            try:
                if sys.platform == "win32":
                    self.proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                # A stage blocked waiting on the network can't handle the signal quickly;
                # don't hold up heartbeats for it.
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        self.proc = None
        self.proc_key = None

    def _check_trainer_exit(self) -> None:
        if self.proc and self.proc.poll() is not None:
            code = self.proc.returncode
            tail = ""
            try:
                tail = self.log_path.read_text(errors="replace")[-3000:]
            except OSError:
                pass
            self.last_exit = {"key": self.proc_key, "code": code, "log_tail": tail}
            self.log(f"trainer exited with code {code}")
            self.proc = None
            self.proc_key = None

    # ---------- main loop ----------
    def _running_names(self) -> list[str]:
        t, names = self._names_cache
        if time.time() - t > 5:
            names = running_process_names()
            self._names_cache = (time.time(), names)
        return names

    def _cpu_capability(self) -> dict:
        cap = detect_cpu_capability()
        if self.settings.cpu_max_threads:
            cap.max_threads = min(cap.max_threads, self.settings.cpu_max_threads)
        if self.settings.ram_cap_gb:
            cap.ram_cap_mb = min(cap.ram_cap_mb, self.settings.ram_cap_gb * 1024)
        return cap.to_dict()

    def tick(self) -> None:
        self._check_trainer_exit()
        status = read_json(self.paths["status"]) if self.proc else {}
        own_mb = float(status.get("vram_reserved_mb", 0)) if self.proc else 0.0
        if isinstance(self.monitor, SimulatedMonitor):
            self.monitor.own_mb = own_mb
        reading = self.monitor.read()
        # While our trainer downloads/loads the model it can't report its memory yet, and
        # Windows hides per-process GPU memory. Count everything that appeared since we
        # started it as ours, so our own model loading never looks like "another app".
        if self.proc and reading and self.baseline_used_mb is not None and \
                status.get("phase") in (None, "preparing", "loading", "connecting"):
            own_mb = max(own_mb, reading.used_mb - self.baseline_used_mb)
        own_pids = {self.proc.pid} if self.proc else set()
        if self.proc:
            own_pids |= set(status.get("pids", []))
        own_pids |= self.serving.pids()          # the model server is SwarmNet's own GPU use, not another app
        # VRAM that other apps hold. Measured only while SwarmNet isn't using the GPU itself, and kept
        # while it is, so the serving plan counts the memory that is really free without mistaking
        # the loaded model for another app.
        if reading is not None and not self.proc and not self.serving.pids():
            self.other_mb = float(reading.used_mb)
        idle = user_idle_seconds()
        power = read_power("ac" if self.simulate and not os.environ.get("SWARMNET_SIM_POWER") else None)
        dec = self.throttle.decide(self.settings, reading, idle, own_pids, own_mb, self._running_names(), power)
        self._write_throttle(dec.state, dec.duty, dec.reason)

        if dec.evict and self.proc:
            # Something else needs this VRAM: give it back. The job resumes from its last checkpoint.
            self.evicted_key = self.proc_key
            self._stop_trainer("evicted: " + dec.reason)
            self.last_exit = {"key": self.evicted_key, "code": "evicted", "log_tail": dec.reason}

        self._update_sleep_guard(power)

        if self.presence_only:
            dec.state, dec.duty, dec.reason = PAUSED, 0.0, "Chat-only node: connected for presence, not sharing GPU work"
        hb = {
            "node_id": self.node_id, "name": self.name, "owner": self.owner, "ip": self.ip, "version": __version__,
            "presence_only": self.presence_only, "role": own_role(), "mesh_pin": self._own_pin(),
            "code_hash": self.code_hash, "update_state": self.update_state,
            "os": f"{platform.system()} {platform.release()}", "simulated": self.simulate,
            "gpu": None if reading is None else {
                "name": reading.name, "total_mb": reading.total_mb, "used_mb": reading.used_mb,
                "free_mb": reading.free_mb, "util_pct": reading.util_pct, "temp_c": reading.temp_c,
                "power_w": reading.power_w, "vendor": reading.vendor, "backend": reading.backend,
                "signals": reading.signals, "capability": reading.capability.to_dict()},
            "cpu": self._cpu_capability(),
            "own_mb": own_mb, "other_mb": self.other_mb, "user_idle_s": idle,
            "power": {"on_ac": power.on_ac, "battery_pct": power.battery_pct},
            "sleep_guard": {"held": self.guard.held, "lid": "handle-lid-switch" in self.guard.what,
                            "available": self.guard.available, "error": self.guard.error},
            "throttle": {"state": dec.state, "duty": dec.duty, "reason": dec.reason, "evict": dec.evict},
            "settings": self.settings.to_dict(),
            "trainer": {"key": self.proc_key, "running": self.proc is not None, "status": status,
                        "last_exit": self.last_exit},
        }
        logs = self._logs_if_changed()
        if logs:
            hb["logs"] = logs
        if time.time() - self._ts_checked > 300:
            self._ts_checked = time.time()
            try:
                from .installer import tailscale_ip
                self.ts_ip = tailscale_ip()
            except Exception:
                self.ts_ip = ""
        hb["ts_ip"] = self.ts_ip                   # how PCs on other networks reach this one (split serving)
        hb["mesh"] = self.serving.mesh_info()
        hb["serve_status"] = self.serving.status
        if self.serving.result:
            hb["mesh_result"] = self.serving.result
        self._refresh_link()
        self.serving.tick_link(self.link is not None)
        if time.time() < self.next_heartbeat_at:
            return
        resp = self._post("/api/heartbeat", hb)
        self._record_heartbeat_result(resp is not None)
        self._write_connection_status(resp is not None)
        if resp is None:
            self._log_sig = ()           # resend logs once the coordinator is reachable again
        if resp is None:
            return
        if self.transport == "mesh":
            # Over the internet the dashboard may only change this PC's settings. Whatever else arrives
            # (work, commands, code offers) is ignored here too, in case the dashboard side were altered.
            resp = {k: resp[k] for k in ("settings", "clear_exit", "swarm") if k in resp} | (
                {"assignment": a} if (a := meshlink.try_clean_mesh_assignment(resp.get("assignment"))) else {})
        self._save_swarm_view(resp.get("swarm"))
        if resp.get("settings"):
            new = NodeSettings.from_dict(resp["settings"])
            if new.to_dict() != self.settings.to_dict():
                self.settings = new
                write_json_atomic(self.dir / "settings.json", new.to_dict())
                self.log("settings updated from dashboard")
        assignment = None if self.presence_only else resp.get("assignment")
        self.has_assignment = bool(assignment)
        if assignment:
            want = assignment["key"]
            blocked = (dec.state == PAUSED and self.throttle.pressure_since is not None) or want == self.evicted_key
            if self.proc_key != want and not blocked and (not self.last_exit or self.last_exit.get("key") != want):
                self._start_trainer(assignment)
        elif self.proc:
            self._stop_trainer("coordinator has no work for this node")
        self._handle_update(resp.get("update"))
        act = resp.get("mesh_action")
        if self.serving.result and (not act or act.get("id") != self.serving.result.get("id")):
            self.serving.result = None          # the dashboard has it
        self.serving.do_action(act)
        # Training and the owner come first: a job assigned to this PC, a game, battery or a manual
        # pause stop serving (other pause reasons can be caused by serving itself, so they don't).
        r = dec.reason or ""
        if dec.state == PAUSED and (r.startswith(("Paused by you", "Outside allowed hours", "On battery"))
                                    or r.endswith("is using the GPU")):
            self.serve_block = r
        elif dec.state != PAUSED or not r.startswith("Resuming in"):
            self.serve_block = ""
        self.serving.tick(resp.get("serve"), training=self.proc is not None or self.has_assignment,
                          blocked=self.serve_block)
        hold = resp.get("hold")
        if hold and dec.state != PAUSED:
            # Another stage is paused; the pipeline can't move, so don't burn power spinning.
            self._write_throttle(PAUSED, 0.0, hold)
        if resp.get("clear_exit"):
            self.last_exit = None
            self.evicted_key = None

    @staticmethod
    def heartbeat_backoff(failures: int, jitter: float = 0.0) -> float:
        """Seconds to wait after consecutive heartbeat failures: 2/5/10/20/30/60, plus jitter."""
        schedule = (2.0, 5.0, 10.0, 20.0, 30.0, 60.0)
        base = schedule[min(max(failures, 0), len(schedule) - 1)] if failures else HEARTBEAT_S
        return base * (1.0 + max(-0.2, min(0.2, jitter)))

    def _record_heartbeat_result(self, ok: bool, now: float | None = None) -> float:
        now = time.time() if now is None else now
        if ok:
            self.heartbeat_failures = 0
            self.next_heartbeat_at = now + HEARTBEAT_S
        else:
            self.heartbeat_failures += 1
            import random
            delay = self.heartbeat_backoff(self.heartbeat_failures, random.uniform(-0.2, 0.2))
            self.next_heartbeat_at = now + delay
        return self.next_heartbeat_at

    def _save_swarm_view(self, view) -> None:
        """Keep the coordinators-and-GPUs view the dashboard sent, so this PC's panel can show it even
        when this PC is not a coordinator. It is data to display, never acted on."""
        if not isinstance(view, dict) or not isinstance(view.get("coordinators"), list):
            return
        try:
            write_json_atomic(self.dir / "swarm_view.json", {**view, "received_at": time.time()})
        except (OSError, TypeError, ValueError):
            pass

    def _write_connection_status(self, ok: bool) -> None:
        now = time.time()
        if ok:
            self.last_heartbeat_ok = now
            self.last_heartbeat_error = ""
        elif self.link is not None and self.link.last_error:
            self.last_heartbeat_error = self.link.last_error
        elif not ok:
            self.last_heartbeat_error = "coordinator did not answer"
        state = "connected" if ok else ("waiting_for_coordinator" if self.transport == "mesh"
                                        else "coordinator_unreachable")
        try:
            write_json_atomic(self.dir / "connection.json", {
                "state": state, "transport": self.transport,
                "path": getattr(self.link, "path", "") if self.link else "lan",
                "presence_only": self.presence_only, "node_id": self.node_id,
                "last_ok_at": self.last_heartbeat_ok, "last_try_at": now,
                "error": self.last_heartbeat_error[:240]})
        except OSError:
            pass

    # ---------- code updates ----------
    def _handle_update(self, up: dict | None) -> None:
        if os.environ.get("SWARMNET_NO_CODE_UPDATES"):
            # SwarmNet Chat and other public installs never take code from a coordinator:
            # they update only through their own installer (signed releases later).
            self.update_state = ""
            return
        if not up or up.get("hash") == self.code_hash:
            self.update_state = ""
            return
        theirs, mine = updates.version_tuple(up["version"]), updates.version_tuple(__version__)
        if theirs > mine:
            if time.time() - self.update_failed.get(up["hash"], 0) < 600:
                return
            if self.proc is not None and not up.get("now"):
                self.update_state = f"SwarmNet {up['version']} will install when training pauses"
                return
            self._apply_update(up)
        elif mine > theirs and self.code_hash not in self.offered:
            self._offer_update()

    def _apply_update(self, up: dict) -> None:
        self.update_state = f"installing SwarmNet {up['version']}"
        self.log(f"installing SwarmNet {up['version']} from the dashboard PC")
        try:
            if self.proc is not None:
                key = self.proc_key
                self._stop_trainer("updating SwarmNet")
                self.last_exit = {"key": key, "code": "updating", "log_tail": "updating SwarmNet"}
            with urllib.request.urlopen(self.coordinator + "/api/update/package", timeout=60) as r:
                data = r.read(updates.MAX_PACKAGE + 1)
            result = updates.install_package(data, up["hash"], expected_flavor=updates.FULL_FLAVOR)
            self.log(f"updated {len(result['changed'])} changed file(s) to SwarmNet {result['version']}")
            updates.after_install(result, self.log)
            self.restart_requested = True
        except Exception as e:
            self.update_failed[up["hash"]] = time.time()
            self.update_state = f"update failed: {e}"
            self.log(f"update failed: {e!r}")

    def _offer_update(self) -> None:
        self.offered.add(self.code_hash)
        if updates.flavor_of_root() != updates.FULL_FLAVOR:
            self.log("not offering this PC's code to the dashboard: it is not the full build")
            return
        try:
            data, h, version = updates.build_package()
            req = urllib.request.Request(self.coordinator + "/api/update/offer", data=data,
                                         headers={"Content-Type": "application/zip", "X-SwarmNet-Node": self.name})
            with urllib.request.urlopen(req, timeout=60) as r:
                res = json.load(r)
            self.log(f"offered SwarmNet {version} to the dashboard: "
                     + ("waiting for your approval there" if res.get("accepted") else res.get("reason", "declined")))
        except Exception as e:
            self.log(f"couldn't offer this PC's newer SwarmNet to the dashboard: {e!r}")

    def _update_sleep_guard(self, power) -> None:
        """Block suspend/hibernate while this PC is part of a running job and plugged in.

        The lock is dropped when the owner pauses mining, when the laptop is unplugged,
        or when there's no work, so the PC sleeps normally then."""
        if self.simulate:
            return
        self.guard.check()
        want = (self.settings.prevent_sleep and not self.settings.paused
                and (self.has_assignment or self.proc is not None) and power.on_ac is not False)
        if want:
            self.guard.hold("Training a SwarmNet job stage", lid=self.settings.prevent_lid_sleep)
        else:
            self.guard.release()

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        self.agent_log.append(line)
        print("[node] " + line, flush=True)

    def _logs_if_changed(self) -> dict | None:
        """Recent agent + trainer output, sent only when something changed."""
        try:
            st = self.log_path.stat()
            tsig = (st.st_mtime, st.st_size)
        except OSError:
            tsig = None
        sig = (tsig, len(self.agent_log), self.agent_log[-1] if self.agent_log else "")
        if sig == self._log_sig:
            return None
        self._log_sig = sig
        trainer = ""
        if tsig:
            with open(self.log_path, "rb") as f:
                f.seek(max(0, tsig[1] - TRAINER_LOG_BYTES))
                trainer = f.read().decode(errors="replace")
                if tsig[1] > TRAINER_LOG_BYTES:
                    trainer = trainer.split("\n", 1)[-1]
        return {"trainer": trainer, "agent": "\n".join(self.agent_log), "ts": time.time()}

    def _write_throttle(self, state: str, duty: float, reason: str) -> None:
        write_json_atomic(self.paths["throttle"], {
            "state": state, "duty": duty, "reason": reason, "ts": time.time(),
            "vram_cap_gb": self.settings.vram_cap_gb})

    def _post_http(self, path: str, data: dict, timeout: float = 5, quiet: bool = False) -> dict | None:
        req = urllib.request.Request(self.coordinator + path, data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except (urllib.error.URLError, OSError, ValueError) as e:
            if not quiet:
                self.log(f"coordinator unreachable: {e}")
            return None

    def _own_pin(self) -> str:
        """This PC's mesh pin, so a coordinator on this network can name it to stages that are only on the mesh."""
        if self.link is None:
            return ""
        if not getattr(self, "_pin", ""):
            self._pin = self.link.own_pin()
        return self._pin

    def _want_link(self) -> bool:
        """Sharing this PC over the internet is the owner's choice: a flag, the environment, or the saved
        setting (written at setup, or by `swarmnet.py internet --link on`). Read again each beat."""
        return (self.mesh_only or self.mesh_link_flag or os.environ.get("SWARMNET_MESH_LINK") == "1"
                or meshlink.read_internet(self.home)["link"])

    def _refresh_link(self) -> None:
        if self._want_link():
            if self.link is None:
                self.link = MeshLink(self.home, os.environ.get("SWARMNET_MESH_API") or MESH_API, self.log)
        elif self.link is not None:
            self.link, self.transport, self.lan_fail = None, "lan", 0
            self.log("sharing over the internet is off")

    def _post(self, path: str, data: dict) -> dict | None:
        """Heartbeat to the dashboard: directly when it answers, else through the mesh (if the owner allowed it)."""
        if self.link is None or path != "/api/heartbeat":
            return self._post_http(path, data)
        # This PC's addresses mean nothing to a dashboard on another network, so they aren't sent.
        over_mesh = {k: v for k, v in data.items() if k not in ("ip", "ts_ip")}
        if self.transport == "mesh":
            if self.coordinator and time.time() >= self.lan_probe_at:      # is the dashboard reachable directly again?
                self.lan_probe_at = time.time() + 30
                r = self._post_http(path, data, timeout=2, quiet=True)
                if r is not None:
                    self.transport, self.lan_fail = "lan", 0
                    self.log("the dashboard answers directly again: leaving the internet link")
                    return r
            return self.link.heartbeat(over_mesh)
        r = self._post_http(path, data)
        if r is not None:
            self.lan_fail = 0
            return r
        self.lan_fail += 1
        if self.lan_fail >= 3:
            self.transport = "mesh"
            self.log("the dashboard's address isn't answering: using the internet link instead")
            return self.link.heartbeat(over_mesh)
        return None

    def run(self) -> None:
        signal.signal(signal.SIGTERM, _raise_interrupt)   # `systemctl stop` -> clean shutdown
        self.log(f"{self.name} ({self.node_id}) -> {self.coordinator or 'the dashboard over the internet (libp2p mesh)'}  ip {self.ip}"
              + ("  [simulated GPU]" if self.simulate else ""))
        started_stamp, last_check = code_stamp(), time.time()
        try:
            while True:
                t0 = time.time()
                try:
                    self.tick()
                except Exception as e:  # keep mining through transient errors
                    self.log(f"tick error: {e!r}")
                if self.restart_requested:
                    self.log("restarting on the new version")
                    return
                if time.time() - last_check > 10:
                    last_check = time.time()
                    if code_stamp() > started_stamp + 1:
                        # Updated files: exit so the service manager restarts us on the new code.
                        self.log("SwarmNet was updated — restarting to load the new version")
                        return
                time.sleep(max(0.2, HEARTBEAT_S - (time.time() - t0)))
        except KeyboardInterrupt:
            pass
        finally:
            self.serving.stop_all()
            self.serving.stop_link()
            self._stop_trainer("agent exiting")
            self.guard.release()
