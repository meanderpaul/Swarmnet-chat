"""SwarmNet Chat: the light, user-facing SwarmNet app.

One quiet background process (started by SwarmNetChat.exe, and at logon) that:
  * serves the chat page on this PC only (http://127.0.0.1:8481) and opens it in its own window,
  * keeps the SwarmNet mesh running, which carries chat to the model over libp2p,
  * shares this PC's spare GPU with SwarmNet by running the standard node agent, which
    pauses by itself for games, when someone is using the PC heavily and on battery,
  * shows a tray icon: Open SwarmNet Chat, Pause/Resume GPU sharing, Quit.

There are no GPU settings or usage numbers in the window by design. Sharing is on by
default and was stated during install; the tray menu can pause it.

This app never accepts code from a coordinator or another PC (SWARMNET_NO_CODE_UPDATES). It updates
itself only from the public downloads repo (chat_update.py): the update is downloaded and checked in
the background, and installed when the person agrees to restart.

Ports (chosen so it can run next to the full SwarmNet build): chat page 8481, mesh control
API 8482, mesh network 4002, single-instance lock 8489.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
APP = Path(os.environ.get("SWARMNET_CHAT_APP_DIR") or (Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent))
RESOURCE = Path(getattr(sys, "_MEIPASS", APP))
WIN = sys.platform == "win32"
PORTAL_PORT = 8481
MESH_API = "127.0.0.1:8482"
MESH_PORT = 4002
MESH_ROUTE = "mesh"            # "coordinator" value meaning: reach the dashboard through the mesh
LOCK_PORT = 8489
CHAT_URL = f"http://127.0.0.1:{PORTAL_PORT}"
NODE_OWNER = "swarmnet-chat"
LOG_MAX = 5 << 20

# One-file layout: bundled modules in RESOURCE must win over stale source
# files beside the exe, in the current directory, or in an extracted fallback
# folder. Source layout: everything is next to this file, and the shared
# SwarmNet code is in ../swarmnet.
if FROZEN:
    unsafe_roots = {APP.resolve(), Path.cwd().resolve(), Path(sys.executable).resolve().parent}
    sys.path[:] = [
        entry for entry in sys.path
        if entry and Path(entry).resolve() not in unsafe_roots
    ]
    if str(RESOURCE) not in sys.path:
        sys.path.insert(0, str(RESOURCE))
    CODE_ROOT = RESOURCE
else:
    for p in (RESOURCE, APP, APP.parent / "swarmnet"):
        if (p / "swarmnet_core").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    CODE_ROOT = next((p for p in (RESOURCE, APP, APP.parent / "swarmnet") if (p / "swarmnet_core").is_dir()), APP)
from swarmnet_core.test_isolation import isolated_child_env, require_ci_isolation
# GPU libraries live outside the one-file executable: fresh installs use gpu-libs,
# migrated installs may already have them in the old bundled Python or venv.
for _gpu_lib in (APP / "gpu-libs", APP / "python" / "Lib" / "site-packages",
                 APP / ".venv" / "Lib" / "site-packages"):
    if _gpu_lib.is_dir() and str(_gpu_lib) not in sys.path:
        sys.path.append(str(_gpu_lib))


def data_dir() -> Path:
    return Path(os.environ.get("SWARMNET_CHAT_DATA", APP / "data"))


# ---------------------------------------------------------------- small helpers
def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n"
    try:
        p = data_dir() / "logs" / "app.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > LOG_MAX:
            p.write_text("")
        with open(p, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass
    if sys.stdout:
        try:
            print(line, end="", flush=True)
        except Exception:
            pass


def load_cfg() -> dict:
    try:
        cfg = json.loads((data_dir() / "chat.json").read_text())
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def save_cfg(cfg: dict) -> None:
    p = data_dir() / "chat.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=1))
    os.replace(tmp, p)


def console_python() -> str:
    """Children run with python.exe (hidden), not pythonw, so their output reaches the logs."""
    py = sys.executable
    if FROZEN:
        return py
    if py.lower().endswith("pythonw.exe"):
        py = py[: -len("pythonw.exe")] + "python.exe"
    return py


def hidden_flags() -> int:
    return (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if WIN else 0


def hidden_startupinfo():
    if not WIN:
        return None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = 0  # SW_HIDE
    return info


_job_handle = None


def assign_to_job(proc) -> None:
    """Windows Job Object with kill-on-close so Chat children cannot outlive Chat."""
    global _job_handle
    if not WIN or proc is None:
        return
    try:
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        if _job_handle is None:
            _job_handle = kernel32.CreateJobObjectW(None, "SwarmNetChatJob")
            class BasicLimit(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                            ("PerJobUserTimeLimit", ctypes.c_longlong),
                            ("LimitFlags", wintypes.DWORD),
                            ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t),
                            ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t),
                            ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]
            class IoCounters(ctypes.Structure):
                _fields_ = [(name, ctypes.c_ulonglong) for name in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
            class ExtendedLimit(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", BasicLimit), ("IoInfo", IoCounters),
                            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
            info = ExtendedLimit()
            info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            kernel32.SetInformationJobObject(_job_handle, 9, ctypes.byref(info), ctypes.sizeof(info))
        handle = kernel32.OpenProcess(0x0100 | 0x0001, False, proc.pid)  # SET_QUOTA | TERMINATE
        if handle:
            kernel32.AssignProcessToJobObject(_job_handle, handle)
            kernel32.CloseHandle(handle)
    except Exception:
        log("could not assign child to Windows job object: " + traceback.format_exc(limit=2))


def open_log(name: str):
    p = data_dir() / "logs" / f"{name}.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and p.stat().st_size > LOG_MAX:
        p.write_text("")
    f = open(p, "ab")
    f.write(f"\n==== {time.ctime()} starting {name} ====\n".encode())
    f.flush()
    return f


def stop_tree(proc: subprocess.Popen | None) -> None:
    """Stop a child and everything it started (the node agent starts the trainer)."""
    if proc is None or proc.poll() is not None:
        return
    if WIN:
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def reachable(url: str, timeout: float = 3) -> bool:
    from urllib.parse import urlparse
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname, u.port or 80), timeout=timeout):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------- mesh (chat transport)
class MeshKeeper(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="mesh")
        self.proc: subprocess.Popen | None = None
        self.stopping = False
        self.failures = 0
        self.next_start_at = 0.0
        self.started_at = 0.0

    def exe(self) -> Path:
        return APP / "bin" / ("swarmnet-mesh.exe" if WIN else "swarmnet-mesh")

    def should_start(self) -> bool:
        # One open swarm, no invite code and no swarm.json gate: a fresh PC joins by running the mesh.
        # In CI this fails closed unless the ephemeral test-swarm contract is present.
        require_ci_isolation(launch="SwarmNet Chat mesh")
        return self.exe().exists()

    @staticmethod
    def restart_delay(failures: int) -> float:
        return min(60.0, 5.0 * (2 ** min(max(failures - 1, 0), 4))) if failures else 5.0

    def run(self) -> None:
        while not self.stopping:
            if self.proc is not None and self.proc.poll() is not None:
                ran = time.time() - self.started_at if self.started_at else 0
                self.failures = 0 if ran >= 60 else self.failures + 1
                delay = self.restart_delay(self.failures)
                self.next_start_at = time.time() + delay
                log(f"mesh stopped (code {self.proc.returncode}); restarting in {delay:.0f}s")
                self.proc = None
            if self.should_start() and self.proc is None and time.time() >= self.next_start_at:
                env = dict(isolated_child_env(launch="SwarmNet Chat mesh"), SWARMNET_HOME=str(data_dir()))
                self.proc = subprocess.Popen(
                    [str(self.exe()), "run", "--api", MESH_API, "--port", str(MESH_PORT), "--name", "chat"],
                    cwd=str(APP), env=env, stdin=subprocess.DEVNULL, stdout=open_log("mesh"), stderr=subprocess.STDOUT,
                    creationflags=hidden_flags(), startupinfo=hidden_startupinfo())
                assign_to_job(self.proc)
                self.started_at = time.time()
                log("mesh started")
            time.sleep(2)

    def stop(self) -> None:
        self.stopping = True
        stop_tree(self.proc)


# ---------------------------------------------------------------- GPU sharing (node agent)
class GpuShare(threading.Thread):
    """Runs the standard node agent as an active mesh node.

    GPU sharing controls work, not presence: a chat-only or paused PC still
    registers and heartbeats so the dashboard can see it and troubleshoot it.
    If no LAN dashboard answers, the node starts on the mesh route anyway and
    keeps trying; discovery is not a gate.
    """

    CHECK_S = 3
    REDISCOVER_S = 15

    def __init__(self):
        super().__init__(daemon=True, name="gpu-share")
        self.proc: subprocess.Popen | None = None
        self.coordinator = ""
        self.stopping = False
        self.unreachable = 0
        self.next_search = 0.0
        self.node_presence_only = None
        self.state = "starting"
        self.reason = ""
        self.failures = 0
        self.node_started_at = 0.0
        self.next_retry_at = 0.0
        self.last_error = ""

    @staticmethod
    def joined() -> bool:
        # There is one open SwarmNet swarm. No invite code, and an old swarm.json
        # cannot trap this PC in a side swarm: the mesh ignores its old key.
        return True

    @staticmethod
    def presence_only() -> bool:
        cfg = load_cfg()
        return not bool(cfg.get("gpu_share")) or bool(cfg.get("paused"))

    def enabled(self) -> bool:
        return self.joined()

    def discover(self) -> str:
        """The dashboard on this network if there is one, else "mesh" when this PC's mesh has found the
        dashboard over the internet (no address to type, no Tailscale), else ""."""
        from swarmnet_core.discovery import find_coordinators
        saved = load_cfg().get("coordinator", "")
        if saved and saved != MESH_ROUTE and reachable(saved):
            return saved
        found = find_coordinators(3.0)
        if found:
            return found[0]
        # Start on the mesh route even before a coordinator is visible. The
        # node agent heartbeats through libp2p and retries as coordinators
        # come and go; waiting for discovery first hid off-network PCs.
        return MESH_ROUTE

    @staticmethod
    def mesh_has_coordinator() -> bool:
        from swarmnet_core.meshlink import MeshLink
        return MeshLink(data_dir(), "http://" + MESH_API).coordinator_found()

    def start_node(self, coordinator: str) -> None:
        # This app runs the mesh itself (MeshKeeper), so the node agent uses that one and starts none.
        self.node_presence_only = self.presence_only()
        env = dict(isolated_child_env(launch="SwarmNet Chat node agent"), SWARMNET_HOME=str(data_dir()), SWARMNET_OWNER=NODE_OWNER, SWARMNET_ROLE="chat",
                   SWARMNET_NO_CODE_UPDATES="1", PYTHONUNBUFFERED="1",
                   SWARMNET_PRESENCE_ONLY="1" if self.node_presence_only else "0",
                   SWARMNET_MESH_API="http://" + MESH_API, SWARMNET_MESH_EXTERNAL="1")
        env["SWARMNET_CHAT_APP_DIR"] = str(APP)
        gpu_paths = [str(p) for p in (APP / "gpu-libs", APP / "python" / "Lib" / "site-packages",
                                      APP / ".venv" / "Lib" / "site-packages") if p.is_dir()]
        if gpu_paths:
            env["PYTHONPATH"] = os.pathsep.join(gpu_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        cmd = ([sys.executable, "--node"] if FROZEN else
               [console_python(), "-u", str(CODE_ROOT / "swarmnet.py"), "node"])
        try:
            self.proc = subprocess.Popen(
                cmd + ["--coordinator", coordinator, "--mesh-link", "--name", socket.gethostname()],
                cwd=str(APP), env=env, stdin=subprocess.DEVNULL, stdout=open_log("node"), stderr=subprocess.STDOUT,
                creationflags=hidden_flags(), startupinfo=hidden_startupinfo())
            assign_to_job(self.proc)
        except Exception as e:
            self.proc = None
            self._record_failure(None, f"could not start node process: {e!r}\n{traceback.format_exc()}")
            return
        self.node_started_at = time.time()
        self.state = "connecting"
        self.reason = "chat-only node" if self.node_presence_only else "GPU sharing node"
        log("Node agent started (" + ("trying the dashboard over the internet" if coordinator == MESH_ROUTE
                                          else f"coordinator {coordinator}") + ")")

    def _node_log_tail(self, limit: int = 3000) -> str:
        try:
            return (data_dir() / "logs" / "node.log").read_text(encoding="utf-8", errors="ignore")[-limit:].strip()
        except OSError:
            return ""

    def _record_failure(self, code, detail: str = "") -> float:
        ran = max(0.0, time.time() - self.node_started_at) if self.node_started_at else 0.0
        if ran >= 60:
            self.failures = 0
        self.failures += 1
        delay = min(300, 15 * (2 ** min(self.failures - 1, 5)))
        self.next_retry_at = time.time() + delay
        self.next_search = max(self.next_search, self.next_retry_at)
        tail = detail.strip() or self._node_log_tail()
        lines = [ln.strip() for ln in tail.splitlines() if ln.strip() and not ln.startswith("====")]
        self.last_error = lines[-1][:300] if lines else "no node output was captured"
        self.state = "node_error"
        self.reason = f"Node: agent exited; retrying in {delay} seconds ({self.last_error})"
        log(f"node agent exited (code {code}) after {ran:.1f}s; failure {self.failures}; retry in {delay}s; reason: {self.last_error}")
        if tail:
            log("node agent output tail: " + tail.replace("\n", " | ")[-2000:])
        return delay

    def stop_node(self, why: str) -> None:
        if self.proc is not None and self.proc.poll() is None:
            log(f"GPU sharing stopped: {why}")
        stop_tree(self.proc)
        self.proc = None

    def run(self) -> None:
        while not self.stopping:
            try:
                self.step()
            except Exception as e:      # keep going through anything unexpected
                log(f"gpu-share error: {e!r}")
            time.sleep(self.CHECK_S)

    def step(self) -> None:
        if not self.enabled():
            self.state, self.reason = "waiting_for_coordinator", "Node: waiting for a coordinator to come online"
            return
        if (self.proc is not None and self.proc.poll() is None
                and self.node_presence_only is not None
                and self.node_presence_only != self.presence_only()):
            self.stop_node("GPU sharing setting changed")
            self.next_search = 0
        if self.proc is not None and self.proc.poll() is None:
            # Running. If the coordinator has gone away for a while, look for it again
            # (its address may have changed).
            if time.time() >= self.next_search:
                self.next_search = time.time() + self.REDISCOVER_S
                if self.coordinator == MESH_ROUTE:
                    # Over the internet for now; a dashboard on this network is better, so switch when one shows up.
                    from swarmnet_core.discovery import find_coordinators
                    if find_coordinators(3.0):
                        self.stop_node("a dashboard is on this network now")
                else:
                    self.unreachable = 0 if reachable(self.coordinator) else self.unreachable + 1
                    if self.unreachable >= 3:
                        self.stop_node("coordinator unreachable")
            return
        if self.proc is not None:
            code = self.proc.returncode
            self.proc = None
            if code == 0:
                self.failures = 0
                self.last_error = ""
                log("node agent exited cleanly (code 0)")
            else:
                self._record_failure(code)
        if time.time() < max(self.next_search, self.next_retry_at):
            return
        self.next_search = time.time() + self.REDISCOVER_S
        coord = self.discover()
        if not coord:
            self.state, self.reason = "waiting_for_coordinator", "Node: waiting for a coordinator to come online"
            return
        self.coordinator, self.unreachable = coord, 0
        cfg = load_cfg()
        if coord != MESH_ROUTE and cfg.get("coordinator") != coord:
            cfg["coordinator"] = coord
            save_cfg(cfg)
        self.start_node(coord)

    def status(self) -> dict:
        """Plain node status for the chat window; no provider identity."""
        conn = {}
        try:
            conn = json.loads((data_dir() / socket.gethostname() / "connection.json").read_text())
        except (OSError, ValueError):
            pass
        fresh = bool(conn.get("last_ok_at")) and time.time() - float(conn["last_ok_at"]) < 15
        cfg = load_cfg()
        if cfg.get("paused"):
            state, text = "paused", "Node: paused (chat-only presence may still heartbeat)"
        elif conn.get("error") and any(x in str(conn["error"]).lower() for x in ("incompatible", "bad signature", "mesh signature")):
            state, text = "incompatible", f"Node: waiting for coordinator ({conn['error']})"
        elif fresh and conn.get("state") == "connected":
            where = "over the internet" if conn.get("transport") == "mesh" else "on this network"
            kind = "chat-only" if conn.get("presence_only") else "GPU sharing"
            state, text = "connected", f"Node: connected {where} ({kind})"
        elif self.proc is not None and self.proc.poll() is None:
            state = "waiting_for_coordinator"
            text = "Node: waiting for a coordinator to come online; retrying with backoff"
            if conn.get("error"):
                text += f" ({conn['error']})"
        elif self.last_error:
            wait = max(0, round(self.next_retry_at - time.time()))
            state = "node_error"
            text = f"Node: agent stopped ({self.last_error}); retrying in {wait} seconds"
        else:
            state, text = self.state, "Node: starting"
        swarm = {}
        try:
            view = json.loads((data_dir() / socket.gethostname() / "swarm_view.json").read_text())
            totals = view.get("totals") if isinstance(view, dict) else None
            if isinstance(totals, dict) and time.time() - float(view.get("received_at") or 0) < 180:
                # Aggregate counts only: provider and coordinator identities never reach the Chat UI.
                swarm = {k: int(totals[k]) for k in ("coordinators_online", "online_nodes")
                         if isinstance(totals.get(k), (int, float)) and not isinstance(totals.get(k), bool)}
        except (OSError, ValueError, TypeError):
            pass
        return {"state": state, "text": text, "presence_only": self.presence_only(),
                "transport": conn.get("transport", ""), "path": conn.get("path", ""),
                "last_ok_at": conn.get("last_ok_at", 0), "error": conn.get("error", ""), "swarm": swarm}

    def stop(self) -> None:
        self.stopping = True
        self.stop_node("quitting")


# ---------------------------------------------------------------- chat page
def start_portal(app_get: dict | None = None, app_post: dict | None = None) -> None:
    from http.server import ThreadingHTTPServer
    from swarmnet_core.portal import Portal, PortalConfig, make_handler
    cfg = PortalConfig(mesh_api="http://" + MESH_API, model="swarmnet",
                       local_api_token_file=data_dir() / "mesh" / "api_token",
                       page_html=((RESOURCE / "chat_page.html") if (RESOURCE / "chat_page.html").exists() else APP / "chat_page.html").read_text(encoding="utf-8"),
                       app_get=app_get, app_post=app_post)
    server = ThreadingHTTPServer(("127.0.0.1", PORTAL_PORT), make_handler(Portal(cfg)))
    threading.Thread(target=server.serve_forever, daemon=True, name="portal").start()
    log(f"chat page on {CHAT_URL}")


_window_proc: subprocess.Popen | None = None
_window_monitor: threading.Thread | None = None
_window_lock = threading.Lock()


def window_python() -> str:
    """GUI interpreter for the native window. The old path used python.exe with
    CREATE_NO_WINDOW and discarded stderr, so a startup failure looked like
    nothing happened. pythonw is the Windows GUI interpreter; stderr is still
    redirected to window.log below."""
    if FROZEN:
        return sys.executable
    py = Path(sys.executable)
    if py.name.lower() == "python.exe":
        gui = py.with_name("pythonw.exe")
        if gui.exists():
            return str(gui)
    return sys.executable


def window_command() -> list[str]:
    return [sys.executable, "--window"] if FROZEN else [window_python(), str(APP / "chat_window.py")]


def window_creation_flags() -> int:
    # Deliberately no CREATE_NO_WINDOW: this child owns a visible GUI window.
    return getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) if WIN else 0


def show_window_error(detail: str) -> None:
    log("window launch failed: " + detail.replace("\n", " | "))
    if WIN:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                None,
                "SwarmNet Chat could not open its window.\n\n" + detail +
                "\n\nDetails were saved to:\n" + str(data_dir() / "logs" / "window.log"),
                "SwarmNet Chat", 0x10)
            return
        except Exception:
            log("could not show window error dialog: " + traceback.format_exc(limit=3))


def _focus_window(proc: subprocess.Popen) -> bool:
    if not WIN:
        return False
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        found = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def callback(hwnd, _lparam):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if pid.value == proc.pid and user32.IsWindowVisible(hwnd):
                found.append(hwnd)
                return False
            return True
        user32.EnumWindows(callback_type(callback), 0)
        if not found:
            return False
        hwnd = found[0]
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        log("could not focus existing window: " + traceback.format_exc(limit=3))
        return False


def _monitor_window(proc: subprocess.Popen, ready: Path) -> None:
    deadline = time.time() + 45
    while time.time() < deadline:
        if ready.exists():
            log(f"window ready (pid {proc.pid})")
            return
        code = proc.poll()
        if code is not None:
            tail = ""
            try:
                tail = (data_dir() / "logs" / "window.log").read_text(encoding="utf-8", errors="ignore")[-2000:].strip()
            except OSError:
                pass
            show_window_error(f"The window process exited with code {code} before it became visible." +
                              (("\n\n" + tail) if tail else ""))
            return
        time.sleep(0.1)
    if proc.poll() is None and not ready.exists():
        show_window_error("The window process is running but did not report that it became visible within 45 seconds.")


def open_window() -> subprocess.Popen | None:
    """Open or focus the native SwarmNet Chat window, with failures logged and shown."""
    global _window_proc, _window_monitor
    with _window_lock:
        if _window_proc is not None and _window_proc.poll() is None:
            log(f"window already running (pid {_window_proc.pid}); focusing it")
            _focus_window(_window_proc)
            return _window_proc
        ready = data_dir() / "logs" / "window-ready.json"
        try:
            ready.parent.mkdir(parents=True, exist_ok=True)
            ready.unlink(missing_ok=True)
        except OSError:
            pass
        env = dict(os.environ, SWARMNET_CHAT_APP_DIR=str(APP),
                   SWARMNET_CHAT_DATA=str(data_dir()),
                   SWARMNET_CHAT_WINDOW_READY=str(ready), PYTHONUNBUFFERED="1")
        try:
            proc = subprocess.Popen(window_command(), cwd=str(APP), env=env,
                                    stdout=open_log("window"), stderr=subprocess.STDOUT,
                                    creationflags=window_creation_flags())
        except Exception as e:
            log("window launch exception: " + traceback.format_exc())
            threading.Thread(target=show_window_error, args=(f"Could not start the window process: {e}",),
                             daemon=True, name="window-error").start()
            return None
        _window_proc = proc
        log(f"window process started (pid {proc.pid})")
        _window_monitor = threading.Thread(target=_monitor_window, args=(proc, ready),
                                           daemon=True, name="window-monitor")
        _window_monitor.start()
        return proc


# ---------------------------------------------------------------- single instance
_mutex_handle = None


def claim_instance(on_message) -> socket.socket | None:
    global _mutex_handle
    if WIN:
        try:
            import ctypes
            _mutex_handle = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\SwarmNetChatSingleInstance")
            if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
                return None
        except Exception:
            pass
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", LOCK_PORT))
    except OSError:
        s.close()
        return None
    s.listen(4)

    def serve():
        while True:
            try:
                c, _ = s.accept()
                with c:
                    c.settimeout(2)
                    msg = c.recv(64).decode(errors="ignore").strip()
                    if msg in ("open", "quit"):
                        try:
                            c.sendall(b"ok")
                        except OSError:
                            pass
                        # Quit can stop children and the tray. Never let that
                        # work block the single-instance socket or its caller.
                        threading.Thread(target=on_message, args=(msg,), daemon=True,
                                         name="instance-message").start()
            except OSError:
                return

    threading.Thread(target=serve, daemon=True, name="instance").start()
    return s


def tell_running(msg: str) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", LOCK_PORT), timeout=2) as c:
            c.sendall(msg.encode())
            c.shutdown(socket.SHUT_WR)
            c.settimeout(0.5)
            try:
                c.recv(16)
            except OSError:
                pass  # Older running builds do not acknowledge.
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- app
def make_updater(on_state_change):
    """Construct Updater without crashing on a stale pre-callback module.

    Import isolation and clean overlay are the primary fix. This signature
    check is defense in depth for a partially updated source install: an old
    Updater that does not accept on_state_change still starts, and the
    callback is attached as an attribute for builds that read it later.
    """
    import inspect
    from chat_update import Updater
    from chat_version import CHAT_VERSION
    if "on_state_change" in inspect.signature(Updater).parameters:
        return Updater(APP, data_dir(), log, CHAT_VERSION, on_state_change=on_state_change)
    log("warning: stale chat_update.py without on_state_change; starting with compatibility mode")
    updater = Updater(APP, data_dir(), log, CHAT_VERSION)
    updater.on_state_change = on_state_change
    return updater


class App:
    def __init__(self):
        self.mesh = MeshKeeper()
        self.gpu = GpuShare()
        self.icon = None
        from chat_state import ConversationStore
        self.updater = make_updater(self._updater_state_changed)
        self.conversations = ConversationStore(data_dir())
        self.shutting_down = False
        self._notified_update_states = set()

    def update_view(self) -> dict:
        return self.updater.view()

    def _updater_state_changed(self, view: dict) -> None:
        if self.icon is None:
            return
        self.icon.update_menu()
        state = view.get("state", "idle")
        version = view.get("version", "")
        labels = {
            "checking": "SwarmNet Chat: checking for updates",
            "downloading": f"SwarmNet Chat {version} update found, downloading",
            "ready": f"SwarmNet Chat {version} update ready, restart when ready",
            "failed": "SwarmNet Chat update check failed, retry available",
        }
        try:
            self.icon.title = labels.get(state, "SwarmNet Chat")
        except Exception:
            pass
        key = (state, version)
        if state in ("downloading", "ready", "failed") and key not in getattr(self, "_notified_update_states", set()):
            self._notified_update_states = getattr(self, "_notified_update_states", set())
            self._notified_update_states.add(key)
            try:
                self.icon.notify(labels[state], "SwarmNet Chat update")
            except Exception:
                pass

    @staticmethod
    def update_menu_label(view: dict) -> str:
        state = view.get("state", "idle")
        version = view.get("version") or ""
        if state == "checking":
            return "Checking for updates"
        if state == "downloading":
            return f"Downloading update {version}".strip()
        if state == "ready":
            return f"Restart to update to {version}".strip()
        if state == "failed":
            return "Retry update check"
        return "Check for updates"

    def update_menu_action(self, *_):
        state = self.updater.view().get("state", "idle")
        if state == "ready":
            return self.update_restart()
        if state in ("idle", "failed"):
            started = self.updater.check_now()
            if self.icon is not None:
                self.icon.update_menu()
            return started
        return False

    def node_view(self) -> dict:
        return self.gpu.status()

    def network_view(self) -> dict:
        """Real coordinator state on LAN, else signed public aggregate over HTTPS.

        Only sanitized job/serving/update/Graphify fields are retained. No
        provider names, addresses, logs, or owner controls are exposed.
        """
        now = time.time()
        cached = getattr(self, "_network_cache", None)
        if cached and now - cached[0] < (60 if cached[1].get("error") else 30):
            return cached[1]
        result = {}
        coordinator = self.gpu.coordinator or load_cfg().get("coordinator", "")
        try:
            import urllib.request
            if coordinator and coordinator != MESH_ROUTE:
                with urllib.request.urlopen(coordinator.rstrip("/") + "/api/state", timeout=2) as r:
                    state = json.loads(r.read(2_000_000).decode())
                job = state.get("job") if isinstance(state.get("job"), dict) else {}
                result = {
                    "job": {"status": job.get("status"), "status_reason": job.get("status_reason"),
                            "form": {"model": (job.get("form") or {}).get("model"), "steps": (job.get("form") or {}).get("steps")},
                            "metrics": (job.get("metrics") or [])[-20:], "best_loss": job.get("best_loss")} if job else {},
                    "serve": state.get("serve") or {}, "update": state.get("update") or {},
                    "graphify": state.get("graphify") or {}}
            else:
                url = os.environ.get("SWARMNET_MONITOR_URL", "https://swarmnet-monitor.swarmnet-monitor.workers.dev")
                with urllib.request.urlopen(url.rstrip("/") + "/api/public", timeout=3) as r:
                    result = {"public": json.loads(r.read(100_000).decode())}
        except Exception as e:
            result = {"error": type(e).__name__}
        self._network_cache = (now, result)
        return result

    def own_pc_view(self) -> dict:
        cfg = load_cfg()
        gpu_share = bool(cfg.get("gpu_share"))
        paused = bool(cfg.get("paused"))
        if not gpu_share:
            text = "This PC is chat-only for training. GPU sharing is off."
        elif paused:
            text = "GPU sharing is paused on this PC. Chat presence can still heartbeat."
        elif self.gpu.presence_only():
            text = "GPU sharing is on, but this PC is currently chat-only for training."
        else:
            text = "GPU sharing is on for this PC."
        return {"gpu_share": gpu_share, "paused": paused,
                "presence_only": self.gpu.presence_only(), "text": text}

    def gpu_toggle(self, _body: dict | None = None) -> dict:
        if not load_cfg().get("gpu_share"):
            return {"ok": False, "error": "GPU sharing is off on this PC", "own_pc": self.own_pc_view()}
        self.toggle_pause()
        return {"ok": True, "own_pc": self.own_pc_view(), "node": self.node_view()}

    def state_view(self) -> dict:
        from chat_state import app_state
        return app_state(data_dir(), self.node_view(), self.update_view(), self.network_view(), self.own_pc_view())

    def conversations_view(self, query: str = "") -> dict:
        return {"conversations": self.conversations.list(query)}

    def conversation_create(self, body: dict | None = None) -> dict:
        body = body or {}
        return self.conversations.create(body.get("title", "New chat"), body.get("messages"), body.get("summary", ""))

    def conversation_save(self, body: dict | None = None) -> dict:
        body = body or {}
        return self.conversations.save(body.get("id", ""), body.get("messages", []), body.get("title")) or {"ok": False, "error": "conversation not found"}

    def conversation_rename(self, body: dict | None = None) -> dict:
        body = body or {}
        return self.conversations.rename(body.get("id", ""), body.get("title", "")) or {"ok": False, "error": "conversation not found"}

    def conversation_split(self, body: dict | None = None) -> dict:
        body = body or {}
        return self.conversations.split(body.get("id", ""), body.get("summary")) or {"ok": False, "error": "conversation not found"}

    def update_check(self, _body: dict | None = None) -> dict:
        started = self.updater.check_now()
        return {"ok": True, "started": started, "update": self.update_view()}

    def update_restart(self, _body: dict | None = None) -> dict:
        """The person said yes (chat window or tray): install the checked update and start again."""
        from chat_update import relaunch_later
        if not self.updater.view()["ready"]:
            return {"ok": False, "error": "no update is ready"}
        try:
            self.updater.install()
        except (OSError, ValueError) as e:
            log(f"update install failed: {e!r}")
            return {"ok": False, "error": "the update couldn't be installed; it will be tried again"}
        relaunch_later(self.updater.restart_command(), APP)
        threading.Timer(1.0, self.quit).start()          # lets this answer reach the page first
        return {"ok": True}

    def toggle_pause(self, *_):
        cfg = load_cfg()
        cfg["paused"] = not cfg.get("paused")
        save_cfg(cfg)
        log("GPU sharing paused from the tray" if cfg["paused"] else "GPU sharing resumed from the tray")
        if self.icon is not None:
            self.icon.update_menu()

    def quit(self, *_):
        if self.shutting_down:
            return
        self.shutting_down = True
        log("quitting")
        global _window_proc
        window = _window_proc
        _window_proc = None

        # Cleanup steps run in parallel under one deadline. In particular,
        # stopping a tray icon from the single-instance thread can deadlock
        # on Windows, and a stuck child must not turn Quit into a
        # permanently running app.
        steps = [("quit-window", lambda: stop_tree(window)),
                 ("quit-gpu", self.gpu.stop),
                 ("quit-mesh", self.mesh.stop)]
        if self.icon is not None:
            steps.append(("quit-tray", self.icon.stop))
        threads = []
        for name, fn in steps:
            thread = threading.Thread(target=fn, daemon=True, name=name)
            thread.start()
            threads.append((name, thread))
        deadline = time.time() + 8
        for name, thread in threads:
            thread.join(timeout=max(0, deadline - time.time()))
            if thread.is_alive():
                log(f"{name} did not finish during quit; exiting anyway")
        os._exit(0)

    def on_message(self, msg: str) -> None:
        if msg == "open":
            open_window()
        elif msg == "quit":
            self.quit()

    def run(self, background: bool) -> None:
        # Background Chat was the runnervmadfh8 leak path. Abort before portal,
        # updater, mesh, or node startup if CI isolation is missing.
        require_ci_isolation(launch="SwarmNet Chat background" if background else "SwarmNet Chat")
        start_portal({"/api/app/update": self.update_view, "/api/app/node": self.node_view,
                      "/api/app/state": self.state_view, "/api/app/conversations": self.conversations_view},
                     {"/api/app/update/check": self.update_check,
                      "/api/app/update/restart": self.update_restart,
                      "/api/app/conversations": self.conversation_create,
                      "/api/app/conversations/save": self.conversation_save,
                      "/api/app/conversations/rename": self.conversation_rename,
                      "/api/app/conversations/split": self.conversation_split,
                      "/api/app/gpu/toggle": self.gpu_toggle})
        self.updater.start()
        if not background:
            # The window is independent of mesh, node agent, and coordinator.
            open_window()
        self.mesh.start()
        self.gpu.start()
        try:
            import pystray
            from PIL import Image
        except ImportError:
            log("no tray library; running without a tray icon")
            while True:
                time.sleep(3600)
        img = Image.open((RESOURCE / "assets" / "swarmnet.png") if (RESOURCE / "assets" / "swarmnet.png").exists() else CODE_ROOT / "assets" / "swarmnet.png")
        cfg = load_cfg()
        items = [pystray.MenuItem("Open SwarmNet Chat", lambda *_: open_window(), default=True)]
        if cfg.get("gpu_share"):
            items.append(pystray.MenuItem(
                lambda _: "Resume GPU sharing" if load_cfg().get("paused") else "Pause GPU sharing",
                self.toggle_pause))
        items.append(pystray.MenuItem(
            lambda _: self.update_menu_label(self.updater.view()),
            self.update_menu_action,
            enabled=lambda _: self.updater.view().get("state") not in ("checking", "downloading")))
        items += [pystray.Menu.SEPARATOR, pystray.MenuItem("Quit SwarmNet Chat", self.quit)]
        self.icon = pystray.Icon("SwarmNetChat", img, "SwarmNet Chat", pystray.Menu(*items))
        self.icon.run()


def apply_ready_update_on_launch(app, background: bool) -> bool:
    """A checked update applies on quit/relaunch without a manual reinstall."""
    if not app.updater.view()["ready"]:
        return False
    try:
        from chat_update import relaunch_later
        result = app.updater.install()
        log(f"applying checked update {result.get('version', '')} on launch")
        relaunch_later(app.updater.restart_command(open_window=not background), APP)
        return True
    except Exception as e:
        log(f"update apply on launch failed, continuing current version: {e!r}")
        return False


def main() -> None:
    background = "--background" in sys.argv
    if "--quit" in sys.argv:
        tell_running("quit")
        return
    require_ci_isolation(launch="SwarmNet Chat background" if background else "SwarmNet Chat")
    data_dir().mkdir(parents=True, exist_ok=True)
    os.environ["SWARMNET_HOME"] = str(data_dir())
    app = App()
    if claim_instance(app.on_message) is None:
        # Already running: bring up its window instead of starting a second copy.
        if not background:
            tell_running("open")
        return
    (data_dir() / "app.pid").write_text(str(os.getpid()))
    log(f"SwarmNet Chat starting from {APP}")
    if apply_ready_update_on_launch(app, background):
        return
    app.run(background)


if __name__ == "__main__":
    main()
