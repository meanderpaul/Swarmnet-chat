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
import webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent
WIN = sys.platform == "win32"
PORTAL_PORT = 8481
MESH_API = "127.0.0.1:8482"
MESH_PORT = 4002
MESH_ROUTE = "mesh"            # "coordinator" value meaning: reach the dashboard through the mesh
LOCK_PORT = 8489
CHAT_URL = f"http://127.0.0.1:{PORTAL_PORT}"
NODE_OWNER = "swarmnet-chat"
LOG_MAX = 5 << 20

# Installed layout: everything is next to this file. Running from the repo: the shared
# SwarmNet code is in ../swarmnet.
for p in (APP, APP.parent / "swarmnet"):
    if (p / "swarmnet_core").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
CODE_ROOT = next((p for p in (APP, APP.parent / "swarmnet") if (p / "swarmnet_core").is_dir()), APP)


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
    if py.lower().endswith("pythonw.exe"):
        py = py[: -len("pythonw.exe")] + "python.exe"
    return py


def hidden_flags() -> int:
    return (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if WIN else 0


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
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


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

    def exe(self) -> Path:
        return APP / "bin" / ("swarmnet-mesh.exe" if WIN else "swarmnet-mesh")

    def run(self) -> None:
        while not self.stopping:
            joined = (data_dir() / "mesh" / "swarm.json").exists()
            if joined and self.exe().exists() and (self.proc is None or self.proc.poll() is not None):
                if self.proc is not None:
                    log(f"mesh stopped (code {self.proc.returncode}); restarting")
                env = dict(os.environ, SWARMNET_HOME=str(data_dir()))
                self.proc = subprocess.Popen(
                    [str(self.exe()), "run", "--api", MESH_API, "--port", str(MESH_PORT), "--name", "chat"],
                    cwd=str(APP), env=env, stdout=open_log("mesh"), stderr=subprocess.STDOUT,
                    creationflags=hidden_flags())
                log("mesh started")
            time.sleep(5)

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

    @staticmethod
    def joined() -> bool:
        return (data_dir() / "mesh" / "swarm.json").exists()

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
        return MESH_ROUTE if self.joined() else ""

    @staticmethod
    def mesh_has_coordinator() -> bool:
        from swarmnet_core.meshlink import MeshLink
        return MeshLink(data_dir(), "http://" + MESH_API).coordinator_found()

    def start_node(self, coordinator: str) -> None:
        # This app runs the mesh itself (MeshKeeper), so the node agent uses that one and starts none.
        self.node_presence_only = self.presence_only()
        env = dict(os.environ, SWARMNET_HOME=str(data_dir()), SWARMNET_OWNER=NODE_OWNER,
                   SWARMNET_NO_CODE_UPDATES="1", PYTHONUNBUFFERED="1",
                   SWARMNET_PRESENCE_ONLY="1" if self.node_presence_only else "0",
                   SWARMNET_MESH_API="http://" + MESH_API, SWARMNET_MESH_EXTERNAL="1")
        self.proc = subprocess.Popen(
            [console_python(), "-u", str(CODE_ROOT / "swarmnet.py"), "node",
             "--coordinator", coordinator, "--mesh-link", "--name", socket.gethostname()],
            cwd=str(CODE_ROOT), env=env, stdout=open_log("node"), stderr=subprocess.STDOUT,
            creationflags=hidden_flags())
        self.state = "connecting"
        self.reason = "chat-only node" if self.node_presence_only else "GPU sharing node"
        log("Node agent started (" + ("trying the dashboard over the internet" if coordinator == MESH_ROUTE
                                          else f"coordinator {coordinator}") + ")")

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
            self.state, self.reason = "not_joined", "This PC has not joined a swarm yet"
            self.stop_node("not joined to a swarm")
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
            log(f"node agent exited (code {self.proc.returncode})")
            self.proc = None
        if time.time() < self.next_search:
            return
        self.next_search = time.time() + self.REDISCOVER_S
        coord = self.discover()
        if not coord:
            self.state, self.reason = "not_joined", "This PC has not joined a swarm yet"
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
        if not self.joined():
            state, text = "not_joined", "Node: not joined yet"
        elif fresh and conn.get("state") == "connected":
            where = "over the internet" if conn.get("transport") == "mesh" else "on this network"
            kind = "chat-only" if conn.get("presence_only") else "GPU sharing"
            state, text = "connected", f"Node: connected {where} ({kind})"
        elif self.proc is not None and self.proc.poll() is None:
            state = "waiting_for_coordinator"
            text = "Node: waiting for a coordinator to come online"
            if conn.get("error"):
                text += f" ({conn['error']})"
        else:
            state, text = self.state, "Node: starting"
        return {"state": state, "text": text, "presence_only": self.presence_only(),
                "transport": conn.get("transport", ""), "path": conn.get("path", ""),
                "last_ok_at": conn.get("last_ok_at", 0), "error": conn.get("error", "")}

    def stop(self) -> None:
        self.stopping = True
        self.stop_node("quitting")


# ---------------------------------------------------------------- chat page
def start_portal(app_get: dict | None = None, app_post: dict | None = None) -> None:
    from http.server import ThreadingHTTPServer
    from swarmnet_core.portal import Portal, PortalConfig, make_handler
    cfg = PortalConfig(mesh_api="http://" + MESH_API, model="swarmnet",
                       local_api_token_file=data_dir() / "mesh" / "api_token",
                       page_html=(APP / "chat_page.html").read_text(encoding="utf-8"),
                       app_get=app_get, app_post=app_post)
    server = ThreadingHTTPServer(("127.0.0.1", PORTAL_PORT), make_handler(Portal(cfg)))
    threading.Thread(target=server.serve_forever, daemon=True, name="portal").start()
    log(f"chat page on {CHAT_URL}")


def edge_path() -> str | None:
    if not WIN:
        return None
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            p = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
            if p.exists():
                return str(p)
    return None


def open_window() -> None:
    """The chat in its own app window (Edge app mode), not a browser tab."""
    edge = edge_path()
    if edge:
        subprocess.Popen([edge, f"--app={CHAT_URL}", f"--user-data-dir={data_dir() / 'window'}",
                          "--no-first-run", "--no-default-browser-check", "--window-size=940,800"],
                         creationflags=subprocess.DETACHED_PROCESS if WIN else 0)
    else:
        webbrowser.open(CHAT_URL)


# ---------------------------------------------------------------- single instance
def claim_instance(on_message) -> socket.socket | None:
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
                        on_message(msg)
            except OSError:
                return

    threading.Thread(target=serve, daemon=True, name="instance").start()
    return s


def tell_running(msg: str) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", LOCK_PORT), timeout=2) as c:
            c.sendall(msg.encode())
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- app
class App:
    def __init__(self):
        self.mesh = MeshKeeper()
        self.gpu = GpuShare()
        self.icon = None
        from chat_update import Updater
        from swarmnet_core import __version__
        self.updater = Updater(APP, data_dir(), log, __version__)

    def update_view(self) -> dict:
        return self.updater.view()

    def node_view(self) -> dict:
        return self.gpu.status()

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
        log("quitting")
        self.gpu.stop()
        self.mesh.stop()
        if self.icon is not None:
            self.icon.stop()
        os._exit(0)

    def on_message(self, msg: str) -> None:
        if msg == "open":
            open_window()
        elif msg == "quit":
            self.quit()

    def run(self, background: bool) -> None:
        start_portal({"/api/app/update": self.update_view, "/api/app/node": self.node_view},
                     {"/api/app/update/restart": self.update_restart})
        self.updater.start()
        self.mesh.start()
        self.gpu.start()
        if not background:
            open_window()
        try:
            import pystray
            from PIL import Image
        except ImportError:
            log("no tray library; running without a tray icon")
            while True:
                time.sleep(3600)
        img = Image.open(CODE_ROOT / "assets" / "swarmnet.png")
        cfg = load_cfg()
        items = [pystray.MenuItem("Open SwarmNet Chat", lambda *_: open_window(), default=True)]
        if cfg.get("gpu_share"):
            items.append(pystray.MenuItem(
                lambda _: "Resume GPU sharing" if load_cfg().get("paused") else "Pause GPU sharing",
                self.toggle_pause))
        items.append(pystray.MenuItem(
            lambda _: f"Restart to update to {self.updater.view()['version']}",
            lambda *_: self.update_restart(), visible=lambda _: self.updater.view()["ready"]))
        items += [pystray.Menu.SEPARATOR, pystray.MenuItem("Quit SwarmNet Chat", self.quit)]
        self.icon = pystray.Icon("SwarmNetChat", img, "SwarmNet Chat", pystray.Menu(*items))
        self.icon.run()


def main() -> None:
    background = "--background" in sys.argv
    if "--quit" in sys.argv:
        tell_running("quit")
        return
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
    app.run(background)


if __name__ == "__main__":
    main()
