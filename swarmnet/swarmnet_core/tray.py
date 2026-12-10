#!/usr/bin/env python3
"""SwarmNet tray app: an icon by the clock showing this PC's state.

  green = working full speed · amber = working gently · grey = paused · red = offline
  click / "Open dashboard"  -> the dashboard in its own window, opened on this PC's view
  menu -> pause / resume mining, open logs, restart service, quit

Windows: runs in the project's .venv with pystray (SwarmNet.exe starts it).
Ubuntu:  runs with the system python3 and AppIndicator (the app-menu launcher starts it),
         so it needs only apt packages: python3-gi gir1.2-ayatanaappindicator3-0.1.

Standard library otherwise, so it never depends on the training libraries.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("SWARMNET_HOME", Path.home() / ".swarmnet"))
ASSETS = ROOT / "assets"
WIN = sys.platform == "win32"
PORT = 8478          # single-instance port: a second launch asks the first to open the dashboard
POLL_S = 3

LABEL = {"full": "Working — full speed", "gentle": "Working gently", "paused": "Paused",
         "offline": "Offline", "unknown": "Connecting…"}


# ---------------- config & coordinator ----------------
def load_config() -> dict:
    for name in ("app.json", "service.json"):
        try:
            return json.loads((HOME / name).read_text())
        except (OSError, ValueError):
            continue
    return {"coordinator": "http://127.0.0.1:8470", "name": socket.gethostname(), "role": "node"}


def api(base: str, path: str, body: dict | None = None, timeout: float = 4):
    req = urllib.request.Request(base.rstrip("/") + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class Model:
    """Polls the coordinator and keeps this PC's state."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base = cfg.get("coordinator") or "http://127.0.0.1:8470"
        self.name = cfg.get("name") or socket.gethostname()
        self.state = "unknown"
        self.reason = ""
        self.node: dict | None = None
        self.job = ""
        self.listeners: list = []

    def poll(self) -> None:
        try:
            s = api(self.base, "/api/state")
            n = next((x for x in s["nodes"] if x["name"] == self.name), None)
            self.node = n
            if n is None:
                self.state, self.reason = "offline", "this PC hasn't checked in"
            elif not n["online"]:
                self.state, self.reason = "offline", "service not running"
            else:
                th = n.get("throttle") or {}
                self.state, self.reason = th.get("state", "paused"), th.get("reason", "")
            j = s.get("job")
            if j and j["status"] in ("running", "halted"):
                m = (j.get("metrics") or [{}])[-1] if j.get("metrics") else {}
                self.job = f"{j['form']['model'].split('/')[-1]} · step {m.get('step', 0)}/{j['form']['steps']}"
            else:
                self.job = ""
        except Exception:
            self.state, self.reason, self.node = "offline", "dashboard not reachable", None
        for fn in self.listeners:
            try:
                fn()
            except Exception:
                pass

    def loop(self) -> None:
        me = Path(__file__)
        stamp = me.stat().st_mtime
        while True:
            self.poll()
            time.sleep(POLL_S)
            try:
                if me.stat().st_mtime > stamp + 1:
                    # SwarmNet was updated: start the new tray and quit this one.
                    args = [a for a in sys.argv[1:] if a != "--background"] + ["--background"]
                    flags = 0x00000008 if WIN else 0
                    subprocess.Popen([sys.executable, str(me), *args], creationflags=flags,
                                     start_new_session=not WIN, close_fds=True)
                    os._exit(0)
            except OSError:
                pass

    @property
    def tooltip(self) -> str:
        t = f"SwarmNet · {self.name}: {LABEL.get(self.state, self.state)}"
        if self.reason and self.state != "full":
            t += f" — {self.reason}"
        if self.job:
            t += f"\n{self.job}"
        return t[:127]

    @property
    def paused_by_owner(self) -> bool:
        return bool(self.node and (self.node.get("settings") or {}).get("paused"))

    def set_paused(self, paused: bool) -> None:
        if not self.node:
            return
        try:
            api(self.base, "/api/node/settings", {"node_id": self.node["node_id"], "settings": {"paused": paused}})
        except Exception:
            pass
        self.poll()


# ---------------- actions ----------------
def dashboard_url(m: Model) -> str:
    from urllib.parse import quote
    return f"{m.base}/?pc={quote(m.name)}"


def open_dashboard(m: Model) -> None:
    """Open in an app-style window (no tabs/address bar) when a Chromium browser exists."""
    url = dashboard_url(m)
    cands: list[list[str]] = []
    if WIN:
        pf = [os.environ.get(k, "") for k in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData")]
        for base in pf:
            for rel in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe",
                        r"BraveSoftware\Brave-Browser\Application\brave.exe"):
                p = Path(base) / rel
                if base and p.exists():
                    cands.append([str(p)])
    else:
        for exe in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
                    "microsoft-edge", "brave-browser", "vivaldi"):
            if shutil.which(exe):
                cands.append([exe])
    for c in cands:
        try:
            flags = subprocess.DETACHED_PROCESS if WIN else 0
            subprocess.Popen(c + [f"--app={url}", "--window-size=1320,900"], creationflags=flags,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=not WIN)
            return
        except OSError:
            continue
    webbrowser.open(url)


def open_logs() -> None:
    target = HOME / "logs" if WIN else HOME
    target.mkdir(parents=True, exist_ok=True)
    if WIN:
        os.startfile(str(target))  # type: ignore[attr-defined]
    elif shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(target)])


def restart_service(m: Model) -> None:
    if WIN:
        pidf = HOME / "service.pid"
        if pidf.exists():
            subprocess.run(["taskkill", "/PID", pidf.read_text().strip(), "/T", "/F"], capture_output=True)
            time.sleep(1)
        pyw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
        subprocess.Popen([str(pyw), str(ROOT / "swarmnet.py"), "service"], cwd=str(ROOT),
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        units = [u for u in ("swarmnet-coordinator", "swarmnet-node")
                 if subprocess.run(["systemctl", "--user", "is-enabled", f"{u}.service"],
                                   capture_output=True).returncode == 0]
        if units:
            subprocess.run(["systemctl", "--user", "restart", *[f"{u}.service" for u in units]])


def icon_path(state: str) -> Path:
    s = state if state in ("full", "gentle", "paused", "offline") else "app"
    return ASSETS / f"tray-{s}.png"


# ---------------- single instance ----------------
def claim_instance(on_message) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    for _ in range(20):
        try:
            sock.bind(("127.0.0.1", PORT))
            break
        except OSError:
            time.sleep(0.25)
    else:
        return False
    sock.listen(4)

    def serve():
        while True:
            try:
                conn, _ = sock.accept()
                msg = conn.recv(64).decode(errors="ignore").strip()
                conn.close()
                on_message(msg)
            except Exception:
                pass

    threading.Thread(target=serve, daemon=True).start()
    return True


def tell_running(msg: str) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=2) as c:
            c.sendall(msg.encode())
        return True
    except OSError:
        return False


# ---------------- backends ----------------
def run_windows(m: Model, open_first: bool) -> None:
    import pystray
    from PIL import Image

    images = {s: Image.open(icon_path(s)) for s in ("full", "gentle", "paused", "offline", "unknown")}

    def pause_text(_):
        return "Resume mining" if m.paused_by_owner else "Pause mining"

    menu = pystray.Menu(
        pystray.MenuItem("Open dashboard", lambda: open_dashboard(m), default=True),
        pystray.MenuItem(lambda _: m.tooltip.split("\n")[0], None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem(pause_text, lambda: m.set_paused(not m.paused_by_owner)),
        pystray.MenuItem("Open logs folder", lambda: open_logs()),
        pystray.MenuItem("Restart SwarmNet service", lambda: restart_service(m)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit tray icon", lambda icon: icon.stop()),
    )
    icon = pystray.Icon("SwarmNet", images["unknown"], "SwarmNet", menu)

    def update():
        icon.icon = images.get(m.state, images["unknown"])
        icon.title = m.tooltip
        try:
            icon.update_menu()
        except Exception:
            pass

    m.listeners.append(update)
    claim_instance(lambda msg: open_dashboard(m) if msg == "open" else os._exit(0) if msg == "quit" else None)
    threading.Thread(target=m.loop, daemon=True).start()
    if open_first:
        threading.Timer(0.5, lambda: open_dashboard(m)).start()
    icon.run()


def run_linux(m: Model, open_first: bool) -> None:
    import gi
    gi.require_version("Gtk", "3.0")
    try:
        gi.require_version("AyatanaAppIndicator3", "0.1")
        from gi.repository import AyatanaAppIndicator3 as AI
    except (ValueError, ImportError):
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator3 as AI
    from gi.repository import GLib, Gtk

    ind = AI.Indicator.new("swarmnet", str(icon_path("unknown")), AI.IndicatorCategory.APPLICATION_STATUS)
    ind.set_status(AI.IndicatorStatus.ACTIVE)
    ind.set_title("SwarmNet")

    menu = Gtk.Menu()
    status = Gtk.MenuItem(label="Connecting…")
    status.set_sensitive(False)
    job = Gtk.MenuItem(label="")
    job.set_sensitive(False)
    open_item = Gtk.MenuItem(label="Open dashboard")
    pause_item = Gtk.MenuItem(label="Pause mining")
    logs_item = Gtk.MenuItem(label="Open logs folder")
    restart_item = Gtk.MenuItem(label="Restart SwarmNet service")
    quit_item = Gtk.MenuItem(label="Quit tray icon")
    open_item.connect("activate", lambda *_: open_dashboard(m))
    pause_item.connect("activate", lambda *_: threading.Thread(
        target=m.set_paused, args=(not m.paused_by_owner,), daemon=True).start())
    logs_item.connect("activate", lambda *_: open_logs())
    restart_item.connect("activate", lambda *_: threading.Thread(target=restart_service, args=(m,), daemon=True).start())
    quit_item.connect("activate", lambda *_: Gtk.main_quit())
    for it in (open_item, status, job, Gtk.SeparatorMenuItem(), pause_item, logs_item, restart_item,
               Gtk.SeparatorMenuItem(), quit_item):
        menu.append(it)
    menu.show_all()
    job.hide()
    ind.set_menu(menu)
    ind.set_secondary_activate_target(open_item)     # middle-click opens the dashboard

    def update():
        def apply():
            ind.set_icon_full(str(icon_path(m.state)), LABEL.get(m.state, m.state))
            ind.set_title(m.tooltip.split("\n")[0])
            status.set_label(m.tooltip.split("\n")[0].replace("SwarmNet · ", ""))
            pause_item.set_label("Resume mining" if m.paused_by_owner else "Pause mining")
            job.set_label(m.job)
            job.set_visible(bool(m.job))
            return False
        GLib.idle_add(apply)

    m.listeners.append(update)
    claim_instance(lambda msg: GLib.idle_add(lambda: (open_dashboard(m), False)[1]) if msg == "open"
                   else os._exit(0) if msg == "quit" else None)
    threading.Thread(target=m.loop, daemon=True).start()
    if open_first:
        GLib.timeout_add(400, lambda: (open_dashboard(m), False)[1])
    Gtk.main()


def main() -> None:
    args = set(sys.argv[1:])
    open_first = "--background" not in args
    m = Model(load_config())
    if args & {"--pause", "--resume"}:          # launcher actions (Ubuntu app menu / Windows jump list)
        m.poll()
        m.set_paused("--pause" in args)
        return
    if tell_running("open" if open_first else "noop"):
        return                                   # already running: it opened the dashboard
    try:
        (run_windows if WIN else run_linux)(m, open_first)
    except ImportError as e:
        # No tray support available: still be useful and open the dashboard.
        print(f"SwarmNet tray unavailable ({e}); opening the dashboard instead.")
        if open_first:
            open_dashboard(m)


if __name__ == "__main__":
    main()
