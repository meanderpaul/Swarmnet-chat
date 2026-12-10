"""Background supervisor used on Windows (Ubuntu uses systemd instead).

Started at logon (HKCU ...\\Run) with pythonw, so there's no console window. Reads
~/.swarmnet/service.json, runs the coordinator and/or node agent as hidden child
processes, restarts them if they exit, and writes logs to ~/.swarmnet/logs/.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .test_isolation import isolated_child_env, require_ci_isolation

HOME = Path(os.environ.get("SWARMNET_HOME", Path.home() / ".swarmnet"))
CONFIG = HOME / "service.json"
LOCK_PORT = 8479          # one supervisor per PC


def run() -> None:
    require_ci_isolation(launch="SwarmNet background service")
    lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        lock.bind(("127.0.0.1", LOCK_PORT))
        lock.listen(1)
    except OSError:
        return            # already running
    cfg = json.loads(CONFIG.read_text())
    (HOME / "logs").mkdir(parents=True, exist_ok=True)
    (HOME / "service.pid").write_text(str(os.getpid()))
    root = Path(__file__).resolve().parent.parent
    py = sys.executable
    if py.lower().endswith("pythonw.exe"):
        py = py[:-len("pythonw.exe")] + "python.exe"     # children are hidden via CREATE_NO_WINDOW
    cmds = {}
    if cfg["role"] in ("coordinator", "both"):
        cmds["coordinator"] = [py, "-u", str(root / "swarmnet.py"), "coordinator"]
    if cfg["role"] in ("node", "both"):
        cmds["node"] = [py, "-u", str(root / "swarmnet.py"), "node",
                        "--coordinator", cfg["coordinator"], "--name", cfg["name"]]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    procs: dict[str, subprocess.Popen] = {}
    last_start: dict[str, float] = {}
    while True:
        for name, cmd in cmds.items():
            p = procs.get(name)
            if p is None or p.poll() is not None:
                if time.time() - last_start.get(name, 0) < 5:
                    continue
                log = open(HOME / "logs" / f"{name}.log", "ab")
                log.write(f"\n==== {time.ctime()} starting {name} ====\n".encode())
                log.flush()
                procs[name] = subprocess.Popen(cmd, cwd=str(root), env=isolated_child_env(launch=f"SwarmNet {name} service"), stdout=log, stderr=subprocess.STDOUT,
                                               creationflags=flags)
                last_start[name] = time.time()
        time.sleep(2)
