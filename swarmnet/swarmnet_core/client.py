"""One-command SwarmNet client for trying a model through libp2p.

The chat page still binds only to this PC's localhost. Remote access happens
underneath it: the local mesh process proves swarm membership and routes the
request to an authorized model provider without identifying that provider.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from .portal import PortalConfig, serve as serve_portal
from .test_isolation import isolated_child_env, require_ci_isolation


def mesh_executable(root: Path | None = None) -> Path:
    base = root or Path(__file__).resolve().parent.parent
    return base / "bin" / ("swarmnet-mesh.exe" if sys.platform == "win32" else "swarmnet-mesh")


def mesh_api_ready(mesh_api: str = "http://127.0.0.1:8472") -> bool:
    token_path = Path.home() / ".swarmnet" / "mesh" / "api_token"
    try:
        token = token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    req = urllib.request.Request(
        mesh_api.rstrip("/") + "/model/status",
        headers={"X-SwarmNet-Token": token},
    )
    try:
        with urllib.request.urlopen(req, timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def run_client(invite: str | None = None, port: int = 8471, model: str = "swarmnet",
               open_browser: bool = True) -> None:
    require_ci_isolation(launch="SwarmNet client mesh")
    exe = mesh_executable()
    if not exe.exists():
        raise SystemExit("The SwarmNet mesh is not built yet. Run setup again, then retry.")

    # One open swarm, no invite code. The optional argument is accepted only so older scripts keep
    # working; the mesh ignores any old private key and keeps only relay/bootstrap addresses.
    cmd = [str(exe), "join"] + ([invite] if invite else [])
    result = subprocess.run(cmd, check=False, env=isolated_child_env(launch="SwarmNet client join"))
    if result.returncode != 0:
        raise SystemExit("SwarmNet could not prepare the mesh on this PC.")

    mesh_process = None
    if not mesh_api_ready():
        print("Starting the SwarmNet libp2p client...")
        mesh_process = subprocess.Popen([str(exe), "run"], env=isolated_child_env(launch="SwarmNet client mesh"))
        for _ in range(120):            # up to a minute; Windows can be slow to start it
            if mesh_api_ready():
                break
            if mesh_process.poll() is not None:
                raise SystemExit("The SwarmNet mesh stopped before it was ready.")
            time.sleep(0.5)
        else:
            mesh_process.terminate()
            raise SystemExit("The SwarmNet mesh did not become ready.")

    url = f"http://127.0.0.1:{port}"
    print(f"SwarmNet chat is available on this PC at {url}")
    print("The model connection travels through libp2p. Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        serve_portal("127.0.0.1", port, PortalConfig(model=model))
    finally:
        if mesh_process is not None and mesh_process.poll() is None:
            mesh_process.terminate()
            try:
                mesh_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                mesh_process.kill()
