"""One-file SwarmNet Chat entry point.

The downloaded SwarmNetChat.exe installs itself for the current user, then the
installed copy runs the chat app. Internal modes let the same executable act as
the native window, node agent, trainer/serving module runner, pip runner, and
update applier, so no separate Python installation is needed.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

FROZEN = bool(getattr(sys, "frozen", False))
RESOURCE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
DEFAULT_APP = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "SwarmNetChat"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
FW_RULES = ("SwarmNet Chat (training link)", "SwarmNet Chat (mesh)")
TORCH_CUDA = [(13, 0, "cu130"), (12, 8, "cu128"), (12, 6, "cu126"), (12, 4, "cu124"),
              (12, 1, "cu121"), (11, 8, "cu118")]


def app_dir(value: str | None = None) -> Path:
    return Path(value or os.environ.get("SWARMNET_CHAT_APP_DIR") or DEFAULT_APP)


def set_runtime_env(app: Path) -> None:
    os.environ["SWARMNET_CHAT_APP_DIR"] = str(app)
    os.environ.setdefault("SWARMNET_HOME", str(app / "data"))
    gpu_paths = [str(p) for p in (app / "gpu-libs", app / "python" / "Lib" / "site-packages",
                                  app / ".venv" / "Lib" / "site-packages") if p.is_dir()]
    for p in gpu_paths:
        if p not in sys.path:
            sys.path.append(p)
    if gpu_paths:
        old = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = os.pathsep.join(gpu_paths + ([old] if old else []))


def require_isolation(launch: str) -> dict[str, str]:
    """Fail closed in CI; normal installs keep public auto-join behavior."""
    for p in (RESOURCE, Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent / "swarmnet"):
        if (p / "swarmnet_core").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from swarmnet_core.test_isolation import isolated_child_env
    return isolated_child_env(launch=launch)


def resource(name: str) -> Path:
    return RESOURCE / name


def _copy_runtime_file(src: Path, dst: Path) -> None:
    """Copy a side file unless the running app already has the same bytes.

    A second launch, including --quit, must not try to overwrite the mesh
    executable while the background app is running it. Windows locks that
    file; the old unconditional copy could make the control command fail
    before it ever sent quit. If bytes differ but the destination is locked,
    leave the running copy alone: install/update stops Chat first, then the
    next launch can replace it.
    """
    try:
        if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.read_bytes() == src.read_bytes():
            return
        shutil.copy2(src, dst)
    except PermissionError:
        if not dst.exists():
            raise


def extract_runtime(app: Path) -> None:
    """Install only the few files that must live beside the executable."""
    app.mkdir(parents=True, exist_ok=True)
    (app / "bin").mkdir(exist_ok=True)
    (app / "assets").mkdir(exist_ok=True)
    (app / "data").mkdir(exist_ok=True)
    mesh_src = resource("bin/swarmnet-mesh.exe")
    if mesh_src.exists():
        _copy_runtime_file(mesh_src, app / "bin" / "swarmnet-mesh.exe")
    for name in ("swarmnet.ico", "swarmnet.png"):
        src = resource(f"assets/{name}")
        if src.exists():
            _copy_runtime_file(src, app / "assets" / name)
    for name in ("requirements-node.txt", "requirements-node-amd.txt"):
        src = resource(name)
        if src.exists():
            _copy_runtime_file(src, app / name)
    (app / "build-flavor.txt").write_text("chat\n", encoding="utf-8")
    for rel in ("swarmnet_core/dashboard.html", "swarmnet_core/coordinator.py", "swarmnet_core/panel.py"):
        (app / rel).unlink(missing_ok=True)


def stop_running(app: Path) -> None:
    quit_running(timeout=5)
    pid = app / "data" / "app.pid"
    if pid.exists() and sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", pid.read_text().strip(), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0, timeout=10)


def quit_running(timeout: float = 15) -> int:
    """Send quit without extracting runtime files or importing the app.

    Returns 0 when no Chat is running or the single-instance port closes.
    The wait proves background cleanup finished instead of merely proving
    that a socket accepted the word quit.
    """
    try:
        with socket.create_connection(("127.0.0.1", 8489), timeout=2) as c:
            c.sendall(b"quit")
            c.shutdown(socket.SHUT_WR)
            c.settimeout(0.5)
            try:
                c.recv(16)
            except OSError:
                pass
    except OSError:
        return 0
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", 8489), timeout=0.5):
                pass
        except OSError:
            return 0
        time.sleep(0.25)
    return 1


def shortcuts(app: Path) -> None:
    if sys.platform != "win32":
        return
    exe = app / "SwarmNetChat.exe"
    icon = app / "assets" / "swarmnet.ico"
    ps = ("$sh = New-Object -ComObject WScript.Shell; "
          "$dirs = @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop')); "
          "foreach ($d in $dirs) { $l = $sh.CreateShortcut((Join-Path $d 'SwarmNet Chat.lnk')); "
          f"$l.TargetPath = '{exe}'; $l.Arguments = ''; $l.WorkingDirectory = '{app}'; "
          f"$l.IconLocation = '{icon}'; $l.Description = 'Chat with the SwarmNet model'; $l.Save() }}")
    subprocess.run(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "SwarmNetChat", 0, winreg.REG_SZ, f'"{exe}" --background')


def firewall(app: Path) -> None:
    if sys.platform != "win32":
        return
    exe = app / "SwarmNetChat.exe"
    mesh = app / "bin" / "swarmnet-mesh.exe"
    rules = [f'netsh advfirewall firewall delete rule name="{n}"' for n in FW_RULES]
    rules.append(f'netsh advfirewall firewall add rule name="{FW_RULES[0]}" dir=in action=allow '
                 f'program="{exe}" enable=yes profile=any remoteip=localsubnet,100.64.0.0/10')
    rules.append(f'netsh advfirewall firewall add rule name="{FW_RULES[1]}" dir=in action=allow '
                 f'program="{mesh}" enable=yes profile=any')
    ps = "Start-Process cmd -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList '/c " + " & ".join(rules) + "'"
    subprocess.run(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)


def nvidia() -> tuple[str, tuple[int, int] | None]:
    smi = shutil.which("nvidia-smi")
    if not smi and sys.platform == "win32":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        smi = str(cand) if cand.exists() else None
    if not smi:
        return "", None
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0).stdout
        name = subprocess.run([smi, "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0).stdout.strip().splitlines()
        import re
        m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
        return (name[0] if name else "NVIDIA GPU"), ((int(m.group(1)), int(m.group(2))) if m else None)
    except Exception:
        return "", None


def torch_works(app: Path) -> bool:
    set_runtime_env(app)
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def pip_install(app: Path, args: list[str], log) -> bool:
    target = app / "gpu-libs"
    target.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "--pip", "install", "--upgrade", "--target", str(target)] + args
    log("Installing GPU libraries. This can download a few GB once.")
    with open(app / "data" / "gpu-install.log", "ab") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    return r.returncode == 0


def install_gpu(app: Path, log=lambda m: None) -> bool:
    if torch_works(app):
        return True
    _name, cuda = nvidia()
    if not cuda:
        return False
    for major, minor, tag in TORCH_CUDA:
        if (major, minor) > cuda:
            continue
        if pip_install(app, ["torch", "--index-url", f"https://download.pytorch.org/whl/{tag}"], log) and torch_works(app):
            break
    else:
        return False
    req = app / "requirements-node.txt"
    return pip_install(app, ["-r", str(req)], log) if req.exists() else True


def write_config(app: Path, gpu_share: bool) -> None:
    data = app / "data"
    data.mkdir(parents=True, exist_ok=True)
    p = data / "chat.json"
    try:
        cfg = json.loads(p.read_text())
    except (OSError, ValueError):
        cfg = {}
    cfg["gpu_share"] = bool(gpu_share)
    cfg.setdefault("paused", False)
    p.write_text(json.dumps(cfg, indent=1))
    set_runtime_env(app)
    from swarmnet_core.meshlink import write_internet
    write_internet(data, link=bool(gpu_share))


def join_swarm(app: Path) -> None:
    mesh = app / "bin" / "swarmnet-mesh.exe"
    if mesh.exists():
        env = dict(require_isolation("SwarmNet Chat installer join"), SWARMNET_HOME=str(app / "data"))
        subprocess.run([str(mesh), "join"], env=env, capture_output=True, text=True,
                       creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)


def confirm_install() -> bool:
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk(); root.withdraw()
        ok = messagebox.askyesno(
            "Install SwarmNet Chat",
            "SwarmNet Chat lets you chat with the SwarmNet model.\n\n"
            "It also shares this PC's spare graphics card with SwarmNet by default. "
            "It steps aside for games and heavy use, stops on battery, and can be paused "
            "from the tray icon. The PC answering a chat can read that message.\n\n"
            "Install for this Windows user now? No invite code is needed.")
        root.destroy()
        return bool(ok)
    except Exception:
        return True


def install(app: Path, yes=False, no_gpu=False, launch=True, make_shortcuts=True, make_firewall=True) -> int:
    require_isolation("SwarmNet Chat installer smoke")
    if not yes and not confirm_install():
        return 1
    stop_running(app)
    app.mkdir(parents=True, exist_ok=True)
    target = app / "SwarmNetChat.exe"
    current = Path(sys.executable).resolve()
    if FROZEN and current != target.resolve():
        tmp = app / "SwarmNetChat.new.exe"
        shutil.copy2(current, tmp)
        tmp.replace(target)
    extract_runtime(app)
    set_runtime_env(app)
    gpu_share = False if no_gpu else install_gpu(app)
    write_config(app, gpu_share)
    join_swarm(app)
    if make_firewall:
        firewall(app)
    if make_shortcuts:
        shortcuts(app)
    if launch and FROZEN:
        subprocess.Popen([str(target)], cwd=str(app), env=dict(require_isolation("SwarmNet Chat installer launch"), SWARMNET_CHAT_APP_DIR=str(app)),
                         creationflags=(subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else 0)
    return 0


def uninstall(app: Path, yes=False) -> int:
    if not yes:
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk(); root.withdraw()
            ok = messagebox.askyesno("Remove SwarmNet Chat", "Remove SwarmNet Chat from this PC?")
            root.destroy()
            if not ok:
                return 1
        except Exception:
            pass
    stop_running(app)
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
                winreg.DeleteValue(k, "SwarmNetChat")
        except OSError:
            pass
        ps = ("foreach ($d in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) "
              "{ Remove-Item (Join-Path $d 'SwarmNet Chat.lnk') -ErrorAction SilentlyContinue }")
        subprocess.run(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    shutil.rmtree(app, ignore_errors=True)
    return 0


def self_test(app: Path) -> int:
    set_runtime_env(app)
    extract_runtime(app)
    checks = {}
    from chat_version import CHAT_VERSION
    checks["version"] = CHAT_VERSION
    checks["flavor"] = (app / "build-flavor.txt").read_text().strip()
    mesh = app / "bin" / "swarmnet-mesh.exe"
    checks["mesh_exists"] = mesh.exists()
    checks["mesh_version"] = subprocess.run([str(mesh), "version"], capture_output=True, text=True,
                                            timeout=20).stdout.strip() if mesh.exists() else ""
    import tkinter as tk
    root = tk.Tk(); root.withdraw(); root.update_idletasks(); root.destroy()
    checks["tk"] = True
    import pystray  # noqa: F401
    import PIL  # noqa: F401
    import numpy  # noqa: F401
    import swarmnet_core.portal  # noqa: F401
    import swarmnet_core.adapter  # noqa: F401
    checks["imports"] = True
    from swarmnet_core.test_isolation import isolation_enabled, is_ci
    checks["ci_isolated"] = isolation_enabled() if is_ci() else None
    checks["page"] = (resource("chat_page.html").exists() or (app / "chat_page.html").exists())
    checks["desktop_files"] = [str(p) for p in RESOURCE.rglob("*")
                               if p.name in ("dashboard.html", "coordinator.py", "panel.py")]
    ok = (checks["flavor"] == "chat" and checks["mesh_exists"] and checks["tk"]
          and checks["imports"] and checks["page"] and not checks["desktop_files"]
          and checks["ci_isolated"] is not False)
    print(json.dumps({"ok": ok, "checks": checks}, indent=1))
    return 0 if ok else 1


def apply_update(target: Path, open_window: bool = False) -> int:
    """Run from the staged new exe: replace the installed exe, then launch it."""
    time.sleep(4)
    app = target.parent
    stop_running(app)
    current = Path(sys.executable).resolve()
    for _ in range(60):
        try:
            tmp = app / "SwarmNetChat.update.tmp.exe"
            shutil.copy2(current, tmp)
            tmp.replace(target)
            break
        except OSError:
            time.sleep(1)
    extract_runtime(app)
    subprocess.Popen([str(target)] + ([] if open_window else ["--background"]), cwd=str(app),
                     env=dict(require_isolation("SwarmNet Chat update relaunch"), SWARMNET_CHAT_APP_DIR=str(app)),
                     creationflags=(subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else 0)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Internal modes first: their arguments belong to the child program.
    if argv[:1] in (["--window"], ["--window-smoke"]):
        install_dir = argv[argv.index("--install-dir") + 1] if "--install-dir" in argv[:-1] else None
        set_runtime_env(app_dir(install_dir))
        import chat_window
        return chat_window.main(smoke=argv[0] == "--window-smoke")
    if argv[:1] == ["--node"]:
        require_isolation("SwarmNet Chat node smoke")
        set_runtime_env(app_dir())
        from swarmnet_core.node import Node
        ap = argparse.ArgumentParser(); ap.add_argument("--coordinator", required=True)
        ap.add_argument("--mesh-link", action="store_true"); ap.add_argument("--name", default=socket.gethostname())
        a = ap.parse_args(argv[1:])
        try:
            Node(a.coordinator, a.name, 0, False, 8.0, mesh_link=a.mesh_link).run()
        except Exception:
            traceback.print_exc()
            return 1
        return 0
    if argv[:1] == ["--run-module"]:
        set_runtime_env(app_dir())
        sys.argv = [argv[1]] + argv[2:]
        runpy.run_module(argv[1], run_name="__main__")
        return 0
    if argv[:1] == ["--serve-model"]:
        set_runtime_env(app_dir())
        from swarmnet_core.inference import InferenceConfig, serve
        ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True)
        ap.add_argument("--adapter"); ap.add_argument("--served-name", default="swarmnet")
        ap.add_argument("--port", type=int, default=11435); ap.add_argument("--preload", action="store_true")
        ap.add_argument("--system-prompt-file")
        a = ap.parse_args(argv[1:])
        serve("127.0.0.1", a.port, InferenceConfig(model=a.model, adapter=a.adapter,
              served_name=a.served_name, system_prompt_file=a.system_prompt_file))
        return 0
    if argv[:1] == ["--pip"]:
        from pip._internal.cli.main import main as pip_main
        return int(pip_main(argv[1:]) or 0)
    if argv[:1] == ["--apply-update"]:
        return apply_update(Path(argv[1]), open_window="--open" in argv[2:])

    ap = argparse.ArgumentParser(prog="SwarmNetChat")
    ap.add_argument("--background", action="store_true")
    ap.add_argument("--quit", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--no-launch", action="store_true")
    ap.add_argument("--no-shortcuts", action="store_true")
    ap.add_argument("--no-firewall", action="store_true")
    ap.add_argument("--install-dir")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if not a.quit and not a.self_test and not a.uninstall:
        require_isolation("SwarmNet Chat background" if a.background else "SwarmNet Chat")
    app = app_dir(a.install_dir)
    if a.self_test:
        return self_test(app)
    if a.uninstall:
        return uninstall(app, a.yes)
    if a.quit:
        return quit_running()
    installed_exe = app / "SwarmNetChat.exe"
    running_installed = FROZEN and Path(sys.executable).resolve() == installed_exe.resolve()
    if a.install or (FROZEN and not running_installed and not a.background and not a.quit):
        return install(app, yes=a.yes, no_gpu=a.no_gpu, launch=not a.no_launch,
                       make_shortcuts=not a.no_shortcuts, make_firewall=not a.no_firewall)
    set_runtime_env(app)
    extract_runtime(app)
    import chat_app
    sys.argv = [sys.argv[0]] + (["--background"] if a.background else []) + (["--quit"] if a.quit else [])
    chat_app.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
