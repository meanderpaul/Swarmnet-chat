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

# A one-file install must never execute Python source left beside the exe by an
# older source/zip install. These are the known program files from those
# layouts. Data, settings, conversations, identity, enrollment, checkpoints,
# GPU libraries, and unknown user files are deliberately not in this list.
STALE_PROGRAM_FILES = (
    "chat_app.py", "chat_installer.py", "chat_page.html", "chat_state.py",
    "chat_update.py", "chat_version.py", "chat_window.py", "onefile_main.py",
    "setup-chat.cmd", "swarmnet.py", "SwarmNetChat.cs", "SwarmNetChat.spec",
    "version_info.txt",
)
STALE_PROGRAM_DIRS = ("swarmnet_core", "__pycache__")
BUNDLED_MODULES = (
    "chat_app", "chat_installer", "chat_state", "chat_update", "chat_version",
    "chat_window", "onefile_main", "swarmnet_core",
)


def _resolved(path: Path | str) -> Path:
    try:
        return Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        return Path(path).expanduser().absolute()


def _same_or_child(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def isolate_bundled_imports(app: Path | None = None, *, force: bool = False) -> None:
    """Make bundled Chat modules win over stale side files.

    PyInstaller normally loads pure modules from the archive, but the install
    folder, current directory, and extracted fallback folder have all been
    added to sys.path by older launch paths. A stale chat_update.py in one of
    those folders caused the 0.10.3 on_state_change startup crash. Remove
    those unsafe roots, put the frozen resource root first, move the frozen
    importer ahead of the filesystem finder, and evict already-loaded bundled
    modules that came from outside the resource root.
    """
    if not FROZEN and not force:
        return
    resource = _resolved(RESOURCE)
    unsafe = {_resolved(Path.cwd()), _resolved(Path(sys.executable).parent)}
    if app is not None:
        unsafe.add(_resolved(app))
    gpu_roots = set()
    if app is not None:
        gpu_roots = {_resolved(app / "gpu-libs"),
                     _resolved(app / "python" / "Lib" / "site-packages"),
                     _resolved(app / ".venv" / "Lib" / "site-packages")}

    kept: list[str] = []
    for entry in sys.path:
        if not entry:
            continue
        root = _resolved(entry)
        if root == resource or root in gpu_roots:
            continue
        stale_root = root in unsafe or any(
            (root / name).exists()
            for name in ("chat_app.py", "chat_update.py", "onefile_main.py", "swarmnet_core")
        )
        # Site-packages is a library root, not a Chat source root. GPU roots
        # are appended by set_runtime_env after this isolation pass.
        if stale_root and "site-packages" not in root.parts:
            continue
        if entry not in kept:
            kept.append(entry)
    sys.path[:] = [str(resource)] + kept

    frozen_importers = [
        finder for finder in sys.meta_path
        if "frozenimporter" in type(finder).__name__.lower()
        or "pyinstaller" in type(finder).__module__.lower()
    ]
    if frozen_importers:
        sys.meta_path[:] = frozen_importers + [
            finder for finder in sys.meta_path if finder not in frozen_importers
        ]

    for name, module in list(sys.modules.items()):
        if name not in BUNDLED_MODULES and not name.startswith("swarmnet_core."):
            continue
        module_file = getattr(module, "__file__", None)
        if not module_file:
            continue
        if not _same_or_child(_resolved(module_file), resource):
            del sys.modules[name]


def quarantine_stale_program_files(app: Path) -> dict:
    """Move known stale program files out of a one-file install.

    Files are quarantined under data/quarantine with a manifest, never
    deleted, so a bad overlay can be inspected or rolled back manually.
    Unknown files and all user data stay where they are. A locked stale file
    is reported in the manifest and left in place; import isolation still
    prevents it from executing.
    """
    app.mkdir(parents=True, exist_ok=True)
    (app / "data").mkdir(parents=True, exist_ok=True)
    candidates = [app / name for name in STALE_PROGRAM_FILES]
    candidates += [app / name for name in STALE_PROGRAM_DIRS]
    present = [path for path in candidates if path.exists() or path.is_symlink()]
    result = {"moved": [], "failed": [], "quarantine": None}
    if not present:
        return result
    stamp = time.strftime("%Y%m%d-%H%M%S")
    quarantine = app / "data" / "quarantine" / f"stale-program-files-{stamp}-{os.getpid()}"
    suffix = 1
    while quarantine.exists():
        suffix += 1
        quarantine = app / "data" / "quarantine" / f"stale-program-files-{stamp}-{os.getpid()}-{suffix}"
    quarantine.mkdir(parents=True)
    result["quarantine"] = str(quarantine)
    for src in present:
        rel = src.relative_to(app)
        dst = quarantine / rel
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            result["moved"].append(rel.as_posix())
        except OSError as exc:
            result["failed"].append({"path": rel.as_posix(), "error": str(exc)})
    manifest = {
        "reason": "stale SwarmNet Chat program files quarantined by one-file clean overlay",
        "moved": result["moved"],
        "failed": result["failed"],
        "rollback": "Move listed paths back to the install folder only with Chat closed.",
    }
    (quarantine / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return result


def _rollback_quarantine(app: Path, result: dict) -> None:
    quarantine = result.get("quarantine")
    if not quarantine:
        return
    for rel in reversed(result.get("moved", [])):
        src = Path(quarantine) / rel
        dst = app / rel
        try:
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
        except OSError:
            pass


def app_dir(value: str | None = None) -> Path:
    return Path(value or os.environ.get("SWARMNET_CHAT_APP_DIR") or DEFAULT_APP)


def set_runtime_env(app: Path) -> None:
    isolate_bundled_imports(app)
    os.environ["SWARMNET_CHAT_APP_DIR"] = str(app)
    os.environ.setdefault("SWARMNET_HOME", str(app / "data"))
    gpu_paths = [str(p) for p in (app / "gpu-libs", app / "python" / "Lib" / "site-packages",
                                  app / ".venv" / "Lib" / "site-packages") if p.is_dir()]
    for p in gpu_paths:
        if p not in sys.path:
            sys.path.append(p)
    if gpu_paths:
        old = os.environ.get("PYTHONPATH", "")
        entries = [entry for entry in old.split(os.pathsep) if entry]
        for path in gpu_paths:
            if path not in entries:
                entries.append(path)
        os.environ["PYTHONPATH"] = os.pathsep.join(entries)


def require_isolation(launch: str) -> dict[str, str]:
    """Fail closed in CI; normal installs keep public auto-join behavior."""
    isolate_bundled_imports(app_dir())
    candidates = (RESOURCE,) if FROZEN else (
        RESOURCE, Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent / "swarmnet",
    )
    for p in candidates:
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


def extract_runtime(app: Path) -> dict:
    """Clean-overlay the few files that must live beside the executable.

    Known stale Chat program files are quarantined first. If copying the new
    runtime fails, quarantined files are rolled back where possible before
    the error is reported. User data and unknown files are preserved.
    """
    isolate_bundled_imports(app)
    app.mkdir(parents=True, exist_ok=True)
    (app / "bin").mkdir(exist_ok=True)
    (app / "assets").mkdir(exist_ok=True)
    (app / "data").mkdir(exist_ok=True)
    cleanup = quarantine_stale_program_files(app)
    try:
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
    except Exception:
        _rollback_quarantine(app, cleanup)
        raise
    return cleanup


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


def _powershell_text(script: str, timeout: int = 15) -> str:
    if sys.platform != "win32":
        return ""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script],
            capture_output=True, text=True, timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return result.stdout or ""
    except Exception:
        return ""


def _exe_dir_from_command(command: str) -> Path | None:
    command = (command or "").strip()
    if not command:
        return None
    if command.startswith('"'):
        end = command.find('"', 1)
        exe = command[1:end] if end > 1 else command.strip('"')
    else:
        exe = command.split()[0]
    path = Path(exe)
    return path.parent if path.name.lower() == "swarmnetchat.exe" else None


def known_install_locations(app: Path) -> list[Path]:
    """Find SwarmNet-owned install roots that can keep a broken build alive.

    Paul's 0.11.0 test proved clean overlay of the default install folder was
    not enough: manual uninstall was required. Plausible persistence paths are
    an old shortcut or Run entry pointing at an extracted fallback folder, a
    second install root, a still-running old tray/window process holding the
    single-instance port or exe lock, stale bytecode, and staged update files.
    Repair therefore checks the canonical app folder, the current exe folder,
    the working folder, the Run key, and the known SwarmNet Chat shortcuts.
    """
    candidates: list[Path] = [app, DEFAULT_APP, Path(sys.executable).resolve().parent, Path.cwd()]
    env_app = os.environ.get("SWARMNET_CHAT_APP_DIR")
    if env_app:
        candidates.append(Path(env_app))
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                value, _ = winreg.QueryValueEx(key, "SwarmNetChat")
                found = _exe_dir_from_command(str(value))
                if found:
                    candidates.append(found)
        except OSError:
            pass
        script = (
            "$sh = New-Object -ComObject WScript.Shell; "
            "$dirs = @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop')); "
            "foreach ($d in $dirs) { $p = Join-Path $d 'SwarmNet Chat.lnk'; "
            "if (Test-Path $p) { $l = $sh.CreateShortcut($p); Write-Output $l.TargetPath } }"
        )
        for line in _powershell_text(script).splitlines():
            found = _exe_dir_from_command(line.strip())
            if found:
                candidates.append(found)
    locations: list[Path] = []
    seen: set[str] = set()
    resource = _resolved(RESOURCE)
    for candidate in candidates:
        try:
            root = _resolved(candidate)
        except Exception:
            continue
        key = str(root).lower()
        if key in seen or root == resource or "_mei" in root.name.lower():
            continue
        # Only repair folders that look like SwarmNet Chat roots. This avoids
        # touching a random current directory that happens to contain a file
        # with a similar name.
        markers = ("SwarmNetChat.exe", "chat_update.py", "chat_app.py", "data", "build-flavor.txt")
        if root != _resolved(app) and not any((root / marker).exists() for marker in markers):
            continue
        seen.add(key)
        locations.append(root)
    return locations


def stop_owned_processes(locations: list[Path]) -> dict:
    """Stop only SwarmNet-owned processes before repair or exe replacement."""
    report = {"quit_port": quit_running(timeout=5), "killed": []}
    if sys.platform != "win32":
        return report
    current = os.getpid()
    pids: set[int] = set()
    for root in locations:
        pid_file = root / "data" / "app.pid"
        try:
            pid = int(pid_file.read_text().strip())
            if pid != current:
                pids.add(pid)
        except (OSError, ValueError):
            pass
    roots = [str(root).replace("'", "''") for root in locations]
    root_checks = " -or ".join(
        f"($_.ExecutablePath -and $_.ExecutablePath.StartsWith('{root}', [System.StringComparison]::OrdinalIgnoreCase)) -or ($_.CommandLine -and $_.CommandLine.IndexOf('{root}', [System.StringComparison]::OrdinalIgnoreCase) -ge 0)"
        for root in roots
    ) or "$false"
    script = (
        "Get-CimInstance Win32_Process | Where-Object { "
        "$_.Name -in @('SwarmNetChat.exe','swarmnet-mesh.exe','pythonw.exe','python.exe') -and "
        f"({root_checks}) }} | ForEach-Object {{ \"$($_.ProcessId)|$($_.ParentProcessId)|$($_.ExecutablePath)\" }}"
    )
    current_exe = str(_resolved(sys.executable)).lower() if FROZEN else ""
    for line in _powershell_text(script).splitlines():
        parts = line.strip().split("|", 2)
        try:
            pid = int(parts[0])
        except (ValueError, IndexError):
            continue
        exe_path = parts[2].strip().lower() if len(parts) > 2 else ""
        # PyInstaller one-file runs a bootloader parent with the same exe
        # path as this process. Never taskkill that parent tree, or repair
        # kills the installer itself. The quit port above stops an old
        # same-path tray cleanly; a different-path old build is killed here.
        if pid != current and exe_path != current_exe:
            pids.add(pid)
    for pid in sorted(pids):
        try:
            result = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True, text=True, timeout=15,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            if result.returncode == 0:
                report["killed"].append(pid)
        except Exception:
            pass
    if pids:
        time.sleep(1)
    return report


def _force_quarantine_leftovers(root: Path) -> list[str]:
    moved: list[str] = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    quarantine = root / "data" / "quarantine" / f"forced-stale-{stamp}-{os.getpid()}"
    for name in (*STALE_PROGRAM_FILES, *STALE_PROGRAM_DIRS):
        src = root / name
        if not src.exists() and not src.is_symlink():
            continue
        try:
            quarantine.mkdir(parents=True, exist_ok=True)
            dst = quarantine / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append(name)
        except OSError:
            try:
                src.rename(src.with_name(src.name + f".stale-{os.getpid()}"))
                moved.append(name)
            except OSError:
                pass
    return moved


def repair_known_installs(app: Path) -> dict:
    """Repair broken installs before importing Chat modules from disk.

    This runs in the one-file entry point, before chat_app/chat_window import.
    It stops SwarmNet-owned processes, quarantines stale program files and
    bytecode in every known install root, removes staged update executables
    that could relaunch an old build, and verifies no stale chat_update.py is
    left beside an executable. Conversations, settings, identity, enrollment,
    checkpoints, GPU libraries, and unknown files are preserved.
    """
    locations = known_install_locations(app)
    report = {"locations": [str(p) for p in locations],
              "processes": stop_owned_processes(locations), "roots": []}
    current_exe = _resolved(sys.executable) if FROZEN else None
    for root in locations:
        root.mkdir(parents=True, exist_ok=True)
        cleanup = quarantine_stale_program_files(root)
        forced = _force_quarantine_leftovers(root)
        staged = []
        for name in ("SwarmNetChat.update-staged.exe", "SwarmNetChat.new.exe",
                     "SwarmNetChat.update.tmp.exe"):
            path = root / name
            if path.exists() and _resolved(path) != current_exe:
                try:
                    quarantine = root / "data" / "quarantine" / f"staged-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
                    quarantine.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(quarantine / name))
                    staged.append(name)
                except OSError:
                    pass
        remaining = [name for name in (*STALE_PROGRAM_FILES, *STALE_PROGRAM_DIRS)
                     if (root / name).exists() or (root / name).is_symlink()]
        report["roots"].append({"root": str(root), "moved": cleanup["moved"],
                                "forced": forced, "staged": staged,
                                "failed": cleanup["failed"], "remaining": remaining})
    return report


def replace_exe_with_current(target: Path) -> None:
    current = Path(sys.executable).resolve()
    if not FROZEN or current == target.resolve():
        return
    tmp = target.parent / "SwarmNetChat.new.exe"
    shutil.copy2(current, tmp)
    for attempt in range(30):
        try:
            tmp.replace(target)
            return
        except OSError:
            if attempt == 10 and target.exists():
                # Windows often allows renaming a running executable even when
                # replacing it is locked. Move the old build aside, then put
                # the new build at the canonical path.
                old = target.with_name(f"SwarmNetChat.old-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.exe")
                try:
                    target.rename(old)
                except OSError:
                    pass
            time.sleep(1)
    raise OSError(f"could not replace locked SwarmNetChat.exe at {target}")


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
    repair_known_installs(app)
    app.mkdir(parents=True, exist_ok=True)
    target = app / "SwarmNetChat.exe"
    replace_exe_with_current(target)
    extract_runtime(app)
    set_runtime_env(app)
    gpu_share = False if no_gpu else install_gpu(app)
    write_config(app, gpu_share)
    join_swarm(app)
    if make_firewall:
        firewall(app)
    existing_shortcut = False
    if sys.platform == 'win32':
        existing_shortcut = bool(_powershell_text("$dirs=@([Environment]::GetFolderPath('Programs'),[Environment]::GetFolderPath('Desktop')); foreach($d in $dirs){ if(Test-Path (Join-Path $d 'SwarmNet Chat.lnk')){ Write-Output 'yes' } }").strip())
    if make_shortcuts or existing_shortcut:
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
    cleanup = extract_runtime(app)
    checks = {"stale_program_files_quarantined": cleanup["moved"],
              "stale_program_files_failed": cleanup["failed"]}
    from chat_version import CHAT_VERSION
    checks["version"] = CHAT_VERSION
    import inspect
    from chat_update import Updater
    checks["updater_on_state_change"] = "on_state_change" in inspect.signature(Updater).parameters
    checks["flavor"] = (app / "build-flavor.txt").read_text().strip()
    mesh = app / "bin" / "swarmnet-mesh.exe"
    checks["mesh_exists"] = mesh.exists()
    checks["mesh_version"] = subprocess.run([str(mesh), "version"], capture_output=True, text=True,
                                            timeout=20).stdout.strip() if mesh.exists() else ""
    import tkinter as tk
    root = tk.Tk(); root.withdraw(); root.update_idletasks(); root.destroy()
    checks["tk"] = True
    from PyQt6.QtWebEngineWidgets import QWebEngineView  # noqa: F401
    from PyQt6.QtWebEngineCore import QWebEnginePage  # noqa: F401
    checks["pyqt_webengine"] = True
    page_text = resource('chat_page.html').read_text(encoding='utf-8') if resource('chat_page.html').exists() else ''
    checks["drawer"] = all(marker in page_text for marker in ('menuButton','drawer','conversationList','drawerDetails'))
    checks["repair"] = callable(repair_known_installs)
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
          and checks["updater_on_state_change"] and checks.get("pyqt_webengine")
          and checks.get("drawer") and checks.get("repair")
          and checks["ci_isolated"] is not False)
    print(json.dumps({"ok": ok, "checks": checks}, indent=1))
    return 0 if ok else 1


def apply_update(target: Path, open_window: bool = False) -> int:
    """Run from the staged new exe: replace the installed exe, then launch it."""
    time.sleep(4)
    app = target.parent
    repair_known_installs(app)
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


def report_startup_failure(app: Path, exc: BaseException, *, background: bool = False) -> int:
    """Log startup failures and show a recoverable message, not a raw traceback."""
    log_path = app / "data" / "logs" / "app.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n==== {time.ctime()} SwarmNet Chat startup failed ====\n")
            f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    except OSError:
        pass
    if not background:
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk(); root.withdraw()
            messagebox.showerror(
                "SwarmNet Chat could not start",
                "SwarmNet Chat hit a startup problem and did not open. "
                "Your conversations and settings were not deleted.\n\n"
                "Run the newest SwarmNetChat.exe once to repair the install. "
                f"If it happens again, send this log:\n{log_path}")
            root.destroy()
        except Exception:
            pass
    return 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Internal modes first: their arguments belong to the child program.
    if argv[:1] in (["--window"], ["--window-smoke"]):
        install_dir = argv[argv.index("--install-dir") + 1] if "--install-dir" in argv[:-1] else None
        set_runtime_env(app_dir(install_dir))
        import chat_window
        return chat_window.main(smoke=argv[0] == "--window-smoke")
    if argv[:1] == ["--node"]:
        set_runtime_env(app_dir())
        require_isolation("SwarmNet Chat node smoke")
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
        isolate_bundled_imports(app_dir())
        from pip._internal.cli.main import main as pip_main
        return int(pip_main(argv[1:]) or 0)
    if argv[:1] == ["--apply-update"]:
        isolate_bundled_imports(Path(argv[1]).parent)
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
    app = app_dir(a.install_dir)
    isolate_bundled_imports(app)
    try:
        if not a.quit and not a.self_test and not a.uninstall:
            require_isolation("SwarmNet Chat background" if a.background else "SwarmNet Chat")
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
    except Exception as exc:
        if a.self_test:
            raise
        return report_startup_failure(app, exc, background=a.background)


if __name__ == "__main__":
    raise SystemExit(main())
