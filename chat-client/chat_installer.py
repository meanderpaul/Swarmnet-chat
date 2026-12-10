"""Installer for SwarmNet Chat (Windows). Run it through setup-chat.cmd.

  setup-chat.cmd                     install or update
  setup-chat.cmd --no-gpu            chat only, never share the GPU

There is one open SwarmNet swarm and no invite code. A fresh PC joins automatically.
  setup-chat.cmd --uninstall         remove SwarmNet Chat

Installs for the current user (no admin needed except one firewall prompt) into
%LOCALAPPDATA%\\SwarmNetChat, separate from the full SwarmNet build:
  * a copy of the SwarmNet code it needs, the chat page and chat_app.py
  * the mesh program (built from ../swarmnet/mesh, or reused if current)
  * a Python environment: the tray library, plus PyTorch and the training libraries when
    the PC has an NVIDIA GPU (that is what GPU sharing runs on)
  * SwarmNetChat.exe, Start menu and desktop shortcuts, and a start-at-logon entry
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Two ways to run this: from the repo (chat-client/ next to swarmnet/), or from the ready-made
# download, where everything sits in one folder with its own Python in python/.
PACKAGED = (HERE / "python" / "python.exe").exists() and (HERE / "swarmnet_core").is_dir()
REPO_SWARMNET = HERE if PACKAGED else HERE.parent / "swarmnet"
sys.path.insert(0, str(REPO_SWARMNET))
from swarmnet_core import installer as base  # noqa: E402  (shared helpers: torch, Go, mesh build)
from swarmnet_core.installer import step, ok, warn, fail, run, ask  # noqa: E402
from swarmnet_core.test_isolation import isolated_child_env, require_ci_isolation  # noqa: E402

WIN = sys.platform == "win32"
APP = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "SwarmNetChat"
DATA = APP / "data"
VENV = APP / ".venv"
VPY = (APP / "python" / "python.exe") if PACKAGED else VENV / "Scripts" / "python.exe"
VPYW = (APP / "python" / "pythonw.exe") if PACKAGED else VENV / "Scripts" / "pythonw.exe"
EXE = APP / "SwarmNetChat.exe"
MESH_EXE = APP / "bin" / "swarmnet-mesh.exe"
MIN_MESH = (0, 3, 0)
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
FW_RULES = ("SwarmNet Chat (training link)", "SwarmNet Chat (mesh)")

DISCLOSURE = """
    SwarmNet Chat lets you chat with the SwarmNet model.

    It also shares this PC's spare graphics card (GPU) with SwarmNet to help
    train and run the model. That is on as soon as it is installed:
      * it steps aside by itself when you play a game or another program needs
        the GPU, slows down while you're using the PC, and stops on battery;
      * it keeps the PC awake only while it is plugged in and working on a job;
      * it also lets your SwarmNet dashboard see this PC from another network
        over the internet (no VPN needed); it appears there as one of your PCs;
      * it never runs code sent from other PCs: only SwarmNet's own training;
      * you can pause it any time from the SwarmNet Chat icon by the clock, or
        remove SwarmNet Chat to stop it for good.

    The PC that answers a chat can read that message, so don't type anything
    private into it.
"""


def mesh_version(exe: Path) -> tuple[int, ...]:
    try:
        out = subprocess.run([str(exe), "version"], capture_output=True, text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0).stdout.strip()
        return tuple(int(x) for x in out.split()[0].split("."))
    except Exception:
        return (0,)


def stop_running_app() -> None:
    sys.path.insert(0, str(HERE))
    import chat_app
    if chat_app.tell_running("quit"):
        print("    closing the running SwarmNet Chat")
        time.sleep(3)
    pid = DATA / "app.pid"
    if pid.exists():
        subprocess.run(["taskkill", "/PID", pid.read_text().strip(), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)


# ---------------------------------------------------------------- steps
def copy_files() -> None:
    step(f"SwarmNet Chat files in {APP}")
    APP.mkdir(parents=True, exist_ok=True)
    if PACKAGED:
        if HERE.resolve() != APP.resolve():
            for item in HERE.iterdir():
                if item.name in ("data",):
                    continue
                dst = APP / item.name
                if item.is_dir():
                    if item.name == "python" and dst.exists():
                        # keep libraries installed for GPU sharing; refresh everything else
                        shutil.copytree(item, dst, dirs_exist_ok=True)
                        continue
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)
        for rel in ("swarmnet_core/dashboard.html", "swarmnet_core/coordinator.py", "swarmnet_core/panel.py"):
            (APP / rel).unlink(missing_ok=True)
        (APP / "build-flavor.txt").write_text("chat\n", encoding="utf-8")
        ok("copied")
        return
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "dashboard.html", "coordinator.py", "panel.py")
    dst = APP / "swarmnet_core"
    if dst.exists():
        shutil.rmtree(dst)            # replace the code wholesale so removed files don't linger
    shutil.copytree(REPO_SWARMNET / "swarmnet_core", dst, ignore=skip)
    shutil.copytree(REPO_SWARMNET / "assets", APP / "assets", ignore=skip, dirs_exist_ok=True)
    for f in ("swarmnet.py", "requirements-node.txt"):
        shutil.copy2(REPO_SWARMNET / f, APP / f)
    for f in ("chat_app.py", "chat_update.py", "chat_page.html", "chat_window.py", "chat_state.py", "chat_version.py", "onefile_main.py", "SwarmNetChat.spec", "version_info.txt", "SwarmNetChat.cs"):
        shutil.copy2(HERE / f, APP / f)
    (APP / "build-flavor.txt").write_text("chat\n", encoding="utf-8")
    ok("copied")


def get_mesh() -> bool:
    step("Mesh program (carries chat across the internet)")
    if PACKAGED:
        if MESH_EXE.exists():
            ok(f"mesh {'.'.join(map(str, mesh_version(MESH_EXE)))} (included)")
            return True
        warn("The mesh program is missing from this download.")
        return False
    built = REPO_SWARMNET / "bin" / "swarmnet-mesh.exe"
    if mesh_version(built) < MIN_MESH:
        print("    building it from the SwarmNet source (downloads Go and libp2p once; a few minutes)")
        if not base.build_mesh(force=built.exists()):
            warn("The mesh didn't build, so chat can't reach the model yet. Run setup-chat.cmd again later.")
            return False
    if mesh_version(built) < MIN_MESH:
        warn(f"{built} is too old for SwarmNet Chat.")
        return False
    MESH_EXE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, MESH_EXE)
    ok(f"mesh {'.'.join(map(str, mesh_version(MESH_EXE)))} installed")
    return True


def python_env(gpu: bool) -> bool:
    step("Python environment")
    if PACKAGED:
        ok("included with the download")
    else:
        if not VPY.exists():
            run([sys.executable, "-m", "venv", str(VENV)])
        run([VPY, "-m", "pip", "install", "-q", "--upgrade", "pip", "wheel"])
        run([VPY, "-m", "pip", "install", "-q", "pystray>=0.19", "Pillow>=10"])
        ok("chat app libraries")
    if not gpu:
        return False
    name, cuda = base.nvidia()
    if not cuda:
        amd_name = base.amd() if hasattr(base, "amd") else ""
        if amd_name:
            warn(f"{amd_name} detected. AMD GPU sharing is staged until ROCm inference is verified "
                 "on this PC, so this PC will chat only for now and will not silently use the GPU.")
        else:
            warn("No supported GPU (or driver) found, so this PC will chat only and not share a GPU.")
        return False
    print(f"    {name}: installing what GPU sharing needs (PyTorch with CUDA and the training libraries,")
    print("    a few GB, one time)")
    base.VENV, base.VPY, base.VPYW = VENV, VPY, VPYW      # point the shared helpers at this install
    try:
        base.install_torch(cuda)
    except SystemExit:
        warn("PyTorch with CUDA didn't install, so GPU sharing is off for now. Run setup-chat.cmd again later.")
        return False
    r = run([VPY, "-m", "pip", "install", "-q", "-r", str(APP / "requirements-node.txt")], check=False)
    if r.returncode != 0:
        warn("The training libraries didn't install, so GPU sharing is off for now.")
        return False
    ok("GPU sharing is ready")
    return True


def join_swarm(invite: str | None = None, yes: bool = False) -> None:
    """Prepare the one open swarm. Never ask for an invite code.

    ``invite`` is accepted only so older scripts do not break. The mesh program
    ignores any old private key in it and keeps only relay/bootstrap addresses.
    Running join with no argument also rewrites an old swarm.json to the public
    swarm while preserving its relay/bootstrap addresses.
    """
    step("Join SwarmNet")
    if not MESH_EXE.exists():
        warn("No mesh program, so joining has to wait until setup is run again.")
        return
    env = dict(isolated_child_env(launch="SwarmNet Chat installer join"), SWARMNET_HOME=str(DATA))
    cmd = [str(MESH_EXE), "join"] + ([invite.strip()] if invite and invite.strip() else [])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        warn("SwarmNet could not prepare the mesh: " + (r.stderr or r.stdout).strip()[:200])
        return
    ok("joined the one SwarmNet swarm (no invite code)")


def firewall() -> None:
    step("Windows Firewall")
    home = ""
    try:
        for line in (VENV / "pyvenv.cfg").read_text().splitlines():
            if line.split("=")[0].strip() == "home":
                home = line.split("=", 1)[1].strip()
    except OSError:
        pass
    py = Path(home) / "python.exe" if home else None
    if PACKAGED:
        py = VPY
    rules = [f'netsh advfirewall firewall delete rule name="{n}"' for n in FW_RULES]
    if py and py.exists():
        # Training traffic between PCs on the home network only.
        rules.append(f'netsh advfirewall firewall add rule name="{FW_RULES[0]}" dir=in action=allow '
                     f'program="{py}" enable=yes profile=any remoteip=localsubnet,100.64.0.0/10')
    rules.append(f'netsh advfirewall firewall add rule name="{FW_RULES[1]}" dir=in action=allow '
                 f'program="{MESH_EXE}" enable=yes profile=any')
    print("    Windows asks for permission once, so other PCs can reach SwarmNet Chat.")
    ps = "Start-Process cmd -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList '/c " + " & ".join(rules) + "'"
    r = run(["powershell", "-NoProfile", "-Command", ps], check=False)
    if r.returncode == 0:
        ok("allowed")
    else:
        warn("Not changed. If Windows asks later whether to allow SwarmNet Chat, click Allow.")


def write_config(gpu_share: bool) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    p = DATA / "chat.json"
    try:
        cfg = json.loads(p.read_text())
    except (OSError, ValueError):
        cfg = {}
    cfg["gpu_share"] = gpu_share
    cfg.setdefault("paused", False)
    p.write_text(json.dumps(cfg, indent=1))
    # Sharing the GPU means the internet link is on too (that is what makes this PC reachable from
    # a dashboard on another network). Pausing or removing sharing is how it is turned off.
    from swarmnet_core.meshlink import write_internet
    write_internet(DATA, link=bool(gpu_share))


def app_entry() -> tuple[Path, str]:
    step("SwarmNetChat.exe and shortcuts")
    if PACKAGED and EXE.exists():
        ok(f"{EXE.name} (included)")
        target, args = EXE, ""
        return _shortcuts(target, args)
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    csc = next((p for p in (windir / r"Microsoft.NET\Framework64\v4.0.30319\csc.exe",
                            windir / r"Microsoft.NET\Framework\v4.0.30319\csc.exe") if p.exists()), None)
    if csc:
        r = run([csc, "/nologo", "/target:winexe", "/optimize+", f"/win32icon:{APP / 'assets' / 'swarmnet.ico'}",
                 "/reference:System.Windows.Forms.dll", f"/out:{EXE}", str(APP / "SwarmNetChat.cs")], check=False)
        if r.returncode == 0:
            ok(f"built {EXE.name}")
            target, args = EXE, ""
        else:
            csc = None
    if not csc:
        warn("Couldn't build SwarmNetChat.exe; shortcuts start the app with Python instead.")
        target, args = VPYW, f'"{APP / "chat_app.py"}"'
    return _shortcuts(target, args)


def _shortcuts(target: Path, args: str) -> tuple[Path, str]:
    icon = APP / "assets" / "swarmnet.ico"
    ps = ("$sh = New-Object -ComObject WScript.Shell; "
          "$dirs = @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop')); "
          "foreach ($d in $dirs) { $l = $sh.CreateShortcut((Join-Path $d 'SwarmNet Chat.lnk')); "
          f"$l.TargetPath = '{target}'; $l.Arguments = '{args}'; $l.WorkingDirectory = '{APP}'; "
          f"$l.IconLocation = '{icon}'; $l.Description = 'Chat with the SwarmNet model'; $l.Save() }}")
    run(["powershell", "-NoProfile", "-Command", ps], check=False)
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, "SwarmNetChat", 0, winreg.REG_SZ, f'"{target}" {args} --background'.replace("  ", " "))
    ok("Start menu and desktop shortcuts; starts quietly when you log in")
    return target, args


def uninstall(yes: bool) -> None:
    step("Remove SwarmNet Chat")
    if ask("Remove SwarmNet Chat from this PC? y/N", "y" if yes else "n", yes).lower()[:1] != "y":
        return
    stop_running_app()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
            winreg.DeleteValue(k, "SwarmNetChat")
    except OSError:
        pass
    ps = ("foreach ($d in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) "
          "{ Remove-Item (Join-Path $d 'SwarmNet Chat.lnk') -ErrorAction SilentlyContinue }")
    run(["powershell", "-NoProfile", "-Command", ps], check=False)
    rules = " & ".join(f'netsh advfirewall firewall delete rule name="{n}"' for n in FW_RULES)
    run(["powershell", "-NoProfile", "-Command",
         f"Start-Process cmd -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList '/c {rules}'"], check=False)
    time.sleep(2)
    shutil.rmtree(APP, ignore_errors=True)
    if APP.exists():
        warn(f"Some files are still in use; delete {APP} after restarting the PC.")
    ok("SwarmNet Chat removed")


def main() -> None:
    ap = argparse.ArgumentParser(prog="setup-chat")
    ap.add_argument("--invite", help=argparse.SUPPRESS)  # older scripts only; never required or asked for
    ap.add_argument("--no-gpu", action="store_true", help="chat only; never share this PC's GPU")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--yes", action="store_true", help="don't ask questions")
    a = ap.parse_args()
    if not WIN:
        fail("SwarmNet Chat is Windows-only for now. On Ubuntu, use the full SwarmNet setup.")
    if a.uninstall:
        return uninstall(a.yes)
    require_ci_isolation(launch="SwarmNet Chat installer smoke")

    print("\n  SwarmNet Chat setup")
    print(DISCLOSURE)
    if not a.yes:
        try:
            input("    Press Enter to install, or close this window to cancel. ")
        except EOFError:
            pass
    stop_running_app()
    copy_files()
    get_mesh()
    gpu_share = python_env(gpu=not a.no_gpu)
    write_config(gpu_share)
    join_swarm(a.invite, a.yes)
    firewall()
    target, args = app_entry()
    step("Starting SwarmNet Chat")
    subprocess.Popen([str(target)] + ([str(APP / "chat_app.py")] if args else []), cwd=str(APP),
                     env=isolated_child_env(launch="SwarmNet Chat installer launch"),
                     creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW)
    ok("the chat window opens in a moment; the icon by the clock has Pause and Quit")
    print("\n    To update later, run setup-chat.cmd again. To remove it: setup-chat.cmd --uninstall")


if __name__ == "__main__":
    main()
