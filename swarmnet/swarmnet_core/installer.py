"""SwarmNet setup — run through setup.cmd at the top of the repo (Windows: double-click; Ubuntu: bash setup.cmd).

SwarmNet always installs to one fixed folder, whichever copy of the repo setup is run from:
  Windows: %LOCALAPPDATA%\\SwarmNet        Ubuntu: ~/.local/share/swarmnet
Running setup again from a newer pull updates that folder in place (only changed files).

Standard library only: it runs before anything is installed.

  setup.cmd                      interactive
  setup.cmd --role node --coordinator 192.168.1.20 --name laptop --yes
  setup.cmd --role both          this PC runs the dashboard and trains
  setup.cmd uninstall
  setup.cmd --dry-run            show what would happen, change nothing
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN = sys.platform == "win32"
VENV = ROOT / ".venv"
VPY = VENV / ("Scripts/python.exe" if WIN else "bin/python")
VPYW = VENV / "Scripts/pythonw.exe"
HOME = Path(os.environ.get("SWARMNET_HOME", Path.home() / ".swarmnet"))


def app_dir() -> Path:
    """Where SwarmNet is installed on this PC, always the same place."""
    if os.environ.get("SWARMNET_APP_DIR"):
        return Path(os.environ["SWARMNET_APP_DIR"])
    if WIN:
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "SwarmNet"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "SwarmNet"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "swarmnet"


APP_DIR = app_dir()
# Newest first. The installer picks the newest PyTorch CUDA build the driver supports.
TORCH_CUDA = [(13, 0, "cu130"), (12, 8, "cu128"), (12, 6, "cu126"), (12, 4, "cu124"),
              (12, 1, "cu121"), (11, 8, "cu118")]
DRY = False


# ---------- small helpers ----------
def c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if sys.stdout.isatty() else s


def step(s): print("\n" + c("1;36", "==> " + s))
def ok(s): print("    " + c("32", "✓ ") + s)
def warn(s): print("    " + c("33", "! ") + s)
def fail(s):
    print("\n" + c("1;31", "✗ " + s))
    sys.exit(1)


def run(cmd, check=True, capture=False, **kw):
    shown = " ".join(str(x) for x in cmd)
    if DRY:
        print("    " + c("2", "[dry-run] " + shown))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    print("    " + c("2", "$ " + shown))
    r = subprocess.run([str(x) for x in cmd], text=True,
                       capture_output=capture, **kw)
    if check and r.returncode != 0:
        if capture:
            print(r.stdout[-2000:], r.stderr[-2000:])
        fail(f"Command failed ({r.returncode}): {shown}")
    return r


def ask(prompt: str, default: str = "", yes: bool = False) -> str:
    if yes:
        return default
    d = f" [{default}]" if default else ""
    try:
        v = input(f"    {prompt}{d}: ").strip()
    except EOFError:
        v = ""
    return v or default


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def find_coordinators(timeout=6.0) -> list[str]:
    sys.path.insert(0, str(ROOT))
    try:
        from swarmnet_core.discovery import find_coordinators as f
        return f(timeout)
    except Exception:
        return []


def tailscale_ip() -> str:
    """This PC's Tailscale address (100.x), if Tailscale is installed and signed in."""
    exe = shutil.which("tailscale")
    if not exe and WIN:
        cand = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW if WIN else 0).stdout.split()
        return out[0] if out and out[0].startswith("100.") else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def normalise_url(v: str) -> str:
    v = v.strip()
    if not v:
        return v
    if "://" not in v:
        v = "http://" + v
    if not re.search(r":\d+$", v.split("://", 1)[1]):
        v += ":8470"
    return v.rstrip("/")


# ---------- checks ----------
def nvidia() -> tuple[str, tuple[int, int] | None]:
    smi = shutil.which("nvidia-smi")
    if not smi and WIN:
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        smi = str(cand) if cand.exists() else None
    if not smi:
        return "", None
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW if WIN else 0).stdout
        name = subprocess.run([smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW if WIN else 0).stdout.strip().splitlines()
        m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", out)
        return (name[0] if name else "NVIDIA GPU"), ((int(m.group(1)), int(m.group(2))) if m else None)
    except Exception:
        return "", None


def amd() -> str:
    try:
        from .gpu import detect_amd_name
        return detect_amd_name()
    except Exception:
        return ""


def driver_help() -> str:
    if WIN:
        return ("Install the NVIDIA driver first (NVIDIA app or nvidia.com/drivers), restart, "
                "then run setup.cmd again.")
    return ("Install the NVIDIA driver first: open 'Software & Updates' → 'Additional Drivers' and pick the "
            "recommended 'nvidia-driver' (or run: sudo ubuntu-drivers install), restart, then run "
            "bash setup.cmd again. Setup doesn't change drivers itself: a bad driver change can leave "
            "you without a display.")


# ---------- install steps ----------
def system_packages(node: bool) -> None:
    if WIN:
        return
    step("System packages")
    pkgs = ["python3-venv", "python3-pip"]
    if node:
        pkgs.append("xprintidle")
    missing = [p for p in pkgs if subprocess.run(["dpkg", "-s", p], capture_output=True).returncode != 0]
    if not missing:
        ok("already installed")
        return
    if not shutil.which("apt-get"):
        fail("This setup supports Ubuntu/Debian (apt). Install these yourself: " + " ".join(missing))
    print(f"    Installing {', '.join(missing)} (asks for your password once)")
    run(["sudo", "apt-get", "update", "-qq"])
    run(["sudo", "apt-get", "install", "-y", *missing])
    ok("installed")


def make_venv() -> None:
    step("Python environment")
    if sys.version_info < (3, 10):
        fail(f"Python 3.10+ needed, this is {platform.python_version()}.")
    if VPY.exists():
        ok(f"using existing {VENV}")
    else:
        run([sys.executable, "-m", "venv", str(VENV)])
        ok(f"created {VENV}")
    run([VPY, "-m", "pip", "install", "-q", "--upgrade", "pip", "wheel"])


def torch_ok() -> bool:
    if DRY or not VPY.exists():
        return False
    r = subprocess.run([str(VPY), "-c", "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"],
                       capture_output=True)
    return r.returncode == 0


def install_torch(cuda: tuple[int, int]) -> None:
    step("PyTorch with CUDA")
    if torch_ok():
        v = subprocess.run([str(VPY), "-c", "import torch;print(torch.__version__)"],
                           capture_output=True, text=True).stdout.strip()
        ok(f"already working (torch {v})")
        return
    tried = []
    for major, minor, tag in TORCH_CUDA:
        if (major, minor) > cuda:
            continue
        tried.append(tag)
        print(f"    Driver supports CUDA {cuda[0]}.{cuda[1]} → trying the {tag} build (a few GB download)")
        r = run([VPY, "-m", "pip", "install", "--upgrade", "torch",
                 "--index-url", f"https://download.pytorch.org/whl/{tag}"], check=False)
        if r.returncode == 0 and (DRY or torch_ok()):
            ok(f"torch ({tag}) sees the GPU")
            return
        warn(f"{tag} didn't work, trying an older build")
    fail(f"Couldn't install a CUDA PyTorch build (tried {', '.join(tried) or 'none'}). "
         f"Your driver reports CUDA {cuda[0]}.{cuda[1]} — updating the NVIDIA driver usually fixes this.")


def install_requirements(amd_node: bool = False) -> None:
    step("Training libraries")
    req = "requirements-node-amd.txt" if amd_node else "requirements-node.txt"
    run([VPY, "-m", "pip", "install", "-q", "-r", str(ROOT / req)])
    ok("transformers, peft, bitsandbytes, … installed")


def doctor(coordinator: str | None) -> None:
    step("Checking this PC")
    cmd = [VPY if VPY.exists() else sys.executable, str(ROOT / "swarmnet.py"), "doctor"]
    if coordinator:
        cmd += ["--coordinator", coordinator]
    r = run(cmd, check=False)
    if r.returncode != 0:
        warn("Some checks failed (see above). The service is still installed; fix those and restart it.")


# ---------- services ----------
def install_service_linux(role: str, coordinator: str, name: str, allow_lid: bool, wifi: bool) -> None:
    step("Background service (systemd)")
    script = ROOT / "scripts" / "install-service.sh"
    os.chmod(script, 0o755) if not DRY else None
    if role in ("coordinator", "both"):
        run(["bash", script, "coordinator"])
        if role == "both":
            wait_for(coordinator)
    if role in ("node", "both"):
        extra = (["--allow-lid"] if allow_lid else []) + (["--wifi-powersave-off"] if wifi else [])
        run(["bash", script, "node", "--coordinator", coordinator, "--name", name, "--skip-doctor", *extra])


def install_service_windows(role: str, coordinator: str, name: str) -> None:
    step("Background service (starts when you log in, no window)")
    HOME.mkdir(parents=True, exist_ok=True)
    if not DRY:
        (HOME / "service.json").write_text(json.dumps({"role": role, "coordinator": coordinator, "name": name}))
    cmd = f'"{VPYW}" "{ROOT / "swarmnet.py"}" service'
    if DRY:
        print(f"    [dry-run] HKCU\\...\\Run\\SwarmNet = {cmd}")
    else:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run",
                            0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, "SwarmNet", 0, winreg.REG_SZ, cmd)
        stop_windows_service()
        subprocess.Popen([str(VPYW), str(ROOT / "swarmnet.py"), "service"], cwd=str(ROOT),
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    ok("registered to start at logon, and started now")
    firewall_windows()


def firewall_windows() -> None:
    """Allow SwarmNet's Python through Windows Firewall on private networks (one UAC prompt)."""
    base = Path(getattr(sys, "_base_executable", sys.executable)).parent
    exes = [base / "python.exe", base / "pythonw.exe"]
    rules = []
    for exe in exes:
        if exe.exists() or DRY:
            # Home network (local subnet) and your own Tailscale PCs (100.64.0.0/10 is Tailscale's range),
            # whether Windows calls the Wi-Fi Public or Private.
            rules.append(f'netsh advfirewall firewall add rule name="SwarmNet LAN ({exe.name})" dir=in action=allow '
                         f'program="{exe}" enable=yes profile=any remoteip=localsubnet,100.64.0.0/10')
    if not rules:
        return
    script = " & ".join(['netsh advfirewall firewall delete rule name="SwarmNet (python.exe)"',
                         'netsh advfirewall firewall delete rule name="SwarmNet (pythonw.exe)"',
                         'netsh advfirewall firewall delete rule name="SwarmNet LAN (python.exe)"',
                         'netsh advfirewall firewall delete rule name="SwarmNet LAN (pythonw.exe)"', *rules])
    print("    Windows will ask for permission once, to let the PCs talk to each other on your home network.")
    ps = f"Start-Process cmd -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList '/c {script}'"
    r = run(["powershell", "-NoProfile", "-Command", ps], check=False)
    if r.returncode == 0:
        ok("firewall rule added (PCs on your home network and your Tailscale PCs only)")
    else:
        warn("Firewall rule not added — click 'Allow' if Windows asks the first time SwarmNet runs.")


def stop_windows_service() -> None:
    pidf = HOME / "service.pid"
    if pidf.exists():
        subprocess.run(["taskkill", "/PID", pidf.read_text().strip(), "/T", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if WIN else 0)
        time.sleep(1)


def wait_for(url: str, seconds: int = 30) -> None:
    if DRY:
        return
    end = time.time() + seconds
    while time.time() < end:
        try:
            urllib.request.urlopen(url + "/api/state", timeout=2)
            return
        except Exception:
            time.sleep(1)
    warn(f"Coordinator didn't answer at {url} yet")


# ---------- mesh (libp2p) ----------
MESH_DIR = ROOT / "mesh"
MESH_BIN = ROOT / "bin" / ("swarmnet-mesh.exe" if WIN else "swarmnet-mesh")
# Known-good library versions first; if they don't resolve, build against the latest.
MESH_PINS = ["github.com/libp2p/go-libp2p@v0.52.0", "github.com/libp2p/go-libp2p-kad-dht@v0.43.1"]
MESH_LATEST = ["github.com/libp2p/go-libp2p@latest", "github.com/libp2p/go-libp2p-kad-dht@latest"]


def _src_hash(*globs: str) -> str:
    import hashlib
    h = hashlib.sha256()
    for g in globs:
        for p in sorted(ROOT.glob(g)):
            if p.is_file():
                h.update(p.name.encode() + p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _built_from(name: str) -> str:
    try:
        return (HOME / "built" / name).read_text().strip()
    except OSError:
        return ""


def _mark_built(name: str, digest: str) -> None:
    if not DRY:
        (HOME / "built").mkdir(parents=True, exist_ok=True)
        (HOME / "built" / name).write_text(digest)


def _go_version(go: str) -> tuple[int, int] | None:
    try:
        out = subprocess.run([go, "version"], capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"go(\d+)\.(\d+)", out)
        return (int(m.group(1)), int(m.group(2))) if m else None
    except OSError:
        return None


def ensure_go() -> str:
    """Use Go 1.23+ if installed, otherwise download the official toolchain into ~/.swarmnet/go."""
    local = HOME / "go" / "bin" / ("go.exe" if WIN else "go")
    for cand in [shutil.which("go"), str(local)]:
        if cand and Path(cand).exists() and (_go_version(cand) or (0, 0)) >= (1, 23):
            ok(f"Go {'.'.join(map(str, _go_version(cand)))} at {cand}")
            return cand
    if DRY:
        print(f"    [dry-run] download Go from go.dev into {HOME / 'go'}")
        return str(local)
    import io, tarfile, zipfile
    ver = urllib.request.urlopen("https://go.dev/VERSION?m=text", timeout=20).read().decode().split()[0]
    arch = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower(), "amd64")
    osn = "windows" if WIN else "linux"
    ext = "zip" if WIN else "tar.gz"
    url = f"https://go.dev/dl/{ver}.{osn}-{arch}.{ext}"
    print(f"    Downloading {ver} from go.dev (about 70 MB, one time)")
    data = urllib.request.urlopen(url, timeout=600).read()
    shutil.rmtree(HOME / "go", ignore_errors=True)
    HOME.mkdir(parents=True, exist_ok=True)
    if WIN:
        zipfile.ZipFile(io.BytesIO(data)).extractall(HOME)
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(HOME, filter="data") if sys.version_info >= (3, 12) else t.extractall(HOME)
    ok(f"installed {ver} in {HOME / 'go'}")
    return str(local)


def build_mesh(force: bool = False) -> bool:
    step("SwarmNet mesh (libp2p, for connecting PCs across the internet)")
    digest = _src_hash("mesh/*.go", "mesh/go.mod") + ROOT.as_posix()
    if not force and MESH_BIN.exists() and _built_from("mesh") == digest:
        ok("up to date (its source hasn't changed)")
        return True
    try:
        go = ensure_go()
    except Exception as e:
        warn(f"Couldn't get the Go toolchain ({e}). The mesh is optional; everything else works without it.")
        return False
    env = dict(os.environ, CGO_ENABLED="0", GOTOOLCHAIN="auto", GOFLAGS="-mod=mod")
    log = HOME / "mesh-build.log"
    MESH_BIN.parent.mkdir(parents=True, exist_ok=True)

    def attempt(pins: list[str]) -> bool:
        for cmd in ([go, "get", *pins, "github.com/multiformats/go-multiaddr@latest"],
                    [go, "mod", "tidy"],
                    [go, "build", "-trimpath", "-ldflags", "-s -w", "-o", str(MESH_BIN), "."]):
            if DRY:
                print("    [dry-run] " + " ".join(cmd))
                continue
            r = subprocess.run(cmd, cwd=str(MESH_DIR), env=env, capture_output=True, text=True)
            with open(log, "a", encoding="utf-8") as f:
                f.write(f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}\n")
            if r.returncode != 0:
                return False
        return True

    if not DRY:
        log.write_text(f"mesh build {time.ctime()}\n")
    print("    Building (downloads the libp2p libraries; a few minutes the first time)")
    if attempt(MESH_PINS) or attempt(MESH_LATEST):
        ok(f"built {MESH_BIN.relative_to(ROOT)}")
        _mark_built("mesh", digest)
        if WIN and not DRY:
            r = run(["powershell", "-NoProfile", "-Command",
                     "Start-Process netsh -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList "
                     f"'advfirewall firewall add rule name=\"SwarmNet mesh\" dir=in action=allow "
                     f"program=\"{MESH_BIN}\" enable=yes profile=private,public'"], check=False)
            if r.returncode != 0:
                warn("Firewall rule for the mesh not added — click Allow if Windows asks.")
        if not WIN and shutil.which("ufw") and not DRY:
            st = subprocess.run(["sudo", "-n", "ufw", "status"], capture_output=True, text=True).stdout
            if "Status: active" in st:
                warn("ufw is on: let the mesh in with  sudo ufw allow 4001/tcp && sudo ufw allow 4001/udp")
        return True
    warn(f"The mesh didn't build. The rest of SwarmNet works without it. Send me {log} to fix it.")
    return False


# ---------- desktop app (tray + launcher) ----------
def internet_choice(flag: str | None, question: str, key: str, yes: bool) -> bool:
    """The owner's yes/no about sharing over the internet. There is one open swarm, so the default is yes;
    an earlier explicit answer is kept."""
    try:
        before = json.loads((HOME / "internet.json").read_text()).get(key)
        before = True if not isinstance(before, bool) else before
    except (OSError, ValueError):
        before = True
    if flag:
        return flag == "yes"
    if yes:
        return before
    return ask(question + (" Y/n" if before else " y/N"), "y" if before else "n").lower().startswith("y")


def save_internet(host: bool | None, link: bool | None) -> None:
    if DRY:
        return
    sys.path.insert(0, str(ROOT))
    from swarmnet_core.meshlink import write_internet
    write_internet(HOME, host=host, link=link)


def write_app_config(role: str, coordinator: str, name: str) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    if not DRY:
        (HOME / "app.json").write_text(json.dumps({"role": role, "coordinator": coordinator, "name": name,
                                                   "install_dir": str(ROOT)}, indent=1))


def install_app_windows() -> None:
    step("SwarmNet app (tray icon + SwarmNet.exe)")
    run([VPY, "-m", "pip", "install", "-q", "pystray>=0.19", "Pillow>=10"])
    exe = ROOT / "SwarmNet.exe"
    exe_digest = _src_hash("scripts/*.cs", "assets/swarmnet.ico") + ROOT.as_posix()
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    csc = next((p for p in (windir / r"Microsoft.NET\Framework64\v4.0.30319\csc.exe",
                            windir / r"Microsoft.NET\Framework\v4.0.30319\csc.exe") if p.exists() or DRY), None)
    if csc is None:
        warn("The C# compiler that ships with Windows wasn't found, so no SwarmNet.exe — "
             "shortcuts will start the tray with pythonw instead.")
        target, args = VPYW, f'"{ROOT / "swarmnet_core" / "tray.py"}"'
    else:
        if exe.exists() and _built_from("exe") == exe_digest:
            ok(f"{exe.name} up to date")
        else:
            run([csc, "/nologo", "/target:winexe", "/optimize+", f"/win32icon:{ROOT / 'assets' / 'swarmnet.ico'}",
                 "/reference:System.Windows.Forms.dll", f"/out:{exe}", str(ROOT / "scripts" / "SwarmNetLauncher.cs")])
            _mark_built("exe", exe_digest)
            ok(f"built {exe.name}")
        target, args = exe, ""
    icon = ROOT / "assets" / "swarmnet.ico"
    ps = ("$sh = New-Object -ComObject WScript.Shell; "
          "$dirs = @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop')); "
          "foreach ($d in $dirs) { $l = $sh.CreateShortcut((Join-Path $d 'SwarmNet.lnk')); "
          f"$l.TargetPath = '{target}'; $l.Arguments = '{args}'; $l.WorkingDirectory = '{ROOT}'; "
          f"$l.IconLocation = '{icon}'; $l.Description = 'SwarmNet dashboard and miner status'; $l.Save() }}")
    run(["powershell", "-NoProfile", "-Command", ps], check=False)
    ok("shortcuts on the Start menu and desktop")
    if not DRY:
        import winreg
        cmd = f'"{target}" {args} --background'.replace("  ", " ")
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run",
                            0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, "SwarmNetTray", 0, winreg.REG_SZ, cmd)
        subprocess.Popen([str(target)] + ([str(ROOT / "swarmnet_core" / "tray.py")] if args else []),
                         cwd=str(ROOT), creationflags=subprocess.DETACHED_PROCESS)
    ok("tray icon starts when you log in (and is starting now)")


def _desktop_dir() -> Path:
    try:
        d = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True).stdout.strip()
        if d:
            return Path(d)
    except OSError:
        pass
    return Path.home() / "Desktop"


def install_app_linux() -> None:
    step("SwarmNet app (app menu, desktop icon, tray)")
    pkgs = ["python3-gi", "gir1.2-gtk-3.0", "gir1.2-ayatanaappindicator3-0.1"]
    missing = [p for p in pkgs if subprocess.run(["dpkg", "-s", p], capture_output=True).returncode != 0]
    if missing:
        run(["sudo", "apt-get", "install", "-y", *missing], check=False)
    sys_py = "/usr/bin/python3"
    tray = ROOT / "swarmnet_core" / "tray.py"
    icon = ROOT / "assets" / "swarmnet.png"

    def entry(extra: str = "", autostart: bool = False) -> str:
        e = (f"[Desktop Entry]\nType=Application\nName=SwarmNet\nGenericName=GPU swarm\n"
             f"Comment=SwarmNet dashboard and this PC's miner status\n"
             f'Exec={sys_py} "{tray}"{extra}\nIcon={icon}\nTerminal=false\n'
             f"Categories=Utility;System;Monitor;\nStartupNotify=false\nStartupWMClass=SwarmNet\n")
        if autostart:
            e += "X-GNOME-Autostart-enabled=true\nX-GNOME-Autostart-Delay=8\n"
        else:
            e += (f"Actions=pause;resume;\n\n[Desktop Action pause]\nName=Pause mining\n"
                  f'Exec={sys_py} "{tray}" --pause\n\n[Desktop Action resume]\nName=Resume mining\n'
                  f'Exec={sys_py} "{tray}" --resume\n')
        return e

    apps = Path.home() / ".local/share/applications"
    autostart = Path.home() / ".config/autostart"
    desk = _desktop_dir()
    files = {apps / "swarmnet.desktop": entry(), autostart / "swarmnet-tray.desktop": entry(" --background", True)}
    if desk.exists():
        files[desk / "SwarmNet.desktop"] = entry()
    for path, text in files.items():
        if DRY:
            print(f"    [dry-run] write {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    if not DRY and (desk / "SwarmNet.desktop").exists() and shutil.which("gio"):
        subprocess.run(["gio", "set", str(desk / "SwarmNet.desktop"), "metadata::trusted", "true"], capture_output=True)
    if shutil.which("update-desktop-database") and not DRY:
        subprocess.run(["update-desktop-database", str(apps)], capture_output=True)
    ok("SwarmNet is in your app menu and on the desktop; the tray icon starts at login")
    if not DRY and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        subprocess.Popen([sys_py, str(tray)], cwd=str(ROOT), start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ok("started it now")
    warn("If no SwarmNet icon appears by the clock: Ubuntu shows tray icons through the "
         "'Ubuntu AppIndicators' extension (on by default) — check it's enabled in the Extensions app.")


def uninstall_app() -> None:
    if WIN:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run",
                                0, winreg.KEY_SET_VALUE) as k:
                winreg.DeleteValue(k, "SwarmNetTray")
        except OSError:
            pass
        run(["powershell", "-NoProfile", "-Command",
             "foreach ($d in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) "
             "{ Remove-Item -ErrorAction SilentlyContinue (Join-Path $d 'SwarmNet.lnk') }"], check=False)
        subprocess.run(["taskkill", "/IM", "SwarmNet.exe", "/F"], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW if WIN else 0)
    else:
        for p in (Path.home() / ".local/share/applications/swarmnet.desktop",
                  Path.home() / ".config/autostart/swarmnet-tray.desktop", _desktop_dir() / "SwarmNet.desktop"):
            try:
                p.unlink()
            except OSError:
                pass
        subprocess.run(["pkill", "-f", "swarmnet_core/tray.py"], capture_output=True)


def uninstall(yes: bool) -> None:
    step("Removing SwarmNet services")
    if WIN:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run",
                                0, winreg.KEY_SET_VALUE) as k:
                winreg.DeleteValue(k, "SwarmNet")
        except OSError:
            pass
        stop_windows_service()
        run(["powershell", "-NoProfile", "-Command",
             "Start-Process cmd -Verb RunAs -WindowStyle Hidden -ArgumentList '/c netsh advfirewall firewall "
             "delete rule name=\"SwarmNet (python.exe)\" & netsh advfirewall firewall delete rule "
             "name=\"SwarmNet (pythonw.exe)\"'"], check=False)
    else:
        run(["bash", ROOT / "scripts" / "install-service.sh", "uninstall"], check=False)
    uninstall_app()
    ok("services and app removed")
    if ask("Also delete the Python environment (.venv, several GB)? y/N", "n", yes).lower().startswith("y"):
        shutil.rmtree(VENV, ignore_errors=True) if not DRY else None
        ok("deleted .venv")
    print(f"\n    Your settings and checkpoints stay in {HOME} — delete that folder to remove them too.")


# ---------- main ----------
def _service_dirs() -> list[str]:
    """Where the installed background service runs from (installs made before install_dir was recorded)."""
    out = []
    if WIN:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as k:
                cmd, _ = winreg.QueryValueEx(k, "SwarmNet")
            m = re.match(r'"([^"]+)"', cmd)
            if m:                                   # ...\<root>\.venv\Scripts\pythonw.exe
                out.append(str(Path(m.group(1)).parents[2]))
        except OSError:
            pass
    else:
        for unit in ("swarmnet-node.service", "swarmnet-coordinator.service"):
            try:
                txt = (Path.home() / ".config/systemd/user" / unit).read_text()
                m = re.search(r"^WorkingDirectory=(.+)$", txt, re.M)
                if m:
                    out.append(m.group(1).strip())
            except OSError:
                pass
    return out


def existing_install() -> Path | None:
    """The SwarmNet folder this PC already runs from, if it isn't this one (or the fixed install folder)."""
    cands = []
    for f in ("app.json", "service.json"):
        try:
            cands.append(json.loads((HOME / f).read_text()).get("install_dir"))
        except (OSError, ValueError):
            pass
    cands += _service_dirs()
    for d in cands:
        if not d:
            continue
        p = Path(d)
        if p.resolve() not in (ROOT.resolve(), APP_DIR.resolve()) and (p / "swarmnet.py").exists() \
                and (p / "swarmnet_core").is_dir():
            return p
    return None


def stop_running() -> None:
    """Stop SwarmNet's service and tray so their files can be replaced or moved."""
    try:
        import socket as _s
        with _s.create_connection(("127.0.0.1", 8478), timeout=2) as c:      # the tray app
            c.sendall(b"quit")
    except OSError:
        pass
    if WIN:
        stop_windows_service()
    else:
        subprocess.run(["systemctl", "--user", "stop", "swarmnet-node.service", "swarmnet-coordinator.service"],
                       capture_output=True)
    time.sleep(2)


def install_into_app_dir(yes: bool) -> None:
    """Running from a repo copy: put SwarmNet into the fixed install folder, then finish setup there."""
    sys.path.insert(0, str(ROOT))
    from swarmnet_core import updates
    step(f"Installing SwarmNet into {APP_DIR}")
    print(f"    From: {ROOT}")
    if updates.flavor_of_root(ROOT) != updates.FULL_FLAVOR:
        fail("This folder is not the full SwarmNet dashboard build. Run setup.cmd from the SwarmNet repo root, not from a SwarmNet Chat download.")
    mine = updates.local_version(ROOT)
    have = updates.local_version(APP_DIR) if (APP_DIR / "swarmnet_core" / "__init__.py").exists() else None
    copy = True
    if have and updates.version_tuple(mine) < updates.version_tuple(have):
        warn(f"The installed SwarmNet ({have}) is newer than this copy ({mine}).")
        copy = ask("Replace it with this older copy anyway? y/N", "n", yes).lower().startswith("y")
    if DRY:
        print(f"    [dry-run] copy SwarmNet {mine} into {APP_DIR} and continue setup there")
        return
    stop_running()
    APP_DIR.mkdir(parents=True, exist_ok=True)
    if copy:
        data, h, _ = updates.build_package(ROOT)
        result = updates.install_package(data, h, root=APP_DIR, expected_flavor=updates.FULL_FLAVOR)
        n = len(result["changed"])
        ok(f"SwarmNet {mine}: {n} file(s) {'copied' if not have else 'updated'}" if n else f"SwarmNet {mine} already up to date")
    (APP_DIR / updates.FLAVOR_FILE).write_text(updates.FULL_FLAVOR + "\n", encoding="utf-8")
    # Reuse an existing Python environment instead of downloading PyTorch again (several GB).
    if not (APP_DIR / ".venv").exists():
        for cand in (existing_install(), ROOT):
            if cand and (cand / ".venv").is_dir() and cand.resolve() != APP_DIR.resolve():
                try:
                    shutil.move(str(cand / ".venv"), str(APP_DIR / ".venv"))
                    ok(f"moved the Python environment from {cand} (no need to download PyTorch again)")
                except OSError as e:
                    warn(f"Couldn't move the Python environment from {cand} ({e}); a new one will be made.")
                break
    args = [*sys.argv[1:], "--source", str(ROOT)]
    rc = subprocess.call([sys.executable, str(APP_DIR / "swarmnet_core" / "installer.py"), *args])
    sys.exit(rc)


def offer_remove_old(old: Path | None, source: str | None, yes: bool) -> None:
    """After moving to the fixed folder, offer to delete the folder SwarmNet used to run from."""
    if not old or not old.exists() or yes:
        return
    try:
        if source and old.resolve() == Path(source).resolve():
            return                                        # that's the repo being installed from
    except OSError:
        return
    if (old / ".git").exists() or (old.parent / ".git").exists() or old.resolve() in (Path.home().resolve(),):
        return                                            # a git checkout: leave it to the user
    step("Old SwarmNet folder")
    print(f"    SwarmNet now runs from {APP_DIR}. The old copy in {old} isn't used any more.")
    if ask(f"Delete {old}? y/N", "n").lower().startswith("y"):
        shutil.rmtree(old, ignore_errors=True)
        ok("deleted" if not old.exists() else f"some files were in use; delete {old} yourself later")


def main() -> None:
    global DRY
    ap = argparse.ArgumentParser(prog="setup.cmd", description="Install SwarmNet on this PC.")
    ap.add_argument("action", nargs="?", default="install", choices=["install", "uninstall"])
    ap.add_argument("--role", choices=["node", "coordinator", "both", "mesh"])
    ap.add_argument("--coordinator", help="coordinator IP or URL (for --role node)")
    ap.add_argument("--name", help="name for this PC on the dashboard")
    ap.add_argument("--internet-host", choices=["yes", "no"],
                    help="(dashboard PC) let PCs on other networks join over the internet, no Tailscale")
    ap.add_argument("--internet-link", choices=["yes", "no"],
                    help="(training PC) share this PC with a dashboard on another network "
                         "(use --coordinator mesh when there is no dashboard on this network)")
    ap.add_argument("--allow-lid", action="store_true", help="(Ubuntu laptops) allow training with lid closed")
    ap.add_argument("--wifi-powersave-off", action="store_true", help="(Ubuntu) lower Wi-Fi latency")
    ap.add_argument("--no-service", action="store_true", help="install only; don't set up the background service")
    ap.add_argument("--no-app", action="store_true", help="skip the tray app, shortcuts and app-menu entry")
    ap.add_argument("--no-mesh", action="store_true", help="skip building the libp2p mesh")
    ap.add_argument("--rebuild-mesh", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--rebuild-exe", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--yes", "-y", action="store_true", help="accept defaults, no questions")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--source", help=argparse.SUPPRESS)        # the repo copy this install came from
    a = ap.parse_args()
    DRY = a.dry_run
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # ✓ etc. on old Windows consoles
    except Exception:
        pass
    if WIN:
        os.system("")          # turns on ANSI colours in the Windows console

    print(c("1", "\n  SwarmNet setup") + f"  ·  {platform.system()} {platform.release()}  ·  {ROOT}")
    if not WIN and not sys.platform.startswith(("linux", "darwin")):
        fail("Setup supports Windows, Ubuntu, and macOS.")
    in_app_dir = ROOT.resolve() == APP_DIR.resolve()
    if not in_app_dir:
        if a.action == "uninstall" and (APP_DIR / "swarmnet_core" / "installer.py").exists():
            sys.exit(subprocess.call([sys.executable, str(APP_DIR / "swarmnet_core" / "installer.py"), *sys.argv[1:]]))
        if a.action == "install" and not (a.rebuild_mesh or a.rebuild_exe):
            install_into_app_dir(a.yes)
            if DRY:
                return
    if a.action == "uninstall":
        return uninstall(a.yes)
    if a.rebuild_mesh:
        sys.exit(0 if build_mesh(force=False) else 1)
    if a.rebuild_exe:
        if WIN:
            install_app_windows()
        return

    old_install = existing_install()      # where SwarmNet ran from before (removed at the end, if you want)

    # ---- questions (a re-run offers to keep the previous answers) ----
    prev = {}
    for f in ("app.json", "service.json"):
        try:
            prev = json.loads((HOME / f).read_text())
            break
        except (OSError, ValueError):
            pass
    if prev.get("role") and not a.role:
        desc = {"node": "train", "both": "dashboard + train", "coordinator": "dashboard only"}.get(prev["role"], prev["role"])
        print(f"\n    Found an earlier setup: {desc} · name '{prev.get('name')}'"
              + (f" · dashboard {prev.get('coordinator')}" if prev["role"] == "node" else ""))
        if ask("Keep these settings? Y/n", "y", a.yes).lower().startswith("y"):
            a.role = prev["role"]
            a.name = a.name or prev.get("name")
            if prev["role"] == "node":
                a.coordinator = a.coordinator or prev.get("coordinator")
    step("This PC's role")
    role = a.role
    if not role:
        print("    1) Train: joins the swarm and finds its dashboards by itself")
        print("    2) Dashboard + train — this PC is the coordinator and also trains")
        print("    3) Dashboard only — no GPU work on this PC")
        print("    4) Mesh test only — just the internet connection test (no GPU libraries)")
        pick = {"1": "node", "2": "both", "3": "coordinator", "4": "mesh"}
        role = pick.get(ask("Choose 1, 2, 3 or 4", "1" if a.yes else "", a.yes), "")
        while not role:
            role = pick.get(ask("Choose 1, 2, 3 or 4"), "")
    if role == "mesh":
        built = build_mesh()
        step("Done")
        if built:
            print("    Test the internet connection (there is one swarm and no invite code):")
            print("      swarmnet-mesh run --name <this-pc>")
            print(f"    The program is {MESH_BIN}")
        return
    node = role in ("node", "both")
    name = a.name or (ask("Name for this PC on the dashboard", socket.gethostname(), a.yes) if node else socket.gethostname())
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", name)[:40] or "pc"

    if role == "node":
        # No dashboard is anyone's parent: a training-only PC finds dashboards over the mesh by itself.
        # An address is only used when one is given on purpose (--coordinator).
        coord = "mesh" if (a.coordinator or "").strip().lower() in ("", "mesh") else normalise_url(a.coordinator)
        if not coord:
            print("    Looking for a SwarmNet coordinator on your network…")
            found = [] if DRY else find_coordinators(6)
            if found:
                ok("found " + ", ".join(found))
                coord = found[0] if len(found) == 1 or a.yes else normalise_url(ask("Use which", found[0]))
                if not a.yes and not ask(f"Use {coord}? Y/n", "y").lower().startswith("y"):
                    coord = ""
            if not coord:
                warn("None found automatically (set it up on the coordinator PC first, or type its IP).")
                typed = ask("Coordinator IP address (e.g. 192.168.1.20), or 'mesh' if the dashboard is on another network",
                            "", a.yes).strip()
                coord = "mesh" if typed.lower() == "mesh" else normalise_url(typed)
                if not coord:
                    fail("A coordinator address is needed for a training-only PC.")
    else:
        ts = tailscale_ip()
        coord = f"http://{ts or lan_ip()}:8470"
        ok(f"this PC will host the dashboard at {coord}"
           + (" (its Tailscale address, so your PCs reach it from any network)" if ts else ""))

    # ---- sharing over the internet: always the owner's choice, and off unless they say yes ----
    host_net = link_net = None
    if role == "both":
        step("Other networks")
        host_net = internet_choice(a.internet_host,
            "Let PCs and chat windows on other networks find this dashboard over the internet (no Tailscale, "
            "no invite code)? They only join if their own owners chose to share.", "host", a.yes)
    elif role == "node":
        step("Other networks")
        if coord == "mesh":
            link_net = True
            ok("this PC will reach its dashboard over the internet, so it is shared with that swarm")
        else:
            link_net = internet_choice(a.internet_link,
                "If your dashboard can't be reached directly, share this PC with it over the internet? "
                "Its GPU is then offered to that swarm.", "link", a.yes)
    elif a.internet_host == "yes":
        warn("Joining over the internet needs the node agent on the dashboard PC: choose 'Dashboard + train'.")
    save_internet(host_net, link_net)

    # ---- GPU ----
    cuda = None
    amd_node = False
    if node:
        step("GPU")
        gpu, cuda = nvidia()
        if gpu and cuda:
            ok(f"{gpu} · driver supports CUDA {cuda[0]}.{cuda[1]}")
            if WIN:
                warn("Training on Windows is experimental (built for and tested on Linux first). "
                     "Report problems with the end of ~/.swarmnet/<name>/trainer.log.")
        else:
            amd_gpu = amd()
            if not amd_gpu:
                fail("No working NVIDIA or AMD GPU found. " + driver_help())
            amd_node = True
            warn(f"{amd_gpu} detected. AMD compute is staged: this PC can join and report CPU/RAM/GPU "
                 "capability, but SwarmNet will not assign inference or training until ROCm is verified "
                 "on this exact machine. Setup will not change drivers or guess a ROCm PyTorch wheel.")

    # ---- install ----
    system_packages(node)
    make_venv()
    if node and not amd_node:
        install_torch(cuda)
        install_requirements()
    elif node:
        install_requirements(amd_node=True)
    else:
        run([VPY, "-m", "pip", "install", "-q", "psutil"], check=False)
    if role != "coordinator":
        doctor(coord if role == "node" and coord != "mesh" else None)

    if not a.no_mesh:
        build_mesh()
    write_app_config(role, coord, name)
    if not a.no_service:
        if WIN:
            install_service_windows(role, coord, name)
        elif sys.platform == "darwin":
            warn("macOS background service (launchd) is not built yet; start SwarmNet manually for now.")
        else:
            install_service_linux(role, coord, name, a.allow_lid, a.wifi_powersave_off)
    if not a.no_app:
        if WIN:
            install_app_windows()
        elif sys.platform != "darwin":
            install_app_linux()

    # ---- done ----
    step("Done")
    print(f"    Dashboard:  {'reached over the internet (mesh)' if coord == 'mesh' else coord}")
    if host_net:
        print("    Internet:   other networks may join this dashboard (change it on the dashboard page)")
    if link_net:
        print("    Internet:   this PC is shared when the dashboard is on another network "
              "(turn off:  swarmnet.py internet --link off)")
    if node:
        print(f"    This PC:    '{name}' should appear on the dashboard within a few seconds.")
    if WIN:
        print(f"    Logs:       {HOME / 'logs'}")
    else:
        print(f"    Logs:       {ROOT / 'scripts' / 'install-service.sh'} logs node   (or: logs coordinator)")
    print("    Remove:     " + ("setup.cmd uninstall" if WIN else "bash setup.cmd uninstall") + "   (from the repo)")
    print(f"    Installed:  {ROOT}   (re-run setup.cmd from a newer pull to update it)")
    if role == "both":
        print("    Next:       run setup on your other PC(s) and choose option 1 — they'll find this one.")
    offer_remove_old(old_install, a.source, a.yes)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled.")
        sys.exit(130)
