# PyInstaller one-file build for SwarmNet Chat.
# CI builds dist/SwarmNetChat/bin/swarmnet-mesh.exe first, then runs:
#   pyinstaller --clean --noconfirm chat-client/SwarmNetChat.spec
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parent
CHAT = ROOT / "chat-client"
SWARM = ROOT / "swarmnet"
DIST_PKG = ROOT / "dist" / "SwarmNetChat"

datas = [
    (str(CHAT / "chat_page.html"), "."),
    (str(SWARM / "assets"), "assets"),
    (str(DIST_PKG / "bin" / "swarmnet-mesh.exe"), "bin"),
    (str(SWARM / "requirements-node.txt"), "."),
    (str(SWARM / "requirements-node-amd.txt"), "."),
    (str(DIST_PKG / "build-flavor.txt"), "."),
]
hidden = []
hidden += collect_submodules("swarmnet_core")
hidden += collect_submodules("pip")
hidden += [
    "chat_app", "chat_installer", "chat_state", "chat_update", "chat_version", "chat_window",
    "pystray", "PIL", "PIL.Image", "numpy", "tkinter", "tkinter.ttk",
    "tkinter.filedialog", "tkinter.messagebox", "tkinter.simpledialog",
]
# Desktop-only modules must never enter the Chat executable.
excludes = [
    "swarmnet_core.coordinator", "swarmnet_core.panel", "swarmnet_core.tray",
    "swarmnet_core.service", "swarmnet_core.client", "swarmnet_core.doctor",
]

a = Analysis(
    [str(CHAT / "onefile_main.py")],
    pathex=[str(CHAT), str(SWARM)],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="SwarmNetChat",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(SWARM / "assets" / "swarmnet.ico"),
    version=str(CHAT / "version_info.txt"),
)
