# PyInstaller one-file build for SwarmNet Chat.
# CI builds dist/SwarmNetChat/bin/swarmnet-mesh.exe first, then runs:
#   pyinstaller --clean --noconfirm chat-client/SwarmNetChat.spec
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
CHAT = ROOT / "chat-client"
SWARM = ROOT / "swarmnet"
DIST_PKG = ROOT / "dist" / "SwarmNetChat"

datas = [
    (str(CHAT / "chat_page.html"), "."),
    (str(CHAT / "THIRD_PARTY_NOTICES.txt"), "."),
    (str(SWARM / "assets"), "assets"),
    (str(DIST_PKG / "bin" / "swarmnet-mesh.exe"), "bin"),
    (str(SWARM / "requirements-node.txt"), "."),
    (str(SWARM / "requirements-node-amd.txt"), "."),
    (str(DIST_PKG / "build-flavor.txt"), "."),
]
hidden = []
qt_datas, qt_binaries, qt_hidden = collect_all("PyQt6.QtWebEngineWidgets")
qt_core_datas, qt_core_binaries, qt_core_hidden = collect_all("PyQt6.QtWebEngineCore")
hidden += qt_hidden + qt_core_hidden
hidden += collect_submodules("swarmnet_core")
hidden += collect_submodules("pip")
hidden += [
    "chat_app", "chat_installer", "chat_state", "chat_update", "chat_version", "chat_window",
    "pystray", "PIL", "PIL.Image", "numpy", "tkinter", "tkinter.ttk",
    "PyQt6.QtCore", "PyQt6.QtGui", "PyQt6.QtWidgets",
    "PyQt6.QtWebEngineCore", "PyQt6.QtWebEngineWidgets",
    "tkinter.filedialog", "tkinter.messagebox", "tkinter.simpledialog",
]
# Desktop-only modules must never enter the Chat executable.
excludes = [
    "swarmnet_core.coordinator", "swarmnet_core.panel", "swarmnet_core.tray",
    "swarmnet_core.service", "swarmnet_core.client", "swarmnet_core.doctor",
    # Qt modules Chat does not use. WebEngine, Widgets, Gui, Core, Network,
    # PrintSupport, Positioning, Qml, Quick, and WebChannel stay available
    # because Qt WebEngine may load them through its own runtime.
    "PyQt6.QtBluetooth", "PyQt6.QtDBus", "PyQt6.QtDesigner", "PyQt6.QtHelp",
    "PyQt6.QtMultimedia", "PyQt6.QtMultimediaWidgets", "PyQt6.QtNfc",
    "PyQt6.QtOpenGL", "PyQt6.QtOpenGLWidgets", "PyQt6.QtPdf", "PyQt6.QtPdfWidgets",
    "PyQt6.QtRemoteObjects", "PyQt6.QtSensors", "PyQt6.QtSerialPort",
    "PyQt6.QtSpatialAudio", "PyQt6.QtSql", "PyQt6.QtSvg", "PyQt6.QtSvgWidgets",
    "PyQt6.QtTest", "PyQt6.QtTextToSpeech", "PyQt6.QtWebSockets", "PyQt6.QtXml",
]

a = Analysis(
    [str(CHAT / "onefile_main.py")],
    pathex=[str(CHAT), str(SWARM)],
    binaries=qt_binaries + qt_core_binaries,
    datas=datas + qt_datas + qt_core_datas,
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
