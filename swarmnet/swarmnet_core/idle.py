"""How long since the person last touched keyboard or mouse, per platform.

Returns None when it can't be measured (e.g. a headless Linux box), which the
throttle treats as "nobody is using this machine".
"""

from __future__ import annotations

import shutil
import subprocess
import sys


def user_idle_seconds() -> float | None:
    if sys.platform == "win32":
        return _windows_idle()
    if sys.platform == "darwin":
        return _mac_idle()
    return _linux_idle()


def _windows_idle() -> float | None:
    try:
        import ctypes

        class LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        lii = LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(LASTINPUTINFO)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            return None
        millis = ctypes.windll.kernel32.GetTickCount() - lii.dwTime
        return millis / 1000.0
    except Exception:
        return None


def _linux_idle() -> float | None:
    # X11: xprintidle (sudo apt install xprintidle). Wayland/GNOME: Mutter's IdleMonitor over D-Bus.
    if shutil.which("xprintidle"):
        try:
            out = subprocess.run(["xprintidle"], capture_output=True, text=True, timeout=2)
            if out.returncode == 0:
                return int(out.stdout.strip()) / 1000.0
        except Exception:
            pass
    if shutil.which("gdbus"):
        try:
            out = subprocess.run(
                ["gdbus", "call", "--session", "--dest", "org.gnome.Mutter.IdleMonitor",
                 "--object-path", "/org/gnome/Mutter/IdleMonitor/Core",
                 "--method", "org.gnome.Mutter.IdleMonitor.GetIdletime"],
                capture_output=True, text=True, timeout=2)
            if out.returncode == 0:
                # output looks like "(uint64 12345,)"
                digits = "".join(ch for ch in out.stdout if ch.isdigit())
                return int(digits) / 1000.0 if digits else None
        except Exception:
            pass
    return _logind_idle()


def _logind_idle() -> float | None:
    """Works without a display connection (e.g. from a systemd service): the desktop sets
    IdleHint once the screen blanks, so this only knows "idle since X" after that point."""
    if not shutil.which("loginctl"):
        return None
    try:
        import time
        out = subprocess.run(["loginctl", "list-sessions", "--no-legend"], capture_output=True,
                             text=True, timeout=2).stdout
        best = None
        for line in out.splitlines():
            sid = line.split()[0]
            props = subprocess.run(["loginctl", "show-session", sid, "-p", "Type", "-p", "Active",
                                    "-p", "IdleHint", "-p", "IdleSinceHint"],
                                   capture_output=True, text=True, timeout=2).stdout
            d = dict(l.split("=", 1) for l in props.splitlines() if "=" in l)
            if d.get("Type") not in ("x11", "wayland") or d.get("Active") != "yes":
                continue
            if d.get("IdleHint") != "yes":
                return 0.0                      # an active graphical session that isn't idle
            since = int(d.get("IdleSinceHint", "0") or 0) / 1e6
            idle = max(0.0, time.time() - since) if since else 1e9
            best = idle if best is None else min(best, idle)
        return best
    except Exception:
        return None


def _mac_idle() -> float | None:
    try:
        out = subprocess.run(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=2).stdout
        for line in out.splitlines():
            if "HIDIdleTime" in line:
                return int(line.split("=")[-1].strip()) / 1e9
    except Exception:
        pass
    return None
