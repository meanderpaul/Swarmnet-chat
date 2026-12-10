"""Power source and sleep prevention on Linux and Windows.

PowerState: are we on mains power, and how full is the battery (from /sys/class/power_supply).
SleepGuard: holds a systemd-logind inhibitor lock (via `systemd-inhibit`) so the PC can't
suspend or hibernate while it's part of a running training job. Releasing the lock gives
normal sleep behaviour back. Lid-close sleep is only blocked if the owner opts in.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PS = Path("/sys/class/power_supply")


@dataclass
class PowerState:
    on_ac: bool | None          # None = can't tell (desktop without power_supply entries counts as AC)
    battery_pct: float | None   # None = no battery

    @property
    def has_battery(self) -> bool:
        return self.battery_pct is not None


def read_power(simulated: str | None = None) -> PowerState:
    """simulated: 'ac' / 'battery:55' for testing (SWARMNET_SIM_POWER)."""
    sim = simulated if simulated is not None else os.environ.get("SWARMNET_SIM_POWER")
    if sim:
        if sim.startswith("battery"):
            pct = float(sim.split(":")[1]) if ":" in sim else 60.0
            return PowerState(False, pct)
        return PowerState(True, None)
    if sys.platform == "win32":
        return _windows_power()
    if not sys.platform.startswith("linux") or not PS.exists():
        return PowerState(None, None)
    ac_online, pcts, any_mains = False, [], False
    for d in PS.iterdir():
        try:
            kind = (d / "type").read_text().strip()
        except OSError:
            continue
        if kind == "Mains":
            any_mains = True
            try:
                ac_online |= (d / "online").read_text().strip() == "1"
            except OSError:
                pass
        elif kind == "Battery":
            # Skip mouse/keyboard batteries (scope=Device).
            try:
                if (d / "scope").read_text().strip().lower() == "device":
                    continue
            except OSError:
                pass
            try:
                pcts.append(float((d / "capacity").read_text().strip()))
            except (OSError, ValueError):
                pass
    if not pcts:                       # desktop PC: no battery -> always on mains
        return PowerState(True, None)
    pct = sum(pcts) / len(pcts)
    return PowerState(ac_online if any_mains else None, pct)


def _windows_power() -> PowerState:
    try:
        import ctypes

        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

        st = SYSTEM_POWER_STATUS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
            return PowerState(None, None)
        if st.BatteryFlag & 128 or st.BatteryLifePercent == 255:      # no system battery
            return PowerState(True, None)
        on_ac = {0: False, 1: True}.get(st.ACLineStatus)
        return PowerState(on_ac, float(st.BatteryLifePercent))
    except Exception:
        return PowerState(None, None)


class SleepGuard:
    """Linux: systemd-inhibit lock. Windows: SetThreadExecutionState(ES_SYSTEM_REQUIRED),
    which blocks idle sleep and hibernate (lid close follows the Windows power plan)."""

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def __init__(self, who: str = "SwarmNet"):
        self.who = who
        self.proc: subprocess.Popen | None = None
        self.what = ""
        self.win = sys.platform == "win32"
        self.win_held = False
        self.available = self.win or bool(shutil.which("systemd-inhibit"))
        self.error = "" if self.available else "systemd-inhibit not found"

    @property
    def held(self) -> bool:
        if self.win:
            return self.win_held
        return self.proc is not None and self.proc.poll() is None

    def hold(self, why: str, lid: bool = False) -> None:
        if self.win:
            # Must be called from a long-lived thread; the agent's main loop is one.
            import ctypes
            ok = ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
            self.win_held = bool(ok)
            self.error = "" if ok else "SetThreadExecutionState failed"
            self.what = "sleep"
            return
        what = "sleep:idle" + (":handle-lid-switch" if lid else "")
        if self.held and what == self.what:
            return
        self.release()
        if not self.available:
            return
        try:
            self.proc = subprocess.Popen(
                ["systemd-inhibit", f"--what={what}", f"--who={self.who}", f"--why={why}",
                 "--mode=block", "sleep", "infinity"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
            self.what = what
            self.error = ""
        except OSError as e:
            self.proc, self.error = None, str(e)

    def check(self) -> None:
        """Notice if the lock process died (e.g. polkit refused the lid-switch lock)."""
        if self.win:
            return
        if self.proc is not None and self.proc.poll() is not None:
            err = (self.proc.stderr.read() or b"").decode(errors="replace").strip() if self.proc.stderr else ""
            self.error = err.splitlines()[-1] if err else f"inhibitor exited ({self.proc.returncode})"
            self.proc = None

    def release(self) -> None:
        if self.win:
            if self.win_held:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            self.win_held = False
            self.what = ""
            return
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except OSError:
                    self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
            self.what = ""
