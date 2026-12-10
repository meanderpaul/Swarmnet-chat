"""Decide how hard this PC may work right now: full, gentle (duty-cycled) or paused.

Rules, first match wins:
  1. Paused by the owner, or outside the allowed hours        -> paused
     Laptop unplugged (default policy), or battery low          -> paused
  2. A listed game / app is using the GPU                     -> paused
  3. Other programs hold enough VRAM that our slice won't fit
     next to them, or other GPU use is heavy                  -> paused
  4. Someone is using the PC (keyboard/mouse recently)        -> gentle (or paused if duty is 0)
  5. GPU running hot                                          -> gentle
  6. Otherwise                                                -> full

Pausing happens at once; going back to work waits until the reason has been gone
for `resume_delay_s`, so a game's loading screen doesn't make the miner flap.
If a pause is caused by memory pressure and lasts `evict_after_s`, the node
releases its VRAM entirely (stops its trainer; the job resumes from the last checkpoint).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

from .gpu import GpuReading

FULL, GENTLE, PAUSED = "full", "gentle", "paused"
DESKTOP_RESERVE_MB = 600


@dataclass
class NodeSettings:
    vram_cap_gb: float = 6.0            # most VRAM SwarmNet may ever use on this GPU
    paused: bool = False                # owner's manual pause
    active_hours: str = ""              # e.g. "22-08" = only 10pm-8am; empty = any time
    user_idle_s: int = 120              # no input for this long = PC counts as idle
    duty_when_active: float = 0.35      # share of time to work while someone uses the PC (0 = pause)
    max_temp_c: int = 83                # above this, drop to gentle
    busy_util_pct: int = 40             # other apps' GPU load that counts as "busy" (when we're idle)
    foreign_vram_pause_mb: int = 1500   # other apps' VRAM above this (beyond desktop) = pause
    game_processes: list[str] = field(default_factory=lambda: [
        "eldenring", "cs2", "valorant", "fortnite", "gta5", "rdr2", "cyberpunk2077",
        "minecraft", "javaw", "acu", "assassinscreed", "obs64", "obs", "blender", "davinciresolve"])
    resume_delay_s: int = 30
    evict_after_s: int = 120            # paused this long with VRAM pressure -> release VRAM
    on_battery: str = "pause"           # laptops unplugged: "pause", "gentle" or "run"
    min_battery_pct: int = 50           # below this on battery: always pause
    prevent_sleep: bool = True          # block suspend/hibernate while in a running job (on mains)
    prevent_lid_sleep: bool = False     # also keep running with the laptop lid closed
    cpu_max_threads: int = 0            # CPU helper cap; 0 = owner-first automatic cap
    ram_cap_gb: float = 0               # RAM SwarmNet may offer; 0 = owner-reserve automatic cap

    @classmethod
    def from_dict(cls, d: dict) -> "NodeSettings":
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                cur = getattr(s, k)
                try:
                    if isinstance(cur, bool):
                        v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
                    elif isinstance(cur, int):
                        v = int(float(v))
                    elif isinstance(cur, float):
                        v = float(v)
                    elif isinstance(cur, list) and isinstance(v, str):
                        v = [x.strip() for x in v.split(",") if x.strip()]
                except (TypeError, ValueError):
                    continue
                setattr(s, k, v)
        s.duty_when_active = min(1.0, max(0.0, s.duty_when_active))
        if s.on_battery not in ("pause", "gentle", "run"):
            s.on_battery = "pause"
        return s

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ThrottleDecision:
    state: str
    duty: float
    reason: str
    evict: bool = False
    pressure: bool = False


def _matches(proc_name: str, patterns: list[str]) -> bool:
    stem = proc_name.lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if stem.endswith(".exe"):
        stem = stem[:-4]
    return any(p and stem.startswith(p.lower()) for p in patterns)


def in_active_hours(spec: str, hour: int) -> bool:
    spec = (spec or "").strip()
    if not spec:
        return True
    try:
        a, b = (int(x) for x in spec.split("-"))
    except ValueError:
        return True
    if a == b:
        return True
    return a <= hour < b if a < b else (hour >= a or hour < b)


class Throttle:
    def __init__(self, now=time.time):
        self.now = now
        self.state = FULL
        self.clear_since: float | None = None   # when the last pause reason went away
        self.pressure_since: float | None = None

    def decide(self, s: NodeSettings, g: GpuReading | None, idle_s: float | None,
               own_pids: set[int], own_mb: float,
               running: list[str] | None = None, power=None) -> ThrottleDecision:
        raw = self._raw(s, g, idle_s, own_pids, own_mb, running or [], power)
        t = self.now()

        # Track memory pressure for eviction.
        if raw.pressure:
            self.pressure_since = self.pressure_since or t
        else:
            self.pressure_since = None
        evict = bool(self.pressure_since and t - self.pressure_since >= s.evict_after_s)

        if raw.state == PAUSED:
            self.state, self.clear_since = PAUSED, None
            return ThrottleDecision(PAUSED, 0.0, raw.reason, evict, raw.pressure)

        if self.state == PAUSED:
            self.clear_since = self.clear_since or t
            wait = s.resume_delay_s - (t - self.clear_since)
            if wait > 0:
                return ThrottleDecision(PAUSED, 0.0, f"Resuming in {int(wait) + 1}s")
        self.state = raw.state
        return raw

    def _raw(self, s, g, idle_s, own_pids, own_mb, running, power) -> ThrottleDecision:
        dec = self._rules(s, g, idle_s, own_pids, own_mb, running, power)
        # On battery in "gentle" mode, never run harder than the gentle duty cycle.
        if power is not None and power.on_ac is False and s.on_battery == "gentle" and dec.state == FULL:
            return ThrottleDecision(GENTLE, min(0.35, s.duty_when_active or 0.35),
                                    f"On battery ({power.battery_pct:.0f}%) — gentle")
        return dec

    def _rules(self, s, g, idle_s, own_pids, own_mb, running, power) -> ThrottleDecision:
        if s.paused:
            return ThrottleDecision(PAUSED, 0.0, "Paused by you")
        if not in_active_hours(s.active_hours, time.localtime(self.now()).tm_hour):
            return ThrottleDecision(PAUSED, 0.0, f"Outside allowed hours ({s.active_hours})")
        if power is not None and power.on_ac is False:
            pct = power.battery_pct if power.battery_pct is not None else 0
            if s.on_battery == "pause" or pct < s.min_battery_pct:
                # pressure=True: if it stays unplugged, give the VRAM back and let the laptop sleep.
                return ThrottleDecision(PAUSED, 0.0, f"On battery ({pct:.0f}%)", pressure=True)
        if g is None:
            return ThrottleDecision(PAUSED, 0.0, "Can't read the GPU")

        foreign = [p for p in g.processes if p.pid not in own_pids]
        # A listed app counts whether the GPU driver reports it or it's just running
        # (Windows often hides which process owns GPU memory).
        names = [p.name for p in foreign] + list(running)
        games = [n for n in names if _matches(n, s.game_processes)]
        if games:
            return ThrottleDecision(PAUSED, 0.0, f"{games[0]} is using the GPU", pressure=True)

        # VRAM held by everything except us. Windows (WDDM) often hides per-process
        # memory, so fall back to device total minus what our trainer reported.
        foreign_mb = max(0.0, g.used_mb - own_mb)
        # Never plan on the last ~600 MB of the card: the desktop and driver need it.
        cap_mb = min(s.vram_cap_gb * 1024, g.total_mb - DESKTOP_RESERVE_MB)
        if foreign_mb > s.foreign_vram_pause_mb:
            return ThrottleDecision(PAUSED, 0.0,
                                    f"Other apps are using {foreign_mb / 1024:.1f} GB of VRAM",
                                    pressure=g.total_mb - foreign_mb < cap_mb)
        if g.total_mb - foreign_mb < min(cap_mb, own_mb or cap_mb):
            return ThrottleDecision(PAUSED, 0.0, "Not enough free VRAM for our slice", pressure=True)
        if own_mb == 0 and "utilization" in g.signals and g.util_pct > s.busy_util_pct:
            return ThrottleDecision(PAUSED, 0.0, f"GPU busy ({g.util_pct:.0f}%) with other apps")
        missing = [x for x in ("utilization", "temperature") if x not in g.signals]
        if missing:
            # Degraded owner protection: without heat/load signals we do not
            # pretend the card is cool and idle. Game-process, battery, hours,
            # manual pause, and VRAM rules above still pause immediately.
            return ThrottleDecision(GENTLE, min(0.35, s.duty_when_active or 0.35),
                                    f"{g.vendor.upper()} {'/'.join(missing)} signal unavailable: gentle")

        if idle_s is not None and idle_s < s.user_idle_s:
            if s.duty_when_active <= 0:
                return ThrottleDecision(PAUSED, 0.0, "Someone is using this PC")
            return ThrottleDecision(GENTLE, s.duty_when_active,
                                    f"Someone is using this PC — working {s.duty_when_active:.0%} of the time")
        if g.temp_c and g.temp_c >= s.max_temp_c:
            return ThrottleDecision(GENTLE, 0.5, f"GPU hot ({g.temp_c:.0f}°C)")
        return ThrottleDecision(FULL, 1.0, "Idle — full speed")
