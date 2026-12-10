"""GPU readings across vendors: NVML/nvidia-smi, AMD SMI/ROCm SMI, Windows adapter detection, or simulation."""

from __future__ import annotations

import json
import os
import platform
import random
import shutil
import subprocess
import time
from dataclasses import dataclass, field

from .gpu_capability import GpuCapability, capability_for

def _hidden_kwargs() -> dict:
    """Console probes must never flash CMD windows from the windowed Chat app."""
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _run_hidden(cmd, **kwargs):
    return subprocess.run(cmd, **kwargs, **_hidden_kwargs())


@dataclass
class GpuProcess:
    pid: int
    name: str
    used_mb: float


@dataclass
class GpuReading:
    index: int
    name: str
    total_mb: float
    used_mb: float
    util_pct: float
    temp_c: float
    power_w: float
    processes: list[GpuProcess] = field(default_factory=list)
    vendor: str = "nvidia"
    backend: str = "cuda"
    signals: list[str] = field(default_factory=lambda: ["vram", "utilization", "temperature", "processes"])

    @property
    def capability(self) -> GpuCapability:
        return capability_for(self.vendor, self.backend, self.signals)

    @property
    def free_mb(self) -> float:
        return self.total_mb - self.used_mb


class GpuMonitor:
    def read(self) -> GpuReading | None:  # pragma: no cover - interface
        raise NotImplementedError


class NvmlMonitor(GpuMonitor):
    def __init__(self, index: int = 0):
        import pynvml  # provided by the nvidia-ml-py package
        self.nv = pynvml
        pynvml.nvmlInit()
        self.index = index
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)

    def read(self) -> GpuReading:
        nv, h = self.nv, self.h
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        util = nv.nvmlDeviceGetUtilizationRates(h)
        try:
            temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        except nv.NVMLError:
            temp = 0
        try:
            power = nv.nvmlDeviceGetPowerUsage(h) / 1000
        except nv.NVMLError:
            power = 0
        procs = []
        for getter in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            try:
                for p in getattr(nv, getter)(h):
                    used = (p.usedGpuMemory or 0) / 2**20
                    procs.append(GpuProcess(p.pid, _proc_name(p.pid), used))
            except nv.NVMLError:
                pass
        name = nv.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        return GpuReading(self.index, name, mem.total / 2**20, mem.used / 2**20,
                          util.gpu, temp, power, procs)


class SmiMonitor(GpuMonitor):
    def __init__(self, index: int = 0):
        self.index = index
        self._cached: tuple[float, GpuReading | None] = (0.0, None)

    def read(self) -> GpuReading | None:
        now = time.time()
        if now - self._cached[0] < 5:
            return self._cached[1]
        reading = self._read_once()
        self._cached = (now, reading)
        return reading

    def _read_once(self) -> GpuReading | None:
        q = "name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw"
        try:
            out = _run_hidden(["nvidia-smi", f"--id={self.index}", f"--query-gpu={q}",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            name, total, used, util, temp, power = [x.strip() for x in out.split(",")]
            procs = []
            pout = _run_hidden(["nvidia-smi", f"--id={self.index}",
                                   "--query-compute-apps=pid,process_name,used_memory",
                                   "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5).stdout
            for line in pout.strip().splitlines():
                pid, pname, mem = [x.strip() for x in line.split(",")]
                procs.append(GpuProcess(int(pid), os.path.basename(pname), _num(mem)))
            return GpuReading(self.index, name, _num(total), _num(used), _num(util),
                              _num(temp), _num(power), procs)
        except Exception:
            return None


class SimulatedMonitor(GpuMonitor):
    """Fake GPU for testing the dashboard and throttling on a machine without NVIDIA hardware.

    Set SWARMNET_SIM_GAME=1 (or create the file named by SWARMNET_SIM_GAME_FILE) to pretend
    a game just started using the GPU.
    """

    def __init__(self, name: str = "Simulated RTX", total_mb: float = 8192):
        self.name, self.total_mb = name, total_mb
        self.own_mb = 0.0
        self.game_file = os.environ.get("SWARMNET_SIM_GAME_FILE", "")

    def read(self) -> GpuReading:
        game = os.environ.get("SWARMNET_SIM_GAME") == "1" or (self.game_file and os.path.exists(self.game_file))
        procs = []
        used = 350 + self.own_mb
        util = random.uniform(1, 4)
        if self.own_mb:
            procs.append(GpuProcess(os.getpid(), "python", self.own_mb))
            util += 60
        if game:
            procs.append(GpuProcess(4242, "game.exe", 3500))
            used += 3500
            util = min(100, util + 85)
        return GpuReading(0, self.name, self.total_mb, used, util, 55 + util / 4, 20 + util * 1.2, procs, "simulated", "simulated")


def _num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return 0.0


def _proc_name(pid: int) -> str:
    try:
        import psutil  # optional
        return psutil.Process(pid).name()
    except Exception:
        pass
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return str(pid)


def _deep_find(obj, keys):
    """First value whose key contains any of keys, searching nested dicts/lists."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            lk = str(k).lower()
            if any(key in lk for key in keys) and not isinstance(v, (dict, list)):
                return v
        for v in obj.values():
            found = _deep_find(v, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _deep_find(v, keys)
            if found is not None:
                return found
    return None


def _mb(value) -> float:
    """Parse AMD SMI memory values, which may be bytes, MB, or strings with units."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        v = float(value)
        return v / 2**20 if v > 10_000_000 else v
    text = str(value).strip().lower().replace(",", "")
    mult = 1.0
    for suffix, m in (("gib", 1024), ("gb", 1024), ("mib", 1), ("mb", 1), ("kib", 1/1024), ("kb", 1/1024), ("b", 1/2**20)):
        if text.endswith(suffix):
            mult = m
            text = text[:-len(suffix)].strip()
            break
    value = _num(text)
    if mult == 1.0 and value > 10_000_000:  # bare byte count, common in rocm-smi JSON
        return value / 2**20
    return value * mult


def parse_amd_smi_json(data, index: int = 0) -> GpuReading | None:
    """Parse amd-smi/rocm-smi JSON variants into a vendor-neutral reading.

    AMD tool output shapes vary by ROCm release, so this intentionally reads
    named fields defensively and records which throttle signals were present.
    Missing temperature/utilization stays missing in `signals`; throttle code
    treats that as degraded rather than pretending the card is cool and idle.
    """
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None
    cards = data
    if isinstance(data, dict):
        for key in ("gpu_data", "gpus", "devices", "cards", "data"):
            if isinstance(data.get(key), list):
                cards = data[key]
                break
        else:
            # rocm-smi --json commonly keys cards as card0, card1, ...
            keyed = [v for k, v in sorted(data.items()) if str(k).lower().startswith("card")]
            cards = keyed or [data]
    if not isinstance(cards, list) or index >= len(cards) or not isinstance(cards[index], dict):
        return None
    c = cards[index]
    name = _deep_find(c, ("product name", "card series", "device name", "gpu name", "name")) or "AMD GPU"
    total = _mb(_deep_find(c, ("vram total", "total vram", "memory total", "total memory", "vram_total")))
    used = _mb(_deep_find(c, ("vram used", "used vram", "memory used", "used memory", "vram_used")))
    if not total:
        # Some outputs report used percent instead of absolute used memory.
        pct = _deep_find(c, ("vram%", "memory use", "mem use"))
        if pct is not None and total:
            used = total * _num(str(pct).rstrip("%")) / 100
    util_raw = _deep_find(c, ("gpu use", "gfx activity", "gpu utilization", "utilization", "gpu%"))
    temp_raw = _deep_find(c, ("temperature", "temp"))
    power_raw = _deep_find(c, ("power",))
    signals = []
    if total:
        signals.append("vram")
    if util_raw is not None:
        signals.append("utilization")
    if temp_raw is not None:
        signals.append("temperature")
    procs = []
    raw_procs = _deep_find(c, ("processes", "pids"))
    if isinstance(raw_procs, list):
        for item in raw_procs:
            if isinstance(item, dict):
                pid = _deep_find(item, ("pid",))
                if pid is not None:
                    procs.append(GpuProcess(int(_num(pid)), str(_deep_find(item, ("name", "process")) or pid),
                                            _mb(_deep_find(item, ("vram", "memory")))))
        if procs:
            signals.append("processes")
    return GpuReading(index, str(name), total, used, _num(str(util_raw).rstrip("%")) if util_raw is not None else 0,
                      _num(str(temp_raw).rstrip("c")) if temp_raw is not None else 0,
                      _num(str(power_raw).rstrip("w")) if power_raw is not None else 0,
                      procs, "amd", "rocm", signals)


def parse_windows_amd_adapters(data, index: int = 0) -> GpuReading | None:
    """Windows detection only: name and nominal VRAM, no compute claim."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None
    rows = data if isinstance(data, list) else [data]
    amd = [r for r in rows if isinstance(r, dict) and
           any(x in str(r.get("Name", "")).lower() for x in ("amd", "radeon"))]
    if index >= len(amd):
        return None
    r = amd[index]
    total = _mb(r.get("AdapterRAM"))
    return GpuReading(index, str(r.get("Name") or "AMD GPU"), total, 0, 0, 0, 0, [],
                      "amd", "unknown", ["vram"] if total else [])


class AmdSmiMonitor(GpuMonitor):
    """AMD Linux monitor through amd-smi, falling back to rocm-smi."""

    def __init__(self, index: int = 0):
        self.index = index
        self.tool = shutil.which("amd-smi") or shutil.which("rocm-smi")
        if not self.tool:
            raise RuntimeError("amd-smi/rocm-smi not found")

    def read(self) -> GpuReading | None:
        commands = []
        if os.path.basename(self.tool).startswith("amd"):
            commands.append([self.tool, "metric", "--json"])
            commands.append([self.tool, "static", "--json"])
        commands.append([self.tool, "--showproductname", "--showmeminfo", "vram",
                         "--showuse", "--showtemp", "--showpower", "--showpids", "--json"])
        for cmd in commands:
            try:
                out = _run_hidden(cmd, capture_output=True, text=True, timeout=8).stdout
                reading = parse_amd_smi_json(out, self.index)
                if reading and (reading.total_mb or reading.name != "AMD GPU"):
                    return reading
            except Exception:
                continue
        return None


class WindowsAmdMonitor(GpuMonitor):
    """Detect an AMD adapter on Windows without claiming ROCm training works."""

    def __init__(self, index: int = 0):
        self.index = index
        self._cached: tuple[float, GpuReading | None] = (0.0, None)
        if platform.system() != "Windows":
            raise RuntimeError("Windows only")

    def read(self) -> GpuReading | None:
        now = time.time()
        if now - self._cached[0] < 30:
            return self._cached[1]
        reading = self._read_once()
        self._cached = (now, reading)
        return reading

    def _read_once(self) -> GpuReading | None:
        script = ("Get-CimInstance Win32_VideoController | "
                  "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress")
        try:
            out = _run_hidden(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script],
                                 capture_output=True, text=True, timeout=8).stdout
            return parse_windows_amd_adapters(out, self.index)
        except Exception:
            return None


def detect_amd_name() -> str:
    """Best-effort AMD adapter name for installer messages; no driver changes."""
    for monitor in (AmdSmiMonitor, WindowsAmdMonitor):
        try:
            r = monitor().read()
            if r:
                return r.name
        except Exception:
            pass
    return ""


class NoGpuMonitor(GpuMonitor):
    """Presence-only fallback: heartbeat and chat still work with no supported GPU."""
    def read(self) -> GpuReading | None:
        return None


def make_monitor(index: int = 0, simulate: bool = False, sim_total_mb: float = 8192,
                 allow_missing: bool = False) -> GpuMonitor:
    if simulate:
        return SimulatedMonitor(total_mb=sim_total_mb)
    try:
        return NvmlMonitor(index)
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        return SmiMonitor(index)
    for monitor in (AmdSmiMonitor, WindowsAmdMonitor):
        try:
            m = monitor(index)
            if m.read() is not None:
                return m
        except Exception:
            pass
    if allow_missing:
        return NoGpuMonitor()
    raise RuntimeError("No supported GPU found (NVIDIA NVML/nvidia-smi or AMD amd-smi/rocm-smi; "
                       "or run with --simulate).")


def wait_s(seconds: float) -> None:
    time.sleep(seconds)
