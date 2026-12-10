"""Vendor-neutral GPU capability model.

A reading says what the hardware is doing now. A capability says what work
SwarmNet may safely assign to it. The distinction matters for AMD: detecting a
Radeon card is not proof that this build's PyTorch, bitsandbytes NF4, memory
cap, and throttle signals work on that card and operating system.

Support levels are deliberately small:
  supported   scheduler may assign this kind of work
  staged      code path exists or is planned, but scheduler must not assign yet
  unsupported scheduler must not assign this kind of work
"""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass, field

SUPPORTED = "supported"
STAGED = "staged"
UNSUPPORTED = "unsupported"
LEVELS = {SUPPORTED, STAGED, UNSUPPORTED}
VENDORS = {"nvidia", "amd", "intel", "apple", "simulated", "unknown"}
BACKENDS = {"cuda", "rocm", "vulkan", "directml", "metal", "simulated", "none", "unknown"}


@dataclass
class GpuCapability:
    vendor: str = "unknown"
    backend: str = "unknown"
    inference: str = UNSUPPORTED
    training: str = UNSUPPORTED
    quantization: list[str] = field(default_factory=list)
    throttle_signals: list[str] = field(default_factory=list)
    status: str = "chat-only"
    reason: str = "No supported GPU compute backend detected."

    def __post_init__(self):
        self.vendor = self.vendor.lower() if isinstance(self.vendor, str) else "unknown"
        if self.vendor not in VENDORS:
            self.vendor = "unknown"
        self.backend = self.backend.lower() if isinstance(self.backend, str) else "unknown"
        if self.backend not in BACKENDS:
            self.backend = "unknown"
        self.inference = self.inference if self.inference in LEVELS else UNSUPPORTED
        self.training = self.training if self.training in LEVELS else UNSUPPORTED
        self.quantization = [str(x)[:40] for x in (self.quantization or [])][:8]
        self.throttle_signals = [str(x)[:40] for x in (self.throttle_signals or [])][:12]
        self.status = str(self.status or "chat-only")[:80]
        self.reason = str(self.reason or "")[:240]

    @property
    def can_infer(self) -> bool:
        return self.inference == SUPPORTED

    @property
    def can_train(self) -> bool:
        return self.training == SUPPORTED

    def supports(self, kind: str, quantization: str | None = None) -> bool:
        if kind == "inference":
            ok = self.can_infer
        elif kind == "training":
            ok = self.can_train
        else:
            return False
        if quantization:
            ok = ok and quantization in self.quantization
        return ok

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None, gpu: dict | None = None) -> "GpuCapability":
        """Parse a heartbeat capability, with a legacy NVIDIA fallback.

        Older nodes sent only a GPU name and memory. Those builds were
        NVIDIA-only, so a missing capability on a present GPU means the old
        supported CUDA path. New AMD nodes always send a capability, and the
        scheduler must honor its staged/unsupported levels.
        """
        if isinstance(data, dict) and data:
            return cls(
                vendor=data.get("vendor", "unknown"),
                backend=data.get("backend", "unknown"),
                inference=data.get("inference", UNSUPPORTED),
                training=data.get("training", UNSUPPORTED),
                quantization=data.get("quantization") or [],
                throttle_signals=data.get("throttle_signals") or [],
                status=data.get("status", "chat-only"),
                reason=data.get("reason", ""),
            )
        if gpu:
            return cls(
                vendor="nvidia", backend="cuda", inference=SUPPORTED, training=SUPPORTED,
                quantization=["nf4"], throttle_signals=["vram", "utilization", "temperature", "processes"],
                status="training-capable", reason="Legacy NVIDIA heartbeat without capability fields.",
            )
        return cls()


def capability_for(vendor: str, backend: str, signals: list[str] | None = None,
                   system: str | None = None, verified: bool | None = None) -> GpuCapability:
    """Capability for a detected GPU.

    AMD is inference-first and staged by default. A tester who has run the
    doctor checks on that exact AMD machine may set SWARMNET_AMD_VERIFIED=1;
    only then may the scheduler assign ROCm work. Windows AMD detection alone
    never enables training.
    """
    vendor = (vendor or "unknown").lower()
    backend = (backend or "unknown").lower()
    system = system or platform.system()
    signals = signals or []
    if verified is None:
        verified = os.environ.get("SWARMNET_AMD_VERIFIED") == "1"

    if vendor == "nvidia" and backend == "cuda":
        return GpuCapability(
            vendor, backend, SUPPORTED, SUPPORTED, ["nf4"],
            signals or ["vram", "utilization", "temperature", "processes"],
            "training-capable", "NVIDIA CUDA path used by current SwarmNet training and serving.")
    if vendor == "simulated":
        return GpuCapability(
            vendor, backend, SUPPORTED, SUPPORTED, ["nf4"],
            signals or ["vram", "utilization", "temperature", "processes"],
            "training-capable", "Simulated GPU for tests.")
    if vendor == "amd" and backend == "rocm":
        if verified:
            return GpuCapability(
                vendor, backend, SUPPORTED, SUPPORTED, ["nf4"], signals,
                "training-capable",
                "AMD ROCm verified on this machine by the owner (SWARMNET_AMD_VERIFIED=1).")
        return GpuCapability(
            vendor, backend, STAGED, STAGED, ["nf4-staged"], signals,
            "amd-staged",
            "AMD ROCm detected. Inference and QLoRA training are staged until verified on this hardware.")
    if vendor == "amd":
        return GpuCapability(
            vendor, backend, STAGED, UNSUPPORTED, [], signals,
            "inference-staged",
            f"AMD GPU detected on {system}, but no verified ROCm compute backend is active. "
            "Chat-only until inference is verified; training is not assigned.")
    return GpuCapability(vendor, backend, UNSUPPORTED, UNSUPPORTED, [], signals)


@dataclass
class CpuCapability:
    """CPU help is useful, but it is not a substitute GPU.

    Supported CPU roles are deliberately off the hot GPU pipeline unless a
    future benchmark proves a specific offload helps: tokenization, sampling,
    embeddings/lm_head or KV overflow for inference, Graphify extraction and
    indexing, dataset prep, eval scoring, relay/coordinator work, and other
    background jobs. Main QLoRA stage training stays GPU work.
    """
    cores: int = 0
    threads: int = 0
    ram_total_mb: float = 0
    ram_free_mb: float = 0
    ram_reserve_mb: float = 0
    ram_cap_mb: float = 0
    roles: list[str] = field(default_factory=list)
    max_threads: int = 0
    status: str = "cpu-helper"
    reason: str = "CPU may help with background and overflow work within owner caps."

    def __post_init__(self):
        self.cores = max(0, int(self.cores or 0))
        self.threads = max(self.cores, int(self.threads or 0))
        self.ram_total_mb = max(0.0, float(self.ram_total_mb or 0))
        self.ram_free_mb = max(0.0, float(self.ram_free_mb or 0))
        # Owner reserve: keep at least 4 GB or 25% of RAM, whichever is larger,
        # outside SwarmNet's offer. Capacity is not bandwidth: RAM offload can
        # hold weights/KV, but token speed may bottleneck on system-memory bandwidth.
        default_reserve = max(4096.0, self.ram_total_mb * 0.25) if self.ram_total_mb else 4096.0
        self.ram_reserve_mb = max(0.0, float(self.ram_reserve_mb or default_reserve))
        offered = max(0.0, min(self.ram_free_mb, self.ram_total_mb - self.ram_reserve_mb))
        self.ram_cap_mb = min(offered, float(self.ram_cap_mb or offered))
        allowed = {"tokenization", "sampling", "embedding", "kv-overflow", "graphify",
                   "data-prep", "eval", "relay", "coordinator", "background",
                   "weight-staging", "cpu-offload", "dataset-cache", "checkpoint-cache",
                   "adapter-storage", "graphify-snapshot"}
        self.roles = [r for r in (self.roles or []) if r in allowed][:10]
        # Owner-first default: never offer every thread. Leave at least half
        # the machine, and at least two threads when available, for the owner.
        cap = max(1, self.threads // 2) if self.threads else 0
        self.max_threads = min(cap, int(self.max_threads or cap)) if cap else 0
        self.status = str(self.status or "cpu-helper")[:80]
        self.reason = str(self.reason or "")[:240]

    def supports(self, role: str) -> bool:
        return role in self.roles and self.max_threads > 0

    @property
    def ram_pressure(self) -> bool:
        return bool(self.ram_total_mb and self.ram_free_mb < self.ram_reserve_mb)

    def ram_can_hold(self, need_mb: float) -> bool:
        return not self.ram_pressure and need_mb <= self.ram_cap_mb

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "CpuCapability":
        if not isinstance(data, dict):
            return cls()
        return cls(cores=data.get("cores", 0), threads=data.get("threads", 0),
                   ram_total_mb=data.get("ram_total_mb", 0), ram_free_mb=data.get("ram_free_mb", 0),
                   ram_reserve_mb=data.get("ram_reserve_mb", 0), ram_cap_mb=data.get("ram_cap_mb", 0),
                   roles=data.get("roles") or [], max_threads=data.get("max_threads", 0),
                   status=data.get("status", "cpu-helper"), reason=data.get("reason", ""))


def detect_cpu_capability() -> CpuCapability:
    threads = os.cpu_count() or 0
    cores = threads
    ram_total = ram_free = 0.0
    try:
        import psutil
        cores = psutil.cpu_count(logical=False) or threads
        vm = psutil.virtual_memory()
        ram_total, ram_free = vm.total / 2**20, vm.available / 2**20
    except Exception:
        try:
            pages = os.sysconf("SC_PHYS_PAGES"); page = os.sysconf("SC_PAGE_SIZE")
            ram_total = pages * page / 2**20
        except Exception:
            pass
    roles = ["tokenization", "sampling", "graphify", "data-prep", "eval", "relay", "coordinator", "background"]
    if ram_free >= 4096:
        roles += ["embedding", "kv-overflow", "weight-staging", "dataset-cache",
                  "checkpoint-cache", "adapter-storage", "graphify-snapshot"]
    if ram_free >= 8192:
        roles.append("cpu-offload")
    return CpuCapability(cores=cores, threads=threads, ram_total_mb=ram_total,
                         ram_free_mb=ram_free, roles=roles)


def cpu_ram_offload_allowed(kind: str, cpu: CpuCapability, need_mb: float,
                            measured_slowdown_pct: float | None = None) -> tuple[bool, str]:
    """Gate CPU/RAM help so capacity does not quietly destroy throughput.

    Inference may use RAM/CPU for layers, KV cache, embeddings, sampling, and
    weight staging when it fits under the owner RAM cap. Training may use
    CPU/RAM for optimizer/checkpoint/data staging and small adapter work, but
    not as a main QLoRA stage. Any pipeline-adjacent offload needs a measured
    slowdown at or below 10%; unmeasured offload is staged, not assigned.
    """
    if cpu.ram_pressure:
        return False, "RAM pressure: free RAM is below the owner reserve."
    if need_mb > cpu.ram_cap_mb:
        return False, "Does not fit under the owner RAM cap."
    if kind in ("inference-layer", "inference-kv", "inference-cache", "embedding", "sampling", "weight-staging"):
        if measured_slowdown_pct is None:
            return False, "Inference offload is staged until token-speed slowdown is measured on this machine."
        if measured_slowdown_pct > 10:
            return False, f"Inference offload slowdown {measured_slowdown_pct:.0f}% exceeds the 10% gate."
        return True, "Inference CPU/RAM offload fits and passes the measured slowdown gate."
    if kind in ("training-optimizer", "training-checkpoint", "training-data", "adapter-small"):
        if measured_slowdown_pct is not None and measured_slowdown_pct > 10:
            return False, f"Training staging slowdown {measured_slowdown_pct:.0f}% exceeds the 10% gate."
        return True, "CPU/RAM may stage training support work; GPU still owns the QLoRA stage."
    if kind == "training-stage":
        return False, "CPU/RAM does not replace a GPU QLoRA training stage."
    return False, f"Unknown CPU/RAM offload kind: {kind}"
