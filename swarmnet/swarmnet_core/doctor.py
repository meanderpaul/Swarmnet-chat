"""Check that this PC is ready to be a training node. Run: python swarmnet.py doctor --coordinator URL"""

from __future__ import annotations

import importlib
import json
import platform
import socket
import sys
import urllib.parse
import urllib.request

MIN = {"transformers": (4, 51), "peft": (0, 13), "bitsandbytes": (0, 45), "torch": (2, 3)}


def _ver(mod) -> tuple[int, ...]:
    out = []
    for part in getattr(mod, "__version__", "0").split(".")[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits or 0))
    return tuple(out)


def check(coordinator: str | None) -> int:
    bad = 0

    def line(ok: bool, msg: str) -> None:
        nonlocal bad
        bad += 0 if ok else 1
        print(("  OK   " if ok else "  FIX  ") + msg)

    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}")
    line(sys.version_info >= (3, 10), "Python 3.10 or newer")
    if platform.system() != "Linux":
        print("  NOTE training nodes are built and tested for Linux (Ubuntu) first. The agent and "
              "dashboard run anywhere; Windows GPU training is untested in SwarmNet.")
    try:
        from .gpu_capability import detect_cpu_capability
        cpu = detect_cpu_capability()
        print(f"       CPU helper: {cpu.cores} cores / {cpu.threads} threads, offer up to "
              f"{cpu.max_threads} threads; RAM {cpu.ram_free_mb/1024:.1f}/{cpu.ram_total_mb/1024:.1f} GB free/total, "
              f"SwarmNet RAM cap {cpu.ram_cap_mb/1024:.1f} GB after owner reserve")
    except Exception:
        pass

    versions = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors", "huggingface_hub"):
        try:
            m = importlib.import_module(name)
            versions[name] = m.__version__
            need = MIN.get(name)
            line(need is None or _ver(m) >= need,
                 f"{name} {m.__version__}" + (f" (need >= {'.'.join(map(str, need))})" if need else ""))
        except Exception as e:
            line(False, f"{name} missing ({type(e).__name__}) — pip install -r requirements-node.txt")

    try:
        import torch
        cuda = torch.cuda.is_available()
        hip = getattr(torch.version, "hip", None)
        backend = "ROCm/HIP" if hip else "CUDA"
        line(cuda, f"PyTorch sees a {backend} GPU" if cuda else
             "PyTorch can't see a GPU backend (CPU-only torch build, or ROCm/CUDA not installed?)")
        if cuda:
            p = torch.cuda.get_device_properties(0)
            print(f"       {p.name}, {p.total_memory / 2**30:.1f} GB, backend {backend} "
                  f"{hip or torch.version.cuda}")
            if hip:
                print("       AMD note: torch.cuda is the HIP-backed API on ROCm. SwarmNet still treats "
                      "AMD work as staged until this doctor pass and a real inference/training test succeed; "
                      "then the owner may set SWARMNET_AMD_VERIFIED=1 for this machine.")
            elif p.major < 8:
                print("       (pre-Ampere card: no bf16, training runs in fp16 — that's handled)")
            try:
                import bitsandbytes as bnb
                x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
                lin = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.float16, quant_type="nf4").cuda()
                lin(x)
                line(True, "bitsandbytes 4-bit works on this GPU")
            except Exception as e:
                line(False, f"bitsandbytes 4-bit failed: {e}")
        try:
            import numpy  # noqa: F401  (SwarmNet's stage link sends tensors as numpy bytes)
            line(True, "numpy (for SwarmNet's link between training PCs)")
        except ImportError:
            line(False, "numpy is missing; re-run setup")
    except Exception:
        pass

    try:
        from .gpu import make_monitor
        r = make_monitor().read()
        line(r is not None, f"GPU monitoring ({r.name}, {r.used_mb:.0f}/{r.total_mb:.0f} MB used)" if r else "GPU monitoring")
    except Exception as e:
        line(False, f"GPU monitoring: {e}")

    from .idle import user_idle_seconds
    idle = user_idle_seconds()
    print(f"  {'OK  ' if idle is not None else 'NOTE'} keyboard/mouse idle detection "
          + (f"({idle:.0f}s idle)" if idle is not None else
             "unavailable — on X11: sudo apt install xprintidle (without it the PC always counts as idle)"))

    if coordinator:
        try:
            with urllib.request.urlopen(coordinator.rstrip("/") + "/api/state", timeout=5) as r:
                n = len(json.load(r)["nodes"])
            line(True, f"coordinator reachable ({n} node(s) registered)")
            host = urllib.parse.urlparse(coordinator).hostname
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((host, 9))
                print(f"       this PC's LAN address towards it: {s.getsockname()[0]}")
        except Exception as e:
            line(False, f"coordinator at {coordinator} not reachable: {e}")

    print("\nAll good." if not bad else f"\n{bad} thing(s) to fix.")
    return 1 if bad else 0
