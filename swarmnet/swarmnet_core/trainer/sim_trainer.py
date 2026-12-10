"""Simulated stage trainer for --simulate nodes: same files and phases as the real one, no GPU.

Lets you exercise the dashboard, throttling, eviction and auto-resume on any machine.
Stages don't talk to each other; each just pretends, and the last stage reports a loss.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

from .control import read_throttle, Status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assignment", required=True)
    ap.add_argument("--status-file", required=True)
    ap.add_argument("--throttle-file", required=True)
    ap.add_argument("--work-dir", required=True)
    a = ap.parse_args()
    asg = json.loads(Path(a.assignment).read_text())
    st = Status(a.status_file, asg["key"])
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    work = Path(a.work_dir) / asg["job_id"]
    work.mkdir(parents=True, exist_ok=True)
    ck = work / f"sim_stage{asg['rank']}.json"
    step = json.loads(ck.read_text())["step"] if asg.get("resume") and ck.exists() else 0

    n_layers = asg["layer_end"] - asg["layer_start"]
    st.set(phase="preparing", detail="checking model files", step=step, vram_reserved_mb=0, phase_pct=0)
    for i in range(1, 6):
        time.sleep(0.8)
        st.set(detail=f"downloading weights {i}/5", phase_pct=i * 16)
    st.set(phase="loading", detail=f"loading {n_layers} layers in 4-bit", phase_pct=None)
    for i in range(3):
        time.sleep(0.6)
        st.set(vram_reserved_mb=(i + 1) * 120 * n_layers / 3)
    st.set(phase="connecting", detail="waiting for the other stage(s)")
    time.sleep(1)
    reserved = min(asg["vram_cap_gb"] * 1024 * 0.85, 400 + 150 * n_layers)
    st.set(phase="training", detail="", vram_reserved_mb=reserved)

    while step < asg["steps"]:
        th = read_throttle(a.throttle_file)
        if th.get("orphaned"):
            sys.exit(3)
        if th["state"] == "paused":
            st.set(phase="paused", detail=th.get("reason", ""))
            time.sleep(1)
            continue
        t0 = time.time()
        time.sleep(0.5)
        step += 1
        crash_at = int(os.environ.get("SWARMNET_SIM_CRASH_AT", "0") or 0)
        if crash_at and step == crash_at:     # for testing the dashboard's error handling
            raise RuntimeError("CUDA out of memory. Tried to allocate 420.00 MiB (simulated)")
        loss = 2.2 * math.exp(-step / 80) + 0.9 + random.uniform(-0.04, 0.04)
        dt = time.time() - t0
        tokens = asg["seq_len"] * asg["micro_batch"] * asg["grad_accum"]
        extra = dt * (1 - th["duty"]) / max(th["duty"], 0.05)
        time.sleep(extra)
        st.set(phase="training", detail="gentle" if th["state"] == "gentle" else "", step=step,
               total_steps=asg["steps"], loss=round(loss, 4) if asg["last"] else None,
               tokens_per_s=tokens / (dt + extra))
        if step % asg["save_every"] == 0:
            ck.write_text(json.dumps({"step": step}))
    ck.write_text(json.dumps({"step": step}))
    st.set(phase="done", detail="finished")


if __name__ == "__main__":
    main()
