"""Shared helpers for trainers: read the agent's throttle file, write status for the dashboard."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

STALE_S = 30          # agent stopped updating: treat as paused
ORPHAN_S = 300        # agent gone this long: exit


def read_throttle(path: str) -> dict:
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {"state": "paused", "duty": 0.0, "reason": "no throttle file yet", "ts": 0}
    age = time.time() - d.get("ts", 0)
    if age > ORPHAN_S:
        d["orphaned"] = True
    if age > STALE_S:
        d.update(state="paused", duty=0.0, reason="node agent not responding")
    return d


class Status:
    def __init__(self, path: str, key: str):
        self.path = Path(path)
        self.key = key
        self.data: dict = {"key": key, "pids": [os.getpid()]}

    def set(self, **kw) -> None:
        from ..fsutil import atomic_write_text
        self.data.update(kw)
        self.data["ts"] = time.time()
        try:
            atomic_write_text(self.path, json.dumps(self.data))
        except OSError:
            pass            # a missed status update must never stop training
