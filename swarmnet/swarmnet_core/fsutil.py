"""Small file helpers that behave on Windows too."""

from __future__ import annotations

import os
import time
from pathlib import Path


def atomic_write_text(path: Path | str, text: str, tries: int = 40) -> None:
    """Write a file so readers never see half of it.

    On Windows a file can't be replaced while another process has it open (the agent and
    the trainer read each other's status files every second), so retry briefly, then fall
    back to a plain write rather than crash a training run over a status update.
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for _ in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.025)
    try:
        path.write_text(text, encoding="utf-8")
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
