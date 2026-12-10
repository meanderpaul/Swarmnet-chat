"""What travels between pipeline stages, and how it is sent without making the GPU wait.

Activations and gradients are fp16 by default. Over the internet they can be sent as int8 with one fp16 scale
per token row (half the bytes, and the scale keeps every row's range). Sending runs on a background thread, so
a stage can start its next micro-batch while the previous one is still on the wire (1F1B scheduling).
"""
from __future__ import annotations

import queue
import threading

import numpy as np


def quantize_rows(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(…, hidden) float -> int8 of the same shape + fp16 scale of shape (…, 1)."""
    a = np.asarray(a, dtype=np.float32)
    amax = np.abs(a).max(axis=-1, keepdims=True)
    scale = (amax / 127.0).astype(np.float16)
    s32 = scale.astype(np.float32)
    s32[s32 == 0] = 1.0
    q = np.clip(np.rint(a / s32), -127, 127).astype(np.int8)
    return q, scale


def dequantize_rows(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    s32 = np.asarray(scale, dtype=np.float32)
    if not np.all(np.isfinite(s32)):
        raise ValueError("bad scales")
    return (np.asarray(q, dtype=np.float32) * s32).astype(np.float16)


class AsyncSender:
    """Runs sends in order on one background thread. flush() waits for them and re-raises the first error."""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.err: BaseException | None = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self) -> None:
        while True:
            job = self.q.get()
            try:
                if job is None:
                    return
                if self.err is None:
                    job()
            except BaseException as e:      # noqa: BLE001 - surfaced to the training thread by flush()
                self.err = e
            finally:
                self.q.task_done()

    def submit(self, fn) -> None:
        if self.err is not None:
            raise self.err
        self.q.put(fn)

    def flush(self) -> None:
        self.q.join()
        if self.err is not None:
            raise self.err

    def close(self) -> None:
        self.q.put(None)
        self.t.join(5)


def schedule(rank: int, world: int, accum: int) -> list[tuple[str, int]]:
    """1F1B order of micro-batch work for one stage: [("f", m), ("b", m), ...].

    Later stages start their backward passes sooner, so earlier stages never hold more than
    (world - rank) micro-batches in flight. The last stage alternates forward and backward."""
    warm = min(world - rank - 1, accum)
    order = [("f", m) for m in range(warm)]
    for i in range(accum - warm):
        order += [("f", warm + i), ("b", i)]
    order += [("b", m) for m in range(accum - warm, accum)]
    return order
