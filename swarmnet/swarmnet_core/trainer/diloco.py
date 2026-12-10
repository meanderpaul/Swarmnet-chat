"""Low-communication training maths (DiLoCo style), numpy only.

Every replica trains the whole (LoRA) model on its own for H steps, then the
replicas agree on one shared update.  Only that update crosses the internet, once
per round instead of once per step, and it is sent as int8 with error feedback so
nothing is lost, only delayed.

Round, for replica r with anchor A (identical on every replica):
    delta_r = A - theta_r + residual_r             # what this replica learned
    q_r     = quantize(delta_r); residual_r = delta_r - dequantize(q_r)
hub (rank 0):
    avg  = mean(dequantize(q_r))
    buf  = mu * buf + avg                          # outer Nesterov momentum
    step = outer_lr * (avg + mu * buf)
    q    = quantize(step + down_residual); down_residual = (step + down_residual) - dequantize(q)
everyone:
    A -= dequantize(q);  theta = A

Because every replica applies the very same dequantized step, the anchors stay
bit-identical.  The wire only ever carries int8 blocks and fp16 scales; the
receiver checks every length before it uses it (the swarm key is public).
"""
from __future__ import annotations

import numpy as np

BLOCK = 256
MAX_VALUES = 1 << 31          # refuse anything bigger than 2G parameters


def quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """fp32 vector -> (int8 values, fp16 per-block scales)."""
    x = np.asarray(x, dtype=np.float32).ravel()
    n = x.size
    pad = (-n) % BLOCK
    if pad:
        x = np.concatenate([x, np.zeros(pad, dtype=np.float32)])
    blocks = x.reshape(-1, BLOCK)
    amax = np.abs(blocks).max(axis=1)
    scales = (amax / 127.0).astype(np.float16)
    # fp16 rounding of the scale must not make values overflow int8
    s32 = scales.astype(np.float32)
    s32[s32 == 0] = 1.0
    q = np.clip(np.rint(blocks / s32[:, None]), -127, 127).astype(np.int8)
    return q.ravel()[: n + pad], scales


def dequantize(q: np.ndarray, scales: np.ndarray, n: int) -> np.ndarray:
    q = np.asarray(q, dtype=np.int8).ravel()
    scales = np.asarray(scales, dtype=np.float16)
    if n < 0 or n > MAX_VALUES:
        raise ValueError("bad length")
    blocks = (n + BLOCK - 1) // BLOCK
    if q.size != blocks * BLOCK or scales.size != blocks:
        raise ValueError("quantized update has the wrong size")
    s32 = scales.astype(np.float32)
    if not np.all(np.isfinite(s32)):
        raise ValueError("quantized update has bad scales")
    out = (q.reshape(-1, BLOCK).astype(np.float32) * s32[:, None]).ravel()
    return out[:n]


def pack(q: np.ndarray, scales: np.ndarray) -> bytes:
    return np.asarray(scales, dtype=np.float16).tobytes() + np.asarray(q, dtype=np.int8).tobytes()


def unpack(blob: bytes, n: int) -> tuple[np.ndarray, np.ndarray]:
    if n < 0 or n > MAX_VALUES:
        raise ValueError("bad length")
    blocks = (n + BLOCK - 1) // BLOCK
    if len(blob) != blocks * 2 + blocks * BLOCK:
        raise ValueError("update has the wrong byte length")
    scales = np.frombuffer(blob[: blocks * 2], dtype=np.float16).copy()
    q = np.frombuffer(blob[blocks * 2:], dtype=np.int8).copy()
    return q, scales


class Replica:
    """What every replica keeps: the anchor, and the error-feedback residual."""

    def __init__(self, anchor: np.ndarray):
        self.anchor = np.asarray(anchor, dtype=np.float32).copy()
        self.n = self.anchor.size
        self.residual = np.zeros(self.n, dtype=np.float32)

    def make_update(self, theta: np.ndarray) -> bytes:
        delta = self.anchor - np.asarray(theta, dtype=np.float32) + self.residual
        q, s = quantize(delta)
        self.residual = (delta - dequantize(q, s, self.n)).astype(np.float32)
        return pack(q, s)

    def apply_step(self, blob: bytes) -> np.ndarray:
        """Move the anchor by the agreed step; returns the new parameters (the anchor)."""
        q, s = unpack(blob, self.n)
        self.anchor = (self.anchor - dequantize(q, s, self.n)).astype(np.float32)
        return self.anchor


class Hub:
    """Rank 0's extra job: average the updates and run the outer optimiser."""

    def __init__(self, n: int, outer_lr: float = 0.7, momentum: float = 0.9):
        if not (0.0 < outer_lr <= 4.0) or not (0.0 <= momentum < 1.0):
            raise ValueError("bad outer optimiser settings")
        self.n = n
        self.lr = float(outer_lr)
        self.mu = float(momentum)
        self.buf = np.zeros(n, dtype=np.float32)
        self.down_residual = np.zeros(n, dtype=np.float32)

    def combine(self, blobs: list[bytes]) -> bytes:
        if not blobs:
            raise ValueError("no updates to combine")
        acc = np.zeros(self.n, dtype=np.float32)
        for b in blobs:
            q, s = unpack(b, self.n)
            acc += dequantize(q, s, self.n)
        avg = acc / len(blobs)
        self.buf = (self.mu * self.buf + avg).astype(np.float32)
        step = self.lr * (avg + self.mu * self.buf) + self.down_residual
        q, s = quantize(step)
        self.down_residual = (step - dequantize(q, s, self.n)).astype(np.float32)
        return pack(q, s)

    def state(self) -> dict:
        return {"buf": self.buf, "down_residual": self.down_residual}

    def load_state(self, st: dict) -> None:
        for k in ("buf", "down_residual"):
            v = np.asarray(st[k], dtype=np.float32)
            if v.size != self.n:
                raise ValueError("saved outer state does not match")
            setattr(self, k, v.copy())
