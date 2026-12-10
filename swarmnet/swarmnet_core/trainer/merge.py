"""The merge rounds of low-communication training (see diloco.py for the maths).

Training runs as G pipeline groups side by side. Each group is an ordinary layer-split pipeline (stage_trainer.py,
planner.py). Every `sync_every` optimiser steps, stage j of every group sends the hub (stage j of group 0) one int8
update of its own LoRA slice and gets back one agreed step, so the groups never need to talk every micro-batch.
A group can be a single PC when it holds the whole model.

The hub of stage 0 is the PC with the dataset. It tokenizes and sends the other groups' first stages the token ids
for their next round, so a PC on another network needs no dataset file. Nothing but numbers crosses the link: no code
and no files, and every size is checked before it is used.
"""
from __future__ import annotations

import math

import numpy as np

MAX_IDS_BYTES = 256 * 1024 * 1024
ROUND_TIMEOUT_S = 4 * 3600      # a round of local steps can take a long while on a slow PC


# ---------------------------------------------------------------- round logic (no torch: tested on CPU)
def rounds_for(steps: int, sync_every: int) -> int:
    return max(1, math.ceil(steps / max(1, sync_every)))


def block_indices(round_no: int, rank: int, world: int, per_round: int) -> range:
    """Which global batch numbers replica `rank` trains on in this round: every replica gets its own."""
    start = (round_no * world + rank) * per_round
    return range(start, start + per_round)


def check_ids(arr: np.ndarray, count: int, mb: int, seq: int, vocab: int) -> np.ndarray:
    """Token ids received from rank 0: refuse anything the wrong shape or outside the vocabulary."""
    if arr.shape != (count, mb, seq):
        raise ValueError("token blocks have the wrong shape")
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) >= vocab):
        raise ValueError("token ids outside the model's vocabulary")
    return arr


def exchange_hub(pipe, hub, own_blob: bytes, own_loss: float, n: int, round_no: int, world: int):
    """Rank 0: collect every replica's update, combine, send back the agreed step. Returns (step_blob, mean_loss)."""
    from .comm import LinkError
    blobs, losses = [own_blob], [own_loss]
    for r in range(1, world):
        h, payload = pipe.hub_recv(r)
        if h.get("op") != "update" or h.get("round") != round_no:
            raise LinkError(f"replica {r} is out of step (sent {h.get('op')} round {h.get('round')})")
        loss = h.get("loss")
        losses.append(float(loss) if isinstance(loss, (int, float)) and not isinstance(loss, bool) and math.isfinite(loss) else 0.0)
        blobs.append(bytes(payload))
    step_blob = hub.combine(blobs)
    mean_loss = sum(losses) / len(losses)
    for r in range(1, world):
        pipe.hub_send(r, {"op": "step", "round": round_no, "loss": mean_loss}, step_blob)
    return step_blob, mean_loss


def exchange_worker(pipe, own_blob: bytes, own_loss: float, round_no: int):
    from .comm import LinkError
    pipe.ctrl_send({"op": "update", "round": round_no, "loss": own_loss}, own_blob)
    h, payload = pipe.ctrl_recv()
    if h.get("op") != "step" or h.get("round") != round_no:
        raise LinkError(f"rank 0 is out of step (sent {h.get('op')} round {h.get('round')})")
    loss = h.get("loss")
    return bytes(payload), float(loss) if isinstance(loss, (int, float)) and not isinstance(loss, bool) and math.isfinite(loss) else 0.0


def send_ids(pipe, r: int, round_no: int, ids: np.ndarray) -> None:
    ids = np.ascontiguousarray(ids, dtype=np.int32)
    pipe.hub_send(r, {"op": "ids", "round": round_no, "shape": list(ids.shape)}, memoryview(ids).cast("B"))


def recv_ids(pipe, round_no: int, count: int, mb: int, seq: int, vocab: int) -> np.ndarray:
    from .comm import LinkError
    h, payload = pipe.ctrl_recv()
    if h.get("op") != "ids" or h.get("round") != round_no or h.get("shape") != [count, mb, seq]:
        raise LinkError("rank 0 sent token blocks that do not match this round")
    if len(payload) != count * mb * seq * 4 or len(payload) > MAX_IDS_BYTES:
        raise LinkError("rank 0 sent the wrong amount of token data")
    return check_ids(np.frombuffer(payload, dtype=np.int32).reshape(count, mb, seq).copy(), count, mb, seq, vocab)




# ---------------------------------------------------------------- the outer state saved next to a stage's checkpoint
def save_outer(ckpt_dir, rep, hub, round_no: int) -> None:
    import os
    from pathlib import Path
    d = Path(ckpt_dir)
    arrays = {"anchor": rep.anchor, "residual": rep.residual, "round": np.array([round_no], dtype=np.int64)}
    if hub is not None:
        arrays.update({"hub_buf": hub.buf, "hub_down": hub.down_residual})
    tmp = d / "outer.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, d / "outer.npz")


def load_outer(ckpt_dir, rep, hub) -> int:
    """Restore the outer state; returns the round it was saved at. Raises if it doesn't match this stage."""
    from pathlib import Path
    f = Path(ckpt_dir) / "outer.npz"
    if not f.exists():
        raise RuntimeError("this stage has a checkpoint without its merge state; start the run fresh")
    z = np.load(f)
    anchor = np.asarray(z["anchor"], dtype=np.float32)
    if anchor.size != rep.n or np.asarray(z["residual"]).size != rep.n:
        raise RuntimeError("the saved merge state doesn't match this model")
    rep.anchor, rep.residual = anchor.copy(), np.asarray(z["residual"], dtype=np.float32).copy()
    if hub is not None:
        hub.load_state({"buf": z["hub_buf"], "down_residual": z["hub_down"]})
    return int(z["round"][0])
