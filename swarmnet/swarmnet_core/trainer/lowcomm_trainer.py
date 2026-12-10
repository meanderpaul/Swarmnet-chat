"""Low-communication QLoRA fine-tune: every PC trains the whole model, the copies merge now and then.

Each replica (one per PC) runs `sync_every` ordinary optimiser steps on its own, with no network traffic at all.
Then all replicas send rank 0 one int8 update (how far their LoRA weights moved) and get back one agreed step
(see diloco.py). That is one small exchange per round instead of one big exchange per micro-batch, so it is
what makes training over the internet practical.

Rank 0 is a PC that has the dataset. It tokenizes it and sends each other replica the token ids for its next
round with the agreed step, so PCs joined over the internet need no dataset file. Nothing but numbers crosses
the link: no code and no files, and every length is checked before it is used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

from . import diloco
from .control import Status, read_throttle

CTX_MB = 450
MAX_IDS_BYTES = 256 * 1024 * 1024
ROUND_TIMEOUT_S = 4 * 3600      # a round of local steps can take a long while on a slow PC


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
    try:
        run(asg, st, a.throttle_file, Path(a.work_dir))
    except SystemExit:
        raise
    except BaseException as e:
        st.set(phase="error", detail=f"{type(e).__name__}: {e}"[:300])
        raise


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


# ---------------------------------------------------------------- the trainer
def run(asg: dict, st: Status, throttle_file: str, work: Path) -> None:
    rank, world = asg["rank"], asg["world_size"]
    first = rank == 0
    H = int(asg["sync_every"])
    steps = int(asg["steps"])
    total_rounds = rounds_for(steps, H)
    job_dir = work / asg["job_id"]
    ckpt_root = job_dir / f"replica{rank}"
    full_dir = work / "stages" / f"{asg['model'].replace('/', '__')}_{asg['layer_start']}-{asg['layer_end']}_11"

    from .shards import prepare_stage
    st.set(phase="preparing", detail="checking model files", step=0, vram_reserved_mb=0, phase_pct=0)

    def prep(msg, pct=None):
        st.set(phase="preparing", detail=msg, **({"phase_pct": pct} if pct is not None else {}))

    prepare_stage(asg["model"], asg["layer_start"], asg["layer_end"], True, True, full_dir, progress=prep)

    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA isn't available to PyTorch on this PC.")
    dev = torch.device("cuda", 0)
    total = torch.cuda.get_device_properties(0).total_memory
    cap = asg["vram_cap_gb"] * 1024 ** 3
    torch.cuda.set_per_process_memory_fraction(max(0.1, min(0.98, (cap - CTX_MB * 2 ** 20) / total)), 0)

    def vram_mb() -> float:
        return torch.cuda.memory_reserved(0) / 2 ** 20 + CTX_MB

    st.set(phase="loading", detail="loading the whole model in 4-bit", phase_pct=None)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    load_kw = dict(quantization_config=bnb, dtype=torch.float16, device_map={"": 0},
                   attn_implementation="sdpa", use_kernels=False)
    try:
        base = AutoModelForCausalLM.from_pretrained(str(full_dir), **load_kw)
    except TypeError:
        load_kw.pop("use_kernels")
        load_kw["torch_dtype"] = load_kw.pop("dtype")
        base = AutoModelForCausalLM.from_pretrained(str(full_dir), **load_kw)
    extras = load_file(str(full_dir / "extras.safetensors"), device="cuda:0") \
        if (full_dir / "extras.safetensors").exists() else {}
    embed_w, head_w = extras.get("embed"), extras.get("lm_head")
    lcfg = LoraConfig(r=asg["lora_r"], lora_alpha=asg["lora_alpha"], lora_dropout=0.05, bias="none",
                      target_modules=asg["lora_targets"], task_type="CAUSAL_LM")
    # Same seed everywhere so every replica starts from the very same LoRA weights.
    torch.manual_seed(1234)
    model = get_peft_model(base, lcfg)
    inner = model.base_model.model.model
    layers = list(inner.layers)
    rotary, final_norm = inner.rotary_emb, inner.norm
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=asg["lr"], weight_decay=0.0, betas=(0.9, 0.999))
    vocab = int(base.config.vocab_size)
    n_params = sum(p.numel() for p in params)
    st.set(detail="model loaded", vram_reserved_mb=vram_mb(), trainable_params=n_params)

    def flat() -> np.ndarray:
        return torch.cat([p.detach().float().reshape(-1).cpu() for p in params]).numpy()

    def load_flat(vec: np.ndarray) -> None:
        t = torch.from_numpy(np.ascontiguousarray(vec))
        i = 0
        with torch.no_grad():
            for p in params:
                k = p.numel()
                p.copy_(t[i:i + k].view_as(p).to(p.device, p.dtype))
                i += k

    # ---- join the other replicas (same Pipe, star shaped around rank 0) ----
    from .comm import Pipe
    addrs = asg.get("stage_addrs") or [asg["master_addr"]] * world
    pins = [p for p in (asg.get("stage_pins") or []) if isinstance(p, str)]
    tunnel = None
    if world > 1 and len(pins) == world:
        from ..meshlink import MESH_API, MeshLink
        tunnel = MeshLink(Path(os.environ.get("SWARMNET_HOME") or Path.home() / ".swarmnet"),
                          os.environ.get("SWARMNET_MESH_API") or MESH_API)
        addrs = [a if isinstance(a, str) else "" for a in (asg.get("stage_addrs") or [""] * world)]
    else:
        pins = None
    if world > 1:
        st.set(phase="connecting", detail=f"connecting to {world - 1} other replica(s)")
    pipe = Pipe(rank, world, addrs, int(asg["master_port"]), asg["key"], pins=pins, tunnel=tunnel,
                status=lambda msg: st.set(phase="connecting", detail=msg))

    pipe.set_timeout(ROUND_TIMEOUT_S)

    # ---- shared start: identical anchor on every replica ----
    anchor0 = flat()
    rep = diloco.Replica(anchor0)
    hub = diloco.Hub(n_params, asg["outer_lr"], asg["outer_momentum"]) if first else None
    round_no, scale, good_steps = 0, 2.0 ** 12, 0
    if asg.get("resume"):
        round_no = _resume(ckpt_root, rep, hub, opt, n_params)
    agreed = int(pipe.all_reduce([round_no], "min")[0])
    if agreed != round_no:
        if agreed == 0:                                   # someone has nothing saved: everyone starts over together
            rep = diloco.Replica(anchor0)
            hub = diloco.Hub(n_params, asg["outer_lr"], asg["outer_momentum"]) if first else None
            round_no = 0
        else:
            round_no = _resume(ckpt_root, rep, hub, opt, n_params, want=agreed)
    load_flat(rep.anchor)

    mb, seq, accum = asg["micro_batch"], asg["seq_len"], asg["grad_accum"]
    per_round = H * accum
    act_pos = torch.arange(seq, device=dev).unsqueeze(0).expand(mb, -1)

    def run_layers(h):
        cos, sin = rotary(h, act_pos)
        for layer in layers:
            def fn(x, c, s, layer=layer):
                out = layer(x, attention_mask=None, position_ids=act_pos, position_embeddings=(c, s), use_cache=False)
                return out[0] if isinstance(out, tuple) else out
            h = checkpoint(fn, h, cos, sin, use_reentrant=False)
        return h

    data = None
    if first:
        st.set(phase="loading", detail="tokenizing dataset")
        from .stage_trainer import PackedData
        data = PackedData(asg["model"], asg["dataset"], seq)
        st.set(detail=f"{len(data)} training blocks of {seq} tokens")

    def ids_for(r: int, rnd: int) -> np.ndarray:
        rows = [data.batch(i, mb).numpy().astype(np.int32) for i in block_indices(rnd, r, world, per_round)]
        return np.stack(rows)

    def ids_next(rnd: int):
        """Rank 0: send every other replica the token ids for round `rnd`, keep its own."""
        for r in range(1, world):
            send_ids(pipe, r, rnd, ids_for(r, rnd))
        return ids_for(0, rnd)

    model.train()
    st.set(phase="training", detail="", step=round_no * H, total_steps=steps, vram_reserved_mb=vram_mb())
    ids_now = ids_next(round_no) if first and round_no < total_rounds else None
    if not first and round_no < total_rounds:
        ids_now = recv_ids(pipe, round_no, per_round, mb, seq, vocab)

    while round_no < total_rounds:
        t_round = time.time()
        loss_sum, loss_n, tokens = 0.0, 0, 0
        local_steps = min(H, steps - round_no * H)
        for k in range(local_steps):
            # Pause or slow down on this PC alone: nobody else has to wait for the other PCs' games.
            while True:
                th = read_throttle(throttle_file)
                if th.get("orphaned"):
                    sys.exit(3)
                if th["state"] != "paused":
                    duty = max(0.05, float(th.get("duty", 1.0)))
                    break
                st.set(phase="paused", detail=th.get("reason", ""))
                time.sleep(2)
            t0 = time.time()
            sub = 0.0
            for m in range(accum):
                ids = torch.from_numpy(ids_now[k * accum + m].astype(np.int64)).to(dev)
                h = run_layers(F.embedding(ids, embed_w))
                logits = F.linear(final_norm(h), head_w).float()
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
                sub += loss.item()
                (loss * scale / accum).backward()
                del logits
            finite = all(torch.isfinite(p.grad).all().item() for p in params if p.grad is not None)
            if finite:
                for p in params:
                    if p.grad is not None:
                        p.grad.div_(scale)
                sq = sum(float(p.grad.float().pow(2).sum()) for p in params if p.grad is not None)
                norm = math.sqrt(sq)
                if norm > 1.0:
                    for p in params:
                        if p.grad is not None:
                            p.grad.mul_(1.0 / norm)
                opt.step()
                loss_sum += sub / accum
                loss_n += 1
                good_steps += 1
                if good_steps % 200 == 0 and scale < 2 ** 16:
                    scale *= 2
            else:
                scale = max(1.0, scale / 2)
                good_steps = 0
            opt.zero_grad(set_to_none=True)
            dt = time.time() - t0
            extra = dt * (1 - duty) / duty if duty < 0.999 else 0.0
            if extra:
                time.sleep(min(extra, 60))
            tokens += mb * seq * accum
            st.set(phase="training", detail=("gentle" if duty < 0.999 else "") + ("" if finite else " (skipped step: fp16 overflow)"),
                   step=round_no * H + k + 1, total_steps=steps, vram_reserved_mb=vram_mb(),
                   loss=round(loss_sum / loss_n, 4) if loss_n else st.data.get("loss"),
                   tokens_per_s=round(tokens / max(1e-6, time.time() - t_round), 1), loss_scale=scale)

        # ---- merge round ----
        st.set(phase="syncing", detail=f"round {round_no + 1}/{total_rounds}: sharing what this PC learned")
        mine = loss_sum / loss_n if loss_n else 0.0
        blob = rep.make_update(flat())
        if world == 1:
            step_blob, mean_loss = hub.combine([blob]), mine
        elif first:
            step_blob, mean_loss = exchange_hub(pipe, hub, blob, mine, n_params, round_no, world)
        else:
            step_blob, mean_loss = exchange_worker(pipe, blob, mine, round_no)
        load_flat(rep.apply_step(step_blob))
        round_no += 1
        if round_no < total_rounds:                              # next round's token ids, sent while everyone is in step
            ids_now = ids_next(round_no) if first else recv_ids(pipe, round_no, per_round, mb, seq, vocab)
        st.set(phase="training", step=min(steps, round_no * H), total_steps=steps, loss=round(mean_loss, 4),
               detail=f"round {round_no}/{total_rounds} merged")
        _save(ckpt_root, round_no, rep, hub, opt, model, asg, torch)

    pipe.barrier()
    pipe.close()
    st.set(phase="done", detail=f"merged adapter saved to {ckpt_root / f'round-{round_no}' / 'adapter'}")


# ---------------------------------------------------------------- checkpoints (one per round, last two kept)
def _save(root: Path, round_no: int, rep, hub, opt, model, asg: dict, torch) -> None:
    from safetensors.torch import save_file
    from peft import get_peft_model_state_dict
    tmp = root / f"round-{round_no}.tmp"
    (tmp / "adapter").mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()}
    save_file(sd, str(tmp / "adapter" / "adapter_model.safetensors"))
    cfg = model.peft_config["default"].to_dict()
    cfg["base_model_name_or_path"] = asg["model"]
    cfg["target_modules"] = sorted(cfg["target_modules"]) if isinstance(cfg.get("target_modules"), (set, list)) else cfg.get("target_modules")
    (tmp / "adapter" / "adapter_config.json").write_text(json.dumps(cfg, indent=1, default=str))
    arrays = {"anchor": rep.anchor, "residual": rep.residual}
    if hub is not None:
        arrays.update({"hub_buf": hub.buf, "hub_down": hub.down_residual})
    np.savez(tmp / "outer.npz", **arrays)
    torch.save({"optimizer": opt.state_dict(), "round": round_no}, tmp / "opt.pt")
    final = root / f"round-{round_no}"
    if final.exists():
        _rmtree(final)
    tmp.rename(final)
    for old in root.glob("round-*"):
        try:
            n = int(old.name.split("-")[1])
        except (IndexError, ValueError):
            continue
        if n < round_no - 1 and old.is_dir():
            _rmtree(old)


def _rounds_on_disk(root: Path) -> list[int]:
    out = []
    for p in root.glob("round-*"):
        if p.is_dir() and not p.name.endswith(".tmp") and (p / "outer.npz").exists():
            try:
                out.append(int(p.name.split("-")[1]))
            except (IndexError, ValueError):
                pass
    return sorted(out)


def _resume(root: Path, rep, hub, opt, n_params: int, want: int | None = None) -> int:
    import torch
    have = _rounds_on_disk(root)
    if want is None:
        if not have:
            return 0
        want = have[-1]
    if want == 0:
        return 0
    if want not in have:
        raise RuntimeError(f"this PC has no checkpoint for round {want} (it has {have}); the replicas can't resume together")
    d = root / f"round-{want}"
    z = np.load(d / "outer.npz")
    rep.anchor = np.asarray(z["anchor"], dtype=np.float32).copy()
    rep.residual = np.asarray(z["residual"], dtype=np.float32).copy()
    if rep.anchor.size != n_params or rep.residual.size != n_params:
        raise RuntimeError("the saved checkpoint doesn't match this model")
    if hub is not None:
        hub.load_state({"buf": z["hub_buf"], "down_residual": z["hub_down"]})
    state = torch.load(d / "opt.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(state["optimizer"])
    return want


def _rmtree(p: Path) -> None:
    import shutil
    shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    main()
