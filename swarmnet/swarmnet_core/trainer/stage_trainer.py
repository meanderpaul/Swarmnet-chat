"""One pipeline stage of a QLoRA fine-tune split across PCs.

Rank 0 holds the embeddings and the first layers, the last rank holds the final
layers, the norm and lm_head, and computes the loss. Activations travel forward
and their gradients travel back over SwarmNet's own TCP link (comm.py, the same
on Windows and Linux), one micro-batch at a time. Each stage trains LoRA adapters on its own layers only.

Every optimizer step, all stages agree (through rank 0) on whether to pause or slow down,
using the throttle file each node agent writes. So a game starting on any one PC
pauses the whole pipeline at the next step boundary.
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

from .control import Status, read_throttle

CTX_MB = 450          # CUDA context isn't in torch's counters; add it for the dashboard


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


def run(asg: dict, st: Status, throttle_file: str, work: Path) -> None:
    rank, world = asg["rank"], asg["world_size"]
    first, last = asg["first"], asg["last"]
    job_dir = work / asg["job_id"]
    stage_dir = work / "stages" / f"{asg['model'].replace('/', '__')}_{asg['layer_start']}-{asg['layer_end']}_{int(first)}{int(last)}"
    ckpt_dir = job_dir / f"stage{rank}"

    # ---- 1. this stage's slice of the model ----
    from .shards import prepare_stage
    st.set(phase="preparing", detail="checking model files", step=asg.get("start_step", 0),
           vram_reserved_mb=0, phase_pct=0)

    def prep(msg, pct=None):
        st.set(phase="preparing", detail=msg, **({"phase_pct": pct} if pct is not None else {}))

    prepare_stage(asg["model"], asg["layer_start"], asg["layer_end"], first, last, stage_dir, progress=prep)

    # transformers 5.x downloads optional "hub kernels" from the internet while loading a model,
    # which can fail (connection resets, publisher-trust checks). Use the built-in code instead.
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA isn't available to PyTorch on this PC.")
    dev = torch.device("cuda", 0)
    total = torch.cuda.get_device_properties(0).total_memory
    cap = asg["vram_cap_gb"] * 1024 ** 3
    torch.cuda.set_per_process_memory_fraction(max(0.1, min(0.98, (cap - CTX_MB * 2 ** 20) / total)), 0)

    def vram_mb() -> float:
        return torch.cuda.memory_reserved(0) / 2 ** 20 + CTX_MB

    # ---- 2. load the slice in 4-bit and attach LoRA ----
    st.set(phase="loading", detail=f"loading {asg['layer_end'] - asg['layer_start']} layers in 4-bit", phase_pct=None)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    load_kw = dict(quantization_config=bnb, dtype=torch.float16, device_map={"": 0},
                   attn_implementation="sdpa", use_kernels=False)
    try:
        base = AutoModelForCausalLM.from_pretrained(str(stage_dir), **load_kw)
    except TypeError:
        # transformers 4.x: no use_kernels, and dtype is still called torch_dtype
        load_kw.pop("use_kernels")
        load_kw["torch_dtype"] = load_kw.pop("dtype")
        base = AutoModelForCausalLM.from_pretrained(str(stage_dir), **load_kw)
    extras = load_file(str(stage_dir / "extras.safetensors"), device="cuda:0") \
        if (stage_dir / "extras.safetensors").exists() else {}
    embed_w = extras.get("embed")
    head_w = extras.get("lm_head")
    lcfg = LoraConfig(r=asg["lora_r"], lora_alpha=asg["lora_alpha"], lora_dropout=0.05, bias="none",
                      target_modules=asg["lora_targets"], task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)
    inner = model.base_model.model.model         # the decoder (…ForCausalLM.model)
    layers = list(inner.layers)
    rotary = inner.rotary_emb
    final_norm = inner.norm
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=asg["lr"], weight_decay=0.0, betas=(0.9, 0.999))
    st.set(detail="model loaded", vram_reserved_mb=vram_mb(),
           trainable_params=sum(p.numel() for p in params))

    # ---- 3. join the other stages ----
    from .comm import Pipe
    addrs = asg.get("stage_addrs") or [asg["master_addr"]] * world
    if world > 1:
        st.set(phase="connecting", detail=f"connecting to {world - 1} other stage(s)")
        print(f"[swarmnet] rank {rank}/{world}: SwarmNet link, stages at {addrs}, ports from {asg['master_port']}",
              flush=True)
    pins = [p for p in (asg.get("stage_pins") or []) if isinstance(p, str)]
    tunnel = None
    if world > 1 and len(pins) == world:                  # some stages are reached through the mesh program
        from ..meshlink import MESH_API, MeshLink
        tunnel = MeshLink(Path(os.environ.get("SWARMNET_HOME") or Path.home() / ".swarmnet"),
                          os.environ.get("SWARMNET_MESH_API") or MESH_API)
        addrs = [a if isinstance(a, str) else "" for a in (asg.get("stage_addrs") or [""] * world)]
    else:
        pins = None
    pipe = Pipe(rank, world, addrs, int(asg["master_port"]), asg["key"], pins=pins, tunnel=tunnel,
                status=lambda msg: st.set(phase="connecting", detail=msg))

    def all_reduce(values, op):
        return pipe.all_reduce(values, op)

    # ---- 4. resume ----
    step, scale, good_steps = 0, 2.0 ** 12, 0
    if asg.get("resume") and (ckpt_dir / "state.pt").exists():
        state = torch.load(ckpt_dir / "state.pt", map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, load_file(str(ckpt_dir / "adapter" / "adapter_model.safetensors"),
                                                   device="cuda:0"))
        opt.load_state_dict(state["optimizer"])
        step, scale = state["step"], state["scale"]
    agreed = int(all_reduce([step], "min")[0])
    if agreed != step:
        st.set(detail=f"checkpoint mismatch: using step {agreed}")
        step = agreed

    # ---- 5. data (first stage only) ----
    data = None
    if first:
        st.set(phase="loading", detail="tokenizing dataset")
        data = PackedData(asg["model"], asg["dataset"], asg["seq_len"])
        st.set(detail=f"{len(data)} training blocks of {asg['seq_len']} tokens")

    mb, seq = asg["micro_batch"], asg["seq_len"]
    hidden = base.config.hidden_size
    act_shape = (mb, seq, hidden)
    pos = torch.arange(seq, device=dev).unsqueeze(0).expand(mb, -1)

    def run_layers(h):
        cos, sin = rotary(h, pos)
        for layer in layers:
            def fn(x, c, s, layer=layer):
                out = layer(x, attention_mask=None, position_ids=pos, position_embeddings=(c, s),
                            use_cache=False)
                return out[0] if isinstance(out, tuple) else out
            h = checkpoint(fn, h, cos, sin, use_reentrant=False)
        return h

    def send(t, direction, tag):
        pipe.send_array(direction, t.detach().to("cpu").contiguous().numpy(), tag)

    def recv(shape, dtype, direction, tag):
        arr = pipe.recv_array(direction, tag, shape, dtype)
        return torch.from_numpy(arr.copy()).to(dev, non_blocking=True)

    # ---- 6. train ----
    model.train()
    st.set(phase="training", detail="", step=step, total_steps=asg["steps"], vram_reserved_mb=vram_mb())
    while step < asg["steps"]:
        # Agree on throttle across all stages: paused if anyone is paused; duty = the lowest.
        while True:
            th = read_throttle(throttle_file)
            if th.get("orphaned"):
                sys.exit(3)
            paused = th["state"] == "paused"
            t = all_reduce([1.0 if paused else 0.0, -float(th.get("duty", 1.0))], "max")
            if t[0] < 0.5:
                duty = max(0.05, -t[1])
                break
            st.set(phase="paused", detail=th.get("reason", "") if paused else "another stage is paused")
            time.sleep(2)

        t0 = time.time()
        loss_sum = 0.0
        for m in range(asg["grad_accum"]):
            idx = step * asg["grad_accum"] + m
            if first:
                ids = data.batch(idx, mb)
                if not last:
                    send(ids, "next", "ids")                 # the token ids travel with the activations
                ids = ids.to(dev)
                h_in = F.embedding(ids, embed_w)
            else:
                ids = recv((mb, seq), "int64", "prev", "ids")
                if not last:
                    send(ids, "next", "ids")                 # the last stage needs them as labels
                h_in = recv(act_shape, "float16", "prev", "act").requires_grad_(True)
            h = run_layers(h_in)
            if last:
                logits = F.linear(final_norm(h), head_w).float()
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
                loss_sum += loss.item()
                (loss * scale / asg["grad_accum"]).backward()
                del logits
                if not first:
                    send(h_in.grad.half(), "prev", "grad")
            else:
                send(h.half(), "next", "act")
                g = recv(act_shape, "float16", "next", "grad")
                torch.autograd.backward(h, g)
                if not first:
                    send(h_in.grad.half(), "prev", "grad")

        # Loss scaling keeps fp16 gradients from underflowing; every stage must agree on skips.
        finite = all(torch.isfinite(p.grad).all().item() for p in params if p.grad is not None)
        ok = all_reduce([1.0 if finite else 0.0], "min")[0] > 0.5
        if ok:
            for p in params:
                if p.grad is not None:
                    p.grad.div_(scale)
            sq = sum(float(p.grad.float().pow(2).sum()) for p in params if p.grad is not None)
            norm = math.sqrt(all_reduce([sq], "sum")[0])
            if norm > 1.0:
                for p in params:
                    if p.grad is not None:
                        p.grad.mul_(1.0 / norm)
            opt.step()
            step += 1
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
        tokens = mb * seq * asg["grad_accum"]
        st.set(phase="training", detail=("gentle" if duty < 0.999 else "") + ("" if ok else " (skipped step: fp16 overflow)"),
               step=step, total_steps=asg["steps"], vram_reserved_mb=vram_mb(),
               loss=round(loss_sum / asg["grad_accum"], 4) if last and ok else st.data.get("loss"),
               tokens_per_s=round(tokens / (dt + extra), 1), loss_scale=scale)

        if ok and (step % asg["save_every"] == 0 or step == asg["steps"]):
            save(model, opt, step, scale, ckpt_dir, asg, get_peft_model_state_dict, torch)

    pipe.barrier()
    pipe.close()
    st.set(phase="done", detail=f"adapter saved to {ckpt_dir / 'adapter'}")


def save(model, opt, step, scale, ckpt_dir: Path, asg: dict, get_sd, torch) -> None:
    from safetensors.torch import save_file
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    (tmp / "adapter").mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in get_sd(model).items()}
    save_file(sd, str(tmp / "adapter" / "adapter_model.safetensors"))
    cfg = model.peft_config["default"].to_dict()
    cfg["base_model_name_or_path"] = asg["model"]
    cfg["target_modules"] = sorted(cfg["target_modules"]) if isinstance(cfg.get("target_modules"), (set, list)) else cfg.get("target_modules")
    (tmp / "adapter" / "adapter_config.json").write_text(json.dumps(cfg, indent=1, default=str))
    (tmp / "meta.json").write_text(json.dumps({"layer_start": asg["layer_start"], "layer_end": asg["layer_end"],
                                               "model": asg["model"], "step": step, "rank": asg["rank"]}))
    torch.save({"optimizer": opt.state_dict(), "step": step, "scale": scale}, tmp / "state.pt")
    if ckpt_dir.exists():
        old = ckpt_dir.with_name(ckpt_dir.name + ".old")
        if old.exists():
            _rmtree(old)
        ckpt_dir.rename(old)
        tmp.rename(ckpt_dir)
        _rmtree(old)
    else:
        tmp.rename(ckpt_dir)


def _rmtree(p: Path) -> None:
    import shutil
    shutil.rmtree(p, ignore_errors=True)


class PackedData:
    """Concatenate all texts (with EOS between), cut into fixed blocks, shuffle once (seeded)."""

    def __init__(self, repo: str, path: str, seq_len: int, seed: int = 1234):
        import torch
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(repo)
        p = Path(path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[2] / p
        ids: list[int] = []
        eos = tok.eos_token_id if tok.eos_token_id is not None else 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec.get("text") or "\n".join(f"{k}: {v}" for k, v in rec.items())
                ids.extend(tok(text, add_special_tokens=False)["input_ids"])
                ids.append(eos)
        n = len(ids) // seq_len
        if n == 0:
            raise ValueError(f"Dataset {p} has fewer than {seq_len} tokens.")
        self.blocks = torch.tensor(ids[: n * seq_len], dtype=torch.long).view(n, seq_len)
        self.order = list(range(n))
        random.Random(seed).shuffle(self.order)

    def __len__(self) -> int:
        return len(self.order)

    def batch(self, idx: int, mb: int):
        import torch
        rows = [self.order[(idx * mb + j) % len(self.order)] for j in range(mb)]
        return self.blocks[rows]


if __name__ == "__main__":
    main()
