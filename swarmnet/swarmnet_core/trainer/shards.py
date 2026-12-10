"""Build a small, self-contained checkpoint holding only this stage's layers.

Each node downloads just the safetensors files that contain its layers (not the
whole model), then writes:
  stage_dir/config.json                       num_hidden_layers = this stage's count,
                                              vocab_size = 1 (embeddings live outside)
  stage_dir/layer_XXX.safetensors             one file per layer, renumbered from 0
  stage_dir/model.safetensors.index.json
  stage_dir/extras.safetensors                embed (first stage) / lm_head + norm (last stage)
so a normal `from_pretrained(..., load_in_4bit)` loads exactly this slice and nothing else.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


def prepare_stage(repo: str, layer_start: int, layer_end: int, first: bool, last: bool,
                  out_dir: Path, progress: Callable[..., None] = lambda msg, pct=None: print(msg)) -> Path:
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    marker = out_dir / "complete.json"
    want = {"repo": repo, "layers": [layer_start, layer_end], "first": first, "last": last}
    if marker.exists() and json.loads(marker.read_text()) == want:
        progress("stage checkpoint already prepared", 100)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text())
    if "quantization_config" in cfg:
        raise ValueError("Pick an unquantized (fp16/bf16) model repo; it's quantized to 4-bit on load.")
    try:
        index = json.loads(Path(hf_hub_download(repo, "model.safetensors.index.json")).read_text())
        weight_map = index["weight_map"]
    except Exception:
        weight_map = None   # single-file model

    def needed(name: str) -> bool:
        m = LAYER_RE.match(name)
        if m:
            return layer_start <= int(m.group(1)) < layer_end
        if first and name == "model.embed_tokens.weight":
            return True
        if last and name in ("model.norm.weight", "lm_head.weight", "model.embed_tokens.weight"):
            return True
        return False

    if weight_map is None:
        files = ["model.safetensors"]
    else:
        if not any(LAYER_RE.match(k) for k in weight_map):
            raise ValueError("This model's weights aren't laid out as model.layers.N.* — not supported yet.")
        files = sorted({f for k, f in weight_map.items() if needed(k)})

    local = {}
    for i, f in enumerate(files, 1):
        progress(f"downloading weights {i}/{len(files)} ({f})", round((i - 1) / len(files) * 80, 1))
        local[f] = _download_with_retry(hf_hub_download, repo, f, progress)

    # How many tensors each layer has, so a layer is written (and freed) the moment it's complete.
    all_names = list(weight_map) if weight_map else _keys(local["model.safetensors"])
    expected: dict[int, int] = {}
    for k in all_names:
        m = LAYER_RE.match(k)
        if m and needed(k):
            expected[int(m.group(1))] = expected.get(int(m.group(1)), 0) + 1
    missing = [li for li in range(layer_start, layer_end) if li not in expected]
    if missing:
        raise ValueError(f"Layers {missing[:5]} not found in {repo}.")

    pending: dict[int, dict] = {}
    extras: dict = {}
    norm: dict = {}
    has_lm_head = False
    weight_map_out: dict[str, str] = {}
    progress("writing stage checkpoint", 80)
    written = [0]

    def flush(li: int) -> None:
        written[0] += 1
        progress(f"writing layer {written[0]}/{len(expected)}", round(80 + 20 * written[0] / len(expected), 1))
        fname = f"layer_{li - layer_start:03d}.safetensors"
        tensors = pending.pop(li)
        save_file(tensors, str(out_dir / fname), metadata={"format": "pt"})
        weight_map_out.update({k: fname for k in tensors})

    for f, path in local.items():
        with safe_open(path, framework="pt") as sf:
            for name in sf.keys():
                if not needed(name):
                    continue
                m = LAYER_RE.match(name)
                if m:
                    li = int(m.group(1))
                    pending.setdefault(li, {})[f"model.layers.{li - layer_start}.{m.group(2)}"] = \
                        sf.get_tensor(name).to(_fp16()).contiguous()
                    if len(pending[li]) == expected[li]:
                        flush(li)
                elif name == "model.embed_tokens.weight":
                    t = sf.get_tensor(name).to(_fp16()).contiguous()
                    if first:
                        extras["embed"] = t
                    if last:
                        extras["embed_for_tied_head"] = t
                elif name == "lm_head.weight":
                    extras["lm_head"] = sf.get_tensor(name).to(_fp16()).contiguous()
                    has_lm_head = True
                elif name == "model.norm.weight":
                    norm["model.norm.weight"] = sf.get_tensor(name).to(_fp16()).contiguous()
    if pending:
        raise ValueError(f"Incomplete layers in download: {sorted(pending)[:5]}")
    if last:
        tied = cfg.get("tie_word_embeddings", False) or not has_lm_head
        if tied:
            extras["lm_head"] = extras["embed_for_tied_head"]
        extras.pop("embed_for_tied_head", None)
        if "lm_head" not in extras or not norm:
            raise ValueError("Couldn't find lm_head / final norm weights for the last stage.")
        save_file(norm, str(out_dir / "norm.safetensors"), metadata={"format": "pt"})
        weight_map_out["model.norm.weight"] = "norm.safetensors"

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map_out}, indent=1))
    if extras:
        save_file(extras, str(out_dir / "extras.safetensors"))

    n = layer_end - layer_start
    scfg = dict(cfg)
    scfg.update(num_hidden_layers=n, vocab_size=1, tie_word_embeddings=False,
                pad_token_id=None, torch_dtype="float16")
    for key in ("layer_types",):
        if isinstance(scfg.get(key), list):
            scfg[key] = scfg[key][layer_start:layer_end]
    if isinstance(scfg.get("max_window_layers"), int):
        scfg["max_window_layers"] = max(0, min(n, scfg["max_window_layers"] - layer_start))
    (out_dir / "config.json").write_text(json.dumps(scfg, indent=1))
    marker.write_text(json.dumps(want))
    progress("stage checkpoint ready", 100)
    return out_dir


def _download_with_retry(fn, repo: str, filename: str, progress, tries: int = 5):
    """Home Wi-Fi drops connections now and then; a dropped download shouldn't crash the job."""
    import time
    for attempt in range(1, tries + 1):
        try:
            return fn(repo, filename)
        except Exception as e:
            if attempt == tries:
                raise
            wait = 5 * attempt
            progress(f"download of {filename} failed ({type(e).__name__}); retrying in {wait}s")
            time.sleep(wait)


def _keys(path: str) -> list[str]:
    from safetensors import safe_open
    with safe_open(path, framework="pt") as sf:
        return list(sf.keys())


def _fp16():
    import torch
    return torch.float16
