"""Adapter plugin groundwork.

The raw base model serves fine without an adapter, but SwarmNet's value
is the trained adapter: the recursive agent detail, knowledge focus, and
build identity all live there. An adapter must therefore be a checked
plugin, not a loose folder path:

- a manifest naming the base model it was trained on, its knowledge
  focus, the Graphify snapshot and code version it belongs with, and a
  hash of its files;
- validation before serving: base model match, required files present,
  hash matches the manifest;
- explicit behavior in split serving: every stage applies its own slice of
  the adapter (per-stage adapter shards, see the end of this file), or the
  adapter is refused with a clear reason. Never a silent downgrade to the
  raw model.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

MANIFEST = "swarmnet-adapter.json"
REQUIRED = ("adapter_config.json",)


def adapter_hash(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.name != MANIFEST:
            h.update(str(p.relative_to(folder)).encode() + b"\0")
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def write_manifest(folder: str | Path, base_model: str, knowledge_focus: str = "general",
                   graphify_snapshot: int | None = None, code_version: str = "") -> dict:
    folder = Path(folder)
    manifest = {"kind": "swarmnet_adapter", "base_model": base_model,
                "knowledge_focus": knowledge_focus,
                "graphify_snapshot": graphify_snapshot,
                "code_version": code_version, "hash": adapter_hash(folder)}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1))
    return manifest


def validate_adapter(adapter: str, base_model: str) -> dict:
    """Check a local adapter folder. Remote adapter names pass through as
    unverified until signed distribution exists."""
    folder = Path(adapter)
    if not folder.is_dir():
        return {"ok": True, "verified": False, "reason": "remote or missing path, not checked"}
    for name in REQUIRED:
        if not (folder / name).exists():
            return {"ok": False, "verified": False, "reason": f"adapter is missing {name}"}
    manifest_path = folder / MANIFEST
    if not manifest_path.exists():
        return {"ok": True, "verified": False,
                "reason": "no swarmnet-adapter.json manifest; serving unverified"}
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("base_model") and manifest["base_model"] != base_model:
        return {"ok": False, "verified": True,
                "reason": f"adapter was trained on {manifest['base_model']}, not {base_model}"}
    if manifest.get("hash") and manifest["hash"] != adapter_hash(folder):
        return {"ok": False, "verified": True, "reason": "adapter files do not match manifest hash"}
    return {"ok": True, "verified": True, "manifest": manifest}


# ---------------------------------------------------------------- per-stage adapter shards
# Split serving gives each PC a few consecutive layers, renumbered from 0 in its own checkpoint
# (see trainer/shards.py). A stage therefore needs only the LoRA tensors of its own layers, with
# the layer number shifted the same way. Doing this per stage keeps split answers identical to
# the answers of a PC holding a full copy: nothing is stripped and nothing is served raw.
LAYER_KEY = re.compile(r"^(.*?\.layers\.)(\d+)(\..+)$")


def layer_of(key: str) -> int | None:
    m = LAYER_KEY.match(key)
    return int(m.group(2)) if m else None


def shard_adapter_state(state: dict, layer_start: int, layer_end: int) -> dict:
    """The part of an adapter's tensors that belongs to layers [layer_start, layer_end), renumbered from 0.

    Tensors that belong to no layer (adapters on the embedding or head) are not part of any shard."""
    if layer_end <= layer_start:
        raise ValueError("bad layer range")
    out = {}
    for key, value in state.items():
        m = LAYER_KEY.match(key)
        if not m:
            continue
        n = int(m.group(2))
        if layer_start <= n < layer_end:
            out[f"{m.group(1)}{n - layer_start}{m.group(3)}"] = value
    return out


def check_shardable(state: dict, num_layers: int) -> None:
    """Refuse an adapter that split serving could not apply faithfully. Raises ValueError."""
    if not any(layer_of(k) is not None for k in state):
        raise ValueError("this adapter has no per-layer weights, so it can't be split across PCs")
    loose = [k for k in state if layer_of(k) is None]
    if loose:
        raise ValueError("this adapter also changes parts outside the layers (" + loose[0].split(".lora")[0] +
                         "), which split serving can't apply yet; serve it on a PC that holds a full copy")
    top = max(n for n in (layer_of(k) for k in state) if n is not None)
    if top >= num_layers:
        raise ValueError(f"this adapter has weights for layer {top}, but the model has {num_layers} layers")


def adapter_folder(adapter: str) -> Path:
    """A local adapter folder: the path itself, or a Hugging Face repo downloaded into the cache."""
    p = Path(adapter)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(adapter, allow_patterns=["adapter_config.json", "adapter_model.safetensors",
                                                           MANIFEST]))


def load_adapter_state(folder: Path) -> dict:
    from safetensors.torch import load_file
    f = Path(folder) / "adapter_model.safetensors"
    if not f.exists():
        raise ValueError("this adapter has no adapter_model.safetensors (only safetensors adapters can be split)")
    return load_file(str(f))


def adapter_tensor_names(folder: Path) -> list[str] | None:
    """Tensor names in a local adapter, read without loading the weights. None if safetensors isn't installed here."""
    try:
        from safetensors import safe_open
    except ImportError:
        return None
    f = Path(folder) / "adapter_model.safetensors"
    if not f.exists():
        raise ValueError("this adapter has no adapter_model.safetensors (only safetensors adapters can be split)")
    with safe_open(str(f), framework="np") as g:
        return list(g.keys())
