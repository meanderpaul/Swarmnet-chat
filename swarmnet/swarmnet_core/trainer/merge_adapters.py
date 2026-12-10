"""Stitch the per-stage LoRA adapters back into one adapter for the full model.

Each stage numbered its layers from 0. This shifts them back to the real layer
numbers using each stage's meta.json, and writes a normal PEFT adapter folder you
can load with PeftModel.from_pretrained(base_model, out_dir).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

LAYER = re.compile(r"(\.layers\.)(\d+)(\.)")


def merge(stage_dirs: list[str], out: str) -> dict:
    from safetensors import safe_open
    from safetensors.torch import save_file

    merged, cfg, covered = {}, None, []
    for d in stage_dirs:
        d = Path(d)
        root = d.parent if d.name == "adapter" else d
        meta = json.loads((root / "meta.json").read_text())
        offset = meta["layer_start"]
        covered.append((meta["layer_start"], meta["layer_end"]))
        with safe_open(str(root / "adapter" / "adapter_model.safetensors"), framework="pt") as sf:
            for k in sf.keys():
                nk = LAYER.sub(lambda m: f"{m.group(1)}{int(m.group(2)) + offset}{m.group(3)}", k)
                merged[nk] = sf.get_tensor(k)
        if cfg is None:
            cfg = json.loads((root / "adapter" / "adapter_config.json").read_text())
            cfg["base_model_name_or_path"] = meta["model"]
    covered.sort()
    gaps = [(a[1], b[0]) for a, b in zip(covered, covered[1:]) if a[1] != b[0]]
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(outp / "adapter_model.safetensors"))
    (outp / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    return {"out": str(outp), "tensors": len(merged), "layers": [covered[0][0], covered[-1][1]],
            "gaps": gaps}
