"""Split a decoder-only model's layers across nodes so each stage fits its VRAM budget.

The estimates assume QLoRA training: base weights in 4-bit (bitsandbytes NF4),
embeddings and lm_head kept in fp16 (bitsandbytes does not quantize them),
LoRA adapters in fp32 with AdamW state, and per-layer activation checkpointing.
They are deliberately a little pessimistic; the trainer also enforces each
node's cap with the runtime memory-fraction API (torch.cuda on CUDA and HIP/ROCm builds).
"""

from __future__ import annotations

import itertools
import json
import math
import urllib.request
import dataclasses
from dataclasses import dataclass, field, asdict

GB = 1024 ** 3

# Module names LoRA attaches to, per architecture family.
LORA_TARGETS = {
    "phi3": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
    "default": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


@dataclass
class TrainSettings:
    seq_len: int = 512
    micro_batch: int = 1
    lora_r: int = 16
    grad_accum: int = 1               # micro-batches a pipeline keeps in flight (1F1B), so activations are kept for several
    cuda_context_gb: float = 0.55     # runtime context + workspace per process (name kept for saved settings)

    @property
    def runtime_context_gb(self) -> float:
        return self.cuda_context_gb
    fragmentation: float = 1.12       # allocator slack


@dataclass
class ModelShape:
    model_type: str
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    tied: bool

    @classmethod
    def from_config(cls, cfg: dict) -> "ModelShape":
        hidden = cfg["hidden_size"]
        heads = cfg["num_attention_heads"]
        return cls(
            model_type=cfg.get("model_type", "llama"),
            hidden=hidden,
            intermediate=cfg["intermediate_size"],
            layers=cfg["num_hidden_layers"],
            heads=heads,
            kv_heads=cfg.get("num_key_value_heads") or heads,
            head_dim=cfg.get("head_dim") or hidden // heads,
            vocab=cfg["vocab_size"],
            tied=bool(cfg.get("tie_word_embeddings", False)),
        )

    # (in_features, out_features) of every Linear in one decoder layer
    def linears(self) -> list[tuple[int, int]]:
        h, i = self.hidden, self.intermediate
        q, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        return [(h, q), (h, kv), (h, kv), (q, h), (h, i), (h, i), (i, h)]

    def layer_params(self) -> int:
        return sum(a * b for a, b in self.linears())

    def total_params(self) -> int:
        emb = self.vocab * self.hidden
        return self.layers * self.layer_params() + emb * (1 if self.tied else 2)


@dataclass
class MemoryModel:
    shape: ModelShape
    ts: TrainSettings
    inflight: int = 1           # micro-batches a stage holds at once (1F1B: up to the number of stages)

    def per_layer_bytes(self) -> float:
        s, ts = self.shape, self.ts
        weights = self.shape.layer_params() * 0.5 * 1.07        # NF4 + quant state
        norms = 2 * s.hidden * 2
        lora_params = sum(ts.lora_r * (a + b) for a, b in s.linears())
        lora_state = lora_params * 16                          # fp32 weight + grad + Adam m, v
        saved_input = ts.micro_batch * ts.seq_len * s.hidden * 2 * self.inflight   # checkpoint keeps layer input
        return weights + norms + lora_state + saved_input

    def recompute_peak_bytes(self) -> float:
        """Transient memory while one layer is recomputed and back-propagated."""
        s, ts = self.shape, self.ts
        tok = ts.micro_batch * ts.seq_len
        acts = tok * (6 * s.hidden + 4 * s.intermediate) * 2
        dequant = max(a * b for a, b in s.linears()) * 2        # one dequantized weight in fp16
        return acts * 2 + dequant

    def comm_buffers_bytes(self) -> float:
        tok = self.ts.micro_batch * self.ts.seq_len
        return 4 * tok * self.shape.hidden * 2

    def first_extra_bytes(self) -> float:
        return self.shape.vocab * self.shape.hidden * 2         # fp16 embedding

    def last_extra_bytes(self) -> float:
        s, tok = self.shape, self.ts.micro_batch * self.ts.seq_len
        lm_head = s.vocab * s.hidden * 2
        logits = tok * s.vocab * (2 + 4 + 4)                    # fp16 logits, fp32 for CE, grad
        return lm_head + logits + s.hidden * 2

    def stage_bytes(self, n_layers: int, first: bool, last: bool) -> float:
        b = self.ts.runtime_context_gb * GB
        b += self.comm_buffers_bytes() + self.recompute_peak_bytes()
        b += n_layers * self.per_layer_bytes()
        if first:
            b += self.first_extra_bytes()
        if last:
            b += self.last_extra_bytes()
        return b * self.ts.fragmentation


@dataclass
class NodeBudget:
    node_id: str
    name: str
    budget_gb: float
    vendor: str = "nvidia"
    backend: str = "cuda"
    training: str = "supported"
    quantization: list[str] = field(default_factory=lambda: ["nf4"])
    capability_reason: str = ""
    can_lead: bool = True          # stage 0 reads the dataset, so it must be a PC that has it (not one joining over the internet)

    @property
    def can_train(self) -> bool:
        return self.training == "supported" and "nf4" in self.quantization


@dataclass
class Stage:
    rank: int
    node_id: str
    name: str
    layer_start: int
    layer_end: int          # exclusive
    first: bool
    last: bool
    need_gb: float
    budget_gb: float
    group: int = 0          # low-communication training: which copy of the pipeline this stage belongs to
    stage: int = 0          # and its position inside that copy

    @property
    def n_layers(self) -> int:
        return self.layer_end - self.layer_start


@dataclass
class Plan:
    ok: bool
    message: str
    model: str
    total_params_b: float
    single_node: list[dict] = field(default_factory=list)   # per-node "fits alone?" checks
    stages: list[Stage] = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        for st in d["stages"]:
            st["n_layers"] = st["layer_end"] - st["layer_start"]
        return d


def _split_for_order(mm: MemoryModel, order: list[NodeBudget]):
    """Return (stages, worst_utilisation) for a fixed node order, or None if it can't fit."""
    n = len(order)
    mm = dataclasses.replace(mm, inflight=max(1, min(int(mm.ts.grad_accum), n)))
    L = mm.shape.layers
    per = mm.per_layer_bytes() * mm.ts.fragmentation
    caps = []
    for idx, nb in enumerate(order):
        fixed = mm.stage_bytes(0, idx == 0, idx == n - 1)
        free = nb.budget_gb * GB - fixed
        caps.append(max(0, int(free // per)))
    if sum(caps) < L or any(c < 1 for c in caps):
        return None
    # Spread layers in proportion to capacity so every node ends at similar utilisation.
    total_cap = sum(caps)
    counts = [min(c, max(1, math.floor(L * c / total_cap))) for c in caps]
    while sum(counts) < L:   # hand leftovers to the node with most spare room
        j = max(range(n), key=lambda k: (caps[k] - counts[k]) / caps[k] if counts[k] < caps[k] else -1)
        counts[j] += 1
    while sum(counts) > L:
        j = max(range(n), key=lambda k: counts[k] / caps[k] if counts[k] > 1 else -1)
        counts[j] -= 1
    stages, start, worst = [], 0, 0.0
    for idx, (nb, c) in enumerate(zip(order, counts)):
        first, last = idx == 0, idx == n - 1
        need = mm.stage_bytes(c, first, last) / GB
        worst = max(worst, need / nb.budget_gb)
        stages.append(Stage(idx, nb.node_id, nb.name, start, start + c, first, last,
                            round(need, 2), round(nb.budget_gb, 2)))
        start += c
    return stages, worst


def make_plan(config: dict, nodes: list[NodeBudget], model_name: str = "",
              ts: TrainSettings | None = None) -> Plan:
    ts = ts or TrainSettings()
    excluded = [nb for nb in nodes if not nb.can_train]
    nodes = [nb for nb in nodes if nb.can_train]
    shape = ModelShape.from_config(config)
    mm = MemoryModel(shape, ts)
    plan = Plan(False, "", model_name, round(shape.total_params() / 1e9, 2), settings=asdict(ts))

    for nb in nodes:
        need = mm.stage_bytes(shape.layers, True, True) / GB
        plan.single_node.append({"node_id": nb.node_id, "name": nb.name,
                                 "need_gb": round(need, 2), "budget_gb": round(nb.budget_gb, 2),
                                 "fits": need <= nb.budget_gb})
    if not nodes:
        if excluded:
            plan.message = ("No training-capable nodes online. Excluded: " +
                            "; ".join(f"{nb.name} ({nb.vendor}/{nb.backend}, {nb.training})" for nb in excluded) +
                            ". CPU and staged AMD nodes may help with other work, not QLoRA stages.")
        else:
            plan.message = "No nodes online."
        return plan

    best = None
    # Few nodes in a test cluster, so trying every order is cheap (<= 6 nodes -> 720 orders).
    if not any(nb.can_lead for nb in nodes):
        plan.message = ("Only PCs that joined over the internet are online. The first training stage reads the dataset, "
                        "so at least one PC on your own network (with the data folder) must take part.")
        return plan
    orders = (itertools.permutations(nodes) if len(nodes) <= 6
              else [sorted(nodes, key=lambda x: (not x.can_lead, -x.budget_gb))])
    for order in orders:
        if not order[0].can_lead:
            continue
        res = _split_for_order(mm, list(order))
        if res and (best is None or res[1] < best[1]):
            best = res
    if best is None:
        total = sum(nb.budget_gb for nb in nodes)
        need = mm.stage_bytes(shape.layers, True, True) / GB
        plan.message = (f"Doesn't fit: needs about {need:.1f} GB plus per-stage overhead, "
                        f"the nodes offer {total:.1f} GB in total. Raise VRAM caps, add a node, "
                        f"shorten seq_len or pick a smaller model.")
        return plan
    plan.stages, worst = best
    plan.ok = True
    alone = [s for s in plan.single_node if s["fits"]]
    plan.message = (f"Fits across {len(nodes)} node(s), worst stage at {worst:.0%} of its cap. "
                    + ("Too big for any single node — this run needs the swarm."
                       if not alone else
                       f"Note: also fits on {', '.join(s['name'] for s in alone)} alone."))
    return plan


def make_group_plan(config: dict, nodes: list[NodeBudget], model_name: str = "",
                    ts: TrainSettings | None = None) -> Plan:
    """Low-communication plan: several copies of the layer-split pipeline ("groups") train side by side and only
    merge now and then (DiLoCo style). Every group uses the same layer ranges, so stage j of each group holds the same
    layers and can merge its LoRA slice with the others. A group may be a single PC when it holds the whole model.

    The plan with the most groups wins (at least two). Fewer than two groups fit: the ordinary pipeline plan comes
    back instead, with a note, so training still runs. Stage 0 of group 0 reads the dataset, so it is a PC with it."""
    ts = ts or TrainSettings()
    able = [nb for nb in nodes if nb.can_train]
    plain = make_plan(config, nodes, model_name, ts)
    best = None
    for K in range(1, min(16, len(able) // 2) + 1):
        if best is not None and len(able) // K <= best[0]:
            break                       # more PCs per copy can't give more copies than we already have
        for G in range(min(len(able) // K, 32), 1, -1):
            if best is not None and G <= best[0]:
                break
            pool = sorted(able, key=lambda nb: (-nb.budget_gb, nb.node_id))[:G * K]
            cols = [pool[c * G:(c + 1) * G] for c in range(K)]
            virtual = [NodeBudget(f"col{c}", f"col{c}", min(nb.budget_gb for nb in col),
                                  can_lead=any(nb.can_lead for nb in col)) for c, col in enumerate(cols)]
            vp = make_plan(config, virtual, model_name, ts)
            if not vp.ok:
                continue
            members = []                # members[i] = the PCs that hold pipeline stage i, one per group
            for v in vp.stages:
                col = cols[int(v.node_id[3:])]
                members.append(sorted(col, key=lambda nb: (not nb.can_lead, -nb.budget_gb, nb.node_id)))   # near PCs first
            stages = []
            for gi in range(G):
                for i, v in enumerate(vp.stages):
                    nb = members[i][gi]
                    stages.append(Stage(gi * K + i, nb.node_id, nb.name, v.layer_start, v.layer_end, i == 0, i == K - 1,
                                        v.need_gb, round(nb.budget_gb, 2), group=gi, stage=i))
            best = (G, K, stages, vp)
            break
    if best is None:
        note = ("Low-communication training needs enough PCs for at least two copies of the pipeline "
                "(each copy has to fit the model). Running as one ordinary pipeline for now. ")
        plain.message = note + plain.message
        plain.settings["groups"] = 1
        return plain
    G, K, stages, vp = best
    plan = Plan(True, "", model_name, vp.total_params_b, single_node=vp.single_node, stages=stages,
                settings=dict(vp.settings))
    plan.settings.update(mode="groups", groups=G, stages_per_group=K)
    left = len(able) - G * K
    plan.message = (f"Low-communication: {G} copies of a {K}-PC pipeline" if K > 1 else
                    f"Low-communication: {G} PCs each holding the whole model") + \
        ", merged every few steps; only small int8 updates cross the internet." + \
        (f" {left} PC(s) sit this one out." if left else "")
    return plan


def fetch_hf_config(repo: str, token: str | None = None) -> dict:
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(req, timeout=20) as r:
        cfg = json.load(r)
    # Some multimodal repos nest the language model config.
    return cfg.get("text_config", cfg)


# ---------------------------------------------------------------------------
# Model ladders: sizes of one family, so the dashboard can show which ones the
# swarm can train now and what it would take to move up a size.
# Shapes are built in (from each model's config.json) so this works offline.
# ---------------------------------------------------------------------------

def _cfg(model_type, h, i, layers, heads, kv, vocab, tied, head_dim=None):
    c = dict(model_type=model_type, hidden_size=h, intermediate_size=i, num_hidden_layers=layers,
             num_attention_heads=heads, num_key_value_heads=kv, vocab_size=vocab,
             tie_word_embeddings=tied)
    if head_dim:
        c["head_dim"] = head_dim
    return c


LADDERS: dict[str, dict] = {
    "qwen3": {"label": "Qwen3 (open, no login)", "rungs": [
        ("Qwen/Qwen3-0.6B", _cfg("qwen3", 1024, 3072, 28, 16, 8, 151936, True, 128)),
        ("Qwen/Qwen3-1.7B", _cfg("qwen3", 2048, 6144, 28, 16, 8, 151936, True, 128)),
        ("Qwen/Qwen3-4B", _cfg("qwen3", 2560, 9728, 36, 32, 8, 151936, True, 128)),
        ("Qwen/Qwen3-8B", _cfg("qwen3", 4096, 12288, 36, 32, 8, 151936, False, 128)),
        ("Qwen/Qwen3-14B", _cfg("qwen3", 5120, 17408, 40, 40, 8, 151936, False, 128)),
        ("Qwen/Qwen3-32B", _cfg("qwen3", 5120, 25600, 64, 64, 8, 151936, False, 128)),
    ]},
    "llama3": {"label": "Llama 3.x (needs Hugging Face login + license)", "rungs": [
        ("meta-llama/Llama-3.2-1B", _cfg("llama", 2048, 8192, 16, 32, 8, 128256, True, 64)),
        ("meta-llama/Llama-3.2-3B", _cfg("llama", 3072, 8192, 28, 24, 8, 128256, True, 128)),
        ("meta-llama/Llama-3.1-8B", _cfg("llama", 4096, 14336, 32, 32, 8, 128256, False)),
        ("meta-llama/Llama-3.1-70B", _cfg("llama", 8192, 28672, 80, 64, 8, 128256, False)),
    ]},
}


def known_config(repo: str) -> dict | None:
    for fam in LADDERS.values():
        for name, cfg in fam["rungs"]:
            if name.lower() == repo.lower():
                return dict(cfg)
    return None


def _fits(cfg: dict, nodes: list[NodeBudget], ts: TrainSettings) -> bool:
    mm = MemoryModel(ModelShape.from_config(cfg), ts)
    orders = itertools.permutations(nodes) if len(nodes) <= 4 else [sorted(nodes, key=lambda x: -x.budget_gb)]
    return any(_split_for_order(mm, list(o)) for o in orders)


def ladder(family: str, nodes: list[NodeBudget], ts: TrainSettings | None = None,
           current: str | None = None) -> dict:
    """Evaluate every size of a family against the swarm.

    For sizes that don't fit, find the smallest extra PC (VRAM cap) that would make them fit,
    trying one extra PC and then two equal ones.
    """
    ts = ts or TrainSettings()
    fam = LADDERS[family]
    rows, largest_ok = [], None
    for idx, (name, cfg) in enumerate(fam["rungs"]):
        p = make_plan(cfg, nodes, name, ts)
        shape = ModelShape.from_config(cfg)
        row = {"model": name, "params_b": round(shape.total_params() / 1e9, 2),
               "layers": shape.layers, "ok": p.ok,
               "alone": [s["name"] for s in p.single_node if s["fits"]],
               "single_need_gb": round(MemoryModel(shape, ts).stage_bytes(shape.layers, True, True) / GB, 1),
               "worst_use": max((s.need_gb / s.budget_gb for s in p.stages), default=None),
               "stages": len(p.stages), "unlock": None}
        if p.ok:
            largest_ok = idx
        else:
            row["unlock"] = _unlock(cfg, nodes, ts)
        rows.append(row)

    names = [r["model"].lower() for r in rows]
    cur = names.index(current.lower()) if current and current.lower() in names else None
    nxt = None
    if cur is not None and cur + 1 < len(rows):
        nxt = cur + 1
    elif cur is None and largest_ok is not None:
        nxt = largest_ok
    for i, r in enumerate(rows):
        r["current"] = i == cur
        r["next"] = i == nxt
        r["largest_fit"] = i == largest_ok
    return {"family": family, "label": fam["label"], "rows": rows,
            "families": {k: v["label"] for k, v in LADDERS.items()}}


def _unlock(cfg: dict, nodes: list[NodeBudget], ts: TrainSettings) -> dict | None:
    for extra in (1, 2):
        lo, hi = 0.5, 48.0
        test = lambda gb: _fits(cfg, nodes + [NodeBudget(f"new{k}", f"new PC {k + 1}", gb) for k in range(extra)], ts)
        if not test(hi):
            continue
        for _ in range(12):
            mid = (lo + hi) / 2
            if test(mid):
                hi = mid
            else:
                lo = mid
        return {"extra_pcs": extra, "cap_gb_each": round(math.ceil(hi * 4) / 4, 2)}
    return None


# ---------------------------------------------------------------- serving (inference)
SERVE_CONTEXT = 4096          # tokens of conversation each serving PC keeps room for
SERVE_OVERHEAD_GB = 0.9       # CUDA context, workspaces, allocator slack per process
# Every split stage is a network hop per token. Slicing an 8B model across
# 15 PCs because they happen to be online would make answers crawl for no
# benefit: copies and small splits win, extra PCs become replicas or stay
# free for training. Cap stages hard; a model that cannot fit inside the
# cap needs bigger PCs or a smaller model, not more hops.
MAX_SPLIT_STAGES = 4
MIN_LAYERS_PER_STAGE = 4

# Tiered agents by GPU allocation: the split cap scales with model size.
# A small agent stays tight, a 32B agent, the stated goal, is allowed a
# wider split because it genuinely needs the pooled VRAM, and frontier
# sizes wider still. Tiers are by approximate parameter count.
AGENT_TIERS = (
    # (max params in billions, tier name, max split stages)
    (9, "small", 4),
    (15, "medium", 6),
    (35, "large-32b", 10),
    (80, "xlarge", 14),
    (float("inf"), "frontier", 20),
)


def agent_tier(config: dict) -> dict:
    """Tier for a model config: name, approx params, split stage cap."""
    shape = ModelShape.from_config(config)
    params_b = (shape.layers * shape.layer_params()
                + shape.vocab * shape.hidden) / 1e9
    for limit, name, cap in AGENT_TIERS:
        if params_b <= limit:
            return {"tier": name, "params_b": round(params_b, 1),
                    "max_split_stages": cap}
    raise AssertionError("unreachable")


def dynamic_split_cap(config: dict, pool: list) -> dict:
    """Split cap from model size AND the actual GPU pool, not a fixed tier.

    Needed stages come from how much VRAM the model copy takes versus what
    the pool's typical PC can actually offer. The tier cap is the ceiling,
    the pool size and minimum layers per stage are floors, and a latency
    allowance grows only when the model genuinely needs the VRAM. A big
    pool of small PCs does not widen an 8B split, and a 32B model on
    roomy PCs stays tight instead of using its full allowance.
    """
    tier = agent_tier(config)
    shape = ModelShape.from_config(config)
    need_gb = serve_copy_gb(config)
    budgets = sorted((nb.budget_gb for nb in pool), reverse=True)
    typical = budgets[len(budgets) // 2] if budgets else 0
    usable = max(0.5, typical - SERVE_OVERHEAD_GB)
    needed = max(2, -(-int(need_gb * 10) // int(usable * 10))) if typical else 2
    by_layers = max(2, shape.layers // MIN_LAYERS_PER_STAGE)
    cap = max(2, min(tier["max_split_stages"], len(pool) or 2, by_layers,
                     needed + 2))
    return {"cap": cap, "tier": tier["tier"], "params_b": tier["params_b"],
            "need_gb": need_gb, "typical_pc_gb": round(typical, 1),
            "needed_stages": needed}


def serve_layer_gb(shape: ModelShape, ctx: int = SERVE_CONTEXT) -> float:
    weights = shape.layer_params() * 0.5 * 1.07                  # 4-bit NF4 + quant state
    kv = 2 * shape.kv_heads * shape.head_dim * ctx * 2           # fp16 K and V for the context
    return (weights + kv + 4 * shape.hidden * 2) / GB


def serve_ends_gb(shape: ModelShape) -> tuple[float, float]:
    """Extra memory of the first stage (embeddings) and of the last stage (norm + output head)."""
    emb = shape.vocab * shape.hidden * 2 / GB
    logits = shape.vocab * 4 * 2 / GB
    return emb, emb + logits


def serve_copy_gb(config: dict) -> float:
    """GPU memory one PC needs to serve the whole model on its own."""
    s = ModelShape.from_config(config)
    first, last = serve_ends_gb(s)
    return round(s.layers * serve_layer_gb(s) + first + last + SERVE_OVERHEAD_GB, 1)


def make_serve_split(config: dict, nodes: list[NodeBudget]) -> dict:
    """Split the model's layers across PCs for serving, when no single PC can hold it.

    Returns {"ok", "message", "stages": [{rank, node_id, name, layer_start, layer_end, first, last,
    need_gb, budget_gb}]}. Uses as few PCs as possible (fewer hops per word), biggest GPUs first.
    """
    s = ModelShape.from_config(config)
    per = serve_layer_gb(s)
    emb, head = serve_ends_gb(s)
    best = None
    pool = sorted(nodes, key=lambda nb: -nb.budget_gb)
    cap = dynamic_split_cap(config, pool)["cap"]
    for k in range(2, min(len(pool), cap) + 1):
        for order in itertools.permutations(pool[:max(k, min(len(pool), 6))], k):
            caps = []
            for i, nb in enumerate(order):
                fixed = SERVE_OVERHEAD_GB + (emb if i == 0 else 0) + (head if i == k - 1 else 0)
                caps.append(max(0, int((nb.budget_gb - fixed) // per)))
            if sum(caps) < s.layers or any(c < MIN_LAYERS_PER_STAGE for c in caps):
                continue
            total = sum(caps)
            counts = [max(1, min(c, round(s.layers * c / total))) for c in caps]
            while sum(counts) > s.layers:
                j = max(range(k), key=lambda i: counts[i] / caps[i] if counts[i] > 1 else -1)
                counts[j] -= 1
            while sum(counts) < s.layers:
                j = max(range(k), key=lambda i: (caps[i] - counts[i]) / caps[i] if counts[i] < caps[i] else -1)
                counts[j] += 1
            worst = max((SERVE_OVERHEAD_GB + c * per + (emb if i == 0 else 0) + (head if i == k - 1 else 0))
                        / order[i].budget_gb for i, c in enumerate(counts))
            if best is None or worst < best[0]:
                best = (worst, order, counts)
        if best:
            break                                                 # fewest PCs that work
    if not best:
        total = sum(nb.budget_gb for nb in nodes)
        return {"ok": False, "stages": [],
                "message": f"Too big even split across all your PCs: needs about "
                           f"{s.layers * per + emb + head:.1f} GB plus overhead, they offer {total:.1f} GB."}
    _, order, counts = best
    stages, start = [], 0
    for i, (nb, c) in enumerate(zip(order, counts)):
        first, last = i == 0, i == len(order) - 1
        need = SERVE_OVERHEAD_GB + c * per + (emb if first else 0) + (head if last else 0)
        stages.append({"rank": i, "node_id": nb.node_id, "name": nb.name, "layer_start": start,
                       "layer_end": start + c, "first": first, "last": last,
                       "need_gb": round(need, 2), "budget_gb": round(nb.budget_gb, 2)})
        start += c
    return {"ok": True, "stages": stages,
            "message": f"Split across {len(stages)} PCs: " + ", ".join(
                f"{st['name']} layers {st['layer_start']}–{st['layer_end'] - 1}" for st in stages)}
