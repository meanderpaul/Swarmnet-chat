"""Local Chat state: saved conversations and truthful status view models.

No coin custody, no private keys, and no invented network or balance data.
Optional rollout/training/wallet JSON is display data supplied by a future
backend; absent data produces an explicit waiting state.
"""
from __future__ import annotations
import json, re, time, uuid
from pathlib import Path
from chat_version import CHAT_VERSION, CORE_COMPATIBILITY

CONTEXT_LIMIT_TOKENS = 32768
WARN_RATIO = 0.85

def estimate_tokens(messages):
    chars = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
    return max(0, (chars + 3) // 4)

def context_view(messages):
    used = estimate_tokens(messages); ratio = used / CONTEXT_LIMIT_TOKENS
    return {"used_tokens_estimate": used, "limit_tokens": CONTEXT_LIMIT_TOKENS,
            "ratio": round(ratio, 4), "warning": ratio >= WARN_RATIO,
            "recommend_split": ratio >= WARN_RATIO,
            "text": ("This conversation is near the reliable context limit. Split into a new chat with a summary to keep answers reliable."
                     if ratio >= WARN_RATIO else "")}

def make_summary(messages, title=""):
    lines = [f"Summary seed from {title or 'previous chat'}:"]
    for m in messages[-12:]:
        role = m.get("role", "message"); text = re.sub(r"\s+", " ", str(m.get("content", ""))).strip()
        if text: lines.append(f"- {role}: {text[:280]}")
    lines.append("Continue from this summary. Ask before assuming details that are not included.")
    return "\n".join(lines)

class ConversationStore:
    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "conversations.json"
    def _load(self):
        try:
            data = json.loads(self.path.read_text())
            return data if isinstance(data, list) else []
        except (OSError, ValueError): return []
    def _save(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp"); tmp.write_text(json.dumps(rows, indent=1)); tmp.replace(self.path)
    @staticmethod
    def _public(row):
        return {**row, "context": context_view(row.get("messages", []))}
    def list(self, query=""):
        q = query.strip().lower(); rows = self._load()
        if q:
            rows = [r for r in rows if q in r.get("title", "").lower() or
                    any(q in str(m.get("content", "")).lower() for m in r.get("messages", []))]
        return [self._public(r) for r in sorted(rows, key=lambda r: r.get("updated_at", 0), reverse=True)]
    def create(self, title="New chat", messages=None, summary=""):
        now = time.time(); msgs = list(messages or [])
        if summary:
            msgs = [{"role": "system", "content": summary}] + msgs
        row = {"id": uuid.uuid4().hex, "title": title.strip()[:100] or "New chat",
               "messages": msgs, "created_at": now, "updated_at": now}
        rows = self._load(); rows.append(row); self._save(rows); return self._public(row)
    def get(self, cid):
        return next((self._public(r) for r in self._load() if r.get("id") == cid), None)
    def save(self, cid, messages, title=None):
        rows = self._load()
        for r in rows:
            if r.get("id") == cid:
                r["messages"] = list(messages); r["updated_at"] = time.time()
                if title is not None: r["title"] = title.strip()[:100] or r["title"]
                self._save(rows); return self._public(r)
        return None
    def rename(self, cid, title):
        row = self.get(cid)
        return self.save(cid, row["messages"], title) if row else None
    def split(self, cid, summary=None):
        row = self.get(cid)
        if not row: return None
        seed = summary if summary is not None else make_summary(row["messages"], row["title"])
        return self.create(row["title"] + " (continued)", summary=seed)

def _clip(value, limit=300):
    return str(value or "")[:limit]

def _network_unavailable(node=None, network=None) -> bool:
    node = node or {}
    network = network or {}
    return bool(network.get("error")) or node.get("state") in (
        "waiting_for_coordinator", "incompatible", "node_error", "coordinator_unreachable")


def rollout_from_network(network, updater=None, node=None):
    """Real rollout notice from coordinator serving/update/Graphify state or Chat updater."""
    network = network or {}
    serve = network.get("serve") if isinstance(network.get("serve"), dict) else {}
    update = network.get("update") if isinstance(network.get("update"), dict) else {}
    graphify = network.get("graphify") if isinstance(network.get("graphify"), dict) else {}
    pending = update.get("pending") if isinstance(update.get("pending"), dict) else {}
    if updater and updater.get("ready"):
        return {"available": True, "kind": "chat", "version": updater.get("version", ""),
                "changes": "SwarmNet Chat update is downloaded and checked.",
                "compatibility": CORE_COMPATIBILITY, "slowdown": "Restart when ready."}
    if pending.get("version"):
        return {"available": True, "kind": "agent", "version": _clip(pending["version"], 40),
                "changes": "A SwarmNet agent update is pending coordinator approval or rollout.",
                "compatibility": CORE_COMPATIBILITY,
                "slowdown": "Responses may be slower while nodes update."}
    if serve.get("serving") or serve.get("model"):
        adapter = _clip(serve.get("adapter"), 120)
        return {"available": True, "kind": "model", "version": _clip(serve.get("model"), 120),
                "changes": ("Serving with adapter " + adapter + ".") if adapter else "Serving the base model without an adapter.",
                "compatibility": CORE_COMPATIBILITY,
                "slowdown": "Responses may be slower while the model loads or training shares GPUs."}
    if graphify.get("snapshot") or graphify.get("version"):
        return {"available": True, "kind": "graphify", "version": _clip(graphify.get("snapshot") or graphify.get("version"), 80),
                "changes": "Approved Graphify knowledge snapshot is available to the agent.",
                "compatibility": CORE_COMPATIBILITY, "slowdown": "No slowdown is expected from the knowledge snapshot."}
    if _network_unavailable(node, network):
        return {"available": False, "text": "Rollout status is unavailable until a coordinator or signed aggregate answers."}
    return {"available": False, "text": "No rollout is currently reported by the coordinator."}

def training_from_network(network, node=None):
    """Real training progress from coordinator job metrics or signed public aggregate."""
    network = network or {}
    job = network.get("job") if isinstance(network.get("job"), dict) else {}
    if job:
        form = job.get("form") if isinstance(job.get("form"), dict) else {}
        metrics = job.get("metrics") if isinstance(job.get("metrics"), list) else []
        last = metrics[-1] if metrics and isinstance(metrics[-1], dict) else {}
        step, total = int(last.get("step") or 0), int(form.get("steps") or 0)
        percent = round(step * 100 / total, 1) if total else None
        projected = "Projection unavailable until at least two metric samples are reported."
        if len(metrics) >= 2 and total and step < total:
            first = metrics[0]
            elapsed = float(last.get("t") or 0) - float(first.get("t") or 0)
            done = step - int(first.get("step") or 0)
            if elapsed > 0 and done > 0:
                seconds = elapsed / done * (total - step)
                projected = f"About {max(1, round(seconds / 60))} minutes remaining at the recent step rate, if nodes stay online."
        return {"available": True, "state": _clip(job.get("status"), 40), "phase": _clip(job.get("status_reason") or job.get("status"), 160),
                "model": _clip(form.get("model"), 120), "step": step, "total_steps": total,
                "percent": percent, "loss": last.get("loss"), "best_loss": job.get("best_loss"),
                "projected_range": projected, "slowdown_warning": job.get("status") in ("starting", "running")}
    public = network.get("public") if isinstance(network.get("public"), dict) else {}
    if public and public.get("training_nodes") is not None:
        return {"available": True, "state": "aggregate", "phase": "Signed network aggregate",
                "training_nodes": public.get("training_nodes"), "nodes_online": public.get("nodes_online"),
                "percent": None, "projected_range": "Step progress is reported by the coordinator when this Chat PC can reach it.",
                "slowdown_warning": bool(public.get("training_nodes"))}
    if _network_unavailable(node, network):
        return {"available": False, "state": "unavailable",
                "text": "Training status is unavailable until a coordinator or signed aggregate answers; retrying with backoff."}
    return {"available": False, "state": "none", "text": "No training job is currently reported by the coordinator or signed network aggregate."}

def status_state(node=None, network=None) -> str:
    node = node or {}
    network = network or {}
    text = str(node.get("text") or node.get("error") or "").lower()
    if "incompatible signature" in text or node.get("state") == "incompatible":
        return "INCOMPATIBLE_COORDINATOR"
    if node.get("state") == "connected":
        job = network.get("job") if isinstance(network.get("job"), dict) else {}
        return "ACTIVE_JOB" if job.get("status") in ("starting", "running") else "CONNECTED_IDLE"
    if node.get("state") in ("waiting_for_coordinator", "coordinator_unreachable", "node_error"):
        return "NO_COORDINATOR"
    if node.get("state") == "connecting":
        return "SEARCHING"
    return "STARTING"


def update_notice(updater=None):
    updater = updater or {}
    state = updater.get("state", "idle")
    version = _clip(updater.get("version"), 40)
    if state == "checking":
        return {"visible": True, "state": state, "version": version,
                "text": "Checking for SwarmNet Chat updates…", "action": ""}
    if state == "downloading":
        return {"visible": True, "state": state, "version": version,
                "text": f"SwarmNet Chat {version} update found. Downloading and checking it…",
                "action": ""}
    if state == "ready" or updater.get("ready"):
        return {"visible": True, "state": "ready", "version": version,
                "text": f"SwarmNet Chat {version} update is downloaded and checked. Restart when ready.",
                "action": "Restart to update"}
    if state == "failed":
        return {"visible": True, "state": state, "version": version,
                "text": "Update check failed. SwarmNet Chat will retry, or check again now.",
                "action": "Retry update check"}
    return {"visible": False, "state": "idle", "version": version, "text": "", "action": "Check for updates"}


def agent_from_network(network=None, node=None):
    network = network or {}
    serve = network.get("serve") if isinstance(network.get("serve"), dict) else {}
    public = network.get("public") if isinstance(network.get("public"), dict) else {}
    serving = bool(serve.get("serving") or serve.get("model") or public.get("serving"))
    model = _clip(serve.get("model"), 120)
    if serving:
        text = "An agent is being served" + (f" ({model})" if model else "") + " and can answer."
    elif node and node.get("state") == "connected":
        text = "Connected, but no agent is being served yet. Start serving on a SwarmNet PC, then try again."
    else:
        text = "No agent is being served yet."
    return {"available": serving, "serving": serving, "model": model, "text": text}


def app_state(data_dir, node, updater, network=None, own_pc=None):
    state = status_state(node, network)
    rollout = rollout_from_network(network, updater, node)
    training = training_from_network(network, node)
    if state not in ("CONNECTED_IDLE", "ACTIVE_JOB") and not (updater or {}).get("ready"):
        rollout = {"available": False, "text": "Rollout status is unavailable until a coordinator or signed aggregate answers."}
        training = {"available": False, "state": "unavailable",
                    "text": "Training status is unavailable until a coordinator or signed aggregate answers; retrying with backoff."}
    return {"chat_version": CHAT_VERSION, "compatibility": CORE_COMPATIBILITY, "status_state": state,
            "node": node, "update": updater, "rollout": rollout, "training": training,
            "agent": agent_from_network(network, node), "own_pc": own_pc or {},
            "update_notice": update_notice(updater)}
