"""Serve one model split across several PCs, for models too big for any single GPU.

Each PC holds a slice of the model's layers (the same slicing as training, downloaded per
slice), and the PCs are chained with SwarmNet's own TCP link (comm.py). The first PC also runs
the chat API (OpenAI-compatible, localhost:11435) that the mesh hands chats to.

For every request, word by word:
  * the first PC turns the words so far into vectors and runs its layers,
  * each next PC runs its layers on what it received and passes the result on,
  * the last PC turns the result into the next word and tells the first PC (through rank 0),
  * every PC keeps its own layers' memory of the conversation (the KV cache), so after the
    first pass only the newest word travels down the chain.

Messages on the chain, in order (all fixed-size arrays, see comm.py):
  cmd    int64[3]   [op, tokens, 0]   op: 0 keep-alive, 1 new conversation, 2 next word, 3 stop
  params float32[3] [temperature, top_p, top_k]       (op 1 only)
  act    float16[1, tokens, hidden]                   (ops 1 and 2)
then every PC joins one all_reduce(max) that carries the chosen word to rank 0.
Idle chains send a keep-alive every minute so no link times out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .inference import fit_output_budget
from .trainer.comm import LinkError, Pipe

KEEPALIVE_S = 60
OP_KEEPALIVE, OP_PREFILL, OP_DECODE, OP_STOP = 0, 1, 2, 3


# ---------------------------------------------------------------- the word-by-word protocol
def follower_loop(pipe: Pipe, compute, hidden: int) -> None:
    """Ranks 1..N-1: run this PC's layers on whatever comes down the chain, until told to stop."""
    last = pipe.rank == pipe.world - 1
    params = np.array([0.7, 0.9, 40], np.float32)
    while True:
        cmd = pipe.recv_array("prev", "cmd", (3,), "int64")
        if not last:
            pipe.send_array("next", cmd, "cmd")
        op, n = int(cmd[0]), int(cmd[1])
        if op == OP_STOP:
            return
        if op == OP_KEEPALIVE:
            continue
        if op == OP_PREFILL:
            params = pipe.recv_array("prev", "params", (3,), "float32")
            if not last:
                pipe.send_array("next", params, "params")
        h = pipe.recv_array("prev", "act", (1, n, hidden), "float16")
        h = compute.layers(h, reset=op == OP_PREFILL)
        if last:
            word = compute.sample(h, params)
        else:
            pipe.send_array("next", h, "act")
            word = -1
        pipe.all_reduce([float(word)], "max")


class Driver:
    """Rank 0: runs the first slice and drives the chain. One conversation at a time."""

    def __init__(self, pipe: Pipe, compute, hidden: int):
        self.pipe, self.compute, self.hidden = pipe, compute, hidden
        self.lock = threading.Lock()
        self.last_sent = time.time()
        self.broken = ""

    def _send_cmd(self, op: int, n: int) -> None:
        self.pipe.send_array("next", np.array([op, n, 0], np.int64), "cmd")
        self.last_sent = time.time()

    def step(self, ids: np.ndarray, new: bool, params: np.ndarray) -> int:
        n = ids.shape[1]
        self._send_cmd(OP_PREFILL if new else OP_DECODE, n)
        if new:
            self.pipe.send_array("next", params.astype(np.float32), "params")
        h = self.compute.layers(self.compute.embed(ids), reset=new)
        self.pipe.send_array("next", h, "act")
        return int(self.pipe.all_reduce([-1.0], "max")[0])

    def generate(self, prompt_ids: list[int], params: np.ndarray, max_new: int, eos: set[int]):
        """Yield word ids one by one."""
        with self.lock:
            if self.broken:
                raise LinkError(self.broken)
            try:
                word = self.step(np.array([prompt_ids], np.int64), True, params)
                for _ in range(max_new):
                    if word in eos or word < 0:
                        return
                    yield word
                    word = self.step(np.array([[word]], np.int64), False, params)
            except LinkError as e:
                self.broken = str(e)
                raise

    def keepalive(self) -> None:
        """Background: keep idle links open. Exits (and lets the caller restart) if the chain breaks."""
        while not self.broken:
            time.sleep(5)
            if time.time() - self.last_sent < KEEPALIVE_S or not self.lock.acquire(blocking=False):
                continue
            try:
                self._send_cmd(OP_KEEPALIVE, 0)
            except LinkError as e:
                self.broken = str(e)
            finally:
                self.lock.release()

    def stop(self) -> None:
        try:
            with self.lock:
                self._send_cmd(OP_STOP, 0)
        except Exception:
            pass


def apply_adapter_shard(base, spec: dict):
    """Put this stage's slice of the adapter on its layers. Refuses, never serves the raw model, if it can't.

    The slice is cut from the whole adapter by layer number (adapter.shard_adapter_state), so a split model
    answers like a PC holding a full copy. The adapter folder must be on this PC (or a Hugging Face repo)."""
    from . import adapter as ad
    check = ad.validate_adapter(spec["adapter"], spec["model"])
    if not check["ok"]:
        raise RuntimeError(check["reason"])
    folder = ad.adapter_folder(spec["adapter"])
    state = ad.load_adapter_state(folder)
    ad.check_shardable(state, int(spec.get("num_layers") or 10 ** 6))
    shard = ad.shard_adapter_state(state, spec["layer_start"], spec["layer_end"])
    if not shard:
        raise RuntimeError(f"the adapter has no weights for layers {spec['layer_start']}-{spec['layer_end'] - 1}; "
                           "refusing to serve this part of the model without it")
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    cfg = LoraConfig.from_pretrained(str(folder))
    model = get_peft_model(base, cfg)
    res = set_peft_model_state_dict(model, shard)
    bad = list(getattr(res, "unexpected_keys", None) or [])
    if bad:
        raise RuntimeError(f"the adapter slice doesn't fit this part of the model ({bad[0]})")
    model.eval()
    return model.base_model.model


# ---------------------------------------------------------------- the GPU side (PyTorch)
class TorchStage:
    """This PC's slice of the model in 4-bit, with its own conversation memory (KV cache)."""

    def __init__(self, spec: dict, progress):
        from .trainer.shards import prepare_stage
        work = Path(spec["work_dir"])
        stage_dir = work / "serve-stages" / (f"{spec['model'].replace('/', '__')}_{spec['layer_start']}-"
                                             f"{spec['layer_end']}_{int(spec['first'])}{int(spec['last'])}")
        prepare_stage(spec["model"], spec["layer_start"], spec["layer_end"], spec["first"], spec["last"],
                      stage_dir, progress=progress)
        os.environ["USE_HUB_KERNELS"] = "NO"
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA isn't available to PyTorch on this PC.")
        progress("loading this PC's layers into the GPU")
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        kw = dict(quantization_config=bnb, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa",
                  use_kernels=False)
        try:
            base = AutoModelForCausalLM.from_pretrained(str(stage_dir), **kw)
        except TypeError:
            kw.pop("use_kernels")
            kw["torch_dtype"] = kw.pop("dtype")
            base = AutoModelForCausalLM.from_pretrained(str(stage_dir), **kw)
        base.eval()
        if spec.get("adapter"):
            progress("applying this PC's slice of the adapter")
            base = apply_adapter_shard(base, spec)
        extras = load_file(str(stage_dir / "extras.safetensors"), device="cuda:0") \
            if (stage_dir / "extras.safetensors").exists() else {}
        self.torch = torch
        self.inner = base.model
        self.blocks = list(self.inner.layers)
        self.rotary = self.inner.rotary_emb
        self.norm = self.inner.norm
        self.embed_w = extras.get("embed")
        self.head_w = extras.get("lm_head")
        self.hidden = base.config.hidden_size
        self.dev = torch.device("cuda", 0)
        self.cache = None
        self.pos = 0

    def embed(self, ids: np.ndarray) -> np.ndarray:
        t = self.torch
        with t.inference_mode():
            x = t.nn.functional.embedding(t.from_numpy(ids).to(self.dev), self.embed_w)
        return x.half().cpu().numpy()

    def layers(self, h: np.ndarray, reset: bool) -> np.ndarray:
        t = self.torch
        from transformers.cache_utils import DynamicCache
        if reset or self.cache is None:
            self.cache, self.pos = DynamicCache(), 0
        with t.inference_mode():
            x = t.from_numpy(np.ascontiguousarray(h)).to(self.dev)
            n = x.shape[1]
            positions = t.arange(self.pos, self.pos + n, device=self.dev)
            pos_ids = positions.unsqueeze(0)
            cos, sin = self.rotary(x, pos_ids)
            for layer in self.blocks:
                try:
                    out = layer(x, attention_mask=None, position_ids=pos_ids, past_key_values=self.cache,
                                use_cache=True, cache_position=positions, position_embeddings=(cos, sin))
                except TypeError:          # older transformers call it past_key_value
                    out = layer(x, attention_mask=None, position_ids=pos_ids, past_key_value=self.cache,
                                use_cache=True, cache_position=positions, position_embeddings=(cos, sin))
                x = out[0] if isinstance(out, tuple) else out
            self.pos += n
        return x.half().cpu().numpy()

    def sample(self, h: np.ndarray, params: np.ndarray) -> int:
        t = self.torch
        temperature, top_p, top_k = float(params[0]), float(params[1]), int(params[2])
        with t.inference_mode():
            x = t.from_numpy(np.ascontiguousarray(h[:, -1:])).to(self.dev)
            logits = t.nn.functional.linear(self.norm(x), self.head_w).float()[0, -1]
            if temperature <= 0:
                return int(logits.argmax())
            probs = t.softmax(logits / temperature, -1)
            if top_k > 0:
                kth = t.topk(probs, min(top_k, probs.numel())).values[-1]
                probs = t.where(probs < kth, t.zeros_like(probs), probs)
            if 0 < top_p < 1:
                sp, si = t.sort(probs, descending=True)
                keep = t.cumsum(sp, 0) - sp < top_p
                mask = t.zeros_like(probs, dtype=t.bool)
                mask[si[keep]] = True
                probs = t.where(mask, probs, t.zeros_like(probs))
            return int(t.multinomial(probs / probs.sum(), 1))


class PipelineGenerator:
    """The chat API's generator (see inference.make_handler) on the first PC of the chain."""

    def __init__(self, model: str, max_context: int):
        self.model, self.max_context = model, max_context
        self.driver: Driver | None = None
        self.tokenizer = None
        self.loading, self.load_error = True, ""

    @property
    def loaded(self) -> bool:
        return self.driver is not None and not self.load_error

    def generate(self, messages: list[dict], params: dict):
        if not self.loaded:
            raise RuntimeError(self.load_error or "the model is still loading")
        tok = self.tokenizer
        from .inference import ThinkFilter, chat_prompt, opens_thinking
        prompt = chat_prompt(tok, messages)
        opened = ThinkFilter.OPEN if opens_thinking(prompt) else ""
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        max_new = fit_output_budget(len(ids), int(params["max_tokens"]), self.max_context, "the split model")
        eos = {i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) if isinstance(i, int) and i >= 0}
        p = np.array([float(params.get("temperature", 0.7)), float(params.get("top_p", 0.9)),
                      float(params.get("top_k", 40))], np.float32)
        out: list[int] = []
        shown = ""
        try:
            for word in self.driver.generate(ids, p, max_new, eos):
                out.append(word)
                text = tok.decode(out, skip_special_tokens=True)
                if len(text) > len(shown) and not text.endswith("�"):
                    yield opened + text[len(shown):]
                    shown, opened = text, ""
        except LinkError as e:
            self.load_error = f"Lost a PC in the chain: {e}"
            threading.Timer(1.0, lambda: os._exit(2)).start()   # the agent restarts the whole chain
            raise RuntimeError(self.load_error) from None


# ---------------------------------------------------------------- the process
TOKENIZER_FETCH_S = 120


def load_tokenizer(model: str, work_dir: Path):
    """The model's tokenizer, without ever waiting forever on the network.

    Order: a copy kept next to this PC's stage, then the Hugging Face cache, then a download that
    gives up after TOKENIZER_FETCH_S seconds (a connection that hangs, such as a broken IPv6 route,
    would otherwise leave the whole chain waiting with nothing in the log). A downloaded tokenizer is
    kept so the next start needs no network at all."""
    from transformers import AutoTokenizer
    keep = work_dir / "tokenizers" / model.replace("/", "__")
    for src in (keep, model):
        try:
            return AutoTokenizer.from_pretrained(str(src), local_files_only=True)
        except Exception:
            pass
    box: dict = {}

    def fetch() -> None:
        try:
            box["tok"] = AutoTokenizer.from_pretrained(model)
        except BaseException as e:
            box["err"] = e

    t = threading.Thread(target=fetch, daemon=True, name="tokenizer")
    t.start()
    t.join(TOKENIZER_FETCH_S)
    if "tok" not in box:
        why = f"{type(box['err']).__name__}: {box['err']}"[:150] if "err" in box else "no answer"
        raise RuntimeError(f"Couldn't download the tokenizer for {model} from Hugging Face within "
                           f"{TOKENIZER_FETCH_S} s ({why}). Check this PC's internet connection "
                           "(a broken IPv6 route can cause this).")
    try:
        box["tok"].save_pretrained(str(keep))
    except Exception:
        pass
    return box["tok"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--status", required=True)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    status_path = Path(a.status)

    def status(phase: str, detail: str = "") -> None:
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"phase": phase, "detail": detail, "ts": time.time()}))
        os.replace(tmp, status_path)

    first = spec["rank"] == 0
    gen = None
    if first:
        from http.server import ThreadingHTTPServer
        from .inference import InferenceConfig, make_handler
        gen = PipelineGenerator(spec["model"], int(spec.get("max_context", 4096)))
        cfg = InferenceConfig(model=spec["model"], served_name="swarmnet",
                              max_context=int(spec.get("max_context", 4096)),
                              system_prompt_file=spec.get("system_prompt_file"))
        server = ThreadingHTTPServer(("127.0.0.1", int(spec.get("api_port", 11435))), make_handler(cfg, gen))
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        status("loading", "downloading this PC's share of the model")
        compute = TorchStage(spec, lambda msg, pct=None: status("loading", msg))
        if first:
            status("loading", "getting the model's tokenizer")
            gen.tokenizer = load_tokenizer(spec["model"], Path(spec["work_dir"]))
        status("connecting", f"connecting to the other {spec['world'] - 1} PC(s) in the chain")
        pipe = Pipe(spec["rank"], spec["world"], spec["addrs"], int(spec["port"]), spec["key"],
                    status=lambda msg: status("connecting", msg))
        status("ready", f"holding layers {spec['layer_start']}–{spec['layer_end'] - 1}")
        if first:
            driver = Driver(pipe, compute, compute.hidden)
            gen.driver, gen.loading = driver, False
            print("[serve-split] all PCs connected; the split model is ready", flush=True)
            driver.keepalive()                       # returns only when the chain breaks
            raise LinkError(driver.broken)
        follower_loop(pipe, compute, compute.hidden)
    except LinkError as e:
        status("error", f"Lost the connection to another PC in the chain ({e}). Restarting.")
        if gen:
            gen.load_error = str(e)
        print(f"[serve-split] {e}", flush=True)
        sys.exit(2)
    except Exception as e:
        status("error", f"{type(e).__name__}: {e}"[:300])
        if gen:
            gen.load_error, gen.loading = f"{type(e).__name__}: {e}"[:300], False
        print(f"[serve-split] failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(2)
        sys.exit(1)


if __name__ == "__main__":
    main()
