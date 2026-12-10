"""Local inference server for a finished SwarmNet adapter.

This is the first serving path: one PC loads the base model in 4-bit plus the
merged LoRA adapter and exposes an OpenAI-compatible API on localhost. The
WAN portal proxies to it. A later pipeline-inference runner can replace this
upstream when the finished model is too large for one PC.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterable, Protocol
from pathlib import Path
from urllib.parse import urlparse

MAX_BODY = 1 << 20

# Sent as the system message when a chat has none, so the model knows where it is running.
DEFAULT_SYSTEM_PROMPT = (
    "You are the SwarmNet assistant. You run on SwarmNet, a decentralized network of ordinary PCs whose "
    "owners share their graphics cards (GPUs) to train and run AI models together. Your answer is being "
    "generated on one of those PCs, or split across several of them when the model is too big for one GPU. "
    "People reach you through SwarmNet Chat, a lightweight app that joins the swarm over a peer-to-peer mesh; "
    "only chat text travels over the mesh, never files or code. Anyone can join the one SwarmNet swarm; no invite code is needed, "
    "and owners decide when their PC shares its GPU: it steps aside for games, training jobs, battery power and "
    "paused hours. The project is open source at github.com/meanderpaul/swarmnet. "
    "Answer clearly and helpfully. If you are asked about SwarmNet details you don't know, say so instead of "
    "guessing."
)


@dataclass
class InferenceConfig:
    model: str
    adapter: str | None = None
    served_name: str = "swarmnet"
    load_4bit: bool = True
    max_context: int = 8192
    max_tokens: int = 4096
    preload: bool = False        # download and load the model at startup instead of on the first request
    system_prompt_file: str | None = None   # owner's instructions; re-read when it changes, default if missing


_prompt_cache: dict[str, tuple[float, str]] = {}


def system_prompt(config: InferenceConfig) -> str:
    """The owner's instructions from the dashboard if set, else the built-in default."""
    path = config.system_prompt_file
    if path:
        try:
            mtime = Path(path).stat().st_mtime
            cached = _prompt_cache.get(path)
            if not cached or cached[0] != mtime:
                cached = (mtime, Path(path).read_text(encoding="utf-8").strip())
                _prompt_cache[path] = cached
            if cached[1]:
                return cached[1]
        except OSError:
            pass
    return DEFAULT_SYSTEM_PROMPT


MIN_ANSWER_TOKENS = 64


def fit_output_budget(prompt_tokens: int, wanted: int, max_context: int, where: str) -> int:
    """How many tokens the answer may use. A request that asks for more than fits next to its prompt
    gets the room that is left (the answer just stops sooner); only a prompt that leaves no useful
    room is refused, and the message says what to shorten."""
    room = max_context - prompt_tokens
    if room < MIN_ANSWER_TOKENS:
        raise ValueError(f"the conversation is {prompt_tokens} tokens, which leaves no room for an answer "
                         f"within the {max_context}-token limit of {where}; start a new chat or shorten it")
    return max(1, min(wanted, room))


def chat_prompt(tokenizer, messages: list[dict]) -> str:
    """Build the prompt text with thinking mode off (Qwen3 and similar), so no reasoning is generated."""
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


class ThinkFilter:
    """Removes <think>...</think> reasoning from streamed text, even when a tag is split across chunks."""
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buf, self.inside, self.started = "", False, False
        self.trim = False        # drop the blank lines that follow a closing tag, even in a later chunk

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            if self.inside:
                i = self.buf.find(self.CLOSE)
                if i < 0:
                    keep = _partial_tail(self.buf, self.CLOSE)
                    self.buf = self.buf[len(self.buf) - keep:] if keep else ""
                    break
                self.buf, self.inside, self.trim = self.buf[i + len(self.CLOSE):], False, True
                continue
            if self.trim:
                self.buf = self.buf.lstrip("\n")
                if not self.buf:
                    break
                self.trim = False
            if not self.started:
                # Some templates open the think block in the prompt, so the reply starts mid-reasoning
                # and only the closing tag shows up. Hold the start back until that is ruled out.
                stripped = self.buf.lstrip()
                if not stripped:
                    break
                if self.CLOSE.startswith(stripped[:len(self.CLOSE)]) and len(stripped) < len(self.CLOSE):
                    break
                self.started = True
                if stripped.startswith(self.CLOSE):
                    self.buf = stripped[len(self.CLOSE):].lstrip("\n")
                    continue
            i = self.buf.find(self.OPEN)
            j = self.buf.find(self.CLOSE)
            if j >= 0 and (i < 0 or j < i):
                # A stray closing tag: everything before it was reasoning.
                self.buf = self.buf[j + len(self.CLOSE):].lstrip("\n")
                out.clear()
                continue
            if i < 0:
                keep = max(_partial_tail(self.buf, self.OPEN), _partial_tail(self.buf, self.CLOSE))
                out.append(self.buf[:len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:] if keep else ""
                break
            out.append(self.buf[:i])
            self.buf, self.inside = self.buf[i + len(self.OPEN):], True
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self.inside else self.buf
        self.buf = ""
        return rest


def _partial_tail(text: str, tag: str) -> int:
    """Length of the longest end of `text` that could be the start of `tag`."""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if tag.startswith(text[-n:]):
            return n
    return 0


def opens_thinking(prompt: str) -> bool:
    """Some chat templates start the reasoning block in the prompt itself; the reply then begins inside it."""
    return prompt.rstrip().endswith(ThinkFilter.OPEN)


def strip_thinking(chunks: Iterable[str]) -> Iterable[str]:
    f = ThinkFilter()
    for chunk in chunks:
        out = f.feed(chunk)
        if out:
            yield out
    rest = f.flush()
    if rest:
        yield rest


class Generator(Protocol):
    def generate(self, messages: list[dict], params: dict) -> Iterable[str]:
        ...


class TransformersGenerator:
    """Lazy Hugging Face generator. Imports stay out of module load for tests."""

    def __init__(self, config: InferenceConfig):
        self.config = config
        self.lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self.loading = False
        self.load_error = ""

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def preload(self) -> None:
        """Download and load the model now, in the background, so the first chat doesn't wait for it."""
        def run():
            self.loading = True
            try:
                with self.lock:
                    self._load()
                print("[serve-model] model loaded and ready", flush=True)
            except BaseException as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"[:400]
                print(f"[serve-model] loading the model failed: {self.load_error}", flush=True)
            finally:
                self.loading = False
        threading.Thread(target=run, daemon=True, name="preload").start()

    def _load(self):
        if self._model is not None:
            return self._model, self._tokenizer
        import os

        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to PyTorch on this PC")
        tokenizer = AutoTokenizer.from_pretrained(self.config.model)
        kwargs = {"device_map": {"": 0}, "attn_implementation": "sdpa"}
        if self.config.load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model, dtype=torch.float16, use_kernels=False, **kwargs
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model, torch_dtype=torch.float16, **kwargs
            )
        if self.config.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.config.adapter)
        model.eval()
        self._model, self._tokenizer = model, tokenizer
        return model, tokenizer

    def generate(self, messages: list[dict], params: dict) -> Iterable[str]:
        # One generation at a time keeps VRAM use predictable on a home GPU.
        with self.lock:
            yield from self._generate_locked(messages, params)

    def _generate_locked(self, messages: list[dict], params: dict) -> Iterable[str]:
        import torch
        from transformers import TextIteratorStreamer

        model, tokenizer = self._load()
        prompt = chat_prompt(tokenizer, messages)
        inputs = tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        max_new = fit_output_budget(prompt_tokens, int(params["max_tokens"]), self.config.max_context,
                                    "the serving limit")
        device = next(model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        temperature = float(params.get("temperature", 0.7))
        generation = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_new,
            "do_sample": temperature > 0,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation.update(
                temperature=temperature,
                top_p=float(params.get("top_p", 0.9)),
                top_k=int(params.get("top_k", 40)),
            )
        errors: list[BaseException] = []

        def run():
            try:
                with torch.inference_mode():
                    model.generate(**generation)
            except BaseException as exc:  # surfaced to the HTTP caller below
                errors.append(exc)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        opened = ThinkFilter.OPEN if opens_thinking(prompt) else ""   # so strip_thinking hides it
        for text in streamer:
            if text:
                yield opened + text
                opened = ""
        thread.join()
        if errors:
            raise RuntimeError(f"generation failed: {errors[0]}")


def prepare_params(data: dict, config: InferenceConfig) -> tuple[list[dict], dict]:
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    clean = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError("each message needs a system, user, or assistant role")
        if not isinstance(message.get("content"), str):
            raise ValueError("message content must be text")
        clean.append({"role": message["role"], "content": message["content"]})
    if not any(m["role"] == "system" for m in clean):
        clean.insert(0, {"role": "system", "content": system_prompt(config)})
    try:
        max_tokens = int(data.get("max_tokens", 512))
        temperature = float(data.get("temperature", 0.7))
        top_p = float(data.get("top_p", 0.9))
        top_k = int(data.get("top_k", 40))
    except (TypeError, ValueError):
        raise ValueError("generation parameters must be numeric")
    if not 0 <= temperature <= 2 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("generation parameters are out of range")
    return clean, {
        "max_tokens": max(1, min(max_tokens, config.max_tokens)),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }


def _chain(first: list[str], rest: Iterable[str]) -> Iterable[str]:
    yield from first
    yield from rest


class Load:
    """How busy this model server is, and how fast its last answer came (words ≈ streamed pieces)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.tps: float | None = None
        self.tps_words = 0

    def start(self) -> None:
        with self.lock:
            self.active += 1

    def done(self, words: int, seconds: float) -> None:
        with self.lock:
            self.active -= 1
            if words >= 4 and seconds > 0:
                self.tps, self.tps_words = round(words / seconds, 2), words


def _measured(chunks: Iterable[str], load: Load) -> Iterable[str]:
    """Pass the answer through, timing it from the first piece (not from time spent queued)."""
    words, first = 0, None
    try:
        for chunk in chunks:
            if first is None:
                first = time.time()
            words += 1
            yield chunk
    finally:
        load.done(words, time.time() - first if first else 0.0)


def make_handler(config: InferenceConfig, generator: Generator):
    load = Load()

    class Handler(BaseHTTPRequestHandler):
        server_version = "SwarmNetInference/0.1"

        def log_message(self, *args):
            pass

        def _send_json(self, code: int, data: dict):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                return self._send_json(200, {"ok": True, "model": config.served_name, "base_model": config.model,
                                             "loaded": bool(getattr(generator, "loaded", True)),
                                             "loading": bool(getattr(generator, "loading", False)),
                                             "error": getattr(generator, "load_error", ""),
                                             "active": load.active, "tps": load.tps, "tps_words": load.tps_words})
            if path == "/v1/models":
                return self._send_json(
                    200,
                    {"object": "list", "data": [{"id": config.served_name, "object": "model", "owned_by": "swarmnet"}]},
                )
            return self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if urlparse(self.path).path != "/v1/chat/completions":
                return self._send_json(404, {"error": {"message": "not found"}})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    raise ValueError("request too large")
                data = json.loads(self.rfile.read(length) or b"{}")
                # The mesh asks "only if you're free" first, so a busy PC's chat goes to an idle one.
                if data.pop("swarmnet_if_free", False) and load.active > 0:
                    return self._send_json(503, {"error": {"message": "busy answering another chat",
                                                           "type": "busy"}})
                messages, params = prepare_params(data, config)
                completion_id = "chatcmpl-" + uuid.uuid4().hex
                created = int(time.time())
                if data.get("stream"):
                    load.start()
                    chunks = iter(_measured(strip_thinking(generator.generate(messages, params)), load))
                    # Pull the first piece before answering, so a bad request (too long, model
                    # failed to load) still gets a proper error status instead of a broken stream.
                    try:
                        first = [next(chunks)]
                    except StopIteration:
                        first = []
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        for text in _chain(first, chunks):
                            chunk = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": config.served_name,
                                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    except Exception as exc:
                        # Headers are already sent: report the failure inside the stream.
                        err = {"error": {"message": str(exc), "type": "inference_error"}}
                        self.wfile.write(f"data: {json.dumps(err)}\n\ndata: [DONE]\n\n".encode())
                        return
                    final = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": config.served_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
                    return
                load.start()
                text = "".join(_measured(strip_thinking(generator.generate(messages, params)), load)).strip()
                return self._send_json(
                    200,
                    {
                        "id": completion_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": config.served_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
            except (ValueError, json.JSONDecodeError) as exc:
                return self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:
                return self._send_json(500, {"error": {"message": str(exc), "type": "inference_error"}})

    return Handler


def serve(host: str, port: int, config: InferenceConfig, allow_wan_bind: bool = False) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"} and not allow_wan_bind:
        raise ValueError("inference server is localhost-only; publish the portal, not this port")
    generator = TransformersGenerator(config)
    server = ThreadingHTTPServer((host, port), make_handler(config, generator))
    print(f"[serve-model] {config.model} adapter={config.adapter or 'none'}")
    print(f"[serve-model] OpenAI-compatible API on http://{host}:{port}/v1")
    if config.preload:
        print("[serve-model] downloading and loading the model now")
        generator.preload()
    else:
        print("[serve-model] model loads on the first request")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
