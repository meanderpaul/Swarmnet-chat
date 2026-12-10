"""Serve the finished model to SwarmNet Chat, started from the dashboard instead of a terminal.

When the dashboard says to serve, every PC with an NVIDIA GPU that fits the model runs two
programs and keeps them running until the dashboard says stop:

  * the model server: ``swarmnet.py serve-model`` (localhost:11435, OpenAI-compatible), and
  * the mesh as model provider: ``swarmnet-mesh run --model-upstream http://127.0.0.1:11435/v1``,
    which lets swarm members reach the model over libp2p.

The model is downloaded and loaded when serving starts, one PC at a time so the PCs don't split
your internet connection, and a PC joins the swarm as a provider only once its model is ready.
Training and the PC's owner come first: serving pauses while a training stage runs here, while a
game uses the GPU, on battery, and when you pause the PC.

The dashboard can also ask this PC to create a swarm, join one with an invite code, or show the
invite code. Those run the mesh program's own ``init`` / ``join`` commands; nothing here runs
anything sent over the network.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN = sys.platform == "win32"
SERVE_PORT = 11435
MESH_API = "http://127.0.0.1:8472"
RETRY_S = 30


def mesh_bin() -> Path:
    return ROOT / "bin" / ("swarmnet-mesh.exe" if WIN else "swarmnet-mesh")


def _hidden() -> dict:
    if WIN:
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def _stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if WIN:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _tail(path: Path, n: int = 400) -> str:
    try:
        text = path.read_text(errors="replace")[-n:]
    except OSError:
        return ""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][:200] if lines else ""


class Serving:
    def __init__(self, home: Path, log_dir: Path, name: str, log=print):
        self.home = home                 # SWARMNET_HOME (~/.swarmnet): the mesh keeps its swarm here
        self.log_dir = log_dir
        self.name = name
        self.log = log
        self.model_proc: subprocess.Popen | None = None
        self.mesh_proc: subprocess.Popen | None = None
        self.running_spec: tuple | None = None
        self.retry_at = 0.0
        self.last_error = ""
        self.status: dict = {"state": "off"}
        self.result: dict | None = None
        self.done: set[str] = set()
        # A plain mesh program (no model) that carries this PC's heartbeat to the dashboard over the
        # internet, or hosts the dashboard's side of that. Only one mesh program runs per PC: while the
        # model provider's mesh runs it serves the same local API, so this one steps aside.
        self.link_proc: subprocess.Popen | None = None
        self.link_up = ""                 # dashboard address this link was started with
        self.link_retry = 0.0
        self.mesh_up = ""                 # same, for the model provider's mesh

    # ---------- what the dashboard sees ----------
    def mesh_info(self) -> dict:
        sw = self.home / "mesh" / "swarm.json"
        info = {"built": mesh_bin().exists(), "joined": sw.exists()}
        if sw.exists():
            try:
                info["swarm"] = json.loads(sw.read_text()).get("name", "")
            except (OSError, ValueError):
                pass
        return info

    def coordinator_upstream(self) -> str:
        """Set by the dashboard process on this PC when it hosts the swarm's internet door (see coordinator.py)."""
        try:
            return str(json.loads((self.home / "mesh" / "coordinator.json").read_text()).get("upstream", ""))
        except (OSError, ValueError):
            return ""

    def _mesh_cmd(self, model: bool) -> list[str]:
        cmd = [str(mesh_bin()), "run", "--name", self.name]
        if model:
            cmd += ["--model-upstream", f"http://127.0.0.1:{SERVE_PORT}/v1", "--model-name", "swarmnet"]
        up = self.coordinator_upstream()
        if up:
            cmd += ["--coordinator-upstream", up]
        return cmd

    def _start_provider_mesh(self) -> subprocess.Popen:
        self._stop_link()                                   # one mesh program per PC
        self.mesh_up = self.coordinator_upstream()
        return self._start("mesh", self._mesh_cmd(True))

    def _stop_link(self) -> None:
        _stop(self.link_proc)
        self.link_proc = None

    def stop_link(self) -> None:
        self._stop_link()

    def tick_link(self, want: bool) -> None:
        """Keep a plain mesh program running while this PC needs the internet link (``want``), or hosts
        the dashboard's side of it. Does nothing where the app runs its own mesh (SwarmNet Chat)."""
        if os.environ.get("SWARMNET_MESH_EXTERNAL") == "1":
            return
        up = self.coordinator_upstream()
        if self.mesh_proc is not None:
            if self.mesh_proc.poll() is None and up != self.mesh_up:
                self.log("the dashboard's internet door changed: restarting the mesh")
                _stop(self.mesh_proc)
                self.mesh_proc = None                       # the next serving tick starts it with the new flags
            return
        info = self.mesh_info()
        if not (want or up) or not (info["built"] and info["joined"]):
            self._stop_link()
            return
        now = time.time()
        if self.link_proc is not None and self.link_proc.poll() is not None:
            self.log(f"the mesh stopped (code {self.link_proc.returncode}): "
                     f"{_tail(self.log_dir / 'mesh.log') or 'see mesh.log'}")
            self.link_proc, self.link_retry = None, now + RETRY_S
        if self.link_proc is not None and up != self.link_up:
            self.log("the dashboard's internet door changed: restarting the mesh")
            self._stop_link()
        if self.link_proc is None and now >= self.link_retry:
            self.link_up = up
            self.link_proc = self._start("mesh", self._mesh_cmd(False))
            self.log("mesh started" + (" (hosting the internet door of this dashboard)" if up else
                                       " (the way to the dashboard over the internet)"))

    def invite_code(self) -> str:
        """The swarm's invite code, encoded exactly as `swarmnet-mesh invite` does."""
        cfg = json.loads((self.home / "mesh" / "swarm.json").read_text())
        raw = json.dumps(cfg, separators=(",", ":")).encode()
        return "swarmnet:" + base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    # ---------- keep the programs in the wanted state ----------
    def tick(self, want: dict | None, training: bool, blocked: str = "") -> None:
        """want: what the dashboard asks of this PC (None = don't serve). `want["wait"]` means it's
        another PC's turn to download. `blocked`: the owner's reason to keep the GPU free right now."""
        hold = ("" if not want else
                "A training stage is running on this PC. Serving starts again when it ends." if training else
                f"Paused while this PC is busy: {blocked}." if blocked else
                want.get("wait", ""))
        if not want or hold:
            if self.model_proc or self.mesh_proc:
                self.log("stopped serving the model" + (f" ({hold})" if hold else ""))
            self.stop_all()
            # busy: this PC can't serve right now, so the swarm should plan without it
            self.status = ({"state": "waiting", "detail": hold, "busy": bool(training or blocked)}
                           if want else {"state": "off"})
            return
        self._write_instructions(want.get("system_prompt") or "")
        if want.get("mode") == "split":
            return self._tick_split(want)
        spec = (want.get("model", ""), want.get("adapter", ""))
        if spec != self.running_spec:
            self.stop_all()
            self.running_spec, self.retry_at, self.last_error = spec, 0.0, ""
        model, adapter = spec
        now = time.time()

        # 1. the model server: downloads and loads the model as soon as it starts
        if self.model_proc is not None and self.model_proc.poll() is not None:
            self.last_error = (f"The model server stopped (code {self.model_proc.returncode}): "
                               f"{_tail(self.log_dir / 'serve.log') or 'see serve.log'}")
            self.log(self.last_error)
            self.model_proc, self.retry_at = None, now + RETRY_S
        if self.model_proc is None and now >= self.retry_at:
            self.model_proc = self._start("serve", self._model_cmd(model, adapter))
            self.log(f"serving {model}" + (f" with adapter {adapter}" if adapter else "") + ": loading it now")
        if self.model_proc is None:
            wait = max(1, int(self.retry_at - now))
            self.status = {"state": "error", "detail": f"{self.last_error.rstrip('.')}. Trying again in {wait} s."}
            return
        health = self._get(f"http://127.0.0.1:{SERVE_PORT}/health")
        if health and health.get("error"):
            self.last_error = f"Loading the model failed: {health['error']}"
            self.log(self.last_error)
            _stop(self.model_proc)
            self.model_proc, self.retry_at = None, now + RETRY_S * 4
            self.status = {"state": "error", "detail": self.last_error}
            return

        # 2. the mesh joins the swarm as a model provider only once the model is loaded,
        #    so chats never go to a PC that is still downloading
        info = self.mesh_info()
        mesh_problem = ("The mesh program isn't built on this PC. Run setup again." if not info["built"] else
                        "This PC isn't in a swarm yet. Add it to your swarm in the panel." if not info["joined"]
                        else "")
        if not (health and health.get("loaded")):
            got = self._downloaded_gb(model)
            self.status = {"state": "loading",
                           "detail": f"Downloading and loading {model}"
                                     + (f": {got:.1f} GB downloaded so far" if got >= 0.05 else "")
                                     + ". Only one PC downloads at a time."
                                     + (f" Then: {mesh_problem}" if mesh_problem else "")}
            return
        if mesh_problem:
            self.status = {"state": "error", "detail": f"The model is loaded, but: {mesh_problem}"}
            return
        if self.mesh_proc is not None and self.mesh_proc.poll() is not None:
            self.last_error = (f"The mesh stopped (code {self.mesh_proc.returncode}): "
                               f"{_tail(self.log_dir / 'mesh.log') or 'see mesh.log'}")
            self.log(self.last_error)
            self.mesh_proc = None
        if self.mesh_proc is None:
            self.mesh_proc = self._start_provider_mesh()
        mesh = self._mesh_status()
        if mesh is None:
            self.status = {"state": "loading", "detail": "Model loaded. Connecting to the swarm…"}
            return
        members = int(mesh.get("member_count") or 0)
        self.status = {"state": "ready",
                       "detail": f"Serving {model}{' + adapter' if adapter else ''}. "
                                 f"{members} other PC(s) in the swarm right now.",
                       "members": members, "reachability": mesh.get("reachability", ""),
                       **self._speed(health)}

    # ---------- split: this PC holds a slice of a model too big for any one GPU ----------
    def _tick_split(self, want: dict) -> None:
        st = want["stage"]
        spec = ("split", want["key"], st["rank"], tuple(want["addrs"]))
        if spec != self.running_spec:
            self.stop_all()
            self.running_spec, self.retry_at, self.last_error = spec, 0.0, ""
        now = time.time()
        first = st["rank"] == 0
        status_file = self.log_dir / "serve-split-status.json"
        where = f"layers {st['layer_start']}–{st['layer_end'] - 1} (part {st['rank'] + 1} of {want['world']})"

        if self.model_proc is not None and self.model_proc.poll() is not None:
            code = self.model_proc.returncode
            self.last_error = (f"This PC's part of the split model stopped: "
                               f"{_tail(self.log_dir / 'serve.log') or f'code {code}'}")
            self.log(self.last_error)
            self.model_proc, self.retry_at = None, now + (10 if code == 2 else RETRY_S)
            _stop(self.mesh_proc)
            self.mesh_proc = None
        if self.model_proc is None and now >= self.retry_at:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            spec_file = self.log_dir / "serve-split.json"
            spec_file.write_text(json.dumps({
                "model": want["model"], "rank": st["rank"], "world": want["world"], "addrs": want["addrs"],
                "port": want["port"], "key": want["key"], "layer_start": st["layer_start"],
                "layer_end": st["layer_end"], "first": st["first"], "last": st["last"],
                "work_dir": str(self.log_dir / "work"), "api_port": SERVE_PORT, "max_context": 4096,
                "system_prompt_file": str(self.prompt_file)}))
            try:
                status_file.unlink()
            except OSError:
                pass
            self.model_proc = self._start("serve", self._split_cmd(spec_file, status_file))
            self.log(f"holding {where} of {want['model']}")
        if self.model_proc is None:
            wait = max(1, int(self.retry_at - now))
            self.status = {"state": "error", "detail": f"{self.last_error.rstrip('.')}. Trying again in {wait} s."}
            return
        try:
            ph = json.loads(status_file.read_text())
        except (OSError, ValueError):
            ph = {"phase": "loading", "detail": "starting"}
        if ph.get("phase") == "error":
            self.status = {"state": "error", "detail": ph.get("detail", "")}
            return
        if ph.get("phase") != "ready":
            self.status = {"state": "loading", "detail": f"{where}: {ph.get('detail') or ph.get('phase')}"}
            return
        if not first:
            self.status = {"state": "ready", "detail": f"Holding {where} of {want['model']}."}
            return
        # The first PC of the chain connects the split model to the swarm.
        info = self.mesh_info()
        if not info["built"] or not info["joined"]:
            self.status = {"state": "error", "detail": "The split model is ready, but this PC " + (
                "has no mesh program (run setup again)." if not info["built"] else "isn't in your swarm yet.")}
            return
        if self.mesh_proc is not None and self.mesh_proc.poll() is not None:
            self.mesh_proc = None
        if self.mesh_proc is None:
            self.mesh_proc = self._start_provider_mesh()
        mesh = self._mesh_status()
        if mesh is None:
            self.status = {"state": "loading", "detail": "Split model ready. Connecting to the swarm…"}
            return
        members = int(mesh.get("member_count") or 0)
        self.status = {"state": "ready", "members": members, "reachability": mesh.get("reachability", ""),
                       "detail": f"Holding {where} and answering chats for the split model. "
                                 f"{members} other PC(s) in the swarm right now."}

    @staticmethod
    def _speed(health: dict | None) -> dict:
        """How fast this PC's last answer came, so the swarm can tell when it can't keep up."""
        if not health or health.get("tps") is None:
            return {}
        return {"tps": health["tps"], "tps_words": health.get("tps_words", 0), "active": health.get("active", 0)}

    @property
    def prompt_file(self) -> Path:
        return self.log_dir / "system-prompt.txt"

    def _write_instructions(self, text: str) -> None:
        """The model server re-reads this file on each chat, so a change applies without a restart.
        Empty means the built-in default."""
        text = text.strip()
        try:
            if (self.prompt_file.read_text(encoding="utf-8") if self.prompt_file.exists() else "") == text:
                return
            self.log_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.prompt_file.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.prompt_file)
        except OSError as e:
            self.log(f"couldn't save the model's instructions: {e}")

    def _split_cmd(self, spec_file: Path, status_file: Path) -> list[str]:
        return [sys.executable, "-u", "-m", "swarmnet_core.inference_pipeline",
                "--spec", str(spec_file), "--status", str(status_file)]

    def _model_cmd(self, model: str, adapter: str) -> list[str]:
        cmd = [sys.executable, "-u", str(ROOT / "swarmnet.py"), "serve-model", "--model", model,
               "--served-name", "swarmnet", "--port", str(SERVE_PORT), "--preload",
               "--system-prompt-file", str(self.prompt_file)]
        return cmd + (["--adapter", adapter] if adapter else [])

    def _downloaded_gb(self, model: str) -> float:
        """How much of the model is in the Hugging Face cache so far (checked at most every 5 s)."""
        now = time.time()
        if now - getattr(self, "_dl_at", 0) < 5:
            return getattr(self, "_dl_gb", 0.0)
        hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or
                                                            Path.home() / ".cache" / "huggingface") / "hub")
        d = hub / ("models--" + model.replace("/", "--"))
        total = 0
        try:
            for f in d.rglob("*"):
                if f.is_file() and not f.is_symlink():
                    total += f.stat().st_size
        except OSError:
            pass
        self._dl_at, self._dl_gb = now, total / 2**30
        return self._dl_gb

    def _start(self, name: str, cmd: list[str]) -> subprocess.Popen:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / f"{name}.log", "ab")
        log.write(f"\n==== {time.ctime()} starting {name} ====\n".encode())
        log.flush()
        return subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, **_hidden())

    def _get(self, url: str, headers: dict | None = None) -> dict | None:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=1) as r:
                return json.loads(r.read(65536) or b"{}")
        except Exception:
            return None

    def _mesh_status(self) -> dict | None:
        try:
            token = (self.home / "mesh" / "api_token").read_text().strip()
        except OSError:
            return None
        return self._get(MESH_API + "/status", {"X-SwarmNet-Token": token})

    def pids(self) -> set[int]:
        return {p.pid for p in (self.model_proc, self.mesh_proc) if p is not None and p.poll() is None}

    def stop_all(self) -> None:
        _stop(self.model_proc)
        _stop(self.mesh_proc)
        self.model_proc = self.mesh_proc = None
        self.running_spec = None

    # ---------- one-off swarm actions from the dashboard ----------
    def do_action(self, act: dict | None) -> None:
        if not act or act.get("id") in self.done:
            return
        self.done.add(act["id"])
        res = {"id": act["id"], "ok": False, "message": ""}
        exe = mesh_bin()
        try:
            if not exe.exists():
                res["message"] = "The mesh program isn't built on this PC. Run setup again."
            elif act["action"] == "invite":
                res.update(ok=True, message="Invite code ready on the dashboard.", invite=self.invite_code())
            else:
                cmd = ([str(exe), "init", "--name", act.get("name") or "my-swarm"] if act["action"] == "create"
                       else [str(exe), "join", act.get("invite", "")])
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=60,
                                   **({"creationflags": subprocess.CREATE_NO_WINDOW} if WIN else {}))
                out = (r.stderr or r.stdout or "").strip().splitlines()
                if r.returncode == 0:
                    sw = self.mesh_info().get("swarm", "")
                    res.update(ok=True, message=(f"Created swarm '{sw}'." if act["action"] == "create"
                                                 else f"Joined swarm '{sw}'."))
                    if act["action"] == "create":
                        res["invite"] = self.invite_code()
                    _stop(self.mesh_proc)        # restart the mesh on the new swarm
                    self.mesh_proc = None
                    self._stop_link()
                else:
                    msg = out[0] if out else f"failed (code {r.returncode})"
                    res["message"] = msg.removeprefix("error: ")
        except FileNotFoundError:
            res["message"] = "This PC isn't in a swarm yet."
        except Exception as e:
            res["message"] = f"{type(e).__name__}: {e}"
        self.log(f"swarm {act['action']}: {res['message']}")
        self.result = res
