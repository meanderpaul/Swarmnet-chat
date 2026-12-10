"""Local SwarmNet model interface.

Access is built into the SwarmNet client. This page binds only to localhost
and talks to the local libp2p mesh process, which proves swarm membership
cryptographically and routes requests to an authorized model provider. The
interface never displays provider names, peer IDs, addresses, hardware, or
locations. There is no user-entered token and no public web endpoint.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

MAX_BODY = 256 << 10
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def is_local_request(host_header: str | None, origin: str | None, client_ip: str | None = None,
                     server_ip: str | None = None) -> bool:
    """True only for a request made from this PC's own browser. Websites the user visits can otherwise reach
    a local server through the browser (or by pointing a DNS name at 127.0.0.1).

    The page may be open at localhost or at this PC's own network address (the tray opens it at the
    address setup saved, often a Tailscale or LAN IP). ``server_ip`` is the address the connection came
    in on: a connection from this PC to its own address has that same address as its source, while another
    PC's has its own, so the two are told apart. A Host name that isn't a loopback name or that address
    (a DNS-rebinding page) and a cross-site Origin are refused either way."""
    strip = lambda ip: (ip or "").removeprefix("::ffff:")
    ours = {strip(server_ip)} - {""}
    host = (host_header or "").rsplit(":", 1)[0].strip("[]").lower()
    if host not in LOOPBACK and host not in ours:
        return False
    if origin and urlparse(origin).hostname not in LOOPBACK | {host}:
        return False
    if client_ip is not None and strip(client_ip) not in LOOPBACK | ours:
        return False
    return True


@dataclass
class PortalConfig:
    mesh_api: str = "http://127.0.0.1:8472"
    model: str = "swarmnet"
    max_tokens: int = 4096
    requests_per_minute: int = 60
    mesh_timeout: float = 300.0
    local_api_token_file: str | Path | None = None
    page_html: str | None = None      # a different chat page (SwarmNet Chat ships its own)
    # Small local-only extras the hosting app adds (SwarmNet Chat: "is an update ready", "restart now").
    # path -> function; GET ones return a dict, POST ones take the JSON body and return a dict.
    app_get: dict | None = None
    app_post: dict | None = None

    def __post_init__(self) -> None:
        self.mesh_api = self.mesh_api.rstrip("/")
        parsed = urlparse(self.mesh_api)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("mesh API must be a localhost http URL")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be positive")


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = max(1, per_minute)
        self.lock = threading.Lock()
        self.hits: dict[str, list[float]] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        cutoff = now - 60
        with self.lock:
            recent = [t for t in self.hits.get(key, []) if t > cutoff]
            if len(recent) >= self.per_minute:
                self.hits[key] = recent
                return False
            recent.append(now)
            self.hits[key] = recent
            return True


class Portal:
    def __init__(self, config: PortalConfig):
        self.config = config
        self.limiter = RateLimiter(config.requests_per_minute)

    def _local_token(self) -> str:
        """Read the mesh process token automatically. The user never sees it."""
        path = (Path(self.config.local_api_token_file) if self.config.local_api_token_file
                else Path.home() / ".swarmnet" / "mesh" / "api_token")
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def mesh_request(self, method: str, path: str, body: bytes | None = None):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        token = self._local_token()
        if token:
            headers["X-SwarmNet-Token"] = token
        req = urllib.request.Request(self.config.mesh_api + path, data=body, method=method, headers=headers)
        return urllib.request.urlopen(req, timeout=self.config.mesh_timeout)

    def prepare_chat(self, data: dict) -> dict:
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
                raise ValueError("each message needs a valid role")
            if not isinstance(message.get("content"), (str, list)):
                raise ValueError("each message needs text or structured content")
        prepared = {"model": self.config.model, "messages": messages, "stream": bool(data.get("stream"))}
        for key in ("temperature", "top_p", "top_k"):
            if key in data:
                prepared[key] = data[key]
        requested = data.get("max_tokens", min(1024, self.config.max_tokens))
        try:
            requested = int(requested)
        except (TypeError, ValueError):
            raise ValueError("max_tokens must be an integer")
        prepared["max_tokens"] = max(1, min(requested, self.config.max_tokens))
        return prepared


PORTAL_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SwarmNet</title>
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif}body{margin:0;background:#0d1117;color:#e6edf3}
main{max-width:860px;margin:auto;padding:24px}header{display:flex;justify-content:space-between;align-items:center}
#log{display:flex;flex-direction:column;gap:12px;margin:20px 0}.msg{white-space:pre-wrap;padding:12px 14px;border-radius:12px;background:#161b22}
.user{align-self:flex-end;background:#1f6feb}.assistant{align-self:flex-start}textarea{width:100%;min-height:96px;box-sizing:border-box;
background:#161b22;color:#e6edf3;border:1px solid #30363d;border-radius:10px;padding:12px}button{background:#238636;color:white;
border:0;border-radius:8px;padding:10px 16px;cursor:pointer}input{background:#161b22;color:#e6edf3;border:1px solid #30363d;
border-radius:8px;padding:10px}.row{display:flex;gap:10px;margin-top:10px}.muted{color:#8b949e}
</style></head><body><main>
<header><h1>SwarmNet</h1><div id="status" class="muted">Connecting through libp2p...</div></header>
<section id="chat"><div id="log"></div>
<textarea id="prompt" placeholder="Message the model"></textarea><div class="row"><button id="send">Send</button></div></section>
</main><script>
const $=id=>document.getElementById(id), messages=[];
async function api(path,options={}){const r=await fetch(path,{headers:{'Content-Type':'application/json'},...options});
 if(!r.ok)throw new Error((await r.text()).slice(0,300)); return r}
async function refreshStatus(){try{const s=await(await api('/api/status')).json();
 $('status').textContent=s.model_available?'Model available through SwarmNet':'Waiting for a model provider'}
 catch(e){$('status').textContent='SwarmNet client unavailable'}}
function add(role,text){const d=document.createElement('div');d.className='msg '+role;d.textContent=text;$('log').append(d);return d}
$('send').onclick=async()=>{const text=$('prompt').value.trim();if(!text)return;$('prompt').value='';messages.push({role:'user',content:text});
 add('user',text);const out=add('assistant','Thinking...');$('send').disabled=true;
 try{const r=await api('/v1/chat/completions',{method:'POST',body:JSON.stringify({messages,stream:true})});
 const reader=r.body.getReader(),decoder=new TextDecoder();let buffer='',answer='';
 while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});
  const lines=buffer.split('\\n');buffer=lines.pop();
  for(const line of lines){if(!line.startsWith('data:'))continue;const data=line.slice(5).trim();if(data==='[DONE]')continue;
   try{const j=JSON.parse(data);if(j.error){answer+=(answer?'\\n\\n':'')+'[Error: '+j.error.message+']';out.textContent=answer;continue}answer+=j.choices?.[0]?.delta?.content||j.choices?.[0]?.message?.content||'';out.textContent=answer}catch(e){}}}
 if(answer)messages.push({role:'assistant',content:answer});else out.textContent='No response from the model.'}
 catch(e){out.textContent='Error: '+e.message}finally{$('send').disabled=false;refreshStatus()}};
refreshStatus();setInterval(refreshStatus,15000);
</script></body></html>"""


def make_handler(portal: Portal):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SwarmNetPortal/0.2"

        def log_message(self, *args):
            pass

        def _headers(self, code: int, content_type: str, length: int | None = None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'",
            )
            self.end_headers()

        def _send_json(self, code: int, data: dict):
            body = json.dumps(data).encode()
            self._headers(code, "application/json", len(body))
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ValueError("request too large")
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw or b"{}")

        def _local_only(self) -> bool:
            """Refuse requests a website could make through the browser.

            The page is on 127.0.0.1, but any site the user visits can try to call it (or
            point a DNS name at 127.0.0.1). Only this PC's own page may use it: the Host must
            be a loopback name, a cross-site Origin is refused, and chat requests must be JSON
            (which makes browsers ask first, and this server never says yes to other sites).
            """
            if not is_local_request(self.headers.get("Host"), self.headers.get("Origin")):
                self._send_json(403, {"error": {"message": "local use only", "type": "forbidden"}})
                return False
            return True

        def _rate_ok(self) -> bool:
            if portal.limiter.allow(self.client_address[0]):
                return True
            self._send_json(429, {"error": {"message": "rate limit exceeded", "type": "rate_limit_error"}})
            return False

        def do_GET(self):
            if not self._local_only():
                return
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                body = (portal.config.page_html or PORTAL_HTML).encode()
                self._headers(200, "text/html; charset=utf-8", len(body))
                self.wfile.write(body)
                return
            if path == "/health":
                return self._send_json(200, {"ok": True, "service": "swarmnet-client"})
            if not self._rate_ok():
                return
            if path == "/api/status":
                available = False
                try:
                    with portal.mesh_request("GET", "/model/status") as response:
                        data = json.loads(response.read(MAX_BODY) or b"{}")
                        available = bool(data.get("available"))
                except Exception:
                    available = False
                return self._send_json(200, {"ok": True, "model": portal.config.model,
                                             "model_available": available, "access": "libp2p"})
            fn = (portal.config.app_get or {}).get(path)
            if fn is not None:
                query = parse_qs(urlparse(self.path).query)
                try:
                    return self._send_json(200, fn(query.get("query", [""])[0]))
                except TypeError:
                    return self._send_json(200, fn())
            if path == "/v1/models":
                return self._send_json(200, {"object": "list", "data": [{"id": portal.config.model, "object": "model", "owned_by": "swarmnet"}]})
            return self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                fn = (portal.config.app_post or {}).get(path)
                if fn is not None:
                    if not self._local_only():
                        return
                    if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                        return self._send_json(415, {"error": {"message": "send JSON", "type": "invalid_request_error"}})
                    if not self._rate_ok():
                        return
                    return self._send_json(200, fn(self._body()))
                if path != "/v1/chat/completions":
                    return self._send_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
                if not self._local_only():
                    return
                if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
                    return self._send_json(415, {"error": {"message": "send JSON", "type": "invalid_request_error"}})
                if not self._rate_ok():
                    return
                prepared = portal.prepare_chat(self._body())
                payload = json.dumps(prepared).encode()
                try:
                    response = portal.mesh_request("POST", "/model/chat", payload)
                except urllib.error.HTTPError as exc:
                    body = exc.read(MAX_BODY)
                    self._headers(exc.code, exc.headers.get("Content-Type", "application/json"), len(body))
                    self.wfile.write(body)
                    return
                except Exception:
                    return self._send_json(502, {"error": {"message": "SwarmNet model is unavailable", "type": "upstream_error"}})
                with response:
                    content_type = response.headers.get("Content-Type", "application/json")
                    self._headers(response.status, content_type)
                    while True:
                        chunk = response.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})

    return Handler


def serve(host: str, port: int, config: PortalConfig) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("the SwarmNet interface is localhost-only; remote access travels through libp2p")
    server = ThreadingHTTPServer((host, port), make_handler(Portal(config)))
    print(f"[portal] model {config.model!r} through the local libp2p client")
    print(f"[portal] listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
