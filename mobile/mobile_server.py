#!/usr/bin/env python3
"""Owner-run phone bridge for SwarmNet Chat.

The coordinator chat API is local-only on purpose: chat spends the swarm's
GPUs, so the coordinator answers chat and chat status only on its own PC.
This small server is started by the owner on that same coordinator PC. It
serves the mobile page to a paired phone and makes the coordinator calls
itself over loopback. The phone never talks to the coordinator directly,
runs no node agent, and contributes no GPU, CPU, or RAM.

Only Python's standard library is used.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DEFAULT_COORDINATOR = "http://127.0.0.1:8470"
DEFAULT_CONFIG = Path.home() / ".swarmnet" / "mobile-chat.json"
COOKIE_NAME = "swarmnet_mobile"
COOKIE_DAYS = 180
MAX_BODY = 256 << 10
MAX_MESSAGES = 200
PIN_FAILURE_LIMIT = 5
PIN_WINDOW_SECONDS = 300

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json; charset=utf-8"),
    "/service-worker.js": ("service-worker.js", "application/javascript; charset=utf-8"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
}


@dataclass
class MobileConfig:
    pin: str
    cookie_secret: str
    config_path: Path
    coordinator_url: str = DEFAULT_COORDINATOR


def _new_pin() -> str:
    return f"{secrets.randbelow(900000) + 100000:06d}"


def _write_config(path: Path, pin: str, cookie_secret: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"pin": pin, "cookie_secret": cookie_secret, "created_at": int(time.time())}, indent=2) + "\n",
        encoding="utf-8",
    )
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        path.chmod(0o600)
    except OSError:
        pass


def load_or_create_config(
    path: Path = DEFAULT_CONFIG,
    coordinator_url: str = DEFAULT_COORDINATOR,
    reset_pin: bool = False,
) -> MobileConfig:
    """Load the saved pairing PIN, or create one on first run.

    Resetting the PIN also rotates the cookie secret, so phones paired with
    the old PIN must pair again.
    """
    coordinator_url = validate_coordinator_url(coordinator_url)
    if path.exists() and not reset_pin:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            pin = str(data["pin"])
            secret = str(data["cookie_secret"])
            if len(pin) == 6 and pin.isdigit() and len(secret) >= 32:
                return MobileConfig(pin, secret, path, coordinator_url)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    pin = _new_pin()
    secret = secrets.token_urlsafe(48)
    _write_config(path, pin, secret)
    return MobileConfig(pin, secret, path, coordinator_url)


def validate_coordinator_url(url: str) -> str:
    url = str(url or "").rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("the coordinator must be a loopback http URL on this PC")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("the coordinator URL must not contain credentials, a query, or a fragment")
    if parsed.path not in {"", "/"}:
        raise ValueError("the coordinator URL must not contain a path")
    return url


def make_cookie_token(config: MobileConfig, now: int | None = None) -> str:
    expiry = int(now if now is not None else time.time()) + COOKIE_DAYS * 24 * 60 * 60
    nonce = secrets.token_urlsafe(18)
    payload = f"v1.{expiry}.{nonce}"
    sig = hmac.new(config.cookie_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def valid_cookie_token(config: MobileConfig, token: str, now: int | None = None) -> bool:
    try:
        version, expiry_text, nonce, sig = token.split(".", 3)
        expiry = int(expiry_text)
    except (ValueError, AttributeError):
        return False
    if version != "v1" or not nonce or expiry <= int(now if now is not None else time.time()):
        return False
    payload = f"v1.{expiry}.{nonce}"
    expected = hmac.new(config.cookie_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


class PinLimiter:
    """Small in-memory brake on PIN guessing, keyed by phone address."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.failures: dict[str, list[float]] = {}

    def blocked(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self.lock:
            recent = [t for t in self.failures.get(key, []) if t > now - PIN_WINDOW_SECONDS]
            self.failures[key] = recent
            return len(recent) >= PIN_FAILURE_LIMIT

    def fail(self, key: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            recent = [t for t in self.failures.get(key, []) if t > now - PIN_WINDOW_SECONDS]
            recent.append(now)
            self.failures[key] = recent

    def clear(self, key: str) -> None:
        with self.lock:
            self.failures.pop(key, None)


def clean_chat_request(data: object) -> dict:
    """Validate the phone payload and forward only the coordinator contract.

    Coordinator POST /api/chat accepts the Portal prepare_chat shape:
    {"messages": [{"role": "user", "content": "..."}], "stream": true},
    with optional temperature, top_p, top_k, and max_tokens. Mobile always
    streams and sends text messages only.
    """
    if not isinstance(data, dict):
        raise ValueError("The chat request was not understood.")
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ValueError("This chat cannot be sent as it is. Start a new chat and try again.")
    clean_messages = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("This chat cannot be sent as it is. Start a new chat and try again.")
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("This chat cannot be sent as it is. Start a new chat and try again.")
        clean_messages.append({"role": role, "content": content})
    out: dict = {"messages": clean_messages, "stream": True}
    for key in ("temperature", "top_p", "top_k"):
        if key in data and isinstance(data[key], (int, float)) and not isinstance(data[key], bool):
            out[key] = data[key]
    if "max_tokens" in data:
        try:
            out["max_tokens"] = max(1, min(int(data["max_tokens"]), 4096))
        except (TypeError, ValueError):
            raise ValueError("The chat request was not understood.") from None
    return out


class MobileServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], config: MobileConfig):
        self.config = config
        self.pin_limiter = PinLimiter()
        super().__init__(address, MobileHandler)


class MobileHandler(BaseHTTPRequestHandler):
    server: MobileServer
    server_version = "SwarmNetMobile/0.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    # ---------- response helpers ----------
    def _headers(self, code: int, content_type: str, length: int | None = None, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; worker-src 'self'; manifest-src 'self'; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )

    def _send(self, code: int, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self._headers(code, content_type, len(body), cache)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: dict, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode()
        self._headers(code, "application/json; charset=utf-8", len(body))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, code: int, message: str) -> None:
        # Some errors are decided before a request body is read. Closing the
        # connection keeps unread bytes from being parsed as the next request.
        self.close_connection = True
        self._json(code, {"error": message}, {"Connection": "close"})

    # ---------- pairing gate ----------
    def _paired(self) -> bool:
        raw = self.headers.get("Cookie", "")
        cookie = SimpleCookie()
        try:
            cookie.load(raw)
        except Exception:
            return False
        morsel = cookie.get(COOKIE_NAME)
        return bool(morsel and valid_cookie_token(self.server.config, morsel.value))

    def _require_paired(self) -> bool:
        if self._paired():
            return True
        self._error(HTTPStatus.UNAUTHORIZED, "Pair this phone first with the PIN shown on the coordinator PC.")
        return False

    def _same_site_post(self) -> bool:
        # The page sends a custom header. A cross-site browser request would
        # need a CORS preflight, and this server never grants one. When an
        # Origin is present it must also be this exact bridge address.
        if self.headers.get("X-SwarmNet-Mobile") != "1":
            self._error(HTTPStatus.FORBIDDEN, "Open SwarmNet Chat from this bridge and try again.")
            return False
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
            self._error(HTTPStatus.FORBIDDEN, "Open SwarmNet Chat from this bridge and try again.")
            return False
        return True

    def _read_json(self) -> dict | None:
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "The request was not understood.")
            return None
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        "This chat is too long to send. Start a new chat and try again.")
            return None
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, UnicodeDecodeError):
            self._error(HTTPStatus.BAD_REQUEST, "The request was not understood.")
            return None
        if not isinstance(data, dict):
            self._error(HTTPStatus.BAD_REQUEST, "The request was not understood.")
            return None
        return data

    def _pair(self) -> None:
        if not self._same_site_post():
            return
        data = self._read_json()
        if data is None:
            return
        key = self.client_address[0]
        if self.server.pin_limiter.blocked(key):
            self._error(HTTPStatus.TOO_MANY_REQUESTS,
                        "Too many PIN tries. Wait a few minutes, then use the PIN shown on the coordinator PC.")
            return
        pin = str(data.get("pin") or "").strip()
        if not hmac.compare_digest(pin, self.server.config.pin):
            self.server.pin_limiter.fail(key)
            self._error(HTTPStatus.UNAUTHORIZED,
                        "That PIN did not match. Check the PIN shown on the coordinator PC and try again.")
            return
        self.server.pin_limiter.clear(key)
        token = make_cookie_token(self.server.config)
        cookie = (
            f"{COOKIE_NAME}={token}; Path=/; Max-Age={COOKIE_DAYS * 24 * 60 * 60}; "
            "HttpOnly; SameSite=Strict"
        )
        self._json(HTTPStatus.OK, {"paired": True}, {"Set-Cookie": cookie})

    def _unpair(self) -> None:
        if not self._same_site_post():
            return
        if self._read_json() is None:
            return
        cookie = f"{COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"
        self._json(HTTPStatus.OK, {"paired": False}, {"Set-Cookie": cookie})

    # ---------- coordinator calls, loopback only ----------
    def _coordinator_json(self, path: str, timeout: float = 8.0) -> dict:
        req = urllib.request.Request(
            self.server.config.coordinator_url + path,
            method="GET",
            headers={"Accept": "application/json", "User-Agent": "SwarmNet-MobileBridge/0.1"},
        )
        # No Origin header is forwarded. The request is made by this bridge
        # on the coordinator PC, to a loopback coordinator URL, so the
        # coordinator local-only check sees the truth.
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read(MAX_BODY) or b"{}")
        return data if isinstance(data, dict) else {}

    def _status(self) -> None:
        if not self._require_paired():
            return
        try:
            chat = self._coordinator_json("/api/chat/status")
        except Exception:
            self._json(HTTPStatus.OK, {
                "connected": False,
                "nodes_online": None,
                "model_available": False,
                "model_state": "coordinator_down",
                "message": "The coordinator is not answering. Start SwarmNet on the coordinator PC, then try again.",
            })
            return

        nodes_online = None
        try:
            # Aggregate-only local snapshot. Only the count is copied out.
            # Names, addresses, peer IDs, pooled hardware, and model detail
            # never reach the phone.
            snapshot = self._coordinator_json("/api/mobile/public-snapshot")
            count = snapshot.get("nodes_online")
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                nodes_online = count
        except Exception:
            pass

        available = chat.get("available") is True
        serving = chat.get("serving") is True
        reason = str(chat.get("reason") or "")
        if available:
            state = "ready"
            message = "Connected to the swarm. The model can answer."
        elif reason.startswith("This PC's mesh program"):
            state = "unavailable"
            message = "The coordinator is running, but it cannot reach the model yet."
        elif serving:
            state = "loading"
            message = "Connected to the swarm. The model is still loading."
        else:
            state = "not_serving"
            message = "Connected to the swarm. No model is being served yet."
        self._json(HTTPStatus.OK, {
            "connected": True,
            "nodes_online": nodes_online,
            "model_available": available,
            "model_state": state,
            "message": message,
        })

    def _chat(self) -> None:
        if not self._require_paired() or not self._same_site_post():
            return
        data = self._read_json()
        if data is None:
            return
        try:
            payload = clean_chat_request(data)
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))
            return

        req = urllib.request.Request(
            self.server.config.coordinator_url + "/api/chat",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json",
                "User-Agent": "SwarmNet-MobileBridge/0.1",
            },
        )
        try:
            response = urllib.request.urlopen(req, timeout=300)
        except urllib.error.HTTPError as e:
            try:
                e.read(4096)
            except Exception:
                pass
            if e.code == 429:
                self._error(HTTPStatus.TOO_MANY_REQUESTS, "Slow down a little, then send the message again.")
            elif e.code in (400, 413, 415):
                self._error(HTTPStatus.BAD_REQUEST,
                            "This chat could not be sent. Start a new chat if it has grown very long.")
            elif e.code == 403:
                self._error(HTTPStatus.BAD_GATEWAY,
                            "The coordinator refused the local bridge. Make sure this bridge is running on the coordinator PC.")
            else:
                self._error(HTTPStatus.BAD_GATEWAY,
                            "The model did not answer. Check that a model is being served, then try again.")
            return
        except Exception:
            self._error(HTTPStatus.BAD_GATEWAY,
                        "The coordinator is not answering. Start SwarmNet on the coordinator PC, then try again.")
            return

        with response:
            content_type = response.headers.get("Content-Type") or "text/event-stream; charset=utf-8"
            self._headers(response.status, content_type, None)
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # The phone closed the page or pressed Stop.
            except Exception:
                # Headers are already on the wire. End the SSE stream with a
                # plain error event the page already knows how to show.
                try:
                    event = {"error": {"message": "The reply was interrupted. The part above is what arrived."}}
                    self.wfile.write(f"\ndata: {json.dumps(event)}\n\n".encode())
                    self.wfile.flush()
                except Exception:
                    pass

    # ---------- routes ----------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/session":
            self._json(HTTPStatus.OK, {"paired": self._paired()})
            return
        if path == "/api/status":
            self._status()
            return
        static = STATIC_FILES.get(path)
        if static:
            filename, content_type = static
            try:
                body = (ROOT / filename).read_bytes()
            except OSError:
                self._error(HTTPStatus.NOT_FOUND, "That part of SwarmNet Chat is missing.")
                return
            cache = "public, max-age=3600" if filename.endswith(".png") else "no-cache"
            self._send(HTTPStatus.OK, body, content_type, cache)
            return
        self._error(HTTPStatus.NOT_FOUND, "Not found.")

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/pair":
            self._pair()
        elif path == "/api/unpair":
            self._unpair()
        elif path == "/api/chat":
            self._chat()
        else:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))  # No packet is sent. This picks the LAN-facing address.
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the owner-paired SwarmNet Chat phone bridge.")
    parser.add_argument("--host", default="0.0.0.0",
                        help="address to listen on (default: all interfaces, for home Wi-Fi or Tailscale)")
    parser.add_argument("--port", type=int, default=8488)
    parser.add_argument("--coordinator", default=DEFAULT_COORDINATOR,
                        help="loopback coordinator URL on this PC")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reset-pin", action="store_true",
                        help="make a new pairing PIN and unpair phones that used the old one")
    args = parser.parse_args(argv)

    try:
        config = load_or_create_config(args.config.expanduser(), args.coordinator, args.reset_pin)
    except ValueError as e:
        parser.error(str(e))
        return 2

    server = MobileServer((args.host, args.port), config)
    shown_host = lan_ip() if args.host in {"0.0.0.0", ""} else args.host
    print("SwarmNet Chat mobile bridge")
    print(f"  Phone:       http://{shown_host}:{args.port}/")
    print(f"  This PC:     http://127.0.0.1:{args.port}/")
    print(f"  Coordinator: {config.coordinator_url} (loopback only)")
    print(f"  Pairing PIN: {config.pin}")
    print("  Enter the PIN once on the phone. Keep this on home Wi-Fi or Tailscale.")
    print("  Do not port-forward this server or expose it to the public internet.")
    print("  Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
