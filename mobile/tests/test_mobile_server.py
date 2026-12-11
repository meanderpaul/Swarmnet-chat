"""Isolated tests for the SwarmNet Chat mobile bridge.

Every server here binds an ephemeral loopback port. The coordinator is a
mock in this process. These tests never join the live swarm, never use a
public bootstrap, and never reach a real SwarmNet machine.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

MOBILE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MOBILE))

import mobile_server as mobile  # noqa: E402


class MockCoordinator:
    def __init__(self):
        self.chat_status = {"serving": True, "model": "private-model-name", "available": True, "reason": ""}
        self.snapshot = {
            "nodes_online": 3,
            "inference_nodes": 2,
            "training_nodes": 1,
            "pooled_gpu": {"vram_total_gb": 24.0, "vram_used_gb": 8.0},
            "provider": "must-not-leak",
            "peer_id": "must-not-leak",
            "ip": "192.0.2.10",
        }
        self.chat_status_code = 200
        self.calls = []
        self.chat_body = None
        self.chat_headers = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def send_json(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                outer.calls.append(("GET", self.path, dict(self.headers)))
                if self.path == "/api/chat/status":
                    self.send_json(200, outer.chat_status)
                elif self.path == "/api/mobile/public-snapshot":
                    self.send_json(200, outer.snapshot)
                else:
                    self.send_json(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                outer.calls.append(("POST", self.path, dict(self.headers)))
                outer.chat_headers = dict(self.headers)
                outer.chat_body = json.loads(raw or b"{}")
                if self.path != "/api/chat":
                    self.send_json(404, {"error": "not found"})
                    return
                if outer.chat_status_code != 200:
                    self.send_json(outer.chat_status_code, {"error": "provider detail must-not-leak"})
                    return
                events = [
                    {"choices": [{"delta": {"content": "Hello "}}]},
                    {"choices": [{"delta": {"content": "from the swarm."}}]},
                ]
                body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
                body += "data: [DONE]\n\n"
                encoded = body.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                # Deliberately split an SSE line across writes. The bridge is a
                # byte pass-through and must not repair or reorder it.
                self.wfile.write(encoded[:19])
                self.wfile.flush()
                self.wfile.write(encoded[19:])
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Bridge:
    def __init__(self, tmp_path, coordinator_url):
        self.config = mobile.load_or_create_config(tmp_path / "mobile-chat.json", coordinator_url)
        self.server = mobile.MobileServer(("127.0.0.1", 0), self.config)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.cookie = ""

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def request(self, method, path, data=None, headers=None, cookie=True):
        body = json.dumps(data).encode() if data is not None else None
        all_headers = {"Accept": "application/json"}
        if body is not None:
            all_headers.update({"Content-Type": "application/json", "X-SwarmNet-Mobile": "1"})
        if cookie and self.cookie:
            all_headers["Cookie"] = self.cookie
        all_headers.update(headers or {})
        req = urllib.request.Request(self.url + path, data=body, method=method, headers=all_headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def pair(self):
        code, headers, body = self.request("POST", "/api/pair", {"pin": self.config.pin}, cookie=False)
        assert code == 200, body
        self.cookie = headers["Set-Cookie"].split(";", 1)[0]
        return headers


@pytest.fixture
def coordinator():
    mock = MockCoordinator()
    yield mock
    mock.close()


@pytest.fixture
def bridge(tmp_path, coordinator):
    item = Bridge(tmp_path, coordinator.url)
    yield item
    item.close()


def test_config_is_saved_reused_and_reset_rotates_cookie_secret(tmp_path):
    path = tmp_path / "mobile-chat.json"
    first = mobile.load_or_create_config(path)
    again = mobile.load_or_create_config(path)
    assert again.pin == first.pin
    assert again.cookie_secret == first.cookie_secret
    assert len(first.pin) == 6 and first.pin.isdigit()

    token = mobile.make_cookie_token(first)
    assert mobile.valid_cookie_token(first, token)
    reset = mobile.load_or_create_config(path, reset_pin=True)
    assert reset.cookie_secret != first.cookie_secret
    assert not mobile.valid_cookie_token(reset, token)


@pytest.mark.parametrize("url", [
    "http://192.168.1.20:8470",
    "https://127.0.0.1:8470",
    "http://127.0.0.1:8470/dashboard",
    "http://user:pass@127.0.0.1:8470",
])
def test_coordinator_must_be_loopback(url):
    with pytest.raises(ValueError):
        mobile.validate_coordinator_url(url)


def test_no_pin_means_no_status_or_chat_and_no_coordinator_call(bridge, coordinator):
    code, _, body = bridge.request("GET", "/api/status", cookie=False)
    assert code == 401
    assert b"Pair this phone" in body

    code, _, _ = bridge.request(
        "POST", "/api/chat", {"messages": [{"role": "user", "content": "hi"}]}, cookie=False
    )
    assert code == 401
    assert coordinator.calls == []


def test_wrong_pin_then_pairing_cookie(bridge):
    wrong = "000000" if bridge.config.pin != "000000" else "111111"
    code, _, body = bridge.request("POST", "/api/pair", {"pin": wrong}, cookie=False)
    assert code == 401
    assert b"did not match" in body

    headers = bridge.pair()
    cookie = headers["Set-Cookie"]
    assert "HttpOnly" in cookie
    assert "SameSite=Strict" in cookie
    assert "Max-Age=15552000" in cookie

    code, _, body = bridge.request("GET", "/api/session")
    assert code == 200
    assert json.loads(body) == {"paired": True}


def test_unpair_clears_cookie(bridge):
    bridge.pair()
    code, headers, body = bridge.request("POST", "/api/unpair", {})
    assert code == 200
    assert json.loads(body) == {"paired": False}
    assert "Max-Age=0" in headers["Set-Cookie"]


def test_pin_limiter_blocks_repeated_failures():
    limiter = mobile.PinLimiter()
    for _ in range(mobile.PIN_FAILURE_LIMIT):
        limiter.fail("phone", now=1000)
    assert limiter.blocked("phone", now=1001)
    assert not limiter.blocked("phone", now=1000 + mobile.PIN_WINDOW_SECONDS + 1)


def test_status_is_filtered_to_connection_count_and_availability(bridge, coordinator):
    bridge.pair()
    code, _, body = bridge.request("GET", "/api/status")
    assert code == 200
    data = json.loads(body)
    assert data == {
        "connected": True,
        "nodes_online": 3,
        "model_available": True,
        "model_state": "ready",
        "message": "Connected to the swarm. The model can answer.",
    }
    text = body.decode()
    for forbidden in ("private-model-name", "must-not-leak", "192.0.2.10", "pooled_gpu", "vram"):
        assert forbidden not in text
    assert [call[1] for call in coordinator.calls] == ["/api/chat/status", "/api/mobile/public-snapshot"]
    for _, _, headers in coordinator.calls:
        assert headers["Host"].startswith("127.0.0.1:")
        assert "Origin" not in headers


@pytest.mark.parametrize("chat_status,state", [
    ({"serving": True, "model": "x", "available": False, "reason": "No PC has finished loading the model yet."}, "loading"),
    ({"serving": False, "model": "", "available": False, "reason": "Nothing is being served."}, "not_serving"),
    ({"serving": True, "model": "x", "available": False,
      "reason": "This PC's mesh program isn't running or hasn't joined a swarm."}, "unavailable"),
])
def test_status_plain_model_states(bridge, coordinator, chat_status, state):
    coordinator.chat_status = chat_status
    bridge.pair()
    code, _, body = bridge.request("GET", "/api/status")
    assert code == 200
    data = json.loads(body)
    assert data["connected"] is True
    assert data["model_available"] is False
    assert data["model_state"] == state


def test_coordinator_down_is_a_plain_status(tmp_path):
    # Reserve then release a loopback port so the mock target is closed.
    probe = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = probe.server_address[1]
    probe.server_close()
    item = Bridge(tmp_path, f"http://127.0.0.1:{port}")
    try:
        item.pair()
        code, _, body = item.request("GET", "/api/status")
        assert code == 200
        data = json.loads(body)
        assert data["connected"] is False
        assert data["model_state"] == "coordinator_down"
        assert "Start SwarmNet" in data["message"]
    finally:
        item.close()


def test_chat_sse_pass_through_and_exact_coordinator_contract(bridge, coordinator):
    bridge.pair()
    code, headers, body = bridge.request("POST", "/api/chat", {
        "messages": [
            {"role": "user", "content": "Hello", "provider": "drop-me"},
            {"role": "assistant", "content": "Earlier"},
            {"role": "user", "content": "Again"},
        ],
        "stream": False,
        "temperature": 0.4,
        "max_tokens": 99999,
        "provider": "drop-me",
        "peer_id": "drop-me",
    })
    assert code == 200
    assert headers["Content-Type"].startswith("text/event-stream")
    assert body.count(b"data:") == 3
    assert b"Hello " in body
    assert b"from the swarm." in body
    assert body.endswith(b"data: [DONE]\n\n")
    assert coordinator.chat_body == {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Earlier"},
            {"role": "user", "content": "Again"},
        ],
        "stream": True,
        "temperature": 0.4,
        "max_tokens": 4096,
    }
    assert coordinator.chat_headers["Host"].startswith("127.0.0.1:")
    assert "Origin" not in coordinator.chat_headers
    assert "Cookie" not in coordinator.chat_headers


def test_chat_upstream_error_is_plain_and_does_not_leak_detail(bridge, coordinator):
    coordinator.chat_status_code = 502
    bridge.pair()
    code, _, body = bridge.request(
        "POST", "/api/chat", {"messages": [{"role": "user", "content": "hi"}]}
    )
    assert code == 502
    assert b"model did not answer" in body
    assert b"must-not-leak" not in body


@pytest.mark.parametrize("payload", [
    {},
    {"messages": []},
    {"messages": [{"role": "tool", "content": "hi"}]},
    {"messages": [{"role": "user", "content": ["not text"]}]},
])
def test_chat_validation(bridge, coordinator, payload):
    bridge.pair()
    code, _, _ = bridge.request("POST", "/api/chat", payload)
    assert code == 400
    assert coordinator.calls == []


def test_post_requires_bridge_header_and_same_origin(bridge):
    bridge.pair()
    code, _, _ = bridge.request(
        "POST", "/api/chat", {"messages": [{"role": "user", "content": "hi"}]},
        headers={"X-SwarmNet-Mobile": ""},
    )
    assert code == 403

    code, _, _ = bridge.request(
        "POST", "/api/chat", {"messages": [{"role": "user", "content": "hi"}]},
        headers={"Origin": "https://example.invalid"},
    )
    assert code == 403


def test_tampered_cookie_is_refused(bridge):
    bridge.pair()
    bridge.cookie += "tampered"
    code, _, _ = bridge.request("GET", "/api/status")
    assert code == 401


def test_pwa_shell_manifest_icons_and_mobile_design(bridge):
    code, headers, body = bridge.request("GET", "/", cookie=False)
    assert code == 200
    assert headers["Content-Type"].startswith("text/html")
    page = body.decode()
    for expected in (
        'name="viewport"',
        'id="drawer"',
        'id="chatSearch"',
        'id="renameSave"',
        "localStorage",
        "Pair this phone",
        "contributes no GPU, CPU, or RAM",
        "data === '[DONE]'",
        "The reply was interrupted",
        "/manifest.webmanifest",
    ):
        assert expected in page
    for absent in ("gpuToggle", "Pause GPU sharing", "detailTraining", "Restart to update", "\u2014"):
        assert absent not in page

    code, headers, body = bridge.request("GET", "/manifest.webmanifest", cookie=False)
    assert code == 200
    assert "application/manifest+json" in headers["Content-Type"]
    manifest = json.loads(body)
    assert manifest["display"] == "standalone"
    assert {icon["sizes"] for icon in manifest["icons"]} == {"192x192", "512x512"}

    for path in ("/icon-192.png", "/icon-512.png"):
        code, headers, body = bridge.request("GET", path, cookie=False)
        assert code == 200
        assert headers["Content-Type"] == "image/png"
        assert body.startswith(b"\x89PNG\r\n\x1a\n")

    code, _, body = bridge.request("GET", "/service-worker.js", cookie=False)
    assert code == 200
    assert b"url.pathname.startsWith('/api/')" in body


def test_user_facing_mobile_text_has_no_em_dashes():
    for name in ("index.html", "README.md", "manifest.webmanifest", "mobile_server.py"):
        assert "\u2014" not in (MOBILE / name).read_text(encoding="utf-8"), name
