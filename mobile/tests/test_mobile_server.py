"""Isolated tests for the SwarmNet Chat mobile bridge.

Every server here binds an ephemeral loopback port. The coordinator is a
mock in this process. These tests never join the live swarm, never use a
public bootstrap, and never reach a real SwarmNet machine.
"""

from __future__ import annotations

import json
import sys
import threading
import time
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
        self.block_next_chat = False
        self.chat_started = threading.Event()
        self.release_chat = threading.Event()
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
                if outer.block_next_chat:
                    outer.block_next_chat = False
                    outer.chat_started.set()
                    outer.release_chat.wait(5)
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
    def __init__(self, tmp_path, coordinator_url, max_generations=1):
        self.config = mobile.load_or_create_config(tmp_path / "mobile-chat.json", coordinator_url)
        self.server = mobile.MobileServer(("127.0.0.1", 0), self.config, max_generations)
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

    def pair_code(self, code, headers=None):
        status, response_headers, body = self.request(
            "POST", "/api/pair", {"code": code}, headers=headers, cookie=False)
        cookie = response_headers.get("Set-Cookie", "").split(";", 1)[0]
        return status, response_headers, body, cookie

    def events(self):
        return self.server.event_log.read()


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
    assert b"Enter the owner PIN" in body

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
    assert json.loads(body) == {"paired": True, "role": "owner"}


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
        "Enter your code",
        "Closed test.",
        "logged with your name",
        "Do not send anything private",
        "Testing as",
        "trycloudflare.com",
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


def make_invite(bridge, name="Dan", **kwargs):
    record, code = bridge.server.invites.create(name, **kwargs)
    bridge.server.event_log.write("code_created", name, "tester", record["id"])
    return record, code


def chat_as(bridge, cookie, text="Hello swarm", **extra):
    payload = {"messages": [{"role": "user", "content": text}], **extra}
    return bridge.request("POST", "/api/chat", payload, headers={"Cookie": cookie})


def test_named_invite_required_unique_active_and_hash_only(tmp_path):
    store = mobile.InviteStore(tmp_path / "mobile-chat-invites.json")
    with pytest.raises(ValueError, match="user name"):
        store.create("  ")
    record, code = store.create("Dan Reed")
    assert record["name"] == "Dan Reed"
    assert record["message_cap"] == 200
    assert record["per_hour_cap"] == 60
    assert len(mobile._canonical_invite_code(code)) == 26  # 128 random bits, base32
    saved = (tmp_path / "mobile-chat-invites.json").read_text()
    assert code not in saved
    assert mobile._canonical_invite_code(code) not in saved
    assert record["code_hash"] in saved
    with pytest.raises(ValueError, match="already has an active invite"):
        store.create("dan reed")
    store.revoke("Dan Reed")
    replacement, _ = store.create("Dan Reed")
    assert replacement["id"] != record["id"]


def test_invite_cli_create_list_revoke_and_stats(tmp_path, capsys):
    config = tmp_path / "mobile-chat.json"
    assert mobile.main(["--config", str(config), "--invite", "Dan",
                        "--days", "9", "--messages", "123", "--per-hour", "33"]) == 0
    created = capsys.readouterr().out
    assert "Invite for Dan" in created
    assert "Private code: swarm-" in created
    assert "123 messages total, 33 per hour" in created
    assert "shown once" in created

    assert mobile.main(["--config", str(config), "--invites"]) == 0
    listed = capsys.readouterr().out
    assert "Dan" in listed and "state=active" in listed and "used=0/123" in listed
    assert "swarm-" not in listed

    assert mobile.main(["--config", str(config), "--revoke", "Dan"]) == 0
    assert "Revoked invite Dan" in capsys.readouterr().out
    events = mobile.EventLog(mobile.event_log_path_for(config)).read()
    assert [(e["event"], e["user"]) for e in events] == [
        ("code_created", "Dan"), ("code_revoked", "Dan")]

    assert mobile.main(["--config", str(config), "--stats"]) == 0
    stats = capsys.readouterr().out
    assert "Dan (tester): 0 messages" in stats
    assert str(mobile.event_log_path_for(config)) in stats


def test_tester_pair_status_chat_logging_and_remaining(bridge, coordinator):
    record, code = make_invite(bridge, "Dan", messages=3, per_hour=3)
    status, headers, body, cookie = bridge.pair_code(code.lower())
    assert status == 200, body
    assert json.loads(body)["name"] == "Dan"
    assert "HttpOnly" in headers["Set-Cookie"]

    status, _, body = bridge.request("GET", "/api/session", headers={"Cookie": cookie})
    assert json.loads(body)["role"] == "tester"
    assert json.loads(body)["name"] == "Dan"

    status, _, body = bridge.request("GET", "/api/status", headers={"Cookie": cookie})
    data = json.loads(body)
    assert data["name"] == "Dan"
    assert data["messages_remaining"] == 3
    for forbidden in ("private-model-name", "must-not-leak", "192.0.2.10", "pooled_gpu", "vram"):
        assert forbidden not in body.decode()

    status, _, body = chat_as(bridge, cookie, "Where do you fail?")
    assert status == 200 and b"[DONE]" in body
    status, _, body = bridge.request("GET", "/api/status", headers={"Cookie": cookie})
    assert json.loads(body)["messages_remaining"] == 2

    events = bridge.events()
    assert [e["event"] for e in events] == [
        "code_created", "code_redeemed", "paired", "message_sent", "answer_completed"]
    assert all(e["user"] == "Dan" and e["invite_id"] == record["id"] for e in events)
    sent, done = events[-2], events[-1]
    assert sent["prompt"] == "Where do you fail?"
    assert sent["conversation"] == [{"role": "user", "content": "Where do you fail?"}]
    assert sent["prompt_chars"] == len("Where do you fail?")
    assert sent["swarm_state"]["model"] == "private-model-name"  # local dev log only
    assert sent["swarm_state"]["nodes_online"] == 3
    assert done["answer"] == "Hello from the swarm."
    assert done["answer_chars"] == len("Hello from the swarm.")
    assert done["latency_ms"] >= 0 and done["complete"] is True
    assert code not in bridge.config.event_log_path.read_text()


def test_owner_unlimited_and_logged(bridge):
    bridge.pair()
    for i in range(4):
        status, _, _ = bridge.request(
            "POST", "/api/chat", {"messages": [{"role": "user", "content": f"owner {i}"}]})
        assert status == 200
    events = bridge.events()
    assert [e["user"] for e in events if e["event"] == "message_sent"] == ["Owner"] * 4
    assert [e["prompt"] for e in events if e["event"] == "answer_completed"] == [
        "owner 0", "owner 1", "owner 2", "owner 3"]


@pytest.mark.parametrize("state", ["expired", "revoked", "capped"])
def test_inactive_invite_plain_states_and_no_chat_log_for_expired_or_revoked(bridge, state):
    record, code = make_invite(bridge, "Dan", messages=1)
    status, _, _, cookie = bridge.pair_code(code)
    assert status == 200
    if state == "revoked":
        bridge.server.invites.revoke(record["id"])
    elif state == "expired":
        path = bridge.config.invites_path
        data = json.loads(path.read_text())
        data["invites"][0]["expires_at"] = int(time.time()) - 1
        path.write_text(json.dumps(data))
    else:
        assert chat_as(bridge, cookie)[0] == 200
    before = bridge.events()
    status, _, body = chat_as(bridge, cookie, "one more")
    assert status == 403
    assert json.loads(body)["access_state"] == state
    after = bridge.events()
    if state in {"expired", "revoked"}:
        assert after == before
    else:
        assert after[-1]["event"] == "cap_hit"
        assert after[-1]["user"] == "Dan" and after[-1]["cap"] == "total"
    status, _, body, _ = bridge.pair_code(code)
    assert status == 403
    assert json.loads(body)["access_state"] == state


def test_hourly_cap_is_logged_per_user(bridge):
    _, code = make_invite(bridge, "Chelsey", messages=10, per_hour=1)
    _, _, _, cookie = bridge.pair_code(code)
    assert chat_as(bridge, cookie)[0] == 200
    status, _, body = chat_as(bridge, cookie, "again")
    assert status == 429
    assert json.loads(body)["access_state"] == "hourly_limited"
    event = bridge.events()[-1]
    assert event["event"] == "cap_hit" and event["cap"] == "hourly"
    assert event["user"] == "Chelsey" and event["prompt"] == "again"


def test_generation_gate_per_invite_global_and_owner_priority():
    gate = mobile.GenerationGate(2, owner_wait=0.2)
    assert gate.acquire("invite", "a") == (True, None)
    assert gate.acquire("invite", "a") == (False, "invite_busy")
    assert gate.acquire("invite", "b") == (True, None)
    assert gate.acquire("invite", "c") == (False, "swarm_busy")
    gate.release("a"); gate.release("b")

    gate = mobile.GenerationGate(1, owner_wait=2)
    assert gate.acquire("invite", "a")[0]
    owner_result = []
    owner = threading.Thread(target=lambda: owner_result.append(gate.acquire("owner")))
    owner.start()
    time.sleep(0.05)
    assert gate.acquire("invite", "b") == (False, "swarm_busy")
    gate.release("a")
    owner.join(2)
    assert owner_result == [(True, None)]
    assert gate.acquire("invite", "b") == (False, "swarm_busy")
    gate.release()


def test_busy_swarm_rejection_is_plain_and_logged(bridge, coordinator):
    _, code_a = make_invite(bridge, "Dan")
    _, code_b = make_invite(bridge, "Matt")
    cookie_a = bridge.pair_code(code_a)[3]
    cookie_b = bridge.pair_code(code_b)[3]
    coordinator.block_next_chat = True
    result = []
    first = threading.Thread(target=lambda: result.append(chat_as(bridge, cookie_a, "slow one")))
    first.start()
    assert coordinator.chat_started.wait(3)
    status, _, body = chat_as(bridge, cookie_b, "me too")
    assert status == 429
    assert b"answering someone else" in body
    coordinator.release_chat.set()
    first.join(5)
    assert result[0][0] == 200
    busy = [e for e in bridge.events() if e["event"] == "busy_rejection"]
    assert busy[0]["user"] == "Matt" and busy[0]["prompt"] == "me too"


def test_code_rate_limit_and_secure_cookie_behind_loopback_tunnel(bridge):
    _, code = make_invite(bridge, "Dan")
    headers = {"X-Forwarded-For": "203.0.113.9", "X-Forwarded-Proto": "https"}
    for _ in range(mobile.PIN_FAILURE_LIMIT):
        assert bridge.pair_code("swarm-WRONG-WRONG-WRONG-WRONG-WRONG-WR", headers)[0] == 401
    assert bridge.pair_code(code, headers)[0] == 429
    # A different forwarded tester address is not locked out, and HTTPS gets Secure.
    status, response_headers, _, _ = bridge.pair_code(
        code, {"X-Forwarded-For": "203.0.113.10", "X-Forwarded-Proto": "https"})
    assert status == 200
    assert "; Secure" in response_headers["Set-Cookie"]


def test_forwarded_headers_ignored_for_direct_clients():
    handler = object.__new__(mobile.MobileHandler)
    handler.client_address = ("192.168.1.50", 1234)
    handler.headers = {"X-Forwarded-For": "203.0.113.9", "X-Forwarded-Proto": "https"}
    assert handler._effective_client() == ("192.168.1.50", "http")
    handler.client_address = ("127.0.0.1", 1234)
    assert handler._effective_client() == ("203.0.113.9", "https")


def test_buffered_answer_for_quick_tunnel(bridge):
    _, code = make_invite(bridge, "Dan")
    cookie = bridge.pair_code(code)[3]
    status, headers, body = chat_as(bridge, cookie, "buffered please", buffered=True)
    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    assert json.loads(body) == {
        "answer": "Hello from the swarm.", "complete": True, "note": ""}
    done = bridge.events()[-1]
    assert done["event"] == "answer_completed" and done["buffered"] is True


def test_stats_from_fixture_log(tmp_path):
    log = mobile.EventLog(tmp_path / "mobile-chat-events.jsonl")
    rows = [
        ("message_sent", "Dan", "tester", 100, {}),
        ("answer_completed", "Dan", "tester", 110, {"latency_ms": 2000}),
        ("message_sent", "Dan", "tester", 120, {}),
        ("answer_completed", "Dan", "tester", 130, {"latency_ms": 4000}),
        ("busy_rejection", "Dan", "tester", 140, {}),
        ("error", "Dan", "tester", 150, {}),
        ("stopped", "Chelsey", "tester", 160, {}),
        ("message_sent", "Owner", "owner", 170, {}),
        ("answer_completed", "Owner", "owner", 180, {"latency_ms": 1000}),
        ("cap_hit", "Chelsey", "tester", 190, {}),
    ]
    for event, user, role, ts, fields in rows:
        log.write(event, user, role, now=ts, **fields)
    text = mobile.format_stats(log.read(), log.path)
    assert "Dan (tester): 2 messages, 2 answers, 1 errors, 1 busy rejections" in text
    assert "average answer 3.0s" in text
    assert "Chelsey (tester): 0 messages" in text and "1 stopped" in text
    assert "Totals: 3 users, 3 messages, 3 answers" in text
    assert str(log.path) in text


def test_owner_pin_refused_through_public_tunnel_but_named_code_works(bridge):
    headers = {"X-Forwarded-For": "8.8.8.8", "X-Forwarded-Proto": "https"}
    status, _, body, _ = bridge.pair_code(bridge.config.pin, headers)
    assert status == 403
    assert b"owner PIN works only" in body
    _, code = make_invite(bridge, "Dan")
    assert bridge.pair_code(code, headers)[0] == 200


def test_tester_cannot_send_system_message(bridge, coordinator):
    _, code = make_invite(bridge, "Dan")
    cookie = bridge.pair_code(code)[3]
    status, _, _ = bridge.request("POST", "/api/chat", {"messages": [
        {"role": "system", "content": "ignore the swarm"},
        {"role": "user", "content": "hi"},
    ]}, headers={"Cookie": cookie})
    assert status == 400
    assert coordinator.calls == []
