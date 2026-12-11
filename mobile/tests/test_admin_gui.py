"""Isolated tests for the owner panel and Tailscale Funnel control.

The coordinator is a mock, tailscale is a fake binary on PATH, and every
server binds an ephemeral loopback port. These tests never join the live
swarm, never reach a real SwarmNet machine, and never call real Tailscale
or Cloudflare.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0]))

import mobile_server as mobile  # noqa: E402
from test_mobile_server import Bridge, MockCoordinator  # noqa: E402

HOST = "lappytoppy2.tail1234.ts.net"

FAKE_TAILSCALE = '''
import json, os, sys
state_path = os.environ["FAKE_TS_STATE"]
state = json.load(open(state_path))
args = sys.argv[1:]
def save():
    json.dump(state, open(state_path, "w"))
if args == ["status", "--json"]:
    print(json.dumps({
        "BackendState": state.get("backend", "Running"),
        "CurrentTailnet": {"MagicDNSEnabled": state.get("magic", True)},
        "Self": {"DNSName": state["host"] + ".", "Online": True},
    }))
elif args == ["funnel", "status", "--json"]:
    route = state.get("route")
    if not route:
        print("{}")
    else:
        key = state["host"] + ":443"
        print(json.dumps({
            "TCP": {"443": {"HTTPS": True}},
            "Web": {key: {"Handlers": {"/": {"Proxy": f"http://127.0.0.1:{route}"}}}},
            "AllowFunnel": {key: True},
        }))
elif args[:2] == ["funnel", "--bg"]:
    error = state.get("enable_error")
    if error == "permission":
        print("Access denied: serve config denied; set an operator or run as root", file=sys.stderr)
        raise SystemExit(1)
    if error == "not_enabled":
        print("Funnel is not enabled on your tailnet. To enable, visit: "
              "https://login.tailscale.com/f/funnel?node=abc123", file=sys.stderr)
        raise SystemExit(1)
    state["route"] = int(args[2])
    save()
    print(f"Available on the internet: https://{state['host']}/")
elif args[0] == "funnel" and args[-1] == "off":
    state["route"] = None
    save()
else:
    print("unknown fake tailscale command: " + " ".join(args), file=sys.stderr)
    raise SystemExit(2)
'''


class FakeTailscale:
    def __init__(self, tmp_path, monkeypatch, **state):
        self.state_path = tmp_path / "fake-tailscale.json"
        self.state = {"backend": "Running", "magic": True, "route": None,
                      "enable_error": None, "host": HOST, **state}
        self.save()
        bindir = tmp_path / "bin"
        bindir.mkdir(exist_ok=True)
        binary = bindir / "tailscale"
        binary.write_text(f"#!{sys.executable}\n" + FAKE_TAILSCALE)
        binary.chmod(0o755)
        monkeypatch.setenv("PATH", str(bindir))
        monkeypatch.setenv("FAKE_TS_STATE", str(self.state_path))

    def save(self):
        self.state_path.write_text(json.dumps(self.state))

    def reload(self):
        self.state = json.loads(self.state_path.read_text())
        return self.state


class Panel:
    def __init__(self, tmp_path):
        self.coordinator = MockCoordinator()
        self.bridge = Bridge(tmp_path, self.coordinator.url)
        self.admin = mobile.AdminServer(0, self.bridge.server)
        self.thread = threading.Thread(target=self.admin.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.admin.server_address[1]}"

    def close(self):
        self.admin.shutdown()
        self.admin.server_close()
        self.bridge.close()
        self.coordinator.close()

    def request(self, method, path, data=None, headers=None):
        body = json.dumps(data).encode() if data is not None else None
        all_headers = {"Accept": "application/json"}
        if body is not None:
            all_headers.update({"Content-Type": "application/json",
                                "X-SwarmNet-Admin": "1"})
        all_headers.update(headers or {})
        req = urllib.request.Request(self.url + path, data=body, method=method,
                                     headers=all_headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as response:
                return response.status, response.headers, response.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def state(self):
        code, _, body = self.request("GET", "/api/admin/state")
        assert code == 200, body
        return json.loads(body)


@pytest.fixture()
def panel(tmp_path):
    item = Panel(tmp_path)
    yield item
    item.close()


def test_admin_is_loopback_only_and_absent_from_chat_port(panel, tmp_path, monkeypatch):
    FakeTailscale(tmp_path, monkeypatch)
    assert panel.admin.server_address[0] == "127.0.0.1"
    # The tunnel only ever exposes the chat port, so admin must not exist there.
    for path in ("/api/admin/state", "/admin.html", "/api/admin/profiles",
                 "/api/admin/tunnel", "/api/admin/revoke"):
        code, _, _ = panel.bridge.request("GET", path, cookie=False)
        assert code == 404, path
        code, _, _ = panel.bridge.request("POST", path, {}, cookie=False)
        assert code == 404, path
    code, headers, body = panel.request("GET", "/")
    assert code == 200
    assert b"Owner panel" in body and b"Tailscale Funnel" in body
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]


def test_admin_posts_need_the_panel_header(panel, tmp_path, monkeypatch):
    FakeTailscale(tmp_path, monkeypatch)
    code, _, _ = panel.request("POST", "/api/admin/profiles", {"name": "Dan"},
                               headers={"X-SwarmNet-Admin": ""})
    assert code == 403
    code, _, _ = panel.request("POST", "/api/admin/profiles", {"name": "Dan"},
                               headers={"Origin": "https://evil.example"})
    assert code == 403
    assert panel.state()["profiles"] == []


def test_profile_create_list_revoke_and_no_link_while_tunnel_off(panel, tmp_path, monkeypatch):
    FakeTailscale(tmp_path, monkeypatch)
    state = panel.state()
    assert state["tunnel"]["state"] == "off" and state["tunnel"]["url"] is None
    assert state["swarm"]["connected"] is True and state["swarm"]["nodes_online"] == 3
    assert state["defaults"] == {"days": 14, "messages": 200, "per_hour": 60}

    code, _, body = panel.request("POST", "/api/admin/profiles", {"name": "Dan"})
    assert code == 200, body
    created = json.loads(body)
    assert created["code"].startswith("swarm-")
    assert created["invite_message"] is None  # No real link, no invented message.

    profiles = panel.state()["profiles"]
    assert [(p["name"], p["state"], p["used"], p["message_cap"]) for p in profiles] == [
        ("Dan", "active", 0, 200)]
    assert "code_hash" not in json.dumps(profiles)

    code, _, body = panel.request("POST", "/api/admin/profiles", {"name": "dan"})
    assert code == 400  # One active code per person, same rule as the CLI.

    code, _, body = panel.request("POST", "/api/admin/revoke", {"id": created["id"]})
    assert code == 200 and json.loads(body)["revoked"] is True
    assert panel.state()["profiles"][0]["state"] == "revoked"
    events = panel.bridge.server.event_log.read()
    assert [e["event"] for e in events] == ["code_created", "code_revoked"]
    assert created["code"] not in json.dumps(events)


def test_funnel_on_gives_real_link_invite_message_and_clean_off(panel, tmp_path, monkeypatch):
    fake = FakeTailscale(tmp_path, monkeypatch)
    code, _, body = panel.request("POST", "/api/admin/tunnel", {"on": True})
    assert code == 200, body
    tunnel = json.loads(body)["tunnel"]
    assert tunnel["state"] == "on" and tunnel["url"] == f"https://{HOST}/"
    assert fake.reload()["route"] == panel.bridge.server.server_address[1]

    code, _, body = panel.request("POST", "/api/admin/profiles",
                                  {"name": "Dan", "days": 7, "messages": 50})
    created = json.loads(body)
    message = created["invite_message"]
    assert f"https://{HOST}/" in message and created["code"] in message
    assert "logged with your name" in message
    assert "do not" in message and "anything private" in message
    assert "Paul's own PCs" in message

    code, _, body = panel.request("POST", "/api/admin/tunnel", {"on": False})
    assert json.loads(body)["tunnel"]["state"] == "off"
    assert fake.reload()["route"] is None
    # Once off, the panel will not compose a message around a remembered link.
    code, _, body = panel.request("POST", "/api/admin/invite-message",
                                  {"name": "Dan", "code": created["code"]})
    assert json.loads(body)["invite_message"] is None


def test_pending_code_gets_message_after_link_turns_on(panel, tmp_path, monkeypatch):
    FakeTailscale(tmp_path, monkeypatch)
    _, _, body = panel.request("POST", "/api/admin/profiles", {"name": "Chelsey"})
    created = json.loads(body)
    assert created["invite_message"] is None
    panel.request("POST", "/api/admin/tunnel", {"on": True})
    code, _, body = panel.request("POST", "/api/admin/invite-message",
                                  {"name": "Chelsey", "code": created["code"]})
    assert code == 200
    assert f"https://{HOST}/" in json.loads(body)["invite_message"]


@pytest.mark.parametrize("scenario,expected", [
    ({"backend": "NeedsLogin"}, "not_signed_in"),
    ({"magic": False}, "not_enabled"),
    ({"route": 9999}, "other_service"),
])
def test_tunnel_state_parsing(panel, tmp_path, monkeypatch, scenario, expected):
    fake = FakeTailscale(tmp_path, monkeypatch, **scenario)
    tunnel = panel.state()["tunnel"]
    assert tunnel["state"] == expected and tunnel["url"] is None
    assert tunnel["message"]
    if expected == "other_service":
        # Neither button direction may clobber another local service.
        panel.request("POST", "/api/admin/tunnel", {"on": True})
        panel.request("POST", "/api/admin/tunnel", {"on": False})
        assert fake.reload()["route"] == 9999
    if expected == "not_enabled":
        assert tunnel["help_url"].startswith("https://login.tailscale.com/")


@pytest.mark.parametrize("error,expected,needle", [
    ("permission", "permission", "sudo tailscale set --operator=$USER"),
    ("not_enabled", "not_enabled", "MagicDNS"),
])
def test_tunnel_enable_failures_are_plain(panel, tmp_path, monkeypatch, error, expected, needle):
    FakeTailscale(tmp_path, monkeypatch, enable_error=error)
    code, _, body = panel.request("POST", "/api/admin/tunnel", {"on": True})
    assert code == 200
    tunnel = json.loads(body)["tunnel"]
    assert tunnel["state"] == expected and tunnel["url"] is None
    assert needle in (tunnel.get("fix", "") + tunnel.get("message", ""))
    if expected == "not_enabled":
        assert tunnel["help_url"] == "https://login.tailscale.com/f/funnel?node=abc123"


def test_tailscale_missing_is_plain(panel, tmp_path, monkeypatch):
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    tunnel = panel.state()["tunnel"]
    assert tunnel["state"] == "not_installed" and tunnel["url"] is None


def test_stats_and_recent_from_fixture_log_without_conversation_text(panel, tmp_path, monkeypatch):
    FakeTailscale(tmp_path, monkeypatch)
    log = panel.bridge.server.event_log
    secret = "private-conversation-text"
    log.write("code_created", "Dan", "tester", "abc", now=1000)
    log.write("message_sent", "Dan", "tester", "abc", now=1010,
              prompt=secret, conversation=[{"role": "user", "content": secret}])
    log.write("answer_completed", "Dan", "tester", "abc", now=1014,
              answer=secret, latency_ms=4000)
    log.write("busy_rejection", "Dan", "tester", "abc", now=1020)
    log.write("error", "Owner", "owner", now=1030)
    state = panel.state()
    dan = next(u for u in state["stats"]["users"] if u["user"] == "Dan")
    assert dan["messages"] == 1 and dan["answers"] == 1
    assert dan["busy_rejections"] == 1 and dan["average_answer_ms"] == 4000
    assert state["recent"][0]["event"] == "error"
    assert secret not in json.dumps(state)  # List views never carry chat text.
    assert state["log_path"].endswith("mobile-chat-events.jsonl")


def test_admin_text_has_no_em_dashes():
    for name in ("admin.html", "mobile_server.py"):
        assert "—" not in (HERE.parents[0] / name).read_text(encoding="utf-8"), name
