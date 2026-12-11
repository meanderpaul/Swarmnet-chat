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
        # Exact wording from Paul's laptop, first real Turn link on.
        print("sending serve config: Access denied: serve config denied. "
              "Use 'sudo tailscale funnel --bg 8488'. To not require root, "
              "use 'sudo tailscale set --operator=$USER' once.", file=sys.stderr)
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


def test_failed_link_press_survives_status_polls_until_dismissed(panel, tmp_path, monkeypatch):
    # Paul's first real run: the failure flashed away because the refresh
    # right after the press reported a plain "off" and painted over it.
    FakeTailscale(tmp_path, monkeypatch, enable_error="permission")
    code, _, body = panel.request("POST", "/api/admin/tunnel", {"on": True})
    assert code == 200, body
    action = json.loads(body)["tunnel_action"]
    assert action["ok"] is False and action["action"] == "on"
    assert action["state"] == "permission"
    assert action["fix_command"] == "sudo tailscale set --operator=$USER"
    assert "sudo tailscale set --operator=$USER" in action["fix"]
    assert "serve config denied" in action["detail"]
    assert "sending serve config" in action["detail"]

    for _ in range(3):  # Poll after poll, live status says off every time.
        state = panel.state()
        assert state["tunnel"]["state"] == "off"
        assert state["tunnel_action"] == action

    # The raw attempt is on disk too, readable with the panel long closed.
    log_path = Path(state["tunnel_log_path"])
    assert log_path.name == "mobile-chat-tunnel.jsonl"
    entries = [json.loads(x) for x in log_path.read_text().splitlines()]
    attempt = next(e for e in entries if e["event"] == "tunnel_action")
    assert attempt["ok"] is False and attempt["result"]["id"] == action["id"]
    enable = next(r for r in attempt["runs"] if r["command"][:3] == ["tailscale", "funnel", "--bg"])
    assert enable["returncode"] == 1 and "Access denied" in enable["stderr"]
    assert panel.bridge.config.pin not in log_path.read_text()

    # A bridge restart brings the undismissed failure back.
    restored = mobile.TailscaleFunnel(8488, log_path)
    assert restored.last_action() == action

    code, _, body = panel.request("POST", "/api/admin/tunnel/dismiss", {"id": action["id"]})
    assert code == 200 and json.loads(body)["tunnel_action"] is None
    assert panel.state()["tunnel_action"] is None
    assert mobile.TailscaleFunnel(8488, log_path).last_action() is None


def test_enable_url_stays_and_next_press_supersedes(panel, tmp_path, monkeypatch):
    fake = FakeTailscale(tmp_path, monkeypatch, enable_error="not_enabled")
    _, _, body = panel.request("POST", "/api/admin/tunnel", {"on": True})
    action = json.loads(body)["tunnel_action"]
    assert action["state"] == "not_enabled"
    # The exact page tailscale printed, not a generic console link.
    assert action["help_url"] == "https://login.tailscale.com/f/funnel?node=abc123"
    assert action["policy_url"].startswith("https://login.tailscale.com/")
    assert "MagicDNS" in action["message"] and "not enabled" in action["detail"]
    assert panel.state()["tunnel_action"] == action
    assert panel.state()["tunnel_action"] == action

    fake.state["enable_error"] = None
    fake.save()
    _, _, body = panel.request("POST", "/api/admin/tunnel", {"on": True})
    newer = json.loads(body)["tunnel_action"]
    assert newer["id"] != action["id"] and newer["ok"] is True
    assert newer["url"] == f"https://{HOST}/"
    state = panel.state()
    assert state["tunnel"]["state"] == "on" and state["tunnel_action"] == newer
    # Dismissing a stale id cannot clear the newer result.
    _, _, body = panel.request("POST", "/api/admin/tunnel/dismiss", {"id": action["id"]})
    assert json.loads(body)["tunnel_action"] == newer
    entries = [json.loads(x) for x in Path(state["tunnel_log_path"]).read_text().splitlines()]
    assert [e["ok"] for e in entries if e["event"] == "tunnel_action"] == [False, True]


def test_panel_results_persist_and_button_shows_working(panel, tmp_path, monkeypatch):
    FakeTailscale(tmp_path, monkeypatch)
    code, _, _ = panel.bridge.request("POST", "/api/admin/tunnel/dismiss", {}, cookie=False)
    assert code == 404  # Still nothing admin on the chat port.
    page = (HERE.parents[0] / "admin.html").read_text(encoding="utf-8")
    for needle in ("tunnelResult", "renderTunnelAction(state.tunnel_action)",
                   "Copy command", "data-dismiss", "errorDismiss", "noticeDismiss",
                   "Turning link on", "Asking Tailscale", "aria-busy",
                   "The link did not turn on", "What Tailscale said"):
        assert needle in page, needle
    # No timer hides a result or an error. The only timer left is the poll
    # and the brief "Copied" label on a copy button.
    assert page.count("setTimeout") == 1 and "Copied" in page


FAKE_SYSTEMCTL = '''
import json, os, sys
log = os.environ["FAKE_SYSTEMCTL_LOG"]
state_path = os.environ["FAKE_SYSTEMCTL_STATE"]
state = json.load(open(state_path)) if os.path.exists(state_path) else {"active": False}
args = sys.argv[1:]
with open(log, "a") as h:
    h.write(json.dumps(args) + "\\n")
assert args[0] == "--user", args
cmd = args[1]
if os.environ.get("FAKE_SYSTEMCTL_NO_USER") and cmd == "show-environment":
    print("Failed to connect to user scope bus", file=sys.stderr)
    raise SystemExit(1)
if cmd == "is-active":
    raise SystemExit(0 if state["active"] else 3)
if cmd in ("start", "restart"):
    state["active"] = True
if cmd == "stop":
    state["active"] = False
json.dump(state, open(state_path, "w"))
'''


def _fake_systemctl(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    bindir = tmp_path / "svc-bin"
    bindir.mkdir(exist_ok=True)
    binary = bindir / "systemctl"
    binary.write_text(f"#!{sys.executable}\n" + FAKE_SYSTEMCTL)
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("FAKE_SYSTEMCTL_LOG", str(tmp_path / "systemctl.log"))
    monkeypatch.setenv("FAKE_SYSTEMCTL_STATE", str(tmp_path / "systemctl.json"))
    return home


def _free_port():
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_install_and_uninstall_user_service(tmp_path, monkeypatch, capsys):
    home = _fake_systemctl(tmp_path, monkeypatch)
    port, admin = _free_port(), _free_port()
    config = tmp_path / "mobile-chat.json"
    assert mobile.main(["--install-service", "--port", str(port),
                        "--admin-port", str(admin), "--config", str(config)]) == 0
    out = capsys.readouterr().out
    assert f"http://127.0.0.1:{admin}/" in out
    assert "loginctl enable-linger $USER" in out  # Printed, never run for him.
    assert "systemctl --user status swarmnet-mobile" in out
    assert "journalctl --user -u swarmnet-mobile -f" in out

    unit = home / ".config/systemd/user/swarmnet-mobile.service"
    text = unit.read_text()
    script = (HERE.parents[0] / "mobile_server.py").resolve()
    assert f"ExecStart={Path(sys.executable).resolve()} {script} " in text
    assert f"WorkingDirectory={script.parent}" in text
    assert f"--port {port}" in text and f"--admin-port {admin}" in text
    assert f"--config {config}" in text
    assert "Restart=on-failure" in text and "WantedBy=default.target" in text
    assert "SWARMNET_MOBILE_RUN=service" in text
    calls = [json.loads(x) for x in (tmp_path / "systemctl.log").read_text().splitlines()]
    assert ["--user", "daemon-reload"] in calls
    assert ["--user", "enable", "swarmnet-mobile.service"] in calls
    assert ["--user", "start", "swarmnet-mobile.service"] in calls

    assert mobile.main(["--uninstall-service"]) == 0
    assert not unit.exists()
    calls = [json.loads(x) for x in (tmp_path / "systemctl.log").read_text().splitlines()]
    assert ["--user", "stop", "swarmnet-mobile.service"] in calls
    assert ["--user", "disable", "swarmnet-mobile.service"] in calls


def test_service_missing_or_unavailable_systemd_is_plain(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"; home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    empty = tmp_path / "empty"; empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert mobile.main(["--install-service"]) == 1
    out = capsys.readouterr().out
    assert "systemctl was not found" in out and "no fragile daemon hack" in out
    assert not (home / ".config/systemd/user/swarmnet-mobile.service").exists()

    _fake_systemctl(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_SYSTEMCTL_NO_USER", "1")
    assert mobile.main(["--install-service"]) == 1
    assert "user scope bus" in capsys.readouterr().out
    assert not (home / ".config/systemd/user/swarmnet-mobile.service").exists()


def test_install_refuses_while_terminal_copy_holds_the_ports(panel, tmp_path, monkeypatch, capsys):
    _fake_systemctl(tmp_path, monkeypatch)
    assert mobile.main([
        "--install-service",
        "--port", str(panel.bridge.server.server_address[1]),
        "--admin-port", str(panel.admin.server_address[1])]) == 1
    out = capsys.readouterr().out
    assert "already appears to be running" in out and "Ctrl+C" in out
    assert panel.state()["running_as"] == "terminal"
