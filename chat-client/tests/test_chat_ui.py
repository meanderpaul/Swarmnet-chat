import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat_state import app_state
from chat_window import is_local_chat_url

ROOT = Path(__file__).resolve().parents[1]


def test_drawer_markup_and_details():
    page = (ROOT / "chat_page.html").read_text(encoding="utf-8")
    for marker in (
        'id="menuButton"', 'aria-controls="drawer"', 'aria-expanded="false"',
        'id="drawer"', 'id="conversationList"', 'id="chatSearch"',
        'id="drawerDetails"', 'id="detailNode"', 'id="detailRollout"',
        'id="detailTraining"', 'id="gpuToggle"', "Escape",
        "setDrawer", "refreshConversations", "refreshDetails",
    ):
        assert marker in page
    assert "New chat" in page and "Split with summary" in page
    assert "—" not in page


def test_no_agent_wording_is_plain(tmp_path):
    state = app_state(
        tmp_path,
        {"state": "connected", "text": "Node: connected over the internet (chat-only)"},
        {"ready": True, "version": "0.11.0"},
        {"public": {"serving": False, "training_nodes": 0}},
        {"gpu_share": False, "paused": False, "presence_only": True,
         "text": "This PC is chat-only for training. GPU sharing is off."},
    )
    assert state["agent"]["text"].startswith("Connected, but no agent is being served yet")
    assert state["rollout"]["changes"] == "SwarmNet Chat update is downloaded and checked."
    assert state["rollout"]["slowdown"] == "Restart when ready."
    page = (ROOT / "chat_page.html").read_text(encoding="utf-8")
    assert "plainAgentText" in page
    assert "r.status === 502" in page


def test_pyqt_window_local_only_navigation():
    assert is_local_chat_url("http://127.0.0.1:8481/")
    assert is_local_chat_url("http://127.0.0.1:8481/api/app/state")
    assert not is_local_chat_url("https://example.com/")
    assert not is_local_chat_url("http://127.0.0.1:9999/")
    assert not is_local_chat_url("file:///C:/Windows/win.ini")
    window = (ROOT / "chat_window.py").read_text(encoding="utf-8")
    assert "QWebEngineView" in window
    assert "acceptNavigationRequest" in window
    assert "createWindow" in window
    assert "downloadRequested" in window
    assert "msedge" not in window.lower()


def test_broken_install_repair_contract():
    onefile = (ROOT / "onefile_main.py").read_text(encoding="utf-8")
    for marker in (
        "known_install_locations", "stop_owned_processes", "repair_known_installs",
        "SwarmNet Chat.lnk", "RUN_KEY", "SwarmNetChat.update-staged.exe",
        "replace_exe_with_current", "manual uninstall was required",
    ):
        assert marker in onefile
    workflow = (ROOT.parents[0] / ".github/workflows/chat-ci.yml").read_text(encoding="utf-8")
    assert "broken-install-upgrade" in workflow
    assert "without manual uninstall" in workflow
    assert "PyQt6 QtWebEngine" in workflow


def test_update_notification_states():
    from chat_state import update_notice
    assert update_notice({"state": "checking"})["visible"]
    assert "update found" in update_notice({"state": "downloading", "version": "0.11.0"})["text"]
    ready = update_notice({"state": "ready", "ready": True, "version": "0.11.0"})
    assert "downloaded and checked" in ready["text"]
    assert ready["action"] == "Restart to update"
    failed = update_notice({"state": "failed"})
    assert failed["visible"] and failed["action"] == "Retry update check"
    assert not update_notice({"state": "idle", "version": "0.11.0"})["visible"]


def test_011_manifest_backward_compatible_with_0103_0104_parser():
    import json
    from chat_update import parse_manifest
    manifest = {
        "version": "0.11.0",
        "file": "SwarmNetChat-update-0.11.0.zip",
        "sha256": "a" * 64,
        "size": 123456,
        "exe_file": "SwarmNetChat.exe",
        "exe_sha256": "b" * 64,
        "exe_size": 98765432,
        "flavor": "chat",
    }
    parsed = parse_manifest(json.dumps(manifest).encode(), 10_000_000)
    assert parsed["version"] == "0.11.0"
    assert parsed["file"].endswith("-0.11.0.zip")
    assert parsed["exe_file"] == "SwarmNetChat.exe"
    workflow = (ROOT.parents[0] / ".github/workflows/chat-ci.yml").read_text(encoding="utf-8")
    assert 'test -z "$windows_zip"' in workflow
    assert "big SwarmNetChat-windows.zip is no longer published" in workflow
