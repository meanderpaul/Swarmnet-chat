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
