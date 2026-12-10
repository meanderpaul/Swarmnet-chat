import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chat_state import ConversationStore, app_state, context_view

def test_saved_search_rename_split(tmp_path):
    store = ConversationStore(tmp_path)
    row = store.create("Alpha", [{"role":"user","content":"hello swarm"}])
    assert store.list("swarm")[0]["id"] == row["id"]
    assert store.rename(row["id"], "Beta")["title"] == "Beta"
    split = store.split(row["id"], "Editable seed")
    assert split["messages"][0]["content"] == "Editable seed"

def test_context_warning():
    view = context_view([{"role":"user","content":"x"*120000}])
    assert view["warning"] and view["recommend_split"]

def test_real_network_rollout_and_training(tmp_path):
    network = {"job":{"status":"running","form":{"model":"Qwen/Qwen3-8B","steps":100},
                      "metrics":[{"t":100,"step":10,"loss":2.0},{"t":160,"step":20,"loss":1.5}],"best_loss":1.5},
               "serve":{"serving":True,"model":"Qwen/Qwen3-8B","adapter":"merged-adapter"}}
    state = app_state(tmp_path, {"state":"connected"}, {"ready":False}, network)
    assert state["chat_version"] == "0.11.0"
    assert state["rollout"]["available"] and "merged-adapter" in state["rollout"]["changes"]
    assert state["training"]["percent"] == 20.0
    assert "minutes remaining" in state["training"]["projected_range"]
    assert "coin" not in state

def test_no_current_event_is_empty_not_stub(tmp_path):
    state = app_state(tmp_path, {"state":"connected"}, {"ready":False}, {})
    assert not state["rollout"]["available"]
    assert not state["training"]["available"]

def test_native_window_no_edge_or_webview():
    root = Path(__file__).resolve().parents[1]
    app = (root / "chat_app.py").read_text()
    window = (root / "chat_window.py").read_text()
    assert "msedge" not in app.lower() and "webbrowser" not in app
    assert "QWebEngineView" in window and "not Microsoft Edge" in window and "not WebView2" in window
    assert "tkinter" not in window
