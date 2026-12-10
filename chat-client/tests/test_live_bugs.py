import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import chat_app  # noqa: E402
import chat_state  # noqa: E402
from swarmnet_core import gpu, meshlink  # noqa: E402
from swarmnet_core.node import Node  # noqa: E402


class HiddenProbeTests(unittest.TestCase):
    def test_gpu_probes_use_create_no_window_on_windows(self):
        from swarmnet_core import hidden_subprocess
        with mock.patch.object(hidden_subprocess.sys, "platform", "win32"), \
             mock.patch.object(hidden_subprocess.subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True), \
             mock.patch.object(hidden_subprocess.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200, create=True), \
             mock.patch.object(hidden_subprocess.subprocess, "STARTF_USESHOWWINDOW", 1, create=True), \
             mock.patch.object(hidden_subprocess.subprocess, "STARTUPINFO", create=True) as startup:
            kwargs = gpu._hidden_kwargs()
        self.assertEqual(kwargs["creationflags"], 0x08000200)
        self.assertIn("startupinfo", kwargs)
        source = (HERE.parent / "swarmnet" / "swarmnet_core" / "gpu.py").read_text()
        self.assertNotIn("subprocess.run([\"nvidia-smi\"", source)
        self.assertNotIn("subprocess.run([\"powershell\"", source)
        self.assertIn("_run_hidden", source)

    def test_smi_reading_is_cached_not_spawned_every_poll(self):
        monitor = gpu.SmiMonitor()
        reading = gpu.GpuReading(0, "GPU", 8000, 100, 1, 40, 20, [])
        monitor._read_once = mock.Mock(return_value=reading)
        self.assertIs(monitor.read(), reading)
        self.assertIs(monitor.read(), reading)
        monitor._read_once.assert_called_once_with()

    def test_onefile_console_children_are_hidden(self):
        source = (HERE / "onefile_main.py").read_text()
        for needle in ('"taskkill"', '"powershell"', '"-WindowStyle", "Hidden"'):
            self.assertIn(needle, source)
        self.assertGreaterEqual(source.count("CREATE_NO_WINDOW"), 5)


class BackoffTests(unittest.TestCase):
    def test_heartbeat_backoff_caps_at_one_minute(self):
        self.assertEqual(Node.heartbeat_backoff(0), 2.0)
        self.assertEqual(Node.heartbeat_backoff(1), 5.0)
        self.assertEqual(Node.heartbeat_backoff(2), 10.0)
        self.assertEqual(Node.heartbeat_backoff(99), 60.0)

    def test_heartbeat_result_schedules_retry_and_resets(self):
        node = Node.__new__(Node)
        node.heartbeat_failures = 0
        node.next_heartbeat_at = 0
        self.assertGreater(node._record_heartbeat_result(False, now=100), 104)
        self.assertEqual(node.heartbeat_failures, 1)
        self.assertGreater(node._record_heartbeat_result(False, now=110), 118)
        self.assertEqual(node._record_heartbeat_result(True, now=200), 202)
        self.assertEqual(node.heartbeat_failures, 0)

    def test_mesh_restart_delay_caps(self):
        self.assertEqual(chat_app.MeshKeeper.restart_delay(1), 5)
        self.assertEqual(chat_app.MeshKeeper.restart_delay(2), 10)
        self.assertEqual(chat_app.MeshKeeper.restart_delay(99), 60)


class StatusWordingTests(unittest.TestCase):
    def test_bad_signature_is_plain_compatibility_reason(self):
        text = meshlink.friendly_mesh_error("bad signature")
        self.assertIn("incompatible signature", text)
        self.assertIn("Update SwarmNet Desktop/dashboard", text)

    def test_no_coordinator_wording_mentions_backoff(self):
        self.assertIn("retrying with backoff", meshlink.friendly_mesh_error("no coordinator found"))

    def test_rollout_and_training_unavailable_while_waiting(self):
        with tempfile.TemporaryDirectory() as root:
            state = chat_state.app_state(
                Path(root),
                {"state": "waiting_for_coordinator", "text": "Node: waiting"},
                {"state": "idle", "ready": False},
                {"error": "TimeoutError"},
            )
        self.assertIn("unavailable until a coordinator", state["rollout"]["text"])
        self.assertIn("unavailable until a coordinator", state["training"]["text"])
        self.assertIn("retrying with backoff", state["training"]["text"])


class QuitCleanupTests(unittest.TestCase):
    def test_quit_stops_window_gpu_mesh_and_icon(self):
        app = chat_app.App.__new__(chat_app.App)
        app.gpu = mock.Mock()
        app.mesh = mock.Mock()
        app.icon = mock.Mock()
        app.shutting_down = False
        window = mock.Mock()
        chat_app._window_proc = window
        with mock.patch.object(chat_app, "stop_tree") as stop_tree, \
             mock.patch.object(chat_app.os, "_exit", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                app.quit()
        stop_tree.assert_called_once_with(window)
        app.gpu.stop.assert_called_once_with()
        app.mesh.stop.assert_called_once_with()
        app.icon.stop.assert_called_once_with()
        self.assertIsNone(chat_app._window_proc)

    def test_quit_exits_even_if_tray_stop_deadlocks(self):
        import threading
        import time
        app = chat_app.App.__new__(chat_app.App)
        app.gpu = mock.Mock()
        app.mesh = mock.Mock()
        app.icon = mock.Mock()
        app.icon.stop.side_effect = lambda: threading.Event().wait(30)
        app.shutting_down = False
        chat_app._window_proc = None
        started = time.time()
        with mock.patch.object(chat_app.os, "_exit", side_effect=SystemExit):
            with self.assertRaises(SystemExit):
                app.quit()
        self.assertLess(time.time() - started, 10)
        app.gpu.stop.assert_called_once_with()
        app.mesh.stop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()


class GeminiDiagnosisTests(unittest.TestCase):
    def test_backoff_schedule_and_jitter_bounds(self):
        self.assertEqual([Node.heartbeat_backoff(i) for i in range(1, 8)], [5, 10, 20, 30, 60, 60, 60])
        self.assertAlmostEqual(Node.heartbeat_backoff(3, 0.2), 24)
        self.assertAlmostEqual(Node.heartbeat_backoff(3, -0.2), 16)

    def test_status_states_and_suppression(self):
        cases = [
            ({"state": "starting"}, {}, "STARTING"),
            ({"state": "connecting"}, {}, "SEARCHING"),
            ({"state": "incompatible", "text": "incompatible signature"}, {}, "INCOMPATIBLE_COORDINATOR"),
            ({"state": "waiting_for_coordinator"}, {}, "NO_COORDINATOR"),
            ({"state": "connected"}, {}, "CONNECTED_IDLE"),
            ({"state": "connected"}, {"job": {"status": "running"}}, "ACTIVE_JOB"),
        ]
        for node, network, expected in cases:
            self.assertEqual(chat_state.status_state(node, network), expected)
        with tempfile.TemporaryDirectory() as root:
            state = chat_state.app_state(Path(root), {"state": "waiting_for_coordinator"},
                                         {"ready": False}, {"job": {"status": "running"}})
        self.assertEqual(state["status_state"], "NO_COORDINATOR")
        self.assertFalse(state["training"]["available"])

    def test_bad_signature_ui_says_update_desktop(self):
        text = meshlink.friendly_mesh_error("bad signature")
        self.assertIn("coordinator detected but rejected: incompatible signature", text)
        self.assertIn("Update SwarmNet Desktop/dashboard", text)

    def test_static_console_subprocess_scan(self):
        root = HERE.parent
        offenders = []
        for rel in [
            "chat-client/chat_app.py", "chat-client/onefile_main.py", "chat-client/chat_installer.py",
            "swarmnet/swarmnet_core/gpu.py", "swarmnet/swarmnet_core/installer.py",
            "swarmnet/swarmnet_core/node.py", "swarmnet/swarmnet_core/serving.py",
        ]:
            text = (root / rel).read_text()
            lines = text.splitlines()
            for i, line in enumerate(lines):
                if any(x in line for x in ('subprocess.run(["nvidia-smi"', 'subprocess.run(["powershell"',
                                           'subprocess.run(["taskkill"')):
                    window = "\n".join(lines[i:i + 3])
                    if "CREATE_NO_WINDOW" not in window and "hidden" not in window.lower():
                        offenders.append((rel, line.strip()))
        self.assertEqual(offenders, [])
        self.assertIn("STARTF_USESHOWWINDOW", (root / "swarmnet/swarmnet_core/hidden_subprocess.py").read_text())
        self.assertIn("SwarmNetChatSingleInstance", (root / "chat-client/chat_app.py").read_text())
        self.assertIn("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", (root / "chat-client/chat_app.py").read_text())
