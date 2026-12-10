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
        with mock.patch.object(gpu.os, "name", "nt"), \
             mock.patch.object(gpu.subprocess, "CREATE_NO_WINDOW", 0x08000000, create=True):
            self.assertEqual(gpu._hidden_kwargs(), {"creationflags": 0x08000000})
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
        self.assertEqual(Node.heartbeat_backoff(1), 4.0)
        self.assertEqual(Node.heartbeat_backoff(2), 8.0)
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
        self.assertIn("incompatible swarm keys or versions", text)
        self.assertIn("Update both", text)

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


if __name__ == "__main__":
    unittest.main()
