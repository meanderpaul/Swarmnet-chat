import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "chat-client"))
sys.path.insert(0, str(ROOT / "swarmnet"))
import chat_update  # noqa: E402
import onefile_main  # noqa: E402
from swarmnet_core.fsutil import atomic_write_text  # noqa: E402
from swarmnet_core.gpu import NoGpuMonitor, make_monitor  # noqa: E402
from swarmnet_core import updates  # noqa: E402


class OneFileTests(unittest.TestCase):
    def test_manifest_keeps_zip_for_old_installs_and_exe_for_onefile(self):
        exe = b"MZ" + b"x" * 100
        m = {"version": "0.10.2", "file": "SwarmNetChat-update-0.10.2.zip",
             "sha256": "a" * 64, "size": 1000, "exe_file": "SwarmNetChat.exe",
             "exe_sha256": hashlib.sha256(exe).hexdigest(), "exe_size": len(exe)}
        parsed = chat_update.parse_manifest(json.dumps(m).encode(), updates.MAX_PACKAGE)
        self.assertEqual(parsed["file"], "SwarmNetChat-update-0.10.2.zip")
        self.assertEqual(parsed["exe_file"], "SwarmNetChat.exe")
        bad = dict(m, exe_file="../SwarmNetChat.exe")
        with self.assertRaises(ValueError):
            chat_update.parse_manifest(json.dumps(bad).encode(), updates.MAX_PACKAGE)

    def test_extract_runtime_writes_only_install_side_files(self):
        with tempfile.TemporaryDirectory() as d:
            app = Path(d) / "SwarmNetChat"
            with mock.patch.object(onefile_main, "RESOURCE", ROOT / "swarmnet"):
                # Source tree has assets/requirements but no built mesh; flavor still writes.
                onefile_main.extract_runtime(app)
            self.assertEqual((app / "build-flavor.txt").read_text().strip(), "chat")
            self.assertTrue((app / "assets" / "swarmnet.ico").exists())
            self.assertFalse((app / "swarmnet_core" / "coordinator.py").exists())

    def test_quit_command_does_not_extract_runtime(self):
        with mock.patch.object(onefile_main, "quit_running", return_value=0) as quit_running, \
             mock.patch.object(onefile_main, "extract_runtime") as extract:
            self.assertEqual(onefile_main.main(["--quit"]), 0)
        quit_running.assert_called_once_with()
        extract.assert_not_called()

    def test_extract_runtime_keeps_locked_running_mesh(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            resource = root / "resource"
            app = root / "app"
            (resource / "bin").mkdir(parents=True)
            (resource / "assets").mkdir()
            (resource / "bin" / "swarmnet-mesh.exe").write_bytes(b"new mesh")
            (app / "bin").mkdir(parents=True)
            (app / "bin" / "swarmnet-mesh.exe").write_bytes(b"old mesh")
            real_copy = onefile_main.shutil.copy2
            def locked(src, dst):
                if str(dst).endswith("swarmnet-mesh.exe"):
                    raise PermissionError("running")
                return real_copy(src, dst)
            with mock.patch.object(onefile_main, "RESOURCE", resource), \
                 mock.patch.object(onefile_main.shutil, "copy2", side_effect=locked):
                onefile_main.extract_runtime(app)
            self.assertEqual((app / "bin" / "swarmnet-mesh.exe").read_bytes(), b"old mesh")

    def test_node_fsutil_dependency_is_packaged(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "identity.json"
            atomic_write_text(path, '{"ok": true}')
            self.assertEqual(path.read_text(), '{"ok": true}')
        self.assertTrue((ROOT / "swarmnet" / "swarmnet_core" / "fsutil.py").exists())

    def test_missing_gpu_is_presence_only_not_a_crash(self):
        with mock.patch("swarmnet_core.gpu.NvmlMonitor", side_effect=RuntimeError("none")), \
             mock.patch("swarmnet_core.gpu.shutil.which", return_value=None), \
             mock.patch("swarmnet_core.gpu.AmdSmiMonitor", side_effect=RuntimeError("none")), \
             mock.patch("swarmnet_core.gpu.WindowsAmdMonitor", side_effect=RuntimeError("none")):
            monitor = make_monitor(allow_missing=True)
        self.assertIsInstance(monitor, NoGpuMonitor)
        self.assertIsNone(monitor.read())

    def test_spec_is_onefile_and_excludes_desktop(self):
        spec = (ROOT / "chat-client" / "SwarmNetChat.spec").read_text()
        self.assertIn("a.binaries", spec)
        self.assertIn("a.datas", spec)
        self.assertIn("swarmnet-mesh.exe", spec)
        self.assertIn("swarmnet_core.coordinator", spec)
        self.assertIn("swarmnet_core.panel", spec)
        self.assertNotIn("COLLECT", spec)


if __name__ == "__main__":
    unittest.main()
