import hashlib
import inspect
import json
import os
import sys
import tempfile
import types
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

    def test_extract_runtime_quarantines_stale_program_files_and_preserves_data(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            resource = root / "resource"
            app = root / "app"
            (resource / "bin").mkdir(parents=True)
            (resource / "assets").mkdir()
            (resource / "bin" / "swarmnet-mesh.exe").write_bytes(b"mesh")
            (resource / "assets" / "swarmnet.ico").write_bytes(b"icon")
            (app / "data" / "checkpoints").mkdir(parents=True)
            (app / "swarmnet_core" / "trainer").mkdir(parents=True)
            (app / "__pycache__").mkdir()
            stale = {
                "chat_app.py": "# stale app",
                "chat_update.py": "class Updater:\n    def __init__(self, app_dir, data_dir, log, version): pass\n",
                "onefile_main.py": "# stale onefile",
                "swarmnet.py": "# stale swarmnet",
                "swarmnet_core/__init__.py": "# stale core",
                "swarmnet_core/dashboard.html": "desktop",
                "swarmnet_core/coordinator.py": "# desktop",
                "swarmnet_core/panel.py": "# desktop",
                "__pycache__/chat_update.cpython-312.pyc": "stale bytecode",
            }
            for rel, text in stale.items():
                path = app / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            preserved = {
                "data/chat.json": '{"gpu_share":false,"paused":true}',
                "data/conversations.json": '[{"id":"keep-me"}]',
                "data/identity.json": '{"peer":"keep"}',
                "data/enrollment.json": '{"enrolled":true}',
                "data/checkpoints/adapter.json": '{"step":3}',
                "keep.txt": "user file",
                "gpu-libs/keep.txt": "gpu library",
            }
            for rel, text in preserved.items():
                path = app / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            with mock.patch.object(onefile_main, "RESOURCE", resource):
                cleanup = onefile_main.extract_runtime(app)
            for rel in stale:
                self.assertFalse((app / rel).exists(), rel)
            for rel, text in preserved.items():
                self.assertEqual((app / rel).read_text(), text, rel)
            self.assertIn("chat_update.py", cleanup["moved"])
            self.assertIn("swarmnet_core", cleanup["moved"])
            quarantine = Path(cleanup["quarantine"])
            self.assertIn("class Updater", (quarantine / "chat_update.py").read_text())
            manifest = json.loads((quarantine / "manifest.json").read_text())
            self.assertIn("chat_update.py", manifest["moved"])
            self.assertEqual((app / "build-flavor.txt").read_text().strip(), "chat")

    def test_extract_runtime_rolls_back_quarantine_on_copy_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            resource = root / "resource"
            app = root / "app"
            (resource / "assets").mkdir(parents=True)
            (resource / "assets" / "swarmnet.ico").write_bytes(b"icon")
            app.mkdir()
            (app / "chat_update.py").write_text("# stale but rollback target")
            with mock.patch.object(onefile_main, "RESOURCE", resource), \
                 mock.patch.object(onefile_main, "_copy_runtime_file", side_effect=OSError("copy failed")):
                with self.assertRaises(OSError):
                    onefile_main.extract_runtime(app)
            self.assertEqual((app / "chat_update.py").read_text(), "# stale but rollback target")

    def test_import_isolation_removes_install_cwd_and_fallback_stale_roots(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            resource = root / "resource"
            app = root / "app"
            fallback = root / "fallback"
            for path in (resource, app, fallback):
                path.mkdir()
            (app / "chat_update.py").write_text("# stale install")
            (fallback / "chat_update.py").write_text("# stale fallback")
            (fallback / "swarmnet_core").mkdir()
            stale_module = types.ModuleType("chat_update")
            stale_module.__file__ = str(app / "chat_update.py")
            old_path = list(sys.path)
            old_module = sys.modules.get("chat_update")
            old_cwd = Path.cwd()
            try:
                os.chdir(fallback)
                sys.path[:] = [str(fallback), str(app), str(resource), str(ROOT / "chat-client")]
                sys.modules["chat_update"] = stale_module
                with mock.patch.object(onefile_main, "RESOURCE", resource), \
                     mock.patch.object(onefile_main, "FROZEN", True):
                    onefile_main.isolate_bundled_imports(app)
                self.assertEqual(sys.path[0], str(resource.resolve()))
                self.assertNotIn(str(app), sys.path)
                self.assertNotIn(str(fallback), sys.path)
                self.assertNotIn("chat_update", sys.modules)
            finally:
                os.chdir(old_cwd)
                sys.path[:] = old_path
                if old_module is not None:
                    sys.modules["chat_update"] = old_module
                else:
                    sys.modules.pop("chat_update", None)

    def test_bundled_updater_signature_accepts_on_state_change(self):
        self.assertIn("on_state_change", inspect.signature(chat_update.Updater).parameters)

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
