import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import chat_app  # noqa: E402
import chat_update  # noqa: E402


class TrayUpdateTests(unittest.TestCase):
    def test_labels_for_every_state(self):
        cases = {
            "idle": "Check for updates",
            "checking": "Checking for updates",
            "downloading": "Downloading update 0.10.3",
            "ready": "Restart to update to 0.10.3",
            "failed": "Retry update check",
        }
        for state, label in cases.items():
            with self.subTest(state=state):
                self.assertEqual(
                    chat_app.App.update_menu_label({"state": state, "version": "0.10.3"}),
                    label,
                )

    def test_state_change_refreshes_tray_menu(self):
        app = chat_app.App.__new__(chat_app.App)
        app.icon = mock.Mock()
        app._updater_state_changed({"state": "ready", "version": "0.10.3"})
        app.icon.update_menu.assert_called_once_with()

    def test_menu_action_checks_restarts_and_ignores_busy_states(self):
        app = chat_app.App.__new__(chat_app.App)
        app.icon = mock.Mock()
        app.updater = mock.Mock()
        app.update_restart = mock.Mock(return_value={"ok": True})

        app.updater.view.return_value = {"state": "idle"}
        app.updater.check_now.return_value = True
        self.assertTrue(app.update_menu_action())
        app.updater.check_now.assert_called_once_with()

        app.updater.view.return_value = {"state": "failed"}
        self.assertTrue(app.update_menu_action())
        self.assertEqual(app.updater.check_now.call_count, 2)

        for state in ("checking", "downloading"):
            app.updater.view.return_value = {"state": state}
            self.assertFalse(app.update_menu_action())
        self.assertEqual(app.updater.check_now.call_count, 2)

        app.updater.view.return_value = {"state": "ready", "version": "0.10.3"}
        self.assertEqual(app.update_menu_action(), {"ok": True})
        app.update_restart.assert_called_once_with()

    def test_tray_item_is_always_visible_in_source(self):
        source = (HERE / "chat_app.py").read_text()
        self.assertIn("self.update_menu_label(self.updater.view())", source)
        self.assertNotIn('visible=lambda _: self.updater.view()["ready"]', source)


class StaleUpdaterCompatibilityTests(unittest.TestCase):
    def test_old_updater_without_on_state_change_still_starts(self):
        class OldUpdater:
            def __init__(self, app_dir, data_dir, log, current_version):
                self.args = (app_dir, data_dir, current_version)
                self.on_state_change = None

        fake = types.ModuleType("chat_update")
        fake.Updater = OldUpdater
        callback = object()
        with mock.patch.dict(sys.modules, {"chat_update": fake}), \
             mock.patch.object(chat_app, "log"):
            updater = chat_app.make_updater(callback)
        self.assertIsInstance(updater, OldUpdater)
        self.assertIs(updater.on_state_change, callback)


class ManualCheckTests(unittest.TestCase):
    def make_updater(self, root):
        app = Path(root) / "app"
        (app / "swarmnet_core").mkdir(parents=True)
        (app / "swarmnet_core" / "__init__.py").write_text('__version__ = "0.10.2"\n')
        (app / "chat_app.py").write_text("# old\n")
        (app / "build-flavor.txt").write_text("chat\n")
        return chat_update.Updater(app, Path(root) / "data", lambda _m: None, "0.10.2")

    def test_check_now_wakes_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as root:
            updater = self.make_updater(root)
            self.assertTrue(updater.enabled)
            self.assertTrue(updater.check_now())
            self.assertTrue(updater.wake.is_set())
            for state in ("checking", "downloading", "ready"):
                updater._set(state, "0.10.3")
                self.assertFalse(updater.check_now(), state)

    def test_state_callback_fires_on_transitions(self):
        with tempfile.TemporaryDirectory() as root:
            seen = []
            updater = self.make_updater(root)
            updater.on_state_change = seen.append
            updater._set("checking")
            updater._set("downloading", "0.10.3")
            updater._set("ready", "0.10.3")
            self.assertEqual([v["state"] for v in seen], ["checking", "downloading", "ready"])

    def test_concurrent_check_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            updater = self.make_updater(root)
            started = threading.Event()
            release = threading.Event()

            def slow_check():
                started.set()
                release.wait(5)
                return "idle"

            updater._check_once = slow_check
            worker = threading.Thread(target=updater.check)
            worker.start()
            self.assertTrue(started.wait(5))
            self.assertEqual(updater.check(), "idle")
            release.set()
            worker.join(5)
            self.assertFalse(worker.is_alive())


class InstallerScriptTests(unittest.TestCase):
    def test_install_and_uninstall_prefer_exe_and_guard_python(self):
        install = (HERE / "package" / "Install SwarmNet Chat.cmd").read_text()
        uninstall = (HERE / "package" / "Uninstall SwarmNet Chat.cmd").read_text()
        self.assertIn('if exist "%HERE%SwarmNetChat.exe"', install)
        self.assertIn('"%HERE%SwarmNetChat.exe" --install %*', install)
        self.assertIn('"%HERE%SwarmNetChat.exe" --uninstall %*', uninstall)
        for text in (install, uninstall):
            self.assertIn('if exist "%HERE%python\\python.exe" if exist "%HERE%chat_installer.py"', text)
            self.assertIn("Download SwarmNetChat.exe", text)
            self.assertLess(text.index("SwarmNetChat.exe"), text.index("python\\python.exe"))

    def test_package_readme_names_exe_primary_and_zip_fallback(self):
        readme = (HERE / "package" / "README.txt").read_text()
        self.assertIn("Primary install: download SwarmNetChat.exe", readme)
        self.assertIn("This zip is only a fallback", readme)
        self.assertIn("keeps data and conversations", readme)


if __name__ == "__main__":
    unittest.main()
