import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import chat_app  # noqa: E402


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class TempData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["SWARMNET_CHAT_DATA"] = self.tmp.name
        # Fresh PC: no mesh/swarm.json. One open swarm means Chat still joins.

    def tearDown(self):
        os.environ.pop("SWARMNET_CHAT_DATA", None)
        self.tmp.cleanup()


class ChatPageTests(TempData):
    def test_page_is_served_and_has_no_other_pc_gpu_details(self):
        chat_app.PORTAL_PORT = free_port()
        chat_app.start_portal()
        url = f"http://127.0.0.1:{chat_app.PORTAL_PORT}/"
        for _ in range(50):
            try:
                with urllib.request.urlopen(url, timeout=2) as r:
                    page = r.read().decode()
                break
            except OSError:
                time.sleep(0.05)
        self.assertIn("SwarmNet Chat", page)
        self.assertIn("New chat", page)
        self.assertIn("This PC", page)
        for word in ("VRAM", "utilization", "coordinator", "peer"):
            self.assertNotIn(word, page, word)
        with urllib.request.urlopen(url.rstrip("/") + "/api/status", timeout=5) as r:
            status = json.load(r)
        self.assertFalse(status["model_available"])        # no mesh running in the test


class FakeProc:
    def __init__(self):
        self.returncode = None
        self.pid = 1

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.returncode = -9


class GpuShareTests(TempData):
    def make(self, found="http://192.168.1.206:8470"):
        g = chat_app.GpuShare()
        g.started = []
        g.discover = lambda: found
        def start(coord):
            g.started.append(coord)
            g.node_presence_only = g.presence_only()
            g.proc = FakeProc()
        g.start_node = start
        return g

    def test_presence_node_when_not_installed_for_gpu(self):
        chat_app.save_cfg({"gpu_share": False})
        g = self.make()
        g.step()
        self.assertEqual(len(g.started), 1)       # still registers, presence-only
        self.assertTrue(g.node_presence_only)

    def test_starts_with_found_coordinator_and_remembers_it(self):
        chat_app.save_cfg({"gpu_share": True, "paused": False})
        g = self.make()
        g.step()
        self.assertEqual(g.started, ["http://192.168.1.206:8470"])
        self.assertEqual(chat_app.load_cfg()["coordinator"], "http://192.168.1.206:8470")

    def test_pause_switches_to_presence_and_resume_starts_gpu_again(self):
        chat_app.save_cfg({"gpu_share": True, "paused": False})
        g = self.make()
        g.step()
        proc = g.proc
        cfg = chat_app.load_cfg(); cfg["paused"] = True; chat_app.save_cfg(cfg)
        g.step()
        self.assertIsNotNone(proc.returncode)     # GPU agent stopped
        self.assertTrue(g.node_presence_only)     # presence agent took over
        cfg["paused"] = False; chat_app.save_cfg(cfg)
        g.next_search = 0
        g.step()
        self.assertEqual(len(g.started), 3)
        self.assertFalse(g.node_presence_only)

    def test_starts_on_mesh_when_no_lan_coordinator(self):
        chat_app.save_cfg({"gpu_share": True})
        g = self.make(found="mesh")               # discover() returns mesh off-network
        g.step()
        self.assertEqual(g.started, ["mesh"])     # active node, does not wait hidden
        st = g.status()
        self.assertEqual(st["state"], "waiting_for_coordinator")
        self.assertIn("waiting for a coordinator", st["text"])


class MeshRouteTests(TempData):
    """No dashboard on this network: the app falls back to the one its mesh found over the internet."""

    def discover(self, lan, mesh, saved=""):
        import swarmnet_core.discovery as disc
        chat_app.save_cfg({"gpu_share": True, "coordinator": saved})
        g = chat_app.GpuShare()
        g.mesh_has_coordinator = lambda: mesh
        real = disc.find_coordinators
        disc.find_coordinators = lambda timeout=6.0: lan
        try:
            return g.discover()
        finally:
            disc.find_coordinators = real

    def test_lan_dashboard_wins_over_the_mesh(self):
        self.assertEqual(self.discover(["http://192.168.1.5:8470"], mesh=True), "http://192.168.1.5:8470")

    def test_mesh_used_when_no_lan_dashboard(self):
        self.assertEqual(self.discover([], mesh=True), "mesh")

    def test_nothing_found_still_tries_mesh(self):
        self.assertEqual(self.discover([], mesh=False), "mesh")

    def test_saved_mesh_route_is_not_treated_as_an_address(self):
        self.assertEqual(self.discover([], mesh=True, saved="mesh"), "mesh")

    def test_mesh_route_is_not_remembered_over_a_real_address(self):
        chat_app.save_cfg({"gpu_share": True, "paused": False, "coordinator": "http://192.168.1.5:8470"})
        g = GpuShareTests.make(self, found="mesh")
        g.step()
        self.assertEqual(g.started, ["mesh"])
        self.assertEqual(chat_app.load_cfg()["coordinator"], "http://192.168.1.5:8470")

    def test_node_is_started_with_the_mesh_route_and_the_apps_own_mesh(self):
        chat_app.save_cfg({"gpu_share": True})
        seen = {}

        class P:
            returncode = None

            def poll(self):
                return None

        import subprocess
        real = subprocess.Popen
        subprocess.Popen = lambda cmd, **kw: (seen.update(cmd=cmd, env=kw["env"]), P())[1]
        try:
            chat_app.GpuShare().start_node("mesh")
        finally:
            subprocess.Popen = real
        cmd = seen["cmd"]
        self.assertEqual(cmd[cmd.index("--coordinator") + 1], "mesh")
        self.assertIn("--mesh-link", cmd)
        self.assertEqual(seen["env"]["SWARMNET_MESH_EXTERNAL"], "1")
        self.assertEqual(seen["env"]["SWARMNET_MESH_API"], "http://" + chat_app.MESH_API)
        self.assertEqual(seen["env"]["SWARMNET_NO_CODE_UPDATES"], "1")
        self.assertEqual(seen["env"]["SWARMNET_PRESENCE_ONLY"], "0")

    def test_switches_to_a_dashboard_that_appears_on_the_network(self):
        import swarmnet_core.discovery as disc
        chat_app.save_cfg({"gpu_share": True, "paused": False})
        g = GpuShareTests.make(self, found="mesh")
        g.step()
        g.coordinator = "mesh"
        g.next_search = 0
        real = disc.find_coordinators
        disc.find_coordinators = lambda timeout=6.0: ["http://192.168.1.5:8470"]
        try:
            g.step()
        finally:
            disc.find_coordinators = real
        self.assertIsNone(g.proc)


class SingleInstanceTests(unittest.TestCase):
    def test_second_launch_asks_the_first_to_open(self):
        chat_app.LOCK_PORT = free_port()
        got = []
        sock = chat_app.claim_instance(got.append)
        self.assertIsNotNone(sock)
        self.assertIsNone(chat_app.claim_instance(got.append))   # a second copy can't claim it
        self.assertTrue(chat_app.tell_running("open"))
        for _ in range(50):
            if got:
                break
            time.sleep(0.05)
        self.assertEqual(got, ["open"])
        sock.close()


class InstallerImportTests(unittest.TestCase):
    def test_installer_loads_and_states_gpu_sharing(self):
        import chat_installer
        self.assertIn("shares this PC's spare graphics card", chat_installer.DISCLOSURE)
        self.assertTrue(str(chat_installer.APP).endswith("SwarmNetChat"))


if __name__ == "__main__":
    unittest.main()


class InstallShareTurnsLinkOnTests(unittest.TestCase):
    def test_sharing_the_gpu_turns_the_internet_link_on(self):
        import chat_installer
        from swarmnet_core import meshlink
        with tempfile.TemporaryDirectory() as d:
            old = chat_installer.DATA
            chat_installer.DATA = Path(d)
            try:
                chat_installer.write_config(True)
                self.assertTrue(meshlink.read_internet(Path(d))["link"])
                chat_installer.write_config(False)            # --no-gpu: chat only
                self.assertFalse(meshlink.read_internet(Path(d))["link"])
            finally:
                chat_installer.DATA = old


class FileUploadAndCanvasTests(unittest.TestCase):
    """The chat page reads attached files as plain text and never runs or renders them."""

    @classmethod
    def setUpClass(cls):
        cls.page = (HERE / "chat_page.html").read_text(encoding="utf-8")

    def test_file_size_caps_fit_inside_the_server_body_limit(self):
        from swarmnet_core import portal
        import re
        caps = {k: int(eval(v, {}, {})) for k, v in re.findall(r"(MAX_FILE|MAX_ATTACH|MAX_BODY) = ([\d *]+)[,;]", self.page)}
        self.assertEqual(set(caps), {"MAX_FILE", "MAX_ATTACH", "MAX_BODY"})
        self.assertLess(caps["MAX_FILE"], caps["MAX_ATTACH"])
        self.assertLess(caps["MAX_ATTACH"], caps["MAX_BODY"])
        self.assertLess(caps["MAX_BODY"], portal.MAX_BODY)

    def test_files_are_text_only_and_nothing_is_executed(self):
        import re
        for needle in ("fatal: true", "buf.includes(0)", "only text and code files can be attached"):
            self.assertIn(needle, self.page, needle)
        for bad in ("eval(", "new Function", "insertAdjacentHTML", "document.write", "<iframe", "srcdoc"):
            self.assertNotIn(bad, self.page, bad)
        self.assertEqual(self.page.count("innerHTML"), 1)       # only the constant "New chat" text
        allow = re.search(r"TEXT_EXT = new Set\('([^']*)'", self.page).group(1).split()
        for ext in ("exe", "dll", "msi", "zip", "7z", "iso", "jar", "pdf", "png"):
            self.assertNotIn(ext, allow, ext)

    def test_scripts_download_as_text_and_the_canvas_says_nothing_is_run(self):
        self.assertIn("RUNS.test(fn)) fn += '.txt'", self.page)
        for ext in ("bat", "cmd", "ps1", "vbs", "js", "hta", "reg"):
            self.assertRegex(self.page, r"const RUNS = /[^\n]*\b" + ext + r"\b")
        self.assertIn("nothing here is run", self.page)
        self.assertIn("untrusted data to review as text", self.page)


class FreshInstallNoInviteTests(TempData):
    def test_fresh_pc_is_joined_and_discovers_mesh_without_swarm_json(self):
        self.assertFalse((Path(self.tmp.name) / "mesh" / "swarm.json").exists())
        self.assertTrue(chat_app.GpuShare.joined())
        self.assertTrue(chat_app.GpuShare().enabled())
        import swarmnet_core.discovery as disc
        real = disc.find_coordinators
        disc.find_coordinators = lambda timeout=6.0: []
        try:
            self.assertEqual(chat_app.GpuShare().discover(), "mesh")
        finally:
            disc.find_coordinators = real
        self.assertNotEqual(chat_app.GpuShare().status()["state"], "not_joined")

    def test_mesh_keeper_starts_without_swarm_json(self):
        keeper = chat_app.MeshKeeper()
        exe = Path(self.tmp.name) / "swarmnet-mesh"
        exe.write_text("fake")
        keeper.exe = lambda: exe
        self.assertTrue(keeper.should_start())

    def test_installer_join_never_asks_for_invite(self):
        import chat_installer
        calls = []
        class R:
            returncode = 0
            stdout = ""
            stderr = ""
        old_exe, old_data, old_ask = chat_installer.MESH_EXE, chat_installer.DATA, chat_installer.ask
        exe = Path(self.tmp.name) / "swarmnet-mesh.exe"
        exe.write_text("fake")
        chat_installer.MESH_EXE = exe
        chat_installer.DATA = Path(self.tmp.name)
        chat_installer.ask = lambda *a, **k: (_ for _ in ()).throw(AssertionError("installer asked a question"))
        real_run = chat_installer.subprocess.run
        chat_installer.subprocess.run = lambda cmd, **kw: (calls.append((cmd, kw)), R())[1]
        try:
            chat_installer.join_swarm(None, False)
            chat_installer.join_swarm("swarmnet:old-code", False)
        finally:
            chat_installer.subprocess.run = real_run
            chat_installer.MESH_EXE, chat_installer.DATA, chat_installer.ask = old_exe, old_data, old_ask
        self.assertEqual(calls[0][0], [str(exe), "join"])
        self.assertEqual(calls[1][0], [str(exe), "join", "swarmnet:old-code"])
        self.assertEqual(calls[0][1]["env"]["SWARMNET_HOME"], self.tmp.name)

    def test_no_invite_prompt_in_installer_or_docs(self):
        root = HERE.parent
        texts = {
            "installer": (HERE / "chat_installer.py").read_text(),
            "readme": (root / "README.md").read_text(),
            "chat readme": (HERE / "README.md").read_text(),
            "package readme": (HERE / "package" / "README.txt").read_text(),
            "setup": (HERE / "setup-chat.cmd").read_text(),
            "workflow": (root / ".github" / "workflows" / "chat-ci.yml").read_text(),
        }
        for name, text in texts.items():
            self.assertNotIn("Paste the SwarmNet invite code", text, name)
            self.assertNotIn("paste your SwarmNet invite code", text, name)
            self.assertNotIn("--invite <code>", text, name)


class WindowLaunchTests(TempData):
    def setUp(self):
        super().setUp()
        chat_app._window_proc = None
        chat_app._window_monitor = None

    def tearDown(self):
        chat_app._window_proc = None
        chat_app._window_monitor = None
        super().tearDown()

    def test_window_launch_is_gui_logged_and_ready_checked(self):
        seen = {}
        class P:
            pid = 4321
            returncode = None
            def poll(self): return None
        def fake_popen(cmd, **kw):
            seen.update(cmd=cmd, kw=kw)
            Path(kw["env"]["SWARMNET_CHAT_WINDOW_READY"]).write_text('{"ok": true}')
            return P()
        with mock.patch.object(chat_app.subprocess, "Popen", fake_popen):
            proc = chat_app.open_window()
            chat_app._window_monitor.join(timeout=2)
        self.assertEqual(proc.pid, 4321)
        self.assertTrue(seen["cmd"][-1].endswith("chat_window.py"))
        self.assertNotIn("python.exe", Path(seen["cmd"][0]).name.lower())
        self.assertIsNotNone(seen["kw"]["stdout"])
        self.assertEqual(seen["kw"]["stderr"], chat_app.subprocess.STDOUT)
        self.assertEqual(seen["kw"]["creationflags"] & 0x08000000, 0)  # no CREATE_NO_WINDOW
        self.assertIn("SWARMNET_CHAT_WINDOW_READY", seen["kw"]["env"])
        self.assertIn("window ready", (Path(self.tmp.name) / "logs" / "app.log").read_text())

    def test_window_early_exit_is_surfaced_not_silent(self):
        class P:
            pid = 4322
            returncode = 7
            def poll(self): return 7
        errors = []
        with mock.patch.object(chat_app.subprocess, "Popen", return_value=P()), \
             mock.patch.object(chat_app, "show_window_error", errors.append):
            chat_app.open_window()
            chat_app._window_monitor.join(timeout=2)
        self.assertEqual(len(errors), 1)
        self.assertIn("exited with code 7", errors[0])

    def test_existing_window_is_focused_not_duplicated(self):
        class P:
            pid = 4323
            def poll(self): return None
        chat_app._window_proc = P()
        with mock.patch.object(chat_app.subprocess, "Popen") as popen, \
             mock.patch.object(chat_app, "_focus_window", return_value=True) as focus:
            self.assertIs(chat_app.open_window(), chat_app._window_proc)
        popen.assert_not_called()
        focus.assert_called_once()


class NodeCrashLoopTests(TempData):
    def test_node_exit_reason_is_logged_and_backed_off(self):
        logs = Path(self.tmp.name) / "logs"; logs.mkdir()
        (logs / "node.log").write_text("Traceback (most recent call last):\nRuntimeError: mesh api missing\n")
        g = chat_app.GpuShare()
        g.node_started_at = time.time() - 3
        g.next_search = time.time() + 15
        class P:
            returncode = 1
            def poll(self): return 1
        g.proc = P()
        starts = []
        g.start_node = lambda coord: starts.append(coord)
        g.discover = lambda: "mesh"
        g.step()
        self.assertEqual(starts, [])
        self.assertEqual(g.failures, 1)
        self.assertGreaterEqual(g.next_retry_at, time.time() + 14)
        self.assertIn("mesh api missing", g.last_error)
        app_log = (logs / "app.log").read_text()
        self.assertIn("node agent exited (code 1)", app_log)
        self.assertIn("RuntimeError: mesh api missing", app_log)
        self.assertIn("retrying in", g.status()["text"])
        # A second quick failure backs off further instead of looping every 15s.
        g.next_retry_at = 0; g.next_search = 0; g.proc = P(); g.node_started_at = time.time() - 3
        g.step()
        self.assertEqual(g.failures, 2)
        self.assertGreaterEqual(g.next_retry_at, time.time() + 29)


class UpdateOnLaunchTests(TempData):
    def test_ready_update_applies_on_relaunch(self):
        app = mock.Mock()
        app.updater.view.return_value = {"ready": True, "version": "0.10.3"}
        app.updater.install.return_value = {"version": "0.10.3"}
        app.updater.restart_command.return_value = ["SwarmNetChat.exe"]
        with mock.patch("chat_update.relaunch_later") as relaunch:
            self.assertTrue(chat_app.apply_ready_update_on_launch(app, background=False))
        app.updater.install.assert_called_once()
        app.updater.restart_command.assert_called_once_with(open_window=True)
        relaunch.assert_called_once()
