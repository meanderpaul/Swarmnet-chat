"""SwarmNet Chat's self-update: what it will download, what it refuses, and that nothing is installed
until the person agrees."""

import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import chat_app  # noqa: E402  (puts the SwarmNet code on the path)
import chat_update  # noqa: E402
import make_update  # noqa: E402
from swarmnet_core import updates  # noqa: E402
from swarmnet_core.portal import Portal, PortalConfig, make_handler  # noqa: E402


def free_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_app(root: Path, version: str, marker="old") -> Path:
    (root / "swarmnet_core").mkdir(parents=True, exist_ok=True)
    (root / "swarmnet_core" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    (root / "swarmnet.py").write_text("# cli\n")
    (root / "chat_app.py").write_text(f"# {marker}\n")
    (root / "chat_page.html").write_text(f"<p>{marker}</p>")
    return root


def package(version: str, extra: dict | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("swarmnet_core/__init__.py", f'__version__ = "{version}"\n')
        z.writestr("swarmnet.py", "# cli\n")
        z.writestr("chat_app.py", "# new\n")
        z.writestr("chat_page.html", "<p>new</p>")
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return buf.getvalue()


def manifest_for(data: bytes, version: str, **over) -> dict:
    m = {"version": version, "file": f"SwarmNetChat-update-{version}.zip",
         "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    m.update(over)
    return m


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = make_app(Path(self.tmp.name) / "app", "0.9.15")
        self.data = Path(self.tmp.name) / "data"
        self.logs = []
        self.up = self.updater()

    def tearDown(self):
        self.tmp.cleanup()

    def updater(self):
        return chat_update.Updater(self.app, self.data, self.logs.append, "0.9.15")

    def serve(self, manifest, data):
        """Make fetch() answer like GitHub: the manifest URL, then the asset URL."""
        def fake(url, limit, timeout=30.0):
            if url == chat_update.MANIFEST_URL:
                return json.dumps(manifest).encode()
            self.asked = url
            return data
        return mock.patch.object(chat_update, "fetch", fake)


class ManifestTests(unittest.TestCase):
    ok = {"version": "0.9.16", "file": "SwarmNetChat-update-0.9.16.zip", "sha256": "a" * 64, "size": 1000}

    def parse(self, **over):
        m = dict(self.ok, **over)
        return chat_update.parse_manifest(json.dumps(m).encode(), updates.MAX_PACKAGE)

    def test_a_good_manifest(self):
        self.assertEqual(self.parse()["version"], "0.9.16")

    def test_every_field_is_checked(self):
        for bad in ({"version": "0.9.16; rm"}, {"version": "../1"}, {"file": "evil.zip"},
                    {"file": "../SwarmNetChat-update-0.9.16.zip"}, {"file": "SwarmNetChat-update-0.9.17.zip"},
                    {"sha256": "xyz"}, {"sha256": "A" * 64}, {"size": 0}, {"size": updates.MAX_PACKAGE + 1},
                    {"size": "10"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(**bad)

    def test_not_a_dictionary(self):
        with self.assertRaises(ValueError):
            chat_update.parse_manifest(b"[1,2]", 100)


class FetchRulesTests(unittest.TestCase):
    def test_only_github_over_https(self):
        for url in ("http://github.com/x", "https://evil.example/x", "https://github.com.evil.example/x",
                    "file:///etc/passwd", "ftp://github.com/x"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                chat_update.fetch(url, 100)

    def test_redirects_stay_on_githubs_hosts_and_https(self):
        h = chat_update._SameSafeHosts()
        req = urllib.request.Request("https://github.com/a")
        for bad in ("https://evil.example/a", "http://objects.githubusercontent.com/a",
                    "https://objects.githubusercontent.com.evil.example/a", "https://evilgithub.com/a",
                    "https://notobjects.githubusercontent.com/a"):
            with self.subTest(bad=bad), self.assertRaises(urllib.error.URLError):
                h.redirect_request(req, None, 302, "Found", {}, bad)
        self.assertIsNotNone(h.redirect_request(req, None, 302, "Found", {}, "https://objects.githubusercontent.com/a"))

    def test_too_large_is_refused(self):
        class R(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): pass
        with mock.patch.object(urllib.request.OpenerDirector, "open", lambda *a, **k: R(b"x" * 50)):
            with self.assertRaises(ValueError):
                chat_update.fetch("https://github.com/a", 10)


class CheckTests(Env):
    def test_a_newer_good_update_is_downloaded_and_waits(self):
        data = package("0.9.16")
        with self.serve(manifest_for(data, "0.9.16"), data):
            self.assertEqual(self.up.check(), "ready")
        self.assertIn("releases/download/v0.9.16/SwarmNetChat-update-0.9.16.zip", self.asked)
        self.assertEqual(self.up.view()["version"], "0.9.16")
        self.assertTrue(self.up.view()["ready"])
        self.assertEqual((self.app / "chat_app.py").read_text(), "# old\n")      # nothing installed yet

    def test_same_or_older_version_is_ignored(self):
        for v in ("0.9.15", "0.9.14"):
            data = package(v)
            with self.serve(manifest_for(data, v), data):
                self.assertEqual(self.up.check(), "idle")
        self.assertFalse(self.up.pkg.exists())

    def test_wrong_checksum_is_refused(self):
        data = package("0.9.16")
        with self.serve(manifest_for(data, "0.9.16", sha256="b" * 64), data):
            self.assertEqual(self.up.check(), "failed")
        self.assertFalse(self.up.pkg.exists())
        self.assertIn("checksum", self.up.view()["error"])

    def test_wrong_size_is_refused(self):
        data = package("0.9.16")
        with self.serve(manifest_for(data, "0.9.16", size=len(data) + 1), data):
            self.assertEqual(self.up.check(), "failed")

    def test_a_package_that_says_a_different_version_is_refused(self):
        data = package("0.9.12")                      # an old package passed off as the new one
        with self.serve(manifest_for(data, "0.9.16"), data):
            self.assertEqual(self.up.check(), "failed")
        self.assertFalse(self.up.pkg.exists())

    def test_programs_and_paths_outside_the_folder_are_refused(self):
        for extra in ({"bin/swarmnet-mesh.exe": "MZ"}, {"evil.dll": "MZ"}, {"../outside.py": "x"},
                      {"/abs.py": "x"}, {"run.bat": "x"}):
            data = package("0.9.16", extra)
            with self.subTest(extra=list(extra)), self.serve(manifest_for(data, "0.9.16"), data):
                self.assertEqual(self.up.check(), "failed")
                self.assertFalse(self.up.pkg.exists())

    def test_network_trouble_is_a_failure_not_a_crash(self):
        with mock.patch.object(chat_update, "fetch", side_effect=urllib.error.URLError("offline")):
            self.assertEqual(self.up.check(), "failed")
        self.assertEqual(self.up.view()["state"], "failed")

    def test_does_nothing_where_it_is_not_an_installed_copy(self):
        bare = chat_update.Updater(Path(self.tmp.name) / "repo", self.data, self.logs.append, "0.9.15")
        self.assertFalse(bare.enabled)
        with mock.patch.object(chat_update, "fetch", side_effect=AssertionError("must not fetch")):
            self.assertEqual(bare.check(), "idle")


class StagedTests(Env):
    def stage(self, version="0.9.16"):
        data = package(version)
        with self.serve(manifest_for(data, version), data):
            self.up.check()
        return data

    def test_a_staged_update_is_remembered_across_restarts(self):
        self.stage()
        again = self.updater()
        self.assertTrue(again.view()["ready"])
        self.assertEqual(again.view()["version"], "0.9.16")

    def test_a_staged_update_that_was_changed_on_disk_is_dropped(self):
        self.stage()
        self.up.pkg.write_bytes(package("0.9.16", {"extra.py": "# sneaked in"}))
        self.assertFalse(self.updater().view()["ready"])
        self.assertFalse(self.up.pkg.exists())

    def test_a_staged_update_the_app_already_has_is_dropped(self):
        self.stage("0.9.16")
        newer = chat_update.Updater(self.app, self.data, self.logs.append, "0.9.16")
        self.assertFalse(newer.view()["ready"])

    def test_install_changes_only_what_the_package_has(self):
        (self.app / "python").mkdir()
        (self.app / "python" / "python.exe").write_text("keep")
        (self.app / "SwarmNetChat.exe").write_text("keep")
        self.stage()
        r = self.up.install()
        self.assertEqual(r["version"], "0.9.16")
        self.assertEqual((self.app / "chat_app.py").read_text(), "# new\n")
        self.assertEqual((self.app / "python" / "python.exe").read_text(), "keep")
        self.assertEqual((self.app / "SwarmNetChat.exe").read_text(), "keep")
        self.assertFalse(self.up.pkg.exists())

    def test_install_refuses_a_package_changed_after_checking(self):
        self.stage()
        self.up.pkg.write_bytes(package("0.9.16", {"extra.py": "x"}))
        with self.assertRaises(ValueError):
            self.up.install()
        self.assertEqual((self.app / "chat_app.py").read_text(), "# old\n")

    def test_restart_runs_the_installed_app_in_the_background(self):
        cmd = self.up.restart_command()
        self.assertEqual(cmd[1:], [str(self.app / "chat_app.py"), "--background"])


class AppAsksFirstTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app_dir = make_app(Path(self.tmp.name) / "app", "0.9.15")
        import os
        os.environ["SWARMNET_CHAT_DATA"] = str(Path(self.tmp.name) / "data")
        self.app = chat_app.App.__new__(chat_app.App)
        self.app.updater = chat_update.Updater(self.app_dir, Path(self.tmp.name) / "data", lambda m: None, "0.9.15")

    def tearDown(self):
        self.tmp.cleanup()

    def test_restart_without_a_ready_update_does_nothing(self):
        with mock.patch.object(chat_update, "relaunch_later") as relaunch:
            self.assertFalse(self.app.update_restart({})["ok"])
        relaunch.assert_not_called()
        self.assertEqual((self.app_dir / "chat_app.py").read_text(), "# old\n")

    def test_restart_installs_then_relaunches_and_quits(self):
        data = package("0.9.16")
        with mock.patch.object(chat_update, "fetch", lambda url, limit, timeout=30.0:
                               json.dumps(manifest_for(data, "0.9.16")).encode() if url == chat_update.MANIFEST_URL else data):
            self.app.updater.check()
        with mock.patch.object(chat_update, "relaunch_later") as relaunch, \
             mock.patch.object(chat_app.threading, "Timer") as timer:
            self.assertTrue(self.app.update_restart({})["ok"])
        relaunch.assert_called_once()
        timer.assert_called_once()
        self.assertEqual((self.app_dir / "chat_app.py").read_text(), "# new\n")


class PageEndpointTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        cfg = PortalConfig(app_get={"/api/app/update": lambda: {"ready": True, "version": "9"}},
                           app_post={"/api/app/update/restart": lambda b: self.calls.append(b) or {"ok": True}})
        self.port = free_port()
        self.srv = ThreadingHTTPServer(("127.0.0.1", self.port), make_handler(Portal(cfg)))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def req(self, path, method="GET", body=None, ctype="application/json", headers=None):
        h = {"Content-Type": ctype, **(headers or {})}
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method,
                                   data=None if body is None else json.dumps(body).encode(), headers=h)
        try:
            with urllib.request.urlopen(r, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_the_page_can_read_and_restart(self):
        self.assertEqual(self.req("/api/app/update"), (200, {"ready": True, "version": "9"}))
        self.assertEqual(self.req("/api/app/update/restart", "POST", {}), (200, {"ok": True}))
        self.assertEqual(self.calls, [{}])

    def test_a_website_cannot_trigger_it(self):
        self.assertEqual(self.req("/api/app/update/restart", "POST", {}, headers={"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.req("/api/app/update/restart", "POST", {}, headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.req("/api/app/update/restart", "POST", {}, ctype="text/plain")[0], 415)
        self.assertEqual(self.calls, [])

    def test_without_the_hooks_the_paths_do_not_exist(self):
        bare = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Portal(PortalConfig())))
        threading.Thread(target=bare.serve_forever, daemon=True).start()
        try:
            r = urllib.request.Request(f"http://127.0.0.1:{bare.server_address[1]}/api/app/update")
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(r, timeout=5)
            self.assertEqual(cm.exception.code, 404)
        finally:
            bare.shutdown()
            bare.server_close()


class MakeUpdateTests(unittest.TestCase):
    def test_the_package_ci_builds_passes_the_apps_own_rules(self):
        with tempfile.TemporaryDirectory() as d:
            chat = make_app(Path(d) / "SwarmNetChat", "0.9.16")
            for rel, content in (("python/python.exe", "x"), ("python/Lib/os.py", "x"), ("bin/swarmnet-mesh.exe", "x"),
                                 ("SwarmNetChat.exe", "x"), ("data/chat.json", "{}"), ("assets/swarmnet.png", "png"),
                                 ("Install SwarmNet Chat.cmd", "@echo off")):
                p = chat / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content)
            m = make_update.build(chat, Path(d) / "out")
            data = (Path(d) / "out" / m["file"]).read_bytes()
            names = zipfile.ZipFile(io.BytesIO(data)).namelist()
            self.assertNotIn("SwarmNetChat.exe", names)
            self.assertFalse([n for n in names if n.startswith(("python/", "bin/", "data/"))])
            self.assertIn("chat_app.py", names)
            self.assertIn("assets/swarmnet.png", names)
            self.assertEqual(m["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(chat_update.parse_manifest((Path(d) / "out" / "update.json").read_bytes(),
                                                        updates.MAX_PACKAGE)["version"], "0.9.16")


if __name__ == "__main__":
    unittest.main()
