"""Updates for SwarmNet Chat that roll out by themselves, and wait for the person before restarting.

What it does, and nothing more:
  * every few hours (and shortly after start) it reads ``update.json`` from the latest release of the
    public downloads repo over HTTPS: {version, file, sha256, size, hash};
  * if that version is newer than this one, it downloads the update package named there, and checks its
    SHA-256 against the manifest, its size, and the rules in ``swarmnet_core/updates.py`` (source and
    asset file types only, no executables, no paths outside the app folder);
  * it keeps the checked package on disk and says "ready". Nothing is installed or restarted until
    the person agrees (the chat window and the tray icon both ask);
  * on yes it installs the package over the app folder and restarts the app.

It only ever talks to github.com and the hosts GitHub serves release files from, over HTTPS. It never
takes code from a coordinator or from another PC (SWARMNET_NO_CODE_UPDATES stays on).
Settings, chats, checkpoints, the bundled Python and the built programs (``python/``, ``bin/``,
SwarmNetChat.exe) are not part of an update: a new program of those still needs the zip.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DOWNLOADS_REPO = "meanderpaul/swarmnet-chat"
MANIFEST_URL = f"https://github.com/{DOWNLOADS_REPO}/releases/latest/download/update.json"
ASSET_URL = f"https://github.com/{DOWNLOADS_REPO}/releases/download/v{{version}}/{{file}}"
ALLOWED_HOSTS = ("github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com")
CHECK_EVERY = 6 * 3600
FIRST_CHECK_AFTER = 10
RETRY_AFTER = 1800
MAX_MANIFEST = 16 * 1024
MAX_EXE = 250 * 2**20
VERSION_RE = re.compile(r"^\d+(\.\d+){1,3}$")
FILE_RE = re.compile(r"^SwarmNetChat-update-\d+(\.\d+){1,3}\.zip$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _github_host(host: str | None) -> bool:
    h = (host or "").lower()
    return any(h == a or h.endswith("." + a) for a in ALLOWED_HOSTS)


class _SameSafeHosts(urllib.request.HTTPRedirectHandler):
    """Follow GitHub's redirects, but only to https on GitHub's own hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urllib.parse.urlparse(newurl)
        if u.scheme != "https" or not _github_host(u.hostname):
            raise urllib.error.URLError(f"refusing redirect to {u.hostname}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url: str, limit: int, timeout: float = 30.0) -> bytes:
    u = urllib.parse.urlparse(url)
    if u.scheme != "https" or u.hostname not in ALLOWED_HOSTS:
        raise ValueError("updates only come from GitHub over https")
    opener = urllib.request.build_opener(_SameSafeHosts)
    with opener.open(urllib.request.Request(url, headers={"User-Agent": "SwarmNetChat-updater"}), timeout=timeout) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("update download too large")
    return data


def parse_manifest(raw: bytes, max_package: int) -> dict:
    """The manifest, or ValueError. Every field is checked: it names a file this app is about to download."""
    m = json.loads(raw.decode("utf-8"))
    if not isinstance(m, dict):
        raise ValueError("bad manifest")
    version, file, sha, size = m.get("version"), m.get("file"), m.get("sha256"), m.get("size")
    if not (isinstance(version, str) and VERSION_RE.match(version)):
        raise ValueError("bad version in manifest")
    if not (isinstance(file, str) and FILE_RE.match(file) and file == f"SwarmNetChat-update-{version}.zip"):
        raise ValueError("bad file name in manifest")
    if not (isinstance(sha, str) and SHA_RE.match(sha)):
        raise ValueError("bad checksum in manifest")
    if not (isinstance(size, int) and 0 < size <= max_package):
        raise ValueError("bad size in manifest")
    out = {"version": version, "file": file, "sha256": sha, "size": size}
    # One-file builds use these extra fields. Older zip installs ignore them and
    # keep using the source update package above, so nobody is trapped.
    if any(k in m for k in ("exe_file", "exe_sha256", "exe_size")):
        exe_file, exe_sha, exe_size = m.get("exe_file"), m.get("exe_sha256"), m.get("exe_size")
        if exe_file != "SwarmNetChat.exe":
            raise ValueError("bad exe file name in manifest")
        if not (isinstance(exe_sha, str) and SHA_RE.match(exe_sha)):
            raise ValueError("bad exe checksum in manifest")
        if not (isinstance(exe_size, int) and 0 < exe_size <= MAX_EXE):
            raise ValueError("bad exe size in manifest")
        out.update({"exe_file": exe_file, "exe_sha256": exe_sha, "exe_size": exe_size})
    return out


class Updater(threading.Thread):
    """state: idle | checking | downloading | ready | failed (see ``view()``)."""

    def __init__(self, app_dir: Path, data_dir: Path, log, current_version: str, on_state_change=None):
        super().__init__(daemon=True, name="updater")
        self.app, self.dir, self.log = Path(app_dir), Path(data_dir) / "update", log
        self.current = current_version
        self.state, self.error, self.version = "idle", "", ""
        self.checked_at = 0.0
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.on_state_change = on_state_change
        self._check_lock = threading.Lock()
        from swarmnet_core import updates
        self.updates = updates
        self.frozen = bool(getattr(sys, "frozen", False))
        self.enabled = (self.updates.flavor_of_root(self.app) == self.updates.CHAT_FLAVOR
                        and self.app.name.lower() != "swarmnet"
                        and (self.frozen or ((self.app / "swarmnet_core").is_dir()
                                             and (self.app / "chat_app.py").exists())))
        self._forget_stale()

    # ---- what the page and the tray show
    def view(self) -> dict:
        with self.lock:
            return {"state": self.state, "version": self.version, "current": self.current,
                    "ready": self.state == "ready", "error": self.error if self.state == "failed" else ""}

    def _set(self, state: str, version: str = "", error: str = "") -> None:
        with self.lock:
            changed = (self.state, self.version, self.error) != (state, version or self.version, error)
            self.state, self.error = state, error
            if version:
                self.version = version
        if changed and self.on_state_change is not None:
            try:
                self.on_state_change(self.view())
            except Exception:
                pass

    def check_now(self) -> bool:
        """Wake the updater for a manual check. Returns False if a check/download is already running or ready."""
        if not self.enabled:
            return False
        with self.lock:
            if self.state in ("checking", "downloading", "ready"):
                return False
        self.wake.set()
        return True

    # ---- the staged package
    @property
    def pkg(self) -> Path:
        return self.dir / ("pending.exe" if self.frozen else "pending.zip")

    @property
    def meta(self) -> Path:
        return self.dir / "pending.json"

    def _forget_stale(self) -> None:
        """A staged update this version already has (or is older than) is dropped; a good newer one is kept."""
        try:
            info = json.loads(self.meta.read_text())
            if self.updates.version_tuple(info["version"]) > self.updates.version_tuple(self.current) \
                    and self._staged_ok(info):
                self._set("ready", info["version"])
                return
        except (OSError, ValueError, KeyError):
            pass
        for p in (self.pkg, self.meta):
            try:
                p.unlink()
            except OSError:
                pass

    def _staged_ok(self, info: dict) -> bool:
        """Re-check what is on disk against what it was checked against: nothing changed it since."""
        try:
            data = self.pkg.read_bytes()
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                return False
            if self.frozen:
                return data[:2] == b"MZ"
            return self.updates.inspect_package(data, expected_flavor=self.updates.CHAT_FLAVOR)[1] == info["version"]
        except (OSError, ValueError, KeyError):
            return False

    # ---- check and download
    def check(self) -> str:
        """One round: returns the state it ends in."""
        if not self._check_lock.acquire(blocking=False):
            return self.view()["state"]
        try:
            return self._check_once()
        finally:
            self._check_lock.release()

    def _check_once(self) -> str:
        self.wake.clear()
        if not self.enabled:
            return "idle"
        if self.state == "ready":
            return "ready"
        self._set("checking")
        try:
            m = parse_manifest(fetch(MANIFEST_URL, MAX_MANIFEST), self.updates.MAX_PACKAGE)
            self.checked_at = time.time()
            if self.updates.version_tuple(m["version"]) <= self.updates.version_tuple(self.current):
                self._set("idle")
                return "idle"
            self._set("downloading", m["version"])
            if self.frozen:
                if "exe_file" not in m:
                    raise ValueError("the update has no one-file executable")
                data = fetch(ASSET_URL.format(version=m["version"], file=m["exe_file"]), MAX_EXE)
                if len(data) != m["exe_size"] or hashlib.sha256(data).hexdigest() != m["exe_sha256"] or data[:2] != b"MZ":
                    raise ValueError("the downloaded update doesn't match its checksum")
                version, sha = m["version"], m["exe_sha256"]
            else:
                data = fetch(ASSET_URL.format(version=m["version"], file=m["file"]), self.updates.MAX_PACKAGE)
                if len(data) != m["size"] or hashlib.sha256(data).hexdigest() != m["sha256"]:
                    raise ValueError("the downloaded update doesn't match its checksum")
                _hash, version = self.updates.inspect_package(data, expected_flavor=self.updates.CHAT_FLAVOR)
                if version != m["version"]:
                    raise ValueError("the update isn't the version it says")
                sha = m["sha256"]
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.pkg.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(self.pkg)
            self.meta.write_text(json.dumps({"version": version, "sha256": sha}))
            self._set("ready", version)
            self.log(f"update {version} downloaded and checked; ready to apply on restart or next launch")
            return "ready"
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            self._set("failed", error=f"{type(e).__name__}: {e}"[:200])
            self.log(f"update check failed: {e!r}")
            return "failed"

    def run(self) -> None:
        if not self.enabled:
            self.log("updates are off (this isn't an installed copy of SwarmNet Chat)")
            return
        wait = FIRST_CHECK_AFTER
        while True:
            self.wake.wait(wait)
            self.wake.clear()
            wait = RETRY_AFTER if self.check() == "failed" else CHECK_EVERY

    # ---- install (only ever called after the person said yes)
    def install(self) -> dict:
        info = json.loads(self.meta.read_text())
        if not self._staged_ok(info):
            raise ValueError("the downloaded update is missing or changed")
        if self.frozen:
            staged = self.app / "SwarmNetChat.update-staged.exe"
            tmp = staged.with_suffix(".tmp.exe")
            tmp.write_bytes(self.pkg.read_bytes())
            tmp.replace(staged)
            self.log(f"staged one-file update {info['version']}")
            return {"version": info["version"], "changed": [staged.name]}
        result = self.updates.install_package(self.pkg.read_bytes(), root=self.app,
                                              expected_flavor=self.updates.CHAT_FLAVOR)
        for p in (self.pkg, self.meta):
            p.unlink(missing_ok=True)
        self.log(f"installed {result['version']}: {len(result['changed'])} files changed")
        return result

    def restart_command(self, open_window: bool = False) -> list[str]:
        if self.frozen:
            staged = self.app / "SwarmNetChat.update-staged.exe"
            if staged.exists():
                cmd = [str(staged), "--apply-update", str(self.app / "SwarmNetChat.exe")]
                return cmd + (["--open"] if open_window else [])
            return [sys.executable] + ([] if open_window else ["--background"])
        return [sys.executable, str(self.app / "chat_app.py")] + ([] if open_window else ["--background"])


def relaunch_later(cmd: list[str], cwd: Path, delay: float = 4.0) -> None:
    """Start the app again once this process has let go of its single-instance port."""
    if getattr(sys, "frozen", False):
        # The staged executable waits, replaces the installed copy, and relaunches it.
        subprocess.Popen(cmd, cwd=str(cwd), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
                         creationflags=0x00000008 | 0x00000200 if sys.platform == "win32" else 0)
        return
    code = ("import subprocess,sys,time\ntime.sleep(%r)\nsubprocess.Popen(%r, cwd=%r, close_fds=True%s)"
            % (delay, cmd, str(cwd), ", creationflags=0x00000008|0x00000200" if sys.platform == "win32" else ""))
    subprocess.Popen([sys.executable, "-c", code], cwd=str(cwd), stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True,
                     creationflags=0x00000008 | 0x00000200 if sys.platform == "win32" else 0)
