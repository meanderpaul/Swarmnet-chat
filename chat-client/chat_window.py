"""PyQt web-view SwarmNet Chat window.

The window is a native PyQt6 shell around QWebEngineView. Qt WebEngine is
bundled Chromium through Qt. It is not Microsoft Edge, not WebView2, and it
does not use a Microsoft account or Microsoft data-collection agreement.

Only the local SwarmNet Chat service on 127.0.0.1:8481 may load. External
navigation, popups, and downloads are blocked by the page object below.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import urlparse

BASE = "http://127.0.0.1:8481"
APP = Path(os.environ.get("SWARMNET_CHAT_APP_DIR") or (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent))
RESOURCE = Path(getattr(sys, "_MEIPASS", APP))
DATA = Path(os.environ.get("SWARMNET_CHAT_DATA") or APP / "data")


def log_window(message: str) -> None:
    try:
        path = DATA / "logs" / "window.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
    except OSError:
        pass
    try:
        print(message, flush=True)
    except Exception:
        pass


def is_local_chat_url(url: str) -> bool:
    try:
        parsed = urlparse(str(url))
    except Exception:
        return False
    if parsed.scheme == "about" and parsed.path in ("", "blank"):
        return True
    return parsed.scheme == "http" and parsed.hostname == "127.0.0.1" and parsed.port == 8481


def show_startup_error(detail: str) -> None:
    log_window("window startup failed: " + detail.replace("\n", " | "))
    message = "SwarmNet Chat could not open its window.\n\n" + detail + "\n\nDetails were saved to:\n" + str(DATA / "logs" / "window.log")
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "SwarmNet Chat", 0x10)
            return
        except Exception:
            log_window(traceback.format_exc())


def _write_ready(payload: dict) -> None:
    ready = os.environ.get("SWARMNET_CHAT_WINDOW_READY")
    if ready:
        try:
            path = Path(ready)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            log_window(traceback.format_exc())
    log_window("window ready " + json.dumps(payload))


def main(smoke: bool = False) -> int:
    try:
        os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--disable-features=Translate --no-first-run")
        from PyQt6.QtCore import QTimer, QUrl, Qt
        from PyQt6.QtGui import QIcon
        from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile, QWebEngineSettings
        from PyQt6.QtWebEngineWidgets import QWebEngineView
        from PyQt6.QtWidgets import QApplication, QMainWindow

        class LocalOnlyPage(QWebEnginePage):
            def acceptNavigationRequest(self, url, nav_type, is_main_frame):
                allowed = is_local_chat_url(url.toString())
                if not allowed:
                    log_window(f"blocked external navigation: {url.toString()[:200]}")
                return allowed

            def createWindow(self, _window_type):
                log_window("blocked web popup")
                return None

        app = QApplication.instance() or QApplication(sys.argv)
        app.setApplicationName("SwarmNet Chat")
        app.setOrganizationName("Wildland")
        app.setApplicationVersion("0.11.0")

        profile_dir = DATA / "qtwebengine"
        profile_dir.mkdir(parents=True, exist_ok=True)
        profile = QWebEngineProfile("SwarmNetChat", app)
        profile.setPersistentStoragePath(str(profile_dir / "storage"))
        profile.setCachePath(str(profile_dir / "cache"))
        profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.NoCache)
        profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)
        try:
            profile.downloadRequested.connect(lambda download: (log_window("blocked web download"), download.cancel()))
        except Exception:
            log_window("could not install download blocker: " + traceback.format_exc(limit=2))

        page = LocalOnlyPage(profile, app)
        settings = page.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalStorageEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.PluginsEnabled, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, False)

        view = QWebEngineView()
        view.setPage(page)
        view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

        window = QMainWindow()
        window.setWindowTitle("SwarmNet Chat 0.11.0")
        window.resize(1080, 760)
        window.setMinimumSize(720, 520)
        icon = RESOURCE / "assets" / "swarmnet.ico"
        if not icon.exists():
            icon = APP / "assets" / "swarmnet.ico"
        if icon.exists():
            window.setWindowIcon(QIcon(str(icon)))
            app.setWindowIcon(QIcon(str(icon)))
        window.setCentralWidget(view)

        state = {"smoke_done": False}

        def finish_smoke(result):
            if state["smoke_done"]:
                return
            state["smoke_done"] = True
            payload = {
                "ok": bool(result and result.get("ok")),
                "pid": os.getpid(),
                "viewable": bool(window.isVisible()),
                "mapped": bool(window.isVisible()),
                "title": window.windowTitle(),
                "engine": "PyQt6 QtWebEngine",
                "edge": False,
                "webview2": False,
                "url": view.url().toString(),
                "drawer": result or {},
            }
            _write_ready(payload)
            QTimer.singleShot(100, app.quit)

        def run_smoke():
            script = r"""
            (async () => {
              const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
              const menu = document.getElementById('menuButton');
              const drawer = document.getElementById('drawer');
              if (!menu || !drawer) return {ok:false, reason:'drawer missing'};
              menu.click();
              await wait(500);
              const opened = drawer.classList.contains('open') && menu.getAttribute('aria-expanded') === 'true';
              const details = document.getElementById('drawerDetails')?.innerText || '';
              const chats = document.getElementById('conversationList')?.innerText || '';
              document.dispatchEvent(new KeyboardEvent('keydown', {key:'Escape', bubbles:true}));
              await wait(500);
              const closed = !drawer.classList.contains('open') && menu.getAttribute('aria-expanded') === 'false';
              return {ok: opened && closed, opened, closed,
                detailsVisible: /Connection|Node|Training|Rollout/i.test(details),
                chatsVisible: chats.length > 0, title: document.title};
            })()
            """
            # QtWebEngine does not await a Promise returned to
            # runJavaScript, so store the result on window and poll it.
            page.runJavaScript(
                "window.__drawerSmokeResult = null; (" + script + ")"
                ".then(r => { window.__drawerSmokeResult = r; })"
                ".catch(e => { window.__drawerSmokeResult = {ok:false, reason:String(e)}; });"
            )
            attempts = {"count": 0}
            def poll_smoke():
                attempts["count"] += 1
                def got(result):
                    if result:
                        finish_smoke(result)
                    elif attempts["count"] >= 40:
                        finish_smoke({"ok": False, "reason": "drawer smoke result timeout"})
                    else:
                        QTimer.singleShot(250, poll_smoke)
                page.runJavaScript("window.__drawerSmokeResult || null", got)
            QTimer.singleShot(250, poll_smoke)

        def on_load_finished(ok: bool):
            log_window(f"local chat page load finished ok={ok} url={view.url().toString()}")
            if smoke:
                if ok:
                    QTimer.singleShot(700, run_smoke)
                else:
                    finish_smoke({"ok": False, "reason": "local page did not load"})
            else:
                _write_ready({
                    "ok": bool(ok), "pid": os.getpid(),
                    "viewable": bool(window.isVisible()), "mapped": bool(window.isVisible()),
                    "title": window.windowTitle(), "engine": "PyQt6 QtWebEngine",
                    "edge": False, "webview2": False, "url": view.url().toString(),
                })

        page.loadFinished.connect(on_load_finished)
        window.show()
        window.raise_()
        window.activateWindow()
        view.setUrl(QUrl(BASE + "/"))
        if smoke:
            QTimer.singleShot(25000, lambda: finish_smoke({"ok": False, "reason": "smoke timeout"}))
        return int(app.exec())
    except Exception:
        show_startup_error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main(smoke="--window-smoke" in sys.argv))
