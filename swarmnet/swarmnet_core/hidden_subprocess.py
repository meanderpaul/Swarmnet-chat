"""Hidden child-process helpers for the windowed Chat app.

The one-file Chat executable has no parent console. Any console helper started
without CREATE_NO_WINDOW can flash a CMD/conhost window, especially when a
timer polls hardware or coordinator state. Route console helpers through here.
Output is captured by callers and logged; it is never sent to DEVNULL here.
"""
from __future__ import annotations

import subprocess
import sys


def hidden_kwargs() -> dict:
    if sys.platform != "win32":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0  # SW_HIDE
    return {
        "creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        "startupinfo": startupinfo,
    }


def run_hidden(cmd, **kwargs):
    return subprocess.run(cmd, **kwargs, **hidden_kwargs())


def popen_hidden(cmd, **kwargs):
    return subprocess.Popen(cmd, **kwargs, **hidden_kwargs())
