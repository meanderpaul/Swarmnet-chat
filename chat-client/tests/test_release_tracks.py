"""Release-track guard: public Chat workflow publishes Chat 0.10.x only.

Regression for Dec 10 2026: Desktop/Core v0.9.53 was published into this
repo as Latest, displacing Chat v0.10.2. Chat has its own track from
0.10.0; 0.9.x is Desktop/Core and must never release here.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = (ROOT / ".github" / "workflows" / "chat-ci.yml").read_text()
VERSION_SRC = (ROOT / "chat-client" / "chat_version.py").read_text()


def _env(name):
    return re.search(rf"{name}: '([^']+)'", WORKFLOW).group(1)


def test_chat_version_on_chat_track():
    version = re.search(r'CHAT_VERSION = "([^"]+)"', VERSION_SRC).group(1)
    assert tuple(int(x) for x in version.split(".")) >= (0, 10, 0)
    assert _env("CHAT_VERSION") == version
    assert _env("RELEASE_TAG") == f"v{version}"


def test_publish_guard_present():
    assert "Release-track guard" in WORKFLOW
    assert "parts >= (0, 10, 0)" in WORKFLOW
    assert "meanderpaul/Swarmnet-chat" in WORKFLOW


def test_no_desktop_or_core_release_path():
    assert "desktop-v" not in WORKFLOW
    assert "CHAT_RELEASE_TOKEN" not in WORKFLOW


def test_tag_trigger_excludes_09x():
    assert "tags: ['v*']" not in WORKFLOW
    assert "v0.1[0-9].*" in WORKFLOW
