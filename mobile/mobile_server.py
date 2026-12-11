#!/usr/bin/env python3
"""Owner-run phone bridge for SwarmNet Chat.

The coordinator chat API is local-only on purpose: chat spends the swarm's
GPUs, so the coordinator answers chat and chat status only on its own PC.
This small server is started by the owner on that same coordinator PC. It
serves the mobile page to a paired phone and makes the coordinator calls
itself over loopback. The phone never talks to the coordinator directly,
runs no node agent, and contributes no GPU, CPU, or RAM.

Only Python's standard library is used.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DEFAULT_COORDINATOR = "http://127.0.0.1:8470"
DEFAULT_CONFIG = Path.home() / ".swarmnet" / "mobile-chat.json"
COOKIE_NAME = "swarmnet_mobile"
COOKIE_DAYS = 180
MAX_BODY = 256 << 10
MAX_MESSAGES = 200
PIN_FAILURE_LIMIT = 5
PIN_WINDOW_SECONDS = 300
DEFAULT_INVITE_DAYS = 14
DEFAULT_INVITE_MESSAGES = 200
DEFAULT_INVITE_PER_HOUR = 60
DEFAULT_MAX_GENERATIONS = 1
OWNER_WAIT_SECONDS = 180.0
MAX_BUFFERED_RESPONSE = 2 << 20

ACCESS_MESSAGES = {
    "expired": "This test code has expired. Ask the swarm owner for a new code if testing is still open.",
    "revoked": "This test code is no longer active. Ask the swarm owner if you think that is a mistake.",
    "capped": "This test code has used all of its messages. Thanks for testing the swarm.",
    "missing": "This test code is no longer active. Ask the swarm owner if you think that is a mistake.",
}

STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json; charset=utf-8"),
    "/service-worker.js": ("service-worker.js", "application/javascript; charset=utf-8"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
}


@dataclass
class MobileConfig:
    pin: str
    cookie_secret: str
    config_path: Path
    coordinator_url: str = DEFAULT_COORDINATOR

    @property
    def invites_path(self) -> Path:
        return invites_path_for(self.config_path)

    @property
    def event_log_path(self) -> Path:
        return event_log_path_for(self.config_path)

    @property
    def tunnel_log_path(self) -> Path:
        return tunnel_log_path_for(self.config_path)


def invites_path_for(config_path: Path) -> Path:
    return config_path.with_name(config_path.stem + "-invites.json")


def event_log_path_for(config_path: Path) -> Path:
    return config_path.with_name(config_path.stem + "-events.jsonl")


def tunnel_log_path_for(config_path: Path) -> Path:
    return config_path.with_name(config_path.stem + "-tunnel.jsonl")


def _new_pin() -> str:
    return f"{secrets.randbelow(900000) + 100000:06d}"


def _write_config(path: Path, pin: str, cookie_secret: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"pin": pin, "cookie_secret": cookie_secret, "created_at": int(time.time())}, indent=2) + "\n",
        encoding="utf-8",
    )
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        path.chmod(0o600)
    except OSError:
        pass


def load_or_create_config(
    path: Path = DEFAULT_CONFIG,
    coordinator_url: str = DEFAULT_COORDINATOR,
    reset_pin: bool = False,
) -> MobileConfig:
    """Load the saved pairing PIN, or create one on first run.

    Resetting the PIN also rotates the cookie secret, so phones paired with
    the old PIN must pair again.
    """
    coordinator_url = validate_coordinator_url(coordinator_url)
    if path.exists() and not reset_pin:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            pin = str(data["pin"])
            secret = str(data["cookie_secret"])
            if len(pin) == 6 and pin.isdigit() and len(secret) >= 32:
                return MobileConfig(pin, secret, path, coordinator_url)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    pin = _new_pin()
    secret = secrets.token_urlsafe(48)
    _write_config(path, pin, secret)
    return MobileConfig(pin, secret, path, coordinator_url)


def validate_coordinator_url(url: str) -> str:
    url = str(url or "").rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("the coordinator must be a loopback http URL on this PC")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("the coordinator URL must not contain credentials, a query, or a fragment")
    if parsed.path not in {"", "/"}:
        raise ValueError("the coordinator URL must not contain a path")
    return url


def make_cookie_token(config: MobileConfig, now: int | None = None) -> str:
    expiry = int(now if now is not None else time.time()) + COOKIE_DAYS * 24 * 60 * 60
    nonce = secrets.token_urlsafe(18)
    payload = f"v1.{expiry}.{nonce}"
    sig = hmac.new(config.cookie_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def valid_cookie_token(config: MobileConfig, token: str, now: int | None = None) -> bool:
    try:
        version, expiry_text, nonce, sig = token.split(".", 3)
        expiry = int(expiry_text)
    except (ValueError, AttributeError):
        return False
    if version != "v1" or not nonce or expiry <= int(now if now is not None else time.time()):
        return False
    payload = f"v1.{expiry}.{nonce}"
    expected = hmac.new(config.cookie_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def make_invite_cookie_token(config: MobileConfig, record: dict, now: int | None = None) -> str:
    now = int(now if now is not None else time.time())
    expiry = min(now + COOKIE_DAYS * 24 * 60 * 60, int(record.get("expires_at") or now))
    nonce = secrets.token_urlsafe(18)
    payload = f"v2.{record['id']}.{expiry}.{nonce}"
    sig = hmac.new(config.cookie_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def invite_id_from_cookie(config: MobileConfig, token: str, now: int | None = None) -> str | None:
    try:
        version, invite_id, expiry_text, nonce, sig = token.split(".", 4)
        expiry = int(expiry_text)
    except (ValueError, AttributeError):
        return None
    if version != "v2" or not invite_id or not nonce or expiry <= int(now if now is not None else time.time()):
        return None
    payload = f"v2.{invite_id}.{expiry}.{nonce}"
    expected = hmac.new(config.cookie_secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return invite_id if hmac.compare_digest(sig, expected) else None


def _write_json_private(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    tmp.replace(path)
    try:
        path.chmod(0o600)
    except OSError:
        pass


@contextlib.contextmanager
def _file_lock(path: Path):
    """Cross-process lock so invite CLI changes are safe while the bridge runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path.with_name(path.name + ".lock"), "a+", encoding="utf-8")
    try:
        try:
            import fcntl
        except ImportError:  # Windows
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _canonical_invite_code(code: object) -> str:
    text = "".join(str(code or "").split()).replace("-", "").upper()
    if text.startswith("SWARM"):
        text = text[5:]
    return text


def _invite_code_hash(code: object) -> str:
    canonical = _canonical_invite_code(code)
    return hashlib.sha256(f"swarmnet-invite-v1:{canonical}".encode()).hexdigest()


def _new_invite_code() -> str:
    # 16 random bytes is 128 bits. Base32 keeps it readable when copied by hand.
    raw = base64.b32encode(secrets.token_bytes(16)).decode("ascii").rstrip("=")
    return "swarm-" + "-".join(raw[i:i + 4] for i in range(0, len(raw), 4))


class EventLog:
    """Local append-only development log, one JSON object per line.

    This is a closed test log on the coordinator PC. It is never uploaded by
    the bridge. Invite codes and cookies are never written here.
    """

    def __init__(self, path: Path):
        self.path = path

    def write(self, event: str, user: str, role: str, invite_id: str | None = None,
              now: float | None = None, **fields) -> dict:
        now = time.time() if now is None else now
        record = {
            "ts": round(now, 3),
            "time": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
            "event": event,
            "user": user,
            "role": role,
        }
        if invite_id:
            record["invite_id"] = invite_id
        record.update({k: v for k, v in fields.items() if v is not None})
        try:
            with _file_lock(self.path):
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                try:
                    self.path.chmod(0o600)
                except OSError:
                    pass
        except OSError:
            pass  # Development logging must never break chat.
        return record

    def read(self) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        events = []
        for line in lines:
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict):
                events.append(item)
        return events


def summarize_events(events: list[dict]) -> dict:
    users: dict[str, dict] = {}
    for event in events:
        name = str(event.get("user") or "Unknown")
        row = users.setdefault(name, {
            "user": name, "role": str(event.get("role") or ""), "messages": 0,
            "answers": 0, "errors": 0, "busy_rejections": 0, "cap_hits": 0,
            "stopped": 0, "last_active": 0.0, "_latency_ms": [],
        })
        if event.get("role"):
            row["role"] = str(event["role"])
        row["last_active"] = max(row["last_active"], float(event.get("ts") or 0))
        kind = event.get("event")
        if kind == "message_sent":
            row["messages"] += 1
        elif kind == "answer_completed":
            row["answers"] += 1
            if isinstance(event.get("latency_ms"), (int, float)):
                row["_latency_ms"].append(float(event["latency_ms"]))
        elif kind == "error":
            row["errors"] += 1
        elif kind == "busy_rejection":
            row["busy_rejections"] += 1
        elif kind == "cap_hit":
            row["cap_hits"] += 1
        elif kind == "stopped":
            row["stopped"] += 1
    totals = {"users": len(users), "messages": 0, "answers": 0, "errors": 0,
              "busy_rejections": 0, "cap_hits": 0, "stopped": 0, "_latency_ms": []}
    for row in users.values():
        latencies = row.pop("_latency_ms")
        row["average_answer_ms"] = round(sum(latencies) / len(latencies)) if latencies else None
        totals["_latency_ms"].extend(latencies)
        for key in ("messages", "answers", "errors", "busy_rejections", "cap_hits", "stopped"):
            totals[key] += row[key]
    latencies = totals.pop("_latency_ms")
    totals["average_answer_ms"] = round(sum(latencies) / len(latencies)) if latencies else None
    return {"users": sorted(users.values(), key=lambda x: x["user"].casefold()), "totals": totals}


def format_stats(events: list[dict], log_path: Path) -> str:
    summary = summarize_events(events)
    lines = [f"SwarmNet Chat test stats", f"Raw log: {log_path}"]
    if not summary["users"]:
        lines.append("No test events logged yet.")
        return "\n".join(lines)
    for row in summary["users"]:
        average = f"{row['average_answer_ms'] / 1000:.1f}s" if row["average_answer_ms"] is not None else "not yet"
        last = _shown_time(row["last_active"]) if row["last_active"] else "never"
        lines.append(
            f"{row['user']} ({row['role'] or 'tester'}): {row['messages']} messages, "
            f"{row['answers']} answers, {row['errors']} errors, "
            f"{row['busy_rejections']} busy rejections, {row['cap_hits']} cap hits, "
            f"{row['stopped']} stopped, average answer {average}, last active {last}"
        )
    t = summary["totals"]
    average = f"{t['average_answer_ms'] / 1000:.1f}s" if t["average_answer_ms"] is not None else "not yet"
    lines.append(
        f"Totals: {t['users']} users, {t['messages']} messages, {t['answers']} answers, "
        f"{t['errors']} errors, {t['busy_rejections']} busy rejections, "
        f"{t['cap_hits']} cap hits, {t['stopped']} stopped, average answer {average}"
    )
    return "\n".join(lines)


class InviteStore:
    """Hash-only named invite records and usage counts."""

    def __init__(self, path: Path):
        self.path = path

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"invites": []}
        invites = data.get("invites") if isinstance(data, dict) else []
        return {"invites": [x for x in invites if isinstance(x, dict)]} if isinstance(invites, list) else {"invites": []}

    def _save(self, data: dict) -> None:
        _write_json_private(self.path, data)

    @staticmethod
    def state(record: dict, now: float | None = None) -> str:
        now = time.time() if now is None else now
        if record.get("revoked"):
            return "revoked"
        if float(record.get("expires_at") or 0) <= now:
            return "expired"
        if int(record.get("used") or 0) >= int(record.get("message_cap") or 0):
            return "capped"
        return "active"

    def list(self) -> list[dict]:
        with _file_lock(self.path):
            return [dict(x) for x in self._load()["invites"]]

    def get(self, invite_id: str) -> dict | None:
        return next((x for x in self.list() if x.get("id") == invite_id), None)

    def find_code(self, code: object) -> dict | None:
        if len(_canonical_invite_code(code)) != 26:
            return None
        wanted = _invite_code_hash(code)
        for record in self.list():
            if hmac.compare_digest(str(record.get("code_hash") or ""), wanted):
                return record
        return None

    def create(self, name: str, days: int = DEFAULT_INVITE_DAYS,
               messages: int = DEFAULT_INVITE_MESSAGES,
               per_hour: int = DEFAULT_INVITE_PER_HOUR,
               now: float | None = None) -> tuple[dict, str]:
        name = " ".join(str(name or "").split())[:60]
        if not name:
            raise ValueError("an invite needs a user name")
        if not 1 <= int(days) <= 90:
            raise ValueError("invite days must be from 1 to 90")
        if not 1 <= int(messages) <= 10000:
            raise ValueError("invite messages must be from 1 to 10000")
        if not 1 <= int(per_hour) <= 1000:
            raise ValueError("invite per-hour cap must be from 1 to 1000")
        now = time.time() if now is None else now
        code = _new_invite_code()
        with _file_lock(self.path):
            data = self._load()
            if any(str(x.get("name") or "").casefold() == name.casefold()
                   and self.state(x, now) == "active" for x in data["invites"]):
                raise ValueError(f"{name} already has an active invite; revoke it before making another")
            existing = {str(x.get("id")) for x in data["invites"]}
            invite_id = secrets.token_hex(6)
            while invite_id in existing:
                invite_id = secrets.token_hex(6)
            record = {
                "id": invite_id,
                "name": name,
                "code_hash": _invite_code_hash(code),
                "created_at": int(now),
                "expires_at": int(now + int(days) * 24 * 60 * 60),
                "message_cap": int(messages),
                "per_hour_cap": int(per_hour),
                "used": 0,
                "recent_message_times": [],
                "revoked": False,
                "redeemed_at": None,
            }
            data["invites"].append(record)
            self._save(data)
            return dict(record), code

    def revoke(self, target: str) -> dict:
        target = str(target or "").strip()
        with _file_lock(self.path):
            data = self._load()
            matches = [x for x in data["invites"] if x.get("id") == target]
            if not matches:
                matches = [x for x in data["invites"]
                           if str(x.get("name") or "").casefold() == target.casefold()]
            if not matches:
                raise ValueError(f"no invite matches {target!r}")
            if len(matches) > 1:
                ids = ", ".join(str(x.get("id")) for x in matches)
                raise ValueError(f"that name matches more than one invite; revoke by id instead: {ids}")
            matches[0]["revoked"] = True
            self._save(data)
            return dict(matches[0])

    def mark_redeemed(self, invite_id: str, now: float | None = None) -> tuple[dict | None, bool]:
        now = time.time() if now is None else now
        with _file_lock(self.path):
            data = self._load()
            record = next((x for x in data["invites"] if x.get("id") == invite_id), None)
            if record is None:
                return None, False
            first = not record.get("redeemed_at")
            if first:
                record["redeemed_at"] = int(now)
                self._save(data)
            return dict(record), first

    def begin_message(self, invite_id: str, now: float | None = None) -> tuple[dict | None, str | None, float | None]:
        """Recheck and count one tester message under the file lock."""
        now = time.time() if now is None else now
        with _file_lock(self.path):
            data = self._load()
            record = next((x for x in data["invites"] if x.get("id") == invite_id), None)
            if record is None:
                return None, "missing", None
            state = self.state(record, now)
            if state != "active":
                return dict(record), state, None
            recent = [float(t) for t in record.get("recent_message_times", [])
                      if isinstance(t, (int, float)) and float(t) > now - 3600]
            if len(recent) >= int(record.get("per_hour_cap") or DEFAULT_INVITE_PER_HOUR):
                record["recent_message_times"] = recent
                self._save(data)
                return dict(record), "hourly_limited", None
            record["used"] = int(record.get("used") or 0) + 1
            recent.append(now)
            record["recent_message_times"] = recent
            self._save(data)
            return dict(record), None, now

    def refund_message(self, invite_id: str, timestamp: float | None) -> None:
        """Undo a count when the coordinator refused before any stream began."""
        if timestamp is None:
            return
        with _file_lock(self.path):
            data = self._load()
            record = next((x for x in data["invites"] if x.get("id") == invite_id), None)
            if record is None:
                return
            record["used"] = max(0, int(record.get("used") or 0) - 1)
            times = list(record.get("recent_message_times") or [])
            if timestamp in times:
                times.remove(timestamp)
            record["recent_message_times"] = times
            self._save(data)


def invite_public_fields(record: dict) -> dict:
    cap = int(record.get("message_cap") or 0)
    return {
        "name": str(record.get("name") or ""),
        "messages_remaining": max(0, cap - int(record.get("used") or 0)),
        "message_cap": cap,
        "invite_expires_at": int(record.get("expires_at") or 0),
    }


class GenerationGate:
    """Small global generation cap, with the owner next in line.

    Testers get an immediate plain busy state. The owner waits for the active
    answer to finish, and testers cannot take the freed slot ahead of a
    waiting owner. An active answer is never interrupted.
    """

    def __init__(self, cap: int = DEFAULT_MAX_GENERATIONS, owner_wait: float = OWNER_WAIT_SECONDS):
        self.cap = max(1, int(cap))
        self.owner_wait = max(0.0, float(owner_wait))
        self.condition = threading.Condition()
        self.active = 0
        self.active_invites: set[str] = set()
        self.owner_waiting = 0

    def acquire(self, kind: str, invite_id: str | None = None) -> tuple[bool, str | None]:
        with self.condition:
            if kind == "invite":
                if invite_id in self.active_invites:
                    return False, "invite_busy"
                if self.active >= self.cap or self.owner_waiting:
                    return False, "swarm_busy"
                self.active += 1
                if invite_id:
                    self.active_invites.add(invite_id)
                return True, None
            self.owner_waiting += 1
            try:
                deadline = time.monotonic() + self.owner_wait
                while self.active >= self.cap:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return False, "swarm_busy"
                    self.condition.wait(left)
                self.active += 1
                return True, None
            finally:
                self.owner_waiting -= 1
                self.condition.notify_all()

    def release(self, invite_id: str | None = None) -> None:
        with self.condition:
            self.active = max(0, self.active - 1)
            if invite_id:
                self.active_invites.discard(invite_id)
            self.condition.notify_all()


@dataclass
class Access:
    kind: str  # owner, invite, or denied
    invite: dict | None = None
    state: str = "active"

    @property
    def user(self) -> str:
        if self.kind == "owner":
            return "Owner"
        return str((self.invite or {}).get("name") or "Unknown tester")

    @property
    def role(self) -> str:
        return "owner" if self.kind == "owner" else "tester"

    @property
    def message(self) -> str:
        return ACCESS_MESSAGES.get(self.state, "This code is no longer active.")


class PinLimiter:
    """Small in-memory brake on PIN guessing, keyed by phone address."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.failures: dict[str, list[float]] = {}

    def blocked(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self.lock:
            recent = [t for t in self.failures.get(key, []) if t > now - PIN_WINDOW_SECONDS]
            self.failures[key] = recent
            return len(recent) >= PIN_FAILURE_LIMIT

    def fail(self, key: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            recent = [t for t in self.failures.get(key, []) if t > now - PIN_WINDOW_SECONDS]
            recent.append(now)
            self.failures[key] = recent

    def clear(self, key: str) -> None:
        with self.lock:
            self.failures.pop(key, None)


def clean_chat_request(data: object, allow_system: bool = True) -> dict:
    """Validate the phone payload and forward only the coordinator contract.

    Coordinator POST /api/chat accepts the Portal prepare_chat shape:
    {"messages": [{"role": "user", "content": "..."}], "stream": true},
    with optional temperature, top_p, top_k, and max_tokens. Mobile always
    streams and sends text messages only.
    """
    if not isinstance(data, dict):
        raise ValueError("The chat request was not understood.")
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ValueError("This chat cannot be sent as it is. Start a new chat and try again.")
    clean_messages = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("This chat cannot be sent as it is. Start a new chat and try again.")
        role = message.get("role")
        content = message.get("content")
        allowed_roles = {"system", "user", "assistant"} if allow_system else {"user", "assistant"}
        if role not in allowed_roles or not isinstance(content, str):
            raise ValueError("This chat cannot be sent as it is. Start a new chat and try again.")
        clean_messages.append({"role": role, "content": content})
    out: dict = {"messages": clean_messages, "stream": True}
    for key in ("temperature", "top_p", "top_k"):
        if key in data and isinstance(data[key], (int, float)) and not isinstance(data[key], bool):
            out[key] = data[key]
    if "max_tokens" in data:
        try:
            out["max_tokens"] = max(1, min(int(data["max_tokens"]), 4096))
        except (TypeError, ValueError):
            raise ValueError("The chat request was not understood.") from None
    return out



def collect_sse_answer(raw: bytes) -> tuple[str, str, bool]:
    """Collect one coordinator SSE answer for tunnels that buffer SSE."""
    answer = []
    error = ""
    done = False
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if isinstance(event.get("error"), dict):
            error = str(event["error"].get("message") or "The reply was interrupted.")
            continue
        choices = event.get("choices") or []
        if choices and isinstance(choices[0], dict):
            piece = ((choices[0].get("delta") or {}).get("content")
                     or (choices[0].get("message") or {}).get("content") or "")
            if isinstance(piece, str):
                answer.append(piece)
    return "".join(answer), error, done


class MobileServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], config: MobileConfig,
                 max_generations: int = DEFAULT_MAX_GENERATIONS):
        self.config = config
        self.pin_limiter = PinLimiter()
        self.invites = InviteStore(config.invites_path)
        self.generation_gate = GenerationGate(max_generations)
        self.event_log = EventLog(config.event_log_path)
        self.last_swarm_state: dict | None = None
        self.started_at = time.monotonic()
        super().__init__(address, MobileHandler)


class MobileHandler(BaseHTTPRequestHandler):
    server: MobileServer
    server_version = "SwarmNetMobile/0.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    # ---------- response helpers ----------
    def _headers(self, code: int, content_type: str, length: int | None = None, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; worker-src 'self'; manifest-src 'self'; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )

    def _send(self, code: int, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self._headers(code, content_type, len(body), cache)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: dict, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode()
        self._headers(code, "application/json; charset=utf-8", len(body))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, code: int, message: str, access_state: str | None = None) -> None:
        # Some errors are decided before a request body is read. Closing the
        # connection keeps unread bytes from being parsed as the next request.
        self.close_connection = True
        obj = {"error": message}
        if access_state:
            obj["access_state"] = access_state
        self._json(code, obj, {"Connection": "close"})

    # ---------- owner PIN and invite gate ----------
    def _effective_client(self) -> tuple[str, str]:
        """Client address and scheme, trusting proxy headers only from loopback.

        cloudflared and Tailscale Funnel connect to the bridge from this same
        PC, so their X-Forwarded-For and X-Forwarded-Proto headers are useful
        for rate limiting and Secure cookies. A direct home network or
        Tailscale client is not loopback, so spoofed forwarded headers from it
        are ignored. Someone already running code on the coordinator PC is
        inside the owner trust boundary either way.
        """
        peer = self.client_address[0]
        try:
            loopback = ipaddress.ip_address(peer).is_loopback
        except ValueError:
            loopback = False
        if not loopback:
            return peer, "http"
        proto = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip().lower()
        if proto not in {"http", "https"}:
            proto = "http"
        forwarded = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        try:
            client = str(ipaddress.ip_address(forwarded)) if forwarded else peer
        except ValueError:
            client = peer
        return client, proto

    def _cookie_header(self, token: str, max_age: int) -> str:
        secure = "; Secure" if self._effective_client()[1] == "https" else ""
        return (f"{COOKIE_NAME}={token}; Path=/; Max-Age={max_age}; "
                f"HttpOnly; SameSite=Strict{secure}")

    def _access(self) -> Access | None:
        raw = self.headers.get("Cookie", "")
        cookie = SimpleCookie()
        try:
            cookie.load(raw)
        except Exception:
            return None
        morsel = cookie.get(COOKIE_NAME)
        if not morsel:
            return None
        token = morsel.value
        if valid_cookie_token(self.server.config, token):
            return Access("owner")
        invite_id = invite_id_from_cookie(self.server.config, token)
        if not invite_id:
            return None
        record = self.server.invites.get(invite_id)
        if record is None:
            return Access("denied", state="missing")
        state = InviteStore.state(record)
        if state != "active":
            return Access("denied", record, state)
        return Access("invite", record)

    def _paired(self) -> bool:
        access = self._access()
        return bool(access and access.kind in {"owner", "invite"})

    def _require_access(self) -> Access | None:
        access = self._access()
        if access and access.kind in {"owner", "invite"}:
            return access
        if access and access.kind == "denied":
            self._error(HTTPStatus.FORBIDDEN, access.message, access.state)
            return None
        self._error(HTTPStatus.UNAUTHORIZED,
                    "Enter the owner PIN or your private test code first.")
        return None

    def _log(self, event: str, access: Access, **fields) -> None:
        invite_id = str(access.invite["id"]) if access.invite else None
        self.server.event_log.write(event, access.user, access.role, invite_id, **fields)

    def _chat_fields(self, payload: dict, buffered: bool) -> dict:
        messages = payload.get("messages") or []
        prompt = next((str(x.get("content") or "") for x in reversed(messages)
                       if x.get("role") == "user"), "")
        return {
            "conversation": messages,
            "prompt": prompt,
            "prompt_chars": len(prompt),
            "conversation_chars": sum(len(str(x.get("content") or "")) for x in messages),
            "message_count": len(messages),
            "buffered": buffered,
            "swarm_state": self.server.last_swarm_state,
        }

    def _same_site_post(self) -> bool:
        # The page sends a custom header. A cross-site browser request would
        # need a CORS preflight, and this server never grants one. When an
        # Origin is present it must also be this exact bridge address.
        if self.headers.get("X-SwarmNet-Mobile") != "1":
            self._error(HTTPStatus.FORBIDDEN, "Open SwarmNet Chat from this bridge and try again.")
            return False
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
            self._error(HTTPStatus.FORBIDDEN, "Open SwarmNet Chat from this bridge and try again.")
            return False
        return True

    def _read_json(self) -> dict | None:
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "The request was not understood.")
            return None
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        "This chat is too long to send. Start a new chat and try again.")
            return None
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, UnicodeDecodeError):
            self._error(HTTPStatus.BAD_REQUEST, "The request was not understood.")
            return None
        if not isinstance(data, dict):
            self._error(HTTPStatus.BAD_REQUEST, "The request was not understood.")
            return None
        return data

    def _pair(self) -> None:
        if not self._same_site_post():
            return
        data = self._read_json()
        if data is None:
            return
        key = self._effective_client()[0]
        if self.server.pin_limiter.blocked(key):
            self._error(HTTPStatus.TOO_MANY_REQUESTS,
                        "Too many code tries. Wait a few minutes, then try the code again.")
            return
        code = str(data.get("code") or data.get("pin") or "").strip()
        if len(code) == 6 and code.isdigit() and hmac.compare_digest(code, self.server.config.pin):
            try:
                public_client = ipaddress.ip_address(key).is_global
            except ValueError:
                public_client = True
            if public_client:
                # Six digits are a home pairing PIN, not a public password.
                # Named 128-bit invite codes are the tunnel gate.
                self.server.pin_limiter.fail(key)
                self._error(HTTPStatus.FORBIDDEN,
                            "The owner PIN works only at home or through private Tailscale. "
                            "Use a named private test code through a public link.")
                return
            self.server.pin_limiter.clear(key)
            self._log("paired", Access("owner"), client=key)
            token = make_cookie_token(self.server.config)
            self._json(HTTPStatus.OK, {"paired": True, "role": "owner"},
                       {"Set-Cookie": self._cookie_header(token, COOKIE_DAYS * 24 * 60 * 60)})
            return
        record = self.server.invites.find_code(code)
        if record is None:
            self.server.pin_limiter.fail(key)
            self._error(HTTPStatus.UNAUTHORIZED,
                        "That code did not match. Check the owner PIN or private test code and try again.")
            return
        state = InviteStore.state(record)
        if state != "active":
            self._error(HTTPStatus.FORBIDDEN, ACCESS_MESSAGES[state], state)
            return
        self.server.pin_limiter.clear(key)
        record, first_redeem = self.server.invites.mark_redeemed(str(record["id"]))
        if record is None:
            self._error(HTTPStatus.FORBIDDEN, ACCESS_MESSAGES["missing"], "missing")
            return
        access = Access("invite", record)
        if first_redeem:
            self._log("code_redeemed", access, client=key)
        self._log("paired", access, client=key)
        token = make_invite_cookie_token(self.server.config, record)
        max_age = max(0, min(COOKIE_DAYS * 24 * 60 * 60,
                             int(record["expires_at"]) - int(time.time())))
        self._json(HTTPStatus.OK,
                   {"paired": True, "role": "tester", **invite_public_fields(record)},
                   {"Set-Cookie": self._cookie_header(token, max_age)})

    def _unpair(self) -> None:
        if not self._same_site_post():
            return
        if self._read_json() is None:
            return
        self._json(HTTPStatus.OK, {"paired": False},
                   {"Set-Cookie": self._cookie_header("", 0)})

    # ---------- coordinator calls, loopback only ----------
    def _coordinator_json(self, path: str, timeout: float = 8.0) -> dict:
        return fetch_coordinator_json(self.server.config, path, timeout)

    def _status(self) -> None:
        access = self._require_access()
        if access is None:
            return
        tester = invite_public_fields(access.invite) if access.kind == "invite" and access.invite else {}
        try:
            chat = self._coordinator_json("/api/chat/status")
        except Exception:
            self.server.last_swarm_state = {"connected": False, "nodes_online": None,
                                            "model": None, "model_state": "coordinator_down",
                                            "model_available": False, "checked_at": int(time.time())}
            self._json(HTTPStatus.OK, {
                "connected": False,
                "nodes_online": None,
                "model_available": False,
                "model_state": "coordinator_down",
                "message": ("The coordinator is not answering. The swarm PCs may be busy or off. "
                            "Try again in a little while." if access.kind == "invite" else
                            "The coordinator is not answering. Start SwarmNet on the coordinator PC, then try again."),
                **tester,
            })
            return

        nodes_online = None
        try:
            # Aggregate-only local snapshot. Only the count is copied out.
            # Names, addresses, peer IDs, pooled hardware, and model detail
            # never reach the phone.
            snapshot = self._coordinator_json("/api/mobile/public-snapshot")
            count = snapshot.get("nodes_online")
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                nodes_online = count
        except Exception:
            pass

        available = chat.get("available") is True
        serving = chat.get("serving") is True
        reason = str(chat.get("reason") or "")
        if available:
            state = "ready"
            message = "Connected to the swarm. The model can answer."
        elif reason.startswith("This PC's mesh program"):
            state = "unavailable"
            message = "The coordinator is running, but it cannot reach the model yet."
        elif serving:
            state = "loading"
            message = "Connected to the swarm. The model is still loading."
        else:
            state = "not_serving"
            message = "Connected to the swarm. No model is being served yet."
        self.server.last_swarm_state = {
            "connected": True, "nodes_online": nodes_online,
            "model": str(chat.get("model") or "") or None, "model_state": state,
            "model_available": available, "checked_at": int(time.time()),
        }
        self._json(HTTPStatus.OK, {
            "connected": True,
            "nodes_online": nodes_online,
            "model_available": available,
            "model_state": state,
            "message": message,
            **tester,
        })

    def _chat(self) -> None:
        access = self._access()
        if access is None:
            self._error(HTTPStatus.UNAUTHORIZED,
                        "Enter the owner PIN or your private test code first.")
            return
        if access.kind == "denied" and access.state != "capped":
            # Revoked and expired users add no chat log events.
            self._error(HTTPStatus.FORBIDDEN, access.message, access.state)
            return
        if not self._same_site_post():
            return
        data = self._read_json()
        if data is None:
            return
        try:
            payload = clean_chat_request(data, allow_system=access.kind == "owner")
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))
            return
        buffered = data.get("buffered") is True
        chat_fields = self._chat_fields(payload, buffered)
        if access.kind == "denied":  # capped
            self._log("cap_hit", access, cap="total", **chat_fields)
            self._error(HTTPStatus.FORBIDDEN, access.message, access.state)
            return
        invite_id = str(access.invite["id"]) if access.kind == "invite" and access.invite else None
        admitted, busy_state = self.server.generation_gate.acquire(access.kind, invite_id)
        if not admitted:
            if busy_state == "invite_busy":
                message = "This test code already has an answer in progress. Let that one finish first."
            else:
                message = "The swarm is answering someone else. Try again in a moment."
            self._log("busy_rejection", access, reason=busy_state, **chat_fields)
            self._error(HTTPStatus.TOO_MANY_REQUESTS, message, busy_state)
            return

        usage_time = None
        started = time.monotonic()
        counted = False
        try:
            if invite_id:
                record, denial, usage_time = self.server.invites.begin_message(invite_id)
                if denial:
                    if denial in {"hourly_limited", "capped"}:
                        self._log("cap_hit", access,
                                  cap="hourly" if denial == "hourly_limited" else "total",
                                  **chat_fields)
                    if denial == "hourly_limited":
                        self._error(
                            HTTPStatus.TOO_MANY_REQUESTS,
                            "This test code has reached its hourly message limit. Try again later.",
                            denial,
                        )
                    else:
                        self._error(HTTPStatus.FORBIDDEN, ACCESS_MESSAGES.get(denial, "This code is no longer active."), denial)
                    return
                counted = True
                access.invite = record
            self._log("message_sent", access, **chat_fields)

            req = urllib.request.Request(
                self.server.config.coordinator_url + "/api/chat",
                data=json.dumps(payload).encode(),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream, application/json",
                    "User-Agent": "SwarmNet-MobileBridge/0.1",
                },
            )
            try:
                response = urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as e:
                if counted and invite_id:
                    self.server.invites.refund_message(invite_id, usage_time)
                self._log("busy_rejection" if e.code == 429 else "error", access,
                          reason="coordinator_busy" if e.code == 429 else "coordinator_http_error",
                          http_status=e.code,
                          latency_ms=round((time.monotonic() - started) * 1000),
                          **chat_fields)
                try:
                    e.read(4096)
                except Exception:
                    pass
                if e.code == 429:
                    self._error(HTTPStatus.TOO_MANY_REQUESTS,
                                "The swarm is answering someone else. Try again in a moment.", "swarm_busy")
                elif e.code in (400, 413, 415):
                    self._error(HTTPStatus.BAD_REQUEST,
                                "This chat could not be sent. Start a new chat if it has grown very long.")
                elif e.code == 403:
                    self._error(HTTPStatus.BAD_GATEWAY,
                                "The coordinator refused the local bridge. Make sure this bridge is running on the coordinator PC.")
                else:
                    self._error(HTTPStatus.BAD_GATEWAY,
                                "The model did not answer. The swarm PCs may be busy or off. Try again in a little while.")
                return
            except Exception as e:
                if counted and invite_id:
                    self.server.invites.refund_message(invite_id, usage_time)
                self._log("error", access, reason="coordinator_unreachable",
                          error_type=type(e).__name__,
                          latency_ms=round((time.monotonic() - started) * 1000),
                          **chat_fields)
                self._error(HTTPStatus.BAD_GATEWAY,
                            "The coordinator is not answering. The swarm PCs may be busy or off. Try again in a little while.")
                return

            with response:
                if buffered:
                    # Cloudflare quick tunnels buffer text/event-stream and do
                    # not support SSE. Collect the same coordinator stream on
                    # this PC and return one JSON answer instead. LAN,
                    # Tailscale, and Funnel keep true streaming.
                    raw = response.read(MAX_BUFFERED_RESPONSE + 1)
                    if len(raw) > MAX_BUFFERED_RESPONSE:
                        self._log("error", access, reason="answer_too_large",
                                  latency_ms=round((time.monotonic() - started) * 1000),
                                  **chat_fields)
                        self._error(HTTPStatus.BAD_GATEWAY,
                                    "The answer was too large to send through this test link. Ask for a shorter answer.")
                        return
                    answer, stream_error, done = collect_sse_answer(raw)
                    if not answer:
                        if counted and invite_id:
                            self.server.invites.refund_message(invite_id, usage_time)
                        self._log("error", access, reason="empty_or_failed_answer",
                                  stream_error=stream_error or None,
                                  latency_ms=round((time.monotonic() - started) * 1000),
                                  **chat_fields)
                        self._error(HTTPStatus.BAD_GATEWAY,
                                    stream_error or "The model sent an empty answer. Try again.")
                        return
                    self._log("answer_completed", access, answer=answer,
                              answer_chars=len(answer), complete=done and not stream_error,
                              stream_error=stream_error or None,
                              latency_ms=round((time.monotonic() - started) * 1000),
                              **chat_fields)
                    self._json(HTTPStatus.OK, {
                        "answer": answer,
                        "complete": done and not stream_error,
                        "note": stream_error,
                    })
                    return
                content_type = response.headers.get("Content-Type") or "text/event-stream; charset=utf-8"
                self._headers(response.status, content_type, None)
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                captured = bytearray()
                stopped = False
                upstream_error = ""
                try:
                    while True:
                        chunk = response.read(8192)
                        if not chunk:
                            break
                        if len(captured) < MAX_BUFFERED_RESPONSE:
                            captured.extend(chunk[:MAX_BUFFERED_RESPONSE - len(captured)])
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    stopped = True  # The browser closed the page or pressed Stop.
                except Exception as e:
                    upstream_error = type(e).__name__
                    # Headers are already on the wire. End the SSE stream with a
                    # plain error event the page already knows how to show.
                    try:
                        event = {"error": {"message": "The reply was interrupted. The part above is what arrived."}}
                        self.wfile.write(f"\ndata: {json.dumps(event)}\n\n".encode())
                        self.wfile.flush()
                    except Exception:
                        pass
                answer, stream_error, done = collect_sse_answer(bytes(captured))
                common = {
                    "answer": answer, "answer_chars": len(answer),
                    "complete": done and not stream_error and not stopped and not upstream_error,
                    "stream_error": stream_error or None,
                    "latency_ms": round((time.monotonic() - started) * 1000),
                    **chat_fields,
                }
                if stopped:
                    self._log("stopped", access, **common)
                elif upstream_error or (stream_error and not answer):
                    self._log("error", access, reason="stream_interrupted",
                              error_type=upstream_error or None, **common)
                elif answer:
                    self._log("answer_completed", access, **common)
                else:
                    self._log("error", access, reason="empty_answer", **common)
        finally:
            self.server.generation_gate.release(invite_id)

    # ---------- routes ----------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/session":
            access = self._access()
            if access is None:
                self._json(HTTPStatus.OK, {"paired": False})
            elif access.kind == "denied":
                self._json(HTTPStatus.OK, {"paired": False, "access_state": access.state,
                                           "message": access.message})
            elif access.kind == "invite" and access.invite:
                self._json(HTTPStatus.OK, {"paired": True, "role": "tester",
                                           **invite_public_fields(access.invite)})
            else:
                self._json(HTTPStatus.OK, {"paired": True, "role": "owner"})
            return
        if path == "/api/status":
            self._status()
            return
        static = STATIC_FILES.get(path)
        if static:
            filename, content_type = static
            try:
                body = (ROOT / filename).read_bytes()
            except OSError:
                self._error(HTTPStatus.NOT_FOUND, "That part of SwarmNet Chat is missing.")
                return
            cache = "public, max-age=3600" if filename.endswith(".png") else "no-cache"
            self._send(HTTPStatus.OK, body, content_type, cache)
            return
        self._error(HTTPStatus.NOT_FOUND, "Not found.")

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/pair":
            self._pair()
        elif path == "/api/unpair":
            self._unpair()
        elif path == "/api/chat":
            self._chat()
        else:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")


# ---------- Tailscale Funnel, the one public link ----------
#
# Funnel is the only tunnel this bridge manages. Tailscale is already on the
# coordinator PC, the HTTPS link is stable, answers stream live, and it is
# free. The connected Cloudflare account has no domain and no tunnel, and a
# Cloudflare quick tunnel link changes every restart and cannot stream, so
# cloudflared management is deliberately not built here.

TAILNET_DNS_URL = "https://login.tailscale.com/admin/dns"
TAILNET_POLICY_URL = "https://login.tailscale.com/admin/acls"


def _classify_tailscale_error(text: str) -> str:
    low = text.casefold()
    # The exact first run wording from a real laptop: "sending serve
    # config: Access denied: serve config denied. Use 'sudo tailscale
    # funnel --bg 8488'. To not require root, use 'sudo tailscale set
    # --operator=$USER' once."
    if any(x in low for x in ("serve config denied", "access denied", "permission denied", "must be root",
                              "operator", "sudo", "not authorized to")):
        return "permission"
    if any(x in low for x in ("not enabled", "node attribute", "magicdns",
                              "https certificates", "certificates are not enabled",
                              "funnel is not available", "not allowed to use funnel")):
        return "not_enabled"
    if any(x in low for x in ("needslogin", "needs login", "not logged in",
                              "logged out", "no state", "stopped")):
        return "not_signed_in"
    return "error"


def _tunnel_guidance(state: str, detail: str = "") -> dict:
    """Plain words for every tunnel state, plus the exact fix when one exists."""
    if state == "on":
        return {"message": "The public link is on. Anyone with the link still needs their own private code."}
    if state == "off":
        return {"message": "The public link is off. The chat still works at home and through private Tailscale."}
    if state == "not_installed":
        return {"message": "Tailscale was not found on this PC, so there is no public link to turn on.",
                "fix": "Install Tailscale on this PC and sign in, then reload this panel."}
    if state == "not_signed_in":
        return {"message": "Tailscale is installed but not signed in and running on this PC.",
                "fix": "Run this in a terminal, then try again: tailscale up",
                "fix_command": "tailscale up"}
    if state == "permission":
        return {"message": "Tailscale needs permission before this panel can manage the public link.",
                "fix": ("Run this once in a terminal, then press Turn link on again: "
                        "sudo tailscale set --operator=$USER"),
                "fix_command": "sudo tailscale set --operator=$USER"}
    if state == "not_enabled":
        return {"message": ("Tailscale Funnel is not switched on for this tailnet yet. In the "
                            "Tailscale admin console, turn on MagicDNS and HTTPS certificates "
                            "on the DNS page, and allow the funnel node attribute in the "
                            "access policy."),
                "fix": "Admin console, DNS page first, then Access controls.",
                "help_url": TAILNET_DNS_URL, "policy_url": TAILNET_POLICY_URL}
    if state == "other_service":
        return {"message": ("Something else on this PC already uses the public Tailscale link. "
                            "SwarmNet will not replace it. Turn that service's Funnel route "
                            "off first if this chat should have the link.")}
    return {"message": "Tailscale did not answer as expected. What it printed is kept below "
                       "and in the local tunnel log, so it can be read and acted on."}


class TailscaleFunnel:
    """Read and switch the one Funnel route that points at the chat bridge.

    A URL is only ever reported when tailscale itself reported the route.
    Nothing here runs sudo, and a route belonging to another local service
    is never replaced or removed.
    """

    def __init__(self, chat_port: int, log_path: Path | None = None,
                 private_values: tuple[str, ...] = ()):
        self.chat_port = int(chat_port)
        self.log_path = log_path
        self._private_values = tuple(v for v in private_values if v)
        self._cache: tuple[float, dict] | None = None
        self._lock = threading.RLock()
        self._action_runs: list[dict] | None = None
        # The result of the last button press is held apart from live status.
        # Status polls only ever say what tailscale reports now (often a
        # plain "off" after a failed start), so they must never be able to
        # paint over why the press failed. Only a dismissal or the next
        # tunnel press replaces this.
        self._last_action: dict | None = self._restore_last_action()

    def _redact(self, text: str) -> str:
        out = str(text or "")
        for value in self._private_values:
            out = out.replace(value, "[kept private]")
        # Invite codes never go to tailscale, but its output is written to
        # disk, so scrub their shape anyway.
        return re.sub(r"swarm(?:-[A-Za-z2-7]{4}){4,}", "[kept private]", out)

    def _write_tunnel_log(self, record: dict) -> None:
        if self.log_path is None:
            return
        try:
            with _file_lock(self.log_path):
                with open(self.log_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False,
                                            separators=(",", ":")) + "\n")
                try:
                    self.log_path.chmod(0o600)
                except OSError:
                    pass
        except OSError:
            pass  # The panel result still stands if the log cannot be written.

    def _restore_last_action(self) -> dict | None:
        """Bring back an undismissed result after a bridge restart."""
        if self.log_path is None:
            return None
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        latest, dismissed = None, set()
        for line in lines[-200:]:
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not isinstance(item, dict):
                continue
            if item.get("event") == "tunnel_action" and isinstance(item.get("result"), dict):
                latest = item["result"]
            elif item.get("event") == "tunnel_result_dismissed":
                dismissed.add(str(item.get("id") or ""))
        if latest and str(latest.get("id") or "") not in dismissed:
            return latest
        return None

    def last_action(self) -> dict | None:
        with self._lock:
            return json.loads(json.dumps(self._last_action)) if self._last_action else None

    def dismiss_action(self, action_id: str = "") -> dict | None:
        with self._lock:
            if self._last_action and (not action_id
                                      or action_id == self._last_action.get("id")):
                dismissed = str(self._last_action.get("id") or "")
                self._last_action = None
                self._write_tunnel_log({
                    "ts": round(time.time(), 3),
                    "event": "tunnel_result_dismissed", "id": dismissed})
            return self.last_action()

    def _record_action(self, action: str, result: dict, runs: list[dict]) -> dict:
        ok = result.get("state") == ("on" if action == "on" else "off")
        now = time.time()
        kept = {
            "id": secrets.token_hex(8),
            "ts": round(now, 3),
            "time": datetime.fromtimestamp(now, timezone.utc).isoformat().replace("+00:00", "Z"),
            "action": action,
            "ok": ok,
            "state": result.get("state"),
            "url": result.get("url"),
            "message": result.get("message") or "",
            "fix": result.get("fix"),
            "fix_command": result.get("fix_command"),
            "help_url": result.get("help_url"),
            "policy_url": result.get("policy_url"),
            "detail": self._redact(result.get("detail") or "") or None,
            "log_path": str(self.log_path) if self.log_path else None,
        }
        self._last_action = kept
        self._write_tunnel_log({
            "ts": kept["ts"], "time": kept["time"], "event": "tunnel_action",
            "action": action, "ok": ok, "result": kept,
            # Raw tailscale commands and output, private values scrubbed, so
            # the last failure can still be read with the panel long closed.
            "runs": runs,
        })
        return dict(kept)

    def _run(self, args: list[str], timeout: float = 15.0) -> tuple[int, str, str] | None:
        binary = shutil.which("tailscale")
        result: tuple[int, str, str] | None
        if not binary:
            result = None
        else:
            try:
                done = subprocess.run([binary, *args], capture_output=True, text=True,
                                      timeout=timeout)
                result = done.returncode, done.stdout or "", done.stderr or ""
            except subprocess.TimeoutExpired as e:
                out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
                err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
                result = 124, out, err or "tailscale took too long to answer"
            except OSError as e:
                result = 1, "", str(e)
        if self._action_runs is not None:
            code, out, err = result if result is not None else (None, "", "tailscale was not found on PATH")
            self._action_runs.append({
                "command": ["tailscale", *args], "returncode": code,
                "stdout": self._redact(out), "stderr": self._redact(err)})
        return result

    def _state(self, state: str, url: str | None = None, detail: str = "",
               public_port: int = 443, help_url: str | None = None) -> dict:
        out = {"state": state, "on": state == "on", "url": url,
               "public_port": public_port, **_tunnel_guidance(state, detail)}
        if detail:
            out["detail"] = self._redact(detail)
        if help_url:
            out["help_url"] = help_url
        return out

    def status(self, force: bool = False) -> dict:
        with self._lock:
            if not force and self._cache and time.monotonic() - self._cache[0] < 3.0:
                return dict(self._cache[1])
            result = self._status_uncached()
            self._cache = (time.monotonic(), result)
            return dict(result)

    def _status_uncached(self) -> dict:
        run = self._run(["status", "--json"])
        if run is None:
            return self._state("not_installed")
        code, out, err = run
        if code != 0:
            text = (err or out).strip()
            return self._state(_classify_tailscale_error(text), detail=text[:4000])
        try:
            node = json.loads(out or "{}")
        except ValueError:
            return self._state("error", detail="its status was not understood")
        backend = str(node.get("BackendState") or "")
        if backend != "Running":
            return self._state("not_signed_in")
        tailnet = node.get("CurrentTailnet") or {}
        if tailnet.get("MagicDNSEnabled") is False:
            return self._state("not_enabled")

        run = self._run(["funnel", "status", "--json"])
        if run is None:
            return self._state("not_installed")
        code, out, err = run
        if code != 0:
            text = (err or out).strip()
            # An empty serve config is simply off on some Tailscale versions.
            if "no serve config" in text.casefold() or "not running" in text.casefold():
                return self._state("off")
            return self._state(_classify_tailscale_error(text), detail=text[:4000])
        try:
            config = json.loads(out or "{}") or {}
        except ValueError:
            return self._state("error", detail="its funnel status was not understood")
        return self._parse_funnel_config(config)

    def _parse_funnel_config(self, config: dict) -> dict:
        allow = config.get("AllowFunnel") or {}
        web = config.get("Web") or {}
        other = None
        for host_port, site in web.items():
            if not isinstance(site, dict) or not allow.get(host_port):
                continue
            handlers = site.get("Handlers") or {}
            root = handlers.get("/") or {}
            proxy = str(root.get("Proxy") or "")
            if not proxy:
                continue
            host, _, port_text = str(host_port).rpartition(":")
            try:
                public_port = int(port_text)
            except ValueError:
                host, public_port = str(host_port), 443
            target_port = urlparse(proxy).port
            if target_port == self.chat_port:
                suffix = "" if public_port == 443 else f":{public_port}"
                return self._state("on", url=f"https://{host}{suffix}/",
                                   public_port=public_port)
            other = self._state("other_service", public_port=public_port)
        return other or self._state("off")

    def _after_change(self, run: tuple[int, str, str] | None) -> dict:
        if run is None:
            return self._state("not_installed")
        code, out, err = run
        self._cache = None
        if code == 0:
            return self.status(force=True)
        text = (err or out).strip()
        state = _classify_tailscale_error(text)
        # First-time Funnel setup often prints the exact admin page to open.
        match = re.search(r"https://login\.tailscale\.com/\S+", text)
        return self._state(state, detail=text[:4000],
                           help_url=match.group(0).rstrip(").,") if match else None)

    def _enable_uncached(self) -> dict:
        current = self._status_uncached()
        if current["state"] in {"on", "other_service", "not_installed",
                                "not_signed_in", "not_enabled"}:
            self._cache = (time.monotonic(), current)
            return dict(current)
        return self._after_change(self._run(["funnel", "--bg", str(self.chat_port)],
                                            timeout=30.0))

    def _disable_uncached(self) -> dict:
        current = self._status_uncached()
        if current["state"] != "on":
            self._cache = (time.monotonic(), current)
            return dict(current)
        port = int(current.get("public_port") or 443)
        return self._after_change(self._run(
            ["funnel", f"--https={port}", "--set-path=/", "off"], timeout=30.0))

    def _act(self, action: str) -> dict:
        with self._lock:
            self._action_runs = []
            try:
                result = (self._enable_uncached() if action == "on"
                          else self._disable_uncached())
            finally:
                runs, self._action_runs = self._action_runs, None
            self._record_action(action, result, runs)
            return result

    def enable(self) -> dict:
        return self._act("on")

    def disable(self) -> dict:
        return self._act("off")

def build_invite_message(name: str, link: str, code: str) -> str:
    """The ready-to-send tester message. Only built around a real link."""
    return (
        f"Hi {name}, want to test SwarmNet Chat?\n\n"
        "SwarmNet pools spare PCs into one AI swarm, so a model too big for "
        "one machine can run split across several. Right now it is a small "
        "closed test running on Paul's own PCs.\n\n"
        f"Link: {link}\n"
        f"Your private code: {code}\n\n"
        "Open the link, enter the code once, and chat. You can add it to "
        "your home screen like an app.\n\n"
        "The honest part: chats are logged with your name on Paul's "
        "coordinator PC so he can see what works and improve it, so do not "
        "send anything private. Answers may be slow, or unavailable when "
        "the PCs are busy or off. Tell Paul what felt good and what broke."
    )


def fetch_coordinator_json(config: MobileConfig, path: str, timeout: float = 8.0) -> dict:
    req = urllib.request.Request(
        config.coordinator_url + path,
        method="GET",
        headers={"Accept": "application/json", "User-Agent": "SwarmNet-MobileBridge/0.1"},
    )
    # No Origin header is forwarded. The request is made by this bridge
    # on the coordinator PC, to a loopback coordinator URL, so the
    # coordinator local-only check sees the truth.
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read(MAX_BODY) or b"{}")
    return data if isinstance(data, dict) else {}


# ---------- owner panel, loopback only, never on the chat port ----------
#
# Funnel traffic arrives at the chat bridge from loopback, so a loopback
# check on the chat port cannot tell Paul's browser from the internet. The
# panel therefore lives on its own port bound to 127.0.0.1, and the tunnel
# only ever exposes the chat port. Admin routes do not exist on the chat
# port at all.

class AdminServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, bridge: MobileServer):
        self.bridge = bridge
        self.funnel = TailscaleFunnel(
            bridge.server_address[1], bridge.config.tunnel_log_path,
            private_values=(bridge.config.pin,))
        super().__init__(("127.0.0.1", int(port)), AdminHandler)


class AdminHandler(BaseHTTPRequestHandler):
    server: AdminServer
    server_version = "SwarmNetMobileAdmin/0.1"
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    @property
    def bridge(self) -> MobileServer:
        return self.server.bridge

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "connect-src 'self'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'",
        )
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, separators=(",", ":")).encode(),
                   "application/json; charset=utf-8")

    def _error(self, code: int, message: str) -> None:
        self.close_connection = True
        self._json(code, {"error": message})

    def _same_site_post(self) -> bool:
        # Same brake as the chat page: a custom header a cross-site browser
        # request cannot add without a CORS preflight this server never
        # grants, plus an exact Origin match when one is present.
        if self.headers.get("X-SwarmNet-Admin") != "1":
            self._error(HTTPStatus.FORBIDDEN, "Open the owner panel from this PC and try again.")
            return False
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc.lower() != (self.headers.get("Host") or "").lower():
            self._error(HTTPStatus.FORBIDDEN, "Open the owner panel from this PC and try again.")
            return False
        return True

    def _read_json(self) -> dict | None:
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "The request was not understood.")
            return None
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > 64 << 10:
            self._error(HTTPStatus.BAD_REQUEST, "The request was not understood.")
            return None
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, UnicodeDecodeError):
            self._error(HTTPStatus.BAD_REQUEST, "The request was not understood.")
            return None
        if not isinstance(data, dict):
            self._error(HTTPStatus.BAD_REQUEST, "The request was not understood.")
            return None
        return data

    def _swarm(self) -> dict:
        config = self.bridge.config
        try:
            chat = fetch_coordinator_json(config, "/api/chat/status", timeout=4.0)
        except Exception:
            return {"connected": False, "nodes_online": None, "model": None,
                    "model_state": "coordinator_down", "model_available": False,
                    "message": "The coordinator is not answering. Start SwarmNet on this PC."}
        nodes_online = None
        try:
            snapshot = fetch_coordinator_json(config, "/api/mobile/public-snapshot", timeout=4.0)
            count = snapshot.get("nodes_online")
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                nodes_online = count
        except Exception:
            pass
        available = chat.get("available") is True
        if available:
            state, message = "ready", "Coordinator answering. The model can answer."
        elif chat.get("serving") is True:
            state, message = "loading", "Coordinator answering. The model is still loading."
        else:
            state, message = "not_serving", "Coordinator answering. No model is being served yet."
        return {"connected": True, "nodes_online": nodes_online,
                "model": str(chat.get("model") or "") or None, "model_state": state,
                "model_available": available, "message": message}

    def _state(self) -> dict:
        events = self.bridge.event_log.read()
        summary = summarize_events(events)
        by_name = {row["user"]: row for row in summary["users"]}
        profiles = []
        for record in self.bridge.invites.list():
            row = by_name.get(str(record.get("name") or ""), {})
            profiles.append({
                "id": str(record.get("id") or ""),
                "name": str(record.get("name") or ""),
                "state": InviteStore.state(record),
                "used": int(record.get("used") or 0),
                "message_cap": int(record.get("message_cap") or 0),
                "per_hour_cap": int(record.get("per_hour_cap") or 0),
                "created_at": int(record.get("created_at") or 0),
                "expires_at": int(record.get("expires_at") or 0),
                "redeemed": bool(record.get("redeemed_at")),
                "last_active": row.get("last_active") or None,
            })
        profiles.sort(key=lambda x: (x["state"] != "active", x["name"].casefold()))
        recent = [
            {"ts": e.get("ts"), "user": str(e.get("user") or "Unknown"),
             "event": str(e.get("event") or "")}
            for e in events[-20:][::-1]
        ]
        return {
            "swarm": self._swarm(),
            "tunnel": self.server.funnel.status(),
            # Apart from live status on purpose: polls refresh "tunnel"
            # and can never erase the last button press result.
            "tunnel_action": self.server.funnel.last_action(),
            "tunnel_log_path": str(self.bridge.config.tunnel_log_path),
            "running_as": ("service" if os.environ.get("SWARMNET_MOBILE_RUN") == "service"
                           else "terminal"),
            "uptime_s": round(time.monotonic() - self.bridge.started_at),
            "chat_port": self.bridge.server_address[1],
            "profiles": profiles,
            "stats": summary,
            "recent": recent,
            "log_path": str(self.bridge.config.event_log_path),
            "defaults": {"days": DEFAULT_INVITE_DAYS,
                         "messages": DEFAULT_INVITE_MESSAGES,
                         "per_hour": DEFAULT_INVITE_PER_HOUR},
        }

    def _create_profile(self) -> None:
        data = self._read_json()
        if data is None:
            return
        try:
            record, code = self.bridge.invites.create(
                str(data.get("name") or ""),
                int(data.get("days") or DEFAULT_INVITE_DAYS),
                int(data.get("messages") or DEFAULT_INVITE_MESSAGES),
                int(data.get("per_hour") or DEFAULT_INVITE_PER_HOUR),
            )
        except (ValueError, TypeError) as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e) or "That profile was not understood.")
            return
        self.bridge.event_log.write(
            "code_created", record["name"], "tester", record["id"],
            expires_at=record["expires_at"], message_cap=record["message_cap"],
            per_hour_cap=record["per_hour_cap"])
        tunnel = self.server.funnel.status()
        self._json(HTTPStatus.OK, {
            "id": record["id"], "name": record["name"], "code": code,
            "expires_at": record["expires_at"],
            "message_cap": record["message_cap"],
            "per_hour_cap": record["per_hour_cap"],
            "tunnel": tunnel,
            # A message is only composed around a link tailscale reported.
            "invite_message": (build_invite_message(record["name"], tunnel["url"], code)
                               if tunnel.get("on") and tunnel.get("url") else None),
        })

    def _invite_message(self) -> None:
        """Compose the send-ready message once a real link exists.

        The code travels only over this loopback panel, is never logged,
        and the link always comes from tailscale, never from the request.
        """
        data = self._read_json()
        if data is None:
            return
        tunnel = self.server.funnel.status()
        if not (tunnel.get("on") and tunnel.get("url")):
            self._json(HTTPStatus.OK, {"invite_message": None, "tunnel": tunnel})
            return
        name = " ".join(str(data.get("name") or "").split())[:60]
        code = str(data.get("code") or "").strip()
        if not name or not code:
            self._error(HTTPStatus.BAD_REQUEST, "A name and the code shown at creation are needed.")
            return
        self._json(HTTPStatus.OK, {
            "invite_message": build_invite_message(name, tunnel["url"], code),
            "tunnel": tunnel,
        })

    def _revoke(self) -> None:
        data = self._read_json()
        if data is None:
            return
        try:
            record = self.bridge.invites.revoke(str(data.get("id") or data.get("name") or ""))
        except ValueError as e:
            self._error(HTTPStatus.BAD_REQUEST, str(e))
            return
        self.bridge.event_log.write(
            "code_revoked", record["name"], "tester", record["id"],
            used=record.get("used", 0), message_cap=record.get("message_cap"))
        self._json(HTTPStatus.OK, {"revoked": True, "id": record["id"],
                                   "name": record["name"]})

    def _tunnel(self) -> None:
        data = self._read_json()
        if data is None:
            return
        tunnel = (self.server.funnel.enable() if data.get("on") is True
                  else self.server.funnel.disable())
        self._json(HTTPStatus.OK, {
            "tunnel": tunnel,
            "tunnel_action": self.server.funnel.last_action()})

    def _tunnel_dismiss(self) -> None:
        data = self._read_json()
        if data is None:
            return
        self._json(HTTPStatus.OK, {
            "tunnel_action": self.server.funnel.dismiss_action(
                str(data.get("id") or ""))})

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html", "/admin.html"}:
            try:
                body = (ROOT / "admin.html").read_bytes()
            except OSError:
                self._error(HTTPStatus.NOT_FOUND, "The owner panel page is missing.")
                return
            self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
        elif path == "/icon-192.png":
            try:
                self._send(HTTPStatus.OK, (ROOT / "icon-192.png").read_bytes(), "image/png")
            except OSError:
                self._error(HTTPStatus.NOT_FOUND, "Not found.")
        elif path == "/api/admin/state":
            self._json(HTTPStatus.OK, self._state())
        else:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_POST(self) -> None:
        if not self._same_site_post():
            return
        path = urlparse(self.path).path
        if path == "/api/admin/profiles":
            self._create_profile()
        elif path == "/api/admin/invite-message":
            self._invite_message()
        elif path == "/api/admin/revoke":
            self._revoke()
        elif path == "/api/admin/tunnel":
            self._tunnel()
        elif path == "/api/admin/tunnel/dismiss":
            self._tunnel_dismiss()
        else:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))  # No packet is sent. This picks the LAN-facing address.
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _shown_time(timestamp: float) -> str:
    return datetime.fromtimestamp(float(timestamp)).astimezone().strftime("%Y-%m-%d %H:%M %Z")


def _invite_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int | None:
    config_path = args.config.expanduser()
    store = InviteStore(invites_path_for(config_path))
    event_log = EventLog(event_log_path_for(config_path))
    try:
        if args.invite is not None:
            record, code = store.create(args.invite, args.days, args.messages, args.per_hour)
            event_log.write("code_created", record["name"], "tester", record["id"],
                            expires_at=record["expires_at"], message_cap=record["message_cap"],
                            per_hour_cap=record["per_hour_cap"])
            print(f"Invite for {record['name']} ({record['id']})")
            print(f"  Private code: {code}")
            print(f"  Expires:      {_shown_time(record['expires_at'])}")
            print(f"  Limits:       {record['message_cap']} messages total, "
                  f"{record['per_hour_cap']} per hour, one answer at a time")
            print("  This code is shown once. Only its SHA-256 hash was saved.")
            print("  Send the test link and this code separately when you can.")
            return 0
        if args.invites:
            records = store.list()
            if not records:
                print("No invites yet. Create one with --invite \"Name\".")
                return 0
            for record in records:
                state = InviteStore.state(record)
                print(f"{record['name']}  id={record['id']}  state={state}  "
                      f"used={record.get('used', 0)}/{record.get('message_cap')}  "
                      f"per_hour={record.get('per_hour_cap')}  "
                      f"expires={_shown_time(record.get('expires_at') or 0)}  "
                      f"revoked={'yes' if record.get('revoked') else 'no'}")
            return 0
        if args.revoke is not None:
            record = store.revoke(args.revoke)
            event_log.write("code_revoked", record["name"], "tester", record["id"],
                            used=record.get("used", 0), message_cap=record.get("message_cap"))
            print(f"Revoked invite {record['name']} ({record['id']}). "
                  "That tester is out on the next request, even with the link and cookie.")
            return 0
        if args.stats:
            print(format_stats(event_log.read(), event_log.path))
            return 0
    except ValueError as e:
        parser.error(str(e))
        return 2
    return None


# ---------- background service, so no terminal has to stay open ----------
#
# Linux only for this slice: the bridge runs on the Ubuntu coordinator
# laptop. A systemd user service needs no root, restarts on failure, and
# starts at login. Nothing here runs sudo.

SERVICE_NAME = "swarmnet-mobile"


def service_unit_path() -> Path:
    config_home = os.environ.get("XDG_CONFIG_HOME") or ""
    base = Path(config_home) if Path(config_home).is_absolute() else Path.home() / ".config"
    return base / "systemd" / "user" / f"{SERVICE_NAME}.service"


def _unit_value(value: object) -> str:
    """One ExecStart word, quoted only when it needs it, % escaped."""
    text = str(value).replace("%", "%%")
    if re.fullmatch(r"[A-Za-z0-9_@%+=:,./-]+", text):
        return text
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_service_unit(args: argparse.Namespace, python: str | None = None,
                       script: Path | None = None) -> str:
    script = (script or Path(__file__)).resolve()
    python = str(Path(python or sys.executable).resolve())
    command = [
        python, str(script),
        "--host", args.host, "--port", args.port,
        "--admin-port", args.admin_port,
        "--coordinator", args.coordinator,
        "--config", str(args.config.expanduser().absolute()),
        "--max-generations", args.max_generations,
    ]
    return (
        "[Unit]\n"
        "Description=SwarmNet Chat mobile bridge and owner panel\n"
        "After=network-online.target\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={str(script.parent).replace('%', '%%')}\n"
        "Environment=PYTHONUNBUFFERED=1\n"
        "Environment=SWARMNET_MOBILE_RUN=service\n"
        "ExecStart=" + " ".join(_unit_value(x) for x in command) + "\n"
        "Restart=on-failure\n"
        "RestartSec=3\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def _systemctl(*args: str) -> tuple[int, str, str] | None:
    binary = shutil.which("systemctl")
    if not binary:
        return None
    try:
        done = subprocess.run([binary, "--user", *args], capture_output=True,
                              text=True, timeout=30)
        return done.returncode, done.stdout or "", done.stderr or ""
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, "", str(e)


def _port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", int(port))) == 0


def _service_unavailable(detail: str = "") -> int:
    print("A background user service is not available on this PC"
          + (f": {detail}" if detail else "."))
    print("Nothing was installed, and no fragile daemon hack was used instead.")
    print("Run the bridge directly and keep that terminal open:")
    print(f"  {sys.executable} {Path(__file__).resolve()}")
    print("On Ubuntu, systemd user services normally work from a normal "
          "desktop login. If this is a container, WSL without systemd, or "
          "another system, use its own login autostart for that same command.")
    return 1


def install_service(args: argparse.Namespace) -> int:
    if not sys.platform.startswith("linux"):
        return _service_unavailable("this slice installs a Linux systemd user service only")
    probe = _systemctl("show-environment")
    if probe is None:
        return _service_unavailable("systemctl was not found")
    if probe[0] != 0:
        return _service_unavailable((probe[2] or probe[1]).strip()[:300]
                                    or "the systemd user manager did not answer")
    active = (_systemctl("is-active", "--quiet", f"{SERVICE_NAME}.service") or (1, "", ""))[0] == 0
    busy = [p for p in (args.port, args.admin_port) if _port_busy(p)]
    if busy and not active:
        print("The bridge already appears to be running on port "
              + " and ".join(str(p) for p in busy) + ".")
        print("Stop that copy first, Ctrl+C in its terminal, then run the "
              "install command again. Two copies cannot share the ports, "
              "and the service should be the only one left running.")
        return 1
    unit = service_unit_path()
    unit.parent.mkdir(parents=True, exist_ok=True)
    unit.write_text(build_service_unit(args), encoding="utf-8")
    for step in (("daemon-reload",), ("enable", f"{SERVICE_NAME}.service"),
                 (("restart" if active else "start"), f"{SERVICE_NAME}.service")):
        run = _systemctl(*step)
        if run is None or run[0] != 0:
            detail = ((run[2] or run[1]).strip() if run else "systemctl vanished")
            print(f"The service file was written to {unit}, but "
                  f"'systemctl --user {' '.join(step)}' failed: {detail}")
            print(f"See why with: systemctl --user status {SERVICE_NAME}")
            print(f"             journalctl --user -u {SERVICE_NAME} -n 50")
            return 1
    print("SwarmNet Chat bridge is running in the background. No terminal needs to stay open.")
    print(f"  Owner panel: http://127.0.0.1:{args.admin_port}/")
    print(f"  Service:     {unit}")
    print("  It starts at login and restarts itself if it fails.")
    print("")
    print("  The few commands that matter:")
    print(f"    systemctl --user status {SERVICE_NAME}")
    print(f"    systemctl --user restart {SERVICE_NAME}")
    print(f"    systemctl --user stop {SERVICE_NAME}")
    print(f"    journalctl --user -u {SERVICE_NAME} -f")
    print("")
    print("  After a reboot it starts when you log in. If you want it up "
          "before login too, run this once yourself:")
    print("    loginctl enable-linger $USER")
    print("  To remove it cleanly: rerun this program with --uninstall-service")
    return 0


def uninstall_service() -> int:
    unit = service_unit_path()
    if shutil.which("systemctl"):
        _systemctl("stop", f"{SERVICE_NAME}.service")
        _systemctl("disable", f"{SERVICE_NAME}.service")
    removed = unit.exists()
    unit.unlink(missing_ok=True)
    if shutil.which("systemctl"):
        _systemctl("daemon-reload")
    print("SwarmNet Chat bridge service stopped, disabled, and removed."
          if removed else
          "No SwarmNet Chat bridge service file was installed. Anything running under that name was stopped.")
    print("Your invites, PIN, and logs were kept. Run the bridge from a terminal any time.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the SwarmNet Chat phone bridge, or manage private tester invite codes.")
    parser.add_argument("--host", default="0.0.0.0",
                        help="address to listen on (default: all interfaces, for home Wi-Fi or Tailscale)")
    parser.add_argument("--port", type=int, default=8488)
    parser.add_argument("--admin-port", type=int, default=8489,
                        help="owner panel port, always bound to 127.0.0.1 only (default: 8489)")
    parser.add_argument("--coordinator", default=DEFAULT_COORDINATOR,
                        help="loopback coordinator URL on this PC")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reset-pin", action="store_true",
                        help="make a new owner PIN and unpair browsers that used the old cookie secret")
    parser.add_argument("--max-generations", type=int, default=DEFAULT_MAX_GENERATIONS,
                        help="global concurrent answers across owner and testers (default: 1)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--invite", metavar="NAME",
                         help="create one named tester code, print it once, and exit")
    actions.add_argument("--invites", action="store_true",
                         help="list named invites, expiry, usage, caps, and revoked state, then exit")
    actions.add_argument("--revoke", metavar="NAME_OR_ID",
                         help="revoke one invite by user name or id, then exit")
    actions.add_argument("--stats", action="store_true",
                         help="print per-user test stats from the local JSONL log, then exit")
    actions.add_argument("--install-service", action="store_true",
                         help="install, enable, and start a systemd user service so no terminal stays open, then exit")
    actions.add_argument("--uninstall-service", action="store_true",
                         help="stop, disable, and remove that user service, then exit")
    parser.add_argument("--days", type=int, default=DEFAULT_INVITE_DAYS,
                        help="days a new invite stays valid (default: 14)")
    parser.add_argument("--messages", type=int, default=DEFAULT_INVITE_MESSAGES,
                        help="total messages a new invite may send (default: 200)")
    parser.add_argument("--per-hour", type=int, default=DEFAULT_INVITE_PER_HOUR,
                        help="messages a new invite may send per rolling hour (default: 60)")
    args = parser.parse_args(argv)
    if args.max_generations < 1 or args.max_generations > 16:
        parser.error("--max-generations must be from 1 to 16")
        return 2
    if args.install_service:
        return install_service(args)
    if args.uninstall_service:
        return uninstall_service()
    invite_result = _invite_cli(args, parser)
    if invite_result is not None:
        return invite_result

    try:
        config = load_or_create_config(args.config.expanduser(), args.coordinator, args.reset_pin)
    except ValueError as e:
        parser.error(str(e))
        return 2

    server = MobileServer((args.host, args.port), config, args.max_generations)
    try:
        admin = AdminServer(args.admin_port, server)
    except OSError as e:
        server.server_close()
        print(f"The owner panel could not start on 127.0.0.1:{args.admin_port}: {e}")
        print("Something else may already use that port. Stop it, or pass --admin-port with a free port.")
        return 1
    threading.Thread(target=admin.serve_forever, daemon=True, name="owner-panel").start()
    shown_host = lan_ip() if args.host in {"0.0.0.0", ""} else args.host
    active = sum(1 for x in server.invites.list() if InviteStore.state(x) == "active")
    print("SwarmNet Chat mobile bridge")
    print(f"  Phone:       http://{shown_host}:{args.port}/")
    print(f"  This PC:     http://127.0.0.1:{args.port}/")
    print(f"  Owner panel: http://127.0.0.1:{args.admin_port}/  (this PC only, never through the tunnel)")
    print(f"  Coordinator: {config.coordinator_url} (loopback only)")
    print(f"  Owner PIN:   {config.pin}")
    print(f"  Invites:     {active} active private test code(s)")
    print(f"  Answers:     {args.max_generations} at a time across owner and testers")
    print(f"  Test log:    {config.event_log_path} (local only)")
    print("  The owner PIN is unlimited. Testers need their own private code.")
    print("  Make tester profiles and turn the public Tailscale link on in the owner panel.")
    print("  Never port-forward this server. Stop the tunnel or this bridge to kill a link.")
    print("  Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        admin.shutdown()
        admin.server_close()
        server.server_close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
