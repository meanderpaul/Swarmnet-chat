"""Code updates between your own PCs.

The coordinator hands out its own SwarmNet code as a package; each PC compares a
fingerprint of its code with it and installs a newer version by itself. A PC that
has a newer version (e.g. a fix copied onto it) offers it to the coordinator, and
it's installed everywhere only after you approve it on the dashboard.

Rules, so an update can't be used to plant anything:
  * only from your own coordinator, and the package must match its SHA-256;
  * only source and asset file types (no .exe / .dll / anything else), no paths
    outside the SwarmNet folder;
  * the Python environment (.venv), built programs (bin/, SwarmNet.exe), your settings
    and checkpoints (~/.swarmnet) are never touched.
This is for one owner's PCs. The public mesh never carries code.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_EXT = {".py", ".html", ".md", ".txt", ".json", ".jsonl", ".sh", ".cmd", ".cs", ".go", ".mod",
               ".png", ".ico", ".svg", ".css", ".js", ".toml", ".cfg", ".ini"}
ALLOWED_NAMES = {".gitignore", ".gitattributes"}
SKIP_DIRS = {".venv", "bin", "__pycache__", ".git", "node_modules", "brand"}
MAX_PACKAGE = 30 * 2**20
FLAVOR_FILE = "build-flavor.txt"
FULL_FLAVOR = "full"
CHAT_FLAVOR = "chat"
CHAT_MARKERS = {"chat_app.py", "chat_page.html", "chat_update.py", "chat_window.py"}
FULL_ONLY = {"swarmnet_core/dashboard.html", "swarmnet_core/coordinator.py", "swarmnet_core/panel.py"}


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v or "0")[:4]) or (0,)


def local_version(root: Path = ROOT) -> str:
    # Chat has its own version track. Desktop/Core keeps swarmnet_core.__version__.
    chat_version = root / "chat_version.py"
    if chat_version.exists() and flavor_of_root(root) == CHAT_FLAVOR:
        m = re.search(r'CHAT_VERSION\s*=\s*"([^"]+)"', chat_version.read_text())
        if m:
            return m.group(1)
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (root / "swarmnet_core" / "__init__.py").read_text())
    return m.group(1) if m else "0"


def _allowed(rel: PurePosixPath) -> bool:
    if any(part in SKIP_DIRS or part.startswith(".") and part not in ALLOWED_NAMES for part in rel.parts[:-1]):
        return False
    name = rel.name
    return name in ALLOWED_NAMES or (rel.suffix.lower() in ALLOWED_EXT and not name.endswith(".tmp"))


def flavor_of_names(names) -> str:
    """Which build a package or folder belongs to: "chat", "full", or "unknown".

    The chat build carries chat_app.py/chat_page.html at its root. The full
    dashboard build must never accept those files, and the chat build must
    never accept dashboard/coordinator files. A build-flavor.txt marker, when
    present, is authoritative and must agree with the files around it.
    """
    names = {str(n).replace("\\", "/") for n in names}
    has_chat = bool(names & CHAT_MARKERS)
    has_full = bool(names & FULL_ONLY)
    if has_chat and has_full:
        return "mixed"
    if has_chat:
        return CHAT_FLAVOR
    if has_full:
        return FULL_FLAVOR
    return "unknown"


def flavor_of_root(root: Path = ROOT) -> str:
    marker = root / FLAVOR_FILE
    if marker.exists():
        value = marker.read_text(encoding="utf-8", errors="ignore").strip().lower()
        if value in (FULL_FLAVOR, CHAT_FLAVOR):
            return value
    names = []
    for name in CHAT_MARKERS:
        if (root / name).exists():
            names.append(name)
    for name in FULL_ONLY:
        if (root / name).exists():
            names.append(name)
    return flavor_of_names(names)


def code_files(root: Path = ROOT) -> list[tuple[str, Path]]:
    out = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = PurePosixPath(p.relative_to(root).as_posix())
        if _allowed(rel):
            out.append((str(rel), p))
    return sorted(out)


def code_hash(root: Path = ROOT) -> str:
    """Fingerprint of the code itself (not file dates), the same on Windows and Linux."""
    h = hashlib.sha256()
    for rel, p in code_files(root):
        data = p.read_bytes()
        if rel.endswith((".py", ".html", ".md", ".txt", ".json", ".sh", ".cmd", ".cs", ".go", ".mod", ".css", ".js")):
            data = data.replace(b"\r\n", b"\n")
        h.update(rel.encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def build_package(root: Path = ROOT) -> tuple[bytes, str, str]:
    """(zip bytes, code hash, version)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, p in code_files(root):
            info = zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    return buf.getvalue(), code_hash(root), local_version(root)


def inspect_package(data: bytes, expected_flavor: str | None = None) -> tuple[str, str]:
    """Validate a package and return (code hash, version). Raises ValueError if it breaks the rules."""
    if len(data) > MAX_PACKAGE:
        raise ValueError("update package too large")
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ValueError("not a valid update package")
    names = z.namelist()
    for n in names:
        rel = PurePosixPath(n)
        if n.startswith("/") or "\\" in n or ".." in rel.parts or re.match(r"^[A-Za-z]:", n):
            raise ValueError(f"unsafe path in update: {n}")
        if not _allowed(rel):
            raise ValueError(f"file type not allowed in an update: {n}")
    if "swarmnet.py" not in names or "swarmnet_core/__init__.py" not in names:
        raise ValueError("not a SwarmNet package")
    flavor = flavor_of_names(names)
    if FLAVOR_FILE in names:
        marker = z.read(FLAVOR_FILE).decode("utf-8", "ignore").strip().lower()
        if marker not in (FULL_FLAVOR, CHAT_FLAVOR):
            raise ValueError("update package has an unknown build flavor")
        if flavor not in ("unknown", marker):
            raise ValueError("update package build flavor does not match its files")
        flavor = marker
    if flavor == "mixed":
        raise ValueError("update package mixes the dashboard and chat builds")
    if expected_flavor and flavor != expected_flavor:
        raise ValueError(f"update package is the {flavor} build, not the {expected_flavor} build")
    h = hashlib.sha256()
    for rel in sorted(names):
        d = z.read(rel)
        if rel.endswith((".py", ".html", ".md", ".txt", ".json", ".sh", ".cmd", ".cs", ".go", ".mod", ".css", ".js")):
            d = d.replace(b"\r\n", b"\n")
        h.update(rel.encode() + b"\0" + hashlib.sha256(d).digest())
    if flavor == CHAT_FLAVOR and "chat_version.py" in names:
        m = re.search(rb'CHAT_VERSION\s*=\s*"([^"]+)"', z.read("chat_version.py"))
        if m:
            return h.hexdigest(), m.group(1).decode()
    m = re.search(rb'__version__\s*=\s*"([^"]+)"', z.read("swarmnet_core/__init__.py"))
    return h.hexdigest(), (m.group(1).decode() if m else "0")


def install_package(data: bytes, expected_hash: str | None = None, root: Path = ROOT,
                    expected_flavor: str | None = None) -> dict:
    """Check and install a package over this SwarmNet folder. Returns what changed."""
    pkg_hash, version = inspect_package(data, expected_flavor=expected_flavor)
    if expected_hash and pkg_hash != expected_hash:
        raise ValueError("update package doesn't match its fingerprint")
    z = zipfile.ZipFile(io.BytesIO(data))
    old_req = (root / "requirements-node.txt").read_bytes() if (root / "requirements-node.txt").exists() else b""
    changed = []
    for rel in z.namelist():
        dest = root / rel
        new = z.read(rel)
        if dest.exists() and dest.read_bytes().replace(b"\r\n", b"\n") == new.replace(b"\r\n", b"\n"):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".upd")
        tmp.write_bytes(new)
        for _ in range(40):                       # Windows: retry if something has the file open
            try:
                tmp.replace(dest)
                break
            except PermissionError:
                import time
                time.sleep(0.05)
        else:
            raise PermissionError(f"couldn't replace {rel} (file in use)")
        changed.append(rel)
    new_req = (root / "requirements-node.txt").read_bytes() if (root / "requirements-node.txt").exists() else b""
    return {"version": version, "hash": pkg_hash, "changed": changed,
            "requirements_changed": old_req.replace(b"\r\n", b"\n") != new_req.replace(b"\r\n", b"\n")}


def after_install(result: dict, log=print) -> None:
    """Redo only what an update actually affected."""
    import subprocess
    import sys
    changed = result.get("changed", [])
    if result.get("requirements_changed") and ".venv" in sys.executable:
        log("installing updated Python libraries (this can take a few minutes)")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements-node.txt")],
                           capture_output=True, text=True)
        log("libraries updated" if r.returncode == 0 else f"library update failed: {r.stderr[-300:]}")
    installer = str(ROOT / "swarmnet_core" / "installer.py")
    flags = 0x00000008 | 0x00000200 if sys.platform == "win32" else 0   # DETACHED_PROCESS | NEW_PROCESS_GROUP
    mesh_bin = ROOT / "bin" / ("swarmnet-mesh.exe" if sys.platform == "win32" else "swarmnet-mesh")
    if any(c.startswith("mesh/") for c in changed) and mesh_bin.exists():
        log("the mesh program changed — rebuilding it in the background")
        subprocess.Popen([sys.executable, installer, "--rebuild-mesh"], cwd=str(ROOT), creationflags=flags,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    if sys.platform == "win32" and any(c.startswith("scripts/") and c.endswith(".cs") for c in changed) and (ROOT / "SwarmNet.exe").exists():
        log("SwarmNet.exe changed — rebuilding it in the background")
        subprocess.Popen([sys.executable, installer, "--rebuild-exe"], cwd=str(ROOT), creationflags=flags,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
