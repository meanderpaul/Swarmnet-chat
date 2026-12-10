"""Build the auto-update package and its manifest from a laid-out SwarmNet Chat folder (CI runs this).

    python make_update.py <chat folder> <output folder>

Writes SwarmNetChat-update-<version>.zip (source and asset files only: the bundled Python, the built
programs and anything else the updater refuses are left out) and update.json.
"""

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

LEFT_OUT = {"python", "bin", "data", "__pycache__"}
FULL_ONLY = {"swarmnet_core/dashboard.html", "swarmnet_core/coordinator.py", "swarmnet_core/panel.py"}


def build(chat_dir: Path, out_dir: Path, exe_path: Path | None = None) -> dict:
    sys.path.insert(0, str(chat_dir))
    from swarmnet_core import updates
    files = []
    for rel, p in updates.code_files(chat_dir):
        if PurePosixPath(rel).parts[0] in LEFT_OUT or rel in FULL_ONLY or rel == "build-flavor.txt":
            continue
        files.append((rel, p))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, p in files:
            info = zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
        info = zipfile.ZipInfo("build-flavor.txt", date_time=(2020, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, b"chat\n")
    data = buf.getvalue()
    code_hash, version = updates.inspect_package(data, expected_flavor=updates.CHAT_FLAVOR)            # the same rules the app applies
    name = f"SwarmNetChat-update-{version}.zip"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_bytes(data)
    manifest = {"version": version, "file": name, "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data), "hash": code_hash}
    if exe_path is not None:
        exe_data = Path(exe_path).read_bytes()
        if exe_data[:2] != b"MZ":
            raise ValueError("one-file update is not a Windows executable")
        manifest.update({"exe_file": "SwarmNetChat.exe",
                         "exe_sha256": hashlib.sha256(exe_data).hexdigest(),
                         "exe_size": len(exe_data)})
    (out_dir / "update.json").write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    print(json.dumps(build(Path(sys.argv[1]), Path(sys.argv[2]),
                           Path(sys.argv[3]) if len(sys.argv) == 4 else None), indent=1))
