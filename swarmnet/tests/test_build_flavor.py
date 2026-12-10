import io, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarmnet_core import updates

def pkg(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()

BASE = {"swarmnet.py": "", "swarmnet_core/__init__.py": '__version__ = "1.0.0"\n'}

def test_chat_package_rejected_by_dashboard():
    data = pkg({**BASE, "chat_app.py": "", "build-flavor.txt": "chat\n"})
    try:
        updates.inspect_package(data, expected_flavor=updates.FULL_FLAVOR)
    except ValueError as e:
        assert "chat build" in str(e)
    else:
        raise AssertionError("chat package accepted as full")

def test_full_package_rejected_by_chat():
    data = pkg({**BASE, "swarmnet_core/dashboard.html": "", "build-flavor.txt": "full\n"})
    try:
        updates.inspect_package(data, expected_flavor=updates.CHAT_FLAVOR)
    except ValueError as e:
        assert "full build" in str(e)
    else:
        raise AssertionError("full package accepted as chat")

def test_mixed_package_rejected():
    data = pkg({**BASE, "chat_app.py": "", "swarmnet_core/dashboard.html": ""})
    try:
        updates.inspect_package(data)
    except ValueError as e:
        assert "mixes" in str(e)
    else:
        raise AssertionError("mixed package accepted")
