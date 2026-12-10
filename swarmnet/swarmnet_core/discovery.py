"""Find the coordinator on the local network without typing its IP.

The coordinator broadcasts a small UDP beacon every 2 seconds; the installer (and
anyone else) listens for it.
"""

from __future__ import annotations

import json
import socket
import threading
import time

BEACON_PORT = 8471
MAGIC = "SWARMNET-COORDINATOR"


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))   # no packet is sent; picks the LAN-facing address
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def start_beacon(http_port: int) -> None:
    def loop():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        while True:
            msg = json.dumps({"magic": MAGIC, "ip": lan_ip(), "port": http_port}).encode()
            try:
                sock.sendto(msg, ("255.255.255.255", BEACON_PORT))
            except OSError:
                pass
            time.sleep(2)

    threading.Thread(target=loop, daemon=True).start()


def find_coordinators(timeout: float = 6.0) -> list[str]:
    found: list[str] = []
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("", BEACON_PORT))
    except OSError:
        return found
    sock.settimeout(0.5)
    end = time.time() + timeout
    while time.time() < end:
        try:
            data, addr = sock.recvfrom(2048)
            d = json.loads(data)
            if d.get("magic") == MAGIC:
                url = f"http://{d.get('ip') or addr[0]}:{int(d.get('port', 8470))}"
                if url not in found:
                    found.append(url)
                    end = min(end, time.time() + 1.0)    # got one; wait briefly for others
        except (socket.timeout, ValueError):
            continue
    sock.close()
    return found
