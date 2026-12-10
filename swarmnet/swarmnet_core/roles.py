"""What each PC is in the swarm.

  coordinator  runs the dashboard. Sees other coordinators and every PC's shared GPU.
  node         a PC that shares its GPU with a coordinator (the standard node agent).
  chat         SwarmNet Chat: a chat window that can also supply GPU, but is never a coordinator.
  knowledge    a knowledge node (coming soon): holds and serves knowledge, never a coordinator.

A role is a label for people to read. It grants nothing: whether a PC may act as a coordinator is
proven by the libp2p handshake (the mesh program announces the capability itself), and a role
claimed in a heartbeat that arrived over the mesh is never "coordinator".
"""

from __future__ import annotations

import os

ROLES = ("coordinator", "node", "chat", "knowledge")
LABELS = {"coordinator": "Coordinator", "node": "GPU node", "chat": "Chat", "knowledge": "Knowledge node"}


def clean_role(value, default: str = "node", allow_coordinator: bool = True) -> str:
    r = value if isinstance(value, str) else ""
    r = r.strip().lower()
    if r not in ROLES:
        return default
    if r == "coordinator" and not allow_coordinator:
        return default
    return r


def own_role(default: str = "node") -> str:
    """This PC's role for its node agent: set by whatever starts the agent (the Windows service, SwarmNet Chat)."""
    return clean_role(os.environ.get("SWARMNET_ROLE"), default)


def can_coordinate(role: str) -> bool:
    return role == "coordinator"
