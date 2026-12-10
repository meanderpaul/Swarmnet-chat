"""Fail-closed CI isolation for SwarmNet Chat smoke tests.

Regression guard for the Dec 10, 2026 runnervmadfh8 incident: a GitHub
Actions background-Chat smoke test joined Paul's live public swarm because CI
used the same public swarm derivation and public DHT bootstrap as a normal
install.

Normal installs are unchanged: outside CI/test mode, Chat still auto-joins the
one open public swarm with no invite. In CI, every Chat/node/mesh launch must
carry an ephemeral test-swarm identity and explicitly disable public
bootstrap. Missing or malformed isolation is an error before any child starts.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping

TEST_SWARM_ENV = "SWARMNET_TEST_SWARM"
TEST_SWARM_ID_ENV = "SWARMNET_TEST_SWARM_ID"
DISABLE_PUBLIC_BOOTSTRAP_ENV = "SWARMNET_DISABLE_PUBLIC_BOOTSTRAP"
PUBLIC_SWARM_PHRASE = "swarmnet-public-swarm-v1"
TEST_SWARM_PREFIX = "swarmnet-ci-test-swarm-v1:"
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{15,127}$")


class CiIsolationError(RuntimeError):
    """Raised before launch when CI isolation is absent or unsafe."""


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def is_ci(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return _truthy(env.get("GITHUB_ACTIONS")) or _truthy(env.get("CI"))


def test_swarm_id(env: Mapping[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    return (env.get(TEST_SWARM_ID_ENV) or "").strip()


def isolation_enabled(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return (
        _truthy(env.get(TEST_SWARM_ENV))
        and bool(_ID_RE.fullmatch(test_swarm_id(env)))
        and _truthy(env.get(DISABLE_PUBLIC_BOOTSTRAP_ENV))
    )


def public_swarm_key_hex() -> str:
    return hashlib.sha256(PUBLIC_SWARM_PHRASE.encode()).hexdigest()


def test_swarm_key_hex(env: Mapping[str, str] | None = None) -> str:
    """Derive the ephemeral CI swarm key. Never log the returned value."""
    swarm_id = test_swarm_id(env)
    if not _ID_RE.fullmatch(swarm_id):
        raise CiIsolationError("CI test swarm ID is missing or malformed")
    return hashlib.sha256((TEST_SWARM_PREFIX + swarm_id).encode()).hexdigest()


def public_rendezvous() -> str:
    digest = hashlib.sha256(
        ("swarmnet-rendezvous-v1:" + public_swarm_key_hex()).encode()
    ).hexdigest()
    return "swarmnet/" + digest[:24]


def test_rendezvous(env: Mapping[str, str] | None = None) -> str:
    digest = hashlib.sha256(
        ("swarmnet-rendezvous-v1:" + test_swarm_key_hex(env)).encode()
    ).hexdigest()
    return "swarmnet/" + digest[:24]


def require_ci_isolation(
    env: Mapping[str, str] | None = None, *, launch: str = "SwarmNet"
) -> bool:
    """Return True when isolated test mode is active.

    Outside CI, return False and preserve normal public-swarm behavior. In CI,
    fail closed unless the complete isolation contract is present and derives
    a key/rendezvous distinct from the live public swarm.
    """
    env = os.environ if env is None else env
    if not is_ci(env):
        return isolation_enabled(env)
    if not isolation_enabled(env):
        raise CiIsolationError(
            f"Refusing to launch {launch} in CI without isolated test swarm: "
            f"set {TEST_SWARM_ENV}=1, an ephemeral {TEST_SWARM_ID_ENV}, and "
            f"{DISABLE_PUBLIC_BOOTSTRAP_ENV}=1 (runnervmadfh8 regression guard)"
        )
    if test_swarm_key_hex(env) == public_swarm_key_hex():
        raise CiIsolationError("Refusing to launch in CI: test swarm key equals public swarm key")
    if test_rendezvous(env) == public_rendezvous():
        raise CiIsolationError("Refusing to launch in CI: test rendezvous equals public rendezvous")
    return True


def isolated_child_env(
    base: Mapping[str, str] | None = None, *, launch: str = "SwarmNet child"
) -> dict[str, str]:
    """Copy env for a child after enforcing the CI contract.

    The ephemeral ID is inherited by background Chat, node, and mesh children.
    It is not printed by this helper.
    """
    env = dict(os.environ if base is None else base)
    require_ci_isolation(env, launch=launch)
    return env
