"""Regression tests for the Dec 10, 2026 runnervmadfh8 incident.

A GitHub Actions background-Chat smoke test joined Paul's live public swarm.
These tests pin the fail-closed contract: CI launches require an ephemeral
test swarm and disabled public bootstrap; normal installs still auto-join the
one open public swarm with no invite.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "swarmnet"))
sys.path.insert(0, str(ROOT / "chat-client"))

import chat_app  # noqa: E402
from swarmnet_core import test_isolation as iso  # noqa: E402

TEST_ID = "ci-0123456789abcdef0123456789abcdef"
ISOLATED = {
    "GITHUB_ACTIONS": "true",
    "CI": "true",
    "SWARMNET_TEST_SWARM": "1",
    "SWARMNET_TEST_SWARM_ID": TEST_ID,
    "SWARMNET_DISABLE_PUBLIC_BOOTSTRAP": "1",
}


class Runnervmadfh8CiIsolationTests(unittest.TestCase):
    def test_ci_without_isolation_fails_closed(self):
        for env in (
            {"GITHUB_ACTIONS": "true"},
            {"CI": "true", "SWARMNET_TEST_SWARM": "1"},
            {**ISOLATED, "SWARMNET_TEST_SWARM_ID": "short"},
            {**ISOLATED, "SWARMNET_DISABLE_PUBLIC_BOOTSTRAP": "0"},
        ):
            with self.subTest(env=sorted(env)):
                with self.assertRaises(iso.CiIsolationError):
                    iso.require_ci_isolation(env, launch="background Chat smoke")

    def test_isolated_key_and_rendezvous_are_not_public(self):
        self.assertTrue(iso.require_ci_isolation(ISOLATED))
        self.assertNotEqual(iso.test_swarm_key_hex(ISOLATED), iso.public_swarm_key_hex())
        self.assertNotEqual(iso.test_rendezvous(ISOLATED), iso.public_rendezvous())

    def test_normal_install_preserves_public_auto_join(self):
        self.assertFalse(iso.require_ci_isolation({}))
        self.assertFalse(iso.isolation_enabled({}))
        mesh = (ROOT / "swarmnet" / "mesh" / "main.go").read_text()
        self.assertIn("swarmnet-public-swarm-v1", mesh)
        self.assertIn("no invite code is needed", mesh)

    def test_background_mesh_and_node_children_inherit_isolation(self):
        with mock.patch.dict(os.environ, ISOLATED, clear=True):
            mesh_env = chat_app.isolated_child_env(launch="SwarmNet Chat mesh")
            node_env = chat_app.isolated_child_env(launch="SwarmNet Chat node agent")
        for env in (mesh_env, node_env):
            self.assertEqual(env["SWARMNET_TEST_SWARM"], "1")
            self.assertEqual(env["SWARMNET_TEST_SWARM_ID"], TEST_ID)
            self.assertEqual(env["SWARMNET_DISABLE_PUBLIC_BOOTSTRAP"], "1")

    def test_background_launch_aborts_before_children_without_isolation(self):
        app = chat_app.App.__new__(chat_app.App)
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}, clear=True):
            with self.assertRaises(iso.CiIsolationError):
                app.run(background=True)

    def test_workflow_generates_ephemeral_id_and_asserts_background_log(self):
        workflow = (ROOT / ".github" / "workflows" / "chat-ci.yml").read_text()
        docs = (ROOT / "docs" / "chat-ci-workflow.yml").read_text()
        self.assertEqual(workflow, docs)
        self.assertIn("runnervmadfh8 regression guard", workflow)
        self.assertIn("secrets.token_hex(16)", workflow)
        self.assertIn("[Guid]::NewGuid()", workflow)
        self.assertIn("::add-mask::", workflow)
        self.assertIn("SWARMNET_DISABLE_PUBLIC_BOOTSTRAP: '1'", workflow)
        self.assertIn("Background Chat smoke ran in isolated CI test swarm", workflow)
        self.assertIn("connected to the public libp2p network", workflow)
        self.assertIn("test_isolation.py", workflow)
        # Speed guards: stale branch runs cancel, tag/manual publish runs do
        # not, Ubuntu and Windows run in parallel, publish still needs both,
        # and smoke hangs fail bounded with diagnostics.
        self.assertIn("github.ref_type != 'tag'", workflow)
        self.assertIn("inputs.publish", workflow)
        self.assertNotIn("    needs: test\n", workflow)
        self.assertIn("needs: [test, windows]", workflow)
        self.assertIn("timeout-minutes: 6", workflow)
        self.assertIn("Wait-Bounded $install 45 'install'", workflow)
        self.assertIn("Smoke diagnostics on failure", workflow)

    def test_launch_paths_are_guarded(self):
        expectations = {
            "chat-client/chat_app.py": [
                'require_ci_isolation(launch="SwarmNet Chat mesh")',
                'isolated_child_env(launch="SwarmNet Chat node agent")',
                'launch="SwarmNet Chat background"',
            ],
            "chat-client/onefile_main.py": [
                'require_isolation("SwarmNet Chat installer smoke")',
                'require_isolation("SwarmNet Chat node smoke")',
                'require_isolation("SwarmNet Chat background"',
            ],
            "chat-client/chat_installer.py": [
                'require_ci_isolation(launch="SwarmNet Chat installer smoke")',
                'isolated_child_env(launch="SwarmNet Chat installer join")',
            ],
            "swarmnet/swarmnet_core/node.py": [
                'require_ci_isolation(launch="SwarmNet node agent")',
            ],
            "swarmnet/swarmnet_core/service.py": [
                'require_ci_isolation(launch="SwarmNet background service")',
            ],
            "swarmnet/swarmnet_core/client.py": [
                'require_ci_isolation(launch="SwarmNet client mesh")',
            ],
            "swarmnet/swarmnet_core/serving.py": [
                "isolated_child_env(launch=f\"SwarmNet serving {name}\")",
            ],
        }
        for rel, needles in expectations.items():
            text = (ROOT / rel).read_text()
            for needle in needles:
                with self.subTest(path=rel, needle=needle):
                    self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
