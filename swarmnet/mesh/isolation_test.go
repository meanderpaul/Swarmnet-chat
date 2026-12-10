package main

import "testing"

// Regression guard for the Dec 10, 2026 runnervmadfh8 incident: a GitHub
// Actions background-Chat smoke test joined the live public swarm.
func TestRunnervmadfh8CIIsolation(t *testing.T) {
	env := func(values map[string]string) func(string) string {
		return func(key string) string { return values[key] }
	}

	if _, err := loadSwarmFromEnv(env(map[string]string{"GITHUB_ACTIONS": "true"})); err == nil {
		t.Fatal("CI without isolation must fail closed")
	}
	if _, err := loadSwarmFromEnv(env(map[string]string{
		"CI": "true", "SWARMNET_TEST_SWARM": "1",
		"SWARMNET_TEST_SWARM_ID": "short", "SWARMNET_DISABLE_PUBLIC_BOOTSTRAP": "1",
	})); err == nil {
		t.Fatal("CI with malformed test swarm ID must fail closed")
	}

	c, err := loadSwarmFromEnv(env(map[string]string{
		"GITHUB_ACTIONS": "true", "CI": "true",
		"SWARMNET_TEST_SWARM": "1",
		"SWARMNET_TEST_SWARM_ID": "ci-0123456789abcdef0123456789abcdef",
		"SWARMNET_DISABLE_PUBLIC_BOOTSTRAP": "1",
	}))
	if err != nil {
		t.Fatalf("isolated CI config rejected: %v", err)
	}
	if !c.Isolated {
		t.Fatal("isolated CI config must set Isolated")
	}
	if len(c.Bootstrap) != 0 || len(c.Relays) != 0 {
		t.Fatalf("isolated CI config must ignore bootstrap/relays: %+v", c)
	}
	if c.Key == publicSwarm().Key {
		t.Fatal("isolated CI key must not equal public swarm key")
	}
	if namespace(c) == namespace(publicSwarm()) {
		t.Fatal("isolated CI rendezvous must not equal public rendezvous")
	}

	normal, err := loadSwarmFromEnv(env(map[string]string{}))
	if err != nil {
		t.Fatalf("normal config rejected: %v", err)
	}
	if normal.Isolated || normal.Key != publicSwarm().Key {
		t.Fatal("normal install must preserve one open public swarm auto-join")
	}
}
