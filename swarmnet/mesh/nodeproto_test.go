package main

// Runs two real libp2p hosts on localhost: the real membership handshake, then the real
// /swarmnet/node/1.0.0 protocol against a fake dashboard. No internet or DHT needed.

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/peer"
)

func testNode(t *testing.T, key []byte, upstream string) *node {
	t.Helper()
	h, err := libp2p.New(libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { h.Close() })
	n := &node{h: h, key: key, name: "t", swarm: &swarmConfig{Key: "00"},
		members: map[peer.ID]*member{}, relays: map[peer.ID]peer.AddrInfo{},
		rejected: map[peer.ID]time.Time{}, nodeRate: map[peer.ID]*bucket{},
		token: "tok", coordUpstream: upstream, started: time.Now()}
	h.SetStreamHandler(helloProto, n.handleHello)
	if upstream != "" {
		h.SetStreamHandler(nodeProto, n.handleNode)
	}
	return n
}

func connect(t *testing.T, a, b *node) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := a.h.Connect(ctx, peer.AddrInfo{ID: b.h.ID(), Addrs: b.h.Addrs()}); err != nil {
		t.Fatal(err)
	}
	if err := a.hello(ctx, b.h.ID()); err != nil {
		t.Fatalf("handshake: %v", err)
	}
	// The responder finishes its side of the handshake just after the initiator returns.
	for i := 0; i < 100 && !b.isMember(a.h.ID()); i++ {
		time.Sleep(20 * time.Millisecond)
	}
	if !b.isMember(a.h.ID()) {
		t.Fatal("the responder never accepted the member")
	}
}

type seen struct {
	mu          sync.Mutex
	body, token string
	peer        string
	calls       int
}

func dashboard(t *testing.T, s *seen, answer string) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		s.mu.Lock()
		s.body, s.token, s.peer = string(b), r.Header.Get("X-SwarmNet-Token"), r.Header.Get("X-SwarmNet-Peer")
		s.calls++
		s.mu.Unlock()
		if r.URL.Path != upstreamPath {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte(answer))
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func newKey() []byte {
	k := make([]byte, 32)
	_, _ = rand.Read(k)
	return k
}

func TestNodeHeartbeatRoundTrip(t *testing.T) {
	key := newKey()
	var s seen
	coord := testNode(t, key, dashboard(t, &s, `{ "settings": {"vram_cap_gb": 6},  "clear_exit": false }`))
	pc := testNode(t, key, "")
	if _, _, ok := pc.coordinatorPeer(); ok {
		t.Fatal("no coordinator should be known before the handshake")
	}
	connect(t, pc, coord)
	id, via, ok := pc.coordinatorPeer()
	if !ok || id != coord.h.ID() || via != "direct" {
		t.Fatalf("coordinator not found after the handshake: %v %q %v", id, via, ok)
	}
	out, via, err := pc.nodeHeartbeat(context.Background(), []byte(`{ "node_id": "abc",  "name": "desk" }`))
	if err != nil {
		t.Fatal(err)
	}
	if via != "direct" {
		t.Fatalf("path = %q", via)
	}
	var resp map[string]any
	if err := json.Unmarshal(out, &resp); err != nil || resp["settings"] == nil {
		t.Fatalf("bad answer %q: %v", out, err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.body != `{"node_id":"abc","name":"desk"}` {
		t.Fatalf("dashboard got %q", s.body)
	}
	if s.token != "tok" || s.peer != pc.h.ID().String() {
		t.Fatalf("dashboard headers: token %q peer %q", s.token, s.peer)
	}
}

func TestNodeHeartbeatNeedsMembership(t *testing.T) {
	var s seen
	coord := testNode(t, newKey(), dashboard(t, &s, `{}`))
	stranger := testNode(t, newKey(), "") // a different swarm key
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := stranger.h.Connect(ctx, peer.AddrInfo{ID: coord.h.ID(), Addrs: coord.h.Addrs()}); err != nil {
		t.Fatal(err)
	}
	if err := stranger.hello(ctx, coord.h.ID()); err == nil {
		t.Fatal("a peer with the wrong swarm key must not pass the handshake")
	}
	// Even if it forces the protocol, a non-member gets nothing through.
	stranger.mu.Lock()
	stranger.members[coord.h.ID()] = &member{ID: coord.h.ID(), Capabilities: []string{"coordinator"}}
	stranger.mu.Unlock()
	if _, _, err := stranger.nodeHeartbeat(ctx, []byte(`{"node_id":"x"}`)); err == nil {
		t.Fatal("a non-member's heartbeat was accepted")
	}
	if s.calls != 0 {
		t.Fatal("the dashboard must never see a non-member's heartbeat")
	}
}

func TestNodeHeartbeatRejectsBadInput(t *testing.T) {
	key := newKey()
	var s seen
	coord := testNode(t, key, dashboard(t, &s, `{}`))
	pc := testNode(t, key, "")
	connect(t, pc, coord)
	ctx := context.Background()
	if _, _, err := pc.nodeHeartbeat(ctx, []byte(`[1,2]`)); err == nil {
		t.Error("a JSON array must be refused")
	}
	if _, _, err := pc.nodeHeartbeat(ctx, []byte(`{"pad":"`+strings.Repeat("x", maxNodeReq)+`"}`)); err == nil {
		t.Error("an oversize heartbeat must be refused")
	}
	// A frame signed with the wrong key is refused by the coordinator.
	orig := pc.key
	pc.key = newKey()
	if _, _, err := pc.nodeHeartbeat(ctx, []byte(`{"node_id":"x"}`)); err == nil || !strings.Contains(err.Error(), "signature") {
		t.Errorf("a badly signed frame must be refused, got %v", err)
	}
	pc.key = orig
	// A stale timestamp is refused.
	old := time.Now().Add(-10 * time.Minute).Unix()
	body := []byte(`{"node_id":"x"}`)
	f := nodeFrame{V: 1, TS: old, Body: body, MAC: pc.nodeMAC("req", old, body, pc.h.ID(), coord.h.ID())}
	if _, err := coord.checkFrame("req", &f, pc.h.ID(), coord.h.ID()); err == nil {
		t.Error("an old frame must be refused")
	}
	// A frame meant for another peer cannot be replayed to this one.
	other := testNode(t, key, "")
	ts := time.Now().Unix()
	f = nodeFrame{V: 1, TS: ts, Body: body, MAC: pc.nodeMAC("req", ts, body, pc.h.ID(), other.h.ID())}
	if _, err := coord.checkFrame("req", &f, pc.h.ID(), coord.h.ID()); err == nil {
		t.Error("a frame signed for a different peer must be refused")
	}
	if s.calls != 0 {
		t.Fatalf("the dashboard saw %d bad heartbeats", s.calls)
	}
}

func TestNodeHeartbeatRateLimit(t *testing.T) {
	key := newKey()
	var s seen
	coord := testNode(t, key, dashboard(t, &s, `{}`))
	pc := testNode(t, key, "")
	connect(t, pc, coord)
	limited := 0
	for i := 0; i < 12; i++ {
		if _, _, err := pc.nodeHeartbeat(context.Background(), []byte(`{"node_id":"x"}`)); err != nil {
			if !strings.Contains(err.Error(), "too many") {
				t.Fatalf("unexpected error: %v", err)
			}
			limited++
		}
	}
	if limited == 0 || limited > 12-int(nodeBurst) {
		t.Fatalf("expected a burst of %v then limiting, got %d limited of 12", nodeBurst, limited)
	}
}

func TestNodeDashboardDownOrHuge(t *testing.T) {
	key := newKey()
	coord := testNode(t, key, "http://127.0.0.1:1") // nothing listens here
	pc := testNode(t, key, "")
	connect(t, pc, coord)
	if _, _, err := pc.nodeHeartbeat(context.Background(), []byte(`{"node_id":"x"}`)); err == nil ||
		!strings.Contains(err.Error(), "did not answer") {
		t.Fatalf("want a short 'did not answer' error, got %v", err)
	}
	var s seen
	huge := `{"x":"` + strings.Repeat("y", maxNodeResp+10) + `"}`
	coord2 := testNode(t, key, dashboard(t, &s, huge))
	connect(t, pc, coord2)
	pc.mu.Lock()
	delete(pc.members, coord.h.ID())
	pc.mu.Unlock()
	if _, _, err := pc.nodeHeartbeat(context.Background(), []byte(`{"node_id":"x"}`)); err == nil ||
		!strings.Contains(err.Error(), "too large") {
		t.Fatalf("an oversize answer must be refused, got %v", err)
	}
}

func TestParseUpstream(t *testing.T) {
	for _, ok := range []string{"http://127.0.0.1:8470", "http://localhost:8470/", " http://127.0.0.1:1 "} {
		if _, err := parseUpstream(ok); err != nil {
			t.Errorf("%q should be accepted: %v", ok, err)
		}
	}
	for _, bad := range []string{"https://127.0.0.1:8470", "http://192.168.1.5:8470", "http://example.com",
		"http://127.0.0.1:8470/api", "http://u:p@127.0.0.1:1", "127.0.0.1:8470", ""} {
		if _, err := parseUpstream(bad); err == nil {
			t.Errorf("%q must be refused", bad)
		}
	}
}
