package main

// Two real libp2p hosts on localhost: the real membership handshake, then the real
// /swarmnet/coord/1.0.0 protocol against fake dashboards. No internet or DHT needed.

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

type coordSeen struct {
	mu          sync.Mutex
	body, token string
	peer        string
}

// coordDashboard answers only the peering path, like the real dashboard's /api/mesh/peer.
func coordDashboard(t *testing.T, s *coordSeen, answer string) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != coordPath {
			http.NotFound(w, r)
			return
		}
		b, _ := io.ReadAll(r.Body)
		s.mu.Lock()
		s.body, s.token, s.peer = string(b), r.Header.Get("X-SwarmNet-Token"), r.Header.Get("X-SwarmNet-Peer")
		s.mu.Unlock()
		_, _ = w.Write([]byte(answer))
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func TestCoordinatorsExchangeSummaries(t *testing.T) {
	key := newKey()
	var sa, sb coordSeen
	a := testNode(t, key, coordDashboard(t, &sa, `{"name":"alpha"}`))
	b := testNode(t, key, coordDashboard(t, &sb, `{"name":"bravo"}`))
	a.h.SetStreamHandler(coordProto, a.handleCoord)
	b.h.SetStreamHandler(coordProto, b.handleCoord)
	connect(t, a, b)
	peers := a.coordinatorPeers()
	if len(peers) != 1 || peers[0].ID != b.h.ID().String() || peers[0].Path != "direct" {
		t.Fatalf("a should see exactly b as a coordinator, got %+v", peers)
	}
	out, err := a.coordExchange(context.Background(), b.h.ID(), []byte(`{ "name": "alpha" }`))
	if err != nil {
		t.Fatal(err)
	}
	if string(out) != `{"name":"bravo"}` {
		t.Fatalf("a got %q", out)
	}
	sb.mu.Lock()
	defer sb.mu.Unlock()
	if sb.body != `{"name":"alpha"}` || sb.token != "tok" || sb.peer != a.h.ID().String() {
		t.Fatalf("b's dashboard got body %q token %q peer %q", sb.body, sb.token, sb.peer)
	}
}

func TestChatPCsAreNotCoordinators(t *testing.T) {
	key := newKey()
	var s coordSeen
	coord := testNode(t, key, coordDashboard(t, &s, `{"name":"alpha"}`))
	coord.h.SetStreamHandler(coordProto, coord.handleCoord)
	chat := testNode(t, key, "") // a chat or knowledge PC: no dashboard, no coordinator capability
	connect(t, chat, coord)
	if _, err := chat.coordExchange(context.Background(), coord.h.ID(), []byte(`{}`)); err == nil {
		t.Fatal("a PC without a dashboard must not be able to peer as a coordinator")
	}
	// Even a hand-made request is refused by the coordinator, because the sender never announced "coordinator".
	chat.coordUpstream = "http://127.0.0.1:1"
	if _, err := chat.coordExchange(context.Background(), coord.h.ID(), []byte(`{}`)); err == nil {
		t.Fatal("the coordinator must refuse a requester that is not a coordinator")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.body != "" {
		t.Fatalf("nothing from a non-coordinator may reach the dashboard, got %q", s.body)
	}
}

func TestCoordExchangeRejectsBadInput(t *testing.T) {
	key := newKey()
	var s coordSeen
	a := testNode(t, key, coordDashboard(t, &s, `{"name":"alpha"}`))
	b := testNode(t, key, coordDashboard(t, &s, `{"name":"bravo"}`))
	a.h.SetStreamHandler(coordProto, a.handleCoord)
	b.h.SetStreamHandler(coordProto, b.handleCoord)
	connect(t, a, b)
	for _, body := range []string{`[1]`, `not json`, `"x"`, `{"pad":"` + strings.Repeat("x", maxCoordReq) + `"}`} {
		if _, err := a.coordExchange(context.Background(), b.h.ID(), []byte(body)); err == nil {
			t.Fatalf("body %.30q should be refused", body)
		}
	}
}
