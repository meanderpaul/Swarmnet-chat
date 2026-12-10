package main

// Two real libp2p hosts on localhost: a TCP echo server on one is reached from the other through
// /swarmnet/pipe/1.0.0, and the rules (allowlist, members only, loopback only) are checked.

import (
	"io"
	"net"
	"strconv"
	"testing"
	"time"
)

func echoServer(t *testing.T) int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close() })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			go func() { defer c.Close(); _, _ = io.Copy(c, c) }()
		}
	}()
	return l.Addr().(*net.TCPAddr).Port
}

func roundTrip(t *testing.T, port int, msg string) (string, error) {
	c, err := net.DialTimeout("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)), 3*time.Second)
	if err != nil {
		return "", err
	}
	defer c.Close()
	_ = c.SetDeadline(time.Now().Add(5 * time.Second))
	if _, err := c.Write([]byte(msg)); err != nil {
		return "", err
	}
	buf := make([]byte, len(msg))
	_, err = io.ReadFull(c, buf)
	return string(buf), err
}

func TestPipeCarriesATrainingSocketBetweenMembers(t *testing.T) {
	key := newKey()
	a, b := testNode(t, key, ""), testNode(t, key, "")
	a.h.SetStreamHandler(pipeProto, a.handlePipe)
	b.h.SetStreamHandler(pipeProto, b.handlePipe)
	connect(t, a, b)
	echo := echoServer(t)
	if err := b.pipeSetAllow([]int{echo}, nil); err != nil { // nobody allowed yet
		t.Fatal(err)
	}
	lp, err := a.pipeOpen(peerPin(b.h.ID()), echo)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := roundTrip(t, lp, "hi"); err == nil {
		t.Fatalf("a peer nobody allowed must be refused, got %q", got)
	}
	if err := b.pipeSetAllow([]int{echo}, []string{peerPin(a.h.ID())}); err != nil {
		t.Fatal(err)
	}
	got, err := roundTrip(t, lp, "stage-0 activations")
	if err != nil || got != "stage-0 activations" {
		t.Fatalf("round trip through the mesh failed: %q %v", got, err)
	}
	if again, _ := a.pipeOpen(peerPin(b.h.ID()), echo); again != lp {
		t.Fatalf("the same peer and port must reuse one loopback port: %d vs %d", again, lp)
	}
}

func TestPipeRefusesPortsNobodyOpenedAndBadPorts(t *testing.T) {
	key := newKey()
	a, b := testNode(t, key, ""), testNode(t, key, "")
	a.h.SetStreamHandler(pipeProto, a.handlePipe)
	b.h.SetStreamHandler(pipeProto, b.handlePipe)
	connect(t, a, b)
	echo := echoServer(t)
	other := echoServer(t)
	if err := b.pipeSetAllow([]int{echo}, []string{peerPin(a.h.ID())}); err != nil {
		t.Fatal(err)
	}
	lp, err := a.pipeOpen(peerPin(b.h.ID()), other) // asks for a port b never opened
	if err != nil {
		t.Fatal(err)
	}
	if got, err := roundTrip(t, lp, "x"); err == nil {
		t.Fatalf("a port that was not allowed must be refused, got %q", got)
	}
	if _, err := a.pipeOpen(peerPin(b.h.ID()), 22); err == nil {
		t.Fatal("privileged ports must never be tunnelled")
	}
	if err := b.pipeSetAllow([]int{80}, nil); err == nil {
		t.Fatal("privileged ports must never be allowed")
	}
}

func TestPipeIsForMembersOnly(t *testing.T) {
	a, b := testNode(t, newKey(), ""), testNode(t, newKey(), "") // different swarm keys: never members
	if _, err := a.pipeOpen(peerPin(b.h.ID()), 40000); err == nil {
		t.Fatal("a peer that is not a member must be refused")
	}
}

func TestPipeNamesPeersByPinOnly(t *testing.T) {
	key := newKey()
	a, b := testNode(t, key, ""), testNode(t, key, "")
	connect(t, a, b)
	if _, err := a.pipeOpen("0000000000000000", 40000); err == nil {
		t.Fatal("an unknown pin must be refused")
	}
	if _, err := a.pipeOpen(b.h.ID().String(), 40000); err == nil {
		t.Fatal("a raw peer id must not be accepted in place of a pin")
	}
	if err := a.pipeSetAllow([]int{40000}, []string{b.h.ID().String()}); err == nil {
		t.Fatal("a raw peer id must not be accepted as an allowance")
	}
	if got := len(peerPin(a.h.ID())); got != 16 {
		t.Fatalf("pin length %d", got)
	}
}
