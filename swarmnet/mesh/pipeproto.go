// Training over the mesh: /swarmnet/pipe/1.0.0
//
// Training stages talk to each other over plain TCP sockets (swarmnet_core/trainer/comm.py).
// That only works when every PC can reach every other PC's address, which is a local network.
// This file lets the same sockets run over libp2p, so stages can be on any network.
//
// How it works. Each PC's training process still listens on, and dials, ordinary loopback ports:
//
//	asking side   POST /pipe/open?pin=<pin>&port=<n>   opens 127.0.0.1:<local> on this PC and answers
//	              with that port. Every connection made to it is carried to that member's port <n>.
//	answering     POST /pipe/allow {"ports":[..],"pins":[..]}  lists which local ports which member
//	              peers may reach. A stream for any other port or from any other peer is refused.
//
// A pin is a short fingerprint of a member's mesh identity (peerPin, the same value the dashboard
// keeps). The dashboard hands out pins, never raw peer ids, so a training run can name its stages
// without any PC learning another PC's identity; each mesh program resolves a pin to a member it
// has itself shaken hands with, and an unknown pin is simply refused.
//
// Rules, on top of the ones in nodeproto.go:
//   - Members only (the swarm-key handshake), and only the ports and peers the local training
//     process allowed for the current run. An allowance expires on its own (pipeAllowFor) so a
//     finished run leaves nothing open.
//   - Only loopback is ever dialed. A stream can reach 127.0.0.1:<allowed port>, never another
//     address, so the tunnel cannot be used to reach the answering PC's network.
//   - Bytes are copied, never interpreted. The trainer's own handshake (job key + stage rank)
//     still runs inside the tunnel, so a member that is not part of the run is turned away there.
//   - Bounded: at most maxPipeStreams in flight, and a header line of at most 256 bytes.
//   - libp2p already encrypts and authenticates the connection; nothing here adds to it or relaxes it.
package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"strconv"
	"sync"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
)

const (
	pipeProto      = "/swarmnet/pipe/1.0.0"
	maxPipeStreams = 64
	pipeHeaderMax  = 256
	pipeSetup      = 20 * time.Second
	pipeAllowFor   = 6 * time.Hour
)

type pipeHeader struct {
	Port int `json:"port"`
}

type pipeReply struct {
	OK  bool   `json:"ok"`
	Err string `json:"err,omitempty"`
}

// pipeState is everything the tunnel keeps; it lives inside node under n.pipe.
type pipeState struct {
	mu      sync.Mutex
	allow   map[int]map[string]time.Time // local port -> pins allowed -> expiry
	open    map[string]net.Listener      // "peer|port" -> loopback listener on this PC
	ports   map[string]int               // "peer|port" -> loopback port
	streams int
}

func (n *node) pipeInit() *pipeState {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.pipe == nil {
		n.pipe = &pipeState{allow: map[int]map[string]time.Time{}, open: map[string]net.Listener{}, ports: map[string]int{}}
	}
	return n.pipe
}

// peerPin is the short fingerprint of a mesh identity. It must match meshlink.peer_pin in Python.
func peerPin(id peer.ID) string {
	sum := sha256.Sum256([]byte("swarmnet-peer-pin|" + id.String()))
	return hex.EncodeToString(sum[:])[:16]
}

// memberByPin finds the member whose pin this is; false if no member has it.
func (n *node) memberByPin(pin string) (peer.ID, bool) {
	n.mu.Lock()
	defer n.mu.Unlock()
	for id := range n.members {
		if peerPin(id) == pin {
			return id, true
		}
	}
	return "", false
}

func validPin(p string) bool {
	if len(p) != 16 {
		return false
	}
	for _, c := range p {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

func validPort(p int) bool { return p >= 1024 && p <= 65535 }

// pipeSetAllow replaces the allowance: these peers may reach these local ports for pipeAllowFor.
func (n *node) pipeSetAllow(ports []int, pins []string) error {
	for _, p := range ports {
		if !validPort(p) {
			return fmt.Errorf("port %d is not allowed", p)
		}
	}
	if len(ports) > 64 || len(pins) > 64 {
		return errors.New("too many ports or peers")
	}
	for _, pin := range pins {
		if !validPin(pin) {
			return errors.New("bad pin")
		}
	}
	ps := n.pipeInit()
	ps.mu.Lock()
	defer ps.mu.Unlock()
	ps.allow = map[int]map[string]time.Time{}
	exp := time.Now().Add(pipeAllowFor)
	for _, p := range ports {
		m := map[string]time.Time{}
		for _, pin := range pins {
			m[pin] = exp
		}
		ps.allow[p] = m
	}
	return nil
}

func (ps *pipeState) allowed(port int, id peer.ID) bool {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	exp, ok := ps.allow[port][peerPin(id)]
	return ok && time.Now().Before(exp)
}

// ---------------------------------------------------------------- answering side

func (n *node) handlePipe(s network.Stream) {
	defer s.Close()
	id := s.Conn().RemotePeer()
	ps := n.pipeInit()
	if !n.isMember(id) {
		_ = s.Reset()
		return
	}
	_ = s.SetDeadline(time.Now().Add(pipeSetup))
	r := bufio.NewReaderSize(s, 4096)
	line, err := readLimitedLine(r, pipeHeaderMax)
	if err != nil {
		_ = s.Reset()
		return
	}
	var h pipeHeader
	if json.Unmarshal(line, &h) != nil || !validPort(h.Port) || !ps.allowed(h.Port, id) {
		_ = writeJSON(s, pipeReply{OK: false, Err: "that port is not open to you for a training run"})
		return
	}
	ps.mu.Lock()
	if ps.streams >= maxPipeStreams {
		ps.mu.Unlock()
		_ = writeJSON(s, pipeReply{OK: false, Err: "too many tunnels open"})
		return
	}
	ps.streams++
	ps.mu.Unlock()
	defer func() { ps.mu.Lock(); ps.streams--; ps.mu.Unlock() }()

	c, err := net.DialTimeout("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(h.Port)), 5*time.Second)
	if err != nil {
		_ = writeJSON(s, pipeReply{OK: false, Err: "the training process is not listening on that port"})
		return
	}
	defer c.Close()
	if writeJSON(s, pipeReply{OK: true}) != nil {
		return
	}
	_ = s.SetDeadline(time.Time{})
	splice(s, r, c)
}

func readLimitedLine(r *bufio.Reader, max int) ([]byte, error) {
	var out []byte
	for len(out) <= max {
		b, err := r.ReadByte()
		if err != nil {
			return nil, err
		}
		if b == '\n' {
			return out, nil
		}
		out = append(out, b)
	}
	return nil, errors.New("header too long")
}

// splice copies both ways until either side ends, then closes both.
func splice(s network.Stream, sr io.Reader, c net.Conn) {
	done := make(chan struct{}, 2)
	go func() { _, _ = io.Copy(c, sr); closeWrite(c); done <- struct{}{} }()
	go func() { _, _ = io.Copy(s, c); _ = s.CloseWrite(); done <- struct{}{} }()
	<-done
	<-done
}

func closeWrite(c net.Conn) {
	if tc, ok := c.(*net.TCPConn); ok {
		_ = tc.CloseWrite()
	}
}

// ---------------------------------------------------------------- asking side

// pipeOpen makes (or reuses) a loopback listener on this PC whose connections go to the member with
// this pin, at its port <port>.
// It returns the loopback port the local training process should dial.
func (n *node) pipeOpen(pin string, port int) (int, error) {
	if !validPort(port) {
		return 0, fmt.Errorf("port %d is not allowed", port)
	}
	if !validPin(pin) {
		return 0, errors.New("bad pin")
	}
	id, ok := n.memberByPin(pin)
	if !ok {
		return 0, errors.New("that PC is not a member of this swarm that this PC has met")
	}
	ps := n.pipeInit()
	key := id.String() + "|" + strconv.Itoa(port)
	ps.mu.Lock()
	defer ps.mu.Unlock()
	if p, ok := ps.ports[key]; ok {
		return p, nil
	}
	if len(ps.open) >= 64 {
		return 0, errors.New("too many tunnels open")
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	lp := l.Addr().(*net.TCPAddr).Port
	ps.open[key], ps.ports[key] = l, lp
	go n.pipeAccept(l, id, port)
	return lp, nil
}

func (n *node) pipeAccept(l net.Listener, id peer.ID, port int) {
	for {
		c, err := l.Accept()
		if err != nil {
			return
		}
		go n.pipeCarry(c, id, port)
	}
}

func (n *node) pipeCarry(c net.Conn, id peer.ID, port int) {
	defer c.Close()
	ps := n.pipeInit()
	ps.mu.Lock()
	if ps.streams >= maxPipeStreams {
		ps.mu.Unlock()
		return
	}
	ps.streams++
	ps.mu.Unlock()
	defer func() { ps.mu.Lock(); ps.streams--; ps.mu.Unlock() }()

	ctx, cancel := context.WithTimeout(context.Background(), pipeSetup)
	s, err := n.h.NewStream(limitedCtx(ctx), id, pipeProto)
	cancel()
	if err != nil {
		return
	}
	defer s.Close()
	_ = s.SetDeadline(time.Now().Add(pipeSetup))
	if writeJSON(s, pipeHeader{Port: port}) != nil {
		return
	}
	r := bufio.NewReaderSize(s, 4096)
	line, err := readLimitedLine(r, pipeHeaderMax)
	var rep pipeReply
	if err != nil || json.Unmarshal(line, &rep) != nil || !rep.OK {
		return
	}
	_ = s.SetDeadline(time.Time{})
	splice(s, r, c)
}

// pipeCloseAll shuts every loopback listener and clears the allowance (a run ended).
func (n *node) pipeCloseAll() {
	ps := n.pipeInit()
	ps.mu.Lock()
	defer ps.mu.Unlock()
	for k, l := range ps.open {
		_ = l.Close()
		delete(ps.open, k)
		delete(ps.ports, k)
	}
	ps.allow = map[int]map[string]time.Time{}
}
