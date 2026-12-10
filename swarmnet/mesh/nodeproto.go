// Node registration over the mesh: /swarmnet/node/1.0.0
//
// A PC that cannot reach the dashboard PC directly (another home network, no Tailscale)
// sends the same heartbeat it would send over HTTP through the mesh instead. Only the
// coordinator PC (started with --coordinator-upstream) answers this protocol.
//
// Rules this file keeps:
//   - Members only. The handshake in main.go has already proven swarm membership.
//   - Small and bounded: request frame <= 128 KB, response frame <= 64 KB, one request per
//     stream, a per-peer rate limit, short deadlines.
//   - Signed: each frame carries an HMAC (swarm key) over the body hash, a timestamp and both
//     peers' IDs, so a frame cannot be replayed to another peer or reused much later.
//   - Data only. The body is a JSON object that is handed to the local dashboard process on
//     127.0.0.1; nothing received here is executed, written to disk, or forwarded elsewhere.
//     The dashboard decides what a mesh-joined PC may be told (never code or training work).
//   - The coordinator announces itself on the DHT under the swarm's secret rendezvous name
//     plus "/coordinator", the same way relays announce, so new PCs find it without an address.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	drouting "github.com/libp2p/go-libp2p/p2p/discovery/routing"
)

const (
	nodeProto      = "/swarmnet/node/1.0.0"
	maxNodeReq     = 128 << 10 // heartbeat body
	maxNodeResp    = 64 << 10  // coordinator's answer
	nodeFrameSlack = 2 << 10   // envelope around the body
	nodeSkew       = 120 * time.Second
	nodeBurst      = 5.0 // heartbeats are every 2 s per PC; a peer may run a couple of PCs
	nodeRefill     = 1.0 // tokens per second
	upstreamPath   = "/api/mesh/heartbeat"
)

// coordNS is where the coordinator announces: the swarm's secret rendezvous name + "/coordinator".
func coordNS(ns string) string { return ns + "/coordinator" }

type nodeFrame struct {
	V    int             `json:"v"`
	TS   int64           `json:"ts"`
	OK   bool            `json:"ok,omitempty"`
	Err  string          `json:"err,omitempty"`
	Body json.RawMessage `json:"body,omitempty"`
	MAC  string          `json:"mac"`
}

type bucket struct {
	tokens float64
	last   time.Time
}

var upstreamHTTP = &http.Client{Timeout: 8 * time.Second}

func compactJSON(b []byte) ([]byte, error) {
	var buf bytes.Buffer
	if err := json.Compact(&buf, b); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// nodeMAC signs a frame. kind is "req" or "resp"; from and to are the sender and receiver.
func (n *node) nodeMAC(kind string, ts int64, body []byte, from, to peer.ID) string {
	sum := sha256.Sum256(body)
	m := hmac.New(sha256.New, n.key)
	fmt.Fprintf(m, "swarmnet-node-v1|%s|%d|%x|%s|%s", kind, ts, sum, from, to)
	return hex.EncodeToString(m.Sum(nil))
}

func (n *node) checkFrame(kind string, f *nodeFrame, from, to peer.ID) ([]byte, error) {
	if f.V != 1 {
		return nil, errors.New("unsupported version")
	}
	if d := time.Since(time.Unix(f.TS, 0)); d > nodeSkew || d < -nodeSkew {
		return nil, errors.New("clock differs too much (more than 2 minutes)")
	}
	body, err := compactJSON(f.Body)
	if err != nil && len(f.Body) > 0 {
		return nil, errors.New("invalid body")
	}
	if !hmac.Equal([]byte(n.nodeMAC(kind, f.TS, body, from, to)), []byte(f.MAC)) {
		return nil, errors.New("bad signature")
	}
	return body, nil
}

func (n *node) signFrame(kind string, ok bool, errMsg string, body []byte, to peer.ID) nodeFrame {
	ts := time.Now().Unix()
	return nodeFrame{V: 1, TS: ts, OK: ok, Err: errMsg, Body: body,
		MAC: n.nodeMAC(kind, ts, body, n.h.ID(), to)}
}

// allowNode is a token bucket per member peer.
func (n *node) allowNode(id peer.ID) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	now := time.Now()
	b := n.nodeRate[id]
	if b == nil {
		b = &bucket{tokens: nodeBurst, last: now}
		n.nodeRate[id] = b
	}
	b.tokens = math.Min(nodeBurst, b.tokens+now.Sub(b.last).Seconds()*nodeRefill)
	b.last = now
	if b.tokens < 1 {
		return false
	}
	b.tokens--
	return true
}

// ---------------------------------------------------------------- coordinator side

func (n *node) replyNode(s network.Stream, id peer.ID, ok bool, errMsg string, body []byte) {
	_ = writeJSON(s, n.signFrame("resp", ok, errMsg, body, id))
}

func (n *node) handleNode(s network.Stream) {
	defer s.Close()
	id := s.Conn().RemotePeer()
	if n.coordUpstream == "" || !n.isMember(id) {
		_ = s.Reset()
		return
	}
	_ = s.SetDeadline(time.Now().Add(15 * time.Second))
	if !n.allowNode(id) {
		n.replyNode(s, id, false, "too many requests", nil)
		return
	}
	limit := maxNodeReq + nodeFrameSlack
	r := bufio.NewReaderSize(io.LimitReader(s, int64(limit)), limit)
	var f nodeFrame
	if err := readJSON(r, limit, &f); err != nil {
		_ = s.Reset()
		return
	}
	body, err := n.checkFrame("req", &f, id, n.h.ID())
	if err != nil {
		n.replyNode(s, id, false, err.Error(), nil)
		return
	}
	if len(body) == 0 || len(body) > maxNodeReq || body[0] != '{' {
		n.replyNode(s, id, false, "the body must be a JSON object under 128 KB", nil)
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := n.forwardHeartbeat(ctx, id, body)
	if err != nil {
		n.replyNode(s, id, false, err.Error(), nil)
		return
	}
	n.replyNode(s, id, true, "", out)
}

// forwardHeartbeat hands the body to the dashboard process on this PC (loopback only).
func (n *node) forwardHeartbeat(ctx context.Context, from peer.ID, body []byte) ([]byte, error) {
	return n.forwardUpstream(ctx, from, upstreamPath, body)
}

// forwardUpstream POSTs a JSON body to one fixed path of the dashboard process on this PC.
func (n *node) forwardUpstream(ctx context.Context, from peer.ID, path string, body []byte) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, n.coordUpstream+path, bytes.NewReader(body))
	if err != nil {
		return nil, errors.New("dashboard address is invalid")
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-SwarmNet-Token", n.token) // proves to the dashboard that this is its own mesh process
	req.Header.Set("X-SwarmNet-Peer", from.String())
	resp, err := upstreamHTTP.Do(req)
	if err != nil {
		return nil, errors.New("the dashboard did not answer")
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(io.LimitReader(resp.Body, maxNodeResp+1))
	if err != nil || len(out) > maxNodeResp {
		return nil, errors.New("the dashboard's answer was too large")
	}
	if resp.StatusCode != http.StatusOK {
		var e struct {
			Error string `json:"error"`
		}
		_ = json.Unmarshal(out, &e)
		return nil, errors.New("the dashboard refused: " + sanitize(e.Error, 120))
	}
	compact, err := compactJSON(out)
	if err != nil {
		return nil, errors.New("the dashboard's answer was not JSON")
	}
	return compact, nil
}

// ---------------------------------------------------------------- client side

// coordinatorPeer picks a member that announced itself as the coordinator (direct paths first).
func (n *node) coordinatorPeer() (peer.ID, string, bool) {
	n.mu.Lock()
	var ids []peer.ID
	for id, m := range n.members {
		for _, c := range m.Capabilities {
			if c == "coordinator" {
				ids = append(ids, id)
				break
			}
		}
	}
	n.mu.Unlock()
	best, bestVia := peer.ID(""), ""
	for _, id := range ids {
		via, _ := n.connInfo(id)
		if best == "" || (via == "direct" && bestVia != "direct") {
			best, bestVia = id, via
		}
	}
	if best == "" {
		return "", "", false
	}
	return best, bestVia, true
}

// nodeHeartbeat sends one heartbeat to the coordinator and returns its answer and the path used.
func (n *node) nodeHeartbeat(ctx context.Context, body []byte) ([]byte, string, error) {
	body, err := compactJSON(body)
	if err != nil || len(body) == 0 || body[0] != '{' {
		return nil, "", errors.New("the heartbeat must be a JSON object")
	}
	if len(body) > maxNodeReq {
		return nil, "", errors.New("the heartbeat is too large")
	}
	id, via, ok := n.coordinatorPeer()
	if !ok {
		return nil, "", errNoCoordinator
	}
	ctx, cancel := context.WithTimeout(ctx, 12*time.Second)
	defer cancel()
	s, err := n.h.NewStream(limitedCtx(ctx), id, nodeProto)
	if err != nil {
		return nil, via, errors.New("could not reach the coordinator")
	}
	defer s.Close()
	_ = s.SetDeadline(time.Now().Add(12 * time.Second))
	if err := writeJSON(s, n.signFrame("req", false, "", body, id)); err != nil {
		return nil, via, err
	}
	limit := maxNodeResp + nodeFrameSlack
	var f nodeFrame
	if err := readJSON(bufio.NewReaderSize(io.LimitReader(s, int64(limit)), limit), limit, &f); err != nil {
		return nil, via, errors.New("no usable answer from the coordinator")
	}
	out, err := n.checkFrame("resp", &f, id, n.h.ID())
	if err != nil {
		return nil, via, err
	}
	if !f.OK {
		return nil, via, errors.New(sanitize(f.Err, 160))
	}
	if len(out) > maxNodeResp {
		return nil, via, errors.New("the coordinator's answer was too large")
	}
	return out, via, nil
}

var errNoCoordinator = errors.New("no coordinator found yet")

// coordinatorLoop looks for the coordinator's announcement on the DHT until one is found,
// then only re-checks now and then.
func (n *node) coordinatorLoop(ctx context.Context, rd *drouting.RoutingDiscovery, ns string) {
	for {
		wait := 30 * time.Second
		if _, _, ok := n.coordinatorPeer(); ok && n.coordUpstream == "" {
			wait = 3 * time.Minute
		} else {
			if n.coordUpstream != "" {
				wait = 60 * time.Second // a coordinator keeps looking: more than one may exist
			}
			fctx, cancel := context.WithTimeout(ctx, 40*time.Second)
			if ch, err := rd.FindPeers(fctx, coordNS(ns)); err == nil {
				for ai := range ch {
					if ai.ID != n.h.ID() && len(ai.Addrs) > 0 {
						go n.tryPeer(ctx, ai)
					}
				}
			}
			cancel()
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(wait):
		}
	}
}

// parseUpstream accepts only a plain http URL on this PC.
func parseUpstream(s string) (string, error) {
	s = strings.TrimRight(strings.TrimSpace(s), "/")
	u, err := url.Parse(s)
	if err != nil || u.Scheme != "http" || (u.Hostname() != "127.0.0.1" && u.Hostname() != "localhost") ||
		u.Path != "" || u.User != nil {
		return "", errors.New("--coordinator-upstream must be a plain http://127.0.0.1:<port> address on this PC")
	}
	return s, nil
}
