// Coordinator-to-coordinator peering over the mesh: /swarmnet/coord/1.0.0
//
// Every PC that runs the dashboard is a coordinator, and coordinators should see each other and
// each other's shared GPUs, on the same network or across the internet. Two coordinators swap
// one small summary each (who is here, how much GPU is shared) in a single request/response.
//
// Rules this file keeps, on top of the ones in nodeproto.go:
//   - Coordinators only. Both sides must have announced the "coordinator" capability in the
//     membership handshake, so a chat PC or a knowledge node can never use this protocol, and a
//     coordinator never answers it for them. Chat and knowledge PCs may supply GPU through
//     /swarmnet/node/1.0.0 but are not coordinators.
//   - Data only. The body is a JSON summary (at most 32 KB) handed to the local dashboard on
//     127.0.0.1, which trims it to known fields. Nothing received here is run, stored as a file
//     or relayed to anyone else.
//   - Signed with the swarm key under its own domain ("creq"/"cresp"), so a node-protocol frame
//     can never be replayed here or the other way round.
package main

import (
	"bufio"
	"context"
	"errors"
	"io"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
)

const (
	coordProto    = "/swarmnet/coord/1.0.0"
	maxCoordReq   = 32 << 10 // the requester's own summary
	maxCoordResp  = 64 << 10 // the answering coordinator's summary
	coordPath     = "/api/mesh/peer"
	coordBurst    = 3.0
	coordRefill   = 0.2 // one exchange per five seconds per peer, after a small burst
	coordExchange = 12 * time.Second
)

func (n *node) hasCap(id peer.ID, capability string) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	m := n.members[id]
	if m == nil {
		return false
	}
	for _, c := range m.Capabilities {
		if c == capability {
			return true
		}
	}
	return false
}

// coordinatorPeers lists every member that announced itself as a coordinator, with the path
// (direct or relay) used to reach it.
func (n *node) coordinatorPeers() []coordInfo {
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
	out := make([]coordInfo, 0, len(ids))
	for _, id := range ids {
		via, _ := n.connInfo(id)
		out = append(out, coordInfo{ID: id.String(), Path: via})
	}
	return out
}

type coordInfo struct {
	ID   string `json:"id"`
	Path string `json:"path"`
}

// ---------------------------------------------------------------- answering side

func (n *node) handleCoord(s network.Stream) {
	defer s.Close()
	id := s.Conn().RemotePeer()
	if n.coordUpstream == "" || !n.isMember(id) || !n.hasCap(id, "coordinator") {
		_ = s.Reset()
		return
	}
	_ = s.SetDeadline(time.Now().Add(15 * time.Second))
	if !n.allowCoord(id) {
		n.replyCoord(s, id, false, "too many requests", nil)
		return
	}
	limit := maxCoordReq + nodeFrameSlack
	r := bufio.NewReaderSize(io.LimitReader(s, int64(limit)), limit)
	var f nodeFrame
	if err := readJSON(r, limit, &f); err != nil {
		_ = s.Reset()
		return
	}
	body, err := n.checkFrame("creq", &f, id, n.h.ID())
	if err != nil {
		n.replyCoord(s, id, false, err.Error(), nil)
		return
	}
	if len(body) == 0 || len(body) > maxCoordReq || body[0] != '{' {
		n.replyCoord(s, id, false, "the body must be a JSON object under 32 KB", nil)
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := n.forwardUpstream(ctx, id, coordPath, body)
	if err != nil {
		n.replyCoord(s, id, false, err.Error(), nil)
		return
	}
	n.replyCoord(s, id, true, "", out)
}

func (n *node) replyCoord(s network.Stream, id peer.ID, ok bool, errMsg string, body []byte) {
	_ = writeJSON(s, n.signFrame("cresp", ok, errMsg, body, id))
}

func (n *node) allowCoord(id peer.ID) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.coordRate == nil {
		n.coordRate = map[peer.ID]*bucket{}
	}
	now := time.Now()
	b := n.coordRate[id]
	if b == nil {
		b = &bucket{tokens: coordBurst, last: now}
		n.coordRate[id] = b
	}
	b.tokens += now.Sub(b.last).Seconds() * coordRefill
	if b.tokens > coordBurst {
		b.tokens = coordBurst
	}
	b.last = now
	if b.tokens < 1 {
		return false
	}
	b.tokens--
	return true
}

// ---------------------------------------------------------------- asking side

var errNotCoordinator = errors.New("that PC is not a known coordinator")

// coordExchange sends this coordinator's summary to another coordinator and returns its summary.
func (n *node) coordExchange(ctx context.Context, id peer.ID, body []byte) ([]byte, error) {
	if n.coordUpstream == "" {
		return nil, errors.New("only a coordinator can peer with other coordinators")
	}
	if !n.isMember(id) || !n.hasCap(id, "coordinator") {
		return nil, errNotCoordinator
	}
	body, err := compactJSON(body)
	if err != nil || len(body) == 0 || body[0] != '{' {
		return nil, errors.New("the summary must be a JSON object")
	}
	if len(body) > maxCoordReq {
		return nil, errors.New("the summary is too large")
	}
	ctx, cancel := context.WithTimeout(ctx, coordExchange)
	defer cancel()
	s, err := n.h.NewStream(limitedCtx(ctx), id, coordProto)
	if err != nil {
		return nil, errors.New("could not reach that coordinator")
	}
	defer s.Close()
	_ = s.SetDeadline(time.Now().Add(coordExchange))
	if err := writeJSON(s, n.signFrame("creq", false, "", body, id)); err != nil {
		return nil, err
	}
	limit := maxCoordResp + nodeFrameSlack
	var f nodeFrame
	if err := readJSON(bufio.NewReaderSize(io.LimitReader(s, int64(limit)), limit), limit, &f); err != nil {
		return nil, errors.New("no usable answer from that coordinator")
	}
	out, err := n.checkFrame("cresp", &f, id, n.h.ID())
	if err != nil {
		return nil, err
	}
	if !f.OK {
		return nil, errors.New(sanitize(f.Err, 160))
	}
	if len(out) > maxCoordResp {
		return nil, errors.New("that coordinator's summary was too large")
	}
	return out, nil
}
