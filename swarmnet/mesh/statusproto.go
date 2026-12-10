package main

// Signed aggregate status: /swarmnet/status/1.0.0
//
// A coordinator dashboard hands its aggregate-only public snapshot to its own
// local mesh program. The mesh program signs it with this PC's libp2p Ed25519
// identity key, which never leaves the PC. Members can fetch and verify the
// envelope over the mesh; the coordinator can also publish the same envelope
// to the phone monitor, which verifies the signature against an enrolled
// public key. Reports expire quickly and carry a sequence number, so replayed
// reports cannot keep stale counts alive.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
)

const (
	statusProto   = "/swarmnet/status/1.0.0"
	maxStatusReq  = 4 << 10
	maxStatusResp = 16 << 10
	statusTTL     = 180 * time.Second
)

type statusEnvelope struct {
	V                    int             `json:"v"`
	Kind                 string          `json:"kind"`
	IssuedAt             int64           `json:"issued_at"`
	ExpiresAt            int64           `json:"expires_at"`
	Seq                  uint64          `json:"seq"`
	Report               json.RawMessage `json:"report"`
	ReporterFingerprint  string          `json:"reporter_fingerprint"`
	PublicKey            string          `json:"public_key"`
	Signature            string          `json:"signature"`
}

func statusCanonical(issued, expires int64, seq uint64, report []byte) []byte {
	return []byte(fmt.Sprintf("swarmnet-status-v1|%d|%d|%d|%s", issued, expires, seq, report))
}

type publicReport struct {
	Schema             int     `json:"schema"`
	Kind               string  `json:"kind"`
	NodesOnline        float64 `json:"nodes_online"`
	InferenceNodes     float64 `json:"inference_nodes"`
	TrainingNodes      float64 `json:"training_nodes"`
	GraphifySatellites float64 `json:"graphify_satellites"`
	PooledGPU          struct {
		VRAMTotalGB float64 `json:"vram_total_gb"`
		VRAMUsedGB  float64 `json:"vram_used_gb"`
	} `json:"pooled_gpu"`
	PooledRAM          struct {
		RAMOfferedGB float64 `json:"ram_offered_gb"`
	} `json:"pooled_ram"`
	Serving bool `json:"serving"`
}

// validatePublicReport rebuilds the report in one canonical field order, so
// Go, Python and the Cloudflare Worker sign/verify exactly the same bytes.
func validatePublicReport(report []byte) ([]byte, error) {
	if len(report) == 0 || len(report) > 8192 {
		return nil, errors.New("status report must be a small JSON object")
	}
	var r publicReport
	if err := json.Unmarshal(report, &r); err != nil {
		return nil, errors.New("status report is not JSON")
	}
	if r.Kind != "public_status" {
		return nil, errors.New("status report kind must be public_status")
	}
	for _, v := range []float64{r.NodesOnline, r.InferenceNodes, r.TrainingNodes, r.GraphifySatellites,
		r.PooledGPU.VRAMTotalGB, r.PooledGPU.VRAMUsedGB, r.PooledRAM.RAMOfferedGB} {
		if v < 0 || v > 1000000 {
			return nil, errors.New("status report has an invalid count")
		}
	}
	r.Schema = 1
	return json.Marshal(r)
}

func (n *node) signStatusReport(report []byte) ([]byte, error) {
	compact, err := validatePublicReport(report)
	if err != nil {
		return nil, err
	}
	priv := n.h.Peerstore().PrivKey(n.h.ID())
	if priv == nil {
		return nil, errors.New("mesh identity key is unavailable")
	}
	pubRaw, err := priv.GetPublic().Raw()
	if err != nil || len(pubRaw) != ed25519.PublicKeySize {
		return nil, errors.New("mesh identity is not Ed25519")
	}
	n.statusMu.Lock()
	n.statusSeq++
	seq := n.statusSeq
	n.statusMu.Unlock()
	issued := time.Now().Unix()
	expires := issued + int64(statusTTL.Seconds())
	sig, err := priv.Sign(statusCanonical(issued, expires, seq, compact))
	if err != nil {
		return nil, err
	}
	fp := sha256.Sum256(pubRaw)
	env := statusEnvelope{
		V: 1, Kind: "signed_public_status", IssuedAt: issued, ExpiresAt: expires, Seq: seq,
		Report: compact, ReporterFingerprint: hex.EncodeToString(fp[:8]),
		PublicKey: base64.StdEncoding.EncodeToString(pubRaw),
		Signature: base64.StdEncoding.EncodeToString(sig),
	}
	out, err := json.Marshal(env)
	if err != nil {
		return nil, err
	}
	n.statusMu.Lock()
	n.statusEnvelope = append([]byte(nil), out...)
	n.statusMu.Unlock()
	return out, nil
}

func verifyStatusEnvelope(raw []byte, now time.Time) (*statusEnvelope, error) {
	if len(raw) == 0 || len(raw) > maxStatusResp {
		return nil, errors.New("status envelope has an invalid size")
	}
	var env statusEnvelope
	if err := json.Unmarshal(raw, &env); err != nil {
		return nil, errors.New("status envelope is not JSON")
	}
	if env.V != 1 || env.Kind != "signed_public_status" {
		return nil, errors.New("unsupported status envelope")
	}
	if env.IssuedAt > now.Add(2*time.Minute).Unix() || env.ExpiresAt < now.Unix() ||
		env.ExpiresAt-env.IssuedAt > 600 || env.ExpiresAt <= env.IssuedAt {
		return nil, errors.New("status report is expired or future-dated")
	}
	report, err := validatePublicReport(env.Report)
	if err != nil {
		return nil, err
	}
	pub, err := base64.StdEncoding.DecodeString(env.PublicKey)
	if err != nil || len(pub) != ed25519.PublicKeySize {
		return nil, errors.New("status public key is invalid")
	}
	fp := sha256.Sum256(pub)
	if env.ReporterFingerprint != hex.EncodeToString(fp[:8]) {
		return nil, errors.New("status reporter fingerprint does not match its key")
	}
	sig, err := base64.StdEncoding.DecodeString(env.Signature)
	if err != nil || !ed25519.Verify(ed25519.PublicKey(pub),
		statusCanonical(env.IssuedAt, env.ExpiresAt, env.Seq, report), sig) {
		return nil, errors.New("status signature is invalid")
	}
	env.Report = report
	return &env, nil
}

func (n *node) currentStatusEnvelope() []byte {
	n.statusMu.Lock()
	defer n.statusMu.Unlock()
	if len(n.statusEnvelope) == 0 {
		return nil
	}
	if _, err := verifyStatusEnvelope(n.statusEnvelope, time.Now()); err != nil {
		return nil
	}
	return append([]byte(nil), n.statusEnvelope...)
}

func (n *node) handleStatus(s network.Stream) {
	defer s.Close()
	id := s.Conn().RemotePeer()
	if !n.isMember(id) {
		_ = s.Reset()
		return
	}
	_ = s.SetDeadline(time.Now().Add(10 * time.Second))
	var req struct {
		V     int    `json:"v"`
		Nonce string `json:"nonce"`
	}
	r := bufio.NewReaderSize(io.LimitReader(s, maxStatusReq), maxStatusReq)
	if err := readJSON(r, maxStatusReq, &req); err != nil || req.V != 1 || len(req.Nonce) < 16 {
		_ = s.Reset()
		return
	}
	env := n.currentStatusEnvelope()
	if env == nil {
		_ = writeJSON(s, map[string]any{"ok": false, "error": "no fresh signed status report"})
		return
	}
	_, _ = s.Write(append(env, '\n'))
}

func (n *node) fetchStatus(ctx context.Context, id peer.ID) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 12*time.Second)
	defer cancel()
	s, err := n.h.NewStream(limitedCtx(ctx), id, statusProto)
	if err != nil {
		return nil, err
	}
	defer s.Close()
	_ = s.SetDeadline(time.Now().Add(12 * time.Second))
	if err := writeJSON(s, map[string]any{"v": 1, "nonce": randHex(16)}); err != nil {
		return nil, err
	}
	raw, err := io.ReadAll(io.LimitReader(s, maxStatusResp+1))
	if err != nil || len(raw) > maxStatusResp {
		return nil, errors.New("status answer is too large")
	}
	raw = bytes.TrimSpace(raw)
	env, err := verifyStatusEnvelope(raw, time.Now())
	if err != nil {
		return nil, err
	}
	// Bind the envelope to the authenticated libp2p peer that sent it.
	if pub, err := id.ExtractPublicKey(); err == nil && pub != nil {
		rawPub, err := pub.Raw()
		if err == nil && base64.StdEncoding.EncodeToString(rawPub) != env.PublicKey {
			return nil, errors.New("status signer does not match the sending peer")
		}
	}
	return raw, nil
}
