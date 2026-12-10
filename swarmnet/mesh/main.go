// swarmnet-mesh: SwarmNet's peer-to-peer network layer (libp2p).
//
// Connects SwarmNet PCs across the internet: home routers are traversed with
// hole punching, with public relays as a fallback; peers find each other via the
// public libp2p DHT under a secret rendezvous name, and via mDNS on a LAN.
//
// Security model:
//   - Only members of a swarm may use SwarmNet protocols. Membership is proven with
//     an HMAC handshake over the swarm's secret key, bound to both peers' IDs
//     (which libp2p authenticates cryptographically), so it can't be replayed or relayed.
//   - There is no file or code transfer on the mesh. Application data is limited to
//     small JSON control messages and model requests/responses. Nothing received is run.
//   - Model access is built into membership: no user-entered token, and the client
//     interface never displays provider names, peer IDs, addresses, or hardware.
//   - All connections are encrypted (Noise / TLS 1.3). The local control API listens
//     on 127.0.0.1 only and requires a token stored in the user's profile.
//
// Commands:
//
//	swarmnet-mesh init                       (nothing to do: there is one swarm and everyone is in it)
//	swarmnet-mesh join  [anything]           (same; kept so older scripts keep working)
//	swarmnet-mesh run   [--name <pc>]        run the node (prints connections live)
//	    --coordinator-upstream http://127.0.0.1:8470   (dashboard PC only) accept PCs that join
//	                                          over the internet and announce this PC on the DHT
//	swarmnet-mesh status                     show the running node's status
//	swarmnet-mesh send  <peer|name> <text>   send a test message to a member
//	swarmnet-mesh invite                     print an invite (with this PC's addresses)
//	swarmnet-mesh add-relay <multiaddr>      always use this SwarmNet relay (also goes into invites)
//	swarmnet-mesh relay [--public]           run as an open SwarmNet relay node (see relay.go)
package main

import (
	"bufio"
	"context"
	"crypto/hmac"
	cryptorand "crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	mathrand "math/rand"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/libp2p/go-libp2p"
	dht "github.com/libp2p/go-libp2p-kad-dht"
	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/event"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/routing"
	"github.com/libp2p/go-libp2p/p2p/discovery/mdns"
	drouting "github.com/libp2p/go-libp2p/p2p/discovery/routing"
	dutil "github.com/libp2p/go-libp2p/p2p/discovery/util"
	"github.com/libp2p/go-libp2p/p2p/protocol/ping"
	ma "github.com/multiformats/go-multiaddr"
)

const (
	version       = "0.5.0"
	helloProto    = "/swarmnet/hello/1.0.0"
	msgProto      = "/swarmnet/msg/1.0.0"
	modelProto    = "/swarmnet/model/1.0.0"
	maxHelloBytes = 4 << 10
	maxMsgBytes   = 64 << 10
	maxModelReq   = 256 << 10
	maxModelResp  = 8 << 20
	defaultAPI    = "127.0.0.1:8472"
	// Open SwarmNet relay nodes advertise here. Anyone may run one: a relay only forwards
	// encrypted streams it can't read, and is never a swarm member.
	relayNS   = "swarmnet/relays/v1"
	maxRelays = 16
)

// Message types that may cross the mesh. Anything else is dropped.
var allowedTypes = map[string]bool{"text": true, "ping": true}

// ---------------------------------------------------------------- config

type swarmConfig struct {
	Version   int      `json:"v"`
	Name      string   `json:"name"`
	Key       string   `json:"key"` // 32 bytes, hex. Public swarm normally; ephemeral CI test swarm in isolated mode.
	Bootstrap []string `json:"bootstrap,omitempty"`
	Relays    []string `json:"relays,omitempty"` // SwarmNet relays to always use (multiaddrs with /p2p/<id>)
	Isolated  bool     `json:"-"`                 // CI test mode: loopback only, no public bootstrap/DHT/relay discovery.
}

func homeDir() string {
	if h := os.Getenv("SWARMNET_HOME"); h != "" {
		return filepath.Join(h, "mesh")
	}
	u, _ := os.UserHomeDir()
	return filepath.Join(u, ".swarmnet", "mesh")
}

func mustDir() string {
	d := homeDir()
	if err := os.MkdirAll(d, 0o700); err != nil {
		fail("can't create %s: %v", d, err)
	}
	return d
}

func fail(f string, a ...any) {
	fmt.Fprintf(os.Stderr, "error: "+f+"\n", a...)
	os.Exit(1)
}

func randHex(n int) string {
	b := make([]byte, n)
	if _, err := cryptorand.Read(b); err != nil {
		fail("random: %v", err)
	}
	return hex.EncodeToString(b)
}

// There is exactly one swarm and no invite code: every SwarmNet program (dashboards, nodes, chat windows)
// derives the same key from this fixed phrase, so they all find each other. The key is public, so it proves
// nothing about who is on the other end: everything that arrives over the mesh is checked as untrusted data
// (see nodeproto.go, coordproto.go, pipeproto.go). An older swarm.json only contributes its relay and
// bootstrap addresses; its old private key is ignored so nobody ends up in a side swarm.
func publicSwarm() *swarmConfig {
	h := sha256.Sum256([]byte("swarmnet-public-swarm-v1"))
	return &swarmConfig{Version: 1, Name: "SwarmNet", Key: hex.EncodeToString(h[:])}
}

var testSwarmIDPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{15,127}$`)

func envTruthy(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "1", "true", "yes", "on":
		return true
	default:
		return false
	}
}

func isCI(getenv func(string) string) bool {
	return envTruthy(getenv("GITHUB_ACTIONS")) || envTruthy(getenv("CI"))
}

func isolatedTestSwarm(getenv func(string) string) (*swarmConfig, bool, error) {
	if !envTruthy(getenv("SWARMNET_TEST_SWARM")) &&
		strings.TrimSpace(getenv("SWARMNET_TEST_SWARM_ID")) == "" &&
		!envTruthy(getenv("SWARMNET_DISABLE_PUBLIC_BOOTSTRAP")) {
		return nil, false, nil
	}
	id := strings.TrimSpace(getenv("SWARMNET_TEST_SWARM_ID"))
	if !envTruthy(getenv("SWARMNET_TEST_SWARM")) || !testSwarmIDPattern.MatchString(id) ||
		!envTruthy(getenv("SWARMNET_DISABLE_PUBLIC_BOOTSTRAP")) {
		return nil, true, errors.New("refusing to launch SwarmNet mesh without complete CI isolation: set SWARMNET_TEST_SWARM=1, an ephemeral SWARMNET_TEST_SWARM_ID, and SWARMNET_DISABLE_PUBLIC_BOOTSTRAP=1 (runnervmadfh8 regression guard)")
	}
	h := sha256.Sum256([]byte("swarmnet-ci-test-swarm-v1:" + id))
	c := &swarmConfig{Version: 1, Name: "SwarmNet CI test", Key: hex.EncodeToString(h[:]), Isolated: true}
	if c.Key == publicSwarm().Key || namespace(c) == namespace(publicSwarm()) {
		return nil, true, errors.New("refusing to launch SwarmNet mesh: CI test swarm matches the public swarm")
	}
	return c, true, nil
}

func loadSwarmFromEnv(getenv func(string) string) (*swarmConfig, error) {
	if c, requested, err := isolatedTestSwarm(getenv); requested {
		return c, err // Ignore swarm.json bootstrap/relays entirely in test mode.
	}
	if isCI(getenv) {
		return nil, errors.New("refusing to launch SwarmNet mesh in CI without isolated test swarm: set SWARMNET_TEST_SWARM=1, an ephemeral SWARMNET_TEST_SWARM_ID, and SWARMNET_DISABLE_PUBLIC_BOOTSTRAP=1 (runnervmadfh8 regression guard)")
	}
	c := publicSwarm()
	if b, err := os.ReadFile(filepath.Join(homeDir(), "swarm.json")); err == nil {
		var old swarmConfig
		if json.Unmarshal(b, &old) == nil {
			c.Bootstrap, c.Relays = old.Bootstrap, old.Relays
		}
	}
	return c, nil
}

func loadSwarm() (*swarmConfig, error) {
	return loadSwarmFromEnv(os.Getenv)
}

func saveSwarm(c *swarmConfig) {
	b, _ := json.MarshalIndent(c, "", "  ")
	if err := os.WriteFile(filepath.Join(mustDir(), "swarm.json"), b, 0o600); err != nil {
		fail("save swarm: %v", err)
	}
}

func loadIdentity() crypto.PrivKey {
	path := filepath.Join(mustDir(), "identity.key")
	if b, err := os.ReadFile(path); err == nil {
		k, err := crypto.UnmarshalPrivateKey(b)
		if err == nil {
			return k
		}
	}
	k, _, err := crypto.GenerateEd25519Key(cryptorand.Reader)
	if err != nil {
		fail("generate key: %v", err)
	}
	b, _ := crypto.MarshalPrivateKey(k)
	if err := os.WriteFile(path, b, 0o600); err != nil {
		fail("save key: %v", err)
	}
	return k
}

func apiToken() string {
	path := filepath.Join(mustDir(), "api_token")
	if b, err := os.ReadFile(path); err == nil && len(strings.TrimSpace(string(b))) >= 32 {
		return strings.TrimSpace(string(b))
	}
	t := randHex(24)
	_ = os.WriteFile(path, []byte(t), 0o600)
	return t
}

func encodeInvite(c *swarmConfig) string {
	b, _ := json.Marshal(c)
	return "swarmnet:" + base64.RawURLEncoding.EncodeToString(b)
}

func decodeInvite(s string) (*swarmConfig, error) {
	s = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(s), "swarmnet:"))
	b, err := base64.RawURLEncoding.DecodeString(s)
	if err != nil {
		return nil, errors.New("that doesn't look like a SwarmNet invite code")
	}
	var c swarmConfig
	if err := json.Unmarshal(b, &c); err != nil || len(c.Key) != 64 {
		return nil, errors.New("invalid invite code")
	}
	return &c, nil
}

// rendezvous name derived from the secret, so outsiders can't look the swarm up.
func namespace(c *swarmConfig) string {
	h := sha256.Sum256([]byte("swarmnet-rendezvous-v1:" + c.Key))
	return "swarmnet/" + hex.EncodeToString(h[:12])
}

// ---------------------------------------------------------------- node

type member struct {
	ID           peer.ID   `json:"-"`
	Name         string    `json:"-"`
	Capabilities []string  `json:"capabilities,omitempty"`
	Since        time.Time `json:"-"`
	RTTms        float64   `json:"-"`
	Via          string    `json:"-"`
	Addr         string    `json:"-"`
	LastSeen     time.Time `json:"-"`
}

type inboxMsg struct {
	From string    `json:"-"`
	Name string    `json:"-"`
	Type string    `json:"type"`
	Text string    `json:"text"`
	At   time.Time `json:"at"`
}

type node struct {
	h            host.Host
	kdht         *dht.IpfsDHT
	swarm        *swarmConfig
	key          []byte
	name         string
	mu           sync.Mutex
	members      map[peer.ID]*member
	rejected     map[peer.ID]time.Time
	inbox        []inboxMsg
	reachability string
	started      time.Time
	// Model provider settings (empty upstream: this PC doesn't provide the model).
	modelUpstream string
	modelName     string
	// SwarmNet relays found on the DHT or listed in swarm.json, for relay fallback.
	relays map[peer.ID]peer.AddrInfo
	// Dashboard PC only: where heartbeats from mesh-joined PCs are handed (loopback http URL).
	coordUpstream  string
	token          string              // local API token, also proves our identity to the dashboard
	nodeRate       map[peer.ID]*bucket // per-peer rate limit for /swarmnet/node/1.0.0
	coordRate      map[peer.ID]*bucket // per-peer rate limit for /swarmnet/coord/1.0.0
	pipe           *pipeState          // training tunnels (pipeproto.go)
	statusMu       sync.Mutex
	statusSeq      uint64
	statusEnvelope []byte // latest signed aggregate status report from this coordinator
}

func (n *node) logf(f string, a ...any) {
	fmt.Printf("%s  %s\n", time.Now().Format("15:04:05"), fmt.Sprintf(f, a...))
}

func (n *node) isMember(id peer.ID) bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	_, ok := n.members[id]
	return ok
}

func (n *node) mac(role string, na, nb string, a, b peer.ID) string {
	m := hmac.New(sha256.New, n.key)
	fmt.Fprintf(m, "swarmnet-hello-v1|%s|%s|%s|%s|%s", role, na, nb, a, b)
	return hex.EncodeToString(m.Sum(nil))
}

type helloMsg struct {
	Nonce        string   `json:"nonce,omitempty"`
	Capabilities []string `json:"capabilities,omitempty"`
	MAC          string   `json:"mac,omitempty"`
	Version      string   `json:"version,omitempty"`
}

func writeJSON(w io.Writer, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	_, err = w.Write(append(b, '\n'))
	return err
}

func readJSON(r *bufio.Reader, limit int, v any) error {
	line, err := r.ReadSlice('\n')
	if err != nil {
		if errors.Is(err, bufio.ErrBufferFull) {
			return errors.New("message too large")
		}
		return err
	}
	if len(line) > limit {
		return errors.New("message too large")
	}
	return json.Unmarshal(line, v)
}

func limitedCtx(ctx context.Context) context.Context {
	// Allow our small control streams over relayed connections too.
	return network.WithAllowLimitedConn(ctx, "swarmnet")
}

// Initiator side of the membership handshake.
func (n *node) hello(ctx context.Context, id peer.ID) error {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	s, err := n.h.NewStream(limitedCtx(ctx), id, helloProto)
	if err != nil {
		return err
	}
	defer s.Close()
	_ = s.SetDeadline(time.Now().Add(20 * time.Second))
	r := bufio.NewReaderSize(io.LimitReader(s, maxHelloBytes), maxHelloBytes)
	na := randHex(16)
	if err := writeJSON(s, helloMsg{Nonce: na, Capabilities: n.capabilities(), Version: version}); err != nil {
		return err
	}
	var resp helloMsg
	if err := readJSON(r, maxHelloBytes, &resp); err != nil {
		return err
	}
	want := n.mac("B", na, resp.Nonce, id, n.h.ID())
	if len(resp.Nonce) != 32 || !hmac.Equal([]byte(want), []byte(resp.MAC)) {
		return errors.New("peer is not in this swarm (wrong key)")
	}
	if err := writeJSON(s, helloMsg{MAC: n.mac("A", na, resp.Nonce, n.h.ID(), id)}); err != nil {
		return err
	}
	n.addMember(id, resp.Capabilities)
	return nil
}

// Responder side of the membership handshake.
func (n *node) handleHello(s network.Stream) {
	defer s.Close()
	id := s.Conn().RemotePeer()
	_ = s.SetDeadline(time.Now().Add(20 * time.Second))
	r := bufio.NewReaderSize(io.LimitReader(s, maxHelloBytes), maxHelloBytes)
	var req helloMsg
	if err := readJSON(r, maxHelloBytes, &req); err != nil || len(req.Nonce) != 32 {
		_ = s.Reset()
		return
	}
	nb := randHex(16)
	if err := writeJSON(s, helloMsg{Nonce: nb, Capabilities: n.capabilities(), Version: version,
		MAC: n.mac("B", req.Nonce, nb, n.h.ID(), id)}); err != nil {
		return
	}
	var fin helloMsg
	if err := readJSON(r, maxHelloBytes, &fin); err != nil {
		return
	}
	if !hmac.Equal([]byte(n.mac("A", req.Nonce, nb, id, n.h.ID())), []byte(fin.MAC)) {
		n.mu.Lock()
		n.rejected[id] = time.Now()
		n.mu.Unlock()
		n.logf("rejected a peer: failed the swarm handshake")
		_ = s.Reset()
		return
	}
	n.addMember(id, req.Capabilities)
}

func (n *node) capabilities() []string {
	var caps []string
	if n.modelUpstream != "" {
		caps = append(caps, "model")
	}
	if n.coordUpstream != "" {
		caps = append(caps, "coordinator")
	}
	return caps
}

func cleanCapabilities(in []string) []string {
	var out []string
	for _, c := range in {
		if c == "model" || c == "coordinator" {
			out = append(out, c)
		}
	}
	return out
}

func (n *node) addMember(id peer.ID, capabilities []string) {
	n.mu.Lock()
	m, existed := n.members[id]
	if !existed {
		m = &member{ID: id, Since: time.Now()}
		n.members[id] = m
	}
	m.Capabilities = cleanCapabilities(capabilities)
	m.LastSeen = time.Now()
	n.mu.Unlock()
	via, addr := n.connInfo(id)
	n.mu.Lock()
	if mm := n.members[id]; mm != nil {
		mm.Via, mm.Addr = via, addr
	}
	n.mu.Unlock()
	if !existed {
		n.logf("member connected via %s", via)
	}
}

func sanitize(s string, max int) string {
	s = strings.Map(func(r rune) rune {
		if r < 32 || r == 127 {
			return -1
		}
		return r
	}, s)
	if len([]rune(s)) > max {
		s = string([]rune(s)[:max])
	}
	return s
}

// direct or relayed, and the remote address in use.
func (n *node) connInfo(id peer.ID) (string, string) {
	best, addr := "-", ""
	for _, c := range n.h.Network().ConnsToPeer(id) {
		a := c.RemoteMultiaddr().String()
		if strings.Contains(a, "/p2p-circuit") {
			if best == "-" {
				best, addr = "relay", a
			}
		} else {
			return "direct", a
		}
	}
	return best, addr
}

// Typed, size-limited messages between members. No files, no code.
type wireMsg struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
}

func (n *node) handleMsg(s network.Stream) {
	defer s.Close()
	id := s.Conn().RemotePeer()
	if !n.isMember(id) {
		_ = s.Reset()
		return
	}
	_ = s.SetDeadline(time.Now().Add(15 * time.Second))
	r := bufio.NewReaderSize(io.LimitReader(s, maxMsgBytes), maxMsgBytes)
	var m wireMsg
	if err := readJSON(r, maxMsgBytes, &m); err != nil || !allowedTypes[m.Type] {
		n.logf("dropped a message (not an allowed type or too big)")
		_ = s.Reset()
		return
	}
	n.mu.Lock()
	n.inbox = append(n.inbox, inboxMsg{From: id.String(), Type: m.Type,
		Text: sanitize(m.Text, 2000), At: time.Now()})
	if len(n.inbox) > 100 {
		n.inbox = n.inbox[len(n.inbox)-100:]
	}
	n.mu.Unlock()
	n.logf("message received")
	_ = writeJSON(s, wireMsg{Type: "ping", Text: "received"})
}

func (n *node) send(ctx context.Context, id peer.ID, text string) error {
	if !n.isMember(id) {
		return errors.New("not a member of this swarm")
	}
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	s, err := n.h.NewStream(limitedCtx(ctx), id, msgProto)
	if err != nil {
		return err
	}
	defer s.Close()
	if err := writeJSON(s, wireMsg{Type: "text", Text: sanitize(text, 2000)}); err != nil {
		return err
	}
	var ack wireMsg
	return readJSON(bufio.NewReaderSize(io.LimitReader(s, maxMsgBytes), maxMsgBytes), maxMsgBytes, &ack)
}

// Try to join a newly found peer.
func (n *node) tryPeer(ctx context.Context, ai peer.AddrInfo) {
	if ai.ID == n.h.ID() || n.isMember(ai.ID) {
		return
	}
	n.mu.Lock()
	if t, bad := n.rejected[ai.ID]; bad && time.Since(t) < 10*time.Minute {
		n.mu.Unlock()
		return
	}
	n.mu.Unlock()
	cctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	if len(ai.Addrs) > 0 {
		if err := n.h.Connect(cctx, ai); err != nil {
			return
		}
	}
	if err := n.hello(ctx, ai.ID); err != nil {
		if strings.Contains(err.Error(), "not in this swarm") {
			n.mu.Lock()
			n.rejected[ai.ID] = time.Now()
			n.mu.Unlock()
		}
		return
	}
}

// mDNS: find members on the same LAN instantly.
type mdnsNotifee struct {
	n   *node
	ctx context.Context
}

func (m *mdnsNotifee) HandlePeerFound(ai peer.AddrInfo) { go m.n.tryPeer(m.ctx, ai) }

// Model access over libp2p. Membership is the credential: the stream is only
// accepted from a peer that completed the swarm handshake, and libp2p encrypts
// and authenticates the connection. Provider identity is not returned.
type modelFrame struct {
	Type string `json:"type"`
	Data string `json:"data,omitempty"`
}

func (n *node) handleModel(s network.Stream) {
	defer s.Close()
	id := s.Conn().RemotePeer()
	if !n.isMember(id) || n.modelUpstream == "" {
		_ = s.Reset()
		return
	}
	_ = s.SetDeadline(time.Now().Add(10 * time.Minute))
	r := bufio.NewReaderSize(io.LimitReader(s, maxModelReq), maxModelReq)
	var req map[string]any
	if err := readJSON(r, maxModelReq, &req); err != nil {
		_ = writeJSON(s, modelFrame{Type: "error", Data: "invalid model request"})
		return
	}
	req["model"] = n.modelName
	body, _ := json.Marshal(req)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimRight(n.modelUpstream, "/")+"/chat/completions", strings.NewReader(string(body)))
	if err != nil {
		_ = writeJSON(s, modelFrame{Type: "error", Data: "model provider is misconfigured"})
		return
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		_ = writeJSON(s, modelFrame{Type: "error", Data: "model is unavailable"})
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg := "model is unavailable"
		if resp.StatusCode == http.StatusBadRequest {
			msg = "the model rejected the request (too long?)"
		} else if resp.StatusCode == http.StatusServiceUnavailable {
			msg = errBusy.Error()
		}
		_ = writeJSON(s, modelFrame{Type: "error", Data: msg})
		return
	}
	scanner := bufio.NewScanner(io.LimitReader(resp.Body, maxModelResp))
	scanner.Buffer(make([]byte, 64<<10), 1<<20)
	for scanner.Scan() {
		if err := writeJSON(s, modelFrame{Type: "data", Data: scanner.Text()}); err != nil {
			return
		}
	}
	_ = writeJSON(s, modelFrame{Type: "done"})
}

// errBusy: the provider is answering another chat and was asked to take this one only if free.
var errBusy = errors.New("provider is busy")

// modelProviders lists members that provide the model, in random order so load spreads
// out. This PC comes first when it is a provider itself.
func (n *node) modelProviders() []peer.ID {
	n.mu.Lock()
	defer n.mu.Unlock()
	var out []peer.ID
	for id, m := range n.members {
		for _, c := range m.Capabilities {
			if c == "model" {
				out = append(out, id)
				break
			}
		}
	}
	mathrand.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	if n.modelUpstream != "" {
		out = append([]peer.ID{n.h.ID()}, out...)
	}
	return out
}

func (n *node) modelProvider() (peer.ID, bool) {
	p := n.modelProviders()
	if len(p) == 0 {
		return "", false
	}
	return p[0], true
}

func (n *node) modelChat(ctx context.Context, body []byte, w http.ResponseWriter) error {
	var req map[string]any
	if err := json.Unmarshal(body, &req); err != nil {
		return errors.New("invalid model request")
	}
	providers := n.modelProviders()
	if len(providers) == 0 {
		return errors.New("model is unavailable")
	}
	// Try providers one after another until one starts answering. Once any answer has been
	// sent to the client, a later failure just ends the response. With more than one provider,
	// the first round asks each "only if you're free", so a chat goes to an idle PC instead of
	// queueing behind another answer; if every one is busy, the second round waits in line.
	var lastErr error
	rounds := [][]peer.ID{providers}
	if len(providers) > 1 {
		req["swarmnet_if_free"] = true
		rounds = append(rounds, nil)
	}
	for round := 0; round < len(rounds); round++ {
		var busy []peer.ID
		for _, provider := range rounds[round] {
			started, err := n.askProvider(ctx, provider, req, w)
			if err == nil || started {
				return nil
			}
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if errors.Is(err, errBusy) || err.Error() == errBusy.Error() {
				busy = append(busy, provider)
				continue
			}
			lastErr = err
		}
		if round+1 < len(rounds) {
			if len(busy) == 0 {
				break
			}
			delete(req, "swarmnet_if_free")
			rounds[round+1] = busy
		}
	}
	if lastErr != nil && strings.Contains(lastErr.Error(), "rejected the request") {
		return lastErr
	}
	return errors.New("model is unavailable")
}

func (n *node) askProvider(ctx context.Context, provider peer.ID, req map[string]any, w http.ResponseWriter) (bool, error) {
	// If this PC is the provider, call its localhost inference server directly.
	if provider == n.h.ID() {
		req["model"] = n.modelName
		payload, _ := json.Marshal(req)
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost,
			strings.TrimRight(n.modelUpstream, "/")+"/chat/completions", strings.NewReader(string(payload)))
		if err != nil {
			return false, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(httpReq)
		if err != nil {
			return false, err
		}
		defer resp.Body.Close()
		if resp.StatusCode == http.StatusServiceUnavailable {
			return false, errBusy
		}
		if resp.StatusCode >= 500 {
			return false, errors.New("local model failed")
		}
		w.Header().Set("Content-Type", resp.Header.Get("Content-Type"))
		w.WriteHeader(resp.StatusCode)
		flusher, _ := w.(http.Flusher)
		buf := make([]byte, 16<<10)
		var total int64
		for total < maxModelResp {
			k, rerr := resp.Body.Read(buf)
			if k > 0 {
				total += int64(k)
				_, _ = w.Write(buf[:k])
				if flusher != nil {
					flusher.Flush()
				}
			}
			if rerr != nil {
				break
			}
		}
		return true, nil
	}
	s, err := n.h.NewStream(limitedCtx(ctx), provider, modelProto)
	if err != nil {
		return false, err
	}
	defer s.Close()
	_ = s.SetDeadline(time.Now().Add(10 * time.Minute))
	if err := writeJSON(s, req); err != nil {
		return false, err
	}
	contentType := "application/json"
	if req["stream"] == true {
		contentType = "text/event-stream"
	}
	flusher, _ := w.(http.Flusher)
	started := false
	r := bufio.NewReaderSize(io.LimitReader(s, maxModelResp), 64<<10)
	for {
		var frame modelFrame
		if err := readJSON(r, 1<<20, &frame); err != nil {
			if started {
				return true, nil
			}
			return false, err
		}
		switch frame.Type {
		case "done":
			if !started {
				return false, errors.New("provider sent no answer")
			}
			return true, nil
		case "error":
			if !started {
				return false, errors.New(frame.Data)
			}
			return true, nil
		case "data":
			if !started {
				w.Header().Set("Content-Type", contentType)
				w.WriteHeader(http.StatusOK)
				started = true
			}
			_, _ = io.WriteString(w, frame.Data+"\n")
			if flusher != nil {
				flusher.Flush()
			}
		}
	}
}

func (n *node) pingLoop(ctx context.Context) {
	t := time.NewTicker(15 * time.Second)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		n.mu.Lock()
		ids := make([]peer.ID, 0, len(n.members))
		for id := range n.members {
			ids = append(ids, id)
		}
		n.mu.Unlock()
		for _, id := range ids {
			pctx, cancel := context.WithTimeout(limitedCtx(ctx), 10*time.Second)
			res := <-ping.Ping(pctx, n.h, id)
			cancel()
			via, addr := n.connInfo(id)
			n.mu.Lock()
			m := n.members[id]
			if m != nil {
				prev := m.Via
				if res.Error == nil {
					m.RTTms = float64(res.RTT.Microseconds()) / 1000
					m.LastSeen = time.Now()
				}
				m.Via, m.Addr = via, addr
				if prev == "relay" && via == "direct" {
					n.logf("a member upgraded to a direct connection")
				}
				if res.Error != nil && time.Since(m.LastSeen) > 90*time.Second {
					n.logf("a member left (no reply for 90 s)")
					delete(n.members, id)
				}
			}
			n.mu.Unlock()
		}
	}
}

func (n *node) discoveryLoop(ctx context.Context, rd *drouting.RoutingDiscovery, ns string) {
	dutil.Advertise(ctx, rd, ns)
	for {
		fctx, cancel := context.WithTimeout(ctx, 60*time.Second)
		ch, err := rd.FindPeers(fctx, ns)
		if err == nil {
			for ai := range ch {
				go n.tryPeer(ctx, ai)
			}
		}
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-time.After(20 * time.Second):
		}
	}
}

type statusView struct {
	Version          string     `json:"version"`
	Reachability     string     `json:"reachability"`
	MemberCount      int        `json:"member_count"`
	ModelAvailable   bool       `json:"model_available"`
	CoordinatorFound bool       `json:"coordinator_found"`
	Connections      int        `json:"connections"`
	DHTPeers         int        `json:"dht_peers"`
	Uptime           string     `json:"uptime"`
	Inbox            []inboxMsg `json:"inbox"`
	Pin              string     `json:"pin"` // this PC's own pin (see peerPin): how the dashboard names it
}

func (n *node) status() statusView {
	_, modelAvailable := n.modelProvider()
	_, _, coordFound := n.coordinatorPeer()
	n.mu.Lock()
	defer n.mu.Unlock()
	v := statusView{Pin: peerPin(n.h.ID()), Version: version, Reachability: n.reachability,
		MemberCount: len(n.members), ModelAvailable: modelAvailable, CoordinatorFound: coordFound,
		Connections: len(n.h.Network().Conns()),
		Uptime:      time.Since(n.started).Round(time.Second).String(),
		Inbox:       append([]inboxMsg{}, n.inbox...)}
	if n.kdht != nil {
		v.DHTPeers = n.kdht.RoutingTable().Size()
	}
	return v
}

// Shareable multiaddrs (public + relay) for an invite.
func (n *node) inviteAddrs() []string {
	var out []string
	for _, a := range n.h.Addrs() {
		s := a.String()
		if strings.Contains(s, "/127.0.0.1/") || strings.Contains(s, "/::1/") {
			continue
		}
		out = append(out, s+"/p2p/"+n.h.ID().String())
	}
	if len(out) > 8 {
		out = out[:8]
	}
	return out
}

func (n *node) serveAPI(addr, token string) {
	mux := http.NewServeMux()
	auth := func(f http.HandlerFunc) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("X-SwarmNet-Token") != token {
				http.Error(w, "forbidden", http.StatusForbidden)
				return
			}
			f(w, r)
		}
	}
	mux.HandleFunc("/status", auth(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(n.status())
	}))
	mux.HandleFunc("/invite", auth(func(w http.ResponseWriter, r *http.Request) {
		c := *n.swarm
		c.Bootstrap = nil
		if r.URL.Query().Get("addresses") == "1" {
			c.Bootstrap = n.inviteAddrs()
		}
		_, _ = w.Write([]byte(encodeInvite(&c)))
	}))
	mux.HandleFunc("/model/status", auth(func(w http.ResponseWriter, r *http.Request) {
		_, available := n.modelProvider()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"available": available, "access": "libp2p"})
	}))
	mux.HandleFunc("/model/chat", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST only", http.StatusMethodNotAllowed)
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, maxModelReq))
		if err != nil {
			http.Error(w, "invalid model request", http.StatusBadRequest)
			return
		}
		if err := n.modelChat(r.Context(), body, w); err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
		}
	}))
	// This PC's heartbeat to the dashboard PC, carried over the mesh (for PCs that can't reach it directly).
	mux.HandleFunc("/node/heartbeat", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST only", http.StatusMethodNotAllowed)
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, maxNodeReq+1))
		if err != nil || len(body) > maxNodeReq {
			http.Error(w, "heartbeat too large", http.StatusRequestEntityTooLarge)
			return
		}
		out, via, err := n.nodeHeartbeat(r.Context(), body)
		if err != nil {
			code := http.StatusBadGateway
			if errors.Is(err, errNoCoordinator) {
				code = http.StatusServiceUnavailable
			}
			http.Error(w, err.Error(), code)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-SwarmNet-Path", via) // direct or relay
		_, _ = w.Write(out)
	}))
	mux.HandleFunc("/status/report", auth(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodPost {
			if n.coordUpstream == "" {
				http.Error(w, "only a coordinator signs aggregate status", http.StatusForbidden)
				return
			}
			body, err := io.ReadAll(io.LimitReader(r.Body, 8193))
			if err != nil || len(body) > 8192 {
				http.Error(w, "status report too large", http.StatusRequestEntityTooLarge)
				return
			}
			env, err := n.signStatusReport(body)
			if err != nil {
				http.Error(w, err.Error(), http.StatusBadRequest)
				return
			}
			_, _ = w.Write(env)
			return
		}
		if r.Method != http.MethodGet {
			http.Error(w, "GET or POST only", http.StatusMethodNotAllowed)
			return
		}
		env := n.currentStatusEnvelope()
		if env == nil {
			http.Error(w, "no fresh signed status report", http.StatusNotFound)
			return
		}
		_, _ = w.Write(env)
	}))
	// Every coordinator this PC knows (the dashboard process peers with each one over the mesh).
	mux.HandleFunc("/coordinators", auth(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"coordinators": n.coordinatorPeers(), "self": n.coordUpstream != ""})
	}))
	// Swap summaries with one coordinator: POST /peer/exchange?id=<peer id>, body = our summary.
	mux.HandleFunc("/peer/exchange", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST only", http.StatusMethodNotAllowed)
			return
		}
		id, err := peer.Decode(r.URL.Query().Get("id"))
		if err != nil {
			http.Error(w, "bad peer id", http.StatusBadRequest)
			return
		}
		body, err := io.ReadAll(io.LimitReader(r.Body, maxCoordReq+1))
		if err != nil || len(body) > maxCoordReq {
			http.Error(w, "summary too large", http.StatusRequestEntityTooLarge)
			return
		}
		out, err := n.coordExchange(r.Context(), id, body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(out)
	}))
	// Training over the mesh (pipeproto.go). The local training process asks for a loopback port that
	// reaches a peer's stage, and says which local ports which peers may reach.
	mux.HandleFunc("/pipe/open", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST only", http.StatusMethodNotAllowed)
			return
		}
		port, perr := strconv.Atoi(r.URL.Query().Get("port"))
		if perr != nil {
			http.Error(w, "bad port", http.StatusBadRequest)
			return
		}
		lp, err := n.pipeOpen(r.URL.Query().Get("pin"), port)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"port": lp})
	}))
	mux.HandleFunc("/pipe/allow", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST only", http.StatusMethodNotAllowed)
			return
		}
		var req struct {
			Ports []int    `json:"ports"`
			Pins  []string `json:"pins"`
		}
		if json.NewDecoder(io.LimitReader(r.Body, 8<<10)).Decode(&req) != nil {
			http.Error(w, "bad body", http.StatusBadRequest)
			return
		}
		if err := n.pipeSetAllow(req.Ports, req.Pins); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	mux.HandleFunc("/pipe/close", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST only", http.StatusMethodNotAllowed)
			return
		}
		n.pipeCloseAll()
		w.WriteHeader(http.StatusNoContent)
	}))
	mux.HandleFunc("/coordinator", auth(func(w http.ResponseWriter, r *http.Request) {
		_, via, found := n.coordinatorPeer()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"found": found, "path": via})
	}))
	mux.HandleFunc("/send", auth(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "POST only", http.StatusMethodNotAllowed)
			return
		}
		var req struct{ Peer, Text string }
		if err := json.NewDecoder(io.LimitReader(r.Body, maxMsgBytes)).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		id, err := n.resolve(req.Peer)
		if err == nil {
			err = n.send(r.Context(), id, req.Text)
		}
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		_, _ = w.Write([]byte("sent\n"))
	}))
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	if err := srv.ListenAndServe(); err != nil {
		n.logf("! local API not available on %s: %v", addr, err)
	}
}

func (n *node) resolve(s string) (peer.ID, error) {
	n.mu.Lock()
	defer n.mu.Unlock()
	for id := range n.members {
		if id.String() == s {
			return id, nil
		}
	}
	return "", errors.New("that peer is not a connected member")
}

func run(args []string) {
	fs := flag.NewFlagSet("run", flag.ExitOnError)
	hn, _ := os.Hostname()
	name := fs.String("name", hn, "name for this PC")
	port := fs.Int("port", 4001, "port for TCP and QUIC")
	api := fs.String("api", defaultAPI, "local control API address (keep it on 127.0.0.1)")
	modelUpstream := fs.String("model-upstream", "", "localhost OpenAI-compatible inference API to provide through SwarmNet")
	modelName := fs.String("model-name", "swarmnet", "model name provided through SwarmNet")
	coordUp := fs.String("coordinator-upstream", "", "dashboard PC only: local dashboard URL (http://127.0.0.1:8470) that receives heartbeats from PCs joining over the internet")
	_ = fs.Parse(args)
	if !strings.HasPrefix(*api, "127.0.0.1:") && !strings.HasPrefix(*api, "localhost:") {
		fail("the local API must stay on 127.0.0.1")
	}

	sw, err := loadSwarm()
	if err != nil {
		fail("%v", err)
	}
	key, _ := hex.DecodeString(sw.Key)
	upstream := ""
	if *coordUp != "" {
		if upstream, err = parseUpstream(*coordUp); err != nil {
			fail("%v", err)
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	n := &node{swarm: sw, key: key, name: sanitize(*name, 40),
		modelUpstream: strings.TrimRight(*modelUpstream, "/"), modelName: sanitize(*modelName, 80),
		members: map[peer.ID]*member{}, relays: map[peer.ID]peer.AddrInfo{},
		rejected: map[peer.ID]time.Time{}, reachability: "checking…", started: time.Now(),
		coordUpstream: upstream, token: apiToken(), nodeRate: map[peer.ID]*bucket{}}
	for _, s := range sw.Relays {
		if ai, err := addrInfo(s); err == nil {
			n.relays[ai.ID] = ai
		}
	}

	var kdht *dht.IpfsDHT
	peerSource := func(ctx context.Context, num int) <-chan peer.AddrInfo {
		out := make(chan peer.AddrInfo, num)
		go func() {
			defer close(out)
			for _, ai := range n.knownRelays() {
				if num <= 0 {
					return
				}
				select {
				case out <- ai:
					num--
				case <-ctx.Done():
					return
				}
			}
			if kdht == nil {
				return
			}
			for _, p := range kdht.RoutingTable().ListPeers() {
				if num <= 0 {
					return
				}
				select {
				case out <- kdht.Host().Peerstore().PeerInfo(p):
					num--
				case <-ctx.Done():
					return
				}
			}
		}()
		return out
	}

	listenAddrs := []string{
		fmt.Sprintf("/ip4/0.0.0.0/tcp/%d", *port),
		fmt.Sprintf("/ip4/0.0.0.0/udp/%d/quic-v1", *port),
		fmt.Sprintf("/ip6/::/tcp/%d", *port),
		fmt.Sprintf("/ip6/::/udp/%d/quic-v1", *port),
	}
	if sw.Isolated {
		listenAddrs = []string{
			fmt.Sprintf("/ip4/127.0.0.1/tcp/%d", *port),
			fmt.Sprintf("/ip4/127.0.0.1/udp/%d/quic-v1", *port),
			fmt.Sprintf("/ip6/::1/tcp/%d", *port),
			fmt.Sprintf("/ip6/::1/udp/%d/quic-v1", *port),
		}
	}
	opts := []libp2p.Option{
		libp2p.Identity(loadIdentity()),
		libp2p.ListenAddrStrings(listenAddrs...),
	}
	if !sw.Isolated {
		opts = append(opts,
			libp2p.NATPortMap(),         // ask the router to open a port (UPnP / NAT-PMP)
			libp2p.EnableNATService(),   // help others learn if they're reachable
			libp2p.EnableHolePunching(), // direct connections through home routers
			libp2p.EnableRelay(),
			libp2p.EnableAutoRelayWithPeerSource(peerSource), // relay fallback when hole punching fails
		)
	}
	opts = append(opts, libp2p.Routing(func(h host.Host) (routing.PeerRouting, error) {
		var err error
		// kad-dht >= 0.43: New(host, options...) — the context argument was removed.
		// Isolated CI mode gets no bootstrap peers and never bootstraps below.
		bootstrap := dht.GetDefaultBootstrapPeerAddrInfos()
		if sw.Isolated {
			bootstrap = nil
		}
		kdht, err = dht.New(h, dht.Mode(dht.ModeAuto), dht.BootstrapPeers(bootstrap...))
		return kdht, err
	}))
	h, err := libp2p.New(opts...)
	if err != nil {
		fail("start libp2p: %v", err)
	}
	defer h.Close()
	n.h, n.kdht = h, kdht

	h.SetStreamHandler(helloProto, n.handleHello)
	h.SetStreamHandler(msgProto, n.handleMsg)
	h.SetStreamHandler(modelProto, n.handleModel)
	h.SetStreamHandler(statusProto, n.handleStatus)
	h.SetStreamHandler(pipeProto, n.handlePipe) // any member PC may host a training stage; ports are allowlisted
	if n.coordUpstream != "" {
		h.SetStreamHandler(nodeProto, n.handleNode) // only the dashboard PC answers this protocol
		h.SetStreamHandler(coordProto, n.handleCoord)
	}
	go n.serveAPI(*api, n.token)

	fmt.Printf("SwarmNet mesh %s\n", version)
	fmt.Println("Only swarm members can use SwarmNet protocols. Provider identity is not displayed in the client.")

	// Reachability (public / private behind NAT).
	if sub, err := h.EventBus().Subscribe(new(event.EvtLocalReachabilityChanged)); err == nil {
		go func() {
			for e := range sub.Out() {
				r := e.(event.EvtLocalReachabilityChanged).Reachability.String()
				n.mu.Lock()
				n.reachability = r
				n.mu.Unlock()
				n.logf("network reachability: %s%s", r, map[bool]string{true: " (behind a router: will use hole punching / relays)", false: ""}[strings.EqualFold(r, "private")])
			}
		}()
	}

	if sw.Isolated {
		n.logf("isolated CI test swarm: loopback only; public bootstrap, DHT discovery, mDNS, and relays disabled")
	} else {
	// Public bootstrap: join the libp2p DHT (used only for finding peers and relays).
	var wg sync.WaitGroup
	for _, ai := range dht.GetDefaultBootstrapPeerAddrInfos() {
		wg.Add(1)
		go func(ai peer.AddrInfo) {
			defer wg.Done()
			c, cancel := context.WithTimeout(ctx, 20*time.Second)
			defer cancel()
			_ = h.Connect(c, ai)
		}(ai)
	}
	wg.Wait()
	if err := kdht.Bootstrap(ctx); err != nil {
		n.logf("! DHT bootstrap: %v", err)
	}
	n.logf("connected to the public libp2p network (%d peers)", len(h.Network().Peers()))

	// Addresses from the invite (the inviting PC).
	for _, s := range sw.Bootstrap {
		if a, err := ma.NewMultiaddr(s); err == nil {
			if ai, err := peer.AddrInfoFromP2pAddr(a); err == nil {
				go n.tryPeer(ctx, *ai)
			}
		}
	}

	ns := namespace(sw)
	if svc := mdns.NewMdnsService(h, ns, &mdnsNotifee{n: n, ctx: ctx}); svc.Start() == nil {
		defer svc.Close()
	}
	go n.discoveryLoop(ctx, drouting.NewRoutingDiscovery(kdht), ns)
	if n.coordUpstream != "" {
		// Announce under the swarm's secret rendezvous name, like relays do, so new PCs find us without an address.
		dutil.Advertise(ctx, drouting.NewRoutingDiscovery(kdht), coordNS(ns))
		n.logf("this PC is a coordinator: accepting PCs that join over the internet, and peering with other coordinators")
	}
	// Every PC looks for coordinators; a coordinator keeps looking so it can see the others.
	go n.coordinatorLoop(ctx, drouting.NewRoutingDiscovery(kdht), ns)
	go n.pingLoop(ctx)
	go n.relayLoop(ctx, drouting.NewRoutingDiscovery(kdht))
	}

	tick := time.NewTicker(60 * time.Second)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			fmt.Println("\nstopping")
			return
		case <-tick.C:
			st := n.status()
			n.logf("status: %s · %d members · model available: %v", st.Reachability, st.MemberCount, st.ModelAvailable)
		}
	}
}

// knownRelays returns SwarmNet relays this node knows of (swarm.json first, then the DHT).
func (n *node) knownRelays() []peer.AddrInfo {
	n.mu.Lock()
	defer n.mu.Unlock()
	out := make([]peer.AddrInfo, 0, len(n.relays))
	for _, ai := range n.relays {
		out = append(out, ai)
	}
	return out
}

// relayLoop finds open SwarmNet relays on the DHT and keeps connections to a few of them,
// so a PC behind a home router stays reachable for chat and training through them.
func (n *node) relayLoop(ctx context.Context, rd *drouting.RoutingDiscovery) {
	for _, ai := range n.knownRelays() {
		go func(ai peer.AddrInfo) {
			c, cancel := context.WithTimeout(ctx, 30*time.Second)
			defer cancel()
			_ = n.h.Connect(c, ai)
		}(ai)
	}
	for {
		fctx, cancel := context.WithTimeout(ctx, 60*time.Second)
		if ch, err := rd.FindPeers(fctx, relayNS); err == nil {
			for ai := range ch {
				if ai.ID == n.h.ID() || len(ai.Addrs) == 0 {
					continue
				}
				n.mu.Lock()
				_, known := n.relays[ai.ID]
				full := len(n.relays) >= maxRelays
				if !known && !full {
					n.relays[ai.ID] = ai
				}
				n.mu.Unlock()
				if !known && !full {
					n.logf("found a SwarmNet relay")
					go func(ai peer.AddrInfo) {
						c, cancel := context.WithTimeout(ctx, 30*time.Second)
						defer cancel()
						_ = n.h.Connect(c, ai)
					}(ai)
				}
			}
		}
		cancel()
		select {
		case <-ctx.Done():
			return
		case <-time.After(2 * time.Minute):
		}
	}
}

func addrInfo(s string) (peer.AddrInfo, error) {
	a, err := ma.NewMultiaddr(strings.TrimSpace(s))
	if err != nil {
		return peer.AddrInfo{}, err
	}
	ai, err := peer.AddrInfoFromP2pAddr(a)
	if err != nil {
		return peer.AddrInfo{}, err
	}
	return *ai, nil
}

// ---------------------------------------------------------------- CLI

func apiGet(path string) []byte {
	req, _ := http.NewRequest("GET", "http://"+defaultAPI+path, nil)
	req.Header.Set("X-SwarmNet-Token", apiToken())
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		fail("the mesh node isn't running on this PC (start it with `swarmnet-mesh run`)")
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 {
		fail("%s", strings.TrimSpace(string(b)))
	}
	return b
}

func main() {
	if len(os.Args) < 2 {
		fmt.Println("usage: swarmnet-mesh run [--model-upstream URL] | status | invite | add-relay <addr> | relay [--public] | version")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "version":
		fmt.Println(version)
	case "init", "join":
		// Kept so older scripts and installers don't break. An invite, if one is given, can still carry
		// relay addresses; its key is ignored. In CI, loadSwarm fails closed unless isolated.
		c, err := loadSwarm()
		if err != nil {
			fail("%v", err)
		}
		if c.Isolated {
			loadIdentity()
			fmt.Println("Isolated CI test swarm ready: public bootstrap disabled. Now run: swarmnet-mesh run")
			return
		}
		if len(os.Args) > 2 {
			if inv, err := decodeInvite(os.Args[2]); err == nil {
				c.Bootstrap, c.Relays = inv.Bootstrap, inv.Relays
			}
		}
		saveSwarm(c)
		loadIdentity()
		fmt.Println("There is one SwarmNet swarm and every PC is already in it: no invite code is needed. Now run: swarmnet-mesh run")
	case "run":
		run(os.Args[2:])
	case "relay":
		if isCI(os.Getenv) {
			fail("refusing to launch SwarmNet relay in CI: relays use public bootstrap/DHT")
		}
		runRelay(os.Args[2:])
	case "add-relay":
		if len(os.Args) < 3 {
			fail("usage: swarmnet-mesh add-relay /ip4/<address>/tcp/4001/p2p/<relay-id>")
		}
		c, err := loadSwarm()
		if err != nil {
			fail("%v", err)
		}
		if c.Isolated {
			fail("refusing to add a relay in isolated CI test mode")
		}
		if _, err := addrInfo(os.Args[2]); err != nil {
			fail("that isn't a relay address with /p2p/<id> at the end: %v", err)
		}
		for _, r := range c.Relays {
			if r == os.Args[2] {
				fmt.Println("already listed")
				return
			}
		}
		c.Relays = append(c.Relays, os.Args[2])
		saveSwarm(c)
		fmt.Println("Relay added. Restart the mesh to use it; new invites include it.")
	case "status":
		var st statusView
		_ = json.Unmarshal(apiGet("/status"), &st)
		fmt.Printf("SwarmNet mesh %s · up %s\nreachability: %s · %d members · model available: %v\n",
			st.Version, st.Uptime, st.Reachability, st.MemberCount, st.ModelAvailable)
	case "invite":
		path := "/invite"
		if len(os.Args) > 2 && os.Args[2] == "--show-addresses" {
			path += "?addresses=1"
		}
		fmt.Println(string(apiGet(path)))
	case "send":
		if len(os.Args) < 4 {
			fail("usage: swarmnet-mesh send <peer-id> <text>")
		}
		body, _ := json.Marshal(map[string]string{"Peer": os.Args[2], "Text": strings.Join(os.Args[3:], " ")})
		req, _ := http.NewRequest("POST", "http://"+defaultAPI+"/send", strings.NewReader(string(body)))
		req.Header.Set("X-SwarmNet-Token", apiToken())
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			fail("the mesh node isn't running on this PC")
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		fmt.Print(string(b))
	default:
		fail("unknown command %q", os.Args[1])
	}
}
