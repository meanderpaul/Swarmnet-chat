// SwarmNet relay node: `swarmnet-mesh relay`.
//
// A relay helps SwarmNet PCs that sit behind home routers reach each other. It:
//   - offers libp2p circuit relay v2 with limits big enough for SwarmNet chat and training
//     (the public IPFS relays cut a connection after 128 KB / 2 minutes),
//   - announces itself on the public libp2p DHT under relayNS, so every SwarmNet PC finds it
//     without any setup, and
//   - acts as a full DHT server, which makes peer discovery faster and steadier for everyone.
//
// A relay is stateless and open:
//   - It is never a swarm member and holds no swarm key. It can't open SwarmNet streams
//     (hello, msg, model); it only forwards bytes. Those bytes are end-to-end encrypted
//     between the two PCs (Noise / TLS 1.3), so the relay can't read chats or training data.
//   - It keeps only its own identity key (so its address stays the same) and stores nothing
//     else: no models, chats, peer lists or logs of traffic.
//   - What it can see is connection metadata: which peer IDs/IP addresses talk through it,
//     when, and how much. The SwarmNet docs say this plainly.
//
// Contribution credit: a relay's own counters can't prove anything to anyone else, so they
// are shown locally only. Rewards need verifiable accounting (signed receipts from the PCs
// that used the relay), which comes with the token phase.
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/libp2p/go-libp2p"
	dht "github.com/libp2p/go-libp2p-kad-dht"
	"github.com/libp2p/go-libp2p/core/event"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/routing"
	drouting "github.com/libp2p/go-libp2p/p2p/discovery/routing"
	dutil "github.com/libp2p/go-libp2p/p2p/discovery/util"
	"github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/relay"
)

func runRelay(args []string) {
	fs := flag.NewFlagSet("relay", flag.ExitOnError)
	port := fs.Int("port", 4001, "port for TCP and QUIC (forward it on the router, TCP and UDP)")
	public := fs.Bool("public", false, "this PC is reachable from the internet (port forwarded or public IP); "+
		"without it the relay waits until the network confirms it is reachable")
	maxRes := fs.Int("max-reservations", 512, "most PCs that may hold a relay slot at once")
	maxCirc := fs.Int("max-circuits", 32, "most relayed connections per PC")
	dataMB := fs.Int("data-mb", 512, "most data per relayed connection, in MB")
	minutes := fs.Int("minutes", 60, "longest a relayed connection may last, in minutes")
	_ = fs.Parse(args)

	rc := relay.DefaultResources()
	rc.Limit = &relay.RelayLimit{Duration: time.Duration(*minutes) * time.Minute, Data: int64(*dataMB) << 20}
	rc.MaxReservations = *maxRes
	rc.MaxCircuits = *maxCirc
	rc.ReservationTTL = time.Hour
	rc.BufferSize = 64 << 10

	var kdht *dht.IpfsDHT
	opts := []libp2p.Option{
		libp2p.Identity(loadIdentity()),
		libp2p.ListenAddrStrings(
			fmt.Sprintf("/ip4/0.0.0.0/tcp/%d", *port),
			fmt.Sprintf("/ip4/0.0.0.0/udp/%d/quic-v1", *port),
			fmt.Sprintf("/ip6/::/tcp/%d", *port),
			fmt.Sprintf("/ip6/::/udp/%d/quic-v1", *port),
		),
		libp2p.NATPortMap(), // ask the router to forward the port (UPnP / NAT-PMP)
		libp2p.EnableNATService(),
		libp2p.EnableRelayService(relay.WithResources(rc)),
		libp2p.Routing(func(h host.Host) (routing.PeerRouting, error) {
			var err error
			kdht, err = dht.New(h, dht.Mode(dht.ModeServer),
				dht.BootstrapPeers(dht.GetDefaultBootstrapPeerAddrInfos()...))
			return kdht, err
		}),
	}
	if *public {
		opts = append(opts, libp2p.ForceReachabilityPublic())
	}
	h, err := libp2p.New(opts...)
	if err != nil {
		fail("start libp2p: %v", err)
	}
	defer h.Close()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	started := time.Now()
	var mu sync.Mutex
	reach := "checking…"
	if *public {
		reach = "public (set by --public)"
	}
	getReach := func() string { mu.Lock(); defer mu.Unlock(); return reach }

	fmt.Printf("SwarmNet relay %s\n", version)
	fmt.Printf("relay ID: %s\n", h.ID())
	fmt.Println("Forwards encrypted SwarmNet connections. Stores nothing but this ID; can't read what it forwards.")
	fmt.Printf("limits: %d MB and %d minutes per relayed connection, %d relay slots\n", *dataMB, *minutes, *maxRes)

	if sub, err := h.EventBus().Subscribe(new(event.EvtLocalReachabilityChanged)); err == nil {
		go func() {
			for e := range sub.Out() {
				r := e.(event.EvtLocalReachabilityChanged).Reachability.String()
				mu.Lock()
				reach = r
				mu.Unlock()
				logRelay("network reachability: %s", r)
				if strings.EqualFold(r, "private") {
					logRelay("! not reachable from the internet: forward TCP and UDP port %d on the router to this PC", *port)
				}
			}
		}()
	}

	for _, ai := range dht.GetDefaultBootstrapPeerAddrInfos() {
		go func(ai peer.AddrInfo) {
			c, cancel := context.WithTimeout(ctx, 20*time.Second)
			defer cancel()
			_ = h.Connect(c, ai)
		}(ai)
	}
	if err := kdht.Bootstrap(ctx); err != nil {
		logRelay("! DHT bootstrap: %v", err)
	}
	go func() {
		// Announce on the DHT so SwarmNet PCs find this relay on their own.
		time.Sleep(10 * time.Second)
		dutil.Advertise(ctx, drouting.NewRoutingDiscovery(kdht), relayNS)
		logRelay("announced as a SwarmNet relay")
	}()

	lastAddrs := ""
	t := time.NewTicker(time.Minute)
	defer t.Stop()
	for i := 0; ; i++ {
		if a := shareableAddrs(h); a != lastAddrs {
			lastAddrs = a
			if a != "" {
				fmt.Println("addresses (any SwarmNet PC can pin one with `swarmnet-mesh add-relay <address>`):")
				fmt.Print(a)
			}
		}
		if i%5 == 0 {
			logRelay("status: %s · %d connections · %d DHT peers · up %s", getReach(), len(h.Network().Conns()),
				kdht.RoutingTable().Size(), time.Since(started).Round(time.Minute))
		}
		select {
		case <-ctx.Done():
			fmt.Println("\nstopping")
			return
		case <-t.C:
		}
	}
}

// shareableAddrs lists this relay's non-local addresses, one per line, with its ID.
func shareableAddrs(h host.Host) string {
	var out []string
	for _, a := range h.Addrs() {
		s := a.String()
		if strings.Contains(s, "/127.0.0.1/") || strings.Contains(s, "/::1/") || strings.Contains(s, "/p2p-circuit") ||
			strings.HasPrefix(s, "/ip4/10.") || strings.HasPrefix(s, "/ip4/192.168.") || strings.HasPrefix(s, "/ip6/fe80") {
			continue
		}
		out = append(out, "  "+s+"/p2p/"+h.ID().String()+"\n")
	}
	sort.Strings(out)
	return strings.Join(out, "")
}

func logRelay(f string, a ...any) {
	fmt.Printf("%s  %s\n", time.Now().Format("15:04:05"), fmt.Sprintf(f, a...))
}
