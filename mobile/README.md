# SwarmNet Chat mobile

A phone version of SwarmNet Chat with the same dark design, hamburger drawer,
saved chats, search, rename, swarm status, and streaming replies as the
Windows application.

The phone is chat only. It runs no GPU node, no node agent, no tray, no
training, and no update machinery. It contributes no GPU, CPU, or RAM. Saved
chats stay in the phone browser's local storage.

## Why there is a bridge on the coordinator PC

The coordinator chat API is local-only on purpose. Chat spends the swarm's
GPUs, so `POST /api/chat` and `GET /api/chat/status` answer only on the PC
that runs the dashboard. A phone calling the coordinator's home network
address directly is refused, and this mobile version does not weaken that
rule.

`mobile_server.py` is a small bridge the owner starts on the coordinator PC
itself. It serves the phone page, checks the pairing PIN, and makes the
coordinator calls itself over loopback at `http://127.0.0.1:8470`. The phone
never talks to the coordinator directly.

The bridge forwards only:

- chat messages to the coordinator's streaming chat endpoint
- a filtered status line: connected or not, node count, and whether the
  model is ready, loading, not serving, or unavailable

Provider names, peer IDs, addresses, pooled hardware, and model detail are
not sent to the phone.

## Run it on the laptop coordinator PC

Start SwarmNet on the laptop first and make sure a model is being served.
Then, from the root of a `Swarmnet-chat` checkout on that laptop:

```bash
python3 mobile/mobile_server.py
```

The bridge uses only the Python standard library. It prints the phone URL and
a six digit pairing PIN, for example:

```text
SwarmNet Chat mobile bridge
  Phone:       http://192.168.1.206:8488/
  This PC:     http://127.0.0.1:8488/
  Coordinator: http://127.0.0.1:8470 (loopback only)
  Pairing PIN: 123456
```

Open the printed phone URL on the phone, enter the PIN once, and chat. The
phone receives a long-lived, signed, HttpOnly pairing cookie. Without the
PIN there is no chat and no swarm status.

Keep the bridge terminal running while using the phone. Press Ctrl+C to stop
it. This first slice does not install a background service.

The saved PIN and cookie secret live in `~/.swarmnet/mobile-chat.json` on the
coordinator PC, with owner-only file permissions where the operating system
supports them. To make a new PIN and unpair phones that used the old one:

```bash
python3 mobile/mobile_server.py --reset-pin
```

Useful options:

```bash
python3 mobile/mobile_server.py --help
python3 mobile/mobile_server.py --port 8488
python3 mobile/mobile_server.py --host 127.0.0.1
```

The coordinator URL is deliberately restricted to loopback. The bridge must
run on the coordinator PC.

## Home Wi-Fi and Tailscale

The default bind listens on all interfaces so the phone can reach the bridge
on trusted home Wi-Fi or through Tailscale.

- At home, use the printed LAN URL, such as `http://192.168.1.206:8488/`.
- Away from home, use the coordinator PC's Tailscale address or name with
  port 8488, such as `http://100.x.y.z:8488/`. Tailscale carries the traffic
  inside your private tailnet.
- If the phone cannot connect, check that the bridge is still running and
  that the coordinator PC firewall allows port 8488 on the private network.

Do not port-forward port 8488. Do not expose this bridge to the public
internet. Pairing is an owner gate for a trusted home network or Tailscale,
not a public login service.

Plain HTTP on home Wi-Fi is not encrypted, so use it only on a network you
trust. Tailscale is the better path when encryption matters or when you are
away from home.

## Home screen app

The page includes a web app manifest, SwarmNet icons, a standalone display
mode, and a service worker for the page shell. API calls are never cached.

Browser rules still apply. Full PWA installation and service workers usually
require a secure context, such as HTTPS or localhost. On plain home Wi-Fi
HTTP, Android Chrome may offer a home-screen shortcut instead of a full
install. The chat, pairing cookie, drawer, saved chats, and streaming still
work from that shortcut. A trusted HTTPS setup can use the included manifest
and service worker as a full installed PWA.

## Plain states

The page explains the common failures without stack traces:

- wrong or expired pairing
- coordinator not answering
- coordinator running but no model serving yet
- model still loading
- model unavailable through the coordinator
- a reply interrupted partway through, with the received part saved
- a chat that has grown too long to send

## Honest limits

- Home network or Tailscale only. This is not a public web chat.
- The coordinator PC and this bridge must both be running.
- The phone contributes no resources and cannot keep the swarm alive.
- Saved chats are per phone browser. Clearing site data deletes them, and
  they do not sync with Windows Chat.
- This first slice has text chat, saved chats, search, rename, delete,
  status, stop, and streaming. It does not yet have Windows Chat file
  attachments or the code canvas.
- A native phone app that joins the libp2p mesh directly is a later, bigger
  project. This bridge is the smaller honest slice: the owner extends chat
  from the coordinator PC to a paired phone.

## Tests

The tests use a mock coordinator on ephemeral loopback ports. They never join
the live swarm, use a public bootstrap, or reach a real SwarmNet machine.

```bash
python3 -m pytest -q mobile/tests
```
