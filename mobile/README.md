# SwarmNet Chat mobile and closed test links

A phone version of SwarmNet Chat with the same dark design, hamburger drawer,
saved chats, search, rename, swarm status, and streaming replies as the
Windows application.

The phone is chat only. It runs no GPU node, no node agent, no tray, no
training, and no update machinery. It contributes no GPU, CPU, or RAM. Saved
chats stay in the phone browser's local storage.

The same bridge can also give a small known group a private test link. Every
tester gets one named code. The point is for people to use the swarm and show
where it works, where it is slow, and where it fails, so the defaults are
generous and the limits are there for fairness.

## Why there is a bridge on the coordinator PC

The coordinator chat API is local-only on purpose. Chat spends the swarm's
GPUs, so `POST /api/chat` and `GET /api/chat/status` answer only on the PC
that runs the dashboard. A phone calling the coordinator's home network
address directly is refused, and this mobile version does not weaken that
rule.

`mobile_server.py` is a small bridge the owner starts on the coordinator PC
itself. It serves the page, checks the owner PIN or a named tester code, and
makes the coordinator calls itself over loopback at
`http://127.0.0.1:8470`. Phones and testers never talk to the coordinator
directly.

Status sent to a browser is filtered to connected or not, node count,
whether the model is ready, loading, not serving, or unavailable, and for a
tester, their own name and remaining messages. Provider names, peer IDs,
addresses, pooled hardware, and model detail are not sent to testers.

## Run it on the laptop coordinator PC

Start SwarmNet on the laptop first and make sure a model is being served.
Then, from the root of a `Swarmnet-chat` checkout on that laptop:

```bash
python3 mobile/mobile_server.py
```

The bridge uses only the Python standard library. It prints the phone URL,
the six digit owner PIN, the active invite count, and the local test log
path. The owner PIN is unlimited. Keep the bridge terminal running while it
is in use. Press Ctrl+C to stop it. This slice does not install a background
service.

The saved owner PIN and cookie secret live in
`~/.swarmnet/mobile-chat.json`. Named invite hashes and usage counts live in
`~/.swarmnet/mobile-chat-invites.json`. The development log lives in
`~/.swarmnet/mobile-chat-events.jsonl`. Owner-only file permissions are used
where the operating system supports them.

To make a new owner PIN and unpair browsers that used the old cookie secret:

```bash
python3 mobile/mobile_server.py --reset-pin
```

Resetting the PIN also rotates the cookie secret, so testers must enter their
still-valid named code again. It does not revoke their invites.

Useful options:

```bash
python3 mobile/mobile_server.py --help
python3 mobile/mobile_server.py --port 8488
python3 mobile/mobile_server.py --host 127.0.0.1
python3 mobile/mobile_server.py --max-generations 1
```

The coordinator URL is deliberately restricted to loopback. The bridge must
run on the coordinator PC.

## Named tester invites

A name is required. One active code belongs to one person, and that name is
the identity in the tester page, the owner list, the stats, and every log
event.

Create an invite while the bridge is running or stopped:

```bash
python3 mobile/mobile_server.py --invite "Dan"
```

Defaults for a small known group are 14 days, 200 messages total, 60
messages per rolling hour, and one answer in progress for that person. Tune
one person when needed:

```bash
python3 mobile/mobile_server.py --invite "Dan" --days 14 --messages 200 --per-hour 60
```

The private code has 128 random bits and is printed once. Only its SHA-256
hash is saved. If it is lost, revoke that invite and make a new one. Send the
link and code separately when you can, and do not put the code in the URL.

List people, expiry, usage, caps, and revoked state:

```bash
python3 mobile/mobile_server.py --invites
```

Revoke by name or id:

```bash
python3 mobile/mobile_server.py --revoke "Dan"
```

Revocation takes effect on the next request. That tester is out even if they
still have the link, the code, and the browser cookie.

A tester opens the link, reads the closed test notice, and enters their code
once. The browser receives a signed, HttpOnly cookie tied to that named
invite. The page shows who they are testing as and how many messages they
have left. Expired, revoked, capped, and hourly-limited codes get plain
states. Repeated wrong code tries are rate-limited by client address.

The global answer cap defaults to 1 across the owner and all testers, because
a two-PC swarm is roughly one generation at a time. Change it only when the
swarm can honestly carry more:

```bash
python3 mobile/mobile_server.py --max-generations 2
```

Testers who arrive while the swarm is full get a plain "answering someone
else" message instead of a hanging request. The owner waits for the active
answer to finish, and testers cannot take the freed slot ahead of a waiting
owner. An answer already in progress is never interrupted to make room.

## Development log and stats

This is a closed test, and the page says so before anyone chats:

> SwarmNet is running on the owner's PCs. Tester chats are logged with your
> name on the coordinator PC so Paul can improve SwarmNet. Do not send
> anything private. Answers may be slow, or unavailable when the PCs are
> busy or off.

The local append-only JSONL log is:

```text
~/.swarmnet/mobile-chat-events.jsonl
```

One JSON object per line, with timestamp, event, user name, role, and invite
id where one applies. Events include `code_created`, `code_redeemed`,
`code_revoked`, `paired`, `message_sent`, `answer_completed`, `stopped`,
`error`, `busy_rejection`, and `cap_hit`.

Chat events include the conversation text, latest prompt, answer text where
one arrived, prompt and answer lengths, message count, latency, buffered or
streaming transport, and the last cheaply available model and swarm state.
Owner PIN traffic is logged under `Owner`, so the development data is
complete. Invite codes, PINs, and cookies are never logged.

The bridge never uploads the log anywhere. It stays on the coordinator PC
until Paul chooses to hand the raw JSONL to Mia or Claude for analysis.
There is no automatic rotation in this slice. The file is append-only text;
if it grows large, stop the bridge, move it to an archive name, and start the
bridge again to begin a fresh log.

Print per-user messages, answers, errors, busy rejections, cap hits, stops,
average answer time, last active time, and totals:

```bash
python3 mobile/mobile_server.py --stats
```

## Share a test link with a Cloudflare quick tunnel

A Cloudflare quick tunnel is the easiest temporary test link. It is free,
needs no port forwarding and no Cloudflare account, gives HTTPS, and prints a
random `trycloudflare.com` URL that dies when `cloudflared` stops. HTTPS also
lets the page install as a full PWA.

One important limit: Cloudflare says quick tunnels do not support
Server-Sent Events. The mobile page detects a `trycloudflare.com` address and
asks the bridge for a buffered answer instead. The coordinator still streams
to the bridge on the laptop, then the finished answer appears in the browser
all at once. Very long generations may still hit tunnel time limits.
Tailscale Funnel below is the better link when live token streaming matters.

Install `cloudflared` on Ubuntu from Cloudflare's package repository:

```bash
sudo mkdir -p --mode=0755 /usr/share/keyrings
curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg >/dev/null
echo 'deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main' | sudo tee /etc/apt/sources.list.d/cloudflared.list
sudo apt-get update
sudo apt-get install -y cloudflared
cloudflared --version
```

Start the bridge in one terminal:

```bash
python3 mobile/mobile_server.py
```

Start the quick tunnel in a second terminal:

```bash
cloudflared tunnel --url http://127.0.0.1:8488
```

Copy the printed `https://...trycloudflare.com` URL and send it to the tester.
Send their named private code separately. The random URL is not the security
gate by itself; the named code, caps, rate limit, and cookie are.

Kill switch: press Ctrl+C in the `cloudflared` terminal and that link is dead.
Stopping the bridge also kills it. Revoking a name removes only that tester.

## Stable link with Tailscale Funnel

Tailscale Funnel gives a stable HTTPS `ts.net` URL and preserves streaming.
It also exposes the bridge to the whole internet, with the named invite code
as the gate. Funnel needs MagicDNS, HTTPS certificates, and the funnel node
attribute enabled for the tailnet. The first command may print an approval
link if those are not set up yet.

With the bridge running:

```bash
sudo tailscale funnel --bg 8488
sudo tailscale funnel status
```

Send the printed HTTPS URL and the person's private code separately.

Turn the public link off:

```bash
sudo tailscale funnel --https=443 off
```

Stopping the bridge also makes the Funnel URL stop answering. Revoking a name
removes only that tester.

## Proxy headers and cookies

`cloudflared` and Tailscale Funnel connect to the bridge from the coordinator
PC itself. The bridge trusts `X-Forwarded-For` and `X-Forwarded-Proto` only
when the direct peer is loopback. That gives the rate limiter the tester
address behind a tunnel and adds the `Secure` cookie flag when the tunnel
request arrived over HTTPS.

A direct home Wi-Fi or Tailscale client is not loopback, so forwarded headers
it tries to spoof are ignored.

The six digit owner PIN is refused for public tunnel clients. It works at
home and through private Tailscale only. Public links require a named
128-bit invite code, including for Paul if he wants to test through the same
public URL. Tester requests also cannot add system messages. Someone already running code on the
coordinator PC is inside the owner trust boundary either way. The bridge
never requires a tunnel for local or private Tailscale use.

## Home Wi-Fi and private Tailscale

The default bind listens on all interfaces so the owner phone can reach the
bridge on trusted home Wi-Fi or through private Tailscale.

- At home, use the printed LAN URL, such as `http://192.168.1.206:8488/`.
- Away from home, use the coordinator PC's Tailscale address or name with
  port 8488, such as `http://100.x.y.z:8488/`. Private Tailscale is not
  Funnel; only the tailnet can reach it.
- If the phone cannot connect, check that the bridge is still running and
  that the coordinator PC firewall allows port 8488 on the private network.

Never port-forward port 8488. For people outside the tailnet, use a quick
tunnel or Funnel with named invite codes.

Plain HTTP on home Wi-Fi is not encrypted, so use it only on a network you
trust. Private Tailscale, a quick tunnel, and Funnel encrypt traffic in
transit.

## Home screen app

The page includes a web app manifest, SwarmNet icons, a standalone display
mode, and a service worker for the page shell. API calls are never cached.

Full PWA installation and service workers usually require a secure context,
such as HTTPS or localhost. A quick tunnel or Funnel HTTPS link can install
as a full PWA. On plain home Wi-Fi HTTP, Android Chrome may offer a
home-screen shortcut instead. Chat, pairing, drawer, saved chats, and
streaming still work from that shortcut.

## Plain states

The page explains the common failures without stack traces:

- wrong, expired, revoked, capped, or hourly-limited code
- swarm answering someone else
- coordinator not answering, or the swarm PCs busy or off
- coordinator running but no model serving yet
- model still loading or unavailable
- a reply interrupted partway through, with the received part saved
- a chat that has grown too long to send

## Honest limits

- The coordinator PC and this bridge must both be running. A tunnel must also
  be running for a public test link.
- Testers spend the owner's GPUs. Caps and the global answer limit protect
  fairness, but a small swarm can still be slow.
- Tester chats are logged with names on the coordinator PC, with clear notice
  in the page. Do not invite people who have not agreed to a closed test.
- The phone contributes no resources and cannot keep the swarm alive.
- Saved chats are per browser. Clearing site data deletes them, and they do
  not sync with Windows Chat.
- This slice has text chat, saved chats, search, rename, delete, status,
  stop, streaming, buffered quick-tunnel answers, named invites, local
  development logging, and stats. It does not yet have Windows Chat file
  attachments or the code canvas.
- A native phone app that joins the libp2p mesh directly is a later, bigger
  project.

## Tests

The tests use a mock coordinator on ephemeral loopback ports. They never join
the live swarm, never use a public bootstrap, and never reach a real
SwarmNet machine, Cloudflare, or Tailscale.

```bash
python3 -m pytest -q mobile/tests
```
