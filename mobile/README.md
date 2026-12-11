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

That one command starts everything: the chat bridge and the owner panel.
The bridge uses only the Python standard library. It prints the phone URL,
the owner panel address, the six digit owner PIN, the active invite count,
and the local test log path. The owner PIN is unlimited. Press Ctrl+C to
stop it, or install it as a background service so no terminal has to stay
open at all.

### Run it in the background, no terminal open

On the Ubuntu laptop, once, from the checkout root. Stop any terminal copy
first with Ctrl+C, the installer will say so if one still holds the ports:

```bash
python3 mobile/mobile_server.py --install-service
```

That installs a systemd user service named `swarmnet-mobile`, enables it,
starts it, and prints the owner panel address. No root, nothing runs sudo.
The Python path, checkout path, ports, and config are resolved from the
actual checkout and the options you passed, never hard-coded. It restarts
itself if it fails, and the panel shows whether the bridge is running as a
service or from a terminal. The panel does not care which.

The few commands that matter:

```bash
systemctl --user status swarmnet-mobile
systemctl --user restart swarmnet-mobile
systemctl --user stop swarmnet-mobile
journalctl --user -u swarmnet-mobile -f
```

A user service starts at login. After a reboot it comes up when you log in.
If you want it up before login too, run this once yourself:

```bash
loginctl enable-linger $USER
```

Remove it cleanly, invites and logs kept:

```bash
python3 mobile/mobile_server.py --uninstall-service
```

This slice is Linux only, because the bridge runs on the Ubuntu coordinator
laptop. If systemd user services are unavailable, the installer says so in
plain words, installs nothing, and prints the direct command to use with
that system's own login autostart instead of a fragile daemon hack.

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

## The owner panel and the one public link

There is one public link option, on purpose: Tailscale Funnel, managed from
the owner panel. No second terminal and no tunnel commands to remember.

Open the panel on the coordinator PC:

```text
http://127.0.0.1:8489/
```

The panel shows the swarm state, PCs online, model state, and bridge uptime.
One button turns the public link on or off. When it is on, the panel shows
the stable HTTPS `ts.net` link tailscale actually reported, with a copy
button. It never invents or remembers a link tailscale did not report.

Make a tester profile right there: type the person's name, keep or tune the
generous defaults, and press Make profile. The private code is shown once,
with a ready-to-send invite message holding the link, their code, what
SwarmNet is, and the honest closed-test note. Copy it and paste it wherever
you normally talk to them. If the link is off when the profile is made, the
panel says so and the message appears once a real link exists. Keep that
page open until then, because the code is only shown once.

The same panel lists every tester with usage, last active, expiry, and a
revoke button, plus per-person stats and recent activity from the local log.
Conversation text never appears in the panel list views. The raw log path is
shown for deeper analysis. The CLI commands above keep working unchanged,
and the panel and CLI share the same files and locks.

### Why the panel is on its own port

Funnel traffic reaches the chat bridge from loopback, so a loopback check on
the chat port cannot tell the owner's browser from the internet. The panel
therefore lives on a second port, 8489 by default, bound to 127.0.0.1 only.
The tunnel only ever exposes the chat port, and admin routes do not exist on
the chat port at all. Tests prove both halves of that.

### Why Tailscale Funnel, and not Cloudflare

Tailscale is already installed and signed in on the laptop. Funnel is a
direct tunnel from that PC to one stable HTTPS link: no port forwarding, no
new account, live token streaming, full home-screen app install, and free.

The connected Cloudflare account was checked live: it has no domain and no
tunnel, only the swarmnet-monitor Worker. A named Cloudflare tunnel would
need a domain on that account. A Cloudflare quick tunnel needs no account,
but its random link changes every restart, so a small group would need a new
link constantly, and quick tunnels do not support Server-Sent Events, so
answers cannot stream. Cloudflare can be revisited later only if a domain
lands on that account. This bridge deliberately does not manage cloudflared.

### First time Funnel setup

Funnel needs MagicDNS, HTTPS certificates, and the funnel node attribute
switched on for the tailnet. If something is missing, the panel says what,
in plain words, and links the exact Tailscale admin console pages:

- DNS page: turn on MagicDNS and HTTPS certificates.
- Access controls: allow the funnel node attribute for this PC.
- Permission on the laptop: if tailscale refuses the panel, run this once in
  a terminal, then press the button again:

```bash
sudo tailscale set --operator=$USER
```

The panel never runs sudo itself. If another local service already owns the
public Tailscale link, the panel says so and will not replace or remove it.

Under the hood the panel runs `tailscale funnel --bg 8488` to turn the link
on, reads `tailscale status --json` and `tailscale funnel status --json` for
the truth, and removes only its own root route to turn the link off. Kill
switches, in order of size: revoke one name, turn the link off in the panel,
or stop the bridge.

A Turn link on or off result stays in the panel until it is dismissed or
the next press replaces it. Live status polls refresh what tailscale
reports now, often a plain "off" after a failed start, and they can never
paint over why the press failed. The kept result shows the plain words, the
exact fix with a copy button for any command, the Tailscale page tailscale
itself asked for, and what tailscale printed. Every attempt and its raw
tailscale output, private values scrubbed, is also appended to
`~/.swarmnet/mobile-chat-tunnel.jsonl`, so the last failure can still be
read with the panel closed, and an undismissed result comes back after a
bridge restart.

## Proxy headers and cookies

Tailscale Funnel connects to the bridge from the coordinator PC itself. The bridge trusts `X-Forwarded-For` and `X-Forwarded-Proto` only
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

Never port-forward port 8488. For people outside the tailnet, use the
panel's Funnel link with named invite codes.

Plain HTTP on home Wi-Fi is not encrypted, so use it only on a network you
trust. Private Tailscale and Funnel encrypt traffic in transit.

## Home screen app

The page includes a web app manifest, SwarmNet icons, a standalone display
mode, and a service worker for the page shell. API calls are never cached.

Full PWA installation and service workers usually require a secure context,
such as HTTPS or localhost. The Funnel HTTPS link can install as a full PWA. On plain home Wi-Fi HTTP, Android Chrome may offer a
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

- The coordinator PC and this bridge must both be running, and the Funnel
  link must be on for people outside the tailnet.
- Testers spend the owner's GPUs. Caps and the global answer limit protect
  fairness, but a small swarm can still be slow.
- Tester chats are logged with names on the coordinator PC, with clear notice
  in the page. Do not invite people who have not agreed to a closed test.
- The phone contributes no resources and cannot keep the swarm alive.
- Saved chats are per browser. Clearing site data deletes them, and they do
  not sync with Windows Chat.
- This slice has text chat, saved chats, search, rename, delete, status,
  stop, streaming, named invites, local development logging, stats, and
  the loopback-only owner panel with one-button Funnel control. It does not yet have Windows Chat file
  attachments or the code canvas.
- A native phone app that joins the libp2p mesh directly is a later, bigger
  project.

## Tests

The tests use a mock coordinator and a fake tailscale binary on PATH,
on ephemeral loopback ports. They never join
the live swarm, never use a public bootstrap, and never reach a real
SwarmNet machine, Cloudflare, or Tailscale.

```bash
python3 -m pytest -q mobile/tests
```
