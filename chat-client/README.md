# SwarmNet Chat (Windows)

The light, user-facing SwarmNet app. Its window holds only the chat. In the background
it shares the PC's spare GPU with SwarmNet, the same way the full build's node agent
does. There are no GPU settings or usage numbers in the window: sharing looks after
itself.

The full build in `../swarmnet` (dashboard, training controls, logs, updates) is for
the people running SwarmNet. This app is for everyone else.

## Install

1. Get the whole repo and keep `chat-client` next to `swarmnet`.
2. Double-click **`setup-chat.cmd`**.
3. Read the note about GPU sharing, then press Enter.
4. Paste the SwarmNet invite code when asked.

It installs for the current user in `%LOCALAPPDATA%\SwarmNetChat`, adds **SwarmNet
Chat** to the Start menu and desktop, and starts quietly at every logon. Windows asks
for permission once, for the firewall.

Options: `setup-chat.cmd --invite <code>`, `--no-gpu` (chat only) and `--uninstall`.
Updates arrive by themselves (see *Updates* below); running `setup-chat.cmd` again from a newer copy of the repo also works.

## What the user sees

- **A chat window** (its own window, not a browser tab) with your messages, the
  answers, **New chat** and **Send** / **Stop**. The mark next to the name gathers into
  a tight cluster when the model is reachable and drifts apart while it is still
  looking. Chats are kept in the window only and are gone when it closes.
- **File upload and a canvas.** The **+** button (or drag and drop) attaches text and code
  files (up to 100 KB each, 200 KB per message). Files are read as plain text only: never
  run, never shown as markup, binaries and programs are refused, and the model is told to
  review them as untrusted data. Code in answers has **Canvas** and **Copy** buttons; the
  canvas panel shows code as text to edit, copy, download, or **Add to chat** to send back.
  Scripts (`.bat`, `.cmd`, `.ps1`, `.js` ...) download as `.txt` so they can't be run by a
  double-click.
- **A tray icon** with *Open SwarmNet Chat*, *Pause GPU sharing* / *Resume GPU
  sharing* and *Quit*. Nothing else.

## GPU sharing

- **On by default.** Setup says so before it installs anything.
- **Same agent as the full build.** The app runs the standard node agent, which:
  - pauses for games and other GPU programs and slows down while someone uses the PC;
  - stops on battery;
  - keeps the PC awake only while it is plugged in and working on a job.
- **Finds the coordinator by itself** on the local network (the full build's beacon),
  so nobody types an address. If none is found, it looks again every minute.
  Internet-wide job routing through the mesh comes later.
- **Chat-only on some PCs.** A PC with no NVIDIA GPU, or set up with `--no-gpu`, only
  chats.
- **Never runs code from other PCs.** The app ignores the coordinator's update offers
  (`SWARMNET_NO_CODE_UPDATES`).
- **Updates.** Every few hours it reads `update.json` from the latest release of
  `meanderpaul/swarmnet-chat` (HTTPS, GitHub hosts only), downloads the newer update package named
  there, and checks its SHA-256, its size, and that it holds only source and asset files (no programs,
  no paths outside the app folder). Then the chat window shows "SwarmNet Chat x.y.z is ready" with
  **Restart now**, and the tray icon has the same item. Nothing is installed or restarted until
  that is chosen. CI builds the package and the manifest (`make_update.py`) with each release; a new
  `SwarmNetChat.exe`, mesh program or bundled Python still needs the full zip.
- **Labelled on the dashboard.** These PCs appear there with the owner
  `swarmnet-chat`.

## Privacy

- The chat page only answers on this PC (127.0.0.1) and refuses requests from websites.
- Chat travels to the model encrypted, over the mesh.
- The PC that answers can read the message and any attached file, and the window says so.

## Runs next to the full build

SwarmNet Chat keeps its own data in `%LOCALAPPDATA%\SwarmNetChat\data` and uses its own
ports, so it doesn't clash with the full build on the same PC:

| Port | Use |
|------|-----|
| 8481 | chat page, this PC only |
| 8482 | mesh control, this PC only |
| 4002 | mesh network |
| 8489 | one-copy-at-a-time check |

Logs are in `data\logs` (`app.log`, `mesh.log`, `node.log`). Each is cleared when it
passes 5 MB.
