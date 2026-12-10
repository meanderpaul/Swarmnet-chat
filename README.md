# SwarmNet Chat

SwarmNet Chat is the light, user-facing Windows app for chatting with a SwarmNet model. It can also share a PC's spare GPU with the swarm when the owner leaves GPU sharing enabled.

## Source separation status

This repository is now the public source home for the Chat window, its installer, and its updater. The baseline imported here is **SwarmNet Chat 0.9.48**, the last shared-core Chat release. That version number followed the Desktop/Core version count, not a separate Chat-only history.

Future Chat releases use their own version track, starting with **Chat 0.10.0**. Desktop/Core compatibility is stated separately from the Chat version. For this baseline, Chat 0.9.48 is compatible with Desktop/Core 0.9.48.

The private Desktop repository still contains a fallback copy of the Chat source until the Chat 0.10.0 package boundary is proven. Experimental network work is not part of this baseline.

## Layout

- `chat-client/` contains the Chat window, page, Windows launcher, installer, updater, update-package builder, and Chat tests.
- `swarmnet/` contains the shared node, portal, mesh, GPU, serving, training, and update code that Chat needs at runtime.
- `swarmnet/mesh/` contains the libp2p mesh program source.

This public source tree intentionally excludes the Desktop dashboard, coordinator, Desktop-only controls, owner-only tooling, private configuration, identities, keys, model files, and Graphify data.

## Flavor guard

Chat packages carry `build-flavor.txt` containing `chat`. The Chat installer and updater reject full Desktop packages and mixed packages. A Chat package must never contain `swarmnet_core/dashboard.html` or `swarmnet_core/coordinator.py`.

## Install from source on Windows

Keep `chat-client` next to `swarmnet`, then run:

```bat
chat-client\setup-chat.cmd
```

Useful options:

```bat
chat-client\setup-chat.cmd --invite <code>
chat-client\setup-chat.cmd --no-gpu
chat-client\setup-chat.cmd --uninstall
```

Most users should use the packaged download from the Releases page instead of installing from source.

## Tests

From the repository root:

```bat
python -m pip install pytest numpy
python -m pytest -q chat-client\tests swarmnet\tests\test_build_flavor.py
```

Mesh tests require Go:

```bat
cd swarmnet\mesh
go test ./...
```

## Privacy

The PC that answers a chat can read the message and any attached file. Do not send private material unless you trust the swarm operator and the answering PC. Chat does not accept code updates from a coordinator or another PC; app updates come from this repository's releases and are verified before restart.
