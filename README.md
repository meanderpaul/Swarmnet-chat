# SwarmNet Chat

SwarmNet Chat is the light, user-facing Windows app for chatting with a SwarmNet model. It can also share a PC's spare GPU with the swarm when the owner leaves GPU sharing enabled.

## Source separation status

This repository is now the public source home for the Chat window, its installer, and its updater. The baseline imported here is **SwarmNet Chat 0.9.48**, the last shared-core Chat release. That version number followed the Desktop/Core version count, not a separate Chat-only history.

Chat releases use their own version track. **Chat 0.11.0** is compatible with Desktop/Core 0.9.49 or newer. There is one open SwarmNet swarm and no invite code: a fresh PC joins automatically, and an old `swarm.json` only contributes relay/bootstrap addresses. Included Chat 0.11 updates, each fully implemented:

1. Native PyQt6 QtWebEngine SwarmNet Chat window with its own icon and app identity. Qt WebEngine is bundled Chromium through Qt, not Microsoft Edge, not WebView2, and not a default-browser fallback. It loads only the local Chat service.
2. Hamburger overlay drawer with saved local conversations, search, rename, split with summary, context warning, connection details, rollout, training, and this-PC GPU sharing controls.
3. Plain node connection status and active node registration/heartbeat through the existing runtime.
4. Agent/model/adapter/Graphify rollout notice from real coordinator serving, update, Graphify, or Chat updater state.
5. Training progress from real coordinator job metrics, or signed public aggregate counts when only the mesh aggregate is reachable.
6. Chat-only package flavor guard and public-repo CI/package proof.

Coin, staking, voting, and voice companion are deferred, not stubbed.

Chat 0.11.0 is a one-file Windows download: run SwarmNetChat.exe, with no unzip step. It also aligns the shared runtime with current Desktop/Core: open-swarm mesh membership, low-communication pipeline-group training assignments with int8 wire and 1F1B scheduling, and per-stage adapter shards for split serving. Desktop dashboard, coordinator, and panel code remain excluded.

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
chat-client\setup-chat.cmd --no-gpu
chat-client\setup-chat.cmd --uninstall
```

Most users should use the packaged download from the Releases page instead of installing from source.

## Tests

From the repository root:

```bat
python -m pip install pytest numpy PyQt6 PyQt6-WebEngine
python -m pytest -q chat-client\tests swarmnet\tests\test_build_flavor.py
```

Mesh tests require Go:

```bat
cd swarmnet\mesh
go test ./...
```

## Privacy

The PC that answers a chat can read the message and any attached file. Do not send private material unless you trust the swarm operator and the answering PC. Chat does not accept code updates from a coordinator or another PC; app updates come from this repository's releases and are verified before restart.
