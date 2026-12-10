#!/usr/bin/env python3
"""SwarmNet command line.

  setup.cmd (Windows: double-click; Ubuntu: bash setup.cmd)  # installs everything
  python swarmnet.py coordinator                         # on ONE PC: dashboard at http://<ip>:8470
  python swarmnet.py node --coordinator http://IP:8470   # on EVERY PC (including the coordinator PC)
  python swarmnet.py plan --model Qwen/Qwen3-8B --budgets laptop=5.5 desktop=7.5
  python swarmnet.py merge --job-dir ~/.swarmnet/desktop/work/job-xxxx --out merged-adapter \
                           --stage-dirs <dir of each stage>
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys


def main() -> None:
    ap = argparse.ArgumentParser(prog="swarmnet")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("coordinator", help="run the cluster coordinator and dashboard")
    c.add_argument("--host", default="0.0.0.0")
    c.add_argument("--port", type=int, default=8470)
    c.add_argument("--state", help="state file (default ~/.swarmnet/coordinator.json)")
    c.add_argument("--mesh", action="store_true",
                   help="also accept PCs that join over the internet through the libp2p mesh "
                        "(needs this PC in a swarm and its node agent running; or set SWARMNET_MESH_HOST=1)")

    i = sub.add_parser("internet", help="show or change whether PCs on other networks may join (no Tailscale)")
    i.add_argument("--host", choices=["on", "off"],
                   help="this dashboard accepts PCs that join over the internet (run on the dashboard PC)")
    i.add_argument("--link", choices=["on", "off"],
                   help="this PC shares itself with a dashboard on another network (run on that PC)")

    n = sub.add_parser("node", help="run the node agent (the future miner) on this PC")
    n.add_argument("--coordinator", required=True,
                   help="e.g. http://192.168.1.20:8470, or 'mesh' to reach the dashboard only through the "
                        "libp2p mesh (a PC on another network; this PC must be in the swarm)")
    n.add_argument("--mesh-link", action="store_true",
                   help="share this PC over the internet when the dashboard's address stops answering. "
                        "Your choice at setup: this PC then appears on that dashboard and offers its GPU "
                        "to the swarm")
    n.add_argument("--name", default=socket.gethostname())
    n.add_argument("--gpu", type=int, default=0, help="GPU index")
    n.add_argument("--simulate", action="store_true", help="fake GPU + fake trainer, for testing")
    n.add_argument("--sim-vram-gb", type=float, default=8.0)

    p = sub.add_parser("plan", help="check how a model would split across given VRAM budgets")
    p.add_argument("--model", required=True)
    p.add_argument("--budgets", nargs="+", required=True, help="name=GB ...")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lora-r", type=int, default=16)

    m = sub.add_parser("merge", help="merge the per-stage LoRA adapters into one adapter for the full model")
    m.add_argument("--stage-dirs", nargs="+", required=True,
                   help="each stage's adapter folder (…/work/<job>/stage<k>/adapter)")
    m.add_argument("--out", required=True)

    sub.add_parser("service", help="(Windows) background supervisor started at logon")
    f = sub.add_parser("find", help="look for a coordinator on the local network")
    f.add_argument("--timeout", type=float, default=6)
    f.add_argument("--mesh", action="store_true", help="also ask the local mesh program whether it found the coordinator")

    mp = sub.add_parser("mesh", help="run the libp2p mesh program (run / status / send)")
    mp.add_argument("mesh_args", nargs=argparse.REMAINDER)

    po = sub.add_parser("portal", help="run the local SwarmNet model interface (access through libp2p)")
    po.add_argument("--host", default="127.0.0.1", help="bind address (localhost only)")
    po.add_argument("--port", type=int, default=8471)
    po.add_argument("--mesh-api", default="http://127.0.0.1:8472",
                    help="local swarmnet-mesh control API")
    po.add_argument("--model", default="swarmnet", help="model name requested through SwarmNet")
    po.add_argument("--max-tokens", type=int, default=4096)
    po.add_argument("--requests-per-minute", type=int, default=60)

    cl = sub.add_parser("client", help="open the local model chat through libp2p; SwarmNet has one open swarm and no invite code")
    cl.add_argument("--invite", help=argparse.SUPPRESS)  # older scripts only; never required
    cl.add_argument("--port", type=int, default=8471)
    cl.add_argument("--model", default="swarmnet")
    cl.add_argument("--no-open", action="store_true", help="do not open the browser automatically")

    sm = sub.add_parser("serve-model", help="serve a finished base model plus merged adapter on localhost")
    sm.add_argument("--model", required=True, help="base model repo or local path")
    sm.add_argument("--adapter", help="merged LoRA adapter folder")
    sm.add_argument("--served-name", default="swarmnet")
    sm.add_argument("--host", default="127.0.0.1")
    sm.add_argument("--port", type=int, default=11435)
    sm.add_argument("--no-4bit", action="store_true", help="load the base model in fp16 instead of 4-bit")
    sm.add_argument("--max-context", type=int, default=8192)
    sm.add_argument("--max-tokens", type=int, default=4096)
    sm.add_argument("--preload", action="store_true", help="download and load the model at startup")
    sm.add_argument("--system-prompt-file", help="text file with instructions sent to the model with every chat")
    sm.add_argument("--allow-wan-bind", action="store_true", help="allow a non-localhost bind (not recommended)")

    r = sub.add_parser("report", help="print a shareable problem report from the coordinator")
    r.add_argument("--coordinator", default="http://127.0.0.1:8470")

    d = sub.add_parser("doctor", help="check this PC is ready to train")
    d.add_argument("--coordinator", help="also check the coordinator is reachable")

    a = ap.parse_args()
    if a.cmd == "doctor":
        from swarmnet_core.doctor import check
        sys.exit(check(a.coordinator))
    if a.cmd == "mesh":
        import subprocess
        from pathlib import Path
        exe = Path(__file__).resolve().parent / "bin" / ("swarmnet-mesh.exe" if sys.platform == "win32" else "swarmnet-mesh")
        if not exe.exists():
            sys.exit("The mesh isn't built yet: run setup again (it builds bin/swarmnet-mesh).")
        sys.exit(subprocess.call([str(exe), *a.mesh_args]))
    if a.cmd == "report":
        import urllib.request
        with urllib.request.urlopen(a.coordinator.rstrip("/") + "/api/report", timeout=10) as resp:
            sys.stdout.write(resp.read().decode())
        return
    if a.cmd == "service":
        from swarmnet_core.service import run
        run()
        return
    if a.cmd == "find":
        from swarmnet_core.discovery import find_coordinators
        found = find_coordinators(a.timeout)
        print("\n".join(found) if found else "No coordinator found on this network.")
        if a.mesh:
            from pathlib import Path
            from swarmnet_core.meshlink import MeshLink
            home = Path(os.environ.get("SWARMNET_HOME", Path.home() / ".swarmnet"))
            print("The mesh found the coordinator over the internet." if MeshLink(home).coordinator_found()
                  else "The mesh has not found a coordinator (is the mesh running?).")
        sys.exit(0 if found else 1)
    if a.cmd == "client":
        from swarmnet_core.client import run_client
        run_client(invite=a.invite, port=a.port, model=a.model, open_browser=not a.no_open)
    elif a.cmd == "serve-model":
        from swarmnet_core.inference import InferenceConfig, serve
        serve(a.host, a.port, InferenceConfig(model=a.model, adapter=a.adapter,
              served_name=a.served_name, load_4bit=not a.no_4bit,
              max_context=a.max_context, max_tokens=a.max_tokens, preload=a.preload,
              system_prompt_file=a.system_prompt_file),
              allow_wan_bind=a.allow_wan_bind)
    elif a.cmd == "portal":
        from swarmnet_core.portal import PortalConfig, serve
        serve(a.host, a.port, PortalConfig(mesh_api=a.mesh_api, model=a.model,
              max_tokens=a.max_tokens, requests_per_minute=a.requests_per_minute))
    elif a.cmd == "coordinator":
        from swarmnet_core.coordinator import serve
        serve(a.host, a.port, a.state, mesh=a.mesh)
    elif a.cmd == "internet":
        from pathlib import Path
        from swarmnet_core import meshlink
        home = Path(os.environ.get("SWARMNET_HOME", Path.home() / ".swarmnet"))
        cur = meshlink.write_internet(home, host=None if a.host is None else a.host == "on",
                                      link=None if a.link is None else a.link == "on") \
            if (a.host or a.link) else meshlink.read_internet(home)
        print(f"Dashboard accepts PCs from other networks:  {'ON' if cur['host'] else 'off'}")
        print(f"This PC shares itself with another network: {'ON' if cur['link'] else 'off'}")
        if a.host or a.link:
            print("Running services pick this up within a minute; no restart needed.")
        else:
            print("Change with:  swarmnet.py internet --host on|off   or   --link on|off")
    elif a.cmd == "node":
        from swarmnet_core.node import Node
        try:
            Node(a.coordinator, a.name, a.gpu, a.simulate, a.sim_vram_gb, mesh_link=a.mesh_link).run()
        except Exception:
            import traceback
            traceback.print_exc()
            sys.exit(1)
    elif a.cmd == "plan":
        from swarmnet_core.planner import NodeBudget, TrainSettings, fetch_hf_config, make_plan
        budgets = []
        for b in a.budgets:
            name, gbs = b.split("=")
            budgets.append(NodeBudget(name, name, float(gbs)))
        cfg = fetch_hf_config(a.model)
        plan = make_plan(cfg, budgets, a.model, TrainSettings(seq_len=a.seq_len, lora_r=a.lora_r))
        print(plan.message)
        for s in plan.single_node:
            print(f"  {s['name']} alone: needs {s['need_gb']} GB, has {s['budget_gb']} GB -> "
                  f"{'fits' if s['fits'] else 'does not fit'}")
        for s in plan.stages:
            print(f"  stage {s.rank}: {s.name:<12} layers {s.layer_start:>3}-{s.layer_end - 1:<3} "
                  f"needs {s.need_gb:5.2f} / {s.budget_gb:.2f} GB")
        sys.exit(0 if plan.ok else 1)
    elif a.cmd == "merge":
        from swarmnet_core.trainer.merge_adapters import merge
        print(json.dumps(merge(a.stage_dirs, a.out), indent=1))


if __name__ == "__main__":
    main()
