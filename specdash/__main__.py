"""python -m specdash [--sim | --replay FILE] [--record] [--preflight] [--port N]"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .config import PROJECT_ROOT, load_config
from .hackrf import SweepParams, run_preflight


def _open_when_listening(host: str, port: int, url: str, timeout: float = 15.0) -> None:
    """Open the browser once the server actually accepts connections (no fixed sleeps)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.2)


def main(argv=None) -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(prog="specdash", description="HackRF spectrum sweeping awareness dashboard")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--sim", action="store_true", help="use the built-in RF simulator (no hardware)")
    src.add_argument("--replay", metavar="FILE", help="replay a recording (.csv / .csv.gz)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier")
    ap.add_argument("--record", action="store_true", help="start recording immediately")
    ap.add_argument("--preflight", action="store_true", help="check tools and hardware, then exit")
    ap.add_argument("--host", default=cfg["server"]["host"])
    ap.add_argument("--port", type=int, default=cfg["server"]["port"])
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    params = SweepParams.from_dict(cfg["sweep"])

    if args.preflight:
        pf = run_preflight(cfg["hackrf_tools_dir"], cfg["serial"])
        print(pf.report())
        return 0 if pf.ok else 1

    from .sources import HackRFSweepSource, ReplaySource, SimSource

    if args.sim or cfg["source"] == "sim" and not args.replay:
        source = SimSource(params)
    elif args.replay:
        path = Path(args.replay)
        if not path.exists():
            print(f"[x] Recording not found: {path}")
            return 1
        source = ReplaySource(path, speed=args.speed)
    else:
        pf = run_preflight(cfg["hackrf_tools_dir"], cfg["serial"])
        print(pf.report())
        if not pf.ok:
            print("\nFix the problem above, or run with --sim to work without the radio.")
            return 1
        sv = cfg["supervisor"]
        source = HackRFSweepSource(pf.sweep_tool, params, serial=cfg["serial"],
                                   stall_timeout_s=sv["stall_timeout_s"], max_backoff_s=sv["max_backoff_s"])

    import uvicorn

    from .engine import Engine
    from .server import create_app

    rec_dir = Path(cfg["recordings_dir"])
    if not rec_dir.is_absolute():
        rec_dir = PROJECT_ROOT / rec_dir
    engine = Engine(source, max_bins=cfg["display"]["max_bins"], max_fps=cfg["display"]["max_fps"],
                    recordings_dir=rec_dir)

    url = f"http://{args.host}:{args.port}/"

    def on_ready():
        print(f"[+] Dashboard: {url}  (source: {source.name})  Ctrl+C to stop")
        if args.record:
            p = source.params
            engine.recorder.start(f"{p.f_min_mhz}-{p.f_max_mhz}MHz" if p else source.name)
        if cfg["server"]["open_browser"] and not args.no_browser:
            threading.Thread(target=_open_when_listening, args=(args.host, args.port, url), daemon=True).start()

    app = create_app(engine, on_ready=on_ready)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except OSError as e:
        print(f"[x] Could not start server on {url}: {e}  (port in use? try --port 8051)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
