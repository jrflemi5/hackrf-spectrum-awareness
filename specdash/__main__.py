"""python -m specdash [--sim | --replay FILE] [--record] [--preflight] [--port N]

Exit codes (run.ps1 relies on these):
  0 normal stop   1 HackRF/tool problem (explained)   2 bad arguments
  3 port in use   4 missing Python package             5 replay file problem
"""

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
    ap.add_argument("--skip-preflight", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    try:
        params = SweepParams.from_dict(cfg["sweep"])
    except (ValueError, TypeError) as e:
        print(f"[x] The 'sweep' settings in config.local.json / config.default.json are invalid: {e}")
        return 2

    if args.preflight:
        pf = run_preflight(cfg["hackrf_tools_dir"], cfg["serial"])
        print(pf.report())
        return 0 if pf.ok else 1

    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as e:
        print(f"[x] A required Python package is missing: {e.name}.\n"
              f"    How to fix: run .\\setup.ps1 again (it installs everything in requirements.txt).")
        return 4

    url_host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    busy = _port_problem(args.host, args.port)
    if busy:
        print(f"[x] Can't start the web server on port {args.port}: {busy}\n"
              f"    How to fix: start on another port with  .\\run.ps1 -Port {args.port + 1}  "
              f"or close the program using it.")
        return 3

    from .sources import HackRFSweepSource, ReplaySource, SimSource

    if args.sim or cfg["source"] == "sim" and not args.replay:
        source = SimSource(params)
    elif args.replay:
        path = Path(args.replay)
        if not path.exists():
            print(f"[x] Recording not found: {path}")
            return 5
        problem = _replay_problem(path)
        if problem:
            print(f"[x] Can't replay {path.name}: {problem}")
            return 5
        source = ReplaySource(path, speed=args.speed)
    else:
        if args.skip_preflight:   # run.ps1 already ran it and showed the result
            from .hackrf import find_tool
            tool = find_tool("hackrf_sweep", cfg["hackrf_tools_dir"])
        else:
            pf = run_preflight(cfg["hackrf_tools_dir"], cfg["serial"])
            print(pf.report())
            if not pf.ok:
                print("\nFix the problem above, or run with --sim to work without the radio.")
                return 1
            tool = pf.sweep_tool
        if not tool:
            print("[x] hackrf_sweep not found (see .\\run.ps1 -Check).")
            return 1
        sv = cfg["supervisor"]
        source = HackRFSweepSource(tool, params, serial=cfg["serial"],
                                   stall_timeout_s=sv["stall_timeout_s"], max_backoff_s=sv["max_backoff_s"])

    import uvicorn

    from .engine import Engine
    from .server import create_app

    rec_dir = Path(cfg["recordings_dir"])
    if not rec_dir.is_absolute():
        rec_dir = PROJECT_ROOT / rec_dir
    engine = Engine(source, max_bins=cfg["display"]["max_bins"], max_fps=cfg["display"]["max_fps"],
                    recordings_dir=rec_dir)

    url = f"http://{url_host}:{args.port}/"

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
        print(f"[x] Could not start the web server on {url}: {e}")
        return 3
    except KeyboardInterrupt:
        pass
    return 0


def _port_problem(host: str, port: int) -> str | None:
    """Try to bind the port first, so a clash gets a clear message instead of a uvicorn traceback."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return None
    except OSError as e:
        if getattr(e, "winerror", None) == 10013 or e.errno == 13:
            return "Windows refused access to it (it may be reserved by Hyper-V/WSL; try a port like 8765)."
        return "it's already in use (is the dashboard already running in another window?)."
    finally:
        s.close()


def _replay_problem(path: Path) -> str | None:
    import gzip
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for _ in range(5):
                line = f.readline()
                if not line:
                    return "the file is empty."
                if line.startswith("#"):
                    continue
                if line.count(",") >= 6:
                    return None
                return "it doesn't look like a hackrf_sweep recording (expected comma-separated sweep lines)."
    except (OSError, UnicodeDecodeError, EOFError) as e:
        return f"it couldn't be read ({e}). If it's .gz, the download may be incomplete."
    return None


if __name__ == "__main__":
    sys.exit(main())
