"""Configuration loading.

config.default.json is committed. config.local.json (gitignored) overrides it and is
where machine-specific values live (HackRF serial, tool paths), so personal details
never end up on GitHub. Same split as the ADS-B project's README.txt.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "source": "hackrf",
    "hackrf_tools_dir": "",
    "serial": "",
    "sweep": {
        "f_min_mhz": 1,
        "f_max_mhz": 6000,
        "bin_width_hz": 1000000,
        "lna_db": 32,
        "vga_db": 20,
        "amp": False,
    },
    "server": {"host": "127.0.0.1", "port": 8050, "open_browser": True},
    "display": {"max_bins": 4096, "max_fps": 20},
    "supervisor": {"stall_timeout_s": 5.0, "max_backoff_s": 10.0},
    "recordings_dir": "recordings",
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    for name in ("config.default.json", "config.local.json"):
        path = PROJECT_ROOT / name
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                cfg = _merge(cfg, json.load(f))
    return cfg
