"""Engine: sits between a source thread and the asyncio web server.

Source thread:  line -> recorder tee -> assembler -> sweep -> display frame
Web side:       clients wait on a 'new frame' signal and always get the latest frame.
                A slow browser drops frames instead of backing up the pipeline.

Between published frames, sweeps are peak-held (np.fmax) so a burst that lands
in a dropped frame still shows up on screen.
"""

from __future__ import annotations

import asyncio
import gzip
import re
import struct
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from .assembler import Sweep, SweepAssembler
from .classify import SignalClassifier
from .band import BandReceiver, SongLog
from .fm import FmReceiver
from .listen import Listener, NoaaReceiver
from .sources import Source


def pool_max(x: np.ndarray, max_bins: int) -> tuple[np.ndarray, int]:
    """Peak-preserving decimation. NaN-aware (fmax ignores NaN unless all are NaN)."""
    if x.size <= max_bins:
        return x, 1
    factor = int(np.ceil(x.size / max_bins))
    pad = (-x.size) % factor
    if pad:
        x = np.concatenate([x, np.full(pad, np.nan, dtype=x.dtype)])
    return np.fmax.reduce(x.reshape(-1, factor), axis=1), factor


class Recorder:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._f = None
        self.path: Path | None = None
        self.bytes = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._f is not None

    def start(self, label: str, gain: tuple | None = None) -> Path:
        with self._lock:
            if self._f:
                return self.path
            self.directory.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.path = self.directory / f"sweep_{stamp}_{label}.csv.gz"
            self._f = gzip.open(self.path, "wt", encoding="utf-8", compresslevel=5)
            self._f.write(f"# specdash recording v1 {label} started {datetime.now().isoformat()}"
                          + (f" gain={gain[0]}/{gain[1]}/{gain[2]}" if gain else "") + "\n")
            self.bytes = 0
            return self.path

    def write(self, line: str) -> None:
        if self._f is None:
            return
        with self._lock:
            if self._f:
                self._f.write(line)
                self.bytes += len(line)

    def stop(self) -> None:
        with self._lock:
            if self._f:
                self._f.close()
                self._f = None


class Engine:
    def __init__(self, source: Source, max_bins: int = 4096, max_fps: float = 20,
                 recordings_dir: Path = Path("recordings")) -> None:
        self.source = source
        self.max_bins = max_bins
        self.min_frame_interval = 1.0 / max_fps
        self.assembler = SweepAssembler()
        self.recorder = Recorder(recordings_dir)
        self.classifier = SignalClassifier()
        self.classifier.bg_dir = recordings_dir.parent / "calibration"
        self.signals: dict | None = None
        self._last_snapshot = 0.0

        self.sweep_count = 0
        self.errors = 0
        self._sweep_times: deque[float] = deque(maxlen=20)
        self.last_sweep_duration = 0.0
        self.raw_bins = 0
        self.raw_bin_hz = 0.0

        # latest published frame
        self.meta: dict | None = None
        self.meta_version = 0
        self.frame: bytes | None = None
        self.frame_version = 0

        self._pending: np.ndarray | None = None
        self._pending_meta: dict | None = None
        self._last_publish = 0.0

        self.listener: Listener | None = None
        self.listen_error = ""
        self.song_log = SongLog(recordings_dir.parent / "logs" / (
            "fm_songs.csv" if source.name == "hackrf" else "fm_songs_simulated.csv"))
        self._mode_lock = threading.RLock()   # one sweep <-> listen switch at a time
        self._can_listen = source.iq_source(NoaaReceiver()) is not None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._waiters: set[asyncio.Event] = set()

    # ---------------------------------------------------------------- lifecycle

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self.source.start(self._on_line, self._on_restart)

    def stop(self) -> None:
        with self._mode_lock:
            if self.listener:
                self.listener.stop()
                self.listener = None
            self.source.stop()
            self.recorder.stop()

    # -------------------------------------------------------------- listen mode
    # The HackRF does one job at a time, so listening pauses the sweep and resumes it after.

    def fm_stations(self) -> list[float]:
        """FM frequencies the current sweep has identified."""
        out = set()
        for it in (self.signals or {}).get("items", []):
            m = re.match(r"(?:FM radio station|Possible weak station near) (\d+\.\d) FM$", it["label"])
            if m and (it["confidence"] != "Low" or it["snr_db"] >= 12):
                out.add(float(m.group(1)))
        return sorted(out)

    def start_listening(self, mode: str = "noaa", mhz: float | None = None) -> None:
        """mhz: the FM station, or a NOAA channel (None = whichever is strongest)."""
        with self._mode_lock:
            now = self.listener.rx if self.listener else None
            if mode == "noaa":
                if now and now.mode == "noaa":
                    now.select(mhz)
                    return
                rx = NoaaReceiver()
                rx.select(mhz)
            elif mode == "fm":
                if mhz is None:
                    raise ValueError("Which FM station? Give its frequency in MHz.")
                rx = FmReceiver(mhz)
                if now and now.mode == "fm" and now.mhz == rx.mhz:
                    return
            elif mode == "board":
                if now and now.mode == "board":
                    return
                rx = BandReceiver(self.fm_stations(), self.song_log)
            else:
                raise ValueError("mode must be 'noaa', 'fm' or 'board'")
            iq = self.source.iq_source(rx)
            if iq is None:
                raise RuntimeError("Listening needs the HackRF (with hackrf_transfer installed) or the simulator.")
            self.listen_error = ""
            if self.listener:       # changing station: straight from one capture to the next
                self.listener.stop()
                self.listener = None
            else:
                self.source.stop()
            time.sleep(0.3)  # let USB settle after release
            self.listener = Listener(iq, self._loop, self._listener_ended, rx)
            self.listener.start()

    def stop_listening(self, error: str = "") -> None:
        with self._mode_lock:
            if not self.listener:
                return
            self.listener.stop()
            self.listener = None
            self.listen_error = error
            time.sleep(0.3)
            self.source.start(self._on_line, self._on_restart)

    def _listener_ended(self, listener: Listener, error: str) -> None:
        with self._mode_lock:
            if self.listener is listener:
                self.stop_listening(error)

    # ------------------------------------------------------------ source thread

    def start_recording(self) -> Path:
        p = self.source.params
        label = f"{p.f_min_mhz}-{p.f_max_mhz}MHz" if p else self.source.name
        return self.recorder.start(label, self.source.gain)

    def _on_restart(self) -> None:
        self.assembler.reset()
        self.classifier.gain = self.source.gain   # spur levels are only valid at the gain they were learned at
        self.classifier.reset()
        self.signals = None
        self._pending = None

    def _on_line(self, line: str) -> None:
        try:
            self.recorder.write(line)
            sweep = self.assembler.feed(line)
            if sweep is not None:
                self._on_sweep(sweep)
        except Exception:  # one bad line must never kill the source thread
            self.errors += 1
            if self.errors <= 5:
                traceback.print_exc()

    def _on_sweep(self, sweep: Sweep) -> None:
        self.sweep_count += 1
        self._sweep_times.append(sweep.t)
        self.last_sweep_duration = sweep.duration_s
        self.raw_bins, self.raw_bin_hz = sweep.power_db.size, sweep.bin_hz

        # identification runs on full-resolution data, before display decimation
        self.classifier.update(sweep)
        if sweep.t - self._last_snapshot >= 1.0:
            self.classifier.set_sweep_rate(self.sweep_rate())
            self.signals = self.classifier.snapshot()
            self._last_snapshot = sweep.t

        pooled, factor = pool_max(sweep.power_db, self.max_bins)
        meta = {
            "type": "meta",
            "start_hz": sweep.start_hz,
            "bin_hz": sweep.bin_hz * factor,
            "n": int(pooled.size),
            "raw_bins": int(sweep.power_db.size),
            "raw_bin_hz": sweep.bin_hz,
        }
        if self._pending is None or self._pending_meta != meta:
            self._pending, self._pending_meta = pooled, meta
        else:
            np.fmax(self._pending, pooled, out=self._pending)

        now = time.time()
        if now - self._last_publish >= self.min_frame_interval:
            self._publish(self._pending, self._pending_meta)
            self._pending = None
            self._last_publish = now

    def _publish(self, data: np.ndarray, meta: dict) -> None:
        frame = struct.pack("<I", self.sweep_count & 0xFFFFFFFF) + data.astype("<f4").tobytes()
        if meta != self.meta:
            self.meta = meta
            self.meta_version += 1
        self.frame = frame
        self.frame_version += 1
        if self._loop:
            self._loop.call_soon_threadsafe(self._wake)

    # ---------------------------------------------------------------- web side

    def _wake(self) -> None:
        for ev in self._waiters:
            ev.set()

    def subscribe(self) -> asyncio.Event:
        ev = asyncio.Event()
        self._waiters.add(ev)
        return ev

    def unsubscribe(self, ev: asyncio.Event) -> None:
        self._waiters.discard(ev)

    def sweep_rate(self) -> float:
        if len(self._sweep_times) < 2:
            return 0.0
        span = self._sweep_times[-1] - self._sweep_times[0]
        return (len(self._sweep_times) - 1) / span if span > 0 else 0.0

    def status(self) -> dict:
        s = self.source.status()
        stale = bool(self._sweep_times) and time.time() - self._sweep_times[-1] > 5
        s.update({
            "type": "status",
            "sweeps": self.sweep_count,
            "sweep_rate": round(self.sweep_rate(), 2),
            "sweep_time_s": round(self.last_sweep_duration, 3),
            "raw_bins": self.raw_bins,
            "raw_bin_hz": self.raw_bin_hz,
            "stale": stale,
            "recording": self.recorder.active,
            "recording_file": self.recorder.path.name if self.recorder.active and self.recorder.path else None,
            "recording_mb": round(self.recorder.bytes / 1e6, 1) if self.recorder.active else 0,
            "can_listen": self._can_listen,
            "listen": self.listener.status() if self.listener else None,
            "listen_error": self.listen_error,
            # optional add-on: only advertised when a local swarm notebook exists
            "swarm_notebook": (Path(__file__).resolve().parent.parent / "swarm" / "data" / "notebook.html").exists(),
        })
        if self.listener:
            s["state"], s["stale"] = "listening", False
        return s
