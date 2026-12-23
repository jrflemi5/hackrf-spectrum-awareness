"""Line sources: live HackRF, simulator, replay.

Every source emits hackrf_sweep-format text lines, so all of them run through the
same parser, recorder and display path. The simulator and replays exercise the
exact code the hardware does.
"""

from __future__ import annotations

import collections
import gzip
import math
import re
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from . import hackrf
from .hackrf import SweepParams
from .listen import HackRFIq, HopIq, SimBandIq, SimFmIq, SimIq

LineCallback = Callable[[str], None]
RestartCallback = Callable[[], None]


class Source:
    name = "base"

    def __init__(self) -> None:
        self.state = "idle"        # idle | starting | running | backoff | error | stopped
        self.message = ""
        self.restarts = 0
        self.params: SweepParams | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.on_line: LineCallback = lambda line: None
        self.on_restart: RestartCallback = lambda: None

    def start(self, on_line: LineCallback, on_restart: RestartCallback) -> None:
        self.on_line, self.on_restart = on_line, on_restart
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"{self.name}-source", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.state = "stopped"

    def reconfigure(self, params: SweepParams) -> None:
        raise NotImplementedError(f"{self.name} source can't be retuned")

    @property
    def can_retune(self) -> bool:
        return False

    def iq_source(self, rx):
        """Raw IQ for a Listen mode receiver, or None if this source can't provide it."""
        return None

    @property
    def gain(self) -> tuple | None:
        """(LNA dB, VGA dB, amp 0/1), or None if unknown."""
        p = self.params
        return (p.lna_db, p.vga_db, int(p.amp)) if p else None

    def status(self) -> dict:
        return {
            "source": self.name,
            "state": self.state,
            "message": self.message,
            "restarts": self.restarts,
            "params": self.params.to_dict() if self.params else None,
            "can_retune": self.can_retune,
        }

    def _run(self) -> None:
        raise NotImplementedError


# ============================================================== live HackRF source

class HackRFSweepSource(Source):
    """Supervises hackrf_sweep as a child process.

    * stall watchdog: no output for stall_timeout_s -> kill and restart (USB hiccups)
    * exponential backoff on repeated failures, reset after a healthy run
    * retune = clean stop, wait for exit (radio released), restart with new args
    * stderr kept in a ring buffer and surfaced in the UI, not lost in a console
    """

    name = "hackrf"

    def __init__(self, tool: str, params: SweepParams, serial: str = "",
                 stall_timeout_s: float = 5.0, max_backoff_s: float = 10.0) -> None:
        super().__init__()
        self.tool = tool
        self.params = params
        self.serial = serial
        self.stall_timeout_s = stall_timeout_s
        self.max_backoff_s = max_backoff_s
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=30)
        self._proc: subprocess.Popen | None = None
        self._restart_requested = threading.Event()
        self._last_data = 0.0
        self._lock = threading.Lock()

    @property
    def can_retune(self) -> bool:
        return True

    def reconfigure(self, params: SweepParams) -> None:
        with self._lock:
            self.params = params
        self._restart_requested.set()
        self._terminate()

    def stop(self) -> None:
        self._stop.set()
        self._terminate()
        super().stop()

    def iq_source(self, rx):
        # hackrf_transfer ships next to hackrf_sweep
        tool = hackrf.find_tool("hackrf_transfer", str(Path(self.tool).parent))
        if not tool:
            return None
        make = lambda rx: HackRFIq(tool, self.params, self.serial, rx)
        return HopIq(rx, make) if rx.mode == "board" else make(rx)

    def status(self) -> dict:
        s = super().status()
        s["stderr_tail"] = list(self.stderr_tail)[-8:]
        s["pid"] = self._proc.pid if self._proc and self._proc.poll() is None else None
        return s

    # ---------------------------------------------------------------- internals

    def _terminate(self) -> None:
        if self._proc:
            hackrf.stop_child(self._proc)

    def _watchdog(self, proc: subprocess.Popen) -> None:
        while proc.poll() is None and not self._stop.is_set():
            time.sleep(0.5)
            if time.time() - self._last_data > self.stall_timeout_s:
                self.message = f"No data for {self.stall_timeout_s:.0f}s; restarting hackrf_sweep"
                self._terminate()
                return

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        for line in proc.stderr:
            line = line.strip()
            if line:
                self.stderr_tail.append(line)

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            with self._lock:
                params = self.params
            cmd = hackrf.build_sweep_command(self.tool, params, self.serial)
            self.state, self.message = "starting", " ".join(cmd[1:])
            self._restart_requested.clear()
            self.stderr_tail.clear()
            self.on_restart()
            started = time.time()
            got_data = False
            try:
                self._proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, bufsize=1, **hackrf.popen_kwargs())
            except OSError as e:
                self.state, self.message = "error", f"Could not start hackrf_sweep: {e}"
                if self._stop.wait(5):
                    break
                continue
            hackrf.bind_child_lifetime(self._proc)
            self._last_data = time.time()
            threading.Thread(target=self._drain_stderr, args=(self._proc,), daemon=True).start()
            threading.Thread(target=self._watchdog, args=(self._proc,), daemon=True).start()

            for line in self._proc.stdout:
                self._last_data = time.time()
                if not got_data:
                    got_data = True
                    self.state, self.message = "running", ""
                self.on_line(line)
                if self._stop.is_set():
                    break
            self._terminate()
            rc = self._proc.wait()

            if self._stop.is_set():
                break
            if self._restart_requested.is_set():
                backoff = 0.5
                time.sleep(0.3)  # let USB settle after release
                continue

            # Unplanned exit.
            self.restarts += 1
            if got_data and time.time() - started > 30:
                backoff = 0.5   # it was healthy; this is a hiccup, not a pattern
            tail = " | ".join(list(self.stderr_tail)[-3:])
            hint = ""
            low = tail.lower()
            if "busy" in low:
                hint = " (another program has the HackRF open; close SDR++/SDR#)"
            elif "not found" in low or "no hackrf" in low:
                hint = " (HackRF unplugged, or still attached to WSL: usbipd detach)"
            elif "access" in low or "libusb_error_access" in low:
                hint = " (Windows denied access: another program has it, or the WinUSB driver needs reinstalling with Zadig)"
            elif "libusb" in low or "transfer" in low or "pipe" in low:
                hint = " (USB connection dropped: try a different port/cable, avoid unpowered hubs)"
            elif "sweep" in low and ("not supported" in low or "invalid" in low or "unsupported" in low):
                hint = " (firmware too old for sweep mode: update the HackRF firmware)"
            self.state = "backoff"
            self.message = f"hackrf_sweep exited (code {rc}){hint}: {tail}"[:400]
            if self._stop.wait(backoff):
                break
            backoff = min(backoff * 2, self.max_backoff_s)


# ================================================================ simulator source

def _fft_layout(bin_hz: float) -> tuple[int, float]:
    """Mimic hackrf_sweep's FFT sizing so simulated bin widths match the real tool."""
    fft_size = max(8, int(20e6 / bin_hz))
    fft_size += (8 - fft_size % 8) % 8
    return fft_size, 20e6 / fft_size


class SimSource(Source):
    """Synthetic RF environment emitting hackrf_sweep-format lines.

    Includes FM broadcast, NOAA, cellular downlinks, intermittent ATC and ADS-B,
    ISM hoppers, Wi-Fi bursts, and a periodic GPS L1 interference event so the
    awareness features have something to catch.
    """

    name = "sim"
    SWEEP_RATE_HZ_PER_S = 8e9  # roughly hackrf_sweep speed

    def __init__(self, params: SweepParams, seed: int = 7) -> None:
        super().__init__()
        self.params = params
        self._rng = np.random.default_rng(seed)
        fm_rng = np.random.default_rng(1)
        self._fm = [(f, p) for f, p in zip(np.arange(88.1e6, 108e6, 0.4e6),
                                            fm_rng.uniform(-62, -30, 50)) if fm_rng.random() < 0.6]
        self._lock = threading.Lock()
        self._retune = threading.Event()

    @property
    def can_retune(self) -> bool:
        return True

    def reconfigure(self, params: SweepParams) -> None:
        with self._lock:
            self.params = params
        self._retune.set()

    def iq_source(self, rx):
        if rx.mode == "board":
            return HopIq(rx, lambda rx: SimBandIq(rx.center_hz))
        return SimFmIq() if rx.mode == "fm" else SimIq()

    def _spectrum(self, f: np.ndarray, t: float, bin_hz: float) -> np.ndarray:
        rng = self._rng
        floor = -82 + 4 * np.log10(np.maximum(f, 1e6) / 1e9)  # gentle slope
        lin = 10 ** (floor / 10)

        def tone(fc, p_db, bw):
            nonlocal lin
            if fc + 4 * bw < f[0] or fc - 4 * bw > f[-1]:
                return
            w = max(bw, bin_hz * 0.6)
            lin += 10 ** (p_db / 10) * np.exp(-0.5 * ((f - fc) / w) ** 2)

        def block(f0, f1, p_db):
            if f1 < f[0] or f0 > f[-1]:
                return
            nonlocal lin
            m = (f >= f0) & (f <= f1)
            lin[m] += 10 ** (p_db / 10) * rng.uniform(0.6, 1.4, m.sum())

        for fc, p in self._fm:                                      # FM broadcast
            tone(fc, p + rng.normal(0, 0.7), 60e3)
        for lo in (491e6, 515e6, 557e6, 593e6):                     # UHF TV (6 MHz)
            block(lo, lo + 5.4e6, -62)
        tone(162.55e6, -58, 6e3)                                    # NOAA weather radio
        tone(113.1e6, -66, 8e3)                                     # VOR beacon
        block(731e6, 746e6, -60)                                    # cell tower downlinks
        block(869e6, 879e6, -58)
        block(1930e6, 1950e6, -62); block(1970e6, 1990e6, -64)
        block(2110e6, 2130e6, -63)
        block(2506e6, 2606e6, -66)                                  # 5G 2.5 GHz
        block(3700e6, 3800e6, -68)                                  # 5G C-band
        block(2322e6, 2342e6, -70)                                  # SiriusXM
        tone(1090e6, -60 if rng.random() < 0.5 else -90, 1e6)       # ADS-B (bursty)
        if rng.random() < 0.3:
            tone(1030e6, -64, 1e6)                                  # secondary radar interrogations
        if rng.random() < 0.25:                                     # ATC voice
            tone(rng.choice([119.9e6, 125.5e6, 127.1e6]), -55, 6e3)
        if rng.random() < 0.15:                                     # business two-way radio
            tone(rng.choice([461.1e6, 464.5e6]), -60, 6e3)
        if rng.random() < 0.08:                                     # key fob / TPMS
            tone(315.0e6, -55, 30e3)
        if rng.random() < 0.15:                                     # 433 weather station
            tone(433.92e6, -58, 40e3)
        if rng.random() < 0.6:                                      # 915 smart-meter hopper
            tone(rng.uniform(902e6, 928e6), -50, 200e3)
        for ch in (2412e6, 2437e6, 2462e6):                         # Wi-Fi bursts
            if rng.random() < 0.35:
                block(ch - 10e6, ch + 10e6, -58)
        if rng.random() < 0.5:                                      # Bluetooth hops
            tone(rng.choice(np.arange(2402e6, 2481e6, 2e6)), -60, 500e3)
        if rng.random() < 0.3:
            block(5745e6, 5825e6, -66)                              # 5 GHz Wi-Fi
        if rng.random() < 0.2:
            tone(5625e6, -64, 1e6)                                  # airport weather radar
        tone(2283e6, -63, 400e3)                                    # something not in the guide
        # GPS L1 interference: 12 s on, every 60 s
        if (t % 60) < 12:
            block(1565e6, 1586e6, -62)

        # Real hackrf_sweep bins are single FFTs: power is exponentially distributed
        # around its mean (about +/-6 dB scatter in dB). Simulate that, not neat Gaussian noise.
        return 10 * np.log10(lin * rng.exponential(1.0, f.size))

    def _run(self) -> None:
        self.state = "running"
        while not self._stop.is_set():
            with self._lock:
                p = self.params
            if self._retune.is_set():
                self._retune.clear()
                self.on_restart()
            fft_size, bin_hz = _fft_layout(p.bin_width_hz)
            per_block = fft_size // 4
            steps = max(1, math.ceil((p.f_max_mhz - p.f_min_mhz) / 20))
            start = p.f_min_mhz * 1e6
            n = steps * 4 * per_block
            freqs = start + (np.arange(n) + 0.5) * bin_hz
            t0 = time.time()
            spec = self._spectrum(freqs, t0, bin_hz) + (p.lna_db - 32) * 0.5 + (p.vga_db - 20) * 0.5
            now = datetime.now()
            d, tm = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S.%f")
            for s in range(steps):
                f = start + s * 20e6
                for off in (0, 10e6, 5e6, 15e6):          # hackrf_sweep interleaved order
                    lo = f + off
                    i0 = int(round((lo - start) / bin_hz))
                    vals = spec[i0:i0 + per_block]
                    self.on_line(f"{d}, {tm}, {int(lo)}, {int(lo + 5e6)}, {bin_hz:.2f}, {fft_size}, "
                                 + ", ".join(f"{v:.2f}" for v in vals) + "\n")
            dwell = (steps * 20e6) / self.SWEEP_RATE_HZ_PER_S + 0.02
            elapsed = time.time() - t0
            if self._stop.wait(max(0.0, dwell - elapsed)):
                break


# ================================================================== replay source

class ReplaySource(Source):
    """Plays back a recording (.csv or .csv.gz of raw hackrf_sweep lines) in real time."""

    name = "replay"

    def __init__(self, path: Path, speed: float = 1.0, loop: bool = True) -> None:
        super().__init__()
        self.path = Path(path)
        self.speed = speed
        self.loop = loop
        self._gain = self._read_gain()

    @property
    def gain(self) -> tuple | None:
        return self._gain

    def _read_gain(self) -> tuple | None:
        """Recordings note their gain in the header line; older ones don't."""
        opener = gzip.open if self.path.suffix == ".gz" else open
        try:
            with opener(self.path, "rt", encoding="utf-8") as f:
                m = re.search(r"\bgain=(\d+)/(\d+)/([01])\b", f.readline())
            return tuple(int(x) for x in m.groups()) if m else None
        except (OSError, EOFError, UnicodeDecodeError):
            return None

    def status(self) -> dict:
        s = super().status()
        s["file"] = self.path.name
        return s

    @staticmethod
    def _ts(line: str) -> float | None:
        try:
            d, t = line.split(",", 2)[:2]
            return datetime.strptime(f"{d.strip()} {t.strip()}", "%Y-%m-%d %H:%M:%S.%f").timestamp()
        except Exception:
            return None

    def _run(self) -> None:
        opener = gzip.open if self.path.suffix == ".gz" else open
        self.state = "running"
        while not self._stop.is_set():
            first_low = None
            prev_ts = None
            self.on_restart()
            with opener(self.path, "rt", encoding="utf-8") as f:
                for line in f:
                    if self._stop.is_set():
                        return
                    if line.startswith("#"):
                        continue
                    parts = line.split(",", 3)
                    if len(parts) < 4:
                        continue
                    low = parts[2].strip()
                    if first_low is None:
                        first_low = low
                    if low == first_low:              # pace once per sweep
                        ts = self._ts(line)
                        if ts is not None and prev_ts is not None:
                            self._stop.wait(min(max(ts - prev_ts, 0.0), 5.0) / self.speed)
                        prev_ts = ts
                    self.on_line(line)
            if not self.loop:
                self.state, self.message = "stopped", "End of recording"
                return
