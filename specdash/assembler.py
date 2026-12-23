"""Turn hackrf_sweep text lines into complete sweeps on a fixed frequency grid.

hackrf_sweep line format:
    date, time, hz_low, hz_high, hz_bin_width, num_samples, dB, dB, ...

Each line is one 5 MHz block. Within a sweep the blocks arrive interleaved
(f, f+10, f+5, f+15, then the next 20 MHz step), so ordering is not assumed.
A sweep wraps when the first block's hz_low comes around again.

The grid (start, stop, bin width) is inferred from the first full sweep, so the
same code handles live hardware, the simulator, and replays with no extra metadata.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class Sweep:
    start_hz: float
    bin_hz: float
    power_db: np.ndarray  # float32, NaN where no data arrived
    t: float              # wall-clock time the sweep completed
    duration_s: float


def parse_line(line: str):
    """Return (hz_low, hz_high, bin_hz, values) or None for junk/comment lines."""
    if not line or line[0] == "#":
        return None
    parts = line.split(",")
    if len(parts) < 7:
        return None
    try:
        hz_low = int(float(parts[2]))
        hz_high = int(float(parts[3]))
        bin_hz = float(parts[4])
        values = np.array(parts[6:], dtype=np.float32)
    except ValueError:
        return None
    if bin_hz <= 0 or values.size == 0:
        return None
    return hz_low, hz_high, bin_hz, values


class SweepAssembler:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._first_low: int | None = None
        self._pending: list = []          # lines buffered while inferring the grid
        self._grid: np.ndarray | None = None
        self._start_hz = 0.0
        self._bin_hz = 0.0
        self._n = 0
        self._sweep_t0 = time.time()

    @property
    def has_grid(self) -> bool:
        return self._grid is not None

    def feed(self, line: str) -> Sweep | None:
        rec = parse_line(line)
        if rec is None:
            return None
        hz_low, hz_high, bin_hz, values = rec

        if self._first_low is None:
            self._first_low = hz_low
            self._sweep_t0 = time.time()

        out = None
        if hz_low == self._first_low and (self._pending or self._grid is not None):
            out = self._finish_sweep()

        if self._grid is None:
            # A recording can start with leftovers from the previous sweep setting. Those
            # blocks never come around again, so restart from here if the bin width changes
            # or another block repeats before the first one does.
            if self._pending and (bin_hz != self._pending[0][2] or any(r[0] == hz_low for r in self._pending)):
                self.reset()
                self._first_low = hz_low
            self._pending.append(rec)
            return out

        if not self._place(hz_low, bin_hz, values):
            # Grid changed underneath us (retune). Start inferring again from this line.
            self.reset()
            self._first_low = hz_low
            self._pending.append(rec)
        return out

    # ------------------------------------------------------------------ internals

    def _place(self, hz_low: int, bin_hz: float, values: np.ndarray) -> bool:
        if abs(bin_hz - self._bin_hz) > 1e-6 * self._bin_hz:
            return False
        i0 = int(round((hz_low - self._start_hz) / self._bin_hz))
        i1 = i0 + values.size
        if i0 < 0 or i1 > self._n:
            return False
        self._grid[i0:i1] = values
        return True

    def _finish_sweep(self) -> Sweep | None:
        now = time.time()
        if self._grid is None:
            if not self._pending:
                return None
            lows = [r[0] for r in self._pending]
            highs = [r[1] for r in self._pending]
            self._bin_hz = self._pending[0][2]
            self._start_hz = float(min(lows))
            stop = float(max(highs))
            self._n = int(round((stop - self._start_hz) / self._bin_hz))
            self._grid = np.full(self._n, np.nan, dtype=np.float32)
            pending, self._pending = self._pending, []
            for hz_low, _hi, bw, vals in pending:
                self._place(hz_low, bw, vals)

        sweep = Sweep(
            start_hz=self._start_hz,
            bin_hz=self._bin_hz,
            power_db=self._grid.copy(),
            t=now,
            duration_s=now - self._sweep_t0,
        )
        self._grid.fill(np.nan)
        self._sweep_t0 = now
        return sweep
