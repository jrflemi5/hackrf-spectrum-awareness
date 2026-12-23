"""What's playing on every FM station: visit them in turn and read their RDS, no audio.

    known stations (from the sweep) -> a few 1.6 MHz stops that cover them all
    at each stop: 2 Msps IQ -> filter bank, 10 channels 200 kHz apart
                  -> up to 8 stations at once: FM demodulation -> RDS
    move on once every station there has said what it's playing (or had its chance)

Up to eight neighbors are read per stop, so a lap takes a few minutes. A single capture
of all 20 MHz would be live, but it needs 40 MB/s without a gap: RDS loses its place at
every lost buffer, and that didn't survive contact with a real HackRF on Windows.
"""

from __future__ import annotations

import csv
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .dsp import BLOCK, FS, lowpass
from .rds import CARRIER, BlockSync, RdsDecoder, RdsDemod, call_sign

CHANNELS = 10              # channels in the filter bank, 200 kHz apart
HOP = 8                    # input samples per output sample: 2 MHz / 8 = 250 kHz
SEGMENTS = 14              # filter length, in channels' worth of samples
MPX_RATE = 250_000
USABLE = (-0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7)      # MHz from center; the outermost two are in the HackRF's filter slope


def channel_offset(k: int) -> float:
    return round(0.1 + 0.2 * (k if k < CHANNELS // 2 else k - CHANNELS), 1)


def plan_stops(stations) -> list[tuple[float, list[float]]]:
    """Fewest tunings that cover these stations: (center MHz, stations read there)."""
    left = sorted({round(m, 1) for m in stations if 88.0 <= m <= 108.0})
    stops = []
    while left:
        center = round(left[0] + 0.7, 1)
        here = [m for m in left if m <= center + 0.75]
        stops.append((center, here))
        left = left[len(here):]
    return stops


ALL_FM = [round(88.1 + 0.2 * i, 1) for i in range(100)]


class SongLog:
    """Appends each newly heard song to a CSV that opens in Excel."""

    REPEAT_S = 900         # the same station and song within this long is one play

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.count = 0
        self.error = ""
        self._recent: dict = {}
        self._lock = threading.Lock()

    def add(self, t: float, mhz: float, rds: RdsDecoder, title: str, artist: str) -> None:
        key = (rds.pi, title.lower(), artist.lower())      # by station ID, so a relay isn't a second play
        with self._lock:
            if t - self._recent.get(key, -1e12) < self.REPEAT_S:
                return
            self._recent[key] = t
            try:
                new = not self.path.exists()
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["time", "mhz", "station", "title", "artist"])
                    w.writerow([datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S"), f"{mhz:.1f}",
                                (call_sign(rds.pi) if rds.pi is not None else "") or "", _plain(title), _plain(artist)])
                self.count += 1
                self.error = ""
            except OSError as e:           # e.g. the file is open in Excel
                self._recent.pop(key, None)
                self.error = f"Couldn't write the song log ({e.strerror or e}). Is it open in Excel?"


def _plain(text: str) -> str:
    """This text came over the air; don't let a spreadsheet run it as a formula."""
    return "'" + text if text[:1] in "=+-@" else text


class _Station:
    def __init__(self) -> None:
        self.rds = RdsDecoder()
        self.logged = 0
        self.checked = None            # when it was last being read
        self.good = 0.0
        self.new_visit()

    def new_visit(self) -> None:
        self.demod, self.sync = RdsDemod(MPX_RATE), BlockSync()
        self.rds.new_visit()

    def finished(self, t: float) -> bool:
        """Nothing more to learn from this station right now (t = seconds at this stop)."""
        r = self.rds
        if r.tags_read or t >= BandReceiver.MAX_S:
            return True
        if not self.sync.synced:
            return t >= 8                            # no data, or too weak to read
        return t >= 14 and r.text_read and not r.sends_tags


class BandReceiver:
    """One stop at a time: 8-bit IQ in, what each station says it is playing out."""

    mode = "board"
    AUDIO_RATE = CHANNELS = None        # nothing to hear
    NEEDS_LISTENER = False     # keeps running with the page closed, so it can log overnight
    MIN_S, MAX_S = 3.0, 25.0   # time spent at a stop

    def __init__(self, stations=None, log: SongLog | None = None) -> None:
        self.log = log
        self.known = bool(stations)
        self.stops = plan_stops(stations or ALL_FM)
        self._expected = {m for _, here in self.stops for m in here}
        self.stop_i = -1
        self.laps = 0
        self.lap_s = None
        self._lap_t0 = None
        self.clip = 0.0
        self.center_hz = int(round(self.stops[0][0] * 1e6))
        self.stations: dict[float, _Station] = {}
        self._lock = threading.Lock()
        h = lowpass(110e3, FS, CHANNELS * SEGMENTS).reshape(SEGMENTS, CHANNELS)
        self._h = np.repeat(h, 2, axis=1)                                  # one per I and per Q
        # puts the channel just above center on channel 0; repeats every 20 samples
        self._shift = np.exp(-1j * np.pi * np.arange(2 * CHANNELS) / CHANNELS).astype(np.complex64)
        # each hop turns channel k by 0.8 k turns; undone in the FM demodulator
        self._turn = np.exp(-2j * np.pi * np.arange(CHANNELS) * HOP / CHANNELS).astype(np.complex64)
        # RDS front end, all stations together (same filters as RdsDemod)
        d = RdsDemod(MPX_RATE)
        self._lp, self._mf, self._m = d._lp, d._mf, d.m
        self._osc = np.exp(-2j * np.pi * CARRIER / MPX_RATE * np.arange(250)).astype(np.complex64)   # 57 whole turns

    # ------------------------------------------------------------- the round trip

    def next_stop(self) -> int:
        """Move to the next stop; returns the frequency to tune to, in Hz."""
        now = time.time()
        self.stop_i += 1
        if self.stop_i >= len(self.stops):
            self.stop_i = 0
            self.laps += 1
            self.lap_s = round(now - self._lap_t0)
        if self.stop_i == 0:
            self._lap_t0 = now
        center, wanted = self.stops[self.stop_i]
        self.center_hz = int(round(center * 1e6))
        self._mhz = [round(center + channel_offset(k), 1) for k in range(CHANNELS)]
        self._usable = np.array([channel_offset(k) in USABLE for k in range(CHANNELS)])
        self._wanted = np.array([m in wanted for m in self._mhz])
        self._tail = np.zeros(2 * (CHANNELS * SEGMENTS - HOP), np.int8)
        self._last = np.ones(CHANNELS, np.complex64)
        self._lp_tail = np.zeros((CHANNELS, self._lp.size - 1), np.complex64)
        self._mf_tail = np.zeros((CHANNELS, self._mf.size - 1), np.complex64)
        self.noise = np.full(CHANNELS, 0.6)        # envelope wobble per channel: 0 = clean FM, 0.52 = static
        self._sel = np.zeros(0, int)
        self._blocks = 0
        return self.center_hz

    def stop_done(self) -> bool:
        t = self._blocks * BLOCK / FS
        if t < self.MIN_S:
            return False
        return all(self.stations[self._mhz[k]].finished(t) for k in self._sel)

    def select(self, mhz) -> None:
        raise ValueError("the board covers every station")

    # ------------------------------------------------------------- signal path

    def _channelize(self, raw: np.ndarray) -> np.ndarray:
        x = raw.astype(np.float32).view(np.complex64)
        frames = (x.size - CHANNELS * SEGMENTS) // HOP + 1
        x = np.concatenate([x, np.zeros(-x.size % (2 * CHANNELS), np.complex64)]).reshape(-1, 2 * CHANNELS) * self._shift
        v = np.lib.stride_tricks.as_strided(x.reshape(-1).view(np.float32), (frames, SEGMENTS, 2 * CHANNELS),
                                            (HOP * 8, CHANNELS * 8, 4), writeable=False)
        acc = v[:, 0] * self._h[0]
        for s in range(1, SEGMENTS):
            acc += v[:, s] * self._h[s]
        return np.fft.fft(acc.view(np.complex64), axis=1)

    def process(self, raw: np.ndarray) -> None:
        self.clip = 0.8 * self.clip + 0.2 * float(np.mean((raw >= 127) | (raw <= -127)))
        raw = np.concatenate([self._tail, raw])
        self._tail = raw[raw.size - self._tail.size:].copy()
        y = self._channelize(raw)
        env = np.abs(y)
        self._blocks += 1
        if self._blocks > 1:               # the first block starts with the filter filling up
            wobble = env.std(axis=0) / (env.mean(axis=0) + 1e-9)
            self.noise += (0.5 if self._blocks < 6 else 0.1) * (wobble - self.noise)
        sel = self._sel
        if sel.size:
            z = np.concatenate([self._last[None, sel], y[:, sel]])
            self._decode(sel, np.angle(z[1:] * np.conj(z[:-1]) * self._turn[sel]).T.astype(np.float32))
        self._last = y[-1].copy()
        if self._blocks == 4:
            # what the sweep found, plus anything clearly there that it missed
            self._sel = np.flatnonzero(self._usable & (self._wanted | (self.noise < 0.25)))
            with self._lock:
                for k in self._sel:
                    self.stations.setdefault(self._mhz[k], _Station()).new_visit()

    def _decode(self, sel: np.ndarray, mpx: np.ndarray) -> None:
        window = np.lib.stride_tricks.sliding_window_view
        x = mpx * np.tile(self._osc, mpx.shape[1] // 250)
        x = np.concatenate([self._lp_tail[sel], x], axis=1)
        self._lp_tail[sel] = x[:, x.shape[1] - self._lp_tail.shape[1]:]
        x = window(x, self._lp.size, axis=1)[:, ::self._m] @ self._lp
        x = np.concatenate([self._mf_tail[sel], x], axis=1)
        self._mf_tail[sel] = x[:, x.shape[1] - self._mf_tail.shape[1]:]
        x = window(x, self._mf.size, axis=1) @ self._mf
        now = time.time()
        for k, y in zip(sel.tolist(), x):
            mhz = self._mhz[k]
            st = self.stations[mhz]
            for bit in st.demod.bits(y):
                g = st.sync.push(bit)
                if g is not None:
                    st.rds.group(g, now)
            st.checked, st.good = now, st.sync.quality()
            if st.rds.song_count > st.logged:
                st.logged = st.rds.song_count
                if self.log:
                    s = st.rds.songs[-1]
                    self.log.add(s["t"], mhz, st.rds, s["title"], s["artist"])

    # ----------------------------------------------------------------- status

    def status(self) -> dict:
        now = time.time()
        center, wanted = self.stops[max(0, self.stop_i)]
        here = {self._mhz[k] for k in self._sel} if self.stop_i >= 0 else set()
        with self._lock:
            items = sorted(self.stations.items())
        rows = []
        for mhz, st in items:
            r = st.rds.status()
            if not r["pi"] and not (self.known and mhz in self._expected):
                continue                   # splatter from a neighbor, until it proves otherwise
            rows.append({"mhz": mhz, "now": mhz in here, "good_pct": round(100 * st.good),
                         "age_s": round(now - st.checked) if st.checked else None,
                         "pi": r["pi"], "call_sign": r["call_sign"], "name": r["name"], "genre": r["genre"],
                         "text": r["text"], "title": r["title"], "artist": r["artist"],
                         "t": r["songs"][-1]["t"] if r["title"] and r["songs"] else None})
        # a strong station spills into the channel next door and shows up twice, with the same ID
        rows = [a for a in rows if not (a["pi"] and any(
            b is not a and b["pi"] == a["pi"] and abs(b["mhz"] - a["mhz"]) < 0.5
            and (-b["good_pct"], b["mhz"]) < (-a["good_pct"], a["mhz"]) for b in rows))]
        return {"stations": rows, "clip_pct": round(100 * self.clip, 1),
                "stop": max(0, self.stop_i) + 1, "stops": len(self.stops), "center_mhz": center,
                "laps": self.laps, "lap_s": self.lap_s, "known": self.known,
                "songs_logged": self.log.count if self.log else 0, "log_error": self.log.error if self.log else ""}
