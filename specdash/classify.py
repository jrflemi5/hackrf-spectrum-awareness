"""Signal detection, tracking and plain-language identification.

Pipeline per sweep (full resolution, before display decimation):
  1. noise floor  - robust per-region floor (low percentile, then min over neighbors
                    so wide signals like cell towers don't lift their own floor)
  2. detect       - contiguous bins above floor + threshold -> center, width, SNR
  3. track        - match detections to existing signals across sweeps; record
                    whether each signal was present this sweep (gives on/off pattern)
  4. identify     - score frequency-guide candidates on three clues:
                      where it is   (frequency allocation)
                      how wide it is (bandwidth vs. what that service uses)
                      how it behaves (always on / on and off / brief bursts)
                    and explain the verdict in plain English.

This is rule-based on purpose. Every ID comes with its reasons, the guide is an
editable JSON file, and it gives a labeled baseline that a learned classifier
(on captured IQ, Phase 4) can be compared against later.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .assembler import Sweep

GUIDE_PATH = Path(__file__).resolve().parent / "knowledge" / "us_frequency_guide.json"

BEHAVIOR_TEXT = {
    "continuous": "always on",
    "intermittent": "on and off",
    "bursty": "brief bursts",
    "slow": "pattern unclear (zoom in)",
    None: "still watching",
}
MIN_RATE_FOR_PATTERN = 3.0  # sweeps/s needed to tell bursts from steady signals
CATEGORY_ORDER = ["alert", "broadcast", "cellular", "aviation", "navigation", "wireless",
                  "twoway", "satellite", "radar", "weather", "amateur", "noise", "unknown"]


def comb_spacing(seg_db: np.ndarray) -> tuple[float, int] | None:
    """Detect a 'comb': many evenly spaced peaks across a wide hump.

    That's the fingerprint of electrical noise (switching power supplies, LED
    drivers, chargers, computer clocks): harmonics of one switching frequency.
    Real transmitters are flat-topped (OFDM: LTE, Wi-Fi, TV) or single peaks.
    Returns (spacing in bins, number of teeth) or None.
    """
    if seg_db.size < 40 or not np.isfinite(seg_db).all():
        return None
    k = 15
    trend = np.convolve(seg_db, np.ones(k) / k, mode="same")
    x = (seg_db - trend)[k:-k]
    if x.size < 20:
        return None
    pk = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] > 1.5)) + 1
    if pk.size < 8:
        return None
    gaps = np.diff(pk)
    med = float(np.median(gaps))
    if med < 3:
        return None
    regular = np.mean(np.abs(gaps - med) <= max(1.0, 0.2 * med))
    if regular < 0.7:
        return None
    return med, int(pk.size)


def find_combs(avg_db: np.ndarray, min_teeth: int = 8, sigma: float = 0.5) -> list[tuple[int, int, float, list]]:
    """Scan the whole averaged spectrum for runs of evenly spaced, modest peaks.

    Returns (i0, i1) bin ranges. Teeth must be strictly regular (no skipped teeth)
    and modest in height, so irregular strong signals such as FM stations on their
    200 kHz grid don't chain into a false comb.
    """
    k = 15
    n = avg_db.size
    if n < 3 * k:
        return []
    a = np.where(np.isfinite(avg_db), avg_db, np.nanmedian(avg_db))
    x = a - np.convolve(a, np.ones(k) / k, mode="same")
    x[:k] = 0
    x[-k:] = 0
    tooth = max(1.5, 4 * sigma)   # teeth must stand clear of the averaged noise
    pk = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:]) & (x[1:-1] > tooth) & (x[1:-1] < 25)) + 1
    out = []
    j = 0
    while j < pk.size - min_teeth:
        s0 = pk[j + 1] - pk[j]
        if s0 < 4:
            j += 1
            continue
        e = j + 1
        while e + 1 < pk.size and abs((pk[e + 1] - pk[e]) - s0) <= max(1, 0.2 * s0):
            e += 1
        if e - j + 1 >= min_teeth:
            # reach a few teeth past the last clear one: the envelope fades out gradually
            out.append((max(0, int(pk[j] - 4 * s0)), min(n, int(pk[e] + 4 * s0 + 1)), float(s0), pk[j:e + 1].tolist()))
            j = e
        else:
            j += 1
    return out


def find_combs_any_zoom(avg_db: np.ndarray, bin_hz: float, sigma: float = 0.5) -> list[tuple]:
    """find_combs, plus a second look at ~100 and ~50 kHz steps when zoomed in further than that.

    Zoomed in, each tooth is many bins wide and no longer looks like a sharp peak, so the
    same noise would come apart into dozens of separate 'signals'. The last item of each
    result says whether it came from that second look.
    """
    out = [(*c, False) for c in find_combs(avg_db, sigma=sigma)]
    filled = np.where(np.isfinite(avg_db), avg_db, np.nanmedian(avg_db))
    for step_hz in (100e3, 50e3):
        f = int(round(step_hz / bin_hz))
        n = avg_db.size // f if f else 0
        if f < 2 or n < 45:
            continue
        blocks = filled[:n * f].reshape(n, f)
        coarse = 10 * np.log10(np.mean(10 ** (blocks / 10), axis=1))
        for i0, i1, sp, teeth in find_combs(coarse, sigma=sigma / math.sqrt(f)):
            fine = [t * f + int(np.argmax(blocks[t])) for t in teeth]
            # measure the spacing from the full-resolution peaks; the coarse steps are too coarse
            out.append((i0 * f, min(avg_db.size, i1 * f), (fine[-1] - fine[0]) / (len(fine) - 1), fine, True))
    return out


# ============================================================== frequency guide

class FrequencyGuide:
    def __init__(self, path: Path = GUIDE_PATH) -> None:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.categories: dict = raw["categories"]
        self.entries: list[dict] = []
        for e in raw["entries"]:
            e = dict(e)
            e["lo_hz"], e["hi_hz"] = e["lo"] * 1e6, e["hi"] * 1e6
            e.setdefault("weight", 0.55)
            # small bonus for narrower allocations: more specific = more informative
            e["prior"] = e["weight"] + 0.05 * max(0.0, 1 - math.log10(e["hi"] - e["lo"] + 1) / 3)
            self.entries.append(e)
        self.local: list[dict] = raw.get("local", [])
        self.by_id = {e["id"]: e for e in self.entries}

    def candidates(self, f_hz: float, tol_hz: float = 0.0) -> list[dict]:
        # tol: at coarse resolution the measured center is only known to about half a bin
        return [e for e in self.entries if e["lo_hz"] - tol_hz <= f_hz <= e["hi_hz"] + tol_hz]

    def best_by_freq(self, f_hz: float, tol_hz: float = 0.0) -> dict | None:
        c = self.candidates(f_hz, tol_hz)
        return max(c, key=lambda e: e["prior"]) if c else None

    def local_match(self, f_hz: float, bin_hz: float) -> dict | None:
        for p in self.local:
            tol = p.get("tol_khz", 10) * 1e3
            if bin_hz <= 4 * tol and abs(f_hz - p["f"] * 1e6) <= max(tol, bin_hz):
                return p
        return None

    def overlay(self) -> list[dict]:
        return [{"lo": e["lo"], "hi": e["hi"], "name": e["short"], "category": e["category"]}
                for e in self.entries if e.get("overlay")]


# ============================================================== detection

def noise_floor(p: np.ndarray, bin_hz: float, local: bool = False) -> np.ndarray:
    n = p.size
    fill = np.nanmedian(p) if np.isfinite(p).any() else -100.0
    x = np.where(np.isfinite(p), p, fill)
    if n < 16:
        return np.full(n, np.percentile(x, 20), dtype=np.float32)
    blk = max(8, int(round(20e6 / bin_hz)))   # ~20 MHz regions
    blk = min(blk, max(8, n // 4))
    nb = math.ceil(n / blk)
    pad = nb * blk - n
    xb = np.concatenate([x, np.full(pad, np.nan)]).reshape(nb, blk)
    per = np.nanpercentile(xb, 20, axis=1)
    # min over ~+/-100 MHz of neighbors: wide carriers (5G blocks are up to 100 MHz)
    # can't lift their own floor and hide themselves
    w = 1 if local else max(1, int(round(100e6 / (blk * bin_hz))))
    lo = per.copy()
    for k in range(1, w + 1):
        lo[k:] = np.minimum(lo[k:], per[:-k])
        lo[:-k] = np.minimum(lo[:-k], per[k:])
    centers = (np.arange(nb) + 0.5) * blk
    centers[-1] = min(centers[-1], n - 1)
    return np.interp(np.arange(n), centers, lo).astype(np.float32)


@dataclass
class Detection:
    f: float
    bw: float
    peak_db: float
    snr_db: float
    f_lo: float
    f_hi: float
    burst: bool = False
    comb: tuple | None = None   # (tooth spacing Hz, tooth count) for electrical-noise combs


def _measure(seg: np.ndarray, floor: np.ndarray, i0: int, start_hz: float, bin_hz: float,
             thr_db: float) -> Detection:
    """Center, width and strength of one run of bins (seg must be finite)."""
    k = int(np.argmax(seg))
    lin = 10 ** ((seg - seg.max()) / 10)
    idx = np.arange(i0, i0 + seg.size) + 0.5
    center = start_hz + float((lin * idx).sum() / lin.sum()) * bin_hz
    # occupied width: span of bins within 20 dB of the peak (ignores long skirts
    # on very strong signals), never less than one bin
    level = max(seg[k] - 20.0, float(floor[k]) + thr_db)
    occ = np.flatnonzero(seg >= level)
    width = (occ[-1] - occ[0] + 1) * bin_hz if occ.size else bin_hz
    return Detection(f=center, bw=width, peak_db=float(seg[k]), snr_db=float(seg[k] - floor[k]),
                     f_lo=start_hz + i0 * bin_hz, f_hi=start_hz + (i0 + seg.size) * bin_hz)


def detect(p: np.ndarray, floor: np.ndarray, start_hz: float, bin_hz: float,
           thr_db: float = 8.0, max_n: int = 300, local_floor: np.ndarray | None = None) -> list[Detection]:
    above = np.isfinite(p) & (p > floor + thr_db)
    if not above.any():
        return []
    edges = np.diff(np.concatenate([[0], above.view(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    # merge runs separated by gaps of <= 2 bins, so one wide signal isn't split by noisy bins
    runs = []
    for i0, i1 in zip(starts, ends):
        if runs and i0 - runs[-1][1] <= 2:
            runs[-1][1] = i1
        else:
            runs.append([i0, i1])
    out = []
    for i0, i1 in runs:
        seg = np.where(np.isfinite(p[i0:i1]), p[i0:i1], floor[i0:i1])
        k = int(np.argmax(seg))
        # Narrow detections must also clear the *local* floor. The wide-window floor
        # dips where the noise floor slopes, which would otherwise create phantom blips.
        if local_floor is not None and (i1 - i0) <= 5 and seg[k] < local_floor[i0 + k] + thr_db:
            continue
        out.append(_measure(seg, floor[i0:i1], i0, start_hz, bin_hz, thr_db))
    out.sort(key=lambda d: d.snr_db, reverse=True)
    return out[:max_n]


# ============================================================== tracking

@dataclass
class Track:
    id: int
    f: float
    bw: float
    f_lo: float
    f_hi: float
    peak_db: float
    snr_db: float
    first_seen: float
    last_seen: float
    band_id: str | None = None             # set for merged (hopping/bursty) bands
    hits: int = 1
    bw_hits: list = field(default_factory=list)  # recent widths, for variant naming
    history: deque = field(default_factory=deque)  # (t, present)
    matched: bool = False
    present: bool = False
    comb: tuple | None = None

    def presence(self) -> float:
        return sum(p for _, p in self.history) / len(self.history) if self.history else 0.0

    def behavior(self, rate: float = 10.0) -> str | None:
        if not self.history:
            return None
        if rate < MIN_RATE_FOR_PATTERN:
            return "slow"
        span = self.history[-1][0] - self.first_seen
        if span < 8 or len(self.history) < 4:
            return None
        pr = self.presence()
        return "continuous" if pr >= 0.85 else "intermittent" if pr >= 0.3 else "bursty"


class SignalClassifier:
    WINDOW_S = 20.0
    EXPIRE_S = 120.0
    AVG_TAU_S = 1.0       # time-average window for steady-signal detection
    MIN_AVG_SWEEPS = 8    # ...but never fewer sweeps than this (slow full-span sweeps)
    BURST_DB = 15.0       # single-sweep jump above the floor that counts as a real burst
    EDGE_BINS = 2         # hackrf_sweep shows artifacts in the outermost bins of a range

    # Why averaging: each hackrf_sweep bin is one FFT, so per-sweep noise power is
    # exponentially distributed (about +/-6 dB scatter with a long upper tail). Steady
    # signals are found on a linear-power time average, where noise is tight; brief
    # bursts are caught separately by requiring a jump noise practically never makes
    # (15 dB = 31x the mean; exp(-31) per bin).

    def __init__(self, guide: FrequencyGuide | None = None, thr_db: float = 6.0) -> None:
        self.guide = guide or FrequencyGuide()
        self.thr_db = thr_db
        self.gain: tuple | None = None   # (lna, vga, amp) of the incoming sweeps, if known
        self.reset()

    def reset(self) -> None:
        self.tracks: dict[int, Track] = {}
        self._times: deque = deque(maxlen=20)
        self._rate = 10.0
        self._next_id = 1
        self._floor: np.ndarray | None = None
        self._avg_lin: np.ndarray | None = None
        self._fast_lin: np.ndarray | None = None
        self._fast_sigma = 5.57
        self._n_avg = 0
        self._last_t: float | None = None
        self.noise_sigma = 0.0
        self.detect_thr = self.thr_db if hasattr(self, "thr_db") else 6.0
        self._grid = None
        self._avg_db = None
        self._start_hz = 0.0
        self._comb_regions = []
        self._comb_score = None
        self.background = None      # learned receiver spurs for the current grid
        self._cal = None            # in-progress calibration
        self.spurs_hidden = 0
        self.bin_hz = 0.0
        self.span = (0.0, 0.0)
        self.t = 0.0
        self._t_start: float | None = None

    # ------------------------------------------------------------------ update

    def update(self, sweep: Sweep) -> None:
        p = sweep.power_db
        grid = (sweep.start_hz, sweep.bin_hz, p.size)
        if grid != self._grid:
            self.reset()
            self._grid = grid
            self.background = self._load_background(grid)
        self.bin_hz = sweep.bin_hz
        self.span = (sweep.start_hz, sweep.start_hz + p.size * sweep.bin_hz)
        t = self.t = sweep.t
        if self._t_start is None:
            self._t_start = t
        self._times.append(t)
        if len(self._times) >= 2 and self._times[-1] > self._times[0]:
            self._rate = (len(self._times) - 1) / (self._times[-1] - self._times[0])

        p = p.astype(np.float32, copy=True)
        e = min(self.EDGE_BINS, max(0, p.size // 20))
        if e:
            p[:e] = np.nan
            p[-e:] = np.nan

        # linear-power time average
        lin = np.where(np.isfinite(p), 10 ** (p / 10), np.nan)
        dt = (t - self._last_t) if self._last_t is not None else 1.0
        self._last_t = t
        self._n_avg += 1
        alpha = min(1 - math.exp(-max(dt, 1e-3) / self.AVG_TAU_S), 1 / self.MIN_AVG_SWEEPS)
        alpha = max(alpha, 1 / self._n_avg)  # plain running mean while warming up
        prev_avg_db = None if self._avg_lin is None else 10 * np.log10(self._avg_lin)
        if self._avg_lin is None:
            self._avg_lin = lin
        else:
            upd = np.isfinite(lin)
            prev = np.isfinite(self._avg_lin)
            self._avg_lin = np.where(upd & prev, self._avg_lin + alpha * (lin - self._avg_lin),
                                     np.where(upd, lin, self._avg_lin))
        avg_db = 10 * np.log10(self._avg_lin)

        # short average (~0.2 s, at least 3 sweeps) used only to judge on/off pattern;
        # the long average lingers for seconds after a transmission ends
        a_f = max(1 - math.exp(-max(dt, 1e-3) / 0.2), 1 / 3, 1 / self._n_avg)
        if self._fast_lin is None or self._fast_lin.shape != lin.shape:
            self._fast_lin = np.where(np.isfinite(lin), lin, np.nan)
        else:
            self._fast_lin = np.where(np.isfinite(lin), self._fast_lin + a_f * (lin - self._fast_lin), self._fast_lin)
        self._fast_sigma = 5.57 / math.sqrt(max(min(self._n_avg, (2 - a_f) / a_f), 1.0))

        self._floor = noise_floor(avg_db, sweep.bin_hz)
        fl_local = noise_floor(avg_db, sweep.bin_hz, local=True)
        # Noise spread of the averaged spectrum, from statistics rather than the data
        # (the data is full of signals): single-FFT noise is ~5.6 dB s.d. in dB, and an
        # EMA with weight alpha averages about (2 - alpha) / alpha sweeps.
        n_eff = min(self._n_avg, (2 - alpha) / alpha)
        self.noise_sigma = 5.57 / math.sqrt(max(n_eff, 1.0))
        self.detect_thr = max(self.thr_db, 6 * self.noise_sigma)

        if self._n_avg < 3:
            return  # let the average settle before declaring anything

        dets = detect(avg_db, self._floor, sweep.start_hz, sweep.bin_hz, self.detect_thr,
                      local_floor=fl_local)
        # a burst must jump well above both the floor AND this bin's own average,
        # so the noisy skirts of strong stations don't count as bursts
        ref = prev_avg_db if prev_avg_db is not None else avg_db
        jump = np.where(p > ref + self.BURST_DB, p, np.nan)
        bursts = detect(jump, self._floor, sweep.start_hz, sweep.bin_hz, max(self.BURST_DB, self.detect_thr + 6))
        dets = self._split_on_band_edges(dets, avg_db, sweep)
        dets = self._split_on_channel_grid(dets, avg_db, sweep)

        # electrical-noise combs: collapse all their teeth into one wide detection
        self._comb_regions = []
        for i0, i1, sp, teeth, smoothed in find_combs_any_zoom(avg_db, sweep.bin_hz, self.noise_sigma):  # teeth: bin indices
            # evenly spaced *stations* on the band's own channel grid are not noise
            fc = sweep.start_hz + (i0 + i1) / 2 * sweep.bin_hz
            e = self.guide.best_by_freq(fc)
            if smoothed and e and e.get("raster_khz", 0) >= 100:
                continue   # FM and TV: real stations are wide and evenly spaced too
            if e and e.get("raster_khz"):
                ratio = sp * sweep.bin_hz / (e["raster_khz"] * 1e3)
                if ratio >= 0.9 and abs(ratio - round(ratio)) <= 0.1:
                    continue
            # grow the region over the whole hump the comb sits on (its faint skirts
            # are the same noise source, not separate signals)
            # ...but only so far: never more than half the comb's own width (min 3 MHz) each side,
            # so a crowded band next door can't be swallowed
            trend = np.convolve(np.where(np.isfinite(avg_db), avg_db, self._floor), np.ones(31) / 31, mode="same")
            hump = trend - self._floor > 3.0
            reach = max(int(3e6 / sweep.bin_hz), (i1 - i0) // 2)
            lo_lim, hi_lim = max(0, i0 - reach), min(avg_db.size, i1 + reach)
            while i0 > lo_lim and hump[i0 - 1]:
                i0 -= 1
            while i1 < hi_lim and hump[i1]:
                i1 += 1
            self._comb_regions.append((i0, i1, sp, teeth))
        # Persistence: a real noise comb is there every sweep; ripple on a digital TV
        # carrier can line up by chance for a moment. Only regions present in most
        # recent sweeps count (exponential score per bin, ~10 sweeps to confirm).
        if self._comb_score is None or self._comb_score.size != avg_db.size:
            self._comb_score = np.zeros(avg_db.size, dtype=np.float32)
        hit = np.zeros(avg_db.size, dtype=np.float32)
        for i0, i1, _, _ in self._comb_regions:
            hit[i0:i1] = 1.0
        self._comb_score += 0.1 * (hit - self._comb_score)
        self._comb_regions = [r for r in self._comb_regions
                              if float(np.mean(self._comb_score[r[0]:r[1]])) > 0.6]

        # merge overlapping regions (two combs on one hump are one noise source)
        merged = []
        for a, b, sp, teeth in sorted(self._comb_regions):
            if merged and a <= merged[-1][1] + 5 * max(sp, merged[-1][2]):   # overlapping or a few teeth apart
                merged[-1][1] = max(merged[-1][1], b)
                merged[-1][3] = merged[-1][3] + teeth
            else:
                merged.append([a, b, sp, teeth])
        self._comb_regions = [(a, b) for a, b, _, _ in merged]
        if merged:
            keep, levels = [], []
            for i0, i1, sp, teeth in merged:
                f0, f1 = sweep.start_hz + i0 * sweep.bin_hz, sweep.start_hz + i1 * sweep.bin_hz
                # the comb's own strength: its typical tooth height above the floor
                # (measured at the teeth, so a strong station sitting on the hump doesn't count)
                level = float(np.nanpercentile(avg_db[teeth] - self._floor[teeth], 90))  # tallest teeth (hump top)
                peak = float(np.nanmax(avg_db[i0:i1]))
                keep.append(Detection(f=(f0 + f1) / 2, bw=f1 - f0, peak_db=peak, snr_db=level,
                                      f_lo=f0, f_hi=f1, comb=(sp * sweep.bin_hz, len(teeth))))
                levels.append(level)

            def buried(f, snr):   # inside a comb and no stronger than its teeth (+6 dB): part of the noise
                return any(c.f_lo <= f <= c.f_hi and snr <= lv + 6 for c, lv in zip(keep, levels))

            # signals tracked inside a comb before it was recognized were its pieces
            for tid in [k for k, tr in self.tracks.items() if not tr.comb and not tr.band_id
                        and buried(tr.f, tr.snr_db)]:
                del self.tracks[tid]
            dets = [d for d in dets if not buried(d.f, d.snr_db)] + keep

        for b in bursts:
            if any(c[0] <= (b.f - sweep.start_hz) / sweep.bin_hz <= c[1] for c in self._comb_regions):
                continue
            b.burst = True
            # FM and other wideband modulation swing power around next to the carrier;
            # that's the steady signal moving, not a separate burst
            near = any(abs(b.f - d.f) <= 1.5 * d.bw + 2 * sweep.bin_hz for d in dets)
            if not near:
                dets.append(b)

        self._avg_db = avg_db
        self._start_hz = sweep.start_hz
        if self._cal is not None:
            self._cal_step(t, avg_db)
        dets = self._drop_spurs(dets, sweep)

        for tr in self.tracks.values():
            tr.matched = False
            tr.present = False
        bands: dict[str, Track] = {tr.band_id: tr for tr in self.tracks.values() if tr.band_id}

        # widest first, so a wide carrier claims its space before its own hot spots do
        for d in sorted(dets, key=lambda d: d.bw, reverse=True):
            kb = self.guide.best_by_freq(d.f, self.bin_hz / 2)
            if kb and kb.get("merge"):
                tr = bands.get(kb["id"])
                if tr is None:
                    tr = self._new_track(d, t, band_id=kb["id"])
                    bands[kb["id"]] = tr
                elif not tr.matched or d.snr_db > tr.snr_db:
                    self._absorb(tr, d, t, alpha=1.0)
                tr.f_lo, tr.f_hi = min(tr.f_lo, d.f_lo), max(tr.f_hi, d.f_hi)
                tr.bw_hits.append(d.bw)
                tr.matched = True
                tr.present = True
                continue
            parent = self._container(d)
            if parent is not None:
                # a fragment inside a wider signal (e.g. a hot spot in a cell carrier)
                parent.last_seen = t
                parent.matched = True
                continue
            tr = self._match(d)
            if tr is None:
                tr = self._new_track(d, t)
                tr.comb = d.comb
                self._drop_contained(tr)
            else:
                self._absorb(tr, d, t, alpha=0.3)
            tr.matched = True
            tr.present = tr.present or d.burst

        # on/off judgment from the short average over each signal's own bins
        floor_lin = 10 ** (self._floor / 10)
        for tr in self.tracks.values():
            if tr.band_id or tr.present or t - tr.last_seen > 10.0:
                continue
            i0 = max(0, int((tr.f_lo - sweep.start_hz) / sweep.bin_hz))
            i1 = min(avg_db.size, max(i0 + 1, int(math.ceil((tr.f_hi - sweep.start_hz) / sweep.bin_hz))))
            seg = self._fast_lin[i0:i1]
            ok = np.isfinite(seg)
            if not ok.any():
                continue
            nb = int(ok.sum())
            level = 10 * math.log10(float(np.mean(seg[ok])))
            ref = 10 * math.log10(float(np.mean(floor_lin[i0:i1][ok])))
            if level >= ref + max(3.0, 3.0 * self._fast_sigma / math.sqrt(nb)):
                tr.present = True
                tr.last_seen = t

        cutoff = t - self.WINDOW_S
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            tr.history.append((t, 1 if tr.present else 0))
            while tr.history and tr.history[0][0] < cutoff:
                tr.history.popleft()
            if len(tr.bw_hits) > 200:
                del tr.bw_hits[:-200]
            if t - tr.last_seen > self.EXPIRE_S:
                del self.tracks[tid]

    # ------------------------------------------------------- background / spurs
    #
    # Every SDR has internal spurs: steady narrow peaks from its own clocks and
    # mixers. They look exactly like weak always-on transmitters. With the antenna
    # disconnected, anything that still shows up is the radio itself; we record
    # that per sweep range and ignore detections that are no stronger than it.

    bg_dir: Path | None = None
    CAL_SECONDS = 10.0
    CAL_MIN_SWEEPS = 30

    def _bg_path(self, grid) -> Path | None:
        # A spur's level follows the gain, so a calibration only applies at the gain it was
        # learned at. Gain unknown (older recordings): nothing is loaded or saved.
        if self.bg_dir is None or grid is None or self.gain is None:
            return None
        start, bin_hz, n = grid
        lna, vga, amp = self.gain
        return self.bg_dir / f"background_{int(start)}_{int(round(bin_hz))}_{n}_l{lna}_v{vga}_a{int(amp)}.npz"

    def _load_background(self, grid):
        path = self._bg_path(grid)
        if path is None or not path.exists():
            return None
        try:
            z = np.load(path)
            if int(z["n"]) != grid[2]:
                return None
            return {"level": z["level"], "mask": z["mask"], "learned": float(z["learned"]),
                    "spurs": int(z["spurs"])}
        except Exception:
            return None

    def start_calibration(self) -> None:
        self._cal = {"t0": None, "sweeps": 0}

    def clear_background(self) -> None:
        path = self._bg_path(self._grid)
        if path is not None and path.exists():
            path.unlink()
        self.background = None

    def _cal_step(self, t: float, avg_db: np.ndarray) -> None:
        c = self._cal
        if c["t0"] is None:
            c["t0"] = t
            self._avg_lin = None  # restart the average so it holds antenna-off data only
            self._n_avg = 0
            return
        c["sweeps"] += 1
        if t - c["t0"] < self.CAL_SECONDS or c["sweeps"] < self.CAL_MIN_SWEEPS:
            return
        floor = noise_floor(avg_db, self.bin_hz, local=True)
        mask = np.isfinite(avg_db) & (avg_db > floor + max(3.0, 4 * self.noise_sigma))
        mask[1:] |= mask[:-1].copy()
        mask[:-1] |= mask[1:].copy()   # one bin of slack either side
        spurs = int(np.count_nonzero(np.diff(np.concatenate([[0], mask.view(np.int8), [0]])) == 1))
        self.background = {"level": avg_db.astype(np.float32), "mask": mask, "learned": t, "spurs": spurs}
        path = self._bg_path(self._grid)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, level=self.background["level"], mask=mask, learned=t,
                                spurs=spurs, n=self._grid[2])
        self._cal = None
        self.tracks.clear()
        self._avg_lin = None
        self._n_avg = 0

    def _drop_spurs(self, dets: list[Detection], sweep: Sweep) -> list[Detection]:
        bg = self.background
        if bg is None or self._cal is not None:
            self.spurs_hidden = 0
            return [] if self._cal is not None else dets
        out, hidden = [], 0
        for d in dets:
            i0 = max(0, int((d.f_lo - sweep.start_hz) / sweep.bin_hz))
            i1 = min(bg["mask"].size, max(i0 + 1, int(math.ceil((d.f_hi - sweep.start_hz) / sweep.bin_hz))))
            m = bg["mask"][i0:i1]
            if m.any() and d.peak_db <= float(np.nanmax(bg["level"][i0:i1][m])) + 6.0:
                hidden += 1
                continue
            out.append(d)
        self.spurs_hidden = hidden
        return out

    def background_status(self) -> dict:
        if self._cal is not None:
            c = self._cal
            el = (self.t - c["t0"]) if c["t0"] is not None else 0.0
            return {"state": "learning", "progress": min(1.0, el / self.CAL_SECONDS)}
        if self.background is not None:
            return {"state": "learned", "spurs": self.background["spurs"], "hidden": self.spurs_hidden}
        return {"state": "none"}

    def spectrum_summary(self, lo_hz: float, hi_hz: float, points: int = 48) -> dict:
        """Compact, numbers-only view of part of the averaged spectrum (for agents)."""
        if self._avg_db is None or self._floor is None:
            return {"ready": False}
        n = self._avg_db.size
        i0 = max(0, int((lo_hz - self._start_hz) / self.bin_hz))
        i1 = min(n, int(math.ceil((hi_hz - self._start_hz) / self.bin_hz)))
        if i1 - i0 < 2:
            return {"ready": True, "error": "range not in the current sweep",
                    "sweep_mhz": [self._start_hz / 1e6, (self._start_hz + n * self.bin_hz) / 1e6]}
        a = self._avg_db[i0:i1]
        rel = a - self._floor[i0:i1]
        f = self._start_hz + (np.arange(i0, i1) + 0.5) * self.bin_hz
        # peaks: local maxima above the detection threshold
        r = np.where(np.isfinite(rel), rel, -99)
        pk = np.flatnonzero((r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:]) & (r[1:-1] > self.detect_thr)) + 1
        pk = pk[np.argsort(-r[pk])][:15]
        step = max(1, math.ceil((i1 - i0) / points))
        prof = []
        for k in range(0, i1 - i0, step):
            seg = r[k:k + step]
            prof.append([round(float(f[k] / 1e6), 3), round(float(seg.max()), 1)])
        combs = [[round((self._start_hz + c0 * self.bin_hz) / 1e6, 2), round((self._start_hz + c1 * self.bin_hz) / 1e6, 2)]
                 for c0, c1 in self._comb_regions if c1 > i0 and c0 < i1]
        return {
            "ready": True,
            "range_mhz": [round(lo_hz / 1e6, 3), round(hi_hz / 1e6, 3)],
            "bin_khz": round(self.bin_hz / 1e3, 2),
            "sweep_rate_per_s": round(self._rate, 1),
            "avg_floor_db": round(float(np.nanmedian(self._floor[i0:i1])), 1),
            "detect_threshold_db_above_floor": round(self.detect_thr, 1),
            "peaks": [{"mhz": round(float(f[i] / 1e6), 4), "db_above_floor": round(float(r[i]), 1),
                       "abs_db": round(float(a[i]), 1)} for i in pk],
            "profile_mhz_vs_db_above_floor": prof,
            "comb_regions_mhz": combs,
            "background": self.background_status(),
        }

    def _new_track(self, d: Detection, t: float, band_id: str | None = None) -> Track:
        tr = Track(id=self._next_id, f=d.f, bw=d.bw, f_lo=d.f_lo, f_hi=d.f_hi, peak_db=d.peak_db,
                   snr_db=d.snr_db, first_seen=t, last_seen=t, band_id=band_id, bw_hits=[d.bw])
        self.tracks[tr.id] = tr
        self._next_id += 1
        return tr

    def _absorb(self, tr: Track, d: Detection, t: float, alpha: float) -> None:
        if not tr.band_id:
            tr.f += alpha * (d.f - tr.f)
            tr.bw += alpha * (d.bw - tr.bw)
            tr.f_lo += alpha * (d.f_lo - tr.f_lo)
            tr.f_hi += alpha * (d.f_hi - tr.f_hi)
        else:
            tr.f, tr.bw = d.f, d.bw
        tr.peak_db += 0.3 * (d.peak_db - tr.peak_db)
        tr.snr_db += 0.3 * (d.snr_db - tr.snr_db)
        tr.last_seen = t
        tr.hits += 1

    def _split_on_band_edges(self, dets: list[Detection], avg_db: np.ndarray, sweep: Sweep) -> list[Detection]:
        """In wide views, neighboring busy bands run together into one block (TV + FM +
        aircraft). A block far wider than its service allows is cut at the band edges."""
        edges = sorted({x for e in self.guide.entries if e.get("overlay") for x in (e["lo_hz"], e["hi_hz"])})
        bin_hz, out = sweep.bin_hz, []
        for d in dets:
            e = self.guide.best_by_freq(d.f)
            hi = e["bw_khz"][1] * 1e3 if e and "bw_khz" in e else None
            cuts = [x for x in edges if d.f_lo + bin_hz < x < d.f_hi - bin_hz]
            if hi is None or not cuts or d.f_hi - d.f_lo <= max(3 * hi, 6 * bin_hz):
                out.append(d)
                continue
            i_lo = int(round((d.f_lo - sweep.start_hz) / bin_hz))
            i_hi = int(round((d.f_hi - sweep.start_hz) / bin_hz))
            marks = [i_lo] + [int(round((x - sweep.start_hz) / bin_hz)) for x in cuts] + [i_hi]
            for a, b in zip(marks[:-1], marks[1:]):
                if b <= a:
                    continue
                seg = np.where(np.isfinite(avg_db[a:b]), avg_db[a:b], self._floor[a:b])
                k = int(np.argmax(seg))
                # strongest right at a cut and falling away: the skirt of the band next door
                if (k == 0 and a != i_lo and avg_db[a - 1] > seg[0]) or \
                        (k == b - a - 1 and b != i_hi and avg_db[b] > seg[-1]):
                    continue
                out.append(_measure(seg, self._floor[a:b], a, sweep.start_hz, bin_hz, self.detect_thr))
        return out

    def _split_on_channel_grid(self, dets: list[Detection], avg_db: np.ndarray, sweep: Sweep) -> list[Detection]:
        """Adjacent TV stations touch, so at ~100 kHz they merge into one wide block.
        Where the band plan defines a channel grid, cut wide blocks on it and keep each
        occupied channel as its own detection."""
        out = []
        for d in dets:
            e = self.guide.best_by_freq(d.f)
            grid = e.get("channel_grid_mhz") if e else None
            if not grid or d.bw < 1.5 * grid[1] * 1e6:
                out.append(d)
                continue
            origin, width = grid[0] * 1e6, grid[1] * 1e6
            k0 = math.floor((d.f_lo - origin) / width)
            k1 = math.ceil((d.f_hi - origin) / width)
            for k in range(k0, k1):
                c_lo, c_hi = origin + k * width, origin + (k + 1) * width
                if c_hi <= e["lo_hz"] or c_lo >= e["hi_hz"]:
                    continue
                i0 = max(0, int((max(c_lo, d.f_lo) - sweep.start_hz) / sweep.bin_hz))
                i1 = min(avg_db.size, int(math.ceil((min(c_hi, d.f_hi) - sweep.start_hz) / sweep.bin_hz)))
                if i1 - i0 < 3:
                    continue
                seg = avg_db[i0:i1]
                fl = self._floor[i0:i1]
                if not np.isfinite(seg).any():
                    continue
                rel = seg - fl
                # occupied if most of the channel sits above the threshold (a real ~6 MHz carrier)
                if np.nanmean(rel > self.detect_thr) < 0.5:
                    continue
                kpk = int(np.nanargmax(seg))
                out.append(Detection(f=(c_lo + c_hi) / 2, bw=width * float(np.nanmean(rel > self.detect_thr)),
                                     peak_db=float(seg[kpk]), snr_db=float(rel[kpk]),
                                     f_lo=c_lo, f_hi=c_hi, burst=d.burst))
        return out

    def _drop_contained(self, wide: Track) -> None:
        for tid in [k for k, tr in self.tracks.items()
                    if tr is not wide and not tr.band_id and not wide.comb and wide.bw >= 3 * tr.bw
                    and wide.f_lo <= tr.f <= wide.f_hi]:
            del self.tracks[tid]

    def _container(self, d: Detection) -> Track | None:
        for tr in self.tracks.values():
            if not tr.band_id and not tr.comb and tr.bw >= 3 * d.bw and tr.f_lo <= d.f <= tr.f_hi:
                return tr
        return None

    def _match(self, d: Detection) -> Track | None:
        best, best_dist = None, None
        for tr in self.tracks.values():
            if tr.band_id or tr.matched or bool(tr.comb) != bool(d.comb):
                continue
            tol = max(tr.bw, d.bw) / 2 + 1.5 * self.bin_hz
            dist = abs(tr.f - d.f)
            if dist <= tol and (best is None or dist < best_dist):
                best, best_dist = tr, dist
        return best

    # ---------------------------------------------------------------- identify

    def _fmt_mhz(self, f: float) -> str:
        if self.bin_hz <= 50e3:
            return f"{f / 1e6:.3f} MHz"
        return f"~{f / 1e6:.1f} MHz"

    def _fill_name(self, template: str, f: float) -> str:
        mhz = f / 1e6
        if "{fm}" in template:
            ch = 87.9 + 0.2 * round((mhz - 87.9) / 0.2)
            template = template.replace("{fm}", ("near " if self.bin_hz > 200e3 else "") + f"{ch:.1f} FM")
        if "{tv}" in template:
            template = template.replace("{tv}", str(_tv_channel(mhz) or "?"))
        return template.replace("{mhz}", self._fmt_mhz(f))

    @staticmethod
    def _fmt_bw(hz: float) -> str:
        return f"{hz / 1e6:.1f} MHz" if hz >= 1e6 else f"{hz / 1e3:.0f} kHz"

    def _comb(self, tr: Track):
        if tr.comb:
            return tr.comb[0] / self.bin_hz, tr.comb[1]
        if tr.band_id or self._avg_db is None or tr.f_hi - tr.f_lo < 2e6:
            return None
        if (tr.f_hi - tr.f_lo) / self.bin_hz < 40:
            return None  # too zoomed out to see individual teeth
        i0 = max(0, int((tr.f_lo - self._start_hz) / self.bin_hz))
        i1 = min(self._avg_db.size, int(math.ceil((tr.f_hi - self._start_hz) / self.bin_hz)))
        return comb_spacing(self._avg_db[i0:i1])

    def identify(self, tr: Track) -> dict:
        comb = self._comb(tr)
        if comb is not None:
            spacing_hz = comb[0] * self.bin_hz
            return {
                "label": "Electrical noise from nearby electronics",
                "category": "noise", "confidence": "High" if comb[1] >= 15 else "Medium",
                "score": 0.85,
                "desc": "Not a radio transmitter. A row of evenly spaced peaks over a wide hump is what "
                        "switching power supplies, LED drivers, chargers and computer clocks give off. To find it, "
                        "move the antenna away from electronics, or unplug devices one at a time and watch this "
                        "signal disappear.",
                "why": [f"{comb[1]} evenly spaced peaks, one every {self._fmt_bw(spacing_hz)}: a 'comb', "
                        "the fingerprint of electronic noise (harmonics of one switching frequency).",
                        "Real transmitters don't look like this: they're single peaks or flat-topped blocks.",
                        f"It covers ~{self._fmt_bw(tr.f_hi - tr.f_lo)}, far wider than any channel in this band."],
                "alert": None,
            }
        beh = tr.behavior(self._rate)
        beh_txt = BEHAVIOR_TEXT[beh]
        if tr.band_id:
            cands = [self.guide.by_id[tr.band_id]]
        else:
            cands = self.guide.candidates(tr.f, self.bin_hz / 2)

        local = None if tr.band_id else self.guide.local_match(tr.f, self.bin_hz)

        if not cands and not local:
            return {
                "label": f"Unidentified signal at {self._fmt_mhz(tr.f)}",
                "category": "unknown", "confidence": "Low", "score": 0.2,
                "desc": "Something is transmitting here, but it isn't in a band the frequency guide knows about. "
                        "Zoom in, record it, and compare its width and timing to known signals.",
                "why": [f"Nothing in the frequency guide covers {self._fmt_mhz(tr.f)}."],
                "alert": None,
            }

        scored = []
        for e in cands:
            score, why = e["prior"], [f"It's in {e['lo']:g}–{e['hi']:g} MHz, which is set aside for this."]
            bw = tr.bw if not tr.band_id else (max(tr.bw_hits) if tr.bw_hits else tr.bw)
            if "bw_khz" in e:
                lo, hi = e["bw_khz"][0] * 1e3, e["bw_khz"][1] * 1e3
                typ = f"{self._fmt_bw(lo)}–{self._fmt_bw(hi)}"
                if 2 * self.bin_hz > hi:
                    if self.bin_hz > 50e3:
                        why.append(f"Too zoomed out to measure its width (each step is {self._fmt_bw(self.bin_hz)}); "
                                   "zoom in for a surer ID.")
                    else:
                        why.append(f"It's narrower than this view can measure ({self._fmt_bw(self.bin_hz)} steps), "
                                   "which is expected for this kind of signal.")
                    if bw > max(3 * hi, 6 * self.bin_hz):
                        why.append("At this zoom it may be several signals blended together.")
                elif 0.5 * lo <= bw <= max(1.5 * hi, 4 * self.bin_hz):  # a few bins of FFT spread is normal
                    score += 0.25
                    why.append(f"Its width (~{self._fmt_bw(bw)}) matches this kind of signal ({typ}).")
                else:
                    score -= 0.2
                    why.append(f"Its width (~{self._fmt_bw(bw)}) is unusual for this ({typ}).")
            if "behavior" in e:
                if beh == "slow":
                    why.append("This wide view sweeps too slowly to see its on/off pattern; zoom in to judge it.")
                elif beh is None:
                    why.append("Still watching its on/off pattern.")
                elif beh in e["behavior"]:
                    score += 0.2
                    why.append(f"It's {beh_txt}, which fits.")
                else:
                    score -= 0.15
                    why.append(f"It's {beh_txt}, which is unusual for this.")
            if e.get("note"):
                why.append(e["note"])
            scored.append((score, e, why))
        scored.sort(key=lambda s: s[0], reverse=True)

        fragment = False
        if local:
            base = scored[0] if scored else (0.5, {}, [])
            score = max(0.9, base[0])
            label, desc, cat = local["name"], local["desc"], local["category"]
            why = [f"It's right on {local['f']:g} MHz, a known local frequency."] + base[2][1:]
            e = base[1]
        else:
            score, e, why = scored[0]
            label = self._fill_name(e["name"], tr.f)
            desc, cat = e["desc"], e["category"]
            if tr.band_id and e.get("variants"):
                seen = []
                for v in e["variants"]:
                    n = sum(1 for b in tr.bw_hits
                            if b >= v.get("min_bw_khz", 0) * 1e3 and b <= v.get("max_bw_khz", 1e9) * 1e3)
                    if n >= 2:
                        seen.append(v["name"])
                if seen:
                    label = " + ".join(seen)

            odd = self._width_verdict(tr, e)
            fragment = bool(odd and odd.get("fragment"))
            if odd:
                label, desc, cat = odd["label"], odd["desc"], odd["category"]
                score = min(score, odd["max_score"])
                why = [why[0]] + odd["why"]
            elif e.get("alert_needs_background") and self._maybe_own_spur(tr, beh):
                return {
                    "label": f"Possible receiver spur ({e['short']} band)", "category": "unknown",
                    "confidence": "Low", "score": 0.4,
                    "desc": "Probably made inside the HackRF itself, but it could be interference. To tell, unscrew "
                            "the antenna: if this stays, it's the radio. Learn background… does that check for you "
                            "and hides the radio's own signals from then on.",
                    "why": ["This radio's own background hasn't been learned for this range and gain.",
                            "It's weak." if tr.snr_db < 10 else
                            "It was already here when the sweep started, as the radio's own steady signals are.",
                            e["note"]],
                    "alert": None,
                }

        alert = None
        if beh == "slow":   # wide view: confirm on persistence instead of pattern
            confirmed = tr.hits >= 8 and tr.presence() >= 0.5 and tr.snr_db >= 12
        else:
            confirmed = beh is not None and tr.hits >= 5  # seen repeatedly over >= 8 s
        if e.get("alert") and confirmed and (not e.get("alert_if") or e.get("alert_if") == beh):
            alert = e["alert"]

        conf = "High" if score >= 0.8 else "Medium" if score >= 0.55 else "Low"
        return {"label": label, "category": cat, "confidence": conf, "score": round(score, 2),
                "desc": desc, "why": why, "alert": alert, "fragment": fragment}

    def _width_verdict(self, tr: Track, e: dict) -> dict | None:
        """Being in a band isn't enough: a width that service can't have changes the answer."""
        if tr.band_id or "bw_khz" not in e:
            return None
        lo, hi = e["bw_khz"][0] * 1e3, e["bw_khz"][1] * 1e3
        typ = f"{self._fmt_bw(lo)}–{self._fmt_bw(hi)}"
        if tr.bw > max(3 * hi, 6 * self.bin_hz):
            blurred = 2 * self.bin_hz > hi
            return {
                "label": f"Broad activity in the {e['short']} band" if e.get("short") else
                         f"Broad activity ({e['name']})",
                "category": e["category"] if blurred else "unknown", "max_score": 0.6,
                "desc": "Energy across a stretch far wider than any single signal of this kind. It's either several "
                        "signals blended together or electrical noise. Zoom in to tell them apart.",
                "why": [f"It's ~{self._fmt_bw(tr.bw)} wide; one signal here would be {typ}."],
            }
        nar = e.get("narrow")
        if nar and 2 * self.bin_hz <= nar["below_khz"] * 1e3 and tr.bw < nar["below_khz"] * 1e3:
            why = [f"It's only ~{self._fmt_bw(tr.bw)} wide; a normal signal of this kind is {typ}."]
            if self.background is None and abs(tr.f - 20e6 * round(tr.f / 20e6)) <= self.bin_hz:
                why.append("It sits exactly on a multiple of 20 MHz, where the HackRF's own clock often leaks in.")
            return {"label": self._fill_name(nar["name"], tr.f), "category": nar["category"], "max_score": 0.4,
                    "desc": nar["desc"], "why": why, "fragment": True}
        return None

    def _maybe_own_spur(self, tr: Track, beh: str | None) -> bool:
        """Could this be the radio itself? Only a learned background can rule that out.
        A strong signal that shows up later, or comes and goes, isn't spur-like."""
        if self.background is not None:
            return False
        settle = max(10.0, 15 / max(self._rate, 1e-3))
        from_start = tr.first_seen - (self._t_start or 0.0) <= settle
        return tr.snr_db < 10 or (from_start and beh not in ("intermittent", "bursty"))

    # ---------------------------------------------------------------- snapshot

    def snapshot(self, max_items: int = 80) -> dict:
        t = self.t
        recent = 3.0 + (2.0 / max(1e-3, self._sweep_rate_hint()))
        items = []
        for tr in self.tracks.values():
            if tr.hits < 2 and tr.snr_db < 15:
                continue  # single faint blip: probably noise
            if not tr.band_id and any(o is not tr and not o.band_id and not o.comb and o.bw >= 3 * tr.bw
                                      and o.f_lo <= tr.f <= o.f_hi for o in self.tracks.values()):
                continue  # part of a wider signal already listed
            ident = self.identify(tr)
            active = (t - tr.last_seen) <= recent
            snr = tr.snr_db
            items.append({
                "id": tr.id,
                "f": tr.f, "bw": tr.bw, "f_lo": tr.f_lo, "f_hi": tr.f_hi,
                "peak_db": round(tr.peak_db, 1), "snr_db": round(snr, 1),
                "strength": "strong" if snr >= 25 else "moderate" if snr >= 12 else "weak",
                "behavior": tr.behavior(self._rate), "behavior_text": BEHAVIOR_TEXT[tr.behavior(self._rate)],
                "presence": round(tr.presence(), 2),
                "active": active, "last_seen_s": round(t - tr.last_seen, 1),
                "band": bool(tr.band_id),
                **ident,
                "alert": ident["alert"] if active else None,
            })

        def sort_key(it):
            cat = "alert" if it["alert"] else it["category"]
            return (not it["active"], CATEGORY_ORDER.index(cat) if cat in CATEGORY_ORDER else 99, -it["snr_db"])

        # one entry per real signal: drop weaker duplicates with the same ID that overlap
        items.sort(key=lambda it: -it["snr_db"])
        kept = []
        for it in items:
            if any(k["label"] == it["label"] and k["active"] == it["active"]
                   and it["f_lo"] <= k["f_hi"] and k["f_lo"] <= it["f_hi"] for k in kept):
                continue
            # a slice of a station that's already listed
            if it.get("fragment") and any(k["f_lo"] <= it["f"] <= k["f_hi"] and k["bw"] >= 2 * it["bw"]
                                          and k["active"] for k in kept):
                continue
            kept.append(it)
        items = sorted(kept, key=sort_key)[:max_items]

        counts: dict[str, int] = {}
        for it in items:
            if it["active"]:
                counts[it["category"]] = counts.get(it["category"], 0) + 1
        summary = [{"category": c, "label": self.guide.categories[c]["label"], "count": n}
                   for c, n in sorted(counts.items(), key=lambda kv: -kv[1])]

        note = None
        if self.bin_hz > 200e3:
            note = (f"Wide view: each step covers {self._fmt_bw(self.bin_hz)}, so narrow signals blur together. "
                    "Click a signal and choose Zoom in for a surer ID.")
        return {
            "type": "signals",
            "items": items,
            "summary": summary,
            "alerts": [{"id": it["id"], "label": it["label"], "f": it["f"], "text": it["alert"]}
                       for it in items if it["alert"]],
            "note": note,
            "background": self.background_status(),
        }

    def _sweep_rate_hint(self) -> float:
        return self._rate

    def set_sweep_rate(self, rate: float) -> None:
        pass  # measured internally from sweep timestamps


def _tv_channel(mhz: float) -> int | None:
    if 54 <= mhz < 72:
        return 2 + int((mhz - 54) // 6)
    if 76 <= mhz < 88:
        return 5 + int((mhz - 76) // 6)
    if 174 <= mhz < 216:
        return 7 + int((mhz - 174) // 6)
    if 470 <= mhz < 608:
        return 14 + int((mhz - 470) // 6)
    return None
