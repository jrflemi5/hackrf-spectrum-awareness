"""Broadcast FM: stereo audio plus RDS, from the same 2 Msps capture Listen mode uses.

    IQ -> 250 kHz around the station -> FM demodulation -> "MPX"
        0-15 kHz   left + right
        19 kHz     pilot tone (present = stereo)
        23-53 kHz  left - right, on a suppressed 38 kHz carrier locked to the pilot
        57 kHz     RDS data (rds.py)
"""

from __future__ import annotations

import math

import numpy as np

from .dsp import BLOCK, FS, Decimator, lowpass
from .rds import BlockSync, RdsDecoder, RdsDemod

MPX_RATE = 250_000
OFFSET_HZ = 500_000        # tune this far below the station, clear of the HackRF's DC spike


class FmReceiver:
    mode = "fm"
    AUDIO_RATE = 50_000
    CHANNELS = 2
    DEVIATION_HZ = 75_000.0
    SUB = 2500                 # pilot phase is measured every 10 ms

    def __init__(self, mhz: float) -> None:
        self.mhz = round(float(mhz), 1)
        if not 87.5 <= self.mhz <= 108.0:
            raise ValueError("FM stations are between 87.5 and 108 MHz")
        self.center_hz = int(round(self.mhz * 1e6)) - OFFSET_HZ
        self.clip = 0.0
        self.noise = 1.0           # envelope wobble: ~0 = clean FM, ~0.5 = nothing but noise
        self.pilot = 0.0
        self.stereo = False
        self._n = 0
        self._d1 = Decimator(lowpass(115e3, FS, 129), 8, np.complex64)
        de = np.exp(-np.arange(120) / (75e-6 * MPX_RATE))          # US de-emphasis, 75 us
        taps = np.convolve(lowpass(16e3, MPX_RATE, 201), de / de.sum()).astype(np.float32)
        self._sum, self._diff = Decimator(taps, 5, np.float32), Decimator(taps, 5, np.float32)
        self._last = np.complex64(1)
        self._mpx_n = 0
        self._pilot_ph = 0.0
        self._dc = None
        self._blend = 0.0
        self.demod, self.sync, self.rds = RdsDemod(MPX_RATE), BlockSync(), RdsDecoder()

    def process(self, raw: np.ndarray) -> np.ndarray:
        """raw: int8 I,Q,I,Q... Returns int16 stereo, interleaved."""
        self.clip = 0.8 * self.clip + 0.2 * float(np.mean((raw >= 127) | (raw <= -127)))
        z = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)).astype(np.complex64)
        n = np.arange(self._n, self._n + z.size)
        self._n = (self._n + z.size) % FS
        ch = self._d1(z * np.exp(-2j * np.pi * OFFSET_HZ / FS * n).astype(np.complex64))
        env = np.abs(ch)
        self.noise += 0.3 * (float(env.std() / (env.mean() + 1e-9)) - self.noise)
        prev = np.concatenate([[self._last], ch[:-1]])
        self._last = ch[-1]
        mpx = (np.angle(ch * np.conj(prev)) * (MPX_RATE / (2 * math.pi) / self.DEVIATION_HZ)).astype(np.float32)

        for bit in self.demod(mpx):
            g = self.sync.push(bit)
            if g is not None:
                self.rds.group(g)

        s, d = self._sum(mpx), self._diff(mpx * self._subcarrier(mpx))
        # fade stereo in and out; on a weak station mono is much quieter
        want = 1.0 if self.stereo and self.noise < 0.25 else 0.0
        blend = np.linspace(self._blend, self._blend + np.clip(want - self._blend, -0.25, 0.25), s.size)
        self._blend = float(blend[-1])
        # a tuning error shows up as a constant; follow it slowly
        dc = float(s.mean())
        dc0 = dc if self._dc is None else self._dc
        self._dc = dc0 + 0.2 * (dc - dc0)
        s = s - np.linspace(dc0, self._dc, s.size)
        d = d * blend
        out = np.empty(2 * s.size, np.float32)
        out[0::2], out[1::2] = s + d, s - d
        return (np.clip(out * 0.9, -1, 1) * 32000).astype("<i2")

    def _subcarrier(self, mpx: np.ndarray) -> np.ndarray:
        """2 sin(2 theta), with theta the pilot's phase: the reference that recovers L-R."""
        w = 2 * math.pi * 19_000 / MPX_RATE
        n = np.arange(self._mpx_n, self._mpx_n + mpx.size)
        self._mpx_n = (self._mpx_n + mpx.size) % MPX_RATE
        base = np.exp(-1j * w * n)
        p = (mpx * base).reshape(-1, self.SUB).mean(axis=1) * 2        # one value per 10 ms
        self.pilot += 0.3 * (float(np.abs(p.mean())) - self.pilot)
        self.stereo = self.pilot > (0.03 if self.stereo else 0.045)    # nominal pilot is ~0.09
        ph = np.unwrap(np.concatenate([[self._pilot_ph], np.angle(p)]))
        at = np.arange(-1, p.size) * self.SUB + self.SUB / 2
        slope = (ph[-1] - ph[1]) / max(1, p.size - 1) / self.SUB
        t = np.arange(mpx.size)
        phase = np.interp(t, at, ph)
        tail = t > at[-1]
        phase[tail] = ph[-1] + slope * (t[tail] - at[-1])
        self._pilot_ph = float(ph[-1] % (2 * math.pi))
        theta = w * n + phase + math.pi / 2
        return (2 * np.sin(2 * theta)).astype(np.float32)

    def select(self, mhz) -> None:
        raise ValueError("another FM station needs a retune")

    def status(self) -> dict:
        return {"mhz": self.mhz, "heard": self.noise < 0.35, "quality": round(max(0.0, 1 - self.noise / 0.5), 2),
                "stereo": self._blend > 0.5, "clip_pct": round(100 * self.clip, 1),
                "rds": {"locked": self.sync.synced, "good_pct": round(100 * self.sync.quality()), **self.rds.status()}}
