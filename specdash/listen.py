"""Listen mode: pause the sweep, capture raw IQ at one spot, demodulate it to audio.

    hackrf_transfer (2 Msps, 8-bit IQ on stdout)  or  a simulated transmitter
        -> NoaaReceiver: measure all 7 NOAA channels, demodulate one -> 25 kHz mono audio
           FmReceiver (fm.py): one broadcast station -> 50 kHz stereo audio + RDS text
        -> Listener: fan-out to browsers (/ws/audio), status for the UI

hackrf_sweep only reports power, so there is no audio in it; that's why this needs the
radio to itself for a while. All seven NOAA channels fit in one capture, so picking the
strongest and switching between them doesn't touch the radio.
"""

from __future__ import annotations

import asyncio
import collections
import math
import subprocess
import threading
import time
import traceback

import numpy as np

from . import hackrf
from .dsp import BLOCK, FS, Decimator, lowpass
from .fm import MPX_RATE, OFFSET_HZ, FmReceiver
from .hackrf import SweepParams
from .rds import RT_PLUS, BITRATE, encode_block

NOAA_MHZ = (162.400, 162.425, 162.450, 162.475, 162.500, 162.525, 162.550)

# Tuned below the channels so the HackRF's DC spike (at the tuned frequency) stays clear of them.
CENTER_HZ = 162_000_000


class NoaaReceiver:
    """8-bit IQ blocks in, 16-bit mono audio out."""

    mode = "noaa"
    center_hz = CENTER_HZ
    AUDIO_RATE = 25_000
    CHANNELS = 1
    DEVIATION_HZ = 5000.0
    PRESENT_DB = 8.0           # channel this far above the noise between channels = a station
    SETTLE_BLOCKS = 5          # measure this many blocks before picking a channel

    def __init__(self) -> None:
        self.channel: int | None = None      # index into NOAA_MHZ
        self.auto = True
        self.levels = np.zeros(len(NOAA_MHZ))   # dB above noise
        self.clip = 0.0
        self.offset_hz = 0.0                 # how far off the station appears (radio's clock error)
        self._pow = None
        self._blocks = 0
        self._want: tuple | None = None
        f = np.fft.fftshift(np.fft.fftfreq(4000, 1 / FS)) + CENTER_HZ   # 500 Hz bins
        self._masks = [np.abs(f - m * 1e6) <= 8000 for m in NOAA_MHZ]
        self._noise = (np.abs(f - 162.3e6) < 60e3) | (np.abs(f - 162.65e6) < 60e3)
        self._win = np.hanning(4000).astype(np.float32)
        self._reset_chain()

    def _reset_chain(self) -> None:
        self._phase = 0.0
        self.offset_hz = 0.0
        self._d1 = Decimator(lowpass(60e3, FS, 65), 8, np.complex64)          # -> 250 kHz
        self._d2 = Decimator(lowpass(9e3, 250e3, 129), 5, np.complex64)       # -> 50 kHz
        # NOAA boosts high voice frequencies before transmitting; the exponential undoes that
        de = np.exp(-np.arange(150) / (530e-6 * 50e3))
        a = np.convolve(lowpass(3600, 50e3, 101), de / de.sum())
        self._d3 = Decimator(a.astype(np.float32), 2, np.float32)              # -> 25 kHz
        self._last = np.complex64(1)
        self._hp_x = self._hp_y = 0.0

    def select(self, mhz: float | None) -> None:
        """Pick a channel, or None to go back to choosing the strongest. Called from any thread."""
        if mhz is None:
            self._want = (None,)
            return
        i = min(range(len(NOAA_MHZ)), key=lambda k: abs(NOAA_MHZ[k] - mhz))
        if abs(NOAA_MHZ[i] - mhz) > 0.005:
            raise ValueError(f"{mhz} MHz isn't a NOAA Weather Radio channel")
        self._want = (i,)

    def _apply_choice(self) -> None:
        (channel,), self._want = self._want, None
        self.auto = channel is None
        if channel is None:
            channel = int(np.argmax(self.levels)) if self._blocks >= self.SETTLE_BLOCKS else None
        if channel != self.channel:
            self.channel = channel
            self._reset_chain()

    def _measure(self, z: np.ndarray) -> None:
        seg = z[: z.size // 4000 * 4000].reshape(-1, 4000)[::2] * self._win
        p = np.fft.fftshift(np.mean(np.abs(np.fft.fft(seg, axis=1)) ** 2, axis=0))
        self._pow = p if self._pow is None else self._pow + 0.2 * (p - self._pow)
        noise = float(np.median(self._pow[self._noise])) + 1e-12
        self.levels = np.array([10 * math.log10(max(float(self._pow[m].mean()), 1e-12) / noise) for m in self._masks])

    def process(self, raw: np.ndarray) -> np.ndarray | None:
        """raw: int8 I,Q,I,Q... Returns int16 audio, or None while still choosing a channel."""
        if self._want is not None:
            self._apply_choice()
        self.clip = 0.8 * self.clip + 0.2 * float(np.mean((raw >= 127) | (raw <= -127)))
        z = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)).astype(np.complex64) / 128
        self._measure(z)
        self._blocks += 1
        if self.channel is None:
            if self._blocks < self.SETTLE_BLOCKS:
                return None
            self.channel = int(np.argmax(self.levels))
            self._reset_chain()

        shift = NOAA_MHZ[self.channel] * 1e6 - CENTER_HZ + self.offset_hz
        w = -2 * math.pi * shift / FS
        osc = np.exp(1j * (self._phase + w * np.arange(z.size))).astype(np.complex64)
        self._phase = (self._phase + w * z.size) % (2 * math.pi)
        ch = self._d2(self._d1(z * osc))

        prev = np.concatenate([[self._last], ch[:-1]])
        self._last = ch[-1]
        hz = np.angle(ch * np.conj(prev)) * (50e3 / (2 * math.pi))
        # A cheap crystal puts the station a few kHz off; follow it so the filter stays centered.
        if self.levels[self.channel] >= self.PRESENT_DB:
            self.offset_hz = float(np.clip(self.offset_hz + 0.2 * float(np.mean(hz)), -9000, 9000))
        a = self._d3((hz / self.DEVIATION_HZ).astype(np.float32))

        # remove the leftover offset and rumble (~150 Hz high-pass)
        out, x1, y1 = np.empty(a.size), self._hp_x, self._hp_y
        for i, x in enumerate(a.tolist()):
            y1 = x - x1 + 0.963 * y1
            x1 = x
            out[i] = y1
        self._hp_x, self._hp_y = x1, y1
        return (np.clip(out * 1.6, -1, 1) * 32000).astype("<i2")

    def status(self) -> dict:
        i = self.channel
        return {
            "channel_mhz": NOAA_MHZ[i] if i is not None else None,
            "auto": self.auto,
            "level_db": round(float(self.levels[i]), 1) if i is not None else None,
            "heard": bool(i is not None and self.levels[i] >= self.PRESENT_DB),
            "channels": [{"mhz": m, "db": round(float(d), 1)} for m, d in zip(NOAA_MHZ, self.levels)],
            "clip_pct": round(100 * self.clip, 1),
            "offset_ppm": round(self.offset_hz / 162.5, 1),
        }


class StdoutFix:
    """Undo Windows text mode on hackrf_transfer's stdout.

    hackrf_transfer never switches stdout to binary, so on Windows the C runtime writes
    every 0x0A byte as 0x0D 0x0A. Every 0x0A then has exactly one extra 0x0D in front of it,
    which makes the damage exactly reversible. A build that does it right is left alone.
    """

    def __init__(self) -> None:
        self.text_mode: bool | None = None
        self._held = b""

    def __call__(self, data: bytes) -> bytes:
        data = self._held + data
        self._held = b""
        if self.text_mode is None:
            # Hold everything until it's clear which it is: one stray byte would swap I and Q for good.
            n = data.count(b"\n")
            if n < 50 and len(data) < 1 << 20:
                self._held = data
                return b""
            self.text_mode = n > 0 and data.count(b"\r\n") == n
        if not self.text_mode:
            return data
        if data.endswith(b"\r"):              # its \n may be in the next piece
            data, self._held = data[:-1], b"\r"
        return data.replace(b"\r\n", b"\n")


# ================================================================== IQ sources

class HackRFIq:
    """hackrf_transfer as a supervised child process, streaming to a pipe."""

    def __init__(self, tool: str, params: SweepParams, serial: str = "", center_hz: int = CENTER_HZ) -> None:
        self.tool, self.params, self.serial, self.center_hz = tool, params, serial, center_hz
        self.stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self.proc: subprocess.Popen | None = None

    def command(self) -> list[str]:
        p = self.params
        cmd = [self.tool, "-r", "-", "-f", str(self.center_hz), "-s", str(FS),
               "-l", str(p.lna_db), "-g", str(p.vga_db), "-a", "1" if p.amp else "0"]
        return cmd + (["-d", self.serial] if self.serial else [])

    def blocks(self, stop: threading.Event):
        self.proc = subprocess.Popen(self.command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0, **hackrf.popen_kwargs())
        proc = self.proc
        hackrf.bind_child_lifetime(proc)
        threading.Thread(target=self._drain, args=(proc,), daemon=True).start()
        if stop.is_set():     # stop() may have run before the process existed
            self.close()
            return
        fix, buf = StdoutFix(), bytearray()
        while not stop.is_set():
            data = proc.stdout.read(1 << 18)
            if not data:
                return
            buf += fix(data)
            while len(buf) >= 2 * BLOCK:
                yield np.frombuffer(bytes(buf[:2 * BLOCK]), dtype=np.int8)
                del buf[:2 * BLOCK]

    def _drain(self, proc) -> None:
        for line in proc.stderr:
            text = line.decode("utf-8", "replace").strip()
            if text:
                self.stderr_tail.append(text)

    def close(self) -> None:
        if self.proc:
            hackrf.stop_child(self.proc)


class SimIq:
    """A pretend NOAA station on 162.550 (a little tune), so Listen works without a radio."""

    CLOCK_ERROR_HZ = 1500.0
    stderr_tail: tuple = ()

    def __init__(self, realtime: bool = True) -> None:
        self.realtime = realtime

    def blocks(self, stop: threading.Event):
        rng = np.random.default_rng(4)
        notes = (523.25, 659.25, 783.99, 659.25)
        phase = n = 0
        t0 = time.time()
        f_rf = 162.55e6 - CENTER_HZ + self.CLOCK_ERROR_HZ
        while not stop.is_set():
            t = (n + np.arange(BLOCK)) / FS
            tone = notes[int(n / FS / 0.4) % len(notes)]
            inst = f_rf + 3000 * np.sin(2 * np.pi * tone * t)
            ph = phase + 2 * np.pi * np.cumsum(inst) / FS
            phase = float(ph[-1] % (2 * np.pi))
            sig = 12 * np.exp(1j * ph) + 3 * (rng.normal(size=BLOCK) + 1j * rng.normal(size=BLOCK)) + 6
            raw = np.empty(2 * BLOCK, np.int8)
            raw[0::2], raw[1::2] = np.round(sig.real), np.round(sig.imag)
            n += BLOCK
            yield raw
            if self.realtime:
                stop.wait(max(0.0, t0 + n / FS - time.time()))

    def close(self) -> None:
        pass


class SimFmIq:
    """A pretend stereo FM station with RDS: a different note in each ear, and a song title."""

    stderr_tail: tuple = ()
    PI = 0x1000 + (ord("S") - 65) * 676 + (ord("I") - 65) * 26 + (ord("M") - 65)     # KSIM
    SONGS = (("Two Notes", "The Simulators"), ("Two More Notes", "The Simulators"))
    LEFT_HZ, RIGHT_HZ = 440.0, 660.0

    def __init__(self, realtime: bool = True, noise: float = 3.0, song_s: float = 20.0) -> None:
        self.realtime, self.noise, self.song_s = realtime, noise, song_s

    @classmethod
    def groups(cls, song: int) -> list[list[int]]:
        """One round of everything the station sends during a song."""
        title, artist = cls.SONGS[song]
        text = f"{artist} - {title}\r"
        text += " " * (-len(text) % 4)
        pty, w = 9 << 5, lambda s: ord(s[0]) << 8 | ord(s[1])
        out = []
        for i in range(4):
            out.append([cls.PI, pty | i, 0xE0E0, w("KSIM FM "[2 * i:2 * i + 2])])
        for i in range(len(text) // 4):
            out.append([cls.PI, 2 << 12 | (song & 1) << 4 | pty | i, w(text[4 * i:]), w(text[4 * i + 2:])])
        out.append([cls.PI, 3 << 12 | pty | 11 << 1, 0, RT_PLUS])
        start = len(artist) + 3
        tag = (1 << 13 & 0xFFFF) | start << 7 | (len(title) - 1) << 1              # title
        out.append([cls.PI, 11 << 12 | pty | (song & 1) << 4 | 1 << 3, tag,
                    4 << 11 | 0 << 5 | (len(artist) - 1)])                         # artist
        return out

    def _rds_wave(self, song: int) -> np.ndarray:
        """The 57 kHz subcarrier's baseband at MPX_RATE, a whole number of rounds long."""
        bits = [encode_block(v, i) >> k & 1 for g in self.groups(song) for i, v in enumerate(g) for k in range(25, -1, -1)]
        bits = bits * 2                                    # even number of ones, so the loop closes cleanly
        level = np.cumsum(bits) % 2 * 2.0 - 1              # differential coding
        n = int(round(len(bits) * MPX_RATE / BITRATE))
        t = np.arange(n) * BITRATE / MPX_RATE
        k = np.minimum(t.astype(int), len(bits) - 1)
        x = level[k] * np.where(t - k < 0.5, 1.0, -1.0)    # each bit is a + then a - (or the reverse)
        h = lowpass(2400, MPX_RATE, 401)
        return np.convolve(np.concatenate([x[-200:], x, x[:200]]), h, mode="valid").astype(np.float32)

    def blocks(self, stop: threading.Event):
        rng = np.random.default_rng(6)
        waves = [self._rds_wave(i) for i in range(len(self.SONGS))]
        m, up, n, ph, last = BLOCK // 8, 8, 0, 0.0, 0.0
        t0 = time.time()
        while not stop.is_set():
            k = np.arange(n, n + m)
            t = k / MPX_RATE
            left, right = 0.8 * np.sin(2 * np.pi * self.LEFT_HZ * t), 0.8 * np.sin(2 * np.pi * self.RIGHT_HZ * t)
            wt = 2 * np.pi * 19_000 * t
            wave = waves[int(t[0] / self.song_s) % len(waves)]
            mpx = (0.45 * (left + right) + 0.45 * (left - right) * np.sin(2 * wt) + 0.09 * np.sin(wt)
                   + 0.05 * wave[k % wave.size] * np.cos(3 * wt))
            fine = np.interp(np.arange(1, m * up + 1) / up, np.arange(m + 1), np.concatenate([[last], mpx]))
            last = float(mpx[-1])
            p = ph + 2 * np.pi * np.cumsum(OFFSET_HZ + 75_000 * fine) / FS
            ph = float(p[-1] % (2 * np.pi))
            sig = 30 * np.exp(1j * p) + self.noise * (rng.normal(size=BLOCK) + 1j * rng.normal(size=BLOCK)) + 4
            raw = np.empty(2 * BLOCK, np.int8)
            raw[0::2], raw[1::2] = np.round(sig.real), np.round(sig.imag)
            n += m
            yield raw
            if self.realtime:
                stop.wait(max(0.0, t0 + n / MPX_RATE - time.time()))

    def close(self) -> None:
        pass


# ==================================================================== listener

class Listener:
    """Runs one listening session on its own thread."""

    STALL_S = 5.0
    ABANDONED_S = 15.0      # nobody has the audio open: give the radio back to the sweep

    def __init__(self, iq, loop: asyncio.AbstractEventLoop | None, on_end, rx=None) -> None:
        self.iq, self._loop, self._on_end = iq, loop, on_end
        self.rx = rx or NoaaReceiver()
        self.state, self.message = "starting", ""
        self.clients: set[asyncio.Queue] = set()
        self._stop = threading.Event()
        self._last_data = self._last_client = time.time()
        self._thread = threading.Thread(target=self._run, name="listen", daemon=True)

    def start(self) -> None:
        self._thread.start()
        threading.Thread(target=self._watch, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.iq.close()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=8)

    def status(self) -> dict:
        return {"state": self.state, "message": self.message, "mode": self.rx.mode, **self.rx.status()}

    # ------------------------------------------------------------- internals

    def _watch(self) -> None:
        while not self._stop.wait(0.5):
            now = time.time()
            if self.clients:
                self._last_client = now
            if now - self._last_data > self.STALL_S:
                self._finish("The HackRF stopped sending data.")
                return
            if now - self._last_client > self.ABANDONED_S:
                self._finish("")
                return

    def _finish(self, error: str) -> None:
        """End from the inside (error, or nobody listening). on_end restarts the sweep."""
        if self._stop.is_set():
            return
        self._stop.set()
        self.message = error
        threading.Thread(target=self._on_end, args=(self, error), daemon=True).start()

    def _run(self) -> None:
        try:
            for raw in self.iq.blocks(self._stop):
                self._last_data = time.time()
                self.state = "listening"
                pcm = self.rx.process(raw)
                if pcm is not None and self.clients and self._loop:
                    self._loop.call_soon_threadsafe(self._send, pcm.tobytes())
            if not self._stop.is_set():
                time.sleep(0.2)   # let the last stderr lines arrive
                tail = " | ".join(list(self.iq.stderr_tail)[-3:])
                self._finish(f"hackrf_transfer stopped: {tail}"[:300])
        except Exception as e:
            traceback.print_exc()
            self._finish(f"Listening failed: {e}")

    def _send(self, data: bytes) -> None:
        for q in list(self.clients):
            if q.full():
                q.get_nowait()       # slow browser: drop the oldest audio, don't fall behind
            q.put_nowait(data)
