"""RDS: the slow data channel FM stations hide next to their audio.

    demodulated FM ("MPX") -> 57 kHz BPSK -> bits (1187.5/s) -> 26-bit blocks -> groups
        -> station name, call sign, radio text, and song title/artist when the station tags them

Only blocks that pass their checksum are used for text, so a weak signal gives
missing text rather than wrong text.
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

BITRATE = 1187.5
CARRIER = 57_000.0


class RdsDemod:
    """MPX samples in, data bits out. Works at any rate that divides down to about 25 kHz."""

    def __init__(self, fs: float) -> None:
        self.fs = fs
        self.m = int(round(fs / 25_000))
        self.rate = fs / self.m
        self.T = self.rate / BITRATE              # samples per bit
        self._osc_n = 0
        n = 8 * self.m + 1
        k = np.arange(n) - n // 2
        lp = np.sinc(2 * 4000 / fs * k) * np.hamming(n)
        self._lp = (lp / lp.sum()).astype(np.float32)[::-1]
        self._lp_tail = np.zeros(n - 1, np.complex64)
        # matched filter: the standard's pulse (cosine spectrum to 2.4 kHz), sent as + then -
        td = 1 / BITRATE
        t = np.arange(-int(1.5 * self.T), int(1.5 * self.T) + 1) / self.rate
        f = np.linspace(0, 2 / td, 400)
        pulse = lambda x: np.cos(2 * np.pi * np.outer(x, f)) @ np.cos(np.pi * f * td / 4)
        mf = pulse(t + td / 4) - pulse(t - td / 4)
        self._mf = (mf / np.sqrt((mf ** 2).sum())).astype(np.float32)[::-1]
        self._mf_tail = np.zeros(mf.size - 1, np.complex64)
        self._y = np.zeros(0, np.complex64)
        self._pos = 2 * self.T
        self._phase = self._freq = 0.0
        self._e_on = self._e_half = self._amp = 0.0
        self._last_bit = 0

    def __call__(self, mpx: np.ndarray) -> list[int]:
        """len(mpx) must be a multiple of the decimation factor."""
        n = np.arange(self._osc_n, self._osc_n + mpx.size)
        self._osc_n = (self._osc_n + mpx.size) % int(self.fs)      # whole cycles in 1 s, so this is seamless
        x = np.concatenate([self._lp_tail, (mpx * np.exp(-2j * np.pi * CARRIER / self.fs * n)).astype(np.complex64)])
        self._lp_tail = x[x.size - self._lp_tail.size:]
        x = np.lib.stride_tricks.sliding_window_view(x, self._lp.size)[::self.m] @ self._lp
        x = np.concatenate([self._mf_tail, x])
        self._mf_tail = x[x.size - self._mf_tail.size:]
        return self.bits(np.convolve(x, self._mf[::-1], mode="valid"))

    def bits(self, matched: np.ndarray) -> list[int]:
        """Matched-filter output in, bits out (band.py does the filtering for all stations at once)."""
        self._y = np.concatenate([self._y, matched])
        return self._slice()

    def _slice(self) -> list[int]:
        y, T, pos = self._y, self.T, self._pos
        d, bits, end = T / 8, [], self._y.size - T - 2

        def at(p):
            i = int(p)
            return complex(y[i] + (p - i) * (y[i + 1] - y[i]))

        while pos < end:
            x, half = at(pos), at(pos + T / 2)
            on, off = abs(x) ** 2, abs(half) ** 2
            self._e_on += 0.02 * (on - self._e_on)
            self._e_half += 0.02 * (off - self._e_half)
            if self._e_half > 1.15 * self._e_on:       # locked half a bit off: step over
                self._e_on, self._e_half = self._e_half, self._e_on
                pos += T / 2
                continue
            early, late = abs(at(pos - d)) ** 2, abs(at(pos + d)) ** 2
            # carrier phase (Costas loop)
            r = x * complex(math.cos(self._phase), -math.sin(self._phase))
            self._amp += 0.05 * (abs(x) - self._amp)
            err = (r.imag if r.real > 0 else -r.imag) / (self._amp + 1e-12)
            err = max(-1.0, min(1.0, err))
            self._freq += 0.002 * err
            self._phase = (self._phase + 0.1 * err + self._freq) % (2 * math.pi)
            bit = 1 if r.real > 0 else 0
            bits.append(bit ^ self._last_bit)          # differential coding: overall sign doesn't matter
            self._last_bit = bit
            pos += T + 0.02 * T * (late - early) / (late + early + 1e-12)
        cut = max(0, int(pos - T) - 2)
        self._y, self._pos = y[cut:], pos - cut
        return bits


# ==================================================================== blocks

POLY = 0x5B9
OFFSETS = {0x0FC: 0, 0x198: 1, 0x168: 2, 0x350: 2, 0x1B4: 3}
EXPECTED = ((0x0FC,), (0x198,), (0x168, 0x350), (0x1B4,))


def _remainder(word: int) -> int:
    for i in range(25, 9, -1):
        if word >> i & 1:
            word ^= POLY << (i - 10)
    return word


_BIT_REM = [_remainder(1 << i) for i in range(26)]


def syndrome(word: int) -> int:
    s, i = 0, 0
    while word:
        if word & 1:
            s ^= _BIT_REM[i]
        word >>= 1
        i += 1
    return s


def encode_block(data: int, index: int, version_b: bool = False) -> int:
    """26-bit block for the simulator and tests."""
    off = 0x350 if index == 2 and version_b else EXPECTED[index][0]
    return data << 10 | (syndrome(data << 10) ^ off)


class BlockSync:
    """Bits in, groups of four 16-bit blocks out (None for a block that failed its checksum)."""

    def __init__(self) -> None:
        self.synced = False
        self.recent: deque = deque(maxlen=50)      # 1 = good block
        self._reg = self._n = self._left = self._next = 0
        self._seen: deque = deque(maxlen=6)
        self._group: list = []

    def quality(self) -> float:
        return sum(self.recent) / len(self.recent) if self.synced and self.recent else 0.0

    def push(self, bit: int):
        self._reg = (self._reg << 1 | bit) & 0x3FFFFFF
        self._n += 1
        if not self.synced:
            idx = OFFSETS.get(syndrome(self._reg)) if self._n >= 26 else None
            if idx is None:
                return None
            for n0, i0 in self._seen:              # two checksums that agree on where blocks start
                gap = self._n - n0
                if gap % 26 == 0 and gap <= 26 * 8 and (i0 + gap // 26) % 4 == idx:
                    self.synced, self._left, self._next = True, 26, (idx + 1) % 4
                    self.recent.clear()
                    self.recent.append(1)
                    self._group = [None] * idx + [self._reg >> 10]
                    self._seen.clear()
                    return self._emit()
            self._seen.append((self._n, idx))
            return None
        self._left -= 1
        if self._left:
            return None
        self._left = 26
        good = syndrome(self._reg) in EXPECTED[self._next]
        self.recent.append(int(good))
        if len(self.recent) >= 12 and sum(list(self.recent)[-12:]) < 2:
            self.synced = False
            self._group = []
            return None
        self._group.append(self._reg >> 10 if good else None)
        self._next = (self._next + 1) % 4
        return self._emit()

    def _emit(self):
        if len(self._group) < 4:
            return None
        g, self._group = self._group, []
        return g


# ==================================================================== meaning

_HIGH = dict(zip(range(0x80, 0xA0), "áàéèíìóòúùÑÇŞß¡Ĳâäêëîïôöûüñçşğıĳ"))
PTY_US = ("", "News", "Information", "Sports", "Talk", "Rock", "Classic rock", "Adult hits", "Soft rock", "Top 40",
          "Country", "Oldies", "Soft", "Nostalgia", "Jazz", "Classical", "Rhythm and blues", "Soft R&B",
          "Foreign language", "Religious music", "Religious talk", "Personality", "Public", "College",
          "Spanish talk", "Spanish music", "Hip hop", "", "", "Weather", "Emergency test", "Emergency")
RT_PLUS = 0x4BD7


def _char(c: int) -> str:
    return chr(c) if 0x20 <= c < 0x7F else _HIGH.get(c, " ")


def call_sign(pi: int) -> str | None:
    """US stations derive their ID number from their call sign; work backwards."""
    if pi & 0xFF00 == 0xAF00:
        pi = (pi & 0xFF) << 8
    elif pi & 0xF000 == 0xA000:
        pi = (pi & 0x0F00) << 4 | pi & 0xFF
    if not 0x1000 <= pi <= 0x994F:
        return None
    first, n = ("K", pi - 0x1000) if pi <= 0x54A7 else ("W", pi - 0x54A8)
    return first + "".join(chr(65 + n // d % 26) for d in (676, 26, 1))


class RdsDecoder:
    """Groups in, a readable picture of the station out."""

    def __init__(self) -> None:
        self.pi: int | None = None
        self.name = ""              # as sent; some stations scroll text through it
        self.genre = ""
        self.text = ""
        self.title = self.artist = ""
        self.songs: deque = deque(maxlen=12)       # {t, title, artist}, newest last
        self.song_count = 0
        self.sends_tags = False     # announces title/artist tags
        self._pi_try = None
        self._plus_group = None     # which group type carries them
        self.new_visit()

    def new_visit(self) -> None:
        """Forget half-received pieces after time away; keep what was already understood."""
        self._ps: list = [None] * 4
        self._rt: list = [None] * 16
        self._rt_ab = self._rt_last = None
        self._tags = None
        self._fresh = False         # the text on file is the one now being sent
        self._cycles = 0            # times the text has come round since the tags last changed
        self.tags_read = self.text_read = False     # since this visit began

    def group(self, g: list, now: float | None = None) -> None:
        a, b, c, d = g
        if a is not None:
            if a == self._pi_try and a != self.pi:
                self.pi = a
            self._pi_try = a
        if b is None or self.pi is None:       # nothing counts until the station's ID has been seen twice
            return
        kind, version_b = b >> 12, b >> 11 & 1
        self.genre = PTY_US[b >> 5 & 31]
        if kind == 0 and d is not None:
            i = b & 3
            if i == 0:
                self._ps = [None] * 4
            self._ps[i] = _char(d >> 8) + _char(d & 255)
            if None not in self._ps:
                self.name = "".join(self._ps).strip()
                self._ps = [None] * 4
        elif kind == 2:
            self._radio_text(b, c, d, version_b)
            self._apply_tags(now)
        elif kind == 3 and not version_b and d == RT_PLUS:
            self._plus_group = b & 31
            self.sends_tags = True
        elif self._plus_group is not None and b >> 11 == self._plus_group and c is not None and d is not None:
            tags = (b >> 4 & 1, b >> 3 & 1,
                    ((b & 7) << 3 | c >> 13, c >> 7 & 63, c >> 1 & 63),
                    ((c & 1) << 5 | d >> 11, d >> 5 & 63, d & 31))
            if tags != self._tags:
                self._tags, self._cycles = tags, 0
            self._apply_tags(now)

    def _radio_text(self, b: int, c, d, version_b: int) -> None:
        i, ab = b & 15, b >> 4 & 1
        if ab != self._rt_ab:
            self._rt, self._rt_ab, self._rt_last, self._fresh = [None] * 16, ab, None, False
        words = [d] if version_b else [c, d]
        if None in words:
            return
        raw = b"".join(w.to_bytes(2, "big") for w in words)
        if self._rt[i] is not None and self._rt[i] != raw:     # changed without announcing it
            self._rt, self._rt_last, self._fresh = [None] * 16, None, False
        wrapped = self._rt_last is not None and i <= self._rt_last
        self._cycles += wrapped
        self._rt[i], self._rt_last = raw, i
        have = [k for k in range(16) if self._rt[k] is not None]
        if None in self._rt[: have[-1] + 1]:
            return
        joined = b"".join(self._rt[: have[-1] + 1])
        if b"\r" in joined or have[-1] == 15 or wrapped:       # ended, full, or gone all the way round
            self.text = "".join(map(_char, joined.split(b"\r")[0])).rstrip()
            self._fresh = self.text_read = True

    def _apply_tags(self, now: float | None) -> None:
        # Tags are positions in the text ("title = characters 19 to 28"), and at a song change
        # the two don't arrive together. Wait until the text has come round again.
        if self._tags is None or not self._fresh or self._cycles < 1:
            return
        _toggle, running, *tags = self._tags
        found = {}
        for kind, start, length in tags:
            if kind in (1, 4):
                piece = self._slice(start, length)
                if piece is None:
                    return              # these tags belong to some other text: change nothing
                found[kind] = piece
        song = (found.get(1, ""), found.get(4, "")) if running else ("", "")
        self.tags_read = True
        if song != (self.title, self.artist):
            self.title, self.artist = song
            if song[0] and (not self.songs or (self.songs[-1]["title"], self.songs[-1]["artist"]) != song):
                self.songs.append({"t": now if now is not None else time.time(), "title": song[0], "artist": song[1]})
                self.song_count += 1

    def _slice(self, start: int, length: int) -> str | None:
        """The tagged part of the text, or None if the tag plainly doesn't fit it."""
        text, end = self.text, start + length + 1
        cuts_word = lambda i: 0 < i < len(text) and text[i - 1].isalnum() and text[i].isalnum()
        if end > len(text) + 2 or cuts_word(start) or cuts_word(end):
            return None
        return text[start:end].strip()        # some stations send the length one too long

    def status(self) -> dict:
        return {"pi": f"{self.pi:04X}" if self.pi is not None else None,
                "call_sign": call_sign(self.pi) if self.pi is not None else None,
                "name": self.name, "genre": self.genre, "text": self.text,
                "title": self.title, "artist": self.artist, "songs": list(self.songs)}
