"""Pieces shared by the receivers."""

from __future__ import annotations

import numpy as np

FS = 2_000_000             # IQ sample rate
BLOCK = 200_000            # samples per block: 0.1 s

def lowpass(cutoff_hz: float, fs: float, taps: int) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * cutoff_hz / fs * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


class Decimator:
    """Streaming FIR filter + decimation. Input length must be a multiple of the factor."""

    def __init__(self, taps: np.ndarray, factor: int, dtype) -> None:
        self.h, self.m = taps[::-1].copy(), factor
        self.tail = np.zeros(taps.size - 1, dtype=dtype)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.tail, x])
        self.tail = buf[buf.size - self.tail.size:]
        return np.lib.stride_tricks.sliding_window_view(buf, self.h.size)[::self.m] @ self.h
