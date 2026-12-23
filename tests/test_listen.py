import sys
import threading
import time

import numpy as np

from specdash.engine import Engine
from specdash.hackrf import SweepParams
from specdash.listen import AUDIO_RATE, HackRFIq, Listener, NoaaReceiver, SimIq, StdoutFix
from specdash.sources import SimSource

import pytest


def _receive(blocks=25):
    rx, audio, stop = NoaaReceiver(), [], threading.Event()
    for i, raw in enumerate(SimIq(realtime=False).blocks(stop)):
        pcm = rx.process(raw)
        if pcm is not None:
            audio.append(pcm)
        if i >= blocks:
            stop.set()
    return rx, np.concatenate(audio) / 32768


def test_finds_the_station_and_recovers_its_audio():
    rx, a = _receive()
    st = rx.status()
    assert st["channel_mhz"] == 162.55 and st["heard"]
    assert sum(c["db"] >= rx.PRESENT_DB for c in st["channels"]) == 1      # no ghosts next door
    assert abs(rx.offset_hz - SimIq.CLOCK_ERROR_HZ) < 200                  # followed the crystal error
    # one 0.1 s block inside a single note: nearly all energy at one of the notes played
    b = a[-2500 * 3:]
    spec = np.abs(np.fft.rfft(b * np.hanning(b.size))) ** 2
    f = np.fft.rfftfreq(b.size, 1 / AUDIO_RATE)
    notes = sum(spec[np.abs(f - n) < 25].sum() for n in (523.25, 659.25, 783.99))
    assert notes / spec.sum() > 0.95
    assert 0.1 < np.abs(b).max() < 0.99


def test_no_seams_between_blocks():
    _, a = _receive()
    d = np.abs(np.diff(a[AUDIO_RATE // 2:]))
    assert d.max() < 0.25      # a click would be a jump far steeper than an 800 Hz tone


def test_noise_only_is_reported_as_nothing_heard():
    rng, rx = np.random.default_rng(0), NoaaReceiver()
    for _ in range(12):
        rx.process(np.round(rng.normal(0, 5, 400_000)).astype(np.int8))
    assert not rx.status()["heard"]


def test_windows_text_mode_is_undone_exactly():
    rng = np.random.default_rng(1)
    raw = rng.integers(0, 256, 300_000, dtype=np.uint8)
    raw[1000:1400] = np.tile([13, 10], 200)          # real CR LF pairs in the data
    raw = raw.tobytes()
    damaged = raw.replace(b"\n", b"\r\n")
    for stream in (damaged, raw):
        fix, out, i = StdoutFix(), b"", 0
        for n in rng.integers(1, 5000, 400).tolist():
            out += fix(stream[i:i + n])
            i += n
        assert out == raw


FAKE_TRANSFER = """#!{python}
import sys, threading
sys.path.insert(0, {root!r})
from specdash.listen import SimIq
assert sys.argv[1:3] == ["-r", "-"]
print("call hackrf_set_freq(162000000 Hz)", file=sys.stderr)
for i, raw in enumerate(SimIq(realtime=False).blocks(threading.Event())):
    if i == {blocks}:
        print("hackrf_is_streaming() result: streaming terminated", file=sys.stderr)
        break
    sys.stdout.buffer.write(raw.tobytes().replace(b"\\n", b"\\r\\n"))   # as Windows text mode does
"""


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in tool is a Unix script")
def test_real_pipe_from_a_stand_in_hackrf_transfer(tmp_path):
    from pathlib import Path
    tool = tmp_path / "hackrf_transfer"
    tool.write_text(FAKE_TRANSFER.format(python=sys.executable, root=str(Path(__file__).resolve().parent.parent), blocks=30))
    tool.chmod(0o755)
    ended = []
    lis = Listener(HackRFIq(str(tool), SweepParams()), None, lambda l, err: ended.append(err))
    lis.start()
    end = time.time() + 15
    while not ended and time.time() < end:
        time.sleep(0.05)
    st = lis.status()
    assert st["heard"] and st["channel_mhz"] == 162.55
    assert "streaming terminated" in ended[0]      # the tool's own words reach the user


def test_listening_pauses_the_sweep_and_gives_it_back(tmp_path):
    eng = Engine(SimSource(SweepParams(88, 108, 100_000)), recordings_dir=tmp_path / "rec")

    def wait(cond):
        end = time.time() + 10
        while not cond() and time.time() < end:
            time.sleep(0.05)
        assert cond()

    eng.source.start(eng._on_line, eng._on_restart)
    wait(lambda: eng.sweep_count > 3)
    eng.start_listening()
    n = eng.sweep_count
    wait(lambda: (eng.status()["listen"] or {}).get("heard"))
    assert eng.sweep_count == n and eng.status()["state"] == "listening"
    eng.stop_listening()
    wait(lambda: eng.sweep_count > n + 3)
    # nobody has the audio open: the radio goes back to sweeping by itself
    eng.start_listening()
    eng.listener.ABANDONED_S = 0.5
    wait(lambda: eng.listener is None)
    n = eng.sweep_count
    wait(lambda: eng.sweep_count > n)
    eng.stop()
