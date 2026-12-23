import sys
import threading
import time

import numpy as np
import pytest

from specdash.engine import Engine
from specdash.fm import FmReceiver
from specdash.hackrf import SweepParams
from specdash.listen import HackRFIq, Listener, NoaaReceiver, SimFmIq, SimIq, StdoutFix
from specdash.rds import BlockSync, RdsDecoder, call_sign, encode_block
from specdash.sources import SimSource

AUDIO_RATE = NoaaReceiver.AUDIO_RATE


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


# ------------------------------------------------------------------ broadcast FM

def _fm(seconds, **kw):
    rx, out, stop = FmReceiver(98.7), [], threading.Event()
    for i, raw in enumerate(SimFmIq(realtime=False, **kw).blocks(stop)):
        out.append(rx.process(raw))
        if i + 1 >= seconds * 10:
            stop.set()
    return rx, np.concatenate(out).reshape(-1, 2) / 32768


def _tone_db(x, hz):
    s = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    f = np.fft.rfftfreq(x.size, 1 / FmReceiver.AUDIO_RATE)
    return 10 * np.log10(s[np.abs(f - hz) < 10].sum() + 1e-20)


def test_fm_stereo_keeps_the_ears_apart():
    rx, a = _fm(3)
    st = rx.status()
    assert st["heard"] and st["stereo"]
    left, right = a[-50_000:, 0], a[-50_000:, 1]
    assert _tone_db(left, 440) - _tone_db(left, 660) > 20
    assert _tone_db(right, 660) - _tone_db(right, 440) > 20
    assert np.abs(np.diff(a[25_000:], axis=0)).max() < 0.15       # no clicks between blocks


def test_rds_names_the_station_and_the_song():
    rx, _ = _fm(6)
    r = rx.status()["rds"]
    assert r["call_sign"] == "KSIM" and r["name"] == "KSIM FM" and r["genre"] == "Top 40"
    assert (r["title"], r["artist"]) == ("Two Notes", "The Simulators")
    assert r["good_pct"] > 95


def test_song_change_never_mixes_old_text_with_new_tags():
    good = set(SimFmIq.SONGS) | {("", "")}
    dec, seen = RdsDecoder(), []
    a, b = SimFmIq.groups(0), SimFmIq.groups(1)
    tags_first = b[-2:] * 3 + a[4:-2]                  # new tags while the old text is still going out
    for g in a * 3 + tags_first + b * 3:
        dec.group(g, now=0)
        seen.append((dec.title, dec.artist))
    assert seen[-1] == SimFmIq.SONGS[1]
    assert [s["title"] for s in dec.songs][-1] == "Two More Notes"
    assert set(seen) <= good, set(seen) - good


def test_real_rt_plus_with_an_accent():
    # Antenne Bayern, 2016 (from redsea's test suite, MIT license)
    hexes = """D31835580000 4BD7 D318C5588D200DCF D31825406A65747A D318254174206175 D31825426620414E
        D318254354454E4E D318254445204241 D31825455945524E D31825463A204368 D318254772697374 D3182548696E6120
        D318254953749972 D318254A6D657220 D318254B2D204569 D318254C6E205465 D318254D696C2076 D318254E6F6E206D
        D318254F69722020""".replace("D31835580000 4BD7", "D318355800004BD7").replace("7269737 4", "").split()
    dec = RdsDecoder()
    for h in hexes + hexes:
        dec.group([int(h[i:i + 4], 16) for i in range(0, 16, 4)])
    assert dec.artist == "Christina St\u00fcrmer" and dec.title == "Ein Teil von mir"


def test_noise_never_becomes_text():
    rng, sync, dec = np.random.default_rng(2), BlockSync(), RdsDecoder()
    for bit in rng.integers(0, 2, 200_000).tolist():       # nearly 3 minutes of static
        g = sync.push(bit)
        if g:
            dec.group(g)
    st = dec.status()
    assert not st["title"] and not st["text"] and st["pi"] is None


def test_fm_static_is_reported_as_nothing_heard():
    rng, rx = np.random.default_rng(0), FmReceiver(98.7)
    for _ in range(12):
        rx.process(np.round(rng.normal(0, 8, 400_000)).astype(np.int8))
    st = rx.status()
    assert not st["heard"] and not st["stereo"] and not st["rds"]["text"]


def test_call_signs():
    assert call_sign(SimFmIq.PI) == "KSIM" and call_sign(0x54A8) == "WAAA" and call_sign(0xFFFF) is None


def test_changing_station_does_not_restart_the_sweep(tmp_path):
    eng = Engine(SimSource(SweepParams(88, 108, 100_000)), recordings_dir=tmp_path / "rec")
    eng.source.start(eng._on_line, eng._on_restart)
    time.sleep(0.5)
    eng.start_listening("fm", 98.7)
    n, first = eng.sweep_count, eng.listener
    eng.start_listening("fm", 98.7)
    assert eng.listener is first                       # same station: leave it alone
    eng.start_listening("fm", 101.5)
    assert eng.listener is not first and eng.listener.rx.mhz == 101.5
    eng.start_listening("noaa")
    assert eng.listener.rx.mode == "noaa" and eng.sweep_count == n
    with pytest.raises(ValueError):
        eng.start_listening("fm", 162.55)
    assert eng.listener.rx.mode == "noaa"              # a bad request changes nothing
    eng.stop()
