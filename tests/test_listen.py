import sys
import threading
import time

import numpy as np
import pytest

from specdash.band import ALL_FM, USABLE, BandReceiver, SongLog, plan_stops
from specdash.dsp import lowpass
from specdash.engine import Engine
from specdash.fm import FmReceiver
from specdash.hackrf import SweepParams
from specdash.listen import HackRFIq, HopIq, Listener, NoaaReceiver, SimBandIq, SimFmIq, SimIq, StdoutFix, rds_wave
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


# ------------------------------------------------------------- the now-playing board

DIAL = (   # both band edges, and a weak station right beside a strong one
    (88.1, 20, "KEDG", "Bottom of the Dial", "Band Edge"),
    (91.5, 12, "KJAZ", "Blue Wave", "The Carriers"),
    (98.7, 0, "KSIM", "Two Notes", "The Simulators"),
    (99.1, 24, "KWEE", "Quiet Neighbor", "Weak Signal"),
    (107.9, 20, "KTOP", "Top of the Dial", "Band Edge"),
)


def _tour(rx, seconds):
    """Drive the receiver through its stops without waiting for real time."""
    it, stop = HopIq(rx, lambda r: SimBandIq(r.center_hz, realtime=False, stations=DIAL)), threading.Event()
    it.SETTLE_S = 0
    for i, raw in enumerate(it.blocks(stop)):
        assert rx.process(raw) is None
        if i >= seconds * 10:
            stop.set()


def test_board_reads_every_station(tmp_path):
    log = SongLog(tmp_path / "logs" / "songs.csv")
    rx = BandReceiver([s[0] for s in DIAL], log)
    _tour(rx, 45)
    st = rx.status()
    got = {r["mhz"]: (r["call_sign"], r["title"], r["artist"]) for r in st["stations"]}
    assert got == {s[0]: s[2:] for s in DIAL}      # everything, and no ghosts
    assert st["laps"] >= 1                                       # and it moves on once it has the songs
    rows = log.path.read_text(encoding="utf-8-sig").splitlines()
    assert rows[0] == "time,mhz,station,title,artist" and len(rows) == 1 + len(DIAL)
    assert any(r.endswith("98.7,KSIM,Two Notes,The Simulators") for r in rows)


def test_stops_cover_every_station_without_waste():
    assert plan_stops([98.7, 99.1, 99.9, 101.5]) == [(99.4, [98.7, 99.1, 99.9]), (102.2, [101.5])]
    stops = plan_stops(ALL_FM)
    assert [m for _, here in stops for m in here] == ALL_FM and len(stops) == 13
    for center, here in stops:
        assert all(round(m - center, 1) in USABLE for m in here)


def test_loud_stereo_music_does_not_hide_the_data():
    """Full-deviation stereo audio, as real stations send it."""
    fs, n = 250_000, 250_000 * 8
    rng, lp = np.random.default_rng(3), lowpass(15e3, fs, 301)
    left, right = (np.clip(x / x.std() * 0.4, -1, 1) for x in
                   (np.convolve(rng.normal(size=n), lp, "same") for _ in range(2)))
    t, wave = np.arange(n) / fs, rds_wave(SimFmIq.groups(0))
    mpx = (0.425 * (left + right) + 0.425 * (left - right) * np.sin(2 * np.pi * 38_000 * t)
           + 0.09 * np.sin(2 * np.pi * 19_000 * t) + 0.05 * wave[np.arange(n) % wave.size] * np.cos(2 * np.pi * 57_000 * t))
    phase = np.concatenate([[0], 2 * np.pi * 75_000 / fs * np.cumsum(mpx)])
    rx = BandReceiver([98.7])
    rx.next_stop()
    for i in range(80):
        k = np.arange(i * 200_000, (i + 1) * 200_000)
        z = 60 * np.exp(1j * (np.interp((k + 1) / 8, np.arange(n + 1), phase) - 2 * np.pi * 0.7e6 / 2e6 * k))
        raw = np.empty(400_000, np.int8)
        raw[0::2], raw[1::2] = np.round(z.real), np.round(z.imag)
        rx.process(raw)
    (row,) = rx.status()["stations"]
    assert row["mhz"] == 98.7 and row["title"] == "Two Notes" and row["good_pct"] > 90


def test_tour_gives_up_when_the_radio_will_not_start():
    class Dead:
        stderr_tail = ("hackrf_open() failed: HackRF not found (-5)",)
        def blocks(self, stop):
            return iter(())
        def close(self):
            pass
    ended = []
    rx = BandReceiver([98.7])
    iq = HopIq(rx, lambda r: Dead())
    iq.SETTLE_S = 0.01
    lis = Listener(iq, None, lambda l, err: ended.append(err), rx)
    lis.start()
    end = time.time() + 5
    while not ended and time.time() < end:
        time.sleep(0.02)
    assert ended and "HackRF not found" in ended[0]


def test_song_log_skips_repeats_and_defuses_formulas(tmp_path):
    log, rds = SongLog(tmp_path / "s.csv"), RdsDecoder()
    rds.pi = SimFmIq.PI
    log.add(1000, 98.7, rds, "=HYPERLINK(1)", "A")
    log.add(1100, 103.5, rds, "=HYPERLINK(1)", "A")        # a relay of the same station
    log.add(9000, 98.7, rds, "=HYPERLINK(1)", "A")         # played again hours later
    rows = log.path.read_text(encoding="utf-8-sig").splitlines()[1:]
    assert len(rows) == 2 and all(",'=HYPERLINK" in r for r in rows)


def test_board_tours_the_stations_the_sweep_found(tmp_path):
    eng = Engine(SimSource(SweepParams(88, 108, 50_000)), recordings_dir=tmp_path / "rec")
    eng.signals = {"items": [
        {"label": "FM radio station 98.7 FM", "confidence": "High", "snr_db": 40},
        {"label": "Possible weak station near 90.3 FM", "confidence": "Low", "snr_db": 13},
        {"label": "Possible weak station near 90.1 FM", "confidence": "Low", "snr_db": 7},      # a sideband, most likely
        {"label": "Broad activity in the FM radio band", "confidence": "Medium", "snr_db": 30}]}
    assert eng.fm_stations() == [90.3, 98.7]
    eng.start_listening("board")
    assert eng.listener.rx.stops == [(91.0, [90.3]), (99.4, [98.7])]
    eng.stop()


def test_unreadable_station_keeps_its_row():
    rx = BandReceiver([98.7, 104.3])                  # nothing is on 104.3
    _tour(rx, 40)
    rows = {r["mhz"]: r for r in rx.status()["stations"]}
    assert rows[98.7]["title"] == "Two Notes"
    assert rows[104.3]["pi"] is None and not rows[104.3]["title"] and not rows[104.3]["genre"]


def test_listen_api_answers_for_every_mode(tmp_path):
    import asyncio
    from specdash.server import create_app
    eng = Engine(SimSource(SweepParams(88, 108, 100_000)), recordings_dir=tmp_path / "rec")
    route = next(r for r in create_app(eng).routes if getattr(r, "path", "") == "/api/listen")
    for body, rate, ch in (({"on": True, "mode": "noaa"}, 25_000, 1), ({"on": True, "mode": "fm", "mhz": 98.7}, 50_000, 2),
                           ({"on": True, "mode": "board"}, None, None)):
        got = asyncio.run(route.endpoint(body))
        assert (got["audio_rate"], got["channels"]) == (rate, ch)
    eng.stop()
