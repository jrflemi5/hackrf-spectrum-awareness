import gzip
from pathlib import Path

import numpy as np

from specdash.assembler import Sweep, SweepAssembler
from specdash.classify import FrequencyGuide, SignalClassifier, detect, noise_floor


def _sweep(start_hz, bin_hz, n, t, signals, rng):
    f = start_hz + (np.arange(n) + 0.5) * bin_hz
    lin = np.full(n, 10 ** (-85 / 10))
    for fc, bw, level in signals:
        m = np.abs(f - fc) <= max(bw / 2, bin_hz / 2)
        lin[m] += 10 ** (level / 10)
    # single-FFT bins: exponentially distributed power, like real hackrf_sweep output
    p = 10 * np.log10(lin * rng.exponential(1.0, n))
    return Sweep(start_hz=start_hz, bin_hz=bin_hz, power_db=p.astype(np.float32), t=t, duration_s=0.1)


def _run(start_hz, bin_hz, n, schedule, seconds=20, rate=4):
    """schedule(t) -> list of (center_hz, width_hz, level_db) present at time t."""
    rng = np.random.default_rng(3)
    clf = SignalClassifier()
    for k in range(int(seconds * rate)):
        t = 1000.0 + k / rate
        clf.update(_sweep(start_hz, bin_hz, n, t, schedule(t), rng))
    return clf.snapshot()


def test_wide_carrier_not_hidden_by_floor():
    p = np.full(4000, -85.0, dtype=np.float32)
    p[1000:3000] = -65  # 100 MHz-wide block at 50 kHz bins
    fl = noise_floor(p, 50e3)
    dets = detect(p, fl, 3.6e9, 50e3)
    assert len(dets) == 1 and abs(dets[0].bw - 100e6) < 2e6


def test_fm_station_identified_with_channel():
    snap = _run(88e6, 25e3, 800, lambda t: [(101.3e6, 200e3, -40)])
    top = snap["items"][0]
    assert top["label"] == "FM radio station 101.3 FM"
    assert top["behavior"] == "continuous" and top["confidence"] == "High"


def test_intermittent_atc_vs_continuous_beacon():
    def sched(t):
        sig = [(113.1e6, 10e3, -60)]                       # VOR: always on
        if (t % 12) < 3:
            sig.append((127.1e6, 10e3, -55))               # ATC: 3 s transmissions
        return sig
    snap = _run(108e6, 10e3, 2000, sched, seconds=30, rate=20)
    by = {round(i["f"] / 1e6, 1): i for i in snap["items"]}
    assert by[113.1]["behavior"] == "continuous" and "beacon" in by[113.1]["label"]
    assert by[127.1]["behavior"] in ("intermittent", "bursty") and "Air traffic" in by[127.1]["label"]


def test_noise_alone_produces_no_signals():
    snap = _run(1080e6, 50e3, 400, lambda t: [], seconds=20, rate=100)
    assert snap["items"] == []


def test_spur_background_hides_receiver_spurs(tmp_path):
    rng = np.random.default_rng(5)
    clf = SignalClassifier()
    clf.bg_dir = tmp_path
    spur = [(1450e6, 50e3, -70)]                           # radio's own spur, antenna or not
    t = 0.0
    for _ in range(20):
        clf.update(_sweep(1400e6, 100e3, 1000, t, spur, rng)); t += 0.25
    clf.start_calibration()
    for _ in range(80):
        clf.update(_sweep(1400e6, 100e3, 1000, t, spur, rng)); t += 0.25
    assert clf.background is not None and clf.background["spurs"] >= 1
    for _ in range(60):                                    # antenna back on: spur + a real signal
        clf.update(_sweep(1400e6, 100e3, 1000, t, spur + [(1475e6, 2e6, -55)], rng)); t += 0.25
    labels = [round(i["f"] / 1e6) for i in clf.snapshot()["items"]]
    assert 1475 in labels and 1450 not in labels


GPS_JAM = (1575.42e6, 2e6, -60)


def test_gps_signal_that_appears_later_raises_alert():
    snap = _run(1560e6, 25e3, 1600, lambda t: [GPS_JAM] if t > 1015 else [], seconds=35)
    assert snap["alerts"] and "GPS" in snap["alerts"][0]["label"]


def test_gps_signal_present_from_start_is_possible_spur_until_background_learned():
    snap = _run(1560e6, 25e3, 1600, lambda t: [GPS_JAM], seconds=20)
    assert not snap["alerts"]
    assert [i["label"] for i in snap["items"]] == ["Possible receiver spur (GPS L1 band)"]


def test_gps_signal_present_from_start_alerts_once_background_is_learned():
    rng = np.random.default_rng(3)
    clf, t = SignalClassifier(), 0.0
    clf.update(_sweep(1560e6, 25e3, 1600, t, [], rng))
    clf.start_calibration()
    for k in range(120):
        t += 0.25
        clf.update(_sweep(1560e6, 25e3, 1600, t, [] if k < 60 else [GPS_JAM], rng))
    assert clf.background is not None and clf.snapshot()["alerts"]


def test_calibration_only_applies_at_the_gain_it_was_learned_at(tmp_path):
    rng = np.random.default_rng(5)
    clf, t = SignalClassifier(), 0.0
    clf.bg_dir, clf.gain = tmp_path, (32, 20, 0)

    def feed(n):
        nonlocal t
        for _ in range(n):
            t += 0.25
            clf.update(_sweep(1400e6, 100e3, 1000, t, [(1450e6, 50e3, -70)], rng))

    feed(5); clf.start_calibration(); feed(60)
    assert clf.background is not None
    clf.reset(); clf.gain = (16, 20, 0); feed(5)
    assert clf.background is None
    clf.reset(); clf.gain = (32, 20, 0); feed(5)
    assert clf.background is not None


def test_narrow_signal_in_tv_band_is_not_a_station():
    snap = _run(530e6, 100e3, 300, lambda t: [(540e6, 200e3, -60)], seconds=10)
    assert snap["items"] and all("TV station" not in i["label"] for i in snap["items"])
    assert snap["items"][0]["confidence"] == "Low"


def test_fm_band_survives_full_range_view():
    # 1 MHz bins, unbroken energy across 47-107 MHz, as in the real full-range capture
    snap = _run(1e6, 1e6, 1000, lambda t: [(77e6, 60e6, -50)], seconds=40, rate=1)
    fm = [i for i in snap["items"] if 88e6 < i["f"] < 108e6]
    assert fm and "FM radio" in fm[0]["label"]
    assert not any("TV station" in i["label"] and i["bw"] > 20e6 for i in snap["items"])


def test_comb_is_still_one_noise_source_when_zoomed_in():
    # the real 236-247 MHz captures: ~200 kHz wide teeth every 550 kHz at 10 kHz bins
    # and the 280-290 MHz one: teeth every 280 kHz
    for spacing, width in ((0.55e6, 200e3), (0.28e6, 100e3)):
        teeth = [(f, width, -60) for f in np.arange(236.2e6, 255e6, spacing)]
        snap = _run(236e6, 10e3, 2000, lambda t: teeth, seconds=10, rate=20)
        assert [i["category"] for i in snap["items"]] == ["noise"], spacing


def test_unknown_signal_is_labeled_unidentified():
    snap = _run(1395e6, 50e3, 600, lambda t: [(1410e6, 300e3, -60)], seconds=5)
    assert snap["items"][0]["category"] == "unknown"


def test_local_frequency_named():
    snap = _run(118e6, 10e3, 1900, lambda t: [(119.9e6, 10e3, -50)], seconds=5)
    assert "KIWA" in snap["items"][0]["label"]


def test_guide_loads_and_is_consistent():
    g = FrequencyGuide()
    for e in g.entries:
        assert e["lo"] < e["hi"] and e["category"] in g.categories, e["id"]


def test_comb_from_electronics_is_labeled_noise():
    # teeth every 600 kHz under a 20 MHz hump: switching-supply harmonics
    teeth = [(f, 50e3, -62 - 8 * ((f - 240e6) / 10e6) ** 2) for f in np.arange(230e6, 250e6, 0.6e6)]
    snap = _run(200e6, 100e3, 800, lambda t: teeth, seconds=10, rate=20)
    cats = [i["category"] for i in snap["items"]]
    assert "noise" in cats
    assert sum(1 for i in snap["items"] if i["category"] == "aviation") <= 2


def test_fm_stations_on_channel_grid_are_not_a_comb():
    stations = [(f, 200e3, -45) for f in np.arange(91.1e6, 94.4e6, 0.4e6)]
    snap = _run(88e6, 25e3, 800, lambda t: stations, seconds=8, rate=20)
    assert all(i["category"] == "broadcast" for i in snap["items"])


def test_real_fm_capture_is_stations_not_noise():
    # the public sample: smoothing it lines strong stations up into a false comb
    path = Path(__file__).resolve().parent.parent / "samples" / "fm-band-88-108MHz.csv.gz"
    asm, clf, t = SweepAssembler(), SignalClassifier(), 0.0
    with gzip.open(path, "rt") as f:
        for line in f:
            sweep = asm.feed(line)
            if sweep:
                t += 1 / 75
                sweep.t = t
                clf.update(sweep)
    items = clf.snapshot()["items"]
    assert {i["category"] for i in items} == {"broadcast"}
    assert sum(i["confidence"] == "High" for i in items) >= 25


def test_strong_station_on_top_of_a_comb_survives():
    teeth = [(f, 50e3, -66) for f in np.arange(80e6, 95e6, 0.588e6)]
    stations = [(90.3e6, 200e3, -40), (93.3e6, 200e3, -35)]
    snap = _run(78e6, 25e3, 1000, lambda t: teeth + stations, seconds=10, rate=20)
    labels = [i["label"] for i in snap["items"]]
    assert "FM radio station 90.3 FM" in labels and "FM radio station 93.3 FM" in labels
    assert any(i["category"] == "noise" for i in snap["items"])


def test_tv_block_split_on_channel_grid():
    chans = [(f, 5.4e6, -55) for f in (509e6, 515e6, 521e6)]   # three adjacent stations, no gaps
    snap = _run(500e6, 100e3, 300, lambda t: chans, seconds=8, rate=20)
    labels = sorted(i["label"] for i in snap["items"])
    assert labels == ["Over-the-air TV station (RF channel 20)", "Over-the-air TV station (RF channel 21)",
                      "Over-the-air TV station (RF channel 22)"]
