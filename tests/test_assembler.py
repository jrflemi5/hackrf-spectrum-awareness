import threading
import time

import numpy as np

from specdash.assembler import SweepAssembler, parse_line
from specdash.engine import Recorder, pool_max
from specdash.hackrf import SweepParams
from specdash.sources import ReplaySource, SimSource


def _collect_sim_lines(params, sweeps=3):
    lines, done = [], threading.Event()
    src = SimSource(params)
    count = {"n": 0}

    def on_line(line):
        lines.append(line)
        if line.split(",")[2].strip() == str(params.f_min_mhz * 1_000_000):
            count["n"] += 1
            if count["n"] > sweeps:
                done.set()

    src.start(on_line, lambda: None)
    done.wait(10)
    src.stop()
    return lines


def test_parse_line():
    rec = parse_line("2026-12-11, 09:51:02.123456, 2400000000, 2405000000, 1000000.00, 20, -70.1, -71.5, -69.9, -72.0, -70.0\n")
    assert rec[0] == 2_400_000_000 and rec[2] == 1e6 and rec[3].size == 5
    assert parse_line("# comment") is None
    assert parse_line("garbage") is None


def test_assembles_full_sweeps_from_interleaved_lines():
    p = SweepParams(f_min_mhz=2400, f_max_mhz=2500, bin_width_hz=1_000_000)
    asm = SweepAssembler()
    sweeps = [s for s in (asm.feed(l) for l in _collect_sim_lines(p)) if s]
    assert len(sweeps) >= 2
    s = sweeps[-1]
    assert s.start_hz == 2.4e9
    assert abs(s.power_db.size * s.bin_hz - 100e6) < 1e3   # sim mimics hackrf_sweep FFT sizing
    assert not np.isnan(s.power_db).any()


def test_retune_resets_grid():
    asm = SweepAssembler()
    out = [asm.feed(l) for l in _collect_sim_lines(SweepParams(f_min_mhz=100, f_max_mhz=200))]
    out += [asm.feed(l) for l in _collect_sim_lines(SweepParams(f_min_mhz=900, f_max_mhz=940, bin_width_hz=100_000))]
    last = [s for s in out if s][-1]
    assert last.start_hz == 900e6 and abs(last.power_db.size * last.bin_hz - 40e6) < 1e3


def test_pool_max_keeps_peaks():
    x = np.full(10_000, -80, dtype=np.float32)
    x[1234] = -20
    y, f = pool_max(x, 1000)
    assert f == 10 and y.size == 1000 and y.max() == -20


def test_params_snap_to_hardware_steps():
    p = SweepParams.from_dict({"f_min_mhz": 100, "f_max_mhz": 200, "lna_db": 35, "vga_db": 21, "bin_width_hz": 10})
    assert p.lna_db == 32 and p.vga_db in (20, 22) and p.bin_width_hz == 2445


def _line(lo_mhz, bin_hz=1_000_000):
    n = 5_000_000 // bin_hz
    return f"2026-12-11, 11:10:31.0, {lo_mhz * 1_000_000}, {(lo_mhz + 5) * 1_000_000}, {bin_hz}.00, 20, " + ", ".join(["-70"] * n)


def test_leftover_lines_from_previous_setting_do_not_block_assembly():
    sweep = [100, 110, 105, 115]
    for leftovers in ([_line(11), _line(6)],                       # same bin width, other range
                      [_line(11, 500_000), _line(6, 500_000)]):    # other bin width
        asm = SweepAssembler()
        out = [asm.feed(l) for l in leftovers + [_line(f) for f in sweep * 4]]
        last = [s for s in out if s][-1]
        assert last.start_hz == 100e6 and last.power_db.size == 20 and not np.isnan(last.power_db).any()


def test_recording_remembers_its_gain(tmp_path):
    rec = Recorder(tmp_path)
    path = rec.start("88-108MHz", (24, 18, 1))
    rec.write(_line(88) + "\n")
    rec.stop()
    assert ReplaySource(path).gain == (24, 18, 1)
