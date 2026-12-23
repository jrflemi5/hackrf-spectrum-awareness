# HackRF Spectrum Awareness

A live, browser-based spectrum dashboard for the **HackRF One** that tells you, in plain English, **what's on the air**: "FM radio station 101.3 FM", "Cell tower (PCS 1900 MHz)", "Aircraft transponders / ADS-B", "Electrical noise from nearby electronics". Every ID comes with a confidence level and the reasons behind it.

![FM band: every station identified, with the reasoning for the selected one](docs/img/fm-band.jpg)

Under the hood it's a full sweep analyzer: 1 MHz–6 GHz sweeps, live spectrum, waterfall, average and max-hold traces, drag-to-retune, record/replay, and a receiver-spur calibration. It was built and tuned against real captures from a HackRF in the Phoenix area.

| | |
|---|---|
| ![UHF TV band split into individual 6 MHz channels](docs/img/uhf-tv.jpg) | ![Electrical noise recognized and explained instead of mislabeled](docs/img/electrical-noise.jpg) |
| UHF TV band: adjacent stations separated on the 6 MHz channel grid | A noise comb from nearby electronics, called out as such |

```
 HackRF One ──USB──► hackrf_sweep.exe (native Windows, supervised child process)
                         │  text lines: date, time, hz_low, hz_high, bin_hz, n, dB...
                         ▼
              specdash (Python)
                SweepAssembler ── lines → full sweeps on a fixed grid
                SignalClassifier ─ average → floor → detect → track → identify
                Engine ────────── peak-preserving decimation, frame-rate cap, recorder
                FastAPI ───────── WebSocket (binary float32 frames) + REST control
                         │
                         ▼
              Browser: canvas spectrum + waterfall + "On the air" panel
```

Each data source (live HackRF, simulator, replay) emits the same `hackrf_sweep` text format. That means the simulator and replays run through exactly the code path the radio does.

## Try it without a HackRF

```powershell
.\setup.ps1
.\run.ps1 -Replay samples\fm-band-88-108MHz.csv.gz     # a real 15-second capture of the FM band
.\run.ps1 -Sim                                         # synthetic RF environment, any range
```

## How signals are identified

Every sweep, at full resolution:

1. **Average first.** Each `hackrf_sweep` bin is a single FFT, so per-sweep noise power is exponentially distributed: about ±6 dB of scatter, with a long upper tail. (This was measured on the real radio; a detector that looks at single sweeps sees ghosts everywhere.) Steady signals are therefore detected on a linear-power time average over about 1 s, or at least 8 sweeps.
2. **Noise floor.** A robust per-region floor. It takes the minimum over about ±100 MHz of neighbors, so a 100 MHz-wide 5G carrier can't raise its own floor and hide itself.
3. **Detect.** Steady signals need at least 6 dB above the floor on the average; the threshold rises automatically when fewer sweeps are averaged. Brief bursts need a single-sweep jump of 15 dB above both the floor and that bin's own average, which noise practically never produces. The outermost bins of each range are ignored because of a HackRF edge artifact.
4. **Track.** Detections are matched to known signals across sweeps. Each signal keeps a 20-second record of whether it was present, which gives its behavior: **always on**, **on and off**, or **brief bursts**. The pattern is judged on a separate ~0.2 s average, because the 1 s average lingers after a transmission ends. Full-span sweeps (about 1 per second) are too slow to judge it, so those signals say "zoom in". Hopping devices (smart meters at 915 MHz, Bluetooth, key fobs) are grouped per band instead of creating hundreds of one-off blips.
5. **Identify.** Candidates from the frequency guide are scored on three clues:
   - **Where it is:** the frequency allocation
   - **How wide it is:** the measured width against what that service uses. A 6 MHz block in 470–608 MHz is a TV station; a 20 MHz burst at 2.4 GHz is Wi-Fi, a 1 MHz one is Bluetooth
   - **How it behaves:** a cell tower is always on; air traffic control is brief bursts

   The best match wins. Confidence (High, Medium or Low) reflects how many clues agree, and every clue is shown as a "Why we think so" reason.

Special cases worth knowing:

- **A signal in a GPS band raises a "possible interference" alert** once it has been confirmed over several sightings. If the receiver background hasn't been learned yet, a weak signal, or a steady one that was there from the start of the sweep, is listed as a *Possible receiver spur* instead, because the HackRF's own spurs look exactly like that. One that appears later, or comes and goes, still raises the alert. Real GPS signals sit below the noise floor, so a visible signal there is interference, a faulty device, a jammer, or the radio's own spur (see below).
- **Local frequencies** (for example, Gateway tower on 119.9 MHz) get their real names when you zoom in far enough to resolve them.
- **Electrical noise is called out as such.** A row of evenly spaced peaks under a wide hump is the fingerprint of switching power supplies, LED drivers, chargers and computer clocks, so the panel says "Electrical noise from nearby electronics" rather than inventing a transmitter. On this setup there are two such humps, at 228–250 and 262–280 MHz, with peaks every ~588 kHz. They come in through the antenna and scale linearly with gain, so they're real RF from something nearby, not receiver overload. Peaks that sit on a band's own channel grid (FM's 200 kHz, TV's 6 MHz) are never treated as a comb. Each comb peak has to be resolved, so this needs a zoomed-in view, about 100 kHz bins or finer.
- **The wrong width rules a service out.** A 200 kHz peak in the TV band is listed as a narrow signal, not a station, and energy much wider than any one signal is listed as *Broad activity*.
- **Signals the guide doesn't know** are listed as *Unidentified* instead of guessed.
- **In wide views** (1 MHz bins), narrow signals blur together, and the panel tells you so. Click a signal, then **Zoom in**: the narrower view measures its width and the ID gets sharper.

### Receiver background (spur) calibration

Every SDR has internal spurs: steady, narrow peaks from its own clocks and mixers that look exactly like weak always-on transmitters. On this HackRF, a full-span sweep shows a row of them at about 11–12 dB (around 1415–1505, 2011–2066, 4020–4081 and 5025–5090 MHz). To filter them:

1. Choose the range you care about.
2. In the **On the air** panel, click **Learn background…**, unscrew the antenna (or fit a 50 Ω terminator), and click **Start**.
3. After about 10 seconds, reconnect the antenna.

Anything that showed up with the antenna off is saved as a spur for that exact range, bin width and gain (in `calibration\`), and is ignored from then on unless something is at least 6 dB stronger than the spur. Repeat for each range and gain setting you use regularly.

The guide is an editable file: `specdash/knowledge/us_frequency_guide.json` (US allocations plus a `local` section for Phoenix-area frequencies). Add an entry and it's used on the next start.

The classifier is rule-based on purpose. Every ID can be explained, and it gives a labeled baseline that the planned IQ-based classifier (Phase 4) can be measured against.

## Lessons from the ADS-B tracker, applied

This is the second project in the series, after [hackrf-adsb-tracker](https://github.com/jrflemi5/hackrf-adsb-tracker). Its pain points shaped how this one drives the radio:

| ADS-B tracker pain point | How this project handles it |
|---|---|
| usbipd + WSL2 hop, admin PowerShell, firewall rules | Runs natively on Windows using the `hackrf_sweep.exe` that ships with radioconda. No WSL, no usbipd, no admin |
| Stale usbipd attachment left the HackRF invisible to Windows | `run.ps1` and the preflight check detect the WSL attachment and detach it, or print the exact command |
| SDR++ or another app holding the radio | The preflight check spots "busy" and tells you to close the other app. At runtime, the error appears in a banner in the UI |
| Fixed `Start-Sleep` waits hoping things were ready | Readiness is checked: the browser opens only once the server accepts connections, and the state stays `starting` until the first real data arrives |
| readsb in its own console, closed by hand | `hackrf_sweep` is a supervised child process: stopped cleanly on exit, killed by the OS if Python dies (Windows Job Object), never orphaned holding the radio |
| A USB hiccup meant noticing and restarting by hand | A stall watchdog restarts the sweep after 5 s of silence, with exponential backoff on repeated failures |
| Errors scrolled past in a console | The last stderr lines and a plain-English hint show up in the UI banner |
| Device serial in notes, kept out of git | `config.local.json` (gitignored) holds the serial and local paths |

## Requirements

- Windows 10/11
- [radioconda](https://github.com/ryanvolz/radioconda). It provides Python plus `hackrf_sweep.exe` and `hackrf_info.exe` in `radioconda\Library\bin`. If SDR++ can open your HackRF, the USB driver is already fine.
- HackRF One and a wideband antenna. The stock telescoping antenna works; a discone or log-periodic is much better for full-range sweeps.

## Setup (once)

```powershell
cd hackrf-spectrum-awareness
.\setup.ps1
```

This creates `.venv`, installs FastAPI, uvicorn and numpy, creates `config.local.json`, and runs a hardware check. Every step that can fail explains why and how to fix it. If PowerShell refuses to run the script at all, see the first two rows of [Troubleshooting](#troubleshooting).

## Run

```powershell
.\run.ps1                 # live HackRF
.\run.ps1 -Sim            # simulator: no hardware needed (includes a periodic GPS L1 interference event)
.\run.ps1 -Record         # start recording immediately
.\run.ps1 -Replay recordings\sweep_20261211_100305_2400-2500MHz.csv.gz -Speed 4
.\run.ps1 -Check         # diagnose startup problems without starting anything
```

The dashboard opens at <http://127.0.0.1:8050>. Press Ctrl+C in the console to stop; the radio is released cleanly.

### Using the dashboard

- **On the air** (right panel) lists everything identified, grouped by category: broadcast, cellular, aviation, Wi-Fi and gadgets, and so on. The list is steadied on purpose: weak signals appear after a few seconds, a signal that stops stays in place marked *quiet now* for 30 seconds, and three or more with the same name fold into one row (click to open it). Alerts show immediately. Click the category chips at the top to show only those categories in the list and on the plot. Click a signal to see what it is, why the dashboard thinks so, and how it was measured, and to **Zoom in** on it. Alerts appear at the top in red.
- **Signal labels** on the spectrum mark the strongest signals. Hover anywhere to see what's there.
- **Presets** cover common bands (FM, TV, aircraft VHF, NOAA weather, key fobs, ISM 433/915, ADS-B, GNSS L1/L2/L5, 2.4 and 5 GHz). Choose one, then **Apply & retune**.
- **Drag across the spectrum** to select a range, then click **Sweep selection**. The bin width is chosen automatically to give about 1,000–4,000 bins.
- **Hover** to read frequency, live/avg/max dB and the band name.
- Keys: `Space` pauses the waterfall, `A` auto-scales, `R` resets the traces, `Esc` clears the selection.
- **Listen** plays live audio in the browser:
  - **NOAA Weather Radio** (around 162.5 MHz). It measures all seven NOAA channels and picks the strongest; you can also choose one.
  - **FM stations**, in stereo. Type a frequency, step through the stations the last sweep found with ◀ ▶, or click **Listen** on a station in the list. Station name, call sign, and the song title and artist come from RDS, the data channel stations send next to the audio. Not every station sends titles.
  - **What's playing on every station** tours the FM stations the sweep found, reading up to eight neighbors at a time, and keeps a board of every station's latest song. A round takes a few minutes. Songs are logged to `logs\fm_songs.csv`. Choose the **FM broadcast** preset and let it sweep for about 15 seconds first. It keeps running with the page closed, until you stop it.

  The HackRF can only do one job at a time, so the sweep pauses while you listen and resumes when you stop, retune, or close the page.
- **Record** writes the raw `hackrf_sweep` lines, gzip-compressed, to `recordings\`. A full-span recording is roughly 30 KB per sweep, so record clips, not whole days, until Phase 3 adds decimated survey logging.

### Notes on the numbers

- **Power is relative dB, not dBm.** Use it to compare against a baseline. Absolute readings need a calibration step.
- `hackrf_sweep` tunes in 20 MHz steps, so the upper edge rounds up (for example, 1560–1590 sweeps 1560–1600).
- The actual bin width is set by `hackrf_sweep`'s FFT size (for example, a 1 MHz request becomes about 833 kHz). The RBW pill shows the real value.
- With a full 1–6000 MHz sweep, expect about 1 sweep per second. Narrow spans run at 30–40 sweeps per second.
- Strong local signals (FM, cell towers) can overload the 8-bit ADC and create false images. Lower the LNA gain and leave the RF amp off unless a signal is weak.

## Configuration

`config.default.json` is committed. Put machine-specific overrides in `config.local.json`:

```json
{
  "serial": "",
  "hackrf_tools_dir": "%USERPROFILE%\\radioconda\\Library\\bin",
  "sweep": { "f_min_mhz": 1, "f_max_mhz": 6000, "bin_width_hz": 1000000, "lna_db": 32, "vga_db": 20 }
}
```

`serial` pins a specific HackRF; a suffix of the number `hackrf_info` prints is enough. `sweep` sets the range and gains used at startup.

## Troubleshooting

**First step for any startup problem:** run `.\run.ps1 -Check`. It tests everything in order (Python environment, packages, port, other SDR programs, WSL attachment, HackRF tools, the device itself) without starting anything. It reports every problem it finds, each with the fix.

| Symptom | Cause | Fix |
|---|---|---|
| `running scripts is disabled on this system` | PowerShell's execution policy | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again |
| `... is not digitally signed` | Windows marks files downloaded as a ZIP as "from the internet" | In the project folder: `Get-ChildItem -Recurse -Filter *.ps1 \| Unblock-File` |
| `No usable Python found` | No Python 3.9+, or only the Microsoft Store shortcut | Install [radioconda](https://github.com/ryanvolz/radioconda/releases) (it also ships the HackRF tools), open a new PowerShell window, then run `.\setup.ps1` |
| `Installing the Python packages failed` | Usually no internet, or a proxy/VPN blocking pypi.org | Setup prints pip's own error. On a work network try from home, or set `$env:HTTPS_PROXY` |
| `The Python environment in .venv is broken` | The Python it was built from was moved or removed | `Remove-Item .venv -Recurse -Force; .\setup.ps1` |
| `hackrf_sweep.exe not found` | radioconda not installed, or in another folder | Install radioconda, or set `hackrf_tools_dir` in `config.local.json` |
| `No HackRF found` | Not plugged in, a charge-only cable, or no WinUSB driver | Check the USB light and try another cable or port. If SDR++ can't see it either, install the WinUSB driver with [Zadig](https://zadig.akeo.ie) (Options › List All Devices › HackRF One › WinUSB) |
| `HackRF is busy` / `SDR++ is running` | Only one program can use the HackRF at a time | Close SDR++, SDR#, GQRX, etc. `run.ps1` stops leftover `hackrf_sweep` processes itself |
| `attached to WSL` | usbipd (for example, the ADS-B tracker) still has it | `run.ps1` detaches it. If that fails: `usbipd detach --busid <id>` in an Admin window, or unplug and replug |
| `Port 8050 is already in use` | Another program, or the dashboard in another window | If the dashboard is already running, `run.ps1` just opens it. Otherwise `.\run.ps1 -Port 8051` |
| `Windows refused access` to the port | Hyper-V/WSL reserves some port ranges | `.\run.ps1 -Port 8765` |
| Banner: `No data … restarting` | USB stall | The watchdog restarts it. If it keeps happening, avoid unpowered hubs and use a rear USB port |
| Banner: `firmware too old for sweep mode` | Very old HackRF firmware | Update with `hackrf_spiflash` using the [matching release](https://github.com/greatscottgadgets/hackrf/releases) |
| Lots of weak "always on" signals | The HackRF's own internal spurs | Use **Learn background…** in the On the air panel (antenna off, about 10 s) |

Still stuck? Open an issue and include the output of `.\run.ps1 -Check`.

## Development

```powershell
.venv\Scripts\python -m pip install pytest
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts\evaluate.py                  # run every capture through the classifier, show what changed
.venv\Scripts\python scripts\evaluate.py --save-baseline  # accept the current results
```

```
specdash/
  hackrf.py      tool discovery, preflight, parameter validation, child-process hygiene
  sources.py     HackRFSweepSource (supervisor), SimSource, ReplaySource
  assembler.py   hackrf_sweep lines → full sweeps
  listen.py      Listen mode: raw IQ capture, NOAA Weather Radio receiver, audio streaming
  fm.py          broadcast FM receiver (stereo)
  band.py        now-playing board: tours the FM stations reading their RDS, song log
  rds.py         RDS decoder: station name, radio text, song title and artist
  dsp.py         filters shared by the receivers
  engine.py      decimation, frame pacing, recorder, fan-out to WebSocket clients
  classify.py    noise floor, detection, tracking, plain-language identification, /api/spectrum summary
  knowledge/     us_frequency_guide.json: the editable frequency guide
  server.py      FastAPI app
web/             index.html, app.js (canvas rendering, On the air panel), airlist.js (keeps that panel steady), style.css
scripts/         common.ps1: shared checks and plain-English error reporting for setup.ps1 / run.ps1
```

## Roadmap

1. **MVP (this):** sweep → live spectrum and waterfall, plain-language signal identification, record/replay
2. **Baseline and anomalies:** per-bin noise-floor model, threshold alerts, SQLite event log
3. **Survey mode:** 24-hour occupancy heatmap by hour of day, decimated long-term logging, static replay demo for the portfolio site
4. **Cue-and-dwell:** an anomaly pauses the sweep, `hackrf_transfer` captures IQ at that frequency, then sweeping resumes. Modulation-level classification (AM/FM/digital) on the IQ, handing off to the GPS interference detector

## License

MIT. See [LICENSE](LICENSE).
