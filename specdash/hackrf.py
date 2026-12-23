"""HackRF command and control: tool discovery, preflight checks, sweep parameters.

Lessons carried over from the ADS-B tracker:
  * Run natively on Windows. No usbipd / WSL hop, no admin rights.
  * Detect the failure states that bit us before (device still attached to WSL,
    another app holding the radio, no device) and say exactly how to fix each one.
  * Readiness is checked, never assumed with a fixed sleep.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"
HACKRF_USB_ID = "1d50:6089"

# hackrf_sweep limits
F_MIN_LIMIT_MHZ = 0
F_MAX_LIMIT_MHZ = 7250
BIN_MIN_HZ = 2445
BIN_MAX_HZ = 5_000_000


@dataclass
class SweepParams:
    f_min_mhz: int = 1
    f_max_mhz: int = 6000
    bin_width_hz: int = 1_000_000
    lna_db: int = 32
    vga_db: int = 20
    amp: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "SweepParams":
        p = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        p.validate()
        return p

    def validate(self) -> None:
        """Clamp and snap to what the hardware accepts; raise on nonsense."""
        self.f_min_mhz = int(round(float(self.f_min_mhz)))
        self.f_max_mhz = int(round(float(self.f_max_mhz)))
        if not (F_MIN_LIMIT_MHZ <= self.f_min_mhz < self.f_max_mhz <= F_MAX_LIMIT_MHZ):
            raise ValueError(
                f"Frequency range must satisfy {F_MIN_LIMIT_MHZ} <= min < max <= {F_MAX_LIMIT_MHZ} MHz"
            )
        self.bin_width_hz = int(min(max(int(self.bin_width_hz), BIN_MIN_HZ), BIN_MAX_HZ))
        # LNA (IF) gain: 0-40 dB in 8 dB steps. VGA (baseband) gain: 0-62 dB in 2 dB steps.
        self.lna_db = int(min(max(round(int(self.lna_db) / 8) * 8, 0), 40))
        self.vga_db = int(min(max(round(int(self.vga_db) / 2) * 2, 0), 62))
        self.amp = bool(self.amp)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- tools

def _candidate_dirs(configured: str) -> list[Path]:
    dirs: list[Path] = []
    if configured:
        dirs.append(Path(os.path.expandvars(os.path.expanduser(configured))))
    home = Path.home()
    if IS_WINDOWS:
        # radioconda / miniforge ship hackrf tools natively for Windows
        for base in ("radioconda", "miniforge3", "mambaforge", "anaconda3", "miniconda3"):
            dirs.append(home / base / "Library" / "bin")
        dirs.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "PothosSDR" / "bin")
    else:
        dirs += [home / "radioconda" / "bin", Path("/usr/local/bin"), Path("/usr/bin")]
    return dirs


def find_tool(name: str, configured_dir: str = "") -> str | None:
    exe = name + (".exe" if IS_WINDOWS else "")
    # An explicitly configured directory wins over PATH.
    if configured_dir:
        p = _candidate_dirs(configured_dir)[0] / exe
        if p.is_file():
            return str(p)
    found = shutil.which(name)
    if found:
        return found
    for d in _candidate_dirs(""):
        p = d / exe
        if p.is_file():
            return str(p)
    return None


def build_sweep_command(tool: str, params: SweepParams, serial: str = "") -> list[str]:
    cmd = [
        tool,
        "-f", f"{params.f_min_mhz}:{params.f_max_mhz}",
        "-w", str(params.bin_width_hz),
        "-l", str(params.lna_db),
        "-g", str(params.vga_db),
        "-a", "1" if params.amp else "0",
    ]
    if serial:
        cmd += ["-d", serial]
    return cmd


# ------------------------------------------------------------------------ preflight

@dataclass
class Preflight:
    ok: bool = False
    sweep_tool: str | None = None
    info_tool: str | None = None
    serials: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def report(self) -> str:
        lines = []
        lines.append(f"hackrf_sweep : {self.sweep_tool or 'NOT FOUND'}")
        lines.append(f"hackrf_info  : {self.info_tool or 'NOT FOUND'}")
        lines.append(f"HackRF(s)    : {', '.join(self.serials) if self.serials else 'none detected'}")
        for n in self.notes:
            lines.append(f"[i] {n}")
        for p in self.problems:
            lines.append(f"[!] {p}")
        lines.append("[+] Preflight OK" if self.ok else "[x] Preflight FAILED")
        return "\n".join(lines)


def _usbipd_attached_busid() -> str | None:
    """The ADS-B stack leaves the HackRF attached to WSL. Windows can't see it then."""
    if not IS_WINDOWS or not shutil.which("usbipd"):
        return None
    try:
        out = subprocess.run(["usbipd", "list"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    for line in out.splitlines():
        if HACKRF_USB_ID in line and "Attached" in line:
            return line.split()[0]
    return None


def run_preflight(tools_dir: str = "", serial: str = "") -> Preflight:
    pf = Preflight()
    pf.sweep_tool = find_tool("hackrf_sweep", tools_dir)
    pf.info_tool = find_tool("hackrf_info", tools_dir)

    if not pf.sweep_tool:
        pf.problems.append(
            "hackrf_sweep.exe not found. It comes with radioconda (in radioconda\\Library\\bin): "
            "https://github.com/ryanvolz/radioconda/releases . Already installed somewhere else? Set "
            "\"hackrf_tools_dir\" in config.local.json to the folder that contains hackrf_sweep.exe."
        )
        return pf

    busid = _usbipd_attached_busid()
    if busid:
        pf.problems.append(
            f"HackRF is still attached to WSL (busid {busid}), probably from the ADS-B stack. "
            f"Release it with:  usbipd detach --busid {busid}"
        )
        return pf

    if not pf.info_tool:
        pf.notes.append("hackrf_info not found; skipping device probe. hackrf_sweep will report errors.")
        pf.ok = True
        return pf

    try:
        res = subprocess.run([pf.info_tool], capture_output=True, text=True, timeout=10)
        text = (res.stdout or "") + (res.stderr or "")
    except subprocess.TimeoutExpired:
        pf.problems.append("hackrf_info timed out: the HackRF isn't answering. Unplug it, plug it back in, and retry.")
        return pf
    except OSError as e:
        pf.problems.append(f"hackrf_info couldn't run ({e}). Its DLLs may be missing: reinstall radioconda, "
                           "or point \"hackrf_tools_dir\" in config.local.json at a complete HackRF tools folder.")
        return pf

    pf.serials = re.findall(r"Serial number:\s*(?:0x)?([0-9a-fA-F]+)", text)
    low = text.lower()
    if "busy" in low:
        pf.problems.append(
            "HackRF is busy: another program has it open (SDR++, SDR#, GQRX, a leftover hackrf_sweep). "
            "Close it and retry."
        )
    elif "no hackrf boards found" in low or not pf.serials:
        pf.problems.append(
            "No HackRF found. In order: (1) is it plugged in? The USB light should be on. "
            "(2) Try another cable or port; some cables only carry power. "
            "(3) Windows needs the WinUSB driver for it: if SDR++ can't see it either, install the driver with "
            "Zadig (zadig.akeo.ie: Options > List All Devices > HackRF One > WinUSB > Install Driver). "
            "(4) If you use usbipd/WSL, it may still be attached there:  usbipd detach --busid <id>"
        )
    elif "access" in low and ("denied" in low or "libusb_error_access" in low):
        pf.problems.append(
            "Windows denied access to the HackRF. Another program has it open, or its driver isn't WinUSB. "
            "Close other SDR software; if that doesn't help, reinstall the WinUSB driver with Zadig."
        )
    elif serial and not any(s.lower().endswith(serial.lower().removeprefix("0x")) for s in pf.serials):
        pf.problems.append(f"Configured serial {serial} not among detected devices.")
    else:
        pf.ok = True
        m = re.search(r"Firmware Version:\s*(\S+)", text)
        if m:
            fw = m.group(1)
            pf.notes.append(f"Firmware {fw}")
            y = re.match(r"(\d{4})\.", fw)
            if y and int(y.group(1)) < 2018:
                pf.notes.append("This firmware is old; if sweeping fails, update it (hackrf_spiflash) to the "
                                "release matching your hackrf tools: https://github.com/greatscottgadgets/hackrf/releases")
    return pf


# ------------------------------------------------------------ child process hygiene

_job_handle = None


def bind_child_lifetime(proc: subprocess.Popen) -> None:
    """Make the OS kill hackrf_sweep if this Python process dies for any reason.

    An orphaned hackrf_sweep keeps the radio open and blocks the next session, the
    same class of 'stale ownership' problem as the stale usbipd attachment.
    Windows: Job Object with KILL_ON_JOB_CLOSE. Linux: handled via preexec PDEATHSIG.
    """
    global _job_handle
    if not IS_WINDOWS:
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class EXTENDED(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BASIC),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        if _job_handle is None:
            job = k32.CreateJobObjectW(None, None)
            info = EXTENDED()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            _job_handle = job
        k32.AssignProcessToJobObject(_job_handle, wintypes.HANDLE(int(proc._handle)))
    except Exception:
        pass  # best effort; the run.ps1 stale-process sweep is the backstop


def stop_child(proc: subprocess.Popen) -> None:
    """Ask a HackRF tool to stop so it releases the radio; kill it if it won't."""
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.CTRL_BREAK_EVENT if IS_WINDOWS else signal.SIGINT)
        proc.wait(timeout=3)
    except Exception:
        pass
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=3)
        except Exception:
            pass


def popen_kwargs() -> dict:
    """Spawn options so we can stop hackrf_sweep cleanly (it then releases the radio)."""
    if IS_WINDOWS:
        # Own process group: our Ctrl+C doesn't hit it, and we can send it CTRL_BREAK.
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}

    def _pdeathsig():
        try:
            import ctypes
            import signal
            ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
        except Exception:
            pass

    return {"preexec_fn": _pdeathsig} if sys.platform.startswith("linux") else {}
