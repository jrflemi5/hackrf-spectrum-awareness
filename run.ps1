# run.ps1
# Starts the dashboard and opens it in your browser. Every check explains what's wrong and how to fix it.
#
#   .\run.ps1                       # live HackRF
#   .\run.ps1 -Sim                  # built-in RF simulator, no hardware
#   .\run.ps1 -Replay samples\fm-band-88-108MHz.csv.gz [-Speed 4]
#   .\run.ps1 -Record               # start recording immediately
#   .\run.ps1 -Port 8051            # use another port
#   .\run.ps1 -Check                # diagnose problems without starting anything

param(
    [switch]$Sim,
    [string]$Replay = "",
    [double]$Speed = 1.0,
    [switch]$Record,
    [int]$Port = 0,
    [switch]$NoBrowser,
    [switch]$Check
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
. "$PSScriptRoot\scripts\common.ps1"

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$live = (-not $Sim) -and (-not $Replay)
if ($Check) { Write-Host "Diagnosing setup (nothing will be started)..." -ForegroundColor Cyan; Write-Host "" }

# ---------------------------------------------------------------- 1. Python environment
$envOk = $false
if (-not (Test-Path $venvPy)) {
    Report-Problem "Setup hasn't been run yet (no .venv folder)." @(
        "Run .\setup.ps1 once. It creates the Python environment and installs the dependencies.")
} else {
    $r = Invoke-Native $venvPy @("-c", "import sys; print('%d.%d.%d' % sys.version_info[:3])")
    if ($r.Code -ne 0) {
        Report-Problem "The Python environment in .venv is broken." @(
            "This usually happens after the Python it was built from (radioconda, python.org) was moved, upgraded or uninstalled.",
            "Rebuild it:  Remove-Item .venv -Recurse -Force;  .\setup.ps1")
    } else {
        $pyVer = $r.Out.Trim()
        $r = Invoke-Native $venvPy @("-c", "import fastapi, uvicorn, numpy")
        if ($r.Code -ne 0) {
            $missing = ($r.Out -split "`n" | Select-Object -Last 1)
            Report-Problem "A required Python package is missing ($missing)." @(
                "Re-run .\setup.ps1 (it reinstalls everything in requirements.txt).",
                "If setup's install step fails, see its message: usually no internet, or a proxy/VPN blocking pip.")
        } else {
            Report-Ok "Python $pyVer with fastapi, uvicorn and numpy"
            $envOk = $true
        }
    }
}

# ---------------------------------------------------------------- 2. replay file
if ($Replay) {
    if (-not (Test-Path $Replay)) {
        Report-Problem "Replay file not found: $Replay" @(
            "Check the path. Recordings are saved in the recordings\ folder; a sample is in samples\.",
            "Example:  .\run.ps1 -Replay samples\fm-band-88-108MHz.csv.gz")
    } elseif ($Replay -notmatch '\.(csv|csv\.gz)$') {
        Report-Problem "Replay files must be .csv or .csv.gz recordings made by this dashboard: $Replay" @(
            "Raw IQ files (.cs8, .iq, .raw) are a different format and can't be replayed here.")
    } else {
        Report-Ok "Replay file $Replay"
    }
}

# ---------------------------------------------------------------- 3. port
$cfgPort = Get-ConfiguredPort $PSScriptRoot
if ($Port -gt 0) { $usePort = $Port } else { $usePort = $cfgPort }
$portState = Test-PortFree $usePort
if ($portState.Free) {
    Report-Ok "Port $usePort is free"
} else {
    if (Test-DashboardAt $usePort) {
        if ($Check) {
            Report-Ok "The dashboard is already running at http://127.0.0.1:$usePort/"
        } else {
            Write-Host "[*] The dashboard is already running at http://127.0.0.1:$usePort/ . Opening it." -ForegroundColor Cyan
            Write-Host "    To restart it, press Ctrl+C in the window where it's running, then run .\run.ps1 again."
            if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$usePort/" }
            exit 0
        }
    } else {
        Report-Problem "Port $usePort is already in use by $($portState.Owner)." @(
            "Start on another port:  .\run.ps1 -Port 8051",
            "Or close that program and try again.")
    }
}

# ---------------------------------------------------------------- 4. radio (live mode only)
if ($live) {
    # 4a. a leftover hackrf_sweep from a crashed session still holds the radio
    $stale = @(Get-Process -Name hackrf_sweep, hackrf_transfer -ErrorAction SilentlyContinue)
    if ($stale.Count -gt 0) {
        if ($Check) {
            Report-Problem "A leftover $($stale[0].ProcessName) (PID $($stale.Id -join ', ')) is holding the HackRF." @(
                ".\run.ps1 stops it automatically when you start the dashboard.")
        } else {
            Write-Host "[*] Stopping leftover $($stale[0].ProcessName) (PID $($stale.Id -join ', ')) that still holds the radio..."
            try {
                $stale | Stop-Process -Force -ErrorAction Stop
                Start-Sleep -Milliseconds 700
                Report-Ok "Leftover process stopped"
            } catch {
                Report-Problem "Couldn't stop the leftover $($stale[0].ProcessName) (PID $($stale.Id -join ', ')): $($_.Exception.Message)" @(
                    "It was probably started from an Administrator window. End it in Task Manager (Details tab), or run this once from an Administrator PowerShell.",
                    "Unplugging and replugging the HackRF also releases it.")
            }
        }
    }

    # 4b. other SDR programs that open the HackRF exclusively
    $sdrApps = @{ "sdrpp" = "SDR++"; "SDRSharp" = "SDR#"; "gqrx" = "GQRX"; "CubicSDR" = "CubicSDR";
                  "urh" = "Universal Radio Hacker"; "gnuradio-companion" = "GNU Radio Companion"; "inspectrum" = $null }
    foreach ($name in $sdrApps.Keys) {
        if (-not $sdrApps[$name]) { continue }
        $p = Get-Process -Name $name -ErrorAction SilentlyContinue
        if ($p) {
            Report-Problem "$($sdrApps[$name]) is running and has probably opened the HackRF (only one program can use it at a time)." @(
                "Close $($sdrApps[$name]), then run .\run.ps1 again.",
                "Or keep it open and use the simulator:  .\run.ps1 -Sim")
        }
    }

    # 4c. still attached to WSL (e.g. from the ADS-B tracker), so Windows can't see it
    $usbipd = Get-Command usbipd -ErrorAction SilentlyContinue
    if ($usbipd) {
        $r = Invoke-Native "usbipd" @("list")
        $line = ($r.Out -split "`n" | Where-Object { $_ -match "1d50:6089" } | Select-Object -First 1)
        if ($line -and $line -match "Attached") {
            $busid = ($line.Trim() -split '\s+')[0]
            if ($Check) {
                Report-Problem "The HackRF is attached to WSL (busid $busid), so Windows programs can't see it." @(
                    ".\run.ps1 detaches it automatically, or run:  usbipd detach --busid $busid")
            } else {
                Write-Host "[*] The HackRF is attached to WSL (busid $busid). Detaching it so Windows can use it..."
                $d = Invoke-Native "usbipd" @("detach", "--busid", $busid)
                if ($d.Code -ne 0) {
                    Report-Problem "Couldn't detach the HackRF from WSL: $($d.Out.Trim())" @(
                        "Run in an Administrator PowerShell:  usbipd detach --busid $busid",
                        "Or unplug the HackRF and plug it back in.")
                } else {
                    Start-Sleep -Seconds 1
                    Report-Ok "Detached from WSL"
                }
            }
        }
    }

    # 4d. tools and device (Python does the detailed probe and explains each failure)
    if (-not $envOk) {
        Write-Host "[i] Skipping the HackRF check until the Python environment above is fixed." -ForegroundColor DarkGray
    } else {
        Write-Host ""
        Write-Host "HackRF check:"
        $r = Invoke-Native $venvPy @("-m", "specdash", "--preflight") -Passthru
        if ($r.Code -ne 0) {
            Report-Problem "The HackRF check failed (details above)." @(
                "Fix the item marked [!] above, then run .\run.ps1 again.",
                "To use the dashboard without the radio:  .\run.ps1 -Sim   or   .\run.ps1 -Replay samples\fm-band-88-108MHz.csv.gz")
        }
    }
}

# ---------------------------------------------------------------- done checking
if ($Check) {
    Write-Host ""
    if ($script:Problems.Count -eq 0) {
        Write-Host "No problems found. Start with .\run.ps1" -ForegroundColor Green
        exit 0
    }
    Write-Host "$($script:Problems.Count) problem(s) found (see [x] above)." -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------- launch
$pyArgs = @("-m", "specdash")
if ($Sim) { $pyArgs += "--sim" }
if ($Replay) { $pyArgs += @("--replay", $Replay, "--speed", "$Speed") }
if ($Record) { $pyArgs += "--record" }
if ($Port -gt 0) { $pyArgs += @("--port", "$Port") }
if ($NoBrowser) { $pyArgs += "--no-browser" }
if ($live) { $pyArgs += "--skip-preflight" }   # already done above

Write-Host ""
& $venvPy @pyArgs
$code = $LASTEXITCODE
Explain-ExitCode $code
exit $code
