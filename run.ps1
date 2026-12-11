# run.ps1
# Starts the Spectrum Awareness Dashboard and opens it in your browser.
#
#   .\run.ps1                       # live HackRF
#   .\run.ps1 -Sim                  # built-in RF simulator, no hardware
#   .\run.ps1 -Replay recordings\sweep_....csv.gz [-Speed 4]
#   .\run.ps1 -Record               # start recording immediately
#   .\run.ps1 -Port 8051

param(
    [switch]$Sim,
    [string]$Replay = "",
    [double]$Speed = 1.0,
    [switch]$Record,
    [int]$Port = 0,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPy = ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Error "Virtual environment not found. Run .\setup.ps1 first."
    exit 1
}

$live = -not $Sim -and -not $Replay
if ($live) {
    # Lesson from the ADS-B stack: stale state from a previous session blocks the radio.
    # 1) A leftover hackrf_sweep (crashed session) still holds the device.
    $stale = Get-Process hackrf_sweep -ErrorAction SilentlyContinue
    if ($stale) {
        Write-Host "[*] Stopping leftover hackrf_sweep (PID $($stale.Id -join ', ')) that still holds the radio..."
        $stale | Stop-Process -Force
        Start-Sleep -Milliseconds 500
    }
    # 2) The HackRF is still attached to WSL from the ADS-B tracker.
    if (Get-Command usbipd -ErrorAction SilentlyContinue) {
        $line = (usbipd list 2>$null | Select-String "1d50:6089").Line
        if ($line -and $line -match "Attached") {
            $busid = ($line.Trim() -split '\s+')[0]
            Write-Host "[*] HackRF is attached to WSL (busid $busid). Detaching so Windows can use it..."
            usbipd detach --busid $busid 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) {
                Write-Error "Could not detach. Run in an Admin PowerShell:  usbipd detach --busid $busid"
                exit 1
            }
        }
    }
}

$pyArgs = @("-m", "specdash")
if ($Sim) { $pyArgs += "--sim" }
if ($Replay) { $pyArgs += @("--replay", $Replay, "--speed", $Speed) }
if ($Record) { $pyArgs += "--record" }
if ($Port -gt 0) { $pyArgs += @("--port", $Port) }
if ($NoBrowser) { $pyArgs += "--no-browser" }

& $venvPy @pyArgs
exit $LASTEXITCODE
