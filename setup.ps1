# setup.ps1
# One-time setup. Creates .venv, installs dependencies, checks the HackRF.
# Normal PowerShell is fine: no Administrator rights needed (unlike the ADS-B stack).
#
#   .\setup.ps1                     # auto-detect Python (radioconda first)
#   .\setup.ps1 -Python C:\path\to\python.exe

param([string]$Python = "")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Python([string]$exe) {
    if (-not $exe) { return $false }
    try {
        $v = & $exe -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $v) { return $false }
        $maj, $min = $v.Trim().Split(".") | ForEach-Object { [int]$_ }
        return ($maj -eq 3 -and $min -ge 9)
    } catch { return $false }
}

# --- Find a Python 3.9+ (skips the Microsoft Store stub, which prints nothing useful) ---
$candidates = @()
if ($Python) { $candidates += $Python }
$candidates += "$env:USERPROFILE\radioconda\python.exe"
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { $candidates += (& py -3 -c "import sys; print(sys.executable)" 2>$null) }
$pyPath = Get-Command python -ErrorAction SilentlyContinue
if ($pyPath) { $candidates += $pyPath.Source }

$chosen = $candidates | Where-Object { Test-Python $_ } | Select-Object -First 1
if (-not $chosen) {
    Write-Error "No Python 3.9+ found. Install radioconda (recommended, it also ships the HackRF tools) or pass -Python <path>."
    exit 1
}
Write-Host "[*] Using Python: $chosen"

# --- Virtual environment ---
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[*] Creating .venv ..."
    & $chosen -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Error "Failed to create virtual environment."; exit 1 }
}
$venvPy = ".venv\Scripts\python.exe"

Write-Host "[*] Installing dependencies ..."
& $venvPy -m pip install --quiet --upgrade pip
& $venvPy -m pip install --quiet -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Error "pip install failed."; exit 1 }

# --- Local config (serial, tool paths) stays out of git ---
if (-not (Test-Path "config.local.json")) {
    Copy-Item "config.local.example.json" "config.local.json"
    Write-Host "[*] Created config.local.json (edit it to pin a HackRF serial or tool path)."
}

# --- Hardware preflight ---
Write-Host ""
Write-Host "[*] HackRF preflight:"
& $venvPy -m specdash --preflight
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[!] Hardware check failed (see above). You can still run the simulator:  .\run.ps1 -Sim" -ForegroundColor Yellow
    exit 0
}
Write-Host ""
Write-Host "[+] Setup complete. Start the dashboard with:  .\run.ps1" -ForegroundColor Green
