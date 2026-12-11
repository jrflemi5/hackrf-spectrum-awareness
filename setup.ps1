# setup.ps1
# One-time setup: finds Python, creates .venv, installs dependencies, checks the HackRF.
# Normal PowerShell is fine; no Administrator rights needed.
#
#   .\setup.ps1                                  # auto-detect Python (radioconda first)
#   .\setup.ps1 -Python C:\path\to\python.exe    # use a specific Python

param([string]$Python = "")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
. "$PSScriptRoot\scripts\common.ps1"

Write-Host "Setting up HackRF Spectrum Awareness in $PSScriptRoot" -ForegroundColor Cyan
Write-Host ""

# ---------------------------------------------------------------- 1. find Python 3.9+
function Get-PythonVersion([string]$Exe) {
    if (-not $Exe) { return $null }
    # The Microsoft Store "python.exe" is a stub that opens the Store instead of running Python
    if ($Exe -match "WindowsApps") { return $null }
    $r = Invoke-Native $Exe @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")
    if ($r.Code -ne 0) { return $null }
    $v = ($r.Out -split "`n" | Select-Object -Last 1).Trim()
    if ($v -match '^\d+\.\d+$') { return [version]$v }
    return $null
}

$candidates = @()
if ($Python) {
    if (-not (Test-Path $Python)) {
        Report-Problem "The Python you passed doesn't exist: $Python" @("Check the path, or leave -Python off to auto-detect.")
    }
    $candidates += $Python
}
$candidates += "$env:USERPROFILE\radioconda\python.exe"
$candidates += "$env:USERPROFILE\miniforge3\python.exe"
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    $r = Invoke-Native "py" @("-3", "-c", "import sys; print(sys.executable)")
    if ($r.Code -eq 0) { $candidates += ($r.Out -split "`n" | Select-Object -Last 1).Trim() }
}
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if ($pyCmd) { $candidates += $pyCmd.Source }

$chosen = $null
$tooOld = @()
foreach ($c in $candidates) {
    $v = Get-PythonVersion $c
    if (-not $v) { continue }
    if ($v -ge [version]"3.9") { $chosen = $c; $chosenVer = $v; break }
    $tooOld += "$c ($v)"
}

if (-not $chosen) {
    $fix = @(
        "Install radioconda (recommended: it includes Python AND the HackRF tools for Windows):",
        "  https://github.com/ryanvolz/radioconda/releases  (install for 'Just me', default location)",
        "Or install Python 3.9+ from python.org and tick 'Add python.exe to PATH'.",
        "Then open a NEW PowerShell window and run .\setup.ps1 again.")
    if ($tooOld.Count -gt 0) { $fix = @("Found only old Python versions: $($tooOld -join '; '). Version 3.9 or newer is needed.") + $fix }
    if ($pyCmd -and $pyCmd.Source -match "WindowsApps") {
        $fix += "Note: the 'python' on your PATH is the Microsoft Store shortcut, not a real Python. You can turn it off in Settings > Apps > Advanced app settings > App execution aliases."
    }
    Report-Problem "No usable Python found." $fix
}
Report-Ok "Python $chosenVer at $chosen"

# ---------------------------------------------------------------- 2. virtual environment
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    $r = Invoke-Native $venvPy @("-c", "import sys")
    if ($r.Code -ne 0) {
        Write-Host "[*] The existing .venv is broken (its base Python moved or was removed). Rebuilding it..."
        try { Remove-Item (Join-Path $PSScriptRoot ".venv") -Recurse -Force } catch {
            Report-Problem "Couldn't delete the broken .venv folder: $($_.Exception.Message)" @(
                "Close any program using it (another PowerShell window running the dashboard, VS Code's Python terminal), then delete the .venv folder and run .\setup.ps1 again.")
        }
    }
}
if (-not (Test-Path $venvPy)) {
    Write-Host "[*] Creating the Python environment (.venv)..."
    $r = Invoke-Native $chosen @("-m", "venv", (Join-Path $PSScriptRoot ".venv"))
    if ($r.Code -ne 0 -or -not (Test-Path $venvPy)) {
        Report-Problem "Couldn't create the Python environment." @(
            "Python said: $(($r.Out -split "`n" | Select-Object -Last 2) -join ' ')",
            "If the project is in a OneDrive folder that's still syncing, wait for the sync or move the project to a non-synced folder such as C:\sdr.",
            "Try a different Python:  .\setup.ps1 -Python C:\path\to\python.exe")
    }
}
Report-Ok "Python environment (.venv)"

# ---------------------------------------------------------------- 3. dependencies
Write-Host "[*] Installing dependencies (first time takes a minute)..."
$r = Invoke-Native $venvPy @("-m", "pip", "install", "--disable-pip-version-check", "--quiet", "-r", "requirements.txt")
if ($r.Code -ne 0) {
    $tail = ($r.Out -split "`n" | Where-Object { $_.Trim() } | Select-Object -Last 4) -join "`n        "
    $fix = @("pip said:`n        $tail")
    if ($r.Out -match "(?i)(proxy|SSL|certificate|connection|timed out|Temporary failure|getaddrinfo|Max retries)") {
        $fix += "This looks like a network problem. pip needs internet access to pypi.org."
        $fix += "On a work network or VPN, try from home, or set your proxy:  `$env:HTTPS_PROXY = 'http://proxy:port'"
    } elseif ($r.Out -match "(?i)(permission|access is denied|being used by another process)") {
        $fix += "A file is locked. Close other windows running the dashboard (or antivirus scanning .venv) and try again."
    } else {
        $fix += "Run it yourself to see the full error:  .\.venv\Scripts\python -m pip install -r requirements.txt"
    }
    Report-Problem "Installing the Python packages failed." $fix
}
Report-Ok "Dependencies installed"

# ---------------------------------------------------------------- 4. local config (stays out of git)
if (-not (Test-Path "config.local.json")) {
    Copy-Item "config.local.example.json" "config.local.json"
    Report-Ok "Created config.local.json (edit it to pin a HackRF serial or a tools path)"
}

# ---------------------------------------------------------------- 5. hardware check (not fatal)
Write-Host ""
Write-Host "HackRF check:"
$r = Invoke-Native $venvPy @("-m", "specdash", "--preflight") -Passthru
Write-Host ""
if ($r.Code -ne 0) {
    Write-Host "[!] Setup finished, but the HackRF check failed (see [!] above). Fix that, then run .\run.ps1" -ForegroundColor Yellow
    Write-Host "    You can use the dashboard without the radio right now:"
    Write-Host "      .\run.ps1 -Sim"
    Write-Host "      .\run.ps1 -Replay samples\fm-band-88-108MHz.csv.gz"
    exit 0
}
Write-Host "[+] Setup complete. Start the dashboard with:  .\run.ps1" -ForegroundColor Green
