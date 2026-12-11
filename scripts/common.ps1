# common.ps1: shared helpers for setup.ps1 and run.ps1 (dot-sourced; not meant to be run directly).
# Written for Windows PowerShell 5.1 and PowerShell 7.

$script:Problems = New-Object System.Collections.ArrayList

function Report-Ok([string]$Message) {
    Write-Host "[ok] $Message" -ForegroundColor Green
}

# In normal runs a problem stops the script with an explanation and the fix.
# In -Check mode problems are collected so every one gets reported.
function Report-Problem([string]$Title, [string[]]$Fix) {
    Write-Host ""
    Write-Host "[x] $Title" -ForegroundColor Red
    if ($Fix) {
        Write-Host "    How to fix:"
        foreach ($f in $Fix) { Write-Host "      - $f" }
    }
    $checkMode = (Get-Variable -Name Check -Scope Script -ErrorAction SilentlyContinue)
    if ($checkMode -and $checkMode.Value) {
        [void]$script:Problems.Add($Title)
        return
    }
    Write-Host ""
    Write-Host "    More help: the Troubleshooting section of README.md, or run  .\run.ps1 -Check" -ForegroundColor DarkGray
    exit 1
}

# Run a native program and capture its exit code and output WITHOUT tripping
# PowerShell 5.1's habit of turning any stderr output into a fatal error when
# $ErrorActionPreference is "Stop".
function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments = @(), [switch]$Passthru)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $out = @()
    $code = -1
    # If the program can't be launched at all, $LASTEXITCODE keeps the PREVIOUS
    # program's value; clear it so a failed launch can't look like success.
    $global:LASTEXITCODE = $null
    try {
        if ($Passthru) {
            # show the output live (Out-Host keeps it out of this function's return value)
            & $Exe @Arguments 2>&1 | ForEach-Object { "$_" } | Out-Host
            $code = $LASTEXITCODE
        } else {
            $out = & $Exe @Arguments 2>&1 | ForEach-Object { "$_" }
            $code = $LASTEXITCODE
        }
    } catch {
        $out = @("$($_.Exception.Message)")
        $code = -1
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($null -eq $code) { $code = -1 }
    return [pscustomobject]@{ Code = $code; Out = ($out -join "`n") }
}

function Get-ConfiguredPort([string]$Root) {
    $port = 8050
    foreach ($name in @("config.default.json", "config.local.json")) {
        $path = Join-Path $Root $name
        if (Test-Path $path) {
            try {
                $cfg = Get-Content $path -Raw | ConvertFrom-Json
                if ($cfg.server -and $cfg.server.port) { $port = [int]$cfg.server.port }
            } catch {
                Write-Host "[!] $name isn't valid JSON ($($_.Exception.Message)). Using port $port." -ForegroundColor Yellow
            }
        }
    }
    return $port
}

function Test-PortFree([int]$Port) {
    $listener = $null
    try {
        $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $Port)
        $listener.Start()
        return [pscustomobject]@{ Free = $true; Owner = "" }
    } catch {
        $owner = "another program"
        try {
            $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop | Select-Object -First 1
            if ($conn) {
                $proc = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
                if ($proc) { $owner = "$($proc.ProcessName) (PID $($proc.Id))" }
            }
        } catch { }
        return [pscustomobject]@{ Free = $false; Owner = $owner }
    } finally {
        if ($listener) { try { $listener.Stop() } catch { } }
    }
}

function Test-DashboardAt([int]$Port) {
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/status" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        return ($null -ne $r.state)
    } catch {
        return $false
    }
}

# Exit codes from python -m specdash (see specdash/__main__.py)
function Explain-ExitCode([int]$Code) {
    switch ($Code) {
        0 { return }
        -1073741510 { return }          # Ctrl+C / closed window: a normal stop
        1 { return }                    # Python already explained (preflight etc.)
        2 { return }                    # bad command-line arguments: argparse printed usage
        3 { return }                    # port in use: explained by Python
        4 { return }                    # missing package: explained by Python
        5 { return }                    # replay file: explained by Python
        default {
            Write-Host ""
            Write-Host "[x] The dashboard stopped unexpectedly (exit code $Code)." -ForegroundColor Red
            Write-Host "    How to fix:"
            Write-Host "      - Read the error above; the last lines usually say what failed."
            Write-Host "      - Run  .\run.ps1 -Check  to test the setup step by step."
            Write-Host "      - Still stuck? Open an issue on GitHub and paste the output of  .\run.ps1 -Check  and the error."
        }
    }
}
