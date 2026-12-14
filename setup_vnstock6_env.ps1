# VNStock 6 isolated environment setup
# PowerShell 5.1+
# This script creates a NEW environment only. It does not modify .venv,
# requirements.txt, source files, data/research, or data/processed.

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$EnvDir = Join-Path $ProjectRoot "migration_v6_env"
$PythonExe = Join-Path $EnvDir "Scripts\python.exe"
$ReportDir = Join-Path $EnvDir "audit"
$ReportFile = Join-Path $ReportDir "environment_report.txt"

Write-Host "============================================"
Write-Host "NCKH - VNStock 6 isolated environment setup"
Write-Host "============================================"
Write-Host "Project root : $ProjectRoot"
Write-Host "New env      : $EnvDir"
Write-Host ""

# Confirm the existing environment is present; do not use or alter it.
$OldPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $OldPython) {
    Write-Host "[OK] Existing .venv found. It will NOT be modified."
} else {
    Write-Warning "Existing .venv was not found at the expected path."
}

# Require Python 3.14 explicitly, matching the machine/runtime previously audited.
$PyLauncher = Get-Command py -ErrorAction SilentlyContinue
if (-not $PyLauncher) {
    throw "Python Launcher 'py' was not found. Install/enable Python Launcher, then rerun."
}

& py -3.14 --version
if ($LASTEXITCODE -ne 0) {
    throw "Python 3.14 was not found through 'py -3.14'. No environment was created."
}

if (Test-Path $EnvDir) {
    throw "Target folder already exists: $EnvDir . To avoid overwriting anything, this script stops. Inspect that folder manually first."
}

Write-Host ""
Write-Host "The script will now:"
Write-Host "  1. Create migration_v6_env using Python 3.14"
Write-Host "  2. Install vnstock==6.0.3 into that environment only"
Write-Host "  3. Run pip check and save a package/runtime report"
Write-Host ""
$Answer = Read-Host "Type INSTALL to continue"
if ($Answer -cne "INSTALL") {
    Write-Host "Cancelled. No environment or package was created."
    exit 0
}

# Create a separate virtual environment.
& py -3.14 -m venv $EnvDir
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create isolated virtual environment."
}
if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment was created but python.exe was not found."
}

# Upgrade pip only inside the new environment.
& $PythonExe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "pip upgrade failed inside migration_v6_env. Existing project files remain untouched."
}

# Install the pinned VNStock version only into the isolated environment.
& $PythonExe -m pip install --extra-index-url "https://vnstocks.com/api/packages" "vnstock==6.0.3"
if ($LASTEXITCODE -ne 0) {
    throw "VNStock installation failed. The isolated environment may be partial; do not use it until diagnosed."
}

# Dependency consistency check.
& $PythonExe -m pip check
$PipCheckExit = $LASTEXITCODE

New-Item -ItemType Directory -Path $ReportDir -Force | Out-Null

$Lines = @()
$Lines += "NCKH VNStock 6 isolated environment report"
$Lines += "Generated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz')"
$Lines += "ProjectRoot: $ProjectRoot"
$Lines += "Environment: $EnvDir"
$Lines += "Python:"
$Lines += (& $PythonExe --version 2>&1 | Out-String).Trim()
$Lines += ""
$Lines += "VNStock package:"
$Lines += (& $PythonExe -m pip show vnstock 2>&1 | Out-String).Trim()
$Lines += ""
$Lines += "pip check exit code: $PipCheckExit"
$Lines += "pip check output:"
$Lines += (& $PythonExe -m pip check 2>&1 | Out-String).Trim()
$Lines += ""
$Lines += "Installed packages (pip freeze):"
$Lines += (& $PythonExe -m pip freeze 2>&1)

$Lines | Set-Content -Path $ReportFile -Encoding UTF8

Write-Host ""
Write-Host "============================================"
Write-Host "SETUP FINISHED"
Write-Host "============================================"
Write-Host "Environment report: $ReportFile"
Write-Host "Old .venv         : unchanged"
Write-Host "Source files      : unchanged"
Write-Host "Research data     : unchanged"
Write-Host "API calls         : NOT performed"
Write-Host ""

if ($PipCheckExit -ne 0) {
    Write-Warning "pip check found dependency issues. Send the environment_report.txt before proceeding."
} else {
    Write-Host "[PASS] pip check reported no broken requirements."
}

Write-Host ""
Write-Host "Next: send the complete console output and environment_report.txt."
