# Start Grounded HOSE Banking AI Investment Advisor Web App
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:PYTHONIOENCODING = "utf-8"

& ".\.venv\Scripts\python.exe" -m src.web.server --host 127.0.0.1 --port 8501 --open-browser
