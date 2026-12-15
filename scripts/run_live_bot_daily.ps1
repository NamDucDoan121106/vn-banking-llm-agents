# Daily Auto-Sync & Real-Time AI Bot Runner (can be registered with Windows Task Scheduler at 15:15 Mon-Fri)
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$env:PYTHONIOENCODING = "utf-8"

& ".\.venv\Scripts\python.exe" -m src.live.realtime_bot --once --provider gemini --model gemini-3.1-flash-lite --max-new-news 15
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Live LLM run returned $LASTEXITCODE; falling back to 0-token offline-hedge..."
    & ".\.venv\Scripts\python.exe" -m src.live.realtime_bot --once --offline-hedge --skip-sync
}
