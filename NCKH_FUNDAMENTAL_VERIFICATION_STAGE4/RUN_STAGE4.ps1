param(
    [switch]$SkipParquet,
    [string]$ParquetPath = ''
)
$ErrorActionPreference = 'Stop'
$Stage = Split-Path -Parent $MyInvocation.MyCommand.Path
$Project = Split-Path -Parent $Stage
$Python = Join-Path $Project '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    throw "Cannot find project Python: $Python. Please create/activate the project's .venv first."
}
Write-Host "[STAGE4] Project root: $Project"
Write-Host '[1/3] Rebuild Stage4 evidence and audit output...'
& $Python (Join-Path $Stage 'build_stage4.py')
if ($LASTEXITCODE -ne 0) {throw 'Stage4 evidence build failed'}
Write-Host '[2/3] Run Stage4 tests...'
Push-Location $Stage
try {
    & $Python -m unittest discover -s . -p 'test_stage4.py' -v
    if ($LASTEXITCODE -ne 0) {throw 'Stage4 unittest failed'}
} finally {Pop-Location}
if ($SkipParquet) {
    Write-Host '[3/3] Skipped optional Parquet application (as requested).'
    exit 0
}
if (-not $ParquetPath) {$ParquetPath = Join-Path $Project 'data\research\fund_quarterly_unverified.parquet'}
if (-not (Test-Path $ParquetPath)) {
    Write-Warning "[3/3] No source Parquet found: $ParquetPath"
    Write-Warning 'CSV audit and all tests completed. Run with -ParquetPath to specify the correct file.'
    exit 0
}
& $Python -c 'import pandas, pyarrow'
if ($LASTEXITCODE -ne 0) {
    Write-Warning '[3/3] Install Parquet dependencies into this venv: .\.venv\Scripts\python.exe -m pip install pandas pyarrow'
    throw 'Parquet stage cannot run because pandas or pyarrow is missing (CSV audit and tests are done)'
}
Write-Host '[3/3] Write annotated Parquet to NEW run_NNN folder (never overwrite existing output)...'
& $Python (Join-Path $Stage 'apply_stage4_to_parquet.py') `
    --source $ParquetPath `
    --audit-csv (Join-Path $Stage 'outputs\fundamental_research_stage4_EXPLORATORY_ONLY.csv') `
    --output-root (Join-Path $Project 'outputs\quality\fundamental_stage4')
if ($LASTEXITCODE -ne 0) {throw 'Stage4 Parquet application failed'}
Write-Host '[STAGE4] Completed. Numeric document checks are not PIT authorization.'
