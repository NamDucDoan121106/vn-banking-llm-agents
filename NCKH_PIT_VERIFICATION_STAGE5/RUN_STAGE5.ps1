param(
  [switch]$SkipParquet,
  [string]$ParquetPath = ''
)
$ErrorActionPreference='Stop'
$Stage=Split-Path -Parent $MyInvocation.MyCommand.Path
$Project=Split-Path -Parent $Stage
$Python=Join-Path $Project '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
  throw "Cannot find Python in project venv: $Python"
}
Write-Host "[STAGE5] Project root: $Project"
Write-Host "[1/3] Rebuild independent exchange evidence and report figures..."
& $Python (Join-Path $Stage 'build_stage5.py')
if ($LASTEXITCODE -ne 0) { throw 'Stage5 evidence audit FAILED' }
Write-Host '[2/3] Run fail-closed anti-leakage unit tests...'
Push-Location $Stage
try {
 & $Python -m unittest discover -s . -p 'test_stage5.py' -v
 if ($LASTEXITCODE -ne 0) { throw 'Stage5 test suite FAILED' }
} finally { Pop-Location }
if ($SkipParquet) {
 Write-Host '[3/3] Parquet deliberately skipped by user switch.'
 exit 0
}
if (-not $ParquetPath) { $ParquetPath=Join-Path $Project 'data\research\fund_quarterly_unverified.parquet' }
if (-not (Test-Path $ParquetPath)) {
 Write-Warning "[3/3] Source parquet missing: $ParquetPath"
 Write-Warning 'Audit and unit tests complete. Specify -ParquetPath to merge with original.'
 exit 0
}
& $Python -c 'import pandas, pyarrow'
if ($LASTEXITCODE -ne 0) {
 throw 'Missing pandas or pyarrow in project venv. Install: .\.venv\Scripts\python.exe -m pip install pandas pyarrow'
}
Write-Host '[3/3] Export a NEW Stage5 run folder. Never overwrite original raw.'
& $Python (Join-Path $Stage 'apply_stage5_to_parquet.py') `
 --source $ParquetPath `
 --audit-csv (Join-Path $Stage 'outputs\fundamental_stage5_EXPLORATORY_ONLY.csv') `
 --output-root (Join-Path $Project 'outputs\quality\fundamental_stage5')
if ($LASTEXITCODE -ne 0) {throw 'Stage5 Parquet apply FAILED'}
Write-Host '[STAGE5] Complete — all Fundamental raw remains PIT BLOCKED.'
