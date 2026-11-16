param([switch]$InitializeRedis)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$previousInitialization = $env:INITIALIZE_REDIS
try {
    if ($InitializeRedis) { $env:INITIALIZE_REDIS = 'true' }
    $python = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        throw 'Run uv sync first to create the Python environment.'
    }
    & $python -m uvicorn app.main:app --host 127.0.0.1 --port 8081
    if ($LASTEXITCODE -ne 0) { throw "Backend exited with code $LASTEXITCODE" }
} finally {
    $env:INITIALIZE_REDIS = $previousInitialization
    Pop-Location
}
