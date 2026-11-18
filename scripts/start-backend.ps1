<#
  .SYNOPSIS
    Start the LocalLife backend (FastAPI plus the static frontend).
  .DESCRIPTION
    -InitializeRedis  Create the GEO and social indexes on first run.
    -StartRedis       Start a local Redis in the background when the port is not
                      listening yet, and stop it again when the backend exits.
                      An already running Redis is reused and never stopped.
  .EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1
  .EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1 -StartRedis
#>
param(
    [switch]$InitializeRedis,
    [switch]$StartRedis,
    [string]$RedisServer = $env:LOCALLIFE_REDIS_SERVER,
    [int]$RedisPort = 56379
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'redis-common.ps1')
if (-not $PSBoundParameters.ContainsKey('RedisPort')) {
    $RedisPort = Get-LocalLifeRedisPortFromEnv -EnvPath (Join-Path $root '.env')
}
Push-Location $root
$previousInitialization = $env:INITIALIZE_REDIS
$previousRedisPort = $env:REDIS_PORT
$redisProcess = $null
try {
    $env:REDIS_PORT = [string]$RedisPort
    if ($InitializeRedis) { $env:INITIALIZE_REDIS = 'true' }
    $python = Join-Path $root '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        throw 'Run uv sync first to create the Python environment.'
    }

    if ($StartRedis) {
        if (Test-LocalLifeRedisPort -Port $RedisPort) {
            Write-Host "Redis on 127.0.0.1:$RedisPort is already running; reusing it."
        } else {
            $resolved = Resolve-LocalLifeRedisServer -RedisServer $RedisServer
            $redisProcess = Start-LocalLifeRedisProcess -RedisServer $resolved -Port $RedisPort
        }
    } elseif (-not (Test-LocalLifeRedisPort -Port $RedisPort)) {
        Write-Warning "Redis on 127.0.0.1:$RedisPort is not listening. The health check will fail; run scripts\start-redis.ps1 in another terminal or add -StartRedis."
    }

    & $python -m uvicorn app.main:app --host 127.0.0.1 --port 8081
    if ($LASTEXITCODE -ne 0) { throw "Backend exited with code $LASTEXITCODE" }
} finally {
    $env:INITIALIZE_REDIS = $previousInitialization
    $env:REDIS_PORT = $previousRedisPort
    if ($redisProcess) {
        Stop-LocalLifeRedisProcess -Process $redisProcess
    }
    Pop-Location
}
