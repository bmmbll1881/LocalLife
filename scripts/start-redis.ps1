<#
  .SYNOPSIS
    Start the local Redis instance used by this project (development only).
  .DESCRIPTION
    Lookup order: -RedisServer argument, then LOCALLIFE_REDIS_SERVER, then the
    in-project runtime\redis\redis-server.exe, then redis-server.exe on PATH.
    The script binds 127.0.0.1:$Port only, enables no persistence, and never
    cleans existing data. If the port is already listening it fails instead of
    stopping the running instance.
  .EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-redis.ps1
  .EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-redis.ps1 -RedisServer "C:\Redis\redis-server.exe"
#>
param(
    [string]$RedisServer = $env:LOCALLIFE_REDIS_SERVER,
    [ValidateRange(1, 65535)][int]$Port = 56379,
    [string]$Password = $env:LOCALLIFE_REDIS_PASSWORD
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'redis-common.ps1')

$RedisServer = Resolve-LocalLifeRedisServer -RedisServer $RedisServer

if (Test-LocalLifeRedisPort -Port $Port) {
    throw "Port $Port is already listening. Check the existing process; it will not be stopped."
}

$config = New-LocalLifeRedisConfig -Port $Port -Password $Password
try {
    Write-Host "LocalLife development Redis: 127.0.0.1:$Port (no persistence). Keep this terminal open."
    & $RedisServer $config
    if ($LASTEXITCODE -ne 0) { throw "Redis exited with code $LASTEXITCODE" }
} finally {
    Remove-Item -LiteralPath $config -Force -ErrorAction SilentlyContinue
}
