# Shared helpers for the LocalLife local Redis instance.
# Used by scripts/start-redis.ps1 and scripts/start-backend.ps1.
# Messages are ASCII on purpose: Windows PowerShell 5.1 reads .ps1 files
# using the system ANSI code page unless the file carries a UTF-8 BOM.

$script:LocalLifeRedisSearchRoots = @(
    (Join-Path (Split-Path -Parent $PSScriptRoot) 'runtime\redis'),
    (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'traceable-kb-qa\.integration\redis')
)

function Get-LocalLifeRedisPortFromEnv {
    [CmdletBinding()]
    param([Parameter(Mandatory = $true)][string]$EnvPath)

    $resolvedPort = 56379
    if (-not (Test-Path -LiteralPath $EnvPath -PathType Leaf)) {
        return $resolvedPort
    }
    foreach ($line in [System.IO.File]::ReadAllLines($EnvPath)) {
        if ($line -notmatch '^\s*(?:export\s+)?REDIS_PORT\s*=') { continue }
        $resolvedPort = 56379
        if ($line -match '^\s*(?:export\s+)?REDIS_PORT\s*=\s*(?:"(?<double>[0-9]+)"|''(?<single>[0-9]+)''|(?<bare>[0-9]+))\s*(?:#.*)?$') {
            $value = $Matches['double'] + $Matches['single'] + $Matches['bare']
            $parsedPort = 0
            if ([int]::TryParse($value, [ref]$parsedPort) -and $parsedPort -ge 1 -and $parsedPort -le 65535) {
                $resolvedPort = $parsedPort
            }
        }
    }
    return $resolvedPort
}

function Resolve-LocalLifeRedisServer {
    <#
      .SYNOPSIS
        Locate redis-server.exe: explicit argument, then LOCALLIFE_REDIS_SERVER,
        then the in-project runtime\redis copy, then PATH.
      .OUTPUTS
        Absolute path, or throws when nothing is found.
    #>
    [CmdletBinding()]
    param(
        [string]$RedisServer
    )

    if ($RedisServer) {
        if (-not (Test-Path -LiteralPath $RedisServer -PathType Leaf)) {
            throw "redis-server.exe not found at the given path: $RedisServer"
        }
        return (Resolve-Path -LiteralPath $RedisServer).Path
    }

    if ($env:LOCALLIFE_REDIS_SERVER) {
        if (-not (Test-Path -LiteralPath $env:LOCALLIFE_REDIS_SERVER -PathType Leaf)) {
            throw "LOCALLIFE_REDIS_SERVER does not point to an existing file: $env:LOCALLIFE_REDIS_SERVER"
        }
        return (Resolve-Path -LiteralPath $env:LOCALLIFE_REDIS_SERVER).Path
    }

    foreach ($root in $script:LocalLifeRedisSearchRoots) {
        $candidate = Join-Path $root 'redis-server.exe'
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            Write-Host "Using the in-project Redis binary: $candidate"
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    $command = Get-Command redis-server.exe -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }

    throw @"
redis-server.exe was not found. Provide it in one of these ways:
  1) argument:    -RedisServer "C:\Redis\redis-server.exe"
  2) environment: `$env:LOCALLIFE_REDIS_SERVER = "C:\Redis\redis-server.exe"
  3) in-project:  $($script:LocalLifeRedisSearchRoots[0])\redis-server.exe
  4) PATH:        add the Redis folder to PATH and run redis-server.exe
"@
}

function Test-LocalLifeRedisPort {
    <#
      .SYNOPSIS
        Report whether the port already has a listener. An existing instance is
        never stopped by these scripts.
    #>
    [CmdletBinding()]
    param(
        [int]$Port
    )
    return [bool](Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}

function New-LocalLifeRedisConfig {
    <#
      .SYNOPSIS
        Write a temporary Redis config: loopback only, no persistence, and no
        cleanup of any existing database or Redis data.
      .OUTPUTS
        Temporary config path; the caller removes it.
    #>
    [CmdletBinding()]
    param(
        [int]$Port = 56379,
        [string]$Password
    )

    $lines = @(
        'bind 127.0.0.1',
        'protected-mode yes',
        "port $Port",
        'save ""',
        'appendonly no'
    )
    if ($Password) {
        $lines += "requirepass $Password"
    }

    $config = [System.IO.Path]::GetTempFileName()
    # ASCII keeps the empty save value intact on Windows PowerShell 5.1.
    $lines | Set-Content -LiteralPath $config -Encoding Ascii
    return $config
}

function Start-LocalLifeRedisProcess {
    <#
      .SYNOPSIS
        Start Redis in the background and wait until the port is listening.
      .OUTPUTS
        System.Diagnostics.Process; the caller stops it.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)][string]$RedisServer,
        [int]$Port = 56379,
        [string]$Password,
        [string]$LogPath,
        [int]$TimeoutSeconds = 20
    )

    $config = New-LocalLifeRedisConfig -Port $Port -Password $Password
    try {
        $arguments = @($config)
        if ($LogPath) {
            $process = Start-Process -FilePath $RedisServer -ArgumentList $arguments -PassThru -WindowStyle Hidden -RedirectStandardOutput $LogPath
        } else {
            $process = Start-Process -FilePath $RedisServer -ArgumentList $arguments -PassThru -WindowStyle Hidden
        }

        $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
        while ((Get-Date) -lt $deadline) {
            if ($process.HasExited) {
                throw "Redis exited early with code $($process.ExitCode)"
            }
            if (Test-LocalLifeRedisPort -Port $Port) {
                Write-Host "LocalLife Redis is ready on 127.0.0.1:$Port"
                return $process
            }
            Start-Sleep -Milliseconds 200
        }

        if (-not $process.HasExited) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        }
        throw "Redis did not listen on 127.0.0.1:$Port within $TimeoutSeconds seconds"
    } finally {
        Remove-Item -LiteralPath $config -Force -ErrorAction SilentlyContinue
    }
}

function Stop-LocalLifeRedisProcess {
    <#
      .SYNOPSIS
        Stop a Redis process started by Start-LocalLifeRedisProcess.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory = $true)]$Process
    )
    if (-not $Process.HasExited) {
        Stop-Process -Id $Process.Id -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped the Redis process started by this run (PID $($Process.Id))."
    }
}
