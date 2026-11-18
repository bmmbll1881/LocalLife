"""Exercise the real PowerShell preflight without starting Redis or uvicorn."""
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
POWERSHELL = shutil.which('powershell.exe')


@pytest.mark.skipif(POWERSHELL is None, reason='Windows PowerShell 5.1 is unavailable')
@pytest.mark.parametrize(('env_text', 'explicit', 'expected'), [
    (None, None, 56379),
    ('DB_PORT=3306\n', None, 56379),
    ('REDIS_PORT=56400\n', None, 56400),
    ('export REDIS_PORT="56401" # local port\n', None, 56401),
    ("REDIS_PORT='56402'\n", None, 56402),
    ('REDIS_PORT=56380\nREDIS_PORT=56403\n', None, 56403),
    ('REDIS_PORT=not-a-port\n', None, 56379),
    ('REDIS_PORT=\n', None, 56379),
    ('REDIS_PORT=0\n', None, 56379),
    ('REDIS_PORT=-1\n', None, 56379),
    ('REDIS_PORT=65536\n', None, 56379),
    ('REDIS_PORT=999999999999999999\n', None, 56379),
    ('REDIS_PORT=56400\n', 56404, 56404),
    ('REDIS_PORT=invalid\n', 56405, 56405),
])
def test_start_backend_resolves_redis_port(tmp_path, env_text, explicit, expected):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    source = (ROOT / 'scripts/start-backend.ps1').read_text(encoding='utf-8')
    # Only the real preflight executes: no Push-Location, process or network calls.
    preflight, separator, _ = source.partition('Push-Location $root')
    assert separator
    script = scripts / 'start-backend.ps1'
    script.write_text(preflight + '\nWrite-Output $RedisPort\n', encoding='ascii')
    shutil.copyfile(ROOT / 'scripts/redis-common.ps1', scripts / 'redis-common.ps1')
    if env_text is not None:
        (tmp_path / '.env').write_text(env_text, encoding='utf-8')
    command = [POWERSHELL, '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', str(script)]
    if explicit is not None:
        command += ['-RedisPort', str(explicit)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected)


@pytest.mark.skipif(POWERSHELL is None, reason='Windows PowerShell 5.1 is unavailable')
def test_startup_scripts_are_ascii_and_parse_in_windows_powershell():
    for name in ('start-backend.ps1', 'redis-common.ps1'):
        path = ROOT / 'scripts' / name
        path.read_bytes().decode('ascii')
        command = (
            '$tokens=$null; $errors=$null; '
            '[void][System.Management.Automation.Language.Parser]::ParseFile('
            + "'" + str(path).replace("'", "''") + "'"
            + ',[ref]$tokens,[ref]$errors); '
            'if ($errors.Count) { $errors | ForEach-Object { $_.Message }; exit 1 }'
        )
        result = subprocess.run([POWERSHELL, '-NoProfile', '-NonInteractive', '-Command', command],
                                capture_output=True, text=True, timeout=15)
        assert result.returncode == 0, result.stdout + result.stderr
