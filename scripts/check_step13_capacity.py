"""Measure LocalLife on loopback and restore disposable MySQL and Redis backups."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import tempfile
from threading import Barrier, Event
import time
from uuid import uuid4

import httpx2
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from scripts.agent_recovery_cases import (
    BASE, Server, _client, _data, _login, _redis_client, _tool_attempts, _turn, isolated_environment,
)
from tests.redis_namespace import RawRedis


LEVELS = (1, 5, 10, 15)
TURN = {"orchestration": "supervisor", "conditions": BASE, "memory_enabled": True}
MYSQL_TABLES = ("tb_user", "tb_shop", "tb_shop_type", "tb_blog", "tb_voucher",
                "tb_agent_storage", "tb_agent_session", "tb_agent_turn", "tb_agent_memory")


def _percentiles(samples):
    values = sorted(samples)
    return {"p50": round(statistics.median(values), 3),
            "p95": round(values[(95 * len(values) + 99) // 100 - 1], 3)}


def _windows_usage(pid):
    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
            (f"field_{index}", ctypes.c_size_t) for index in range(8)
        ]

    times = [wintypes.FILETIME() for _ in range(4)]
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    raw_handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
    if not raw_handle:
        raise RuntimeError("OpenProcess failed for the Uvicorn worker")
    handle = wintypes.HANDLE(raw_handle)
    try:
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            raise RuntimeError("GetProcessTimes failed")
        memory = MemoryCounters()
        memory.size = ctypes.sizeof(memory)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.size):
            raise RuntimeError("GetProcessMemoryInfo failed")
    finally:
        kernel.CloseHandle(handle)
    cpu_seconds = sum((value.dwHighDateTime << 32) + value.dwLowDateTime for value in times[2:]) / 10_000_000
    return cpu_seconds, memory.field_1


def _load(server, tokens, concurrent, warmup, duration):
    ready = Barrier(concurrent + 1)
    start_signal = Event()
    phase_start = []

    def worker(token):
        with _client(server, 35) as client:
            ready.wait(timeout=20)
            if not start_signal.wait(timeout=20):
                raise RuntimeError("load start signal timed out")
            rows = []
            while time.monotonic() < phase_start[0] + warmup + duration:
                started = time.monotonic()
                try:
                    response = _turn(client, token, TURN)
                    result = response.json().get("data") or {}
                    status = response.status_code
                    checks = (
                        status == 200 and result.get("turn_index") == 1
                        and result.get("decision", {}).get("status") == "completed"
                        and {row["shop_id"] for row in result.get("decision", {}).get("suggestions", [])} == {1, 3}
                    )
                except (httpx2.HTTPError, ValueError):
                    status, checks = "transport_error", False
                if started >= phase_start[0] + warmup:
                    limited = status == 503 and response.headers.get("X-LocalLife-Agent-Error") == "session_capacity"
                    rows.append(((time.monotonic() - started) * 1000, str(status), checks, limited))
            return rows

    with ThreadPoolExecutor(max_workers=concurrent) as pool:
        futures = [pool.submit(worker, token) for token in tokens[:concurrent]]
        ready.wait(timeout=20)
        phase_start.append(time.monotonic())
        start_signal.set()
        cpu0, _ = _windows_usage(server.server_pid)
        elapsed_start = time.monotonic()
        rss = []
        while any(not future.done() for future in futures):
            _, resident = _windows_usage(server.server_pid)
            rss.append(resident)
            time.sleep(0.25)
        cpu1, _ = _windows_usage(server.server_pid)
        elapsed = time.monotonic() - elapsed_start
        rows = [row for future in futures for row in future.result()]
    if not rows or not rss:
        raise RuntimeError("no measured requests or resource samples")
    counts = {value: sum(row[1] == value for row in rows) for value in sorted({row[1] for row in rows})}
    latencies = _percentiles([row[0] for row in rows])
    capacity_rejections = sum(row[3] for row in rows)
    functional_failures = sum(not row[2] and not row[3] for row in rows)
    return {
        "concurrency": concurrent, "warmup_seconds": warmup, "measure_seconds": duration,
        "measured_requests": len(rows), "requests_per_second": round(len(rows) / duration, 3),
        "latency_ms": latencies, "http_status_counts": counts,
        "unexpected": sum(not row[2] for row in rows),
        "capacity_rejections": capacity_rejections,
        "functional_failures": functional_failures,
        "process_cpu_percent_of_one_core": round(100 * (cpu1 - cpu0) / elapsed, 2),
        "uvicorn_process_pid": server.server_pid,
        "process_peak_sampled_rss_bytes": max(rss),
        "cpu_resource_scope": "Uvicorn process only, warm-up and measurement combined",
        "memory_sample_count": len(rss),
        "passed": all(row[2] for row in rows) and latencies["p95"] <= 30_000,
    }


def _timeout_case():
    previous = os.environ.get("LOCALLIFE_CAPACITY_FAULT")
    try:
        os.environ["LOCALLIFE_CAPACITY_FAULT"] = "slow_intent"
        with isolated_environment() as fault:
            fault.start()
            with _client(fault, 4) as client:
                token, _ = _login(client, "13910800001")
                started = time.monotonic()
                response = _turn(client, token, {"text": "两个人想找美食。", "orchestration": "supervisor"}, key="fault")
                duration = round((time.monotonic() - started) * 1000)
                with fault.engine.connect() as db:
                    saved = db.exec_driver_sql("SELECT COUNT(*) FROM tb_agent_turn").scalar_one()
                normal = _data(_turn(client, token, TURN, key="normal"))
                assert response.status_code == 504 and saved == 0
                assert normal["turn_index"] == 1 and normal["decision"]["status"] == "completed"
                return {"fault": "slow intent under 300ms turn budget", "status": response.status_code,
                        "duration_ms": duration, "rows_after_failure": saved, "structured_fallback": True}
    finally:
        if previous is None:
            os.environ.pop("LOCALLIFE_CAPACITY_FAULT", None)
        else:
            os.environ["LOCALLIFE_CAPACITY_FAULT"] = previous


def _saturation_case():
    previous = os.environ.get("LOCALLIFE_CAPACITY_FAULT")
    os.environ["LOCALLIFE_CAPACITY_FAULT"] = "hold_turns"
    try:
        with isolated_environment() as server:
            server.start()
            with _client(server) as client:
                tokens = [_login(client, f"1391081{index:04d}")[0] for index in range(16)]
            barrier = Barrier(16)

            def submit(token):
                with _client(server, 40) as client:
                    barrier.wait(timeout=10)
                    return _turn(client, token, TURN)

            with ThreadPoolExecutor(max_workers=16) as pool:
                responses = list(pool.map(submit, tokens))
            accepted = [response for response in responses if response.status_code == 200]
            rejected = [response for response in responses if response.status_code == 503
                        and response.headers.get("X-LocalLife-Agent-Error") == "session_capacity"]
            assert len(accepted) == 15 and len(rejected) == 1
            return {"simultaneous_clients": 16, "accepted": len(accepted),
                    "capacity_rejections": len(rejected), "unexpected": 0}
    finally:
        if previous is None:
            os.environ.pop("LOCALLIFE_CAPACITY_FAULT", None)
        else:
            os.environ["LOCALLIFE_CAPACITY_FAULT"] = previous


@contextmanager
def _restored_mysql(server, mysql_bin, folder):
    url = server.engine.url
    if not url.database.startswith("locallife_recov_"):
        raise RuntimeError("backup requires isolated source")
    destination = "locallife_restore_" + uuid4().hex
    credentials = folder / "mysql.ini"
    options = {"host": url.host, "port": url.port or 3306, "user": url.username, "password": url.password or ""}
    credentials.write_text("[client]\n" + "\n".join(f"{key}={json.dumps(str(value), ensure_ascii=False)}"
                           for key, value in options.items()) + "\n", encoding="utf-8")
    common = [f"--defaults-extra-file={credentials}", "--default-character-set=utf8mb4"]
    dump = folder / "isolated.sql"
    admin = create_engine(url.set(database=None), poolclass=NullPool, hide_parameters=True)
    engine = None
    created = False
    try:
        with admin.begin() as db:
            db.exec_driver_sql(f"CREATE DATABASE `{destination}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            created = True
        _command([str(mysql_bin / "mysqldump.exe"), *common, "--single-transaction", "--no-tablespaces",
                  "--set-gtid-purged=OFF", "--column-statistics=0", f"--result-file={dump}", url.database])
        with dump.open("rb") as source:
            _command([str(mysql_bin / "mysql.exe"), *common, destination], stdin=source)
        engine = create_engine(url.set(database=destination), poolclass=NullPool, hide_parameters=True)
        yield engine, {"dump_bytes": dump.stat().st_size, "dump_sha256": sha256(dump.read_bytes()).hexdigest()}
    finally:
        credentials.unlink(missing_ok=True)
        if engine is not None:
            engine.dispose()
        if created:
            with admin.begin() as db:
                db.exec_driver_sql(f"DROP DATABASE `{destination}`")
        admin.dispose()


def _command(command, **kwargs):
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            timeout=60, **kwargs)
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} exited {result.returncode}")


def _mysql_contents(engine):
    result = {}
    with engine.connect() as db:
        for table in MYSQL_TABLES:
            rows = db.exec_driver_sql(f"SELECT * FROM `{table}`").all()
            canonical = sorted(json.dumps(tuple(row), ensure_ascii=False, default=str) for row in rows)
            result[table] = {"rows": len(rows), "sha256": sha256("\n".join(canonical).encode()).hexdigest()}
    return result


def _redis_executable():
    configured = os.environ.get("LOCALLIFE_REDIS_SERVER")
    if configured:
        executable = Path(configured)
        if not executable.is_file():
            raise RuntimeError(f"LOCALLIFE_REDIS_SERVER does not point to an existing file: {executable}")
        return executable.resolve()

    shared = Path(__file__).resolve().parents[2] / "dev-services/redis/redis-server.exe"
    if shared.is_file():
        return shared
    executable = shutil.which("redis-server.exe")
    if executable:
        return Path(executable).resolve()
    raise RuntimeError(
        f"redis-server.exe not found. Set LOCALLIFE_REDIS_SERVER, install it at {shared}, or add it to PATH."
    )


@contextmanager
def _isolated_redis(folder):
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        port = holder.getsockname()[1]
    process = subprocess.Popen([str(_redis_executable()), "--bind", "127.0.0.1", "--port", str(port),
                                "--save", "", "--appendonly", "no"], cwd=folder,
                               creationflags=subprocess.CREATE_NO_WINDOW,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    target = RawRedis(host="127.0.0.1", port=port, decode_responses=False, socket_timeout=3)
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("isolated Redis process exited")
            try:
                if target.ping():
                    yield target, port
                    return
            except RedisConnectionError:
                time.sleep(0.05)
        raise RuntimeError("isolated Redis did not become ready")
    finally:
        target.close()
        process.terminate()
        process.wait(timeout=5)


def _restore_redis(server, source, target, folder):
    prefix = server.prefix.encode()
    records = []
    backup_started = time.monotonic()
    for key in sorted(source.scan_iter(match=prefix + b"*")):
        payload = source.dump(key)
        ttl = source.pttl(key)
        if payload is not None and ttl != -2:
            records.append({"key": key.hex(), "dump": payload.hex(), "ttl_ms": ttl,
                            "collected_after_ms": round((time.monotonic() - backup_started) * 1000)})
    assert records and target.dbsize() == 0
    archive = folder / "isolated-redis.json"
    archive.write_text(json.dumps(records), encoding="ascii")
    for record in json.loads(archive.read_text(encoding="ascii")):
        key, data, ttl = bytes.fromhex(record["key"]), bytes.fromhex(record["dump"]), record["ttl_ms"]
        elapsed = round((time.monotonic() - backup_started) * 1000) - record["collected_after_ms"]
        if ttl >= 0 and elapsed >= ttl:
            continue
        target.restore(key, ttl - elapsed if ttl >= 0 else 0, data)
        assert target.dump(key) == data
        restored_ttl = target.pttl(key)
        assert restored_ttl == -1 if ttl == -1 else 0 <= restored_ttl <= ttl
    return {"keys_backed_up": len(records), "keys_restored": target.dbsize(), "archive_bytes": archive.stat().st_size,
            "archive_sha256": sha256(archive.read_bytes()).hexdigest(), "payload_and_ttl_match": True}


def _backup(server, mysql_bin):
    with _client(server) as client:
        token, _ = _login(client, "13910890001")
        first = _data(_turn(client, token, TURN, key="backup-receipt"))
        assert first["decision"]["status"] == "completed"
    source = _redis_client(RawRedis)
    # Select a byte-preserving connection for Redis serialized backup payloads.
    settings = dict(source.connection_pool.connection_kwargs)
    settings["decode_responses"] = False
    raw = RawRedis(**settings)
    try:
        server.stop()
        backup_started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="locallife-backup-") as directory:
            folder = Path(directory)
            with _restored_mysql(server, mysql_bin, folder) as (restored, mysql), _isolated_redis(folder) as (redis, port):
                expected = _mysql_contents(server.engine)
                if expected != _mysql_contents(restored):
                    raise RuntimeError("restored MySQL rows differ")
                assert all(expected[name]["rows"] > 0 for name in MYSQL_TABLES)
                recovered = _restore_redis(server, raw, redis, folder)
                verified_restore_ms = round((time.monotonic() - backup_started) * 1000)
                restored_server = Server(folder / "server", restored, server.prefix, redis_port=port)
                try:
                    restored_server.start()
                    with _client(restored_server) as client:
                        replay = _data(_turn(client, token, TURN, key="backup-receipt"))
                        assert replay == first and _tool_attempts(restored_server) == 0
                        continuation = _data(_turn(client, token, {
                            **TURN, "session_id": first["session_id"], "conditions": {"people": 3},
                        }, key="after-restore"))
                        assert continuation["turn_index"] == 2
                finally:
                    restored_server.close()
                return {"mysql": mysql | {"tables": expected, "content_match": True}, "redis": recovered,
                        "authenticated_replay_matches": True, "replay_extra_tool_calls": 0,
                        "continued_turn_index": continuation["turn_index"],
                        "backup_restore_and_content_check_ms": verified_restore_ms,
                        "backup_to_resumed_turn_ms": round((time.monotonic() - backup_started) * 1000)}
    finally:
        raw.close()
        source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", default=5, type=float)
    parser.add_argument("--seconds", default=30, type=float)
    parser.add_argument("--mysql-bin", type=Path, default=Path(shutil.which("mysql.exe") or
                        r"C:\Program Files\MySQL\MySQL Server 8.0\bin\mysql.exe").parent)
    args = parser.parse_args()
    if args.warmup < 0 or args.seconds <= 0:
        parser.error("measurement window must be positive")
    report = {"observed_at": datetime.now(timezone.utc).isoformat(), "passed": False, "load": [],
              "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "launcher_sha256": sha256(Path(__file__).with_name("agent_recovery_server.py").read_bytes()).hexdigest(),
              "fixture_sha256": sha256(Path(__file__).with_name("agent_recovery_cases.py").read_bytes()).hexdigest(),
              "matrix_reason": "1 baseline, 5 pooled, 10 with overflow, 15 maximum session checkout per process",
              "matrix_scope": "Windows localhost, fresh sessions, structured Supervisor, memory writes enabled, no MCP/model",
              "latency_acceptance": "Strict level pass: zero rejections, zero functional errors, p95 <= 30s",
              "drill_acceptance": "Measure all levels, confirm clean baseline, controlled saturation, timeout and restore; record rejections per level"}
    try:
        with isolated_environment() as server:
            server.start()
            with _client(server) as client:
                tokens = [_login(client, f"1391080{index + 101:04d}")[0] for index in range(max(LEVELS))]
            for concurrency in LEVELS:
                report["load"].append(_load(server, tokens, concurrency, args.warmup, args.seconds))
        report["timeout"] = _timeout_case()
        report["saturation"] = _saturation_case()
        with isolated_environment() as backup:
            backup.start()
            report["recovery"] = _backup(backup, args.mysql_bin)
        report["all_concurrency_levels_passed"] = all(row["passed"] for row in report["load"])
        report["highest_zero_error_concurrency"] = max(
            (row["concurrency"] for row in report["load"] if row["passed"]), default=None,
        )
        report["contiguous_zero_error_concurrency"] = 0
        for row in report["load"]:
            if not row["passed"]:
                break
            report["contiguous_zero_error_concurrency"] = row["concurrency"]
        report["passed"] = (len(report["load"]) == len(LEVELS) and report["load"][0]["passed"]
                            and all(not row["functional_failures"] for row in report["load"]))
    except Exception as error:
        report["failure"] = str(error) if type(error) is RuntimeError else type(error).__name__
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "load_stages": len(report["load"]),
                      "failure": report.get("failure")}))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
