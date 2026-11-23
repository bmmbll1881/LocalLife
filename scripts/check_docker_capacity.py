"""Measure the isolated LocalLife Compose stack through its published HTTP port."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import secrets
from statistics import median
import subprocess
from threading import Barrier
import time

import httpx2


BASE_URL = "http://127.0.0.1:18081"
LEVELS = (1, 5, 10, 15)
TURN = {
    "orchestration": "supervisor",
    "conditions": {
        "people": 2, "preference_text": "餐厅", "search_keyword": "餐厅",
        "budget_per_person_fen": 10000,
    },
    "memory_enabled": True,
}


def client():
    return httpx2.Client(base_url=BASE_URL, timeout=35, trust_env=False)


def compose_specs():
    def docker(*args):
        return subprocess.check_output(["docker", *args], text=True, timeout=20).strip()

    services = {}
    for service in ("app", "mysql", "redis"):
        container = docker("compose", "--env-file", ".env.example", "ps", "-q", service)
        image, cpu, memory, ports = docker(
            "inspect", "--format", "{{.Image}} {{.HostConfig.NanoCpus}} "
            "{{.HostConfig.Memory}} {{json .HostConfig.PortBindings}}", container,
        ).split(maxsplit=3)
        services[service] = {
            "image_id": image, "cpu_quota_cores": int(cpu) / 1e9,
            "memory_limit_bytes": int(memory), "port_bindings": json.loads(ports),
        }
    expected_ports = {"8081/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18081"}]}
    if (services["app"]["port_bindings"] != expected_ports
            or services["mysql"]["port_bindings"] or services["redis"]["port_bindings"]):
        raise RuntimeError("Unexpected Compose port bindings")
    engine = json.loads(docker("info", "--format", "{{json .}}"))
    return {
        "engine": engine["ServerVersion"], "os": engine["OSType"], "architecture": engine["Architecture"],
        "engine_cpus": engine["NCPU"], "engine_memory_bytes": engine["MemTotal"],
        "services": services,
    }


def test_identity(http):
    data = {"phone": f"199{secrets.randbelow(10**8):08d}", "password": "Local1-" + secrets.token_hex(16)}
    response = http.post("/api/user/register", json=data)
    response.raise_for_status()
    body = response.json()
    if body.get("success") is not True or not body.get("data"):
        raise RuntimeError("Disposable test account registration failed")
    return body["data"]


def sample(http, token):
    started = time.monotonic()
    try:
        response = http.post("/api/agent/turn", headers={"Authorization": token}, json=TURN)
        body = response.json()
        result = body.get("data") or {}
        decision = result.get("decision", {})
        attempt_count = response.headers.get("X-LocalLife-Model-Attempts")
        valid = (
            response.status_code == 200 and body.get("success") is True and attempt_count == "0"
            and result.get("turn_index") == 1 and decision.get("status") == "completed"
            and {shop["shop_id"] for shop in decision.get("suggestions", [])} == {1, 3}
            and any(page["shop_id"] == 1 and page.get("items") for page in decision.get("evidence", []))
        )
        status = str(response.status_code)
        error = response.headers.get("X-LocalLife-Agent-Error")
        if not valid and not error:
            error = "invalid_turn" if response.status_code == 200 else "http_error"
    except (httpx2.HTTPError, ValueError) as exc:
        status, error, valid = type(exc).__name__, "invalid_response", False
    return (time.monotonic() - started) * 1000, status, error, valid


def load(tokens, warmup, duration):
    start_time = []
    ready = Barrier(len(tokens), action=lambda: start_time.append(time.monotonic()))

    def worker(token):
        with client() as http:
            ready.wait(timeout=20)
            measurement = start_time[0] + warmup
            deadline = measurement + duration
            rows = []
            started = time.monotonic()
            while started < deadline:
                result = sample(http, token)
                if started >= measurement:
                    rows.append(result)
                started = time.monotonic()
            return rows

    with ThreadPoolExecutor(max_workers=len(tokens)) as pool:
        rows = [row for worker_rows in pool.map(worker, tokens) for row in worker_rows]
    if not rows:
        raise RuntimeError("No measurements")
    latencies = sorted(row[0] for row in rows)
    failures = sum(not row[3] for row in rows)
    p95 = round(latencies[math.ceil(0.95 * len(rows)) - 1], 3)
    return {
        "concurrency": len(tokens), "warmup_seconds": warmup, "measure_seconds": duration,
        "requests": len(rows), "requests_per_second": round(len(rows) / duration, 3),
        "p50_ms": round(median(latencies), 3), "p95_ms": p95,
        "http_status_counts": dict(Counter(row[1] for row in rows)),
        "errors": dict(Counter(row[2] for row in rows if row[2])),
        "failures": failures, "passed": not failures and p95 <= 30_000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=float, default=5)
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    if not (math.isfinite(args.warmup) and args.warmup >= 0
            and math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("warmup must be non-negative and seconds must be positive")
    specs = compose_specs()
    with client() as http:
        health = http.get("/api/health")
        health.raise_for_status()
        frontend = http.get("/decision.html")
        frontend.raise_for_status()
        if health.json()["data"]["name"] != "LocalLife" or "<html" not in frontend.text:
            raise RuntimeError("Expected LocalLife API and decision page")
        if http.post("/api/agent/turn", json=TURN).status_code != 401:
            raise RuntimeError("Anonymous Agent request was not denied")
        tokens = [test_identity(http) for _ in range(max(LEVELS))]
        smoke = sample(http, tokens[0])
        if not smoke[3]:
            raise RuntimeError(f"Structured HTTP smoke failed: {smoke[1:3]}")
    report = {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "specs": specs, "http_smoke": {"health": 200, "decision_page": 200, "anonymous_agent": 401},
        "workload": TURN, "external_model_attempts_required_per_success": 0,
        "levels": [load(tokens[:level], args.warmup, args.seconds) for level in LEVELS],
    }
    report["passed"] = all(level["passed"] for level in report["levels"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for level in report["levels"]:
        print(json.dumps(level))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
