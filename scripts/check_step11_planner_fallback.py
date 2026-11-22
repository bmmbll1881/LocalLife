"""Prove planner fault fallback keeps the Supervisor decision over real storage."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from scripts.agent_recovery_cases import (
    BASE, _assert_snapshot, _client, _data, _login, _trace_events, _turn,
    isolated_environment,
)


FAULTS = ("invalid", "error")
COMPARED = (
    "status", "missing", "question", "matched_type", "candidates", "evidence",
    "vouchers", "expenses", "suggestions", "steps", "tool_calls",
)
PLANNER_LIMITATION = "模型规划失败，本轮使用默认专家顺序。"
FAULT_ENV = "LOCALLIFE_RECOVERY_PLANNER_FAULT"


@contextmanager
def planner_fault(mode: str):
    previous = os.environ.get(FAULT_ENV)
    os.environ[FAULT_ENV] = mode
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(FAULT_ENV, None)
        else:
            os.environ[FAULT_ENV] = previous


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _metrics(response, started):
    row = {"http": response.status_code, "duration_ms": round((time.monotonic() - started) * 1000)}
    for name in ("calls", "attempts", "usage-responses", "input-tokens", "output-tokens"):
        raw = response.headers.get(f"x-locallife-model-{name}")
        row[name.replace("-", "_")] = int(raw) if raw is not None else None
    return row


def _check_supervisor(decision):
    assert decision["status"] == "completed"
    assert not decision["errors"]
    assert decision["suggestions"]
    assert decision["evidence"] and decision["vouchers"]
    assert any(item["voucher_ids"] for item in decision["suggestions"])


def _check_fallback(decision, supervisor):
    errors = decision["errors"]
    assert [error["code"] for error in errors] == ["planner_fallback"]
    assert errors[0]["scope"] == "planner"
    assert PLANNER_LIMITATION in decision["limitations"]
    limitations = [item for item in decision["limitations"] if item != PLANNER_LIMITATION]
    assert limitations == supervisor["limitations"]
    changed = [
        field for field in COMPARED
        if decision[field] != supervisor[field]
    ]
    assert not changed, f"fallback decision changed {', '.join(changed)}"
    return changed


def _turn_once(client, token, session_id, orchestration):
    started = time.monotonic()
    response = _turn(client, token, {
        "session_id": session_id, "orchestration": orchestration, "conditions": BASE,
    })
    return response, _data(response), _metrics(response, started)


def _faults_since(environment, mark):
    return sum(
        item.get("event") == "recovery_planner_fault"
        for item in _trace_events(environment)[mark:]
    )


def _tool_sequence(environment):
    turns = [item for item in _trace_events(environment) if item.get("event") == "agent_turn"]
    assert turns
    return [(tool["tool"], tool["error_code"]) for tool in turns[-1]["tools"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=Path("reports/agent-tutorial/step-11-planner-fallback.json"),
    )
    args = parser.parse_args()
    report = {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "mode": "planner_fault_fallback_http",
        "storage": "isolated real MySQL database and namespaced real Redis",
        "external_model_calls": 0,
        "fixtures": {
            name: _sha256(Path(name))
            for name in (
                "scripts/agent_recovery_server.py",
                "scripts/agent_recovery_cases.py",
                "scripts/check_step11_planner_fallback.py",
            )
        },
        "supervisor": None,
        "faults": [],
        "result": "failed",
    }
    try:
        with isolated_environment() as environment:
            environment.start()
            with _client(environment, 40) as client:
                token, user_id = _login(client, "13900000011")
                mark = len(_trace_events(environment))
                _, supervisor, metrics = _turn_once(
                    client, token, "fallback-supervisor", "supervisor",
                )
                _check_supervisor(supervisor["decision"])
                assert _faults_since(environment, mark) == 0
                _assert_snapshot(
                    environment, user_id, "fallback-supervisor", supervisor,
                    revision=1, turns=1,
                )
                supervisor_tools = _tool_sequence(environment)
                assert len(supervisor_tools) == supervisor["decision"]["tool_calls"]
            supervisor_decision = supervisor["decision"]
            report["supervisor"] = {
                "http": metrics["http"],
                "status": supervisor_decision["status"],
                "tool_calls": supervisor_decision["tool_calls"],
                "suggestions": [item["shop_id"] for item in supervisor_decision["suggestions"]],
            }
            for mode in FAULTS:
                with planner_fault(mode):
                    environment.restart()
                    mark = len(_trace_events(environment))
                    with _client(environment, 40) as client:
                        _, data, metrics = _turn_once(
                            client, token, f"fallback-{mode}", "model_planner",
                        )
                    decision = data["decision"]
                    changed = _check_fallback(decision, supervisor_decision)
                    fallback_tools = _tool_sequence(environment)
                    assert fallback_tools == supervisor_tools
                    assert _faults_since(environment, mark) == 1
                    assert metrics["calls"] == 1
                    assert metrics["attempts"] == 0
                    assert metrics["usage_responses"] == 0
                    _assert_snapshot(
                        environment, user_id, f"fallback-{mode}", data,
                        revision=1, turns=1,
                    )
                    report["faults"].append({
                        "fault": mode,
                        "http": metrics["http"],
                        "model_calls": metrics["calls"],
                        "model_attempts": metrics["attempts"],
                        "planner_attempts": _faults_since(environment, mark),
                        "status": decision["status"],
                        "tool_calls": decision["tool_calls"],
                        "error_codes": [error["code"] for error in decision["errors"]],
                        "limitation": PLANNER_LIMITATION in decision["limitations"],
                        "compared_fields": len(COMPARED),
                        "changed_fields": changed,
                        "matches_supervisor": not changed,
                        "tool_sequence_matches": True,
                        "persisted_turn_rows": 1,
                    })
        report["external_model_calls"] = sum(
            item["model_attempts"] for item in report["faults"]
        )
        report["result"] = "passed"
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    print(json.dumps({
        "result": report["result"],
        "faults": [item["fault"] for item in report["faults"]],
        "matches_supervisor": all(item["matches_supervisor"] for item in report["faults"]),
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0 if report["result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
