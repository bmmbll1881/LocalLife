"""Export labeled model trajectories from the isolated 144-shop environment."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent.trajectory import TRAJECTORY_DIR_ENV
from scripts.check_expanded_data import seed_expanded
from scripts.eval_benchmark import (
    _env_overrides,
    _mock_youju_env,
    evaluate_assertions,
    extract_trace_failures,
    load_dataset,
    seed_eval_overlays,
)
from scripts.eval_orchestration import _collect_metrics
from scripts.isolated_env import _client, _login, _turn, isolated_environment


DEFAULT_TRAIN_POOL = ROOT / "tests" / "fixtures" / "agent_train_pool.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "train-trajectories" / "run"
CLEAN_STATUSES = ("completed", "needs_input")
METRIC_KEYS = (
    "http_status",
    "duration_ms",
    "trace_complete",
    "trace_step_count",
    "model_calls",
    "model_attempts",
    "model_steps",
    "retries",
    "tool_calls",
    "delegate_calls",
    "input_tokens",
    "output_tokens",
    "error_code",
    "error_message",
)


def _make_runner(client, token: str):
    class _Runner:
        def get_trace(self, trace_id: str):
            return client.get(f"/api/agent/traces/{trace_id}", headers={"Authorization": token})

    return _Runner()


def _sum_metrics(turns: list[dict[str, Any]]) -> dict[str, Any]:
    totals = {
        key: sum(int((turn.get("metrics") or {}).get(key) or 0) for turn in turns)
        for key in ("model_calls", "model_attempts", "retries", "tool_calls", "delegate_calls",
                    "input_tokens", "output_tokens")
    }
    totals["trace_complete"] = (
        all(bool((turn.get("metrics") or {}).get("trace_complete")) for turn in turns)
        if turns else False
    )
    return totals


def _turn_payload_summary(payload: dict[str, Any]) -> dict[str, Any]:
    decision = payload.get("decision") or {}
    return {
        "status": decision.get("status"),
        "tool_calls": decision.get("tool_calls"),
        "suggestion_count": len(decision.get("suggestions") or []),
        "error_count": len(decision.get("errors") or []),
        "errors": decision.get("errors") or [],
        "limitations": decision.get("limitations") or [],
    }


def run_case_attempt(
    client,
    token: str,
    case: dict[str, Any],
    *,
    attempt: int = 1,
    retries: int = 1,
) -> dict[str, Any]:
    runner = _make_runner(client, token)
    session_id: str | None = None
    turn_records: list[dict[str, Any]] = []
    turn_payloads: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    failed_early: str | None = None
    try:
        for turn_index, turn_spec in enumerate(case["turns"], start=1):
            body: dict[str, Any] = {"text": turn_spec["text"]}
            if session_id is not None and not turn_spec.get("idempotency_key"):
                body["session_id"] = session_id
            if turn_spec.get("location") is not None:
                body["location"] = turn_spec["location"]
            key = turn_spec.get("idempotency_key")
            resp = None
            elapsed_ms = 0
            for _ in range(max(0, retries) + 2):
                started = time.monotonic()
                resp = _turn(client, token, body, key=key)
                elapsed_ms = round((time.monotonic() - started) * 1000)
                if resp.status_code == 200 or resp.status_code not in (503, 504):
                    break
            assert resp is not None
            metrics = _collect_metrics(runner, resp, elapsed_ms)
            trace_view = metrics.pop("trace_view", None)
            trace_id = metrics.get("trace_id") or resp.headers.get("X-Trace-Id")
            all_metrics.append(metrics)
            try:
                body_json = resp.json()
            except ValueError:
                body_json = {}
            payload = (body_json.get("data") or {}) if isinstance(body_json, dict) else {}
            request_record: dict[str, Any] = {"text": turn_spec["text"]}
            if turn_spec.get("location") is not None:
                request_record["location"] = turn_spec["location"]
            if key is not None:
                request_record["idempotency_key"] = key
            turn_record: dict[str, Any] = {
                "schema_version": 1,
                "record_type": "trajectory_turn",
                "case_id": case["case_id"],
                "bucket": case.get("bucket"),
                "split": case.get("split", "train_pool"),
                "attempt": attempt,
                "turn_index": turn_index,
                "turn_count": len(case["turns"]),
                "request": request_record,
                "trace_id": trace_id,
                "http_status": resp.status_code,
                "agent_error": resp.headers.get("X-LocalLife-Agent-Error"),
                "duration_ms": elapsed_ms,
                "conditions": payload.get("conditions") if resp.status_code == 200 else None,
                "decision": _turn_payload_summary(payload) if resp.status_code == 200 else None,
                "metrics": {key: metrics.get(key) for key in METRIC_KEYS},
                "trace_failures": extract_trace_failures(trace_view),
                "capture": {"intent_model_calls": [], "agent_model_calls": []},
            }
            turn_records.append(turn_record)
            if resp.status_code != 200:
                failed_early = (
                    f"HTTP {resp.status_code}: error_code={resp.headers.get('X-LocalLife-Agent-Error')}"
                )
                break
            turn_payloads.append(payload)
            if payload.get("session_id") and session_id is None:
                session_id = payload["session_id"]

        if failed_early is not None:
            failures = [failed_early]
            passed = False
            inconclusive = bool(turn_records and turn_records[-1]["http_status"] in (503, 504))
        else:
            failures = evaluate_assertions(
                case.get("assert") or {},
                last_payload=turn_payloads[-1] if turn_payloads else {},
                turn_payloads=turn_payloads,
                last_metrics=all_metrics[-1] if all_metrics else {},
                all_metrics=all_metrics,
            )
            passed = not failures
            inconclusive = False
        for record in turn_records:
            record["case_passed"] = passed
            record["case_inconclusive"] = inconclusive
            record["case_failures"] = failures
        return {
            "case_id": case["case_id"],
            "bucket": case.get("bucket"),
            "case": case,
            "attempt": attempt,
            "passed": passed,
            "inconclusive": inconclusive,
            "infrastructure_error": False,
            "failures": failures,
            "turns": turn_records,
            "metrics": _sum_metrics(turn_records),
        }
    except Exception as exc:
        failures = [f"{type(exc).__name__}: {exc}"]
        for record in turn_records:
            record["case_passed"] = False
            record["case_inconclusive"] = False
            record["case_failures"] = failures
        return {
            "case_id": case["case_id"],
            "bucket": case.get("bucket"),
            "case": case,
            "attempt": attempt,
            "passed": False,
            "inconclusive": False,
            "infrastructure_error": True,
            "failures": failures,
            "turns": turn_records,
            "metrics": _sum_metrics(turn_records),
        }


def load_capture_events(directory: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    if not directory.exists():
        return grouped
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            trace_id = str(event.get("trace_id") or "")
            if not trace_id:
                continue
            bucket = grouped.setdefault(trace_id, {"intent_model_calls": [], "agent_model_calls": []})
            kind = event.get("kind")
            if kind == "intent_model_call":
                bucket["intent_model_calls"].append(event)
            elif kind == "agent_model_call":
                bucket["agent_model_calls"].append(event)
    for bucket in grouped.values():
        for events in bucket.values():
            events.sort(key=lambda item: int(item.get("seq") or 0))
    return grouped


def turn_is_clean(turn: dict[str, Any]) -> bool:
    if turn.get("http_status") != 200:
        return False
    decision = turn.get("decision") or {}
    if decision.get("status") not in CLEAN_STATUSES:
        return False
    failures = turn.get("trace_failures") or {}
    if failures.get("rejects_by_code"):
        return False
    if failures.get("verify_failed") or failures.get("voucher_snapshot_missing"):
        return False
    if failures.get("other_error_codes"):
        return False
    return True


def attempt_is_clean(attempt: dict[str, Any]) -> bool:
    turns = attempt.get("turns") or []
    return bool(attempt.get("passed")) and bool(turns) and all(turn_is_clean(turn) for turn in turns)


def classify_prompt(attempts: list[dict[str, Any]]) -> str:
    if any(attempt.get("passed") for attempt in attempts):
        return "passed"
    if any(attempt.get("inconclusive") or attempt.get("infrastructure_error") for attempt in attempts):
        return "transient"
    return "teacher_fail"


def _merge_taxonomies(turns: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: Counter[str] = Counter()
    by_code: Counter[str] = Counter()
    other: Counter[str] = Counter()
    verify_failed = 0
    voucher_missing = 0
    for turn in turns:
        failures = turn.get("trace_failures") or {}
        by_category.update(failures.get("rejects_by_category") or {})
        by_code.update(failures.get("rejects_by_code") or {})
        other.update(failures.get("other_error_codes") or {})
        verify_failed += int(failures.get("verify_failed") or 0)
        voucher_missing += int(failures.get("voucher_snapshot_missing") or 0)
    return {
        "rejects_by_category": dict(by_category),
        "rejects_by_code": dict(by_code),
        "verify_failed": verify_failed,
        "voucher_snapshot_missing": voucher_missing,
        "other_error_codes": dict(other),
    }


def build_export(
    attempt_results: list[dict[str, Any]],
    capture_events: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    dataset_sha256: str,
    model: str | None = None,
    base_url: str | None = None,
    attempts_requested: int = 1,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    raw_records: list[dict[str, Any]] = []
    clean_records: list[dict[str, Any]] = []
    cleanup_records: list[dict[str, Any]] = []
    teacher_fail_cases: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in attempt_results:
        grouped.setdefault(str(result.get("case_id")), []).append(result)

    case_outcomes: Counter[str] = Counter()
    attempt_outcomes: Counter[str] = Counter()
    buckets: dict[str, dict[str, int]] = {}
    for case_id, attempts in grouped.items():
        for attempt in attempts:
            for turn in attempt.get("turns") or []:
                trace_id = turn.get("trace_id")
                capture = capture_events.get(str(trace_id)) if trace_id else None
                if capture is not None:
                    turn["capture"] = {
                        "intent_model_calls": capture.get("intent_model_calls", []),
                        "agent_model_calls": capture.get("agent_model_calls", []),
                    }
                raw_records.append(turn)
        outcome = classify_prompt(attempts)
        case_outcomes[outcome] += 1
        bucket_name = str(attempts[0].get("bucket") or "uncategorized")
        bucket_stats = buckets.setdefault(bucket_name, {
            "cases": 0, "passed": 0, "teacher_fail": 0, "transient": 0,
        })
        bucket_stats["cases"] += 1
        bucket_stats[outcome] = bucket_stats.get(outcome, 0) + 1
        for attempt in attempts:
            if attempt.get("passed"):
                if attempt_is_clean(attempt):
                    attempt_outcomes["passed_clean"] += 1
                    for turn in attempt.get("turns") or []:
                        turn["training_eligible"] = True
                        clean_records.append(turn)
                else:
                    attempt_outcomes["passed_needs_cleanup"] += 1
                    for turn in attempt.get("turns") or []:
                        turn["training_eligible"] = False
                        cleanup_records.append(turn)
            elif attempt.get("inconclusive") or attempt.get("infrastructure_error"):
                attempt_outcomes["transient"] += 1
            else:
                attempt_outcomes["failed"] += 1
        if outcome == "teacher_fail":
            teacher_fail_cases.append({
                "schema_version": 1,
                "record_type": "teacher_fail_case",
                "split": "teacher_fail_eval",
                "case_id": case_id,
                "bucket": attempts[0].get("bucket"),
                "case": attempts[0].get("case"),
                "attempts": [
                    {
                        "attempt": attempt.get("attempt"),
                        "passed": bool(attempt.get("passed")),
                        "failures": attempt.get("failures") or [],
                        "trace_ids": [turn.get("trace_id") for turn in attempt.get("turns") or []],
                        "decision_statuses": [
                            (turn.get("decision") or {}).get("status") for turn in attempt.get("turns") or []
                        ],
                        "taxonomy": _merge_taxonomies(attempt.get("turns") or []),
                        "metrics": attempt.get("metrics") or {},
                    }
                    for attempt in attempts
                ],
            })

    summary = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_sha256,
        "model": model,
        "base_url": base_url,
        "orchestration": "single_agent",
        "attempts_requested": attempts_requested,
        "cases": len(grouped),
        "attempts_total": len(attempt_results),
        "case_outcomes": dict(case_outcomes),
        "attempt_outcomes": dict(attempt_outcomes),
        "trajectory_turns": {
            "total": len(raw_records),
            "clean": len(clean_records),
            "needs_cleanup": len(cleanup_records),
        },
        "buckets": buckets,
        "sft_clean_case_ids": sorted({record["case_id"] for record in clean_records}),
        "teacher_fail_case_ids": [record["case_id"] for record in teacher_fail_cases],
    }
    files = {
        "raw.jsonl": raw_records,
        "sft-clean.jsonl": clean_records,
        "needs-cleanup.jsonl": cleanup_records,
        "teacher-fail.jsonl": teacher_fail_cases,
    }
    return summary, files


def write_export(output_dir: Path, summary: dict[str, Any], files: dict[str, list[dict[str, Any]]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in files.items():
        content = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        with (output_dir / name).open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    with (output_dir / "summary.json").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TRAIN_POOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--case-delay", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--no-mock-youju", action="store_true")
    args = parser.parse_args()
    attempts = max(1, int(args.attempts))

    cases, dataset_sha256 = load_dataset(args.dataset, limit=args.limit)
    output_dir = args.output_dir.resolve()
    capture_dir = output_dir / "capture"
    capture_dir.mkdir(parents=True, exist_ok=True)
    for stale in capture_dir.glob("*.jsonl"):
        stale.unlink()

    env = {
        "LOCALLIFE_AGENT_ORCHESTRATION": "single_agent",
        TRAJECTORY_DIR_ENV: str(capture_dir),
    }
    if not args.no_mock_youju:
        env.update(_mock_youju_env())
    attempt_results: list[dict[str, Any]] = []
    added_rows: dict[str, int] = {}
    overlay_rows: dict[str, int] = {}
    with _env_overrides(env):
        with isolated_environment(real_model=True) as server:
            added_rows = seed_expanded(server)
            overlay_rows = seed_eval_overlays(server)
            server.start()
            with _client(server, timeout=args.timeout) as client:
                token, _ = _login(client, "13900000041")
                for idx, case in enumerate(cases):
                    if idx > 0 and args.case_delay > 0:
                        time.sleep(args.case_delay)
                    for attempt in range(1, attempts + 1):
                        attempt_results.append(
                            run_case_attempt(client, token, case, attempt=attempt, retries=args.retries)
                        )
    capture_events = load_capture_events(capture_dir)
    summary, files = build_export(
        attempt_results,
        capture_events,
        dataset_sha256=dataset_sha256,
        model=os.getenv("LOCALLIFE_AGENT_MODEL", "").strip() or None,
        base_url=os.getenv("LOCALLIFE_AGENT_BASE_URL", "").strip() or None,
        attempts_requested=attempts,
    )
    summary.update({
        "dataset": str(args.dataset),
        "mock_youju": not args.no_mock_youju,
        "added_rows": added_rows,
        "overlay_rows": overlay_rows,
    })
    write_export(output_dir, summary, files)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
