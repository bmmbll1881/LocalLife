"""Unit tests for trajectory export classification and file layout."""

from __future__ import annotations

import json

from scripts.export_trajectories import (
    attempt_is_clean,
    build_export,
    classify_prompt,
    load_capture_events,
    turn_is_clean,
    write_export,
)


def _turn(trace_id: str, *, case_id: str = "train_case", attempt: int = 1,
          status: str = "completed", rejects: dict | None = None,
          http_status: int = 200) -> dict:
    return {
        "schema_version": 1,
        "record_type": "trajectory_turn",
        "case_id": case_id,
        "bucket": "category_search",
        "split": "train_pool",
        "attempt": attempt,
        "turn_index": 1,
        "turn_count": 1,
        "request": {"text": "两个人想找家常菜，人均预算 90 元。"},
        "trace_id": trace_id,
        "http_status": http_status,
        "agent_error": None,
        "duration_ms": 100,
        "conditions": {},
        "decision": {"status": status, "tool_calls": 2, "suggestion_count": 1, "error_count": 0,
                     "errors": [], "limitations": []},
        "metrics": {"trace_complete": True, "model_calls": 2, "input_tokens": 100, "output_tokens": 20},
        "trace_failures": {
            "rejects_by_category": {},
            "rejects_by_code": rejects or {},
            "verify_failed": 0,
            "voucher_snapshot_missing": 0,
            "other_error_codes": {},
        },
        "capture": {"intent_model_calls": [], "agent_model_calls": []},
    }


def _attempt(case_id: str, trace_id: str, *, attempt: int = 1, passed: bool,
             inconclusive: bool = False, infrastructure_error: bool = False,
             rejects: dict | None = None, http_status: int = 200) -> dict:
    case = {
        "case_id": case_id,
        "bucket": "category_search",
        "split": "train_pool",
        "turns": [{"text": "两个人想找家常菜，人均预算 90 元。"}],
        "assert": {"status": "completed", "min_suggestions": 1},
    }
    return {
        "case_id": case_id,
        "bucket": "category_search",
        "case": case,
        "attempt": attempt,
        "passed": passed,
        "inconclusive": inconclusive,
        "infrastructure_error": infrastructure_error,
        "failures": [] if passed else ["failed"],
        "turns": [_turn(trace_id, case_id=case_id, attempt=attempt, rejects=rejects,
                        http_status=http_status)],
        "metrics": {"trace_complete": True},
    }


def test_clean_and_cleanup_classification():
    clean = _attempt("case-clean", "trace-clean", passed=True)
    assert turn_is_clean(clean["turns"][0])
    assert attempt_is_clean(clean)

    noisy = _attempt("case-noisy", "trace-noisy", passed=True, rejects={"invalid_input": 1})
    assert not turn_is_clean(noisy["turns"][0])
    assert not attempt_is_clean(noisy)

    needs_input = _attempt("case-missing", "trace-missing", passed=True)
    needs_input["turns"][0]["decision"]["status"] = "needs_input"
    assert attempt_is_clean(needs_input)


def test_prompt_outcomes_and_export_files(tmp_path):
    attempts = [
        _attempt("case-clean", "trace-clean", passed=True),
        _attempt("case-noisy", "trace-noisy", passed=True, rejects={"already_searched": 1}),
        _attempt("case-fail", "trace-fail", passed=False),
        _attempt("case-transient", "trace-transient", passed=False, inconclusive=True),
    ]
    assert classify_prompt([attempts[0]]) == "passed"
    assert classify_prompt([attempts[1]]) == "passed"
    assert classify_prompt([attempts[2]]) == "teacher_fail"
    assert classify_prompt([attempts[3]]) == "transient"
    assert classify_prompt([
        _attempt("case-mixed", "trace-mixed-1", attempt=1, passed=False),
        _attempt("case-mixed", "trace-mixed-2", attempt=2, passed=True),
    ]) == "passed"

    capture_events = {
        "trace-clean": {
            "intent_model_calls": [{"kind": "intent_model_call", "seq": 1, "trace_id": "trace-clean"}],
            "agent_model_calls": [{"kind": "agent_model_call", "seq": 2, "trace_id": "trace-clean"}],
        },
    }
    summary, files = build_export(
        attempts + [
            _attempt("case-mixed", "trace-mixed-1", attempt=1, passed=False),
            _attempt("case-mixed", "trace-mixed-2", attempt=2, passed=True),
        ],
        capture_events,
        dataset_sha256="0" * 64,
        model="teacher",
        attempts_requested=1,
    )
    assert summary["case_outcomes"] == {"passed": 3, "teacher_fail": 1, "transient": 1}
    assert summary["attempt_outcomes"] == {
        "passed_clean": 2, "passed_needs_cleanup": 1, "failed": 2, "transient": 1,
    }
    assert [record["case_id"] for record in files["sft-clean.jsonl"]] == ["case-clean", "case-mixed"]
    assert [record["case_id"] for record in files["needs-cleanup.jsonl"]] == ["case-noisy"]
    assert len(files["teacher-fail.jsonl"]) == 1
    assert files["teacher-fail.jsonl"][0]["case_id"] == "case-fail"
    assert files["teacher-fail.jsonl"][0]["case"]["case_id"] == "case-fail"
    assert files["raw.jsonl"][0]["capture"]["intent_model_calls"][0]["seq"] == 1

    write_export(tmp_path, summary, files)
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "teacher-fail.jsonl").exists()
    written = [json.loads(line) for line in (tmp_path / "sft-clean.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [record["case_id"] for record in written] == ["case-clean", "case-mixed"]
    assert written[0]["capture"]["agent_model_calls"][0]["seq"] == 2


def test_load_capture_events_groups_and_sorts(tmp_path):
    (tmp_path / "trace-a.jsonl").write_text(
        json.dumps({"kind": "agent_model_call", "seq": 2, "trace_id": "trace-a"}) + "\n"
        + json.dumps({"kind": "intent_model_call", "seq": 1, "trace_id": "trace-a"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "trace-b.jsonl").write_text(
        "not-json\n" + json.dumps({"kind": "intent_model_call", "seq": 1, "trace_id": "trace-b"}) + "\n",
        encoding="utf-8",
    )
    grouped = load_capture_events(tmp_path)
    assert list(grouped.keys()) == ["trace-a", "trace-b"]
    assert [event["seq"] for event in grouped["trace-a"]["intent_model_calls"]] == [1]
    assert [event["seq"] for event in grouped["trace-a"]["agent_model_calls"]] == [2]
    assert len(grouped["trace-b"]["intent_model_calls"]) == 1
