"""Paired model evaluation over isolated Uvicorn, MySQL and Redis."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone

from scripts.agent_recovery_cases import (
    BASE, _client, _login, _turn, isolated_environment,
)


def expected(conditions, shops=(), *, missing=(), bill=False, amount=None):
    body = {"conditions": conditions}
    if bill:
        body.update(bill_amount_fen=12000, conditions_confirmed=True)
    return body, shops, missing, amount


CASES = {
    "budget_update": (
        expected(BASE, (1, 3), bill=True, amount=11000),
        expected({"budget_per_person_fen": 5000}, (3,), amount="requires_conditions"),
        expected({"budget_per_person_fen": 12000}, (1, 2, 3), amount="requires_conditions"),
    ),
    "no_budget": (expected({"people": 2, "preference_text": "美食"}, (1, 2, 3)),),
    "threshold_price": (expected(BASE | {"budget_per_person_fen": 6000}, (1, 3)),),
    "zero_budget": (expected(BASE | {"budget_per_person_fen": 0}, (3,)),),
    "name_route": (expected(BASE | {"preference_text": "美食小馆"}, (1,)),),
    "type_change": (
        expected(BASE, (1, 3)), expected({"preference_text": "休闲"}, (4,)),
    ),
    "missing_people": (expected({"preference_text": "美食"}, missing=("people",)),),
    "missing_preference": (expected({"people": 2}, missing=("preference_text",)),),
    "missing_radius": (expected(BASE | {"longitude": 120.0, "latitude": 30.0}, missing=("radius_m",)),),
    "bill_without_confirmation": (
        ({"conditions": BASE, "bill_amount_fen": 12000}, (1, 3), (), "requires_conditions"),
    ),
}

TEXT_FIXTURE = Path(__file__).with_name("step11_text_fixture.json").read_bytes().replace(b"\r\n", b"\n")
TEXT_FIXTURE_SHA256 = "0535ba261470c246f76ef2208aad86aa109266cb3ec2409593f1ff76ed88e138"
TEXT_CASES = json.loads(TEXT_FIXTURE)


def metrics(response, started):
    row = {"http": response.status_code, "duration_ms": round((time.monotonic() - started) * 1000)}
    for name in ("calls", "attempts", "usage-responses", "input-tokens", "output-tokens"):
        raw = response.headers.get(f"x-locallife-model-{name}")
        row[name.replace("-", "_")] = int(raw) if raw is not None else None
    return row


def check_decision(data, shops, missing, amount):
    decision = data["decision"]
    assert decision["status"] == ("needs_input" if missing else "completed")
    assert tuple(decision["missing"]) == missing
    suggestions = {item["shop_id"]: item for item in decision["suggestions"]}
    assert sorted(suggestions) == sorted(shops)
    for shop, item in suggestions.items():
        assert item["citations"] == (["blog:101"] if shop == 1 else [])
        assert set(item["voucher_ids"]) <= ({201} if shop == 1 else set())
        assert item["budget_match"]["status"] != "over_budget"
    expenses = decision["expenses"]
    if amount == "requires_conditions":
        assert len(expenses) == 1
        assert expenses[0]["assessment"] == amount and expenses[0]["estimated_amount"] is None
    elif amount is not None:
        assert len(expenses) == 1 and expenses[0]["estimated_amount"] == amount
        assert type(expenses[0]["estimated_amount"]) is int
    else:
        assert not expenses
    assert all(entry["eligibility"] == "unverified" and not entry["transaction_performed"] for entry in expenses)


def evaluate(server, rows, *, groups=("A", "B", "C")):
    with _client(server, 40) as client:
        token, _ = _login(client, "13900000021")
        for case_id, turns in CASES.items():
            for repeat in range(1, 4):
                for group, mode in (("A", "supervisor"), ("B", "model_planner")):
                    if group not in groups:
                        continue
                    session_id = None
                    for number, (body, shops, missing, amount) in enumerate(turns, 1):
                        started = time.monotonic()
                        response = _turn(client, token, dict(body, orchestration=mode, session_id=session_id))
                        row = metrics(response, started) | {
                            "case": case_id, "group": group, "repeat": repeat, "turn": number,
                            "passed": False,
                        }
                        rows.append(row)
                        if not response.is_success:
                            break
                        data = response.json()["data"]
                        session_id = data["session_id"]
                        decision = data["decision"]
                        row["tool_calls"] = decision["tool_calls"]
                        row["error_codes"] = [error["code"] for error in decision["errors"]]
                        row["expert_steps"] = decision["steps"]
                        try:
                            check_decision(data, shops, missing, amount)
                            assert not row["error_codes"]
                            assert row["attempts"] is not None
                            assert bool(row["attempts"]) == (group == "B" and bool(shops))
                        except AssertionError:
                            continue
                        row["passed"] = True
        if "C" not in groups:
            return
        for case_id, prompt, people, budget, keyword, shops in TEXT_CASES:
            for repeat in range(1, 4):
                started = time.monotonic()
                response = _turn(client, token, {"text": prompt, "orchestration": "supervisor"})
                row = metrics(response, started) | {
                    "case": case_id, "group": "C", "repeat": repeat, "turn": 1, "passed": False,
                }
                rows.append(row)
                if response.is_success:
                    data = response.json()["data"]
                    row["tool_calls"] = data["decision"]["tool_calls"]
                    row["decision_status"] = data["decision"]["status"]
                    row["error_codes"] = [error["code"] for error in data["decision"]["errors"]]
                    conditions = data["conditions"]
                    preference = conditions.get("preference_text") or ""
                    extracted_keyword = conditions.get("search_keyword")
                    # Only synthetic fixture text can appear in the report.
                    row["extracted"] = {
                        "people": conditions.get("people"),
                        "budget_per_person_fen": conditions.get("budget_per_person_fen"),
                        "preference_text": preference if preference and preference in prompt else None,
                        "search_keyword": extracted_keyword if extracted_keyword is not None and extracted_keyword in prompt else None,
                    }
                    row["field_matches"] = {
                        "people": conditions.get("people") == people,
                        "budget_per_person_fen": conditions.get("budget_per_person_fen") == budget,
                        "preference_text": keyword in preference and preference in prompt,
                        "search_keyword": conditions.get("search_keyword") == keyword,
                    }
                    row["recommendations"] = [item["shop_id"] for item in data["decision"]["suggestions"]]
                    row["missing"] = data["decision"]["missing"]
                    try:
                        missing = ("people",) if people is None else ()
                        check_decision(data, shops, missing, None)
                    except AssertionError:
                        row["route_passed"] = False
                    else:
                        row["route_passed"] = not row["error_codes"]
                    row["passed"] = row["route_passed"] and all(row["field_matches"].values()) and bool(row["attempts"])


def summarize(rows):
    durations = sorted(row["duration_ms"] for row in rows)
    return {
        "rounds": len(rows), "passed": sum(row["passed"] for row in rows),
        "route_passed": (
            sum(row.get("route_passed", False) for row in rows)
            if any("route_passed" in row for row in rows) else None
        ),
        "http_errors": sum(not 200 <= row["http"] < 300 for row in rows),
        "p50_ms": durations[(len(durations) - 1) // 2] if durations else None,
        "p95_ms": durations[(95 * len(durations) + 99) // 100 - 1] if durations else None,
        "tool_calls": (
            sum(row["tool_calls"] for row in rows)
            if rows and all(row.get("tool_calls") is not None for row in rows) else None
        ),
        "model_attempts": sum(row["attempts"] or 0 for row in rows),
        "retries": sum(max(0, (row["attempts"] or 0) - (row["calls"] or 0)) for row in rows),
        "usage_responses": sum(row["usage_responses"] or 0 for row in rows),
        "input_tokens": sum(row["input_tokens"] or 0 for row in rows),
        "output_tokens": sum(row["output_tokens"] or 0 for row in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-model", type=Path, metavar="REPORT", required=True)
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    if sha256(TEXT_FIXTURE).hexdigest() != TEXT_FIXTURE_SHA256:
        parser.error("The frozen text fixture does not match its SHA256.")
    rows = []
    try:
        with isolated_environment(real_model=True) as server:
            server.start()
            evaluate(server, rows, groups=("C",) if args.text_only else ("A", "B", "C"))
    finally:
        fixture = json.dumps(
            TEXT_CASES if args.text_only else [CASES, TEXT_CASES],
            ensure_ascii=False, sort_keys=True,
        ).encode()
        report = {
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "mode": "real_model_http",
            "configured_model": os.getenv("LOCALLIFE_AGENT_MODEL"),
            "case_matrix_sha256": sha256(fixture).hexdigest(),
            "text_fixture_sha256": sha256(TEXT_FIXTURE).hexdigest(),
            "isolated_seed_source_sha256": sha256(
                Path(__file__).with_name("agent_recovery_cases.py").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            "billed_cost": None, "estimated_cost": None,
            "cost_reason": "No billing export or verified provider price for this configuration.",
            "summary": {group: summarize([row for row in rows if row["group"] == group]) for group in "ABC"},
            "rounds": rows,
        }
        args.real_model.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"]))
    summary = report["summary"]
    structured_rounds = 3 * sum(map(len, CASES.values()))
    structured_passed = args.text_only or all(
        summary[group]["rounds"] == summary[group]["passed"] == structured_rounds for group in "AB"
    )
    text_rounds = 3 * len(TEXT_CASES)
    # Score field accuracy separately from the end-to-end business gate.
    text_passed = summary["C"]["rounds"] == summary["C"]["route_passed"] == text_rounds
    return int(not (structured_passed and text_passed))


if __name__ == "__main__":
    raise SystemExit(main())
