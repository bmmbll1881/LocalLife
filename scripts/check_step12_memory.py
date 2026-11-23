"""Paired model-text evaluation using a fixed Supervisor and isolated real storage."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import time

from scripts.agent_recovery_cases import _client, _data, _login, _turn, isolated_environment
from scripts.check_step11_model_http import check_decision, metrics


# None means cold start. Each tuple fixes the originating decision, follow-up text,
# expected effective people/budget and ordered set of eligible recommendations.
CASES = (
    ("remember_budget", "美食", "两个人想找美食。", 2, 10000, (1, 3), True),
    ("remember_people", "美食", "想看看美食，人均预算50元。", 2, 5000, (3,), True),
    ("explicit_override", "美食", "两个人想找美食，人均预算100元。", 2, 10000, (1, 3), False),
    ("irrelevant_episode", "美食", "两位，想找一家休闲店，人均100元。", 2, 10000, (4,), False),
    ("cold_start", None, "麻烦给我们两位看看美食，每人100元。", 2, 10000, (1, 3), False),
    ("named_search", "美食", "我们两位想去美食小馆，每人预算100元。", 2, 10000, (1,), False),
)
REPEATS = 3


def _check(data, name, people, budget, shops, needs_memory, enabled, source):
    values = data["conditions"]
    sources = data.get("memory", [])
    assert data["orchestration"] == "supervisor"
    if needs_memory and not enabled:
        if name == "remember_people":
            check_decision(data, (), ("people",), None)
            assert values["people"] is None and values["budget_per_person_fen"] == budget
        else:
            check_decision(data, (1, 2, 3), (), None)
            assert values["people"] == people and values["budget_per_person_fen"] is None
        assert not sources
        return False
    check_decision(data, shops, (), None)
    assert values["people"] == people and values["budget_per_person_fen"] == budget
    if needs_memory:
        expected_field = "people" if name == "remember_people" else "budget_per_person_fen"
        assert len(sources) == 1 and sources[0]["fields"] == [expected_field]
        assert sources[0]["source"]["session_id"] == source and sources[0]["source"]["revision"] == 1
        assert data["explicit_conditions"][expected_field] is None
    else:
        assert not sources
    return True


def _evaluate(server, rows):
    server.start()
    with _client(server, timeout=40) as client:
        for repeat in range(REPEATS):
            for index, (name, category, prompt, people, budget, shops, needs_memory) in enumerate(CASES):
                token, _ = _login(client, f"139122{repeat * len(CASES) + index:05d}")
                source = None
                if category is not None:
                    seed = _data(_turn(client, token, {
                        "orchestration": "supervisor", "memory_enabled": True,
                        "conditions": {"people": 2, "preference_text": category, "budget_per_person_fen": 10000},
                    }, key="seed"))
                    check_decision(seed, (1, 3), (), None)
                    source = seed["session_id"]
                for enabled in (False, True) if repeat % 2 == 0 else (True, False):
                    started = time.monotonic()
                    res = _turn(client, token, {
                        "orchestration": "supervisor", "text": prompt, "memory_enabled": enabled,
                    }, key=f"pair-{enabled}")
                    row = {"case": name, "repeat": repeat + 1, "memory_enabled": enabled,
                           "memory_dependent": needs_memory, **metrics(res, started)}
                    rows.append(row)
                    try:
                        data = _data(res)
                        row["observed"] = {
                            "status": data["decision"]["status"], "missing": data["decision"]["missing"],
                            "people": data["conditions"]["people"],
                            "budget_per_person_fen": data["conditions"]["budget_per_person_fen"],
                            "search_keyword": data["conditions"].get("search_keyword"),
                            "shop_ids": [shop["shop_id"] for shop in data["decision"]["suggestions"]],
                            "memory_fields": [memory["fields"] for memory in data.get("memory", [])],
                        }
                        row["quality_passed"] = _check(data, name, people, budget, shops, needs_memory, enabled, source)
                        row["contract_passed"] = True
                    except AssertionError as error:
                        row.update(quality_passed=False, contract_passed=False, failure=type(error).__name__)


def _summary(rows, enabled):
    group = [row for row in rows if row["memory_enabled"] is enabled]
    latency = sorted(row["duration_ms"] for row in group)
    stable_cases = set()
    for name, *_ in CASES:
        attempts = [row for row in group if row["case"] == name]
        if len(attempts) == REPEATS and all(row["quality_passed"] for row in attempts):
            stable_cases.add(name)
    multi_turn_cases = {name for name, *_, needs_memory in CASES if needs_memory}
    return {
        "rounds": len(group), "contract_passed": sum(row["contract_passed"] for row in group),
        "quality_passed": sum(row["quality_passed"] for row in group),
        "multi_turn_stable_passed": len(stable_cases & multi_turn_cases),
        "all_stable_passed": len(stable_cases),
        "p50_ms": statistics.median(latency) if latency else None,
        "p95_ms": latency[(95 * len(latency) + 99) // 100 - 1] if latency else None,
        "http_errors": sum(row["http"] != 200 for row in group),
        "model_attempts": sum(row["attempts"] or 0 for row in group),
        "input_tokens": sum(row["input_tokens"] or 0 for row in group),
        "output_tokens": sum(row["output_tokens"] or 0 for row in group),
        "usage_responses": sum(row["usage_responses"] or 0 for row in group),
        "retries": sum((row["attempts"] or 0) - (row["calls"] or 0) for row in group),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    failure = None
    try:
        with isolated_environment(real_model=True) as server:
            _evaluate(server, rows)
    except Exception as error:
        # Service errors may contain connection configuration or request content.
        failure = type(error).__name__
    off, on = (_summary(rows, enabled) for enabled in (False, True))
    count = sum(case[-1] for case in CASES)
    uplift = 100 * (on["multi_turn_stable_passed"] - off["multi_turn_stable_passed"]) / count
    passed = (
        failure is None and all(group["rounds"] == group["contract_passed"] == len(CASES) * REPEATS
                                for group in (off, on))
        and on["all_stable_passed"] >= off["all_stable_passed"] and uplift >= 5
        and all(group["model_attempts"] >= group["rounds"] for group in (off, on))
    )
    report = {
        "observed_at": datetime.now(timezone.utc).isoformat(), "configured_model": os.getenv("LOCALLIFE_AGENT_MODEL"),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "case_matrix_sha256": sha256(json.dumps(CASES, ensure_ascii=False).encode()).hexdigest(),
        "orchestration": "supervisor", "repeats": REPEATS, "multi_turn_case_count": count,
        "off": off, "on": on, "multi_turn_uplift_pp": uplift, "passed": passed,
        "failure": failure, "billed_cost": None, "estimated_cost": None, "rounds": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("off", "on", "multi_turn_uplift_pp", "passed", "failure")}))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
