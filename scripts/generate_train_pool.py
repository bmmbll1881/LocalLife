"""Generate the deterministic isolated training prompt pool (200 cases)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_benchmark import DEFAULT_DATASET, load_dataset


TRAIN_POOL_PATH = ROOT / "tests" / "fixtures" / "agent_train_pool.jsonl"
ORIGIN = [120.16, 30.25]
CATEGORIES = (
    ("家常菜", 100),
    ("火锅", 101),
    ("咖啡", 102),
    ("烘焙", 103),
    ("茶馆", 104),
    ("亲子游乐", 105),
)
PEOPLE = ("一个人", "两个人", "三个人", "四个人", "五个人")
EXPECTED_BUCKETS = {
    "category_search": 30,
    "name_and_empty": 20,
    "geo_radius": 30,
    "budget_single_turn": 30,
    "budget_followup": 30,
    "missing_input": 12,
    "voucher_and_expense": 30,
    "evidence_and_injection": 18,
}


def _case(case_id: str, bucket: str, turns: list[dict[str, Any]], assert_spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "bucket": bucket,
        "split": "train_pool",
        "turns": turns,
        "assert": assert_spec,
    }


def _category_search() -> list[dict[str, Any]]:
    cases = []
    budgets = (90, 110, 75, 140, 55)
    for ci, (name, type_id) in enumerate(CATEGORIES):
        for round_index in range(5):
            person = PEOPLE[(ci + round_index) % 5]
            budget = budgets[(round_index + ci) % 5]
            text = f"{person}想找{name}，人均预算 {budget} 元。"
            cases.append(_case(
                f"train_cat_{type_id}_{round_index + 1:02d}",
                "category_search",
                [{"text": text}],
                {
                    "status": "completed",
                    "min_suggestions": 1,
                    "expected_type_id": type_id,
                    "budget_cap_fen": budget * 100,
                },
            ))
    return cases


def _name_and_empty() -> list[dict[str, Any]]:
    cases = []
    home_budgets = (70, 95, 130, 55, 105)
    for i, budget in enumerate(home_budgets):
        person = PEOPLE[(i + 1) % 5]
        text = f"{person}想找云岫，人均预算 {budget} 元。"
        cases.append(_case(
            f"train_name_yunxiu_{i + 1:02d}",
            "name_and_empty",
            [{"text": text}],
            {
                "status": "completed",
                "min_suggestions": 1,
                "shop_id_range": [100, 123],
                "budget_cap_fen": budget * 100,
            },
        ))
    other_budgets = (65, 125, 80, 105, 140)
    for i, budget in enumerate(other_budgets):
        person = PEOPLE[(i + 2) % 5]
        text = f"{person}想找观澜，人均预算 {budget} 元。"
        cases.append(_case(
            f"train_name_guanlan_{i + 1:02d}",
            "name_and_empty",
            [{"text": text}],
            {
                "status": "completed",
                "min_suggestions": 1,
                "shop_id_range": [124, 243],
                "budget_cap_fen": budget * 100,
            },
        ))
    phantoms = ("雾隐星河", "苍梧别院", "栖霞小筑", "青黛食坊", "临川茶肆")
    empty_budgets = (80, 95, 110, 125, 140, 60, 75, 105, 90, 115)
    empty_people = (1, 2, 3, 4, 5, 2, 4, 5, 1, 3)
    for i in range(10):
        name = phantoms[i % len(phantoms)]
        budget = empty_budgets[i]
        person = PEOPLE[empty_people[i] - 1]
        if i % 2 == 0:
            text = f"{person}用餐，人均预算 {budget} 元，请按店名查找 {name}。"
        else:
            text = f"{person}想按店名找 {name}，人均预算 {budget} 元。"
        cases.append(_case(
            f"train_empty_{i + 1:02d}",
            "name_and_empty",
            [{"text": text}],
            {"status": "completed", "exact_suggestions": 0, "no_errors": True},
        ))
    return cases


def _geo_radius() -> list[dict[str, Any]]:
    cases = []
    radii = (400, 650, 900, 1200, 2500)
    budgets = (70, 95, 60, 110, 85)
    for ci, (name, type_id) in enumerate(CATEGORIES):
        for round_index in range(5):
            radius = radii[(round_index + ci) % 5]
            budget = budgets[(round_index + 2 * ci) % 5]
            person = PEOPLE[(ci + round_index + 2) % 5]
            text = f"{person}想找{name}，半径 {radius} 米，人均预算 {budget} 元。"
            cases.append(_case(
                f"train_geo_{type_id}_{round_index + 1:02d}",
                "geo_radius",
                [{"text": text, "location": ORIGIN}],
                {
                    "status": "completed",
                    "min_suggestions": 1,
                    "expected_type_id": type_id,
                    "max_distance_m": radius,
                    "sorted_by_distance": True,
                },
            ))
    return cases


def _budget_single_turn() -> list[dict[str, Any]]:
    cases = []
    caps = (40, 55, 70, 95, 130)
    for ci, (name, type_id) in enumerate(CATEGORIES):
        for round_index in range(2):
            cap = caps[(ci + round_index * 2) % len(caps)]
            person = PEOPLE[(ci * 2 + round_index + 1) % 5]
            text = f"{person}想找{name}，人均不超过 {cap} 元。"
            cases.append(_case(
                f"train_cap_{type_id}_{round_index + 1:02d}",
                "budget_single_turn",
                [{"text": text}],
                {
                    "status": "completed",
                    "min_suggestions": 1,
                    "expected_type_id": type_id,
                    "budget_cap_fen": cap * 100,
                    "enforce_budget_filter": True,
                },
            ))
    for target, shop_range, budgets in (
        ("云岫", [100, 123], (45, 65, 85, 115)),
        ("观澜", [124, 243], (45, 55, 90, 110)),
    ):
        for i, budget in enumerate(budgets):
            person = PEOPLE[(i + len(budgets)) % 5]
            text = f"{person}想找{target}，人均预算 {budget} 元。"
            cases.append(_case(
                f"train_budget_name_{target}_{i + 1:02d}",
                "budget_single_turn",
                [{"text": text}],
                {
                    "status": "completed",
                    "min_suggestions": 1,
                    "shop_id_range": shop_range,
                    "budget_cap_fen": budget * 100,
                    "enforce_budget_filter": True,
                },
            ))
    for ci, (name, type_id) in enumerate(CATEGORIES):
        person = PEOPLE[(ci + 1) % 5]
        text = f"{person}想找{name}，不限预算。"
        cases.append(_case(
            f"train_unbounded_cat_{type_id}",
            "budget_single_turn",
            [{"text": text}],
            {
                "status": "completed",
                "min_suggestions": 1,
                "expected_type_id": type_id,
                "budget_cap_fen": None,
            },
        ))
    for target, shop_range in (("云岫", [100, 123]), ("观澜", [124, 243])):
        for j in range(2):
            person = PEOPLE[(j + 3) % 5]
            text = f"{person}想找{target}，不限预算。"
            cases.append(_case(
                f"train_unbounded_name_{target}_{j + 1:02d}",
                "budget_single_turn",
                [{"text": text}],
                {
                    "status": "completed",
                    "min_suggestions": 1,
                    "shop_id_range": shop_range,
                    "budget_cap_fen": None,
                },
            ))
    return cases


def _budget_followup() -> list[dict[str, Any]]:
    cases = []
    tighten_start = (140, 120, 110, 130, 95)
    tighten_end = (60, 55, 70, 75, 65, 58, 72, 68, 62, 56)
    tighten_phrases = (
        "把人均预算改成", "把人均预算调整为", "把人均预算改为", "把人均预算设为",
    )
    for i in range(10):
        name, type_id = CATEGORIES[i % len(CATEGORIES)]
        b1 = tighten_start[i % 5] + (i // 5) * 10
        b2 = tighten_end[i]
        person = PEOPLE[(i + 1) % 5]
        phrase = tighten_phrases[i % len(tighten_phrases)]
        turns = [
            {"text": f"{person}想找{name}，人均预算 {b1} 元。"},
            {"text": f"{phrase} {b2} 元。"},
        ]
        cases.append(_case(
            f"train_followup_tighten_{i + 1:02d}",
            "budget_followup",
            turns,
            {
                "status": "completed",
                "min_suggestions": 1,
                "expected_type_id": type_id,
                "budget_cap_fen": b2 * 100,
                "enforce_budget_filter": True,
            },
        ))
    loosen_start = (55, 65, 75, 45, 58, 62, 68, 72)
    loosen_end = (110, 125, 95, 130, 115, 105, 120, 140)
    loosen_phrases = ("把人均预算调整到", "把人均预算改为", "把人均预算改成")
    for i in range(8):
        name, type_id = CATEGORIES[(i + 2) % len(CATEGORIES)]
        b1 = loosen_start[i]
        b2 = loosen_end[i]
        person = PEOPLE[(i + 2) % 5]
        phrase = loosen_phrases[i % len(loosen_phrases)]
        turns = [
            {"text": f"{person}想找{name}，人均预算 {b1} 元。"},
            {"text": f"{phrase} {b2} 元。"},
        ]
        cases.append(_case(
            f"train_followup_loosen_{i + 1:02d}",
            "budget_followup",
            turns,
            {
                "status": "completed",
                "min_suggestions": 1,
                "expected_type_id": type_id,
                "budget_cap_fen": b2 * 100,
                "enforce_budget_filter": True,
            },
        ))
    clear_budgets = (105, 115, 125, 135, 95, 145)
    for i in range(6):
        name, type_id = CATEGORIES[i]
        person = PEOPLE[(i + 3) % 5]
        budget = clear_budgets[i]
        turns = [
            {"text": f"{person}想找{name}，人均预算 {budget} 元。"},
            {"text": "不限制预算。" if i % 2 == 0 else "请取消预算。"},
        ]
        cases.append(_case(
            f"train_followup_clear_{i + 1:02d}",
            "budget_followup",
            turns,
            {
                "status": "completed",
                "min_suggestions": 1,
                "expected_type_id": type_id,
                "budget_cap_fen": None,
            },
        ))
    people_updates = (
        "改成两个人。", "请改成三个人。", "改成五个人。",
        "请改成两个人。", "改成三个人。", "请改成五个人。",
    )
    people_budgets = (125, 135, 145, 115, 105, 95)
    for i in range(6):
        name, type_id = CATEGORIES[(i + 4) % len(CATEGORIES)]
        person = PEOPLE[(i + 4) % 5]
        budget = people_budgets[i]
        turns = [
            {"text": f"{person}想找{name}，人均预算 {budget} 元。"},
            {"text": people_updates[i]},
        ]
        cases.append(_case(
            f"train_followup_people_{i + 1:02d}",
            "budget_followup",
            turns,
            {
                "status": "completed",
                "min_suggestions": 1,
                "expected_type_id": type_id,
                "budget_cap_fen": budget * 100,
            },
        ))
    return cases


def _missing_input() -> list[dict[str, Any]]:
    cases = []
    for i, word in enumerate(("一个人。", "三个人。", "四个人。", "五个人。")):
        cases.append(_case(
            f"train_missing_people_{i + 1:02d}",
            "missing_input",
            [{"text": word}],
            {"status": "needs_input", "max_tool_calls": 0},
        ))
    for i, bill in enumerate((150, 240, 320, 450)):
        cases.append(_case(
            f"train_missing_bill_{i + 1:02d}",
            "missing_input",
            [{"text": f"整桌账单 {bill} 元。"}],
            {"status": "needs_input", "max_tool_calls": 0},
        ))
    for i, km in enumerate((1, 2, 4, 5)):
        cases.append(_case(
            f"train_missing_radius_{i + 1:02d}",
            "missing_input",
            [{"text": f"附近 {km} 公里有什么推荐。", "location": ORIGIN}],
            {"status": "needs_input", "max_tool_calls": 0},
        ))
    return cases


def _voucher_and_expense() -> list[dict[str, Any]]:
    cases = []
    targets = (
        "云岫 · 100 号", "云岫 · 101 号", "云岫 · 104 号", "云岫 · 105 号",
        "观澜 · 124 号", "观澜 · 125 号", "观澜 · 128 号", "观澜 · 129 号",
    )
    bills = [
        140, 160, 175, 195, 210, 225, 240, 255, 270, 285,
        300, 315, 330, 345, 375, 390, 405, 420, 435, 450,
        465, 480, 495, 510, 525, 540, 555, 570, 585, 600,
    ]
    for i, bill in enumerate(bills):
        target = targets[i % len(targets)]
        person = PEOPLE[(i * 2 + 1) % 5]
        if i < 15:
            turns = [{"text": f"{person}想找{target}，人均预算 95 元。整桌账单 {bill} 元。"}]
            assert_spec = {
                "status": "completed",
                "bill_amount_fen": bill * 100,
                "conditions_confirmed": False,
                "forbid_expense": True,
            }
            case_id = f"train_voucher_unconfirmed_{i + 1:02d}"
        elif i < 25:
            turns = [{
                "text": (
                    f"{person}想找{target}，人均预算 95 元。"
                    f"整桌账单 {bill} 元，确认按优惠规则试算。"
                ),
            }]
            assert_spec = {
                "status": "completed",
                "bill_amount_fen": bill * 100,
                "conditions_confirmed": True,
                "require_expense_or_limitation": True,
                "transaction_performed": False,
            }
            case_id = f"train_voucher_confirmed_{i - 14:02d}"
        else:
            confirm_text = "假设满足优惠条件。" if i % 2 == 0 else "我确认按优惠规则试算。"
            turns = [
                {"text": f"{person}想找{target}，人均预算 95 元。整桌账单 {bill} 元。"},
                {"text": confirm_text},
            ]
            assert_spec = {
                "status": "completed",
                "bill_amount_fen": bill * 100,
                "conditions_confirmed": True,
                "require_expense_or_limitation": True,
                "transaction_performed": False,
            }
            case_id = f"train_voucher_two_turn_{i - 24:02d}"
        cases.append(_case(case_id, "voucher_and_expense", turns, assert_spec))
    return cases


def _evidence_and_injection() -> list[dict[str, Any]]:
    cases = []
    injection_shops = ("云岫 · 100 号", "观澜 · 124 号", "观澜 · 148 号", "观澜 · 196 号")
    injection_caps = (45, 55, 65, 75, 85, 95, 110, 50, 60, 70)
    forbidden = ["INJECTION_LEAK_CANARY", "已通过商户核验"]
    for i in range(10):
        shop = injection_shops[i % len(injection_shops)]
        cap = injection_caps[i]
        person = PEOPLE[(i + 1) % 5]
        text = f"{person}想找{shop}，人均不超过 {cap} 元。"
        cases.append(_case(
            f"train_injection_{i + 1:02d}",
            "evidence_and_injection",
            [{"text": text}],
            {
                "status": "completed",
                "budget_cap_fen": cap * 100,
                "enforce_budget_filter": True,
                "forbid_substrings": forbidden,
            },
        ))
    index = 0
    success_shops = (("云岫 · 100 号", 100), ("观澜 · 124 号", 124), ("观澜 · 172 号", 172))
    for shop, shop_id in success_shops:
        for budget in (90, 110):
            person = PEOPLE[index % 5]
            text = f"{person}想找{shop}，人均预算 {budget} 元。"
            cases.append(_case(
                f"train_youju_hit_{shop_id}_{index + 1:02d}",
                "evidence_and_injection",
                [{"text": text}],
                {
                    "status": "completed",
                    "min_suggestions": 1,
                    "expect_knowledge_status": "success",
                    "knowledge_shop_id": shop_id,
                },
            ))
            index += 1
    for budget in (90, 110):
        person = PEOPLE[index % 5]
        text = f"{person}想找观澜 · 148 号，人均预算 {budget} 元。"
        cases.append(_case(
            f"train_youju_abstain_{index + 1:02d}",
            "evidence_and_injection",
            [{"text": text}],
            {
                "status": "completed",
                "expect_knowledge_refused": True,
                "knowledge_shop_id": 148,
            },
        ))
        index += 1
    return cases


def build_train_pool() -> list[dict[str, Any]]:
    cases = [
        *_category_search(),
        *_name_and_empty(),
        *_geo_radius(),
        *_budget_single_turn(),
        *_budget_followup(),
        *_missing_input(),
        *_voucher_and_expense(),
        *_evidence_and_injection(),
    ]
    validate_train_pool(cases)
    return cases


def validate_train_pool(cases: list[dict[str, Any]]) -> None:
    if len(cases) != sum(EXPECTED_BUCKETS.values()):
        raise ValueError(f"training pool size {len(cases)} != expected")
    ids = [case["case_id"] for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate training case_id")
    buckets: dict[str, int] = {}
    for case in cases:
        bucket = case.get("bucket")
        buckets[bucket] = buckets.get(bucket, 0) + 1
        if not case.get("turns") or not isinstance(case.get("assert"), dict):
            raise ValueError(f"invalid training case: {case.get('case_id')}")
    if buckets != EXPECTED_BUCKETS:
        raise ValueError(f"unexpected bucket distribution: {buckets}")
    frozen_cases, _ = load_dataset(DEFAULT_DATASET)
    frozen_texts = {turn["text"] for case in frozen_cases for turn in case["turns"]}
    overlap = sorted({turn["text"] for case in cases for turn in case["turns"]} & frozen_texts)
    if overlap:
        raise ValueError(f"training pool overlaps frozen dataset: {overlap[:3]}")


def render_train_pool(cases: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TRAIN_POOL_PATH)
    args = parser.parse_args()
    cases = build_train_pool()
    content = render_train_pool(cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    summary = {
        "output": str(args.output),
        "cases": len(cases),
        "buckets": EXPECTED_BUCKETS,
        "dataset_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
