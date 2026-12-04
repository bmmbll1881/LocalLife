"""Check the app against repeatable synthetic data in the existing isolated harness."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from time import perf_counter

from sqlalchemy import text

from scripts.isolated_env import _client, _data, _login, _redis_client, _turn, isolated_environment
from tests.redis_namespace import NamespacedRedis


TYPES = ("家常菜", "火锅", "咖啡", "烘焙", "茶馆", "亲子游乐")
STORES_PER_TYPE = 24
PRICES = (35, 60, 120, None, 50, 85)
ORIGIN = (120.16, 30.25)
FIRST_SHOP = 100
FIRST_TYPE = 100
FIRST_VOUCHER = 1000
SEARCH_TERM = "云岫"


def seed_expanded(server):
    types = [{"id": FIRST_TYPE + i, "name": name} for i, name in enumerate(TYPES)]
    shops = []
    notes = []
    offers = []
    now = datetime.now()
    day = timedelta(days=1)
    windows = (
        (now - day, now + day, 1),
        (None, None, 1),
        (now - 2 * day, now - day, 1),
        (now + day, now + 2 * day, 1),
        (now - day, now + day, 2),
    )
    for category in types:
        for index in range(STORES_PER_TYPE):
            shop_id = FIRST_SHOP + len(shops)
            name = SEARCH_TERM if category["id"] == FIRST_TYPE else "观澜"
            shops.append({
                "id": shop_id, "type_id": category["id"], "name": f"{name} · {shop_id} 号",
                "x": ORIGIN[0] + (index + 1) * .00055, "y": ORIGIN[1],
                "avg_price": PRICES[index % len(PRICES)], "score": 30 + index % 21,
                "comments": index % 12,
            })
            for note_number in range(16 if shop_id == FIRST_SHOP else 4):
                notes.append({
                    "shop_id": shop_id, "title": f"合成笔记 {shop_id}-{note_number + 1}",
                    "content": "<p>合成体验：菜单与座位观察。</p><script>测试标记</script>",
                    "liked": (shop_id + note_number) % 17,
                })
            for begin, end, status in windows:
                offers.append({
                    "id": FIRST_VOUCHER + len(offers), "shop_id": shop_id,
                    "begin": begin, "end": end, "status": status,
                })

    with server.engine.begin() as connection:
        connection.execute(text("INSERT INTO tb_shop_type(id,name) VALUES (:id,:name)"), types)
        connection.execute(text(
            "INSERT INTO tb_shop(id,type_id,name,images,area,address,x,y,avg_price,score,comments,sold) "
            "VALUES (:id,:type_id,:name,'','合成街区','合成街区 1 号',:x,:y,:avg_price,:score,:comments,0)"
        ), shops)
        connection.execute(text(
            "INSERT INTO tb_blog(shop_id,user_id,title,images,content,liked,comments) "
            "VALUES (:shop_id,10,:title,'',:content,:liked,0)"
        ), notes)
        connection.execute(text(
            "INSERT INTO tb_voucher(id,shop_id,title,rules,pay_value,actual_value,begin_time,end_time,status) "
            "VALUES (:id,:shop_id,'合成优惠','仅用于条件试算',4000,5000,:begin,:end,:status)"
        ), offers)

    with closing(_redis_client(NamespacedRedis, server.prefix)) as redis:
        for category in types:
            positions = [
                value for shop in shops if shop["type_id"] == category["id"]
                for value in (shop["x"], shop["y"], str(shop["id"]))
            ]
            redis.geoadd(f"shop:geo:{category['id']}", positions)
    return {
        "shop_types": len(types), "shops": len(shops), "notes": len(notes), "vouchers": len(offers),
    }


def pages(client, path, *, page_size, count, params=None):
    full_pages, remainder = divmod(count, page_size)
    expected_sizes = [page_size] * full_pages + ([remainder] if remainder else []) + [0]
    result = [
        _data(client.get(path, params={**(params or {}), "current": page}))
        for page in range(1, len(expected_sizes) + 1)
    ]
    assert [len(page) for page in result] == expected_sizes, "unexpected page sizes"
    rows = [item for page in result for item in page]
    assert len(rows) == len({item["id"] for item in rows}) == count
    return rows


def business_cases(client, dataset):
    def counts():
        stats = _data(client.get("/api/stats"))
        assert stats["shops"] == dataset["shops"] + 4
        assert stats["blogs"] == dataset["notes"] + 1

    yield "dataset_visible_at_api", counts
    for index, category in enumerate(TYPES):
        type_id = FIRST_TYPE + index
        for sort_by in ("", "score", "comments"):
            def category_pages(type_id=type_id, sort_by=sort_by):
                rows = pages(client, "/api/shop/of/type", page_size=5, count=STORES_PER_TYPE,
                             params={"typeId": type_id, **({"sortBy": sort_by} if sort_by else {})})
                assert all(row["typeId"] == type_id for row in rows)
                if sort_by:
                    keys = [(-row[sort_by], row["id"]) for row in rows]
                    assert keys == sorted(keys)
            yield f"category:{category}:{sort_by or 'id'}", category_pages

    yield "name_pagination", lambda: pages(client, "/api/shop/of/name", page_size=10,
                                           count=STORES_PER_TYPE, params={"name": SEARCH_TERM})

    def budget_priority():
        rows = pages(client, "/api/shop/of/name", page_size=10, count=STORES_PER_TYPE, params={
            "name": TYPES[0], "matchCategory": "true", "budgetPerPersonFen": 5000,
        })
        assert all(row["typeId"] == FIRST_TYPE for row in rows)
        assert all(0 <= row["avgPrice"] <= 50 for row in rows[:8])
        assert all(row.get("avgPrice") is None for row in rows[8:12])
        assert all(row["avgPrice"] > 50 for row in rows[12:])
        assert rows[7]["id"] >= FIRST_SHOP + 10

    yield "category_budget_priority_across_pages", budget_priority
    yield "note_pagination", lambda: pages(client, "/api/blog/hot", page_size=10,
                                           count=dataset["notes"] + 1)

    def geo():
        params = {"typeId": FIRST_TYPE, "x": ORIGIN[0], "y": ORIGIN[1], "radius": 3000}
        rows = pages(client, "/api/shop/of/type", page_size=5, count=STORES_PER_TYPE, params=params)
        near = _data(client.get("/api/shop/of/type", params=params | {"radius": 200}))
        assert 0 < len(near) < 5
        assert [row["id"] for row in near] == [row["id"] for row in rows[:len(near)]]
        assert all(0 <= row["distance"] <= 200 for row in near)
        assert [row["distance"] for row in rows] == sorted(row["distance"] for row in rows)

    yield "redis_geo_radius_and_pagination", geo

    def evidence():
        path = f"/api/shop/{FIRST_SHOP}/evidence"
        first, second, end = (_data(client.get(path, params={"current": n}))["items"] for n in (1, 2, 3))
        assert [len(first), len(second), len(end)] == [10, 6, 0]
        assert len({row["id"] for row in first + second}) == 16
        assert all(
            row["source"]["reference"] == f"blog:{row['id']}"
            and row["untrustedUserContent"] and not row["merchantVerified"]
            and "测试标记" not in row["excerpt"]
            for row in first + second
        )

    yield "evidence_pagination_and_attribution", evidence

    def vouchers():
        rows = _data(client.get(f"/api/voucher/list/{FIRST_SHOP}"))
        assert {row["validity"] for row in rows} == {"within_window", "unknown", "expired", "upcoming"}
        assert all(row["eligibility"] == "unverified" for row in rows)
        for index, assessment in enumerate(("conditional_scenario", "conditional_scenario",
                                            "unavailable", "unavailable", "unavailable")):
            response = _data(client.post("/api/voucher/estimate", json={
                "voucherId": FIRST_VOUCHER + index, "billAmount": 20003, "people": 3,
                "conditionsConfirmed": True,
            }))
            assert response["assessment"] == assessment
            assert response["transactionPerformed"] is False
            if assessment == "conditional_scenario":
                assert response["estimatedAmount"] == 19003
                assert response["perPersonAmount"] == 6335
            else:
                assert response.get("estimatedAmount") is None

    yield "voucher_states_and_integer_cost", vouchers


class TransientProviderError(RuntimeError):
    """External model provider timeout or 5xx/429 availability error."""

    def __init__(self, detail: str, *, diagnostics: dict):
        super().__init__(detail)
        self.diagnostics = diagnostics


def agent_cases(client, token, other_token, *, retries: int = 1):
    expected_shops = range(FIRST_SHOP, FIRST_SHOP + STORES_PER_TYPE)
    model_name = os.getenv("LOCALLIFE_AGENT_MODEL", "").strip() or None

    def turn(body, *, key=None):
        attempt_records = []
        max_attempts = max(0, retries) + 1
        for attempt in range(1, max_attempts + 1):
            started = perf_counter()
            response = _turn(client, token, body, key=key)
            elapsed_ms = round((perf_counter() - started) * 1000)
            trace_id = response.headers.get("X-Trace-Id")
            error_code = response.headers.get("X-LocalLife-Agent-Error")
            attempt_records.append({
                "attempt": attempt,
                "status_code": response.status_code,
                "trace_id": trace_id,
                "error_code": error_code,
                "model_calls": response.headers.get("X-LocalLife-Model-Calls"),
                "model_attempts": response.headers.get("X-LocalLife-Model-Attempts"),
                "elapsed_ms": elapsed_ms,
            })
            if response.status_code == 200:
                payload = _data(response)
                payload["_diagnostics"] = {
                    "model": model_name,
                    "attempts": attempt,
                    "trace_id": payload.get("trace_id") or trace_id,
                    "attempt_records": attempt_records,
                }
                return payload
            if response.status_code in (503, 504) and attempt < max_attempts:
                continue
            diagnostics = {
                "model": model_name,
                "attempts": attempt,
                "trace_id": trace_id,
                "error_code": error_code,
                "status_code": response.status_code,
                "attempt_records": attempt_records,
            }
            detail = f"HTTP {response.status_code}, error_code={error_code}, trace_id={trace_id}, attempts={attempt}"
            if response.status_code in (503, 504):
                raise TransientProviderError(detail, diagnostics=diagnostics)
            raise AssertionError(detail)

    def category_chat():
        result = turn({"text": "两个人想找家常菜，人均预算 100 元。"})
        decision = result["decision"]
        assert decision["status"] == "completed", f"category search ended as {decision['status']}"
        assert decision["suggestions"], "category exists but chat returned no suggestions"
        assert decision.get("matched_type") and decision["matched_type"].get("type_id") == FIRST_TYPE, (
            f"expected matched_type.type_id={FIRST_TYPE}, got {decision.get('matched_type')}"
        )
        assert not any("仅按商铺名称检索" in item for item in decision.get("limitations", [])), (
            "category search still reported name-only limitation"
        )
        candidate_types = {c["shop_id"]: c.get("type_id") for c in decision.get("candidates", [])}
        assert all(
            shop["shop_id"] in expected_shops and candidate_types.get(shop["shop_id"]) == FIRST_TYPE
            for shop in decision["suggestions"]
        )

    yield "chat_category_with_nonmatching_store_names", category_chat

    def budget_cap():
        result = turn({"text": "两个人想找云岫，人均不超过 50 元。"})
        assert result["conditions"]["budget_per_person_fen"] == 5000, "explicit budget cap was not applied"
        decision = result["decision"]
        assert decision["suggestions"], "expected within-budget suggestions"
        for shop in decision["suggestions"]:
            assert shop["budget_match"]["status"] != "over_budget", f"over-budget shop {shop['shop_id']} suggested"
            price = shop["budget_match"]["registered_price_per_person_fen"]
            assert price is None or price <= 5000, f"shop {shop['shop_id']} exceeds 5000 fen"
        suggestion_ids = {shop["shop_id"] for shop in decision["suggestions"]}
        for cand in decision.get("candidates", []):
            if cand["budget_match"]["status"] == "over_budget":
                assert cand["shop_id"] not in suggestion_ids

    yield "chat_explicit_budget_cap", budget_cap

    def named_shop_flow():
        body = {"text": "两个人想找云岫，人均预算 100 元。"}
        first = turn(body, key="expanded-name-first")
        assert first["decision"]["status"] == "completed", f"initial status: {first['decision']['status']}"
        assert first["decision"]["suggestions"], "expected a candidate matching the name"
        assert all(shop["shop_id"] in expected_shops for shop in first["decision"]["suggestions"])
        assert first["conditions"]["budget_per_person_fen"] == 10000, "initial budget was not applied"
        assert turn(body, key="expanded-name-first")["trace_id"] == first["trace_id"], "replay trace changed"
        second = turn({
            "session_id": first["session_id"], "text": "把人均预算改成 50 元。",
        })
        assert second["session_id"] == first["session_id"] and second["turn_index"] == 2, "session did not advance"
        assert second["conditions"]["budget_per_person_fen"] == 5000, "follow-up budget was not applied"
        assert second["decision"]["suggestions"], f"follow-up returned no suggestions ({second['decision']['status']})"
        for shop in second["decision"]["suggestions"]:
            assert shop["shop_id"] in expected_shops
            price = shop["budget_match"]["registered_price_per_person_fen"]
            assert price is None or price <= 5000, f"shop {shop['shop_id']} exceeds the budget"
        trace_path = f"/api/agent/traces/{second['trace_id']}"
        assert client.get(trace_path, headers={"Authorization": token}).status_code == 200
        assert client.get(trace_path, headers={"Authorization": other_token}).status_code == 404, "trace was not isolated by account"
        path = "/api/agent/sessions/detail"
        params = {"session_id": first["session_id"]}
        detail = _data(client.get(path, params=params, headers={"Authorization": token}))
        assert [(item["turn_index"], item["user_text"]) for item in detail["history"]] == [
            (1, body["text"]), (2, "把人均预算改成 50 元。"),
        ], "history did not restore original messages"
        assert detail["history"][0]["result"]["trace_id"] == first["trace_id"]
        assert detail["history"][1]["result"]["trace_id"] == second["trace_id"]
        assert client.get(path, params=params, headers={"Authorization": other_token}).status_code == 404
        third = turn({"session_id": first["session_id"], "text": "不限预算。"})
        assert third["session_id"] == first["session_id"] and third["turn_index"] == 3
        assert third["conditions"]["budget_per_person_fen"] is None, "existing budget was not cleared"

    yield "chat_budget_followup_clear_replay_history_and_trace_isolation", named_shop_flow

    def expense():
        first = turn({"text": "两个人想找云岫，人均预算100元。整桌账单200元。"})
        assert first["bill_amount_fen"] == 20000 and not first["conditions_confirmed"]
        assert not any(shop.get("expense", {}) and shop["expense"].get("voucher_id") is not None
                       for shop in first["decision"]["suggestions"])
        second = turn({"session_id": first["session_id"], "text": "确认按优惠规则试算。"})
        assert second["bill_amount_fen"] == 20000 and second["conditions_confirmed"]
        suggestions = second["decision"]["suggestions"]
        assert suggestions, "confirmed turn returned no suggestions"
        estimates = [shop["expense"] for shop in suggestions if shop.get("expense")]
        assert estimates, "confirmed turn returned no verifiable expense"
        assert all(item["transaction_performed"] is False for item in estimates)
        has_incomplete_note = any("试算未完成" in item for item in second["decision"].get("limitations", []))
        for shop in suggestions:
            if shop.get("voucher_ids") and shop.get("expense") is None:
                assert has_incomplete_note, f"shop {shop['shop_id']} missing expense without limitation"

    yield "chat_expense_requires_affirmative_confirmation", expense

    def empty():
        result = turn({"text": "两个人用餐，人均预算 100 元，请按店名查找 幻岛栖鲸"})
        decision = result["decision"]
        assert decision["status"] == "completed" and not decision["suggestions"] and not decision["errors"]

    yield "chat_true_no_match", empty

    def nearby():
        result = turn({
            "text": "两个人想找家常菜，半径 3 公里，人均预算 100 元。",
            "location": list(ORIGIN),
        })
        decision = result["decision"]
        assert decision["candidates"] and decision["suggestions"], "expected nearby category results with explicit coordinates"
        assert all(row.get("type_id") == FIRST_TYPE for row in decision["candidates"])
        distances = [row["distance_m"] for row in decision["candidates"]]
        assert all(d is not None and d <= 3000 for d in distances)
        assert distances == sorted(distances), f"nearby candidates not sorted by distance: {distances}"

    yield "agent_geo_with_coordinates", nearby


def run_cases(cases):
    results = []
    for name, check in cases:
        started = perf_counter()
        try:
            check()
        except TransientProviderError as error:
            results.append({
                "case": name,
                "passed": False,
                "inconclusive": True,
                "error_type": "TransientProviderError",
                "detail": str(error),
                **error.diagnostics,
            })
        except Exception as error:
            results.append({
                "case": name,
                "passed": False,
                "inconclusive": False,
                "error_type": type(error).__name__,
                "detail": str(error),
            })
        else:
            results.append({"case": name, "passed": True, "inconclusive": False})
        results[-1]["elapsed_ms"] = round((perf_counter() - started) * 1000)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-agent", action="store_true", help="also run cases with the configured external model")
    parser.add_argument("--retries", type=int, default=1, help="retries on transient 503/504 provider errors")
    parser.add_argument("--output", type=Path, default=None, help="optional JSON report output path")
    args = parser.parse_args()
    report = {"synthetic_data": True, "live_agent": args.live_agent}
    with isolated_environment(real_model=args.live_agent) as server:
        report["added_rows"] = seed_expanded(server)
        server.start()
        with _client(server, timeout=45) as client:
            report["cases"] = run_cases(business_cases(client, report["added_rows"]))
            if args.live_agent:
                report["orchestration"] = _data(client.get("/api/agent/orchestration"))["orchestration"]
                token, _ = _login(client, "13900000031")
                other, _ = _login(client, "13900000032")
                report["cases"].extend(run_cases(agent_cases(client, token, other, retries=args.retries)))
    report["passed"] = sum(1 for case in report["cases"] if case["passed"])
    report["inconclusive"] = sum(1 for case in report["cases"] if case.get("inconclusive"))
    report["failed"] = sum(1 for case in report["cases"] if not case["passed"] and not case.get("inconclusive"))
    text_output = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text_output + "\n", encoding="utf-8")
    print(text_output)
    return int(report["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
