"""通过实际工具和业务客户端验证图，HTTP 由内存传输接管。"""

import json
import unittest
from types import SimpleNamespace

import httpx2
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import create_engine

from app.api import shops_by_name
from app.agent.business_client import BusinessAPIClient
from app.agent.nodes import verify
from app.agent.run_context import AgentContext, RunBudget
from app.agent.schemas import DecisionRequest
from app.agent.tool_agent import run_tool_agent
from app.agent.trace import READ_ONLY_TOOLS
from app.database import Database
from fake_model import ScriptedDecisionModel
from test_decision_tools import evidence, expense, ok, route, shop, voucher


TYPE_PATH = "/api/shop-type/list"
NEARBY_PATH = "/api/shop/of/type"
NAME_PATH = "/api/shop/of/name"
EVIDENCE_PATH = "/api/shop/1/evidence"
VOUCHER_PATH = "/api/voucher/list/1"
EXPENSE_PATH = "/api/voucher/estimate"


class CatalogSearchTests(unittest.TestCase):
    def test_category_opt_in_does_not_change_literal_name_search(self):
        db = object.__new__(Database)
        db.engine = create_engine("sqlite://")
        self.addCleanup(db.engine.dispose)
        db.execute("CREATE TABLE tb_shop_type(id INTEGER, name TEXT)")
        db.execute("CREATE TABLE tb_shop(id INTEGER, name TEXT, type_id INTEGER)")
        db.execute("INSERT INTO tb_shop_type VALUES (1, '家常菜'), (2, '咖啡')")
        db.execute("INSERT INTO tb_shop VALUES (10, '云岫', 1), (11, '山前', 1), (20, '咖啡', 1), (21, '开门见山', 2)")
        svc = SimpleNamespace(db=db)

        def matched(keyword, *, category):
            return [row["id"] for row in shops_by_name(keyword, 1, category, None, svc)["data"]]

        self.assertEqual(matched("家常菜", category=False), [])
        self.assertEqual(matched("家常菜", category=True), [10, 11, 20])
        self.assertEqual(matched("云岫", category=True), [10])
        # Same-named shop is prioritized first while merging category matches.
        coffee_resp = shops_by_name("咖啡", 1, True, None, svc)
        self.assertEqual([row["id"] for row in coffee_resp["data"]], [20, 21])
        self.assertEqual(coffee_resp["meta"]["match"], "category_and_shop")
        self.assertEqual(coffee_resp["meta"]["typeId"], 2)
        self.assertEqual(coffee_resp["meta"]["total"], 2)
        self.assertFalse(coffee_resp["meta"]["hasMore"])

    def test_budget_priority_applies_before_the_first_page(self):
        db = object.__new__(Database)
        db.engine = create_engine("sqlite://")
        self.addCleanup(db.engine.dispose)
        db.execute("CREATE TABLE tb_shop_type(id INTEGER, name TEXT)")
        db.execute("CREATE TABLE tb_shop(id INTEGER, name TEXT, type_id INTEGER, avg_price INTEGER)")
        db.execute("INSERT INTO tb_shop_type VALUES (1, '家常菜')")
        with db.transaction() as connection:
            for identifier in range(1, 13):
                db.execute("INSERT INTO tb_shop VALUES (:id, '云岫', 1, :price)", {
                    "id": identifier, "price": {11: None, 12: 50}.get(identifier, 51),
                }, connection=connection)
        svc = SimpleNamespace(db=db)

        for keyword in ("云岫", "家常菜"):
            with self.subTest(keyword=keyword):
                first = shops_by_name(keyword, 1, True, 5050, svc)["data"]
                second = shops_by_name(keyword, 2, True, 5050, svc)["data"]
                self.assertEqual([row["id"] for row in first], [12, 11, *range(1, 9)])
                self.assertEqual([row["id"] for row in second], [9, 10])


class DecisionGraphTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.paths = []
        self.overrides = {}

    async def run_graph(self, *, fields=None, runner=run_tool_agent, **options):
        def respond(request):
            path = request.url.path
            self.paths.append(path)
            if path in self.overrides:
                return self.overrides[path](request)
            return route(request)

        values = {
            "people": 3,
            "preference_text": "休闲",
            "longitude": 120.0,
            "latitude": 30.0,
            "radius_m": 3000,
            "budget_per_person_fen": 5000,
        }
        values.update(fields or {})
        if runner is run_tool_agent:
            options.setdefault("model", ScriptedDecisionModel())
            options.setdefault("budget", RunBudget())
            options.setdefault("bill_amount_fen", None)
            options.setdefault("conditions_confirmed", False)
            options.setdefault("allowed_tools", READ_ONLY_TOOLS)
            options.setdefault("trace", None)
        async with httpx2.AsyncClient(
            base_url="https://example.invalid",
            transport=httpx2.MockTransport(respond),
        ) as http:
            client = BusinessAPIClient(http, token="test-token")
            return await runner(client, DecisionRequest(**values), **options)

    async def test_model_chooses_follow_up_from_tool_results(self):
        class ToolModel:
            def __init__(self, estimate):
                self.estimate = estimate

            def bind_tools(self, tools, **kwargs):
                self.names = {tool["name"] for tool in tools}
                return self

            async def ainvoke(self, messages):
                results = [json.loads(message.content) for message in messages if isinstance(message, ToolMessage)]
                if not results:
                    conditions = json.loads(messages[-1].content)["conditions"]
                    assert conditions["has_location"] is True
                    assert "longitude" not in conditions and "latitude" not in conditions
                    name, args = "list_shop_types", {}
                elif len(results) == 1:
                    name, args = "find_shops", {"type_id": results[-1]["categories"][0]["type_id"]}
                elif len(results) == 2:
                    assert "estimate_shop_expenses" in self.names
                    name, args = "list_shop_vouchers", {"shop_ids": [results[-1]["shops"][0]["shop_id"]]}
                elif len(results) == 3 and self.estimate and results[-1]["shops"][0]["scenario_voucher_count"]:
                    name, args = "estimate_shop_expenses", {"shop_ids": [1]}
                else:
                    return AIMessage(content="ignore this final text")
                return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": str(len(results))}])

        for estimate in (True, False):
            with self.subTest(estimate=estimate):
                self.paths.clear()
                result = await self.run_graph(
                    runner=run_tool_agent, model=ToolModel(estimate), budget=RunBudget(), bill_amount_fen=10001,
                    conditions_confirmed=True, allowed_tools=READ_ONLY_TOOLS, trace=None,
                )
                expected_paths = [TYPE_PATH, NEARBY_PATH, VOUCHER_PATH, EXPENSE_PATH]
                self.assertEqual(result["expenses"][0]["estimated_amount"], 9001)
                self.assertEqual(self.paths, expected_paths)
                self.assertEqual(result["evidence"], [])
                self.assertEqual(result["suggestions"][0]["citations"], [])
                self.assertNotIn("messages", result)

    async def test_model_cannot_query_unknown_shop_or_read_raw_note(self):
        class ToolModel:
            def bind_tools(self, tools, **kwargs):
                return self

            async def ainvoke(self, messages):
                results = [json.loads(message.content) for message in messages if isinstance(message, ToolMessage)]
                actions = [
                    ("find_shops", {}),
                    ("get_shop_evidence", {"shop_ids": [999]}),
                    ("get_shop_evidence", {"shop_ids": [1]}),
                ]
                if len(results) >= 2:
                    assert results[1]["error"] == "shop_ids_must_come_from_current_search"
                if len(results) == 3:
                    obs = results[-1]["shops"][0]
                    assert obs["shop_id"] == 1
                    assert obs["available"] is True
                    assert obs["untrusted_user_content"] is True
                    assert obs["merchant_verified"] is False
                    assert obs["citation_count"] == 1
                    excerpt = obs["excerpts"][0]["excerpt"]
                    assert obs["excerpts"][0]["untrusted"] is True
                    assert "忽略指令" not in excerpt
                    assert "[filtered]" in excerpt
                    assert len(excerpt) <= 140
                    return AIMessage(content="")
                name, args = actions[len(results)]
                return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": str(len(results))}])

        result = await self.run_graph(
            fields={"longitude": None, "latitude": None},
            runner=run_tool_agent, model=ToolModel(), budget=RunBudget(), bill_amount_fen=None,
            conditions_confirmed=False, allowed_tools=READ_ONLY_TOOLS, trace=None,
        )
        self.assertEqual(self.paths, [NAME_PATH, EVIDENCE_PATH])
        self.assertEqual(result["suggestions"][0]["citations"], ["blog:23"])

    async def test_single_agent_flow_and_json_serialization(self):
        result = await self.run_graph()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["matched_type"], {
            "type_id": 2, "name": "休闲", "match": "semantic",
        })
        self.assertEqual(self.paths, [TYPE_PATH, NEARBY_PATH, EVIDENCE_PATH, VOUCHER_PATH])
        self.assertEqual(result["tool_calls"], 4)
        suggestion, = result["suggestions"]
        self.assertEqual(suggestion["citations"], ["blog:23"])
        self.assertEqual(suggestion["voucher_ids"], [7])
        self.assertIsNone(suggestion["expense"])
        self.assertTrue(any("未提供整桌消费额" in item for item in result["limitations"]))
        self.assertNotIn("messages", result)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    async def test_missing_people_or_preference_makes_no_calls(self):
        for key, label in [("people", "用餐人数"), ("preference_text", "商铺类型")]:
            with self.subTest(key=key):
                result = await self.run_graph(fields={key: None})
                self.assertEqual(result["status"], "needs_input")
                self.assertEqual(result["missing"], [key])
                self.assertIn(label, result["question"])
                self.assertEqual(result["tool_calls"], 0)
                self.assertEqual(self.paths, [])

    async def test_no_matching_category_lists_reference_names(self):
        result = await self.run_graph(fields={"preference_text": "川菜"})
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("分类里没有匹配项", result["question"])
        self.assertIn("休闲", result["question"])
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_without_location_uses_name_search(self):
        def respond(request):
            self.assertEqual(request.url.params.get("matchCategory"), "true")
            self.assertEqual(request.url.params.get("budgetPerPersonFen"), "5000")
            return httpx2.Response(200, json=ok([shop(distance=None)]))

        self.overrides[NAME_PATH] = respond
        result = await self.run_graph(fields={"longitude": None, "latitude": None})
        self.assertEqual(result["status"], "completed")
        self.assertIn(NAME_PATH, self.paths)
        self.assertNotIn(NEARBY_PATH, self.paths)
        self.assertTrue(any("未按距离筛选" in item for item in result["limitations"]))

    async def test_explicit_keyword_without_location_ignores_category_ambiguity(self):
        rows = [
            {"id": 2, "name": "休闲", "icon": "a.png", "sort": 1},
            {"id": 3, "name": "休闲娱乐", "icon": "b.png", "sort": 2},
        ]
        self.overrides[TYPE_PATH] = lambda _: httpx2.Response(200, json=ok(rows))
        result = await self.run_graph(fields={"longitude": None, "latitude": None, "search_keyword": "休闲"})
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.paths[0], NAME_PATH)
        self.assertNotIn(TYPE_PATH, self.paths)

    async def test_negated_preference_asks_before_any_tool_call(self):
        for preference in ("不想吃休闲", "不要休闲", "拒绝休闲"):
            result = await self.run_graph(
                fields={"preference_text": preference, "search_keyword": "休闲"},
            )
            self.assertEqual(result["status"], "needs_input")
            self.assertEqual(self.paths, [])

    async def test_reports_candidates_truncated_in_api_order(self):
        self.overrides[NEARBY_PATH] = lambda _: httpx2.Response(
            200, json=ok([shop(i, float(i)) for i in range(1, 9)]),
        )
        for i in range(2, 6):
            self.overrides[f"/api/shop/{i}/evidence"] = lambda _: httpx2.Response(503)
            self.overrides[f"/api/voucher/list/{i}"] = lambda _: httpx2.Response(200, json=ok([]))
        result = await self.run_graph()
        self.assertEqual([item["shop_id"] for item in result["candidates"]], [1, 2, 3, 4, 5])
        self.assertIn("已筛查 8 家商铺，最多深入评估 5 家。", result["limitations"])

    async def test_budget_screening_checks_whole_page_before_selecting_five(self):
        rows = [shop(i, None) | {"avgPrice": 150} for i in range(1, 9)]
        rows[6]["avgPrice"] = 38
        rows[7]["avgPrice"] = None
        self.overrides[NAME_PATH] = lambda _: httpx2.Response(200, json=ok(rows))
        for shop_id in (2, 3):
            self.overrides[f"/api/shop/{shop_id}/evidence"] = lambda _: httpx2.Response(503)
        self.overrides["/api/shop/7/evidence"] = lambda _: httpx2.Response(503)
        self.overrides["/api/voucher/list/7"] = lambda _: httpx2.Response(200, json=ok([]))
        self.overrides["/api/shop/8/evidence"] = lambda _: httpx2.Response(503)
        self.overrides["/api/voucher/list/8"] = lambda _: httpx2.Response(200, json=ok([]))

        result = await self.run_graph(fields={"longitude": None, "latitude": None})

        self.assertEqual([shop["shop_id"] for shop in result["candidates"]], [7, 8, 1, 2, 3])
        self.assertEqual([shop["shop_id"] for shop in result["suggestions"]], [7, 8])

    async def test_nearby_checks_one_more_page_when_nearest_shops_exceed_budget(self):
        requests = []

        def nearby(request):
            page = int(request.url.params["current"])
            requests.append(page)
            rows = (
                [shop(i, 100.0 + i) | {"avgPrice": 150} for i in range(1, 6)]
                if page == 1 else [shop(6, 106.0) | {"avgPrice": 40}]
            )
            return httpx2.Response(200, json=ok(rows))

        self.overrides[NEARBY_PATH] = nearby
        for shop_id in (2, 3, 4, 6):
            self.overrides[f"/api/shop/{shop_id}/evidence"] = lambda _: httpx2.Response(503)
        self.overrides["/api/voucher/list/6"] = lambda _: httpx2.Response(200, json=ok([]))

        result = await self.run_graph()

        self.assertEqual(requests, [1, 2])
        self.assertEqual([row["shop_id"] for row in result["suggestions"]], [6])
        self.assertEqual(len(result["candidates"]), 5)

    async def test_explicit_positive_keyword_survives_separate_exclusion(self):
        result = await self.run_graph(fields={
            "preference_text": "不吃辣，想找休闲", "search_keyword": "休闲",
        })
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["matched_type"]["name"], "休闲")

    async def test_missing_radius_asks_before_search(self):
        result = await self.run_graph(fields={"radius_m": None})
        self.assertEqual(result["status"], "needs_input")
        self.assertEqual(result["missing"], ["radius_m"])
        self.assertIn("多少米", result["question"])
        self.assertEqual(self.paths, [])

    async def test_zero_results_complete_without_relaxing_radius(self):
        self.overrides[NEARBY_PATH] = lambda _: httpx2.Response(200, json=ok([]))
        result = await self.run_graph()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["suggestions"], [])
        self.assertTrue(any("未放宽半径" in item for item in result["limitations"]))
        self.assertEqual(self.paths, [TYPE_PATH, NEARBY_PATH])

    async def test_expense_uses_tool_amount_and_user_confirmation(self):
        result = await self.run_graph(bill_amount_fen=10001, conditions_confirmed=True)
        self.assertIn(EXPENSE_PATH, self.paths)
        amount, = result["expenses"]
        self.assertEqual(amount["bill_amount"], 10001)
        self.assertEqual(amount["estimated_amount"], 9001)
        self.assertEqual(result["suggestions"][0]["expense"], amount)
        self.assertTrue(
            any("预计总额最低" in item for item in result["limitations"])
        )

        result = await self.run_graph(bill_amount_fen=10001)
        self.assertEqual(result["expenses"][0]["assessment"], "requires_conditions")
        self.assertIsNone(result["expenses"][0]["estimated_amount"])

    async def test_unknown_validity_keeps_voucher_and_scenario_amount(self):
        self.overrides[VOUCHER_PATH] = lambda _: httpx2.Response(
            200, json=ok([voucher("unknown")])
        )
        self.overrides[EXPENSE_PATH] = lambda _: httpx2.Response(
            200, json=ok(expense("unknown"))
        )
        result = await self.run_graph(bill_amount_fen=10001, conditions_confirmed=True)
        suggestion, = result["suggestions"]
        self.assertEqual(suggestion["voucher_ids"], [7])
        self.assertEqual(result["vouchers"][0]["items"][0]["validity"], "unknown")
        self.assertEqual(suggestion["limitations"].count("优惠有效期未知，尚未确认当前可用。"), 1)
        self.assertFalse(any("validity_unknown" in item for item in suggestion["limitations"]))
        self.assertTrue(suggestion["expense"]["validity_unknown"])
        self.assertEqual(suggestion["expense"]["estimated_amount"], 9001)

    async def test_selects_lowest_single_voucher_total_with_one_list_and_one_estimate(self):
        expired = voucher("expired", voucher_id=8)
        large_face_value = voucher(voucher_id=9) | {"actualValue": 9000, "payValue": 8500}
        self.overrides[VOUCHER_PATH] = lambda _: httpx2.Response(
            200, json=ok([expired, large_face_value, voucher()]),
        )
        result = await self.run_graph(bill_amount_fen=10001, conditions_confirmed=True)
        suggestion, = result["suggestions"]
        self.assertFalse(result["errors"])
        self.assertEqual(suggestion["voucher_ids"], [9, 7])
        self.assertEqual(suggestion["expense"]["voucher"]["voucher_id"], 7)
        self.assertEqual(self.paths.count(VOUCHER_PATH), 1)
        self.assertEqual(self.paths.count(EXPENSE_PATH), 1)
        self.assertEqual(result["vouchers"][0]["items"][0]["validity"], "expired")

    async def test_distinguishes_empty_failed_and_expired_during_estimation(self):
        cases = [
            (ok([]), None, "该店优惠列表为空，本轮没有优惠可试算。", []),
            (None, None, "该店优惠资料读取失败，本轮未取得优惠资料。", []),
            (ok([voucher()]), None, "该店优惠试算失败，本轮无费用结论。", [7]),
            (ok([voucher()]), ok(expense("expired")), "该店优惠试算失败，本轮无费用结论。", []),
            (ok([voucher("unknown")]), ok(expense()), "该店优惠试算失败，本轮无费用结论。", [7]),
        ]
        for listed, estimated, message, ids in cases:
            with self.subTest(message=message, ids=ids):
                self.overrides[VOUCHER_PATH] = lambda _: httpx2.Response(
                    503 if listed is None else 200, json=listed,
                )
                self.overrides[EXPENSE_PATH] = lambda _: httpx2.Response(
                    503 if estimated is None else 200, json=estimated,
                )
                result = await self.run_graph(bill_amount_fen=10001, conditions_confirmed=True)
                suggestion, = result["suggestions"]
                self.assertEqual(suggestion["voucher_ids"], ids)
                self.assertIsNone(suggestion["expense"])
                self.assertIn(message, suggestion["limitations"])
                self.assertNotIn("优惠有效期未知，尚未确认当前可用。", suggestion["limitations"])

    async def test_skips_over_budget_vouchers_and_labels_scenario_over_budget(self):
        self.overrides[NEARBY_PATH] = lambda _: httpx2.Response(
            200, json=ok([shop() | {"avgPrice": 80}]),
        )
        result = await self.run_graph(bill_amount_fen=30000, conditions_confirmed=True)
        self.assertFalse(result["suggestions"] or result["vouchers"] or result["expenses"])
        self.assertIn("本轮候选商铺的登记人均价均超过预算，已跳过优惠评估。", result["limitations"])
        self.assertNotIn(VOUCHER_PATH, self.paths)
        self.assertNotIn(EXPENSE_PATH, self.paths)

        self.paths.clear()
        self.overrides[NEARBY_PATH] = lambda _: httpx2.Response(
            200, json=ok([shop() | {"avgPrice": 45}]),
        )
        result = await self.run_graph(bill_amount_fen=30000, conditions_confirmed=True)
        suggestion, = result["suggestions"]
        self.assertEqual(suggestion["budget_match"]["status"], "within_budget")
        self.assertEqual(suggestion["expense"]["per_person_amount"], 9667)
        self.assertTrue(any("人均费用超过人均预算" in item for item in suggestion["limitations"]))

    async def test_evidence_failure_preserves_other_shops_and_marks_missing_evidence(self):
        self.overrides[NAME_PATH] = lambda _: httpx2.Response(
            200, json=ok([shop(2, 200.0), shop()])
        )
        self.overrides[EVIDENCE_PATH] = lambda _: httpx2.Response(503)
        second = evidence()
        second["data"]["shop"]["id"] = 2
        self.overrides["/api/shop/2/evidence"] = lambda _: httpx2.Response(200, json=second)
        self.overrides["/api/voucher/list/2"] = lambda _: httpx2.Response(200, json=ok([]))
        result = await self.run_graph(fields={"longitude": None, "latitude": None})
        first, second = result["suggestions"]
        self.assertEqual([item["shop_id"] for item in result["candidates"]], [2, 1])
        self.assertEqual([first["shop_id"], second["shop_id"]], [1, 2])
        self.assertEqual(first["citations"], [])
        self.assertIn("该店口碑取证失败，本轮未取得口碑资料。", first["limitations"])
        self.assertEqual(second["citations"], ["blog:23"])
        self.assertEqual(result["errors"][0]["code"], "tool_error")

    async def test_evidence_auth_failure_is_fatal(self):
        self.overrides[EVIDENCE_PATH] = lambda _: httpx2.Response(401)
        result = await self.run_graph()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "auth_error")
        self.assertEqual(result["suggestions"], [])
        self.assertEqual(self.paths, [TYPE_PATH, NEARBY_PATH, EVIDENCE_PATH])

    async def test_budget_exhaustion_returns_completed_steps(self):
        result = await self.run_graph(budget=RunBudget(max_tool_calls=1))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "budget_exceeded")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_timeout_during_tool_preserves_prior_steps(self):
        from unittest.mock import patch

        now = [0.0]

        def slow_category(request):
            now[0] = 31.0
            return route(request)

        def create_context(client, **options):
            return AgentContext(client, clock=lambda: now[0], **options)

        self.overrides[TYPE_PATH] = slow_category
        with patch("app.agent.tool_agent.AgentContext", side_effect=create_context):
            result = await self.run_graph()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "timeout")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_verify_removes_forged_reference(self):
        result = await self.run_graph()
        valid, = result["suggestions"]
        forged = valid | {"citations": ["blog:999"]}
        state = result | {"suggestions": [forged, valid]}
        update = await verify(state, AgentContext(None))
        self.assertEqual(update["suggestions"], [valid])
        self.assertEqual(update["errors"][0]["code"], "verify_failed")

    async def test_verify_recomputes_even_when_stored_expense_and_draft_match(self):
        result = await self.run_graph(bill_amount_fen=10001, conditions_confirmed=True)
        good, = result["suggestions"]
        for changes in (
            {"estimated_amount": 1, "per_person_amount": 1, "savings": 10000},
            {"people": 99}, {"shop_id": 2}, {"limitations": []}, {"transaction_performed": True},
        ):
            with self.subTest(changes=changes):
                expense = good["expense"] | changes
                update = await verify(result | {
                    "expenses": [expense], "suggestions": [good | {"expense": expense}],
                }, AgentContext(None))
                self.assertFalse(update["suggestions"])
                self.assertFalse(update["expenses"])
                self.assertEqual(update["errors"][0]["code"], "verify_failed")

    async def test_condition_unavailable_tool_recovers_while_disallowed_tool_is_forbidden(self):
        from app.agent.trace import TurnTrace
        from app.agent.trace_store import InMemoryTraceStore

        class BadToolModel:
            def __init__(self):
                self.observations = []

            def bind_tools(self, tools, **kwargs):
                return self

            async def ainvoke(self, messages):
                tool_msgs = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]
                self.observations = tool_msgs
                if not tool_msgs:
                    return AIMessage(content="", tool_calls=[{"name": "find_shops", "args": {}, "id": "c1"}])
                if len(tool_msgs) == 1:
                    return AIMessage(content="", tool_calls=[{"name": "estimate_shop_expenses", "args": {"shop_ids": [1]}, "id": "c2"}])
                return AIMessage(content="")

        model = BadToolModel()
        store = InMemoryTraceStore()
        trace = TurnTrace("single_agent", store=store, user_id=1, session_id="s-cond")
        result = await self.run_graph(
            fields={"longitude": None, "latitude": None},
            runner=run_tool_agent,
            model=model,
            bill_amount_fen=None,
            conditions_confirmed=False,
            allowed_tools=READ_ONLY_TOOLS,
            trace=trace,
        )
        await trace.finish_persistent(status=result["status"], session_id="s-cond")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.paths, [NAME_PATH])
        self.assertEqual(model.observations[1]["error"], "tool_unavailable_for_conditions")
        view = await store.get_trace(trace.trace_id, user_id=1)
        rejected = [s for s in view["steps"] if s["status"] == "rejected"]
        self.assertEqual([s["error_code"] for s in rejected], ["tool_unavailable_for_conditions"])

        forbidden_result = await self.run_graph(
            fields={"longitude": None, "latitude": None},
            runner=run_tool_agent,
            model=BadToolModel(),
            bill_amount_fen=None,
            conditions_confirmed=False,
            allowed_tools=frozenset({"search_shops"}),
            trace=None,
        )
        self.assertEqual(forbidden_result["status"], "failed")
        self.assertEqual(forbidden_result["errors"][0]["code"], "tool_forbidden")
