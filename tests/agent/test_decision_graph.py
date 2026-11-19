"""通过实际工具和业务客户端验证图，HTTP 由内存传输接管。"""

import json
import unittest
from unittest.mock import patch

import httpx2

from app.agent.business_client import BusinessAPIClient
from app.agent.graph import run_decision
from app.agent.nodes import verify
from app.agent.run_context import AgentContext, RunBudget
from app.agent.schemas import DecisionRequest
from test_decision_tools import evidence, expense, ok, route, shop, voucher


TYPE_PATH = "/api/shop-type/list"
NEARBY_PATH = "/api/shop/of/type"
NAME_PATH = "/api/shop/of/name"
EVIDENCE_PATH = "/api/shop/1/evidence"
VOUCHER_PATH = "/api/voucher/list/1"
EXPENSE_PATH = "/api/voucher/estimate"


class DecisionGraphTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.paths = []
        self.overrides = {}

    async def run_graph(self, *, fields=None, **options):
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
        async with httpx2.AsyncClient(
            base_url="https://example.invalid",
            transport=httpx2.MockTransport(respond),
        ) as http:
            client = BusinessAPIClient(http, token="test-token")
            return await run_decision(client, DecisionRequest(**values), **options)

    async def test_main_pipeline_and_json_serialization(self):
        result = await self.run_graph()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["matched_type"], {
            "type_id": 2, "name": "休闲", "match": "exact",
        })
        self.assertEqual(self.paths, [TYPE_PATH, NEARBY_PATH, EVIDENCE_PATH, VOUCHER_PATH])
        self.assertEqual(result["steps"], [
            "check_conditions", "resolve_category", "discover_shops",
            "collect_evidence", "evaluate_vouchers", "estimate_expenses",
            "verify", "finalize",
        ])
        self.assertEqual(result["tool_calls"], 4)
        suggestion, = result["suggestions"]
        self.assertEqual(suggestion["citations"], ["blog:23"])
        self.assertEqual(suggestion["voucher_ids"], [7])
        self.assertIsNone(suggestion["expense"])
        self.assertTrue(any("未提供实际消费额" in item for item in result["limitations"]))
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

    async def test_multiple_categories_ask_user_to_choose(self):
        rows = [
            {"id": 2, "name": "休闲", "icon": "a.png", "sort": 1},
            {"id": 3, "name": "休闲娱乐", "icon": "b.png", "sort": 2},
        ]
        self.overrides[TYPE_PATH] = lambda _: httpx2.Response(200, json=ok(rows))
        result = await self.run_graph()
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("休闲（2）", result["question"])
        self.assertIn("休闲娱乐（3）", result["question"])
        self.assertIsNone(result["matched_type"])
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_no_matching_category_lists_reference_names(self):
        result = await self.run_graph(fields={"preference_text": "川菜"})
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("分类里没有匹配项", result["question"])
        self.assertIn("休闲", result["question"])
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_without_location_uses_name_search(self):
        result = await self.run_graph(fields={"longitude": None, "latitude": None})
        self.assertEqual(result["status"], "completed")
        self.assertIn(NAME_PATH, self.paths)
        self.assertNotIn(NEARBY_PATH, self.paths)
        self.assertTrue(any("未按距离筛选" in item for item in result["limitations"]))

    async def test_missing_radius_asks_before_search(self):
        result = await self.run_graph(fields={"radius_m": None})
        self.assertEqual(result["status"], "needs_input")
        self.assertEqual(result["missing"], ["radius_m"])
        self.assertIn("多少米", result["question"])
        self.assertEqual(self.paths, [TYPE_PATH])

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
            any("第一张券" in item for item in result["limitations"])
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
        self.assertTrue(any("validity_unknown" in item for item in suggestion["limitations"]))
        self.assertTrue(suggestion["expense"]["validity_unknown"])
        self.assertEqual(suggestion["expense"]["estimated_amount"], 9001)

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
        self.assertIn("本轮无证据可引用。", first["limitations"])
        self.assertEqual(second["citations"], ["blog:23"])
        self.assertEqual(result["errors"][0]["code"], "tool_error")

    async def test_budget_exhaustion_returns_completed_steps(self):
        result = await self.run_graph(budget=RunBudget(max_tool_calls=1))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "budget_exceeded")
        self.assertEqual(result["steps"], ["check_conditions", "resolve_category"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_timeout_during_tool_preserves_prior_steps(self):
        now = [0.0]

        def slow_category(request):
            now[0] = 31.0
            return route(request)

        def create_context(client, *, budget):
            return AgentContext(client, budget=budget, clock=lambda: now[0])

        self.overrides[TYPE_PATH] = slow_category
        with patch("app.agent.graph.AgentContext", side_effect=create_context):
            result = await self.run_graph()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "timeout")
        self.assertEqual(result["steps"], ["check_conditions"])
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