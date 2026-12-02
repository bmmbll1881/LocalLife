"""通过实际工具和业务客户端验证图，HTTP 由内存传输接管。"""

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx2
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.agent.business_client import BusinessAPIClient
from app.agent.category_mapper import SemanticCategoryMapper
from app.agent.graph import run_decision
from app.agent.nodes import verify
from app.agent.run_context import AgentContext, RunBudget
from app.agent.schemas import DecisionRequest
from app.agent.supervisor import run_supervisor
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

    async def run_graph(self, *, fields=None, runner=run_decision, **options):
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
            return await runner(client, DecisionRequest(**values), **options)

    async def test_main_pipeline_and_json_serialization(self):
        with patch("app.agent.llm.ChatOpenAI") as constructor:
            result = await self.run_graph()
        constructor.assert_not_called()
        self.assertIn("候选分类来自业务接口。", result["limitations"])
        self.assertIn("关键词匹配，不是语义理解。", result["limitations"])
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

    def mock_ambiguous_categories(self):
        rows = [
            {"id": 2, "name": "休闲", "icon": "a.png", "sort": 1},
            {"id": 3, "name": "休闲娱乐", "icon": "b.png", "sort": 2},
        ]
        self.overrides[TYPE_PATH] = lambda _: httpx2.Response(200, json=ok(rows))

    async def test_multiple_categories_ask_user_to_choose(self):
        self.mock_ambiguous_categories()
        result = await self.run_graph()
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("休闲（2）", result["question"])
        self.assertIn("休闲娱乐（3）", result["question"])
        self.assertIsNone(result["matched_type"])
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_semantic_choice_resolves_keyword_ambiguity(self):
        self.mock_ambiguous_categories()
        model = FakeListChatModel(responses=['{"type_id":2,"reason":"休闲"}'])
        result = await self.run_graph(category_mapper=SemanticCategoryMapper(model))
        self.assertEqual(result["matched_type"], {
            "type_id": 2, "name": "休闲", "match": "semantic",
        })
        self.assertIsNone(result["question"])
        self.assertIn(NEARBY_PATH, self.paths)

    async def test_semantic_null_asks_even_when_keyword_matches(self):
        model = FakeListChatModel(responses=['{"type_id":null,"reason":"休闲"}'])
        result = await self.run_graph(category_mapper=SemanticCategoryMapper(model))
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("参考分类有 休闲", result["question"])
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_semantic_window_reports_truncation_and_keyword_fallback_uses_all_rows(self):
        rows = [{"id": i, "name": f"分类{i}号", "icon": "a.png", "sort": i} for i in range(1, 51)]
        rows.append({"id": 51, "name": "休闲", "icon": "a.png", "sort": 51})
        self.overrides[TYPE_PATH] = lambda _: httpx2.Response(200, json=ok(rows))
        self.overrides[NEARBY_PATH] = lambda _: httpx2.Response(200, json=ok([]))
        model = FakeListChatModel(responses=['{"type_id":51,"reason":"休闲"}'])
        result = await self.run_graph(category_mapper=SemanticCategoryMapper(model))
        self.assertEqual(result["matched_type"], {"type_id": 51, "name": "休闲", "match": "exact"})
        self.assertIn("语义分类本轮仅检查接口返回的前 50 项。", result["limitations"])

    async def test_mapper_errors_fall_back_to_keywords_with_reason_code(self):
        class UnavailableMapper:
            async def choose(self, preference_text, items):
                raise RuntimeError("provider unavailable")

        model = FakeListChatModel(responses=['{"type_id":999,"reason":"休闲"}'])
        for mapper, code in [
            (SemanticCategoryMapper(model), "model_output_error"),
            (UnavailableMapper(), "model_call_error"),
        ]:
            with self.subTest(code=code):
                result = await self.run_graph(category_mapper=mapper)
                self.assertEqual(result["matched_type"]["match"], "exact")
                self.assertIn(
                    "语义匹配失败，已退回关键词匹配；结果仅按分类名包含关系匹配。",
                    result["limitations"],
                )
                self.assertEqual(result["errors"][0]["code"], code)

    async def test_mapper_timeout_with_budget_falls_back_to_keywords(self):
        class TimedOutMapper:
            async def choose(self, preference_text, items):
                raise TimeoutError("provider timed out")

        result = await self.run_graph(category_mapper=TimedOutMapper(), budget=RunBudget())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["matched_type"]["match"], "exact")
        self.assertEqual(result["errors"][0]["code"], "model_call_error")

    async def test_semantic_mapper_timeout_does_not_fall_back_to_keywords(self):
        class SlowMapper:
            async def choose(self, preference_text, items):
                await asyncio.sleep(0.3)

        result = await self.run_graph(
            category_mapper=SlowMapper(),
            budget=RunBudget(max_seconds=0.2),
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "timeout")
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

    async def test_explicit_keyword_without_location_ignores_category_ambiguity(self):
        self.mock_ambiguous_categories()
        result = await self.run_graph(fields={"longitude": None, "latitude": None, "search_keyword": "休闲"})
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.paths[0], NAME_PATH)
        self.assertNotIn(TYPE_PATH, self.paths)

    async def test_negated_preference_asks_before_any_tool_call(self):
        for runner in (run_decision, run_supervisor):
            for preference in ("不想吃休闲", "不要休闲", "拒绝休闲"):
                result = await self.run_graph(
                    runner=runner, fields={"preference_text": preference, "search_keyword": "休闲"},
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
        self.assertIn("本轮只评估接口返回的前 5 家商铺。", result["limitations"])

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
        for runner in (run_decision, run_supervisor):
            self.paths.clear()
            self.overrides[VOUCHER_PATH] = lambda _: httpx2.Response(
                200, json=ok([expired, large_face_value, voucher()]),
            )
            result = await self.run_graph(
                runner=runner, bill_amount_fen=10001, conditions_confirmed=True,
            )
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
        for runner in (run_decision, run_supervisor):
            self.paths.clear()
            self.overrides[NEARBY_PATH] = lambda _: httpx2.Response(
                200, json=ok([shop() | {"avgPrice": 80}]),
            )
            result = await self.run_graph(
                runner=runner, bill_amount_fen=30000, conditions_confirmed=True,
            )
            self.assertFalse(result["suggestions"] or result["vouchers"] or result["expenses"])
            self.assertIn("本轮候选商铺的登记人均价均超过预算，已跳过优惠评估。", result["limitations"])
            self.assertNotIn(VOUCHER_PATH, self.paths)
            self.assertNotIn(EXPENSE_PATH, self.paths)
            self.overrides[NEARBY_PATH] = lambda _: httpx2.Response(
                200, json=ok([shop() | {"avgPrice": 45}]),
            )
            result = await self.run_graph(
                runner=runner, bill_amount_fen=30000, conditions_confirmed=True,
            )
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
        self.assertEqual(result["steps"], ["check_conditions", "resolve_category"])
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(self.paths, [TYPE_PATH])

    async def test_timeout_during_tool_preserves_prior_steps(self):
        now = [0.0]

        def slow_category(request):
            now[0] = 31.0
            return route(request)

        def create_context(client, **options):
            return AgentContext(client, clock=lambda: now[0], **options)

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
