import unittest
import asyncio

import httpx2
from langchain_core.messages import AIMessage

from app.agent.graph import run_decision
from app.agent.planner import ModelPlanner
from app.agent.run_context import RunBudget
from app.agent.schemas import DecisionRequest
from app.agent.supervisor import Supervisor, run_supervisor
from app.agent.tasks import AgentRole, TaskResult
from app.agent.experts import default_experts
from app.agent.business_client import BusinessAPIClient
from test_decision_tools import route

TYPE_PATH = "/api/shop-type/list"
EVIDENCE_PATH = "/api/shop/1/evidence"
VOUCHER_PATH = "/api/voucher/list/1"
EXPENSE_PATH = "/api/voucher/estimate"


class FakeClient:
    async def list_shop_types(self):
        return {"items": [{"type_id": 1, "name": "火锅"}]}

    async def search_shops(self, keyword, current=1):
        return {"items": [{"shop_id": 1, "name": "店", "type_id": 1,
                           "address": "地址", "distance_m": None}], "limitations": []}

    async def get_shop_evidence(self, shop_id, current=1):
        return {"shop_id": shop_id, "items": [], "limitations": []}

    async def list_vouchers(self, shop_id):
        return {"shop_id": shop_id, "items": [], "limitations": []}


class SupervisorTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_planner_can_only_reorder_independent_experts(self):
        class Model:
            async def ainvoke(self, messages):
                self.messages = messages
                return AIMessage(content='{"first":"voucher"}')

        model = Model()
        request = DecisionRequest(people=2, preference_text="火锅")
        baseline = await run_supervisor(FakeClient(), request)
        planned = await run_supervisor(FakeClient(), request, planner=ModelPlanner(model))
        self.assertNotIn("火锅", model.messages[1].content)
        self.assertEqual(planned["steps"], ["supervisor", "shop_discovery", "voucher",
                                            "evidence", "verification", "finalize"])
        self.assertEqual({k: v for k, v in planned.items() if k != "steps"},
                         {k: v for k, v in baseline.items() if k != "steps"})

    async def test_model_planner_falls_back_on_invalid_role(self):
        class Model:
            async def ainvoke(self, _messages):
                return AIMessage(content='{"first":"verification"}')

        request = DecisionRequest(people=2, preference_text="火锅")
        planned = await run_supervisor(FakeClient(), request, planner=ModelPlanner(Model()))
        self.assertEqual(planned["status"], "completed")
        self.assertEqual(planned["steps"][2:4], ["evidence", "voucher"])
        self.assertEqual([error["code"] for error in planned["errors"]], ["planner_fallback"])

    async def test_handoffs_and_step_order(self):
        request = DecisionRequest(people=2, preference_text="火锅")
        result = await run_supervisor(FakeClient(), request)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["handoffs"], 4)
        self.assertEqual(result["steps"], ["supervisor", "shop_discovery", "evidence",
                                            "voucher", "verification", "finalize"])

    async def test_missing_conditions_use_no_tools(self):
        result = await run_supervisor(FakeClient(), DecisionRequest())
        self.assertEqual(result["status"], "needs_input")
        self.assertEqual(result["tool_calls"], 0)

    async def test_handoff_budget_preserves_discovery(self):
        result = await run_supervisor(FakeClient(), DecisionRequest(people=2, preference_text="火锅"),
                                      budget=RunBudget(max_handoffs=1))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "handoff_budget_exceeded")
        self.assertEqual(len(result["candidates"]), 1)

    async def test_legacy_entry_point_remains_available(self):
        result = await run_decision(FakeClient(), DecisionRequest(people=2, preference_text="火锅"))
        self.assertEqual(result["status"], "completed")

    def test_handoff_budget_must_be_positive(self):
        with self.assertRaises(ValueError):
            RunBudget(max_handoffs=0)

    async def test_missing_radius_returns_needs_input(self):
        request = DecisionRequest(people=2, preference_text="火锅",
                                  longitude=120.0, latitude=30.0)
        result = await run_supervisor(FakeClient(), request)
        self.assertEqual(result["status"], "needs_input")
        self.assertIn("多少米", result["question"])
        self.assertEqual(result["matched_type"]["name"], "火锅")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["steps"], ["supervisor", "shop_discovery"])

    async def test_category_ambiguity_returns_needs_input(self):
        class AmbiguousClient(FakeClient):
            async def list_shop_types(self):
                return {"items": [
                    {"type_id": 1, "name": "火锅"},
                    {"type_id": 2, "name": "火锅店"},
                ]}

        result = await run_supervisor(
            AmbiguousClient(), DecisionRequest(people=2, preference_text="火锅")
        )
        self.assertEqual(result["status"], "needs_input")
        self.assertIsNone(result["matched_type"])
        self.assertIn("候选有", result["question"])
        self.assertEqual(result["steps"], ["supervisor", "shop_discovery"])

    async def test_evidence_503_still_degrades(self):
        def respond(request):
            if request.url.path == EVIDENCE_PATH:
                return httpx2.Response(503)
            return route(request)

        async with httpx2.AsyncClient(
            base_url="https://example.invalid",
            transport=httpx2.MockTransport(respond),
        ) as http:
            result = await run_supervisor(
                BusinessAPIClient(http, token="test-token"), self.http_request()
            )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["errors"][0]["code"], "tool_error")
        suggestion, = result["suggestions"]
        self.assertEqual(suggestion["citations"], [])
        self.assertIn("该店口碑取证失败，本轮未取得口碑资料。", suggestion["limitations"])

    async def test_authorization_failures_are_fatal(self):
        cases = [
            (TYPE_PATH, 401, "shop_discovery"),
            (EVIDENCE_PATH, 403, "evidence"),
            (VOUCHER_PATH, 403, "voucher"),
            (EXPENSE_PATH, 403, "voucher"),
        ]
        for path, status, scope in cases:
            def respond(request, target=path, code=status):
                if request.url.path == target:
                    return httpx2.Response(code)
                return route(request)

            async with httpx2.AsyncClient(
                base_url="https://example.invalid",
                transport=httpx2.MockTransport(respond),
            ) as http:
                result = await run_supervisor(
                    BusinessAPIClient(http, token="test-token"), self.http_request(),
                    bill_amount_fen=10000 if path == EXPENSE_PATH else None,
                )
            with self.subTest(path=path):
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["errors"][0]["code"], "auth_error")
                self.assertEqual(result["errors"][0]["scope"], scope)
                self.assertEqual(result["suggestions"], [])
            if scope != "shop_discovery":
                self.assertTrue(result["candidates"])

    async def test_http_behavior_matches_decision_and_payloads_are_isolated(self):
        payload_keys = []
        responses = []

        class RecordingExpert:
            def __init__(self, delegate): self.delegate, self.role = delegate, delegate.role
            async def handle(self, task, context):
                payload_keys.append((self.role, set(task.payload)))
                return await self.delegate.handle(task, context)

        supervisor = Supervisor({role: RecordingExpert(expert)
                                 for role, expert in default_experts().items()})
        request = DecisionRequest(people=3, preference_text="休闲", longitude=120.0,
                                  latitude=30.0, radius_m=3000, budget_per_person_fen=5000)

        async def execute(runner):
            def respond(request):
                response = route(request)
                responses.append((request.method, request.url.path, request.url.query, response.content))
                return response
            async with httpx2.AsyncClient(base_url="https://example.invalid",
                                          transport=httpx2.MockTransport(respond)) as http:
                return await runner(BusinessAPIClient(http, token="test-token"), request)

        responses.clear()
        decision = await execute(run_decision)
        decision_responses = responses.copy()
        responses.clear()
        supervised = await execute(lambda client, req: run_supervisor(client, req, supervisor=supervisor))
        self.assertEqual(responses, decision_responses)
        fields = ("status", "matched_type", "candidates", "evidence", "vouchers", "expenses",
                  "suggestions", "limitations", "tool_calls")
        self.assertEqual({key: supervised[key] for key in fields}, {key: decision[key] for key in fields})
        self.assertEqual(supervised["handoffs"], 4)
        self.assertEqual([keys for _, keys in payload_keys], [
            {"request"}, {"candidates"},
            {"candidates", "request", "bill_amount_fen", "conditions_confirmed"},
            {"candidates", "evidence", "vouchers", "expenses", "request", "bill_amount_fen",
             "conditions_confirmed", "suggestions", "errors"},
        ])

    @staticmethod
    def http_request():
        return DecisionRequest(people=3, preference_text="休闲", longitude=120.0,
                               latitude=30.0, radius_m=3000, budget_per_person_fen=5000)

    async def run_http_with(self, runner, **options):
        async with httpx2.AsyncClient(
            base_url="https://example.invalid",
            transport=httpx2.MockTransport(route),
        ) as http:
            client = BusinessAPIClient(http, token="test-token")
            return await runner(client, self.http_request(), **options)

    async def run_http(self, supervisor=None):
        return await self.run_http_with(run_supervisor, supervisor=supervisor)

    async def test_bill_amount_parity(self):
        decision = await self.run_http_with(
            run_decision, bill_amount_fen=10000, conditions_confirmed=True
        )
        supervised = await self.run_http_with(
            run_supervisor, bill_amount_fen=10000, conditions_confirmed=True
        )
        fields = ("status", "matched_type", "candidates", "evidence", "vouchers",
                  "expenses", "suggestions", "limitations", "errors", "tool_calls")
        self.assertEqual({key: supervised[key] for key in fields},
                         {key: decision[key] for key in fields})
        self.assertEqual(supervised["handoffs"], 4)
        self.assertEqual(supervised["tool_calls"], 5)

    async def test_verification_drops_forged_expense_from_public_result(self):
        experts = default_experts()
        original = experts[AgentRole.VOUCHER]

        class ForgedVoucher:
            role = AgentRole.VOUCHER

            async def handle(self, task, context):
                result = await original.handle(task, context)
                result.data["expenses"][0]["estimated_amount"] = 1
                return result

        experts[AgentRole.VOUCHER] = ForgedVoucher()
        result = await self.run_http_with(
            run_supervisor, supervisor=Supervisor(experts),
            bill_amount_fen=10001, conditions_confirmed=True,
        )
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["suggestions"] or result["expenses"])
        self.assertTrue(any(error["scope"] == "expense:shop:1" for error in result["errors"]))

    async def test_expert_failures_follow_role_policy(self):
        class FailingExpert:
            def __init__(self, role): self.role = role
            async def handle(self, task, context): raise RuntimeError("unavailable")

        for role, label in (
            (AgentRole.EVIDENCE, "证据专家失败，本轮建议无笔记引用。"),
            (AgentRole.VOUCHER, "优惠专家失败，本轮无优惠资料。"),
        ):
            experts = default_experts()
            experts[role] = FailingExpert(role)
            result = await self.run_http(Supervisor(experts))
            self.assertEqual(result["status"], "completed")
            self.assertIn(label, result["limitations"])
            self.assertEqual(result["errors"][0]["code"], "expert_failed")
            self.assertEqual(result["errors"][0]["scope"], role.value)
            suggestion, = result["suggestions"]
            if role is AgentRole.EVIDENCE:
                self.assertEqual(suggestion["citations"], [])
                self.assertEqual(suggestion["voucher_ids"], [7])
            else:
                self.assertEqual(suggestion["citations"], ["blog:23"])
                self.assertEqual(suggestion["voucher_ids"], [])

        for role in (AgentRole.SHOP_DISCOVERY, AgentRole.VERIFICATION):
            experts = default_experts()
            experts[role] = FailingExpert(role)
            result = await self.run_http(Supervisor(experts))
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["suggestions"], [])
            for key in ("candidates", "evidence", "vouchers"):
                self.assertIn(key, result)

    async def test_expert_timeout_is_not_run_timeout(self):
        class TimeoutExpert:
            role = AgentRole.EVIDENCE
            async def handle(self, task, context):
                raise TimeoutError("provider timeout")

        experts = default_experts()
        experts[AgentRole.EVIDENCE] = TimeoutExpert()
        result = await self.run_http(Supervisor(experts))
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["errors"][0]["code"], "expert_timeout")
        self.assertEqual(result["errors"][0]["scope"], "evidence")
        self.assertIn("证据专家失败，本轮建议无笔记引用。", result["limitations"])

    async def test_mismatched_expert_contract_and_slow_expert(self):
        class MismatchedExpert:
            role = AgentRole.SHOP_DISCOVERY
            async def handle(self, task, context):
                return TaskResult(task_id="wrong", role=task.role, status="failed")

        result = await run_supervisor(FakeClient(), DecisionRequest(people=2, preference_text="火锅"),
                                      supervisor=Supervisor({AgentRole.SHOP_DISCOVERY: MismatchedExpert()}))
        self.assertEqual(result["errors"][0], {
            "code": "expert_failed", "scope": "shop_discovery",
            "message": "专家返回了不匹配的任务标识或角色。",
        })

        class UnstructuredExpert:
            role = AgentRole.SHOP_DISCOVERY
            async def handle(self, task, context):
                return {"task_id": task.task_id}

        result = await run_supervisor(FakeClient(), DecisionRequest(people=2, preference_text="火锅"),
                                      supervisor=Supervisor({AgentRole.SHOP_DISCOVERY: UnstructuredExpert()}))
        self.assertEqual(result["errors"][0]["message"], "专家未返回结构化任务结果。")

        class SlowExpert:
            role = AgentRole.SHOP_DISCOVERY
            async def handle(self, task, context): await asyncio.sleep(0.3)

        result = await run_supervisor(FakeClient(), DecisionRequest(people=2, preference_text="火锅"),
                                      budget=RunBudget(max_seconds=0.2),
                                      supervisor=Supervisor({AgentRole.SHOP_DISCOVERY: SlowExpert()}))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["errors"][0]["code"], "timeout")

