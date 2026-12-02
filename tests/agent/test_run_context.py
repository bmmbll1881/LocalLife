"""验证共享预算真实约束 StructuredTool 的调用。"""

import asyncio
import unittest

import httpx2

from app.agent.business_client import BusinessAPIClient, BusinessAPIError
from app.agent.run_context import (
    AgentContext,
    RunBudget,
    RunLimitExceeded,
    ToolAuthorizationError,
)
from app.agent.trace import TurnTrace
from test_decision_tools import expense, ok, voucher


class FakeClient:
    def __init__(self):
        self.calls = 0

    async def list_shop_types(self):
        self.calls += 1
        return {"items": []}


class RunContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_whitelist_rejects_unknown_tool(self):
        client = FakeClient()
        context = AgentContext(client)
        self.assertEqual(set(context.tools), {
            "list_shop_types", "search_nearby_shops", "search_shops",
            "get_shop_evidence", "list_vouchers", "estimate_expense",
        })
        with self.assertRaises(RunLimitExceeded) as failure:
            await context.call_tool("unknown")
        self.assertEqual(failure.exception.code, "tool_forbidden")
        self.assertEqual(context.tool_calls, 0)
        self.assertEqual(client.calls, 0)

    async def test_call_count_limit(self):
        client = FakeClient()
        context = AgentContext(client, budget=RunBudget(max_tool_calls=1))
        self.assertEqual(await context.call_tool("list_shop_types"), {
            "success": True, "data": {"items": []}, "error": None,
        })
        with self.assertRaises(RunLimitExceeded) as raised:
            await context.call_tool("list_shop_types")
        self.assertEqual(raised.exception.code, "budget_exceeded")
        self.assertEqual(context.tool_calls, 1)
        self.assertEqual(client.calls, 1)

    async def test_fake_clock_expires_before_call(self):
        client = FakeClient()
        now = [0.0]
        context = AgentContext(client, clock=lambda: now[0])
        now[0] = 31.0
        with self.assertRaises(RunLimitExceeded) as raised:
            await context.call_tool("list_shop_types")
        self.assertEqual(raised.exception.code, "timeout")
        self.assertEqual(context.elapsed_seconds, 31.0)
        self.assertEqual(client.calls, 0)

    async def test_business_error_envelope_is_preserved(self):
        class FailingClient(FakeClient):
            async def list_shop_types(self):
                raise BusinessAPIError("http_status", "测试错误", status_code=503)

        context = AgentContext(FailingClient())
        self.assertEqual(await context.call_tool("list_shop_types"), {
            "success": False,
            "data": None,
            "error": {"code": "http_status", "status_code": 503},
        })
        self.assertEqual(context.tool_calls, 1)

    async def test_authorization_errors_are_raised(self):
        for code, status in (("authentication", 401), ("forbidden", 403)):
            class DeniedClient(FakeClient):
                async def list_shop_types(self):
                    raise BusinessAPIError(code, "拒绝", status_code=status)

            context = AgentContext(DeniedClient())
            with self.subTest(status=status):
                with self.assertRaises(ToolAuthorizationError):
                    await context.call_tool("list_shop_types")
                self.assertEqual(context.tool_calls, 1)

    async def test_concurrency_is_limited_to_three(self):
        release = asyncio.Event()
        three_started = asyncio.Event()

        class ConcurrentClient(FakeClient):
            active = 0
            peak = 0

            async def list_shop_types(self):
                self.calls += 1
                self.active += 1
                self.peak = max(self.peak, self.active)
                if self.active == 3:
                    three_started.set()
                try:
                    await release.wait()
                    return {"items": []}
                finally:
                    self.active -= 1

        client = ConcurrentClient()
        context = AgentContext(client)
        tasks = [
            asyncio.create_task(context.call_tool("list_shop_types"))
            for _ in range(6)
        ]
        try:
            await asyncio.wait_for(three_started.wait(), timeout=5)
            self.assertEqual(client.calls, 3)
            release.set()
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(client.peak, 3)
        self.assertEqual(client.active, 0)
        self.assertEqual(client.calls, 6)
        self.assertEqual(context.tool_calls, 6)

    def test_run_budget_rejects_invalid_tool_call_and_time_bounds(self):
        invalid_kwargs = [
            {"max_tool_calls": 0},
            {"max_tool_calls": -3},
            {"max_tool_calls": True},
            {"max_seconds": 0},
            {"max_seconds": -1.0},
            {"max_seconds": float("nan")},
            {"max_seconds": float("inf")},
            {"max_seconds": True},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RunBudget(**kwargs)

    def test_tools_mapping_hides_disallowed_tools(self):
        context = AgentContext(FakeClient(), allowed_tools=frozenset({"list_shop_types"}))
        self.assertEqual(set(context.tools), {"list_shop_types"})
        self.assertNotIn("estimate_expense", context.tools)

    async def test_invalid_arguments_return_invalid_input_without_budget_charge(self):
        trace = TurnTrace("pipeline")
        client = FakeClient()
        context = AgentContext(client, trace=trace)
        invalid_calls = [
            ("search_nearby_shops", {"type_id": 1, "x": 120.0, "y": 30.0, "radius": 0}),
            ("search_shops", {"keyword": ""}),
            ("list_shop_types", {"extra": 1}),
        ]
        for name, kwargs in invalid_calls:
            with self.subTest(tool=name, kwargs=kwargs):
                result = await context.call_tool(name, **kwargs)
                self.assertEqual(result, {
                    "success": False,
                    "data": None,
                    "error": {"code": "invalid_input", "status_code": None},
                })
        self.assertEqual(context.tool_calls, 0)
        self.assertEqual(client.calls, 0)
        self.assertEqual([event["error_code"] for event in trace.events], ["invalid_input"] * 3)

    async def test_estimate_expense_prefetches_voucher_snapshot_within_budget(self):
        def make_http(calls):
            def handler(request):
                calls.append(f"{request.method}:{request.url.path}")
                if request.url.path == "/api/voucher/list/1":
                    return httpx2.Response(200, json=ok([voucher()]))
                return httpx2.Response(200, json=ok(expense(bill=20000, people=2)))

            return httpx2.AsyncClient(
                base_url="http://locallife.test",
                transport=httpx2.MockTransport(handler),
                trust_env=False,
            )

        class WrappedClient:
            def __init__(self, inner):
                self._inner = inner

            async def list_vouchers(self, shop_id):
                return await self._inner.list_vouchers(shop_id)

            async def estimate_expense(self, shop_id, **kwargs):
                return await self._inner.estimate_expense(shop_id, **kwargs)

        for wrap in (False, True):
            with self.subTest(wrapped=wrap):
                calls = []
                async with make_http(calls) as http:
                    raw = BusinessAPIClient(http, token="unit-test-token")
                    client = WrappedClient(raw) if wrap else raw

                    # 预算仅够一次调用时，预拉券页后即触发 budget_exceeded，不会发出第二次 HTTP。
                    tight = AgentContext(client, budget=RunBudget(max_tool_calls=1))
                    with self.assertRaises(RunLimitExceeded) as raised:
                        await tight.call_tool(
                            "estimate_expense", shop_id=1, bill_amount=20000, people=2,
                            voucher_id=7, conditions_confirmed=True,
                        )
                    self.assertEqual(raised.exception.code, "budget_exceeded")
                    self.assertEqual(calls, ["GET:/api/voucher/list/1"])
                    self.assertEqual(tight.tool_calls, 1)

                    calls.clear()
                    trace = TurnTrace("pipeline")
                    ctx = AgentContext(client, trace=trace)
                    res = await ctx.call_tool(
                        "estimate_expense", shop_id=1, bill_amount=20000, people=2,
                        voucher_id=7, conditions_confirmed=True,
                    )
                    self.assertTrue(res["success"])
                    self.assertEqual(calls, ["GET:/api/voucher/list/1", "POST:/api/voucher/estimate"])
                    self.assertEqual(ctx.tool_calls, 2)
                    self.assertEqual([e["tool"] for e in trace.events], ["list_vouchers", "estimate_expense"])

                    # 已有快照时（包括包装客户端）只发一次 POST。
                    calls.clear()
                    ctx2 = AgentContext(client)
                    await ctx2.call_tool("list_vouchers", shop_id=1)
                    await ctx2.call_tool(
                        "estimate_expense", shop_id=1, bill_amount=20000, people=2,
                        voucher_id=7, conditions_confirmed=True,
                    )
                    self.assertEqual(calls, ["GET:/api/voucher/list/1", "POST:/api/voucher/estimate"])
                    self.assertEqual(ctx2.tool_calls, 2)