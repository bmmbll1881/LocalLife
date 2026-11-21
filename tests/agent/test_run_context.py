"""验证共享预算真实约束 StructuredTool 的调用。"""

import asyncio
import unittest

from app.agent.business_client import BusinessAPIError
from app.agent.run_context import (
    AgentContext,
    RunBudget,
    RunLimitExceeded,
    ToolAuthorizationError,
)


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