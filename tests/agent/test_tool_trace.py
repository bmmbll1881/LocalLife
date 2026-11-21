"""工具级授权与每轮追踪的定向测试。"""

import asyncio
import json

import pytest

from app.agent.business_client import BusinessAPIError
from app.agent.run_context import AgentContext, RunBudget, RunLimitExceeded, ToolAuthorizationError
from app.agent.trace import TurnTrace


class FakeClient:
    def __init__(self, error=None, hang=False):
        self.calls = 0
        self.error = error
        self.hang = hang

    async def search_shops(self, keyword, current=1):
        self.calls += 1
        if self.hang:
            await asyncio.sleep(5)
        if self.error:
            raise self.error
        return {"success": True, "data": {"private": keyword}, "error": None}


@pytest.mark.parametrize("name", ["search_shops", "private-unknown-tool"])
def test_denied_before_dispatch(name):
    client = FakeClient()
    trace = TurnTrace("pipeline")
    context = AgentContext(client, trace=trace, allowed_tools=frozenset())
    with pytest.raises(RunLimitExceeded) as failure:
        asyncio.run(context.call_tool(name, keyword="secret-search"))
    assert failure.value.code == "tool_forbidden"
    assert context.tool_calls == client.calls == 0
    expected_name = "search_shops" if name == "search_shops" else "unknown"
    assert trace.events[0]["tool"] == expected_name
    assert trace.events[0]["error_code"] == "tool_forbidden"


@pytest.mark.parametrize("orchestration", ["pipeline", "supervisor"])
def test_turn_passes_policy_to_both_graphs(orchestration):
    from app.agent.schemas import DecisionRequest
    from app.agent.session import InMemorySessionStore, TurnRequest, run_turn

    client = FakeClient()
    trace = TurnTrace(orchestration)
    result = asyncio.run(run_turn(
        InMemorySessionStore(), client,
        TurnRequest(user_id=1, conditions=DecisionRequest(people=2, preference_text="火锅"),
                    orchestration=orchestration),
        allowed_tools=frozenset(), trace=trace,
    ))
    assert result.decision["status"] == "failed"
    assert result.decision["errors"][0]["code"] == "tool_forbidden"
    assert result.decision["tool_calls"] == client.calls == 0
    assert trace.events[0]["tool"] == "list_shop_types"
    assert trace.events[0]["error_code"] == "tool_forbidden"


@pytest.mark.parametrize("status", [401, 403])
def test_business_auth_still_fails_the_run(status):
    trace = TurnTrace("pipeline")
    client = FakeClient(BusinessAPIError("forbidden", "private-error", status_code=status))
    context = AgentContext(client, trace=trace)
    with pytest.raises(ToolAuthorizationError):
        asyncio.run(context.call_tool("search_shops", keyword="secret-search"))
    assert context.tool_calls == client.calls == 1
    assert trace.events[0]["error_code"] == "auth_error"


def test_timeout_event():
    async def execute():
        trace = TurnTrace("supervisor")
        context = AgentContext(FakeClient(hang=True), trace=trace, budget=RunBudget(max_seconds=0.05))
        with pytest.raises(RunLimitExceeded):
            await context.call_tool("search_shops", keyword="secret-search")
        assert trace.events[0]["error_code"] == "timeout"

    asyncio.run(execute())


def test_trace_is_bounded_and_uses_fixed_values(caplog):
    trace = TurnTrace("pipeline")
    context = AgentContext(FakeClient(), trace=trace)
    asyncio.run(context.call_tool("search_shops", keyword="secret-search"))
    for _ in range(trace.max_events):
        trace.tool_finished("private-tool-name", trace.started, "private-error")
    with caplog.at_level("INFO", logger="locallife.agent.turn"):
        trace.finish("completed")
    message = caplog.records[-1].getMessage()
    entry = json.loads(message)
    assert entry["trace_id"] == trace.trace_id
    assert len(entry["tools"]) == trace.max_events
    assert entry["dropped_tool_events"] == 1
    assert entry["tools"][0]["error_code"] is None
    assert entry["tools"][1]["error_code"] == "tool_error"
    assert all(event["duration_ms"] >= 0 for event in entry["tools"])
    for secret in ("secret-search", "private-tool-name", "private-error"):
        assert secret not in message
