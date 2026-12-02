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


def test_evidence_trace_splits_business_and_knowledge_durations():
    from app.agent.adapters import EvidencePage
    from app.agent.rag_evidence import KnowledgeEvidence, refused

    class FakeKnowledge:
        available = True

        def __init__(self, outcome):
            self.outcome = outcome

        async def search(self, shop_id, *, available_seconds=None):
            await asyncio.sleep(0.06)
            return self.outcome

    class EvidenceClient:
        def __init__(self, outcome):
            self.knowledge = FakeKnowledge(outcome)

        async def get_shop_evidence(self, shop_id, current=1):
            return EvidencePage(shop_id=shop_id, current=current, items=[], limitations=[])

    trace = TurnTrace("pipeline")
    context = AgentContext(
        EvidenceClient(KnowledgeEvidence(shop_id=1, status="success", refused=False)),
        trace=trace,
    )
    result = asyncio.run(context.call_tool("get_shop_evidence", shop_id=1))
    assert result["success"] is True
    assert len(trace.events) == 2
    assert trace.events[0]["tool"] == "get_shop_evidence"
    assert trace.events[0]["source"] == "business"
    assert trace.events[0]["error_code"] is None
    assert trace.events[0]["duration_ms"] < 40
    assert trace.events[1]["tool"] == "get_shop_evidence"
    assert trace.events[1]["source"] == "knowledge"
    assert trace.events[1]["error_code"] is None
    assert trace.events[1]["duration_ms"] >= 40

    trace_timeout = TurnTrace("pipeline")
    ctx_timeout = AgentContext(
        EvidenceClient(refused(shop_id=1, reason="timeout")),
        trace=trace_timeout,
    )
    asyncio.run(ctx_timeout.call_tool("get_shop_evidence", shop_id=1))
    assert trace_timeout.events[1]["source"] == "knowledge"
    assert trace_timeout.events[1]["error_code"] == "timeout"


def test_model_planner_never_receives_note_or_knowledge_excerpts():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from app.agent.graph import initial_state
    from app.agent.planner import ModelPlanner
    from app.agent.schemas import DecisionRequest

    seen_prompts = []

    class SpyModel(FakeListChatModel):
        async def ainvoke(self, messages, *args, **kwargs):
            seen_prompts.extend(str(msg.content) for msg in messages)
            return await super().ainvoke(messages, *args, **kwargs)

    state = initial_state(DecisionRequest(people=2, preference_text="美食"),
                          bill_amount_fen=10000, conditions_confirmed=True)
    state["candidates"] = [{"shop_id": 1}]
    state["evidence"] = [{
        "shop_id": 1,
        "items": [{"excerpt": "UNTRUSTED_BLOG_SENTINEL"}],
        "knowledge": {"citations": [{"excerpt": "UNTRUSTED_KNOWLEDGE_SENTINEL"}]},
    }]
    planner = ModelPlanner(SpyModel(responses=['{"first":"voucher"}']))
    role = asyncio.run(planner.prioritize(state, AgentContext(FakeClient())))
    assert role.value == "voucher"
    joined = "\n".join(seen_prompts)
    assert "UNTRUSTED_BLOG_SENTINEL" not in joined
    assert "UNTRUSTED_KNOWLEDGE_SENTINEL" not in joined
