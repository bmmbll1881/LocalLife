"""持久化追踪存储、失败隔离、中断未知状态、重放与接口隔离测试。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json

import httpx2
import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent import session
from app.agent.run_context import AgentContext, RunBudget, RunLimitExceeded
from app.agent.schemas import DecisionRequest
from app.agent.session import InMemorySessionStore, TurnRequest, run_turn
from app.agent.trace import READ_ONLY_TOOLS, TurnTrace
from app.agent.trace_store import InMemoryTraceStore, TraceWriteError
from fake_model import ScriptedDecisionModel


ALICE = {"Authorization": "Bearer token-a"}
BOB = {"Authorization": "Bearer token-b"}


class _FakeRedis:
    def __init__(self):
        self.users = {"login:token:token-a": "1", "login:token:token-b": "2"}

    def hgetall(self, key):
        return {"id": self.users[key]} if key in self.users else {}

    def expire(self, key, seconds):
        pass

    def get(self, key):
        return json.dumps([{"id": 1, "name": "火锅"}])


class _FakeService:
    def __init__(self):
        self.redis = _FakeRedis()
        self.db = self

    def start(self):
        self.agent_sessions = InMemorySessionStore()
        self.agent_traces = InMemoryTraceStore()

    def close(self):
        pass

    def auth_epoch(self):
        return 0

    def rows(self, sql, params):
        if "tb_shop" in sql:
            return [{
                "id": 12,
                "name": "老字号火锅",
                "type_id": 1,
                "area": "西湖区",
                "address": "文一路 12 号",
                "x": 120.1,
                "y": 30.2,
                "avg_price": 80,
                "sold": 100,
                "comments": 20,
                "score": 48,
                "open_hours": "10:00-22:00",
            }]
        return []


@pytest.fixture
def api_client(monkeypatch):
    svc = _FakeService()
    monkeypatch.setattr(main, "Service", lambda: svc)
    monkeypatch.delenv("LOCALLIFE_AGENT_MODEL", raising=False)
    monkeypatch.delenv("LOCALLIFE_AGENT_API_KEY", raising=False)
    with TestClient(main.app) as client:
        main.app.state.agent_model = ScriptedDecisionModel()
        yield client, svc


def test_unclosed_step_and_trace_map_to_interrupted_or_unknown():
    async def run():
        store = InMemoryTraceStore()
        await store.create_trace(
            trace_id="t-crashed",
            user_id=1,
            session_id="s-1",
            orchestration="multi_agent",
            model="agnes-3.0-flash",
        )
        root_step = "step-1"
        await store.start_step(
            trace_id="t-crashed",
            step_id=root_step,
            parent_step_id=None,
            seq=1,
            kind="model_call",
            agent_id="master",
            name="master_model",
            input_data={"round": 1},
        )
        await store.finish_step(
            trace_id="t-crashed",
            step_id=root_step,
            status="completed",
            output_data={"tool_calls": ["delegate"]},
            duration_ms=15,
        )
        await store.start_step(
            trace_id="t-crashed",
            step_id="step-2",
            parent_step_id=root_step,
            seq=2,
            kind="delegate",
            agent_id="master",
            name="delegate",
            input_data={"tools": ["find_shops"]},
        )
        # No finish_step on step-2 and no finish_trace -> process died / disconnected mid-flight.
        view = await store.get_trace("t-crashed", user_id=1)
        assert view is not None
        assert view["status"] == "interrupted_or_unknown"
        assert view["status_label"] == "中断或结果未知"
        assert [step["step_id"] for step in view["steps"]] == ["step-1", "step-2"]
        assert view["steps"][0]["children_step_ids"] == ["step-2"]
        assert view["steps"][0]["status"] == "completed"
        assert view["steps"][1]["status"] == "interrupted_or_unknown"
        assert view["steps"][1]["status_label"] == "中断或结果未知"

    asyncio.run(run())


def test_trace_write_failure_halts_execution_before_model_and_tool_calls(api_client, monkeypatch):
    client, svc = api_client
    model_calls = 0

    class CountingModel(ScriptedDecisionModel):
        async def ainvoke(self, messages):
            nonlocal model_calls
            model_calls += 1
            return await super().ainvoke(messages)

        def bind_tools(self, tools, **kwargs):
            nonlocal model_calls
            model_calls += 1
            return super().bind_tools(tools, **kwargs)

    main.app.state.agent_model = CountingModel()

    async def fail_create_trace(**_kwargs):
        raise TraceWriteError("MySQL 追踪写入失败")

    monkeypatch.setattr(svc.agent_traces, "create_trace", fail_create_trace)
    resp = client.post(
        "/api/agent/turn",
        headers=ALICE,
        json={"orchestration": "single_agent", "conditions": {"people": 2, "preference_text": "火锅"}},
    )
    assert resp.status_code == 500
    assert resp.headers["X-LocalLife-Agent-Error"] == "trace_write_failed"
    body = resp.json()
    assert body["success"] is False
    assert body["traceId"] == resp.headers["X-Trace-Id"]
    assert model_calls == 0


def test_step_write_failure_stops_subsequent_tool_calls():
    class CountingClient:
        def __init__(self):
            self.calls = 0

        async def search_shops(self, keyword, current=1):
            self.calls += 1
            return {"shops": [], "limitations": []}

    class FailStepStore(InMemoryTraceStore):
        async def start_step(self, **kwargs):
            raise TraceWriteError("step 持久化失败")

    async def run():
        store = FailStepStore()
        trace = TurnTrace("single_agent", store=store, user_id=1, session_id="s-fail")
        client = CountingClient()
        ctx = AgentContext(client, trace=trace)
        with pytest.raises(TraceWriteError):
            await ctx.call_tool("search_shops", keyword="火锅")
        assert client.calls == 0
        assert ctx.tool_calls == 0

    asyncio.run(run())


def test_timeout_preserves_persisted_steps_and_is_queryable_by_trace_id(api_client, monkeypatch):
    client, _ = api_client
    original_call = AgentContext.call_tool

    async def slow_after_step(self, name, /, **arguments):
        if self.tool_calls == 0 and name == "search_shops":
            return await original_call(self, name, **arguments)
        raise RunLimitExceeded("timeout", "决策运行时间已达上限。")

    # Use first turn to trigger extract_request + find_shops, then timeout on next step
    first = client.post(
        "/api/agent/turn",
        headers=ALICE,
        json={"orchestration": "single_agent", "conditions": {"people": 2}},
    )
    assert first.status_code == 200
    sid = first.json()["data"]["session_id"]

    async def timeout_on_search(self, name, /, **arguments):
        raise RunLimitExceeded("timeout", "决策运行时间已达上限。")

    monkeypatch.setattr(AgentContext, "_invoke_tool", timeout_on_search)
    failed = client.post(
        "/api/agent/turn",
        headers=ALICE,
        json={"orchestration": "single_agent", "session_id": sid, "text": "找火锅"},
    )
    assert failed.status_code == 504
    err_body = failed.json()
    trace_id = err_body["traceId"]
    assert trace_id == failed.headers["X-Trace-Id"]

    trace_resp = client.get(f"/api/agent/traces/{trace_id}", headers=ALICE)
    assert trace_resp.status_code == 200
    trace_data = trace_resp.json()["data"]
    assert trace_data["trace_id"] == trace_id
    assert trace_data["status"] == "timed_out"
    assert trace_data["error_code"] == "timeout"
    assert len(trace_data["steps"]) >= 2
    assert trace_data["steps"][0]["kind"] == "model_call"
    assert trace_data["steps"][0]["agent_id"] == "intent_extractor"
    assert trace_data["steps"][0]["status"] == "completed"
    assert any(step["status"] == "timed_out" and step["error_code"] == "timeout" for step in trace_data["steps"])


def test_idempotent_replay_preserves_trace_id_zero_calls_and_records_replay_step(api_client):
    client, _ = api_client
    headers = ALICE | {"Idempotency-Key": "replay-trace-key"}
    payload = {"orchestration": "single_agent", "conditions": {"people": 2, "preference_text": "火锅"}}

    first = client.post("/api/agent/turn", headers=headers, json=payload)
    assert first.status_code == 200
    original_trace_id = first.headers["X-Trace-Id"]
    first_data = first.json()["data"]
    assert first_data["trace_id"] == original_trace_id
    assert int(first.headers["X-LocalLife-Model-Calls"]) >= 1

    second = client.post("/api/agent/turn", headers=headers, json=payload)
    assert second.status_code == 200
    assert second.headers["X-Trace-Id"] == original_trace_id
    assert second.headers["X-LocalLife-Model-Calls"] == "0"
    assert second.headers["X-LocalLife-Model-Attempts"] == "0"
    assert second.json()["data"] == first_data

    trace_resp = client.get(f"/api/agent/traces/{original_trace_id}", headers=ALICE)
    assert trace_resp.status_code == 200
    steps = trace_resp.json()["data"]["steps"]
    replay_steps = [step for step in steps if step["kind"] == "replay"]
    assert len(replay_steps) == 1
    assert replay_steps[0]["status"] == "completed"
    assert replay_steps[0]["metrics"] == {"model_calls": 0, "tool_calls": 0, "replayed": True}


def test_trace_query_account_isolation_expiry_and_error_trace_ids(api_client):
    client, svc = api_client

    # Missing orchestration on POST /api/agent/turn returns 422 with traceId + X-Trace-Id
    missing_orch = client.post("/api/agent/turn", headers=ALICE, json={"conditions": {"people": 2}})
    assert missing_orch.status_code == 422
    assert missing_orch.json()["traceId"] == missing_orch.headers["X-Trace-Id"]

    # Non-agent paths do not inject traceId unexpectedly
    not_found_trace = client.get("/api/agent/traces/nonexistent_trace_id", headers=ALICE)
    assert not_found_trace.status_code == 404
    assert not_found_trace.json()["traceId"] == not_found_trace.headers["X-Trace-Id"]

    turn = client.post(
        "/api/agent/turn",
        headers=ALICE,
        json={"orchestration": "multi_agent", "conditions": {"people": 2, "preference_text": "火锅"}},
    )
    assert turn.status_code == 200
    trace_id = turn.json()["data"]["trace_id"]

    assert client.get(f"/api/agent/traces/{trace_id}", headers=ALICE).status_code == 200
    # Cross-account access rejected cleanly
    other = client.get(f"/api/agent/traces/{trace_id}", headers=BOB)
    assert other.status_code == 404
    assert other.json()["traceId"] == other.headers["X-Trace-Id"]
    # Unauthenticated access rejected
    assert client.get(f"/api/agent/traces/{trace_id}").status_code == 401

    # Expired trace is hidden and pruned
    svc.agent_traces._traces[trace_id]["expires_at"] = datetime.now(timezone.utc) - timedelta(seconds=1)
    assert client.get(f"/api/agent/traces/{trace_id}", headers=ALICE).status_code == 404
    assert svc.agent_traces.prune_expired() == 1
