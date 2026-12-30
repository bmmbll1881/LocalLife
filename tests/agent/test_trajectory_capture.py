"""Unit tests for the optional trajectory capture hook."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from app.agent.llm import complete_json
from app.agent.run_context import AgentContext
from app.agent.schemas import DecisionRequest
from app.agent.tool_agent import run_single_agent
from app.agent.trajectory import (
    TRAJECTORY_DIR_ENV,
    begin_turn,
    end_turn,
    record_agent_model_call,
    record_intent_call,
    serialize_message,
    serialize_tool_calls,
)
from pydantic import BaseModel


class _JsonPayload(BaseModel):
    people: int | None = None


class _JsonModel:
    async def ainvoke(self, messages):
        return AIMessage(
            content='{"people": 2}',
            usage_metadata={"input_tokens": 12, "output_tokens": 4, "total_tokens": 16},
        )


def test_capture_disabled_has_no_side_effects(tmp_path, monkeypatch):
    monkeypatch.delenv(TRAJECTORY_DIR_ENV, raising=False)
    token = begin_turn(trace_id="trace-disabled", session_id="s-1", user_id=7)
    assert token is None
    record_intent_call(system="sys", user="usr", content='{"people": 2}')
    record_agent_model_call(
        step_name="single_agent_model",
        repair=0,
        tools=[],
        messages=[],
        response=AIMessage(content=""),
    )
    end_turn(token)
    assert not list(tmp_path.glob("*.jsonl"))


def test_capture_writes_intent_and_agent_events(tmp_path, monkeypatch):
    directory = tmp_path / "capture"
    monkeypatch.setenv(TRAJECTORY_DIR_ENV, str(directory))
    token = begin_turn(trace_id="trace-1", session_id="s-1", user_id=7)
    record_intent_call(
        system="sys",
        user='{"text": "两个人"}',
        content='{"people": 2}',
        model_name="teacher",
        input_tokens=10,
        output_tokens=3,
    )
    record_agent_model_call(
        step_name="single_agent_model",
        repair=0,
        tools=[{"name": "find_shops", "description": "x", "parameters": {}}],
        messages=[ToolMessage('{"error": "invalid_input"}', tool_call_id="c0")],
        response=AIMessage(
            content="",
            tool_calls=[{"id": "c1", "name": "find_shops", "args": {}}],
        ),
        model_name="teacher",
        input_tokens=100,
        output_tokens=20,
    )
    end_turn(token)
    events = [json.loads(line) for line in (directory / "trace-1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["kind"] for event in events] == ["intent_model_call", "agent_model_call"]
    intent, agent = events
    assert intent["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": '{"text": "两个人"}'},
    ]
    assert intent["response"]["content"] == '{"people": 2}'
    assert intent["input_tokens"] == 10 and intent["output_tokens"] == 3
    assert agent["tools"][0]["name"] == "find_shops"
    assert agent["messages"] == [
        {"role": "tool", "content": '{"error": "invalid_input"}', "tool_call_id": "c0"}
    ]
    assert agent["response"]["role"] == "assistant"
    assert agent["response"]["tool_calls"] == [{"id": "c1", "name": "find_shops", "args": {}}]
    assert agent["status"] == "completed"


def test_serialize_message_keeps_invalid_tool_calls():
    message = AIMessage(
        content="",
        invalid_tool_calls=[{"id": "c1", "name": "find_shops", "args": "{bad", "error": "bad json", "type": "tool_parse_error"}],
    )
    record = serialize_message(message)
    assert record["role"] == "assistant"
    assert record["invalid_tool_calls"] == [
        {"id": "c1", "name": "find_shops", "args": "{bad", "error": "bad json"}
    ]
    assert serialize_tool_calls({"not": "a list"}) == []


def test_complete_json_captures_raw_content(tmp_path, monkeypatch):
    monkeypatch.setenv(TRAJECTORY_DIR_ENV, str(tmp_path))
    token = begin_turn(trace_id="trace-json", session_id="s-2", user_id=8)

    async def _run():
        return await complete_json(
            _JsonModel(),
            system="只输出 JSON",
            user='{"text": "两个人"}',
            schema=_JsonPayload,
        )

    result = asyncio.run(_run())
    end_turn(token)
    assert result.people == 2
    events = [json.loads(line) for line in (tmp_path / "trace-json.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["kind"] == "intent_model_call"
    assert events[0]["response"]["content"] == '{"people": 2}'
    assert events[0]["input_tokens"] == 12 and events[0]["output_tokens"] == 4


class _SimpleBusinessClient:
    async def search_shops(self, keyword, current=1, **kwargs):
        return {
            "items": [{
                "shop_id": 100,
                "name": "云岫 · 100 号",
                "type_id": 100,
                "avg_price": 45,
                "address": "测试路 1 号",
                "distance_m": None,
                "score": 40,
                "comments": 2,
                "area": "合成街区",
                "source": {"kind": "shop", "id": 100, "reference": "shop:100", "url": "/shop-detail.html?id=100"},
            }],
            "limitations": [],
        }


class _ToolLoopModel:
    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{"id": "c1", "name": "find_shops", "args": {}}])
        return AIMessage(content='{"recommendations": [{"shop_id": 100, "reason": "符合预算"}]}')


def test_single_agent_loop_captures_messages_and_tools(tmp_path, monkeypatch):
    monkeypatch.setenv(TRAJECTORY_DIR_ENV, str(tmp_path))
    token = begin_turn(trace_id="trace-loop", session_id="s-3", user_id=9)

    async def _run():
        client = _SimpleBusinessClient()
        context = AgentContext(client)
        request = DecisionRequest(people=2, preference_text="云岫", budget_per_person_fen=10000)
        return await run_single_agent(client, request, model=_ToolLoopModel(), context=context)

    decision = asyncio.run(_run())
    end_turn(token)
    assert decision["status"] == "completed"
    events = [
        json.loads(line)
        for line in (tmp_path / "trace-loop.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [event["kind"] for event in events] == ["agent_model_call", "agent_model_call"]
    first, second = events
    assert first["step_name"] == "single_agent_model"
    assert [tool["name"] for tool in first["tools"]] == ["find_shops", "get_shop_evidence", "list_shop_vouchers"]
    assert [message["role"] for message in first["messages"]] == ["system", "user"]
    assert first["response"]["tool_calls"][0]["name"] == "find_shops"
    assert [message["role"] for message in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["response"]["content"].startswith('{"recommendations"')
