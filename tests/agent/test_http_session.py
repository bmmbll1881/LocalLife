import json

import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from app import main
from app.agent import session
from app.agent.intent import IntentError
from app.agent.run_context import AgentContext, RunLimitExceeded
from app.agent.trace_store import InMemoryTraceStore
from fake_model import ScriptedDecisionModel


PATH = "/api/agent/turn"
ALICE = {"Authorization": "Bearer token-a"}
BOB = {"Authorization": "token-b"}


class FakeRedis:
    def __init__(self):
        self.users = {"login:token:token-a": "1", "login:token:token-b": "2"}
        self.lookups = []

    def hgetall(self, key):
        self.lookups.append(key)
        return {"id": self.users[key]} if key in self.users else {}

    def expire(self, key, seconds):
        pass

    def get(self, key):
        assert key == "shopTypeList"
        return json.dumps([{"id": 1, "name": "火锅"}])


class FakeService:
    def __init__(self):
        self.started = False
        self.closed = False
        self.redis = FakeRedis()
        self.db = self

    def start(self):
        self.started = True
        self.agent_sessions = session.InMemorySessionStore()
        self.agent_traces = InMemoryTraceStore()

    def close(self):
        self.closed = True

    def auth_epoch(self):
        return 0

    def rows(self, sql, params):
        assert "tb_shop" in sql
        assert params["name"] == "%火锅%"
        return []


@pytest.fixture
def svc(monkeypatch):
    service = FakeService()
    monkeypatch.setattr(main, "Service", lambda: service)
    monkeypatch.delenv("LOCALLIFE_AGENT_MODEL", raising=False)
    monkeypatch.delenv("LOCALLIFE_AGENT_API_KEY", raising=False)
    return service


@pytest.fixture
def client(svc):
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def model_client(client, monkeypatch):
    monkeypatch.setattr(main.app.state, "agent_model", ScriptedDecisionModel())
    return client


def set_agent_model(value):
    main.app.state.agent_model = value


def data(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    return body["data"]


def assert_error(response, status):
    assert response.status_code == status, response.text
    assert response.json()["success"] is False
    assert response.json()["errorMsg"]


def test_http_default_uses_model_tools_and_replays(client, monkeypatch):
    class ToolModel:
        calls = 0

        def bind_tools(self, tools, **kwargs):
            assert "find_shops" in {tool["name"] for tool in tools}
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            if isinstance(messages[-1], ToolMessage):
                assert json.loads(messages[-1].content) == {"shops": []}
                return AIMessage(content="")
            return AIMessage(content="", tool_calls=[{"name": "find_shops", "args": {}, "id": "search"}])

    model = ToolModel()
    monkeypatch.setattr(main.app.state, "agent_model", model)
    headers = ALICE | {"Idempotency-Key": "default-agent"}
    body = {"orchestration": "single_agent", "conditions": {"people": 2, "preference_text": "火锅"}}
    first = client.post(PATH, headers=headers, json=body)
    result = data(first)
    assert result["orchestration"] == "single_agent"
    assert result["decision"]["status"] == "completed"
    assert result["decision"]["tool_calls"] == 1
    assert first.headers["X-LocalLife-Model-Calls"] == "1"
    assert data(client.post(PATH, headers=headers, json=body)) == result
    assert model.calls == 1


def test_http_default_without_model_returns_503(client):
    response = client.post(
        PATH, headers=ALICE,
        json={"orchestration": "single_agent", "conditions": {"people": 2, "preference_text": "火锅"}},
    )
    assert_error(response, 503)
    assert response.headers["X-LocalLife-Agent-Error"] == "model_unavailable"


@pytest.mark.parametrize("headers", [{}, {"Authorization": "invalid"}])
def test_requires_login(client, headers):
    assert_error(client.post(PATH, json={"orchestration": "single_agent", "conditions": {"people": 2}},
                             headers=headers), 401)


@pytest.mark.parametrize("body", [
    {"user_id": 2, "orchestration": "single_agent", "conditions": {"people": 2}},
    {"token": "token-b", "orchestration": "single_agent", "conditions": {"people": 2}},
    {"orchestration": "single_agent", "conditions": {"people": "2"}},
    {"orchestration": "single_agent", "text": "火锅", "conditions": {"people": 2}},
    {"orchestration": "single_agent", "location": [120, 30], "conditions": {"people": 2}},
    {"orchestration": "single_agent", "session_id": "   ", "conditions": {}},
    {"orchestration": "single_agent", "bill_amount_fen": 20.5},
    {"conditions": {"people": 2}},
    {"orchestration": "agent", "conditions": {"people": 2}},
    {"orchestration": "pipeline", "conditions": {"people": 2}},
    {"orchestration": "supervisor", "conditions": {"people": 2}},
    {"orchestration": "model_planner", "conditions": {"people": 2}},
    {},
])
def test_validates_body(client, body):
    assert_error(client.post(PATH, json=body, headers=ALICE), 422)


def test_two_turns_and_user_isolation(model_client, svc):
    first = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "conditions": {"people": 2}}))
    assert first["turn_index"] == 1
    assert first["decision"]["status"] == "needs_input"
    assert "preference_text" in first["decision"]["missing"]
    session_id = first["session_id"]
    svc.redis.lookups.clear()
    second = data(model_client.post(PATH, headers=ALICE, json={
        "session_id": session_id, "conditions": {"preference_text": "火锅"},
        "orchestration": "single_agent",
    }))
    assert second["turn_index"] == 2
    assert second["conditions"]["people"] == 2
    assert second["orchestration"] == "single_agent"
    assert second["decision"]["status"] == "completed"
    # 一次入口鉴权，以及名称检索一次 Token 校验。
    assert svc.redis.lookups == ["login:token:token-a"] * 2

    other = data(model_client.post(PATH, headers=BOB, json={"orchestration": "single_agent"} | {
        "session_id": session_id, "conditions": {"preference_text": "火锅"},
    }))
    assert other["turn_index"] == 1
    assert other["conditions"]["people"] is None
    assert "people" in other["decision"]["missing"]

    svc.redis.lookups.clear()
    other_next = data(model_client.post(PATH, headers=BOB, json={"orchestration": "single_agent"} | {
        "session_id": session_id, "conditions": {"people": 4},
    }))
    assert other_next["turn_index"] == 2
    assert other_next["conditions"]["preference_text"] == "火锅"
    assert other_next["decision"]["status"] == "completed"
    assert svc.redis.lookups == ["login:token:token-b"] * 2

    resumed = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "session_id": session_id, "bill_amount_fen": 0,
    }))
    assert resumed["turn_index"] == 3
    assert resumed["conditions"]["people"] == 2


def test_text_model_injection(client, monkeypatch):
    model = ScriptedDecisionModel(intent_payload='{"preference_text":"火锅"}')
    monkeypatch.setattr(main.app.state, "agent_model", model)
    result = data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "text": "火锅"}))
    assert result["conditions"]["preference_text"] == "火锅"
    assert "people" in result["decision"]["missing"]


def test_missing_text_keyword_asks_and_structured_update_replaces_it(client, monkeypatch):
    model = ScriptedDecisionModel(intent_payload='{"preference_text":"随便看看","search_keyword":null}')
    monkeypatch.setattr(main.app.state, "agent_model", model)
    first = data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "conditions": {"people": 2}}))
    second = data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "session_id": first["session_id"], "text": "随便看看",
    }))
    assert second["conditions"]["search_keyword"] == ""
    assert second["decision"]["missing"] == ["preference_text"]
    assert second["decision"]["tool_calls"] == 0
    third = data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "session_id": first["session_id"], "conditions": {"preference_text": "火锅"},
    }))
    assert "search_keyword" not in third["conditions"]
    assert third["decision"]["status"] == "completed"


@pytest.mark.parametrize("failure, status", [
    (None, 503),
    (IntentError("for test"), 502),
    (TimeoutError(), 504),
])
def test_entry_failure_does_not_commit_a_turn(model_client, monkeypatch, caplog, failure, status):
    first = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "conditions": {"people": 2}}))
    if failure is None:
        set_agent_model(None)
    else:
        async def fail_extraction(*args, **kwargs):
            raise failure

        monkeypatch.setattr(session, "extract_request", fail_extraction)
    request = {"session_id": first["session_id"]}
    with caplog.at_level("INFO", logger="locallife.agent.turn"):
        response = model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | request | {"text": "火锅"})
    assert_error(response, status)
    entry = json.loads(next(record.getMessage() for record in caplog.records
                            if record.name == "locallife.agent.turn"))
    assert entry["trace_id"] == response.headers["X-Trace-Id"]
    assert entry["status"] == "failed"
    assert entry["error_codes"] == [{503: "model_unavailable", 502: "intent_error", 504: "timeout"}[status]]
    assert "火锅" not in caplog.text + response.text
    set_agent_model(ScriptedDecisionModel())
    second = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | request | {"bill_amount_fen": 0}))
    assert second["turn_index"] == 2
    assert second["conditions"] == first["conditions"]


def test_graph_timeout_returns_504_without_committing(model_client, monkeypatch):
    first = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "conditions": {"people": 2}}))
    original_call = AgentContext.call_tool

    async def expire_budget(*args, **kwargs):
        raise RunLimitExceeded("timeout", "决策运行时间已达上限。")

    monkeypatch.setattr(AgentContext, "call_tool", expire_budget)
    headers = ALICE | {"Idempotency-Key": "budget-test"}
    response = model_client.post(PATH, headers=headers, json={
        "session_id": first["session_id"], "conditions": {"preference_text": "火锅"},
        "orchestration": "single_agent",
    })
    assert_error(response, 504)
    assert response.headers["X-LocalLife-Agent-Error"] == "timeout"

    monkeypatch.setattr(AgentContext, "call_tool", original_call)
    second = data(model_client.post(PATH, headers=headers, json={"orchestration": "single_agent"} | {
        "session_id": first["session_id"], "bill_amount_fen": 0,
    }))
    assert second["turn_index"] == 2
    assert second["conditions"] == first["conditions"]


@pytest.mark.parametrize("upstream_status", [401, 403])
def test_tool_auth_failure_is_a_failed_turn(model_client, monkeypatch, upstream_status):
    send = httpx2.ASGITransport.handle_async_request

    async def reject_search(self, request):
        if request.url.path == "/api/shop/of/name":
            assert request.headers["authorization"] == "Bearer token-a"
            return httpx2.Response(upstream_status)
        return await send(self, request)

    monkeypatch.setattr(httpx2.ASGITransport, "handle_async_request", reject_search)
    response = model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "conditions": {"people": 2, "preference_text": "火锅"},
    })
    assert response.headers["X-LocalLife-Agent-Error"] == "auth_error"
    first = data(response)
    assert first["decision"]["status"] == "failed"
    assert first["decision"]["errors"][0]["code"] == "auth_error"
    assert first["decision"]["suggestions"] == []
    second = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "session_id": first["session_id"], "bill_amount_fen": 0,
    }))
    assert second["turn_index"] == 2


def test_session_turn_limit_and_reset(model_client, monkeypatch):
    monkeypatch.setattr(main.app.state.agent_sessions, "max_turns", 1)
    first = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "conditions": {"people": 2}}))
    request = {"session_id": first["session_id"], "conditions": {"people": 4}}
    response = model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | request)
    assert_error(response, 409)
    assert response.headers["X-LocalLife-Agent-Error"] == "max_turns_exceeded"
    reset = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | request | {"reset": True}))
    assert reset["turn_index"] == 1
    assert reset["conditions"]["people"] == 4


def test_lifespan_closes_clients_and_resets_sessions(svc, monkeypatch):
    model_clients = []

    def model_factory(**kwargs):
        model_clients.extend(kwargs.values())
        return ScriptedDecisionModel()

    monkeypatch.setattr(main, "build_chat_model", model_factory)
    body = {"session_id": "lifecycle", "conditions": {"people": 2}}
    with TestClient(main.app) as client:
        assert svc.started and not svc.closed
        http = main.app.state.agent_http
        assert not http.is_closed
        assert len(model_clients) == 2
        assert all(not item.is_closed for item in model_clients)
        assert data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | body))["turn_index"] == 1
        assert data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | body))["turn_index"] == 2
    assert svc.closed and http.is_closed
    assert all(item.is_closed for item in model_clients)

    with TestClient(main.app) as client:
        assert main.app.state.agent_http is not http
        assert data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | body))["turn_index"] == 1
    assert all(item.is_closed for item in model_clients)


def test_lifespan_cleans_up_on_startup_failure(svc, monkeypatch):
    model_clients = []

    def fail_startup(**kwargs):
        model_clients.extend(kwargs.values())
        raise ValueError("test startup failure")

    monkeypatch.setattr(main, "build_chat_model", fail_startup)
    with pytest.raises(ValueError, match="test startup failure"):
        with TestClient(main.app):
            pytest.fail("lifespan should fail before yielding")
    assert svc.closed and main.app.state.agent_http.is_closed
    assert len(model_clients) == 2
    assert all(item.is_closed for item in model_clients)


def test_configured_model_initializes_without_a_network_call(svc, monkeypatch):
    monkeypatch.setenv("LOCALLIFE_AGENT_MODEL", "test-model")
    monkeypatch.setenv("LOCALLIFE_AGENT_API_KEY", "unused-test-key")
    monkeypatch.setenv("LOCALLIFE_AGENT_BASE_URL", "https://example.invalid/v1")
    with TestClient(main.app) as client:
        assert main.app.state.agent_model.model_name == "test-model"
        result = data(client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "conditions": {"people": 2}}))
        assert result["decision"]["status"] == "needs_input"


def test_http_trace_header_tools_and_isolation(model_client, caplog):
    caller_id = "caller-trace-value"
    headers = ALICE | {"X-Trace-Id": caller_id}
    with caplog.at_level("INFO", logger="locallife.agent.turn"):
        first = model_client.post(PATH, headers=headers, json={"orchestration": "single_agent", "conditions": {"people": 2}})
        second = model_client.post(PATH, headers=headers, json={
            "session_id": data(first)["session_id"],
            "conditions": {"preference_text": "火锅"}, "orchestration": "single_agent",
        })
        third = model_client.post(PATH, headers=BOB, json={"orchestration": "single_agent"} | {
            "session_id": data(first)["session_id"], "conditions": {"people": 5},
        })
    assert data(second)["turn_index"] == 2
    assert data(third)["turn_index"] == 1
    assert data(third)["conditions"]["preference_text"] is None
    records = [record.getMessage() for record in caplog.records if record.name == "locallife.agent.turn"]
    entries = [json.loads(message) for message in records]
    trace_ids = [item.headers["X-Trace-Id"] for item in (first, second, third)]
    assert len(set(trace_ids)) == 3
    assert [item["trace_id"] for item in entries] == trace_ids
    assert all(len(value) == 32 and int(value, 16) for value in trace_ids)
    assert entries[0]["status"] == "needs_input"
    assert entries[0]["tools"] == []
    assert entries[1]["orchestration"] == "single_agent"
    assert "search_shops" in {tool["tool"] for tool in entries[1]["tools"]}
    for private in ("token-a", "token-b", caller_id, "火锅", data(first)["session_id"]):
        assert all(private not in message for message in records)


def test_accepted_turn_error_has_safe_trace(model_client, monkeypatch, caplog):
    from app import agent_api

    raw_error = "fake-secret-from-upstream"

    async def fail_turn(*args, **kwargs):
        raise RuntimeError(raw_error)

    monkeypatch.setattr(agent_api, "run_turn", fail_turn)
    with caplog.at_level("INFO", logger="locallife.agent.turn"):
        response = model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent", "conditions": {"people": 2}})
    assert_error(response, 500)
    entry = json.loads(next(r.getMessage() for r in caplog.records if r.name == "locallife.agent.turn"))
    assert entry["trace_id"] == response.headers["X-Trace-Id"]
    assert entry["error_codes"] == ["internal_error"]
    assert raw_error not in caplog.text + response.text


def test_internal_business_exception_keeps_query_out_of_logs(model_client, svc, monkeypatch, caplog):
    secret = "火锅"

    def fail_query(self, sql, params):
        raise RuntimeError(params["name"])

    monkeypatch.setattr(type(svc), "rows", fail_query)
    with caplog.at_level("INFO"):
        response = model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
            "conditions": {"people": 2, "preference_text": secret},
        })
    data(response)
    records = [record for record in caplog.records if record.name == "locallife.agent.turn"]
    entry = json.loads(records[0].getMessage())
    assert response.headers["X-Trace-Id"] == entry["trace_id"]
    assert any(event["tool"] == "search_shops" and event["error_code"] == "http_status"
               for event in entry["tools"])
    assert "Agent 内部业务请求失败" in caplog.text
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text


def test_http_clear_fields_and_validation(model_client):
    first = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "conditions": {"people": 2, "preference_text": "火锅", "budget_per_person_fen": 10000},
        "bill_amount_fen": 12000, "conditions_confirmed": True,
    }))
    assert first["conditions_confirmed"] is True
    cleared = data(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "session_id": first["session_id"],
        "clear_fields": ["budget_per_person_fen", "bill_amount_fen"],
    }))
    assert cleared["conditions"]["budget_per_person_fen"] is None
    assert cleared["bill_amount_fen"] is None
    assert cleared["conditions_confirmed"] is False

    assert_error(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "session_id": first["session_id"],
        "clear_fields": ["radius_m", "radius_m"],
    }), 422)
    assert_error(model_client.post(PATH, headers=ALICE, json={"orchestration": "single_agent"} | {
        "session_id": first["session_id"],
        "conditions": {"budget_per_person_fen": 5000},
        "clear_fields": ["budget_per_person_fen"],
    }), 422)


def test_http_derived_session_id_retry_replays(model_client, svc):
    body = {"conditions": {"people": 2, "preference_text": "火锅"}}
    headers = ALICE | {"Idempotency-Key": "derived-http"}
    first = data(model_client.post(PATH, headers=headers, json={"orchestration": "single_agent"} | body))
    svc.redis.lookups.clear()
    replayed = data(model_client.post(PATH, headers=headers, json={"orchestration": "single_agent"} | body | {"session_id": first["session_id"]}))
    assert replayed == first
    assert svc.redis.lookups == ["login:token:token-a"]


def test_http_expired_replay_returns_409_with_error_header(model_client, svc, monkeypatch, caplog):
    monkeypatch.setattr(svc.agent_sessions, "max_replays", 1)
    first_body = {"session_id": "s-cap", "conditions": {"people": 2}}
    second_body = {"session_id": "s-cap", "conditions": {"people": 3}}
    data(model_client.post(PATH, headers=ALICE | {"Idempotency-Key": "k1"}, json={"orchestration": "single_agent"} | first_body))
    data(model_client.post(PATH, headers=ALICE | {"Idempotency-Key": "k2"}, json={"orchestration": "single_agent"} | second_body))
    with caplog.at_level("INFO", logger="locallife.agent.turn"):
        response = model_client.post(PATH, headers=ALICE | {"Idempotency-Key": "k1"}, json={"orchestration": "single_agent"} | first_body)
    assert_error(response, 409)
    assert response.headers["X-LocalLife-Agent-Error"] == "idempotency_expired"
    entry = json.loads(next(r.getMessage() for r in caplog.records if r.name == "locallife.agent.turn"))
    assert entry["error_codes"] == ["idempotency_expired"]
