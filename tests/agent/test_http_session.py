import json

import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app import main
from app.agent import session
from app.agent.intent import IntentError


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

    def close(self):
        self.closed = True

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


def data(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    return body["data"]


def assert_error(response, status):
    assert response.status_code == status, response.text
    assert response.json()["success"] is False
    assert response.json()["errorMsg"]


@pytest.mark.parametrize("headers", [{}, {"Authorization": "invalid"}])
def test_requires_login(client, headers):
    assert_error(client.post(PATH, json={"conditions": {"people": 2}},
                             headers=headers), 401)


@pytest.mark.parametrize("body", [
    {"user_id": 2, "conditions": {"people": 2}},
    {"token": "token-b", "conditions": {"people": 2}},
    {"conditions": {"people": "2"}},
    {"text": "火锅", "conditions": {"people": 2}},
    {"location": [120, 30], "conditions": {"people": 2}},
    {"session_id": "   ", "conditions": {}},
    {"bill_amount_fen": 20.5},
    {},
])
def test_validates_body(client, body):
    assert_error(client.post(PATH, json=body, headers=ALICE), 422)


@pytest.mark.parametrize("orchestration", ["pipeline", "supervisor"])
def test_two_turns_and_user_isolation(client, svc, orchestration):
    first = data(client.post(PATH, headers=ALICE, json={"conditions": {"people": 2}}))
    assert first["turn_index"] == 1
    assert first["decision"]["status"] == "needs_input"
    assert "preference_text" in first["decision"]["missing"]
    session_id = first["session_id"]
    svc.redis.lookups.clear()
    second = data(client.post(PATH, headers=ALICE, json={
        "session_id": session_id, "conditions": {"preference_text": "火锅"},
        "orchestration": orchestration,
    }))
    assert second["turn_index"] == 2
    assert second["conditions"]["people"] == 2
    assert second["orchestration"] == orchestration
    assert second["decision"]["status"] == "completed"
    # 一次入口鉴权，以及分类和名称检索各一次 Token 校验。
    assert svc.redis.lookups == ["login:token:token-a"] * 3

    other = data(client.post(PATH, headers=BOB, json={
        "session_id": session_id, "conditions": {"preference_text": "火锅"},
    }))
    assert other["turn_index"] == 1
    assert other["conditions"]["people"] is None
    assert "people" in other["decision"]["missing"]

    svc.redis.lookups.clear()
    other_next = data(client.post(PATH, headers=BOB, json={
        "session_id": session_id, "conditions": {"people": 4},
    }))
    assert other_next["turn_index"] == 2
    assert other_next["conditions"]["preference_text"] == "火锅"
    assert other_next["decision"]["status"] == "completed"
    assert svc.redis.lookups == ["login:token:token-b"] * 3

    resumed = data(client.post(PATH, headers=ALICE, json={
        "session_id": session_id, "bill_amount_fen": 0,
    }))
    assert resumed["turn_index"] == 3
    assert resumed["conditions"]["people"] == 2


def test_text_model_injection(client, monkeypatch):
    model = FakeListChatModel(responses=['{"preference_text":"火锅"}'])
    monkeypatch.setattr(main.app.state, "agent_model", model)
    result = data(client.post(PATH, headers=ALICE, json={"text": "火锅"}))
    assert result["conditions"]["preference_text"] == "火锅"
    assert "people" in result["decision"]["missing"]


@pytest.mark.parametrize("failure, status", [
    (None, 503),
    (IntentError("for test"), 502),
    (TimeoutError(), 504),
])
def test_entry_failure_does_not_commit_a_turn(client, monkeypatch, failure, status):
    first = data(client.post(PATH, headers=ALICE, json={"conditions": {"people": 2}}))
    if failure is not None:
        async def fail_extraction(*args, **kwargs):
            raise failure

        monkeypatch.setattr(main.app.state, "agent_model", object())
        monkeypatch.setattr(session, "extract_request", fail_extraction)
    request = {"session_id": first["session_id"]}
    assert_error(client.post(PATH, headers=ALICE, json=request | {"text": "火锅"}), status)
    second = data(client.post(PATH, headers=ALICE, json=request | {"bill_amount_fen": 0}))
    assert second["turn_index"] == 2
    assert second["conditions"] == first["conditions"]


@pytest.mark.parametrize("upstream_status", [401, 403])
def test_tool_auth_failure_is_a_failed_turn(client, monkeypatch, upstream_status):
    send = httpx2.ASGITransport.handle_async_request

    async def reject_categories(self, request):
        if request.url.path == "/api/shop-type/list":
            assert request.headers["authorization"] == "Bearer token-a"
            return httpx2.Response(upstream_status)
        return await send(self, request)

    monkeypatch.setattr(httpx2.ASGITransport, "handle_async_request", reject_categories)
    first = data(client.post(PATH, headers=ALICE, json={
        "conditions": {"people": 2, "preference_text": "火锅"},
    }))
    assert first["decision"]["status"] == "failed"
    assert first["decision"]["errors"][0]["code"] == "auth_error"
    assert first["decision"]["suggestions"] == []
    second = data(client.post(PATH, headers=ALICE, json={
        "session_id": first["session_id"], "bill_amount_fen": 0,
    }))
    assert second["turn_index"] == 2


def test_session_turn_limit_and_reset(client, monkeypatch):
    monkeypatch.setattr(main.app.state.agent_sessions, "max_turns", 1)
    first = data(client.post(PATH, headers=ALICE, json={"conditions": {"people": 2}}))
    request = {"session_id": first["session_id"], "conditions": {"people": 4}}
    assert_error(client.post(PATH, headers=ALICE, json=request), 409)
    reset = data(client.post(PATH, headers=ALICE, json=request | {"reset": True}))
    assert reset["turn_index"] == 1
    assert reset["conditions"]["people"] == 4


def test_lifespan_closes_clients_and_resets_sessions(svc, monkeypatch):
    model_clients = []

    def model_factory(**kwargs):
        model_clients.extend(kwargs.values())
        return None

    monkeypatch.setattr(main, "build_chat_model", model_factory)
    body = {"session_id": "lifecycle", "conditions": {"people": 2}}
    with TestClient(main.app) as client:
        assert svc.started and not svc.closed
        http = main.app.state.agent_http
        assert not http.is_closed
        assert len(model_clients) == 2
        assert all(not item.is_closed for item in model_clients)
        assert data(client.post(PATH, headers=ALICE, json=body))["turn_index"] == 1
        assert data(client.post(PATH, headers=ALICE, json=body))["turn_index"] == 2
    assert svc.closed and http.is_closed
    assert all(item.is_closed for item in model_clients)

    with TestClient(main.app) as client:
        assert main.app.state.agent_http is not http
        assert data(client.post(PATH, headers=ALICE, json=body))["turn_index"] == 1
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
        result = data(client.post(PATH, headers=ALICE, json={"conditions": {"people": 2}}))
        assert result["decision"]["status"] == "needs_input"
