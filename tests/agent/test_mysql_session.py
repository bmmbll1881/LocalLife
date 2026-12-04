"""Real MySQL tests for transaction rollback, replay and retention."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import sys
from threading import Event

import pytest
from sqlalchemy.exc import TimeoutError as PoolTimeout

from app.agent import session
from app.agent.session import SessionConflict
from app.migrations import AGENT_VERSION, TRACE_VERSION, require_schema, upgrade
from scripts import init_database
from tests.agent.fake_model import ScriptedDecisionModel


def test_failed_result_insert_rolls_back_state_and_retry_key(ctx, monkeypatch):
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()
    sid = "rollback"
    initial = {"session_id": sid, "conditions": {"people": 2}}
    assert ctx.data("POST", "/agent/turn", actor, json={} | initial)["turn_index"] == 1

    db = ctx.app.state.agent_sessions.db
    original = db.execute

    def fail_insert(sql, *args, **kwargs):
        if sql.startswith("INSERT INTO tb_agent_turn"):
            raise RuntimeError("test transaction failure")
        return original(sql, *args, **kwargs)

    second = {"session_id": sid, "conditions": {"people": 3}}
    key = {"Idempotency-Key": "rollback-turn"}
    with monkeypatch.context() as isolated:
        isolated.setattr(db, "execute", fail_insert)
        assert ctx.request("POST", "/agent/turn", actor, json={} | second, headers=key).status_code == 500

    before = ctx.db.one("SELECT revision, state_json FROM tb_agent_session WHERE user_id=:user",
                        {"user": actor.id})
    assert before["revision"] == 1
    assert '"people":2' in before["state_json"]
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 1
    accepted = ctx.data("POST", "/agent/turn", actor, json={} | second, headers=key)
    assert accepted["turn_index"] == 2
    assert ctx.data("POST", "/agent/turn", actor, json={} | second, headers=key) == accepted


def test_reset_and_expiry_preserve_idempotency_until_ttl(ctx, monkeypatch):
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()
    store = ctx.app.state.agent_sessions
    monkeypatch.setattr(store, "max_turns", 1)
    initial = {"conditions": {"people": 2}}
    initial_key = {"Idempotency-Key": "start"}
    first = ctx.data("POST", "/agent/turn", actor, json={} | initial, headers=initial_key)
    sid = first["session_id"]
    follow_up = {"session_id": sid, "conditions": {"people": 3}}
    assert ctx.request("POST", "/agent/turn", actor, json={} | follow_up).status_code == 409
    assert ctx.data("POST", "/agent/turn", actor, json={} | initial, headers=initial_key) == first

    reset = ctx.data("POST", "/agent/turn", actor, json={**follow_up, "reset": True})
    assert reset["turn_index"] == 1
    assert reset["conditions"]["people"] == 3
    assert ctx.data("POST", "/agent/turn", actor, json={} | initial, headers=initial_key) == first
    assert ctx.request("POST", "/agent/turn", actor, json={} | follow_up).status_code == 409

    ctx.db.execute("UPDATE tb_agent_session SET expires_at=UTC_TIMESTAMP(6) WHERE user_id=:user",
                   {"user": actor.id})
    store.prune_expired()
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 0
    assert ctx.data("POST", "/agent/turn", actor, json={} | follow_up)["turn_index"] == 1


def test_historical_legacy_orchestration_session_is_readable(ctx):
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()
    accepted = ctx.data("POST", "/agent/turn", actor,
                        json={"session_id": "legacy-read", "conditions": {"people": 2}},
                        headers={"Idempotency-Key": "legacy-read"})
    row = ctx.db.one("SELECT state_json FROM tb_agent_session WHERE user_id=:user", {"user": actor.id})
    legacy_state = row["state_json"].replace('"orchestration":"single_agent"', '"orchestration":"pipeline"')
    legacy_result = (
        ctx.db.one("SELECT result_json FROM tb_agent_turn WHERE user_id=:user", {"user": actor.id})["result_json"]
        .replace('"orchestration":"single_agent"', '"orchestration":"pipeline"')
    )
    ctx.db.execute("UPDATE tb_agent_session SET state_json=:state WHERE user_id=:user",
                   {"state": legacy_state, "user": actor.id})
    ctx.db.execute("UPDATE tb_agent_turn SET result_json=:result WHERE user_id=:user",
                   {"result": legacy_result, "user": actor.id})

    sessions = ctx.data("GET", "/agent/sessions", actor)["items"]
    assert [item["session_id"] for item in sessions] == ["legacy-read"]
    detail = ctx.data("GET", "/agent/sessions/detail", actor, params={"session_id": "legacy-read"})
    assert detail["result"] == accepted | {"orchestration": "pipeline"}


def test_session_detail_restores_current_transcript_after_reset(ctx):
    actor = ctx.register()
    other = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel(intent_payload={})
    ctx.app.state.agent_sessions.max_replays = 1
    session_id = "history-after-reset"
    for key, words, reset in (
        ("before", "旧会话原话", False),
        ("after", "新会话第一条", True),
        ("follow", "新会话第二条", False),
    ):
        latest = ctx.data("POST", "/agent/turn", actor, json={
            "session_id": session_id, "text": words, "reset": reset,
        }, headers={"Idempotency-Key": key})
    params = {"session_id": session_id}
    detail = ctx.data("GET", "/agent/sessions/detail", actor, params=params)
    assert detail["result"] == latest
    assert detail["history"] == [
        {"turn_index": 1, "user_text": "新会话第一条", "result": None},
        {"turn_index": 2, "user_text": "新会话第二条", "result": latest},
    ]
    assert ctx.request("GET", "/agent/sessions/detail", other, params=params).status_code == 404


def test_upgrade_from_previous_schema_is_repeatable(ctx):
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()
    ctx.db.execute("DROP TABLE tb_agent_turn")
    ctx.db.execute("DROP TABLE tb_agent_session")
    ctx.db.execute("DROP TABLE tb_agent_storage")
    ctx.db.execute("DELETE FROM tb_schema_version WHERE version=:version", {"version": AGENT_VERSION})
    with pytest.raises(RuntimeError, match="迁移尚未完成"):
        require_schema(ctx.db)

    upgrade(ctx.db, ctx.r)
    require_schema(ctx.db)
    accepted = ctx.data("POST", "/agent/turn", actor,
                        json={"conditions": {"people": 2}}, headers={"Idempotency-Key": "before-upgrade"})
    # The copy workflow's CREATE TABLE LIKE does not copy this constraint.
    ctx.db.execute("ALTER TABLE tb_agent_turn DROP FOREIGN KEY fk_agent_turn_session")
    upgrade(ctx.db, ctx.r)
    assert ctx.data("POST", "/agent/turn", actor,
                    json={"conditions": {"people": 2}}, headers={"Idempotency-Key": "before-upgrade"}) == accepted
    assert ctx.data("GET", "/user/me", actor)["id"] == actor.id
    ctx.db.execute("DELETE FROM tb_agent_session WHERE user_id=:user", {"user": actor.id})
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 0


def test_seed_reset_fences_a_turn_started_by_old_account(ctx, monkeypatch):
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()
    entered = Event()
    resume = Event()
    original = session.run_tool_agent

    async def pause_before_decision(*args, **kwargs):
        entered.set()
        assert await asyncio.to_thread(resume.wait, 20)
        return await original(*args, **kwargs)

    monkeypatch.setattr(session, "run_tool_agent", pause_before_decision)
    monkeypatch.setattr(sys, "argv", ["init_database.py", "--seed", "--reset"])
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(
            ctx.request, "POST", "/agent/turn", actor,
            json={"session_id": "before-reset", "conditions": {"people": 2}},
            headers={"Idempotency-Key": "before-reset"},
        )
        try:
            assert entered.wait(10)
            init_database.main()
        finally:
            resume.set()
        response = pending.result(timeout=10)

    assert response.status_code == 409
    assert "示例库已重建" in response.json()["errorMsg"]
    assert ctx.db.one("SELECT epoch, resetting FROM tb_agent_storage WHERE id=1") == {
        "epoch": 1, "resetting": 0,
    }
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_session")["n"] == 0
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 0


def test_same_session_conflict_even_with_a_full_lock_pool(ctx):
    store = ctx.app.state.agent_sessions
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()

    async def exercise():
        async with store.acquire(actor.id, "active"):
            with ExitStack() as connections:
                while True:
                    try:
                        connections.enter_context(store.db.engine.connect())
                    except PoolTimeout:
                        break
                with pytest.raises(SessionConflict) as raised:
                    async with store.acquire(actor.id, "active"):
                        pytest.fail("The active session was acquired twice")
                assert raised.value.code == "session_in_flight"
                body = {"session_id": "active", "conditions": {"people": 2}}
                assert ctx.request("POST", "/agent/turn", actor, json={} | body).status_code == 409
                assert ctx.request("POST", "/agent/turn", actor,
                                   json={**body, "session_id": "another"}).status_code == 503

    asyncio.run(exercise())


@pytest.mark.parametrize("legacy", [False, True])
def test_seed_reset_invalidates_logins_when_an_account_id_is_reused(ctx, monkeypatch, legacy):
    ctx.app.state.agent_model = ScriptedDecisionModel()
    ctx.db.execute("ALTER TABLE tb_user AUTO_INCREMENT=10")
    old = ctx.register()
    assert old.id == 10
    body = {"session_id": "reused-account", "conditions": {"people": 2}}
    if legacy:
        ctx.r.hdel("login:token:" + old.token, "auth_epoch")
    assert ctx.data("POST", "/agent/turn", old, json={} | body)["turn_index"] == 1
    if legacy:
        ctx.db.execute("DROP TABLE tb_agent_turn")
        ctx.db.execute("DROP TABLE tb_agent_session")
        ctx.db.execute("DROP TABLE tb_agent_storage")
        ctx.db.execute("DELETE FROM tb_schema_version WHERE version=:version", {"version": AGENT_VERSION})

    monkeypatch.setattr(sys, "argv", ["init_database.py", "--seed", "--reset"])
    init_database.main()
    seed = ctx.db.one("SELECT phone FROM tb_user WHERE id=:id", {"id": old.id})
    assert seed and seed["phone"] != old.phone
    assert ctx.request("GET", "/user/me", old).status_code == 401
    assert ctx.request("POST", "/agent/turn", old, json={} | body).status_code == 401
    assert ctx.db.one("SELECT epoch FROM tb_agent_storage WHERE id=1")["epoch"] == 1
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 0
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_trace")["n"] == 0
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_trace_step")["n"] == 0

    new = ctx.register(phone=seed["phone"])
    assert new.id == old.id
    assert ctx.data("POST", "/agent/turn", new, json={} | body)["turn_index"] == 1


def test_mysql_replay_cap_evicts_to_tombstone_without_hiding_current_turn(ctx, monkeypatch):
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()
    store = ctx.app.state.agent_sessions
    monkeypatch.setattr(store, "max_replays", 2)
    sid = "replay-cap"
    b1 = {"session_id": sid, "conditions": {"people": 2}}
    b2 = {"session_id": sid, "conditions": {"people": 3}}
    b3 = {"session_id": sid, "conditions": {"people": 4}}
    t1 = ctx.data("POST", "/agent/turn", actor, json={} | b1, headers={"Idempotency-Key": "k1"})
    t2 = ctx.data("POST", "/agent/turn", actor, json={} | b2, headers={"Idempotency-Key": "k2"})
    t3 = ctx.data("POST", "/agent/turn", actor, json={} | b3, headers={"Idempotency-Key": "k3"})
    assert (t1["turn_index"], t2["turn_index"], t3["turn_index"]) == (1, 2, 3)

    rows = ctx.db.rows(
        "SELECT revision, result_json FROM tb_agent_turn WHERE user_id=:user ORDER BY revision",
        {"user": actor.id},
    )
    assert rows[0]["result_json"] == ""
    assert rows[1]["result_json"] and rows[2]["result_json"]

    expired = ctx.request("POST", "/agent/turn", actor, json={} | b1, headers={"Idempotency-Key": "k1"})
    assert expired.status_code == 409
    assert expired.headers["X-LocalLife-Agent-Error"] == "idempotency_expired"

    conflict = ctx.request("POST", "/agent/turn", actor, json={} | b2, headers={"Idempotency-Key": "k1"})
    assert conflict.status_code == 409
    assert conflict.headers["X-LocalLife-Agent-Error"] == "idempotency_conflict"

    assert ctx.data("POST", "/agent/turn", actor, json={} | b2, headers={"Idempotency-Key": "k2"}) == t2
    assert ctx.data("POST", "/agent/turn", actor, json={} | b3, headers={"Idempotency-Key": "k3"}) == t3
    detail = ctx.data("GET", "/agent/sessions/detail", actor, params={"session_id": sid})
    assert detail["result"] == t3


def test_derived_session_id_retry_replays_in_mysql(ctx):
    actor = ctx.register()
    ctx.app.state.agent_model = ScriptedDecisionModel()
    body = {"conditions": {"people": 2, "preference_text": "美食"}}
    headers = {"Idempotency-Key": "derived-mysql"}
    first = ctx.data("POST", "/agent/turn", actor, json={} | body, headers=headers)
    replayed = ctx.data("POST", "/agent/turn", actor, json={} | body | {"session_id": first["session_id"]}, headers=headers)
    assert replayed == first
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 1
    conflict = ctx.request(
        "POST", "/agent/turn", actor,
        json={"session_id": first["session_id"], "conditions": {"people": 5}},
        headers=headers,
    )
    assert conflict.status_code == 409
    assert conflict.headers["X-LocalLife-Agent-Error"] == "idempotency_conflict"


def test_mysql_trace_persistence_replay_and_isolation(ctx):
    actor_a = ctx.register()
    actor_b = ctx.register()
    ctx.shop(actor_a, name="美食小馆")
    ctx.app.state.agent_model = ScriptedDecisionModel()
    ctx.app.state.agent_orchestration = "multi_agent"

    headers = {"Idempotency-Key": "mysql-trace-replay"}
    payload = {"conditions": {"people": 2, "preference_text": "美食"}}
    first = ctx.data("POST", "/agent/turn", actor_a, json=payload, headers=headers)
    trace_id = first["trace_id"]
    assert trace_id

    replay_resp = ctx.request("POST", "/agent/turn", actor_a, json=payload, headers=headers)
    assert replay_resp.status_code == 200
    assert replay_resp.headers["X-Trace-Id"] == trace_id
    assert replay_resp.headers["X-LocalLife-Model-Calls"] == "0"
    assert replay_resp.json()["data"] == first

    trace_view = ctx.data("GET", f"/agent/traces/{trace_id}", actor_a)
    assert trace_view["orchestration"] == "multi_agent"
    assert trace_view["status"] == "completed"
    assert any(step["kind"] == "delegate" for step in trace_view["steps"])
    assert any(step["kind"] == "replay" for step in trace_view["steps"])
    assert any(step["kind"] == "finalize" and step["status"] == "completed" for step in trace_view["steps"])

    # 跨账号禁止读取 trace
    other = ctx.request("GET", f"/agent/traces/{trace_id}", actor_b)
    assert other.status_code == 404
    assert other.json()["traceId"] == other.headers["X-Trace-Id"]

    # TRACE_VERSION 已登记，且重跑 upgrade 保持幂等
    assert ctx.db.one(
        "SELECT COUNT(*) AS n FROM tb_schema_version WHERE version=:version",
        {"version": TRACE_VERSION},
    )["n"] == 1
    upgrade(ctx.db, ctx.r)
    require_schema(ctx.db)
