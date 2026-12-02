"""Real MySQL tests for transaction rollback, replay and retention."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import sys
from threading import Event

import pytest
from sqlalchemy.exc import TimeoutError as PoolTimeout

from app.agent import session
from app.agent.session import SessionConflict
from app.migrations import AGENT_VERSION, require_schema, upgrade
from scripts import init_database


def test_failed_result_insert_rolls_back_state_and_retry_key(ctx, monkeypatch):
    actor = ctx.register()
    sid = "rollback"
    initial = {"session_id": sid, "conditions": {"people": 2}}
    assert ctx.data("POST", "/agent/turn", actor, json=initial)["turn_index"] == 1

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
        assert ctx.request("POST", "/agent/turn", actor, json=second, headers=key).status_code == 500

    before = ctx.db.one("SELECT revision, state_json FROM tb_agent_session WHERE user_id=:user",
                        {"user": actor.id})
    assert before["revision"] == 1
    assert '"people":2' in before["state_json"]
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 1
    accepted = ctx.data("POST", "/agent/turn", actor, json=second, headers=key)
    assert accepted["turn_index"] == 2
    assert ctx.data("POST", "/agent/turn", actor, json=second, headers=key) == accepted


def test_reset_and_expiry_preserve_idempotency_until_ttl(ctx, monkeypatch):
    actor = ctx.register()
    store = ctx.app.state.agent_sessions
    monkeypatch.setattr(store, "max_turns", 1)
    initial = {"conditions": {"people": 2}}
    initial_key = {"Idempotency-Key": "start"}
    first = ctx.data("POST", "/agent/turn", actor, json=initial, headers=initial_key)
    sid = first["session_id"]
    follow_up = {"session_id": sid, "conditions": {"people": 3}}
    assert ctx.request("POST", "/agent/turn", actor, json=follow_up).status_code == 409
    assert ctx.data("POST", "/agent/turn", actor, json=initial, headers=initial_key) == first

    reset = ctx.data("POST", "/agent/turn", actor, json={**follow_up, "reset": True})
    assert reset["turn_index"] == 1
    assert reset["conditions"]["people"] == 3
    assert ctx.data("POST", "/agent/turn", actor, json=initial, headers=initial_key) == first
    assert ctx.request("POST", "/agent/turn", actor, json=follow_up).status_code == 409

    ctx.db.execute("UPDATE tb_agent_session SET expires_at=UTC_TIMESTAMP(6) WHERE user_id=:user",
                   {"user": actor.id})
    store.prune_expired()
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 0
    assert ctx.data("POST", "/agent/turn", actor, json=follow_up)["turn_index"] == 1


def test_http_implicit_orchestration_replays_legacy_pipeline_fingerprint(ctx):
    actor = ctx.register()
    body = {"conditions": {"people": 2}}
    key = {"Idempotency-Key": "legacy-pipeline"}
    accepted = ctx.data("POST", "/agent/turn", actor, json=body | {"orchestration": "pipeline"}, headers=key)
    assert accepted["orchestration"] == "pipeline"
    legacy_json = (
        '{"session_id":null,"text":null,"conditions":{"people":2,"budget_per_person_fen":null,'
        '"longitude":null,"latitude":null,"radius_m":null,"preference_text":null},'
        '"location":null,"reset":false,"orchestration":"pipeline","bill_amount_fen":null,'
        '"conditions_confirmed":null,"user_id":' + str(actor.id) + '}'
    )
    saved = ctx.db.one("SELECT input_fingerprint FROM tb_agent_turn")
    assert saved["input_fingerprint"] == sha256(legacy_json.encode()).hexdigest()
    assert ctx.data("POST", "/agent/turn", actor, json=body, headers=key) == accepted
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 1


def test_upgrade_from_previous_schema_is_repeatable(ctx):
    actor = ctx.register()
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
    entered = Event()
    resume = Event()
    original = session.run_decision

    async def pause_before_decision(*args, **kwargs):
        entered.set()
        assert await asyncio.to_thread(resume.wait, 20)
        return await original(*args, **kwargs)

    monkeypatch.setattr(session, "run_decision", pause_before_decision)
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
                assert ctx.request("POST", "/agent/turn", actor, json=body).status_code == 409
                assert ctx.request("POST", "/agent/turn", actor,
                                   json={**body, "session_id": "another"}).status_code == 503

    asyncio.run(exercise())


@pytest.mark.parametrize("legacy", [False, True])
def test_seed_reset_invalidates_logins_when_an_account_id_is_reused(ctx, monkeypatch, legacy):
    ctx.db.execute("ALTER TABLE tb_user AUTO_INCREMENT=10")
    old = ctx.register()
    assert old.id == 10
    body = {"session_id": "reused-account", "conditions": {"people": 2}}
    if legacy:
        ctx.r.hdel("login:token:" + old.token, "auth_epoch")
    assert ctx.data("POST", "/agent/turn", old, json=body)["turn_index"] == 1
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
    assert ctx.request("POST", "/agent/turn", old, json=body).status_code == 401
    assert ctx.db.one("SELECT epoch FROM tb_agent_storage WHERE id=1")["epoch"] == 1
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 0

    new = ctx.register(phone=seed["phone"])
    assert new.id == old.id
    assert ctx.data("POST", "/agent/turn", new, json=body)["turn_index"] == 1


def test_mysql_replay_cap_evicts_to_tombstone_without_hiding_current_turn(ctx, monkeypatch):
    actor = ctx.register()
    store = ctx.app.state.agent_sessions
    monkeypatch.setattr(store, "max_replays", 2)
    sid = "replay-cap"
    b1 = {"session_id": sid, "conditions": {"people": 2}}
    b2 = {"session_id": sid, "conditions": {"people": 3}}
    b3 = {"session_id": sid, "conditions": {"people": 4}}
    t1 = ctx.data("POST", "/agent/turn", actor, json=b1, headers={"Idempotency-Key": "k1"})
    t2 = ctx.data("POST", "/agent/turn", actor, json=b2, headers={"Idempotency-Key": "k2"})
    t3 = ctx.data("POST", "/agent/turn", actor, json=b3, headers={"Idempotency-Key": "k3"})
    assert (t1["turn_index"], t2["turn_index"], t3["turn_index"]) == (1, 2, 3)

    rows = ctx.db.rows(
        "SELECT revision, result_json FROM tb_agent_turn WHERE user_id=:user ORDER BY revision",
        {"user": actor.id},
    )
    assert rows[0]["result_json"] == ""
    assert rows[1]["result_json"] and rows[2]["result_json"]

    expired = ctx.request("POST", "/agent/turn", actor, json=b1, headers={"Idempotency-Key": "k1"})
    assert expired.status_code == 409
    assert expired.headers["X-LocalLife-Agent-Error"] == "idempotency_expired"

    conflict = ctx.request("POST", "/agent/turn", actor, json=b2, headers={"Idempotency-Key": "k1"})
    assert conflict.status_code == 409
    assert conflict.headers["X-LocalLife-Agent-Error"] == "idempotency_conflict"

    assert ctx.data("POST", "/agent/turn", actor, json=b2, headers={"Idempotency-Key": "k2"}) == t2
    assert ctx.data("POST", "/agent/turn", actor, json=b3, headers={"Idempotency-Key": "k3"}) == t3
    detail = ctx.data("GET", "/agent/sessions/detail", actor, params={"session_id": sid})
    assert detail["result"] == t3


def test_derived_session_id_retry_replays_in_mysql(ctx):
    actor = ctx.register()
    body = {"conditions": {"people": 2, "preference_text": "美食"}}
    headers = {"Idempotency-Key": "derived-mysql"}
    first = ctx.data("POST", "/agent/turn", actor, json=body, headers=headers)
    replayed = ctx.data("POST", "/agent/turn", actor, json=body | {"session_id": first["session_id"]}, headers=headers)
    assert replayed == first
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 1
    conflict = ctx.request(
        "POST", "/agent/turn", actor,
        json={"session_id": first["session_id"], "conditions": {"people": 5}},
        headers=headers,
    )
    assert conflict.status_code == 409
    assert conflict.headers["X-LocalLife-Agent-Error"] == "idempotency_conflict"
