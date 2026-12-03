"""Account-scoped memory through the authenticated API and real isolated MySQL."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from tests.agent.fake_model import ScriptedDecisionModel


def _turn(ctx, actor, conditions, **body):
    ctx.app.state.agent_model = ScriptedDecisionModel()
    return ctx.data("POST", "/agent/turn", actor,
                    json={"conditions": conditions, "orchestration": "single_agent", **body})


def _memories(ctx, actor):
    return ctx.data("GET", "/agent/memory", actor)["items"]


def test_profile_requires_explicit_input_and_current_values_win(ctx):
    actor = ctx.register()
    other = ctx.register()
    shop = ctx.shop(actor, name="美食小馆")
    ctx.blog(actor, shop, content="TEST_CLAIM 不经核实的说法")
    first = _turn(ctx, actor, {"people": 2, "preference_text": "美食", "budget_per_person_fen": 6000})
    assert first["decision"]["status"] == "completed"
    assert _memories(ctx, actor) == []
    profile = ctx.data("PUT", "/agent/memory/profile", actor, json={
        "budget_per_person_fen": 6000, "radius_m": 900, "category": "美食", "dietary_preferences": "不吃花生",
    })
    assert profile["source"]["kind"] == "user_profile"
    assert ctx.request("PUT", "/agent/memory/profile", actor, json={"user_id": other.id}).status_code == 422
    assert ctx.request("GET", "/agent/memory").status_code == 401
    assert _memories(ctx, other) == []
    assert ctx.request("DELETE", f"/agent/memory/{profile['id']}", other).status_code == 404
    result = _turn(ctx, actor, {"people": 2, "budget_per_person_fen": 0}, memory_enabled=True)
    assert result["conditions"]["budget_per_person_fen"] == 0
    assert result["conditions"]["radius_m"] == 900
    assert result["conditions"]["preference_text"] == "美食"
    assert result["memory"][0]["dietary_preferences"] == "不吃花生"
    assert result["explicit_conditions"]["radius_m"] is None
    assert len(_memories(ctx, actor)) == 1
    assert ctx.request("DELETE", f"/agent/memory/{profile['id']}", actor).status_code == 204
    next_turn = _turn(ctx, actor, {"people": 2}, session_id=result["session_id"], memory_enabled=True)
    assert next_turn["decision"]["missing"] == ["preference_text"]
    assert "memory" not in next_turn


def test_episode_idempotency_source_and_expiry_exclude_future_recall(ctx):
    actor = ctx.register()
    other = ctx.register()
    shop = ctx.shop(actor, name="美食小馆")
    ctx.blog(actor, shop, content="UNVERIFIED_CLAIM")
    seed = {"orchestration": "single_agent", "conditions": {"people": 2, "preference_text": "美食",
                                                      "budget_per_person_fen": 6000}, "memory_enabled": True}
    headers = {"Idempotency-Key": "remember-one"}
    ctx.app.state.agent_model = ScriptedDecisionModel()
    first = ctx.data("POST", "/agent/turn", actor, json=seed, headers=headers)
    assert ctx.data("POST", "/agent/turn", actor, json=seed, headers=headers) == first
    assert ctx.request("POST", "/agent/turn", actor, json=seed | {"memory_enabled": False}, headers=headers).status_code == 409
    episode, = _memories(ctx, actor)
    assert episode["source"]["session_id"] == first["session_id"]
    assert episode["source"]["turn_index"] == episode["source"]["revision"] == 1
    assert "UNVERIFIED_CLAIM" not in str(episode)

    assert _turn(ctx, other, {"preference_text": "美食"}, memory_enabled=True)["decision"]["missing"] == ["people"]
    assert _turn(ctx, actor, {"preference_text": "休闲"}, memory_enabled=True)["decision"]["missing"] == ["people"]
    assert _turn(ctx, actor, {"preference_text": "美食"})["decision"]["missing"] == ["people"]
    recalled = _turn(ctx, actor, {"preference_text": "美食"}, memory_enabled=True)
    assert recalled["conditions"]["people"] == 2
    assert recalled["conditions"]["budget_per_person_fen"] == 6000
    assert recalled["memory"][0]["id"] == episode["id"]
    assert len(_memories(ctx, actor)) == 1

    assert ctx.request("DELETE", f"/agent/memory/{episode['id']}", actor).status_code == 204
    assert _turn(ctx, actor, {"preference_text": "美食"}, session_id=recalled["session_id"],
                 memory_enabled=True)["decision"]["missing"] == ["people"]
    assert ctx.data("POST", "/agent/turn", actor, json=seed, headers=headers) == first
    assert _memories(ctx, actor) == []

    _turn(ctx, actor, seed["conditions"], memory_enabled=True)
    episode, = _memories(ctx, actor)
    ctx.db.execute("UPDATE tb_agent_memory SET expires_at=UTC_TIMESTAMP(6) WHERE id=:id", {"id": episode["id"]})
    assert _memories(ctx, actor) == []
    assert _turn(ctx, actor, {"preference_text": "美食"}, session_id=recalled["session_id"],
                 memory_enabled=True)["decision"]["missing"] == ["people"]
    ctx.app.state.agent_sessions.prune_expired()
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_memory")["n"] == 0


def test_episode_write_failure_rolls_back_turn_and_receipt(ctx, monkeypatch):
    from app.agent import mysql_session

    actor = ctx.register()
    ctx.shop(actor, name="美食小馆")
    ctx.app.state.agent_model = ScriptedDecisionModel()
    body = {"orchestration": "single_agent", "conditions": {"people": 2, "preference_text": "美食"},
            "memory_enabled": True}
    headers = {"Idempotency-Key": "memory-atomic"}

    def fail_write(*args):
        raise RuntimeError("isolated episode write failure")

    with monkeypatch.context() as isolated:
        isolated.setattr(mysql_session, "_save_memory", fail_write)
        assert ctx.request("POST", "/agent/turn", actor, json=body, headers=headers).status_code == 500
    assert ctx.db.one("SELECT COUNT(*) AS n FROM tb_agent_turn")["n"] == 0
    assert ctx.data("GET", "/agent/sessions", actor)["items"] == []
    assert ctx.data("POST", "/agent/turn", actor, json=body, headers=headers)["turn_index"] == 1
    assert len(_memories(ctx, actor)) == 1


def test_cross_device_session_restore_returns_only_owned_unexpired_result(ctx):
    actor = ctx.register()
    other = ctx.register()
    first = _turn(ctx, actor, {"people": 2}, session_id="case/A?")
    # Sign in again with the same account and a distinct token, as a second device would.
    another_device = ctx.register(actor.phone)
    assert another_device.token != actor.token
    sessions = ctx.data("GET", "/agent/sessions", another_device)["items"]
    assert [item["session_id"] for item in sessions] == ["case/A?"]
    query = {"session_id": "case/A?"}
    detail = ctx.data("GET", "/agent/sessions/detail", another_device, params=query)
    assert detail["result"] == first
    assert ctx.request("GET", "/agent/sessions/detail", other, params=query).status_code == 404
    assert ctx.data("GET", "/agent/sessions", other)["items"] == []
    assert _turn(ctx, another_device, {"people": 3}, session_id="case/A?")["turn_index"] == 2
    ctx.db.execute("UPDATE tb_agent_session SET expires_at=UTC_TIMESTAMP(6) WHERE user_id=:user",
                   {"user": actor.id})
    assert ctx.data("GET", "/agent/sessions", another_device)["items"] == []
    assert ctx.request("GET", "/agent/sessions/detail", another_device, params=query).status_code == 404


def test_deleted_memory_clears_prior_confirmation_and_rejects_inflight_recall(ctx, monkeypatch):
    import asyncio
    from app.agent import session

    actor = ctx.register()
    ctx.shop(actor, name="美食小馆")
    profile = ctx.data("PUT", "/agent/memory/profile", actor, json={"budget_per_person_fen": 10000})
    conditions = {"people": 2, "preference_text": "美食"}
    first = _turn(ctx, actor, conditions, memory_enabled=True, conditions_confirmed=True, bill_amount_fen=12000)
    assert first["conditions_confirmed"] is True
    assert first["memory"][0]["id"] == profile["id"]
    original = session.run_tool_agent
    entered, release = Event(), Event()

    async def hold(*args, **kwargs):
        entered.set()
        if not await asyncio.to_thread(release.wait, 5):
            raise RuntimeError("concurrency fixture did not release")
        return await original(*args, **kwargs)

    body = {"session_id": first["session_id"], "conditions": conditions,
            "orchestration": "single_agent", "memory_enabled": True}
    headers = {"Idempotency-Key": "delete-race"}
    with monkeypatch.context() as isolated, ThreadPoolExecutor(max_workers=1) as executor:
        isolated.setattr(session, "run_tool_agent", hold)
        task = executor.submit(ctx.request, "POST", "/agent/turn", actor, json=body, headers=headers)
        try:
            assert entered.wait(5)
            assert ctx.request("DELETE", f"/agent/memory/{profile['id']}", actor).status_code == 204
        finally:
            release.set()
        assert task.result(timeout=10).status_code == 409

    accepted = ctx.data("POST", "/agent/turn", actor, json=body, headers=headers)
    assert accepted["turn_index"] == 2
    assert accepted["conditions_confirmed"] is False
    assert accepted["conditions"]["budget_per_person_fen"] is None
    assert "memory" not in accepted


def test_memory_read_failure_degrades_without_writing_episode(ctx):
    actor = ctx.register()
    ctx.shop(actor, name="美食小馆")
    profile = ctx.data("PUT", "/agent/memory/profile", actor, json={"budget_per_person_fen": 6000})
    ctx.db.execute("UPDATE tb_agent_memory SET payload='{bad' WHERE id=:id", {"id": profile["id"]})

    result = _turn(ctx, actor, {"people": 2, "preference_text": "美食"}, memory_enabled=True)
    assert result["decision"]["status"] == "completed"
    assert "长期记忆读取失败，本轮未应用长期记忆。" in result["decision"]["limitations"]
    assert "memory" not in result
    assert ctx.db.one(
        "SELECT COUNT(*) AS n FROM tb_agent_memory WHERE user_id=:user AND kind='decision_turn'",
        {"user": actor.id},
    )["n"] == 0


def test_memory_modified_turn_does_not_write_new_episode(ctx):
    actor = ctx.register()
    ctx.shop(actor, name="美食小馆")
    ctx.data("PUT", "/agent/memory/profile", actor, json={"budget_per_person_fen": 6000})
    result = _turn(ctx, actor, {"people": 2, "preference_text": "美食"}, memory_enabled=True)
    assert result["conditions"]["budget_per_person_fen"] == 6000
    assert [item["source"]["kind"] for item in _memories(ctx, actor)] == ["user_profile"]


def test_delete_session_and_clear_memory(ctx, monkeypatch):
    import asyncio
    from app.agent import session

    actor = ctx.register()
    other = ctx.register()
    ctx.shop(actor, name="美食小馆")
    ctx.data("PUT", "/agent/memory/profile", actor, json={"budget_per_person_fen": 6000})
    _turn(ctx, actor, {"people": 2, "preference_text": "美食", "budget_per_person_fen": 8000},
          session_id="case/A?", memory_enabled=True)
    _turn(ctx, actor, {"people": 3, "preference_text": "美食", "budget_per_person_fen": 9000},
          session_id="keep-me", memory_enabled=True)
    _turn(ctx, other, {"people": 2, "preference_text": "美食", "budget_per_person_fen": 8000},
          session_id="other-s", memory_enabled=True)

    assert ctx.request("DELETE", "/agent/sessions/detail", other, params={"session_id": "case/A?"}).status_code == 404
    assert ctx.request("DELETE", "/agent/sessions/detail", actor, params={"session_id": "case/A?"}).status_code == 204
    assert ctx.request("GET", "/agent/sessions/detail", actor, params={"session_id": "case/A?"}).status_code == 404
    assert ctx.request("DELETE", "/agent/sessions/detail", actor, params={"session_id": "case/A?"}).status_code == 404
    assert [item["session_id"] for item in ctx.data("GET", "/agent/sessions", actor)["items"]] == ["keep-me"]

    original = session.run_tool_agent
    entered, release = Event(), Event()

    async def hold(*args, **kwargs):
        entered.set()
        if not await asyncio.to_thread(release.wait, 5):
            raise RuntimeError("concurrency fixture did not release")
        return await original(*args, **kwargs)

    with monkeypatch.context() as isolated, ThreadPoolExecutor(max_workers=1) as executor:
        isolated.setattr(session, "run_tool_agent", hold)
        task = executor.submit(
            ctx.request, "POST", "/agent/turn", actor,
            json={"session_id": "keep-me", "orchestration": "single_agent", "conditions": {"people": 4}},
        )
        try:
            assert entered.wait(5)
            conflict = ctx.request("DELETE", "/agent/sessions/detail", actor, params={"session_id": "keep-me"})
            assert conflict.status_code == 409
            assert conflict.headers["X-LocalLife-Agent-Error"] == "session_in_flight"
        finally:
            release.set()
        assert task.result(timeout=10).status_code == 200

    cleared_episodes = ctx.data("DELETE", "/agent/memory", actor, params={"kind": "decision_turn"})
    assert cleared_episodes["deleted"] == 2
    assert [item["source"]["kind"] for item in _memories(ctx, actor)] == ["user_profile"]
    assert len(_memories(ctx, other)) == 1

    cleared_all = ctx.data("DELETE", "/agent/memory", actor)
    assert cleared_all["deleted"] == 1
    assert _memories(ctx, actor) == []
    assert len(_memories(ctx, other)) == 1


def test_list_sessions_cursor_pagination_is_stable_under_renewal(ctx):
    actor = ctx.register()
    for index in range(22):
        _turn(ctx, actor, {"people": 2}, session_id=f"s-{index:02d}")

    page1 = ctx.data("GET", "/agent/sessions", actor)
    assert len(page1["items"]) == 20
    assert page1["next_cursor"] is not None

    renewed_id = page1["items"][-1]["session_id"]
    _turn(ctx, actor, {"people": 3}, session_id=renewed_id)

    page2 = ctx.data("GET", "/agent/sessions", actor, params={"cursor": page1["next_cursor"]})
    assert len(page2["items"]) == 2
    assert page2["next_cursor"] is None

    ids1 = {item["session_id"] for item in page1["items"]}
    ids2 = {item["session_id"] for item in page2["items"]}
    assert ids1.isdisjoint(ids2)
    assert len(ids1 | ids2) == 22

    assert ctx.request("GET", "/agent/sessions", actor, params={"cursor": "bad!"}).status_code == 422
    assert ctx.request(
        "GET", "/agent/sessions", actor, params={"cursor": page1["next_cursor"], "offset": 1}
    ).status_code == 422
