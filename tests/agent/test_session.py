import asyncio
from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import ValidationError

from app.agent.intent import IntentError
from app.agent.llm import ModelNotConfigured
from app.agent.memory import MemoryItem, MemoryProfile, MemorySource
from app.agent.run_context import RunBudget, RunLimitExceeded
from app.agent.schemas import DecisionRequest
from app.agent.session import (
    InMemorySessionStore,
    SessionConflict,
    SessionLimitExceeded,
    SessionState,
    TurnRecord,
    TurnRequest,
    TurnResult,
    merge_conditions,
    run_turn,
)
from fake_model import ScriptedDecisionModel


class FakeClient:
    def __init__(self, *, categories=None, gate=None):
        self.categories = categories or [{"type_id": 1, "name": "火锅"}]
        self.gate = gate
        self.started = asyncio.Event()
        self.searches = []
        self.nearby = []

    @staticmethod
    def shop():
        return {"shop_id": 1, "name": "测试商铺", "type_id": 1,
                "address": "测试地址", "distance_m": 100.0}

    async def list_shop_types(self):
        return {"items": self.categories}

    async def search_shops(self, keyword, current=1, *, budget_per_person_fen=None):
        self.searches.append(keyword)
        if self.gate is not None:
            self.started.set()
            await self.gate.wait()
        return {"items": [self.shop()], "limitations": []}

    async def search_nearby_shops(self, type_id, x, y, radius, current=1):
        self.nearby.append((type_id, x, y, radius))
        return {"items": [self.shop()], "limitations": []}

    async def get_shop_evidence(self, shop_id, current=1):
        return {"shop_id": shop_id, "items": [], "limitations": []}

    async def list_vouchers(self, shop_id):
        return {"shop_id": shop_id, "items": [], "limitations": []}

    async def estimate_expense(self, shop_id, *, bill_amount, people,
                               voucher_id=None, conditions_confirmed=False):
        return {"shop_id": shop_id, "bill_amount": bill_amount,
                "estimated_amount": bill_amount, "people": people,
                "voucher_id": voucher_id,
                "conditions_confirmed": conditions_confirmed,
                "limitations": []}


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def make_store(self, **kwargs):
        return InMemorySessionStore(**kwargs)

    def make_client(self, **kwargs):
        return FakeClient(**kwargs)

    @staticmethod
    def model(payload=None):
        return ScriptedDecisionModel(intent_payload=payload)

    @staticmethod
    def request(**kwargs):
        values = {"user_id": 1, "session_id": "s", "orchestration": "single_agent"}
        values.update(kwargs)
        return TurnRequest(**values)

    async def state(self, store, user_id=1, session_id="s"):
        async with store.acquire(user_id, session_id) as session:
            return session.state.model_copy(deep=True)

    async def _acquire(self, store, user_id, session_id):
        async with store.acquire(user_id, session_id) as session:
            return session.state.session_id

    def test_merge_conditions_overrides_only_provided_fields(self):
        current = DecisionRequest(people=2, budget_per_person_fen=10000,
                                  preference_text="火锅", longitude=120.0, latitude=30.0)
        updated = merge_conditions(
            current, DecisionRequest(people=3, longitude=121.0, latitude=31.0)
        )
        self.assertEqual(updated.people, 3)
        self.assertEqual(updated.budget_per_person_fen, 10000)
        self.assertEqual(updated.preference_text, "火锅")
        self.assertEqual((updated.longitude, updated.latitude), (121.0, 31.0))

    async def test_multi_turn_fills_missing_preference(self):
        store, client = self.make_store(), self.make_client()
        first = await run_turn(
            store, client, self.request(text="3 个人"),
            model=self.model({"people": 3, "people_text": "3个人"}),
        )
        self.assertEqual(first.decision["status"], "needs_input")
        self.assertEqual(first.conditions.people, 3)
        self.assertIsNone(first.conditions.preference_text)
        second = await run_turn(
            store, client, self.request(text="火锅"),
            model=self.model({"preference_text": "火锅", "search_keyword": "火锅"}),
        )
        self.assertEqual(second.decision["status"], "completed")
        self.assertEqual(second.turn_index, 2)
        self.assertEqual(second.conditions.people, 3)
        self.assertEqual(second.conditions.preference_text, "火锅")
        self.assertEqual(client.searches, ["火锅"])
        self.assertEqual(len((await self.state(store)).turns), 2)

    async def test_multi_turn_location_budget_and_radius(self):
        store, client = self.make_store(), self.make_client()
        await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=3, preference_text="火锅")),
            model=self.model(),
        )
        turn = await run_turn(
            store, client,
            self.request(text="人均 100，附近 2 公里", location=(120.0, 30.0)),
            model=self.model({
                "budget_per_person_yuan": 100, "budget_text": "人均100",
                "radius_m": 2000, "radius_text": "附近2公里",
            }),
        )
        self.assertEqual(turn.conditions.people, 3)
        self.assertEqual(turn.conditions.preference_text, "火锅")
        self.assertEqual(turn.conditions.budget_per_person_fen, 10000)
        self.assertEqual(turn.conditions.radius_m, 2000)
        self.assertEqual((turn.conditions.longitude, turn.conditions.latitude), (120.0, 30.0))
        self.assertEqual(client.nearby[-1][3], 2000)

    async def test_preference_change_uses_new_keyword(self):
        client = self.make_client(categories=[
            {"type_id": 1, "name": "火锅"}, {"type_id": 2, "name": "烧烤"},
        ])
        store = self.make_store()
        await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        turn = await run_turn(
            store, client, self.request(text="烧烤"),
            model=self.model({"preference_text": "烧烤", "search_keyword": "烧烤"}),
        )
        self.assertEqual(turn.conditions.people, 2)
        self.assertEqual(turn.conditions.preference_text, "烧烤")
        self.assertEqual(client.searches, ["火锅", "烧烤"])

    async def test_bill_only_turn_invalidates_confirmation(self):
        store, client = self.make_store(), self.make_client()
        first = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅"),
                         bill_amount_fen=10000, conditions_confirmed=True),
            model=self.model(),
        )
        self.assertTrue(first.conditions_confirmed)
        second = await run_turn(store, client, self.request(bill_amount_fen=8000), model=self.model())
        self.assertEqual(second.conditions.people, 2)
        self.assertEqual(second.bill_amount_fen, 8000)
        self.assertFalse(second.conditions_confirmed)
        state = await self.state(store)
        self.assertEqual(state.turns[-1].bill_amount_fen, 8000)
        self.assertFalse(state.turns[-1].conditions_confirmed)
        third = await run_turn(
            store, client,
            self.request(bill_amount_fen=9000, conditions_confirmed=True),
            model=self.model(),
        )
        self.assertTrue(third.conditions_confirmed)
        state = await self.state(store)
        self.assertEqual(state.turns[-1].bill_amount_fen, 9000)
        self.assertTrue(state.turns[-1].conditions_confirmed)

    async def test_reset_replaces_conditions_and_turns(self):
        store, client = self.make_store(), self.make_client()
        await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅"),
                         bill_amount_fen=10000, conditions_confirmed=True),
            model=self.model(),
        )
        turn = await run_turn(
            store, client,
            self.request(reset=True,
                         conditions=DecisionRequest(people=5, preference_text="火锅")),
            model=self.model(),
        )
        self.assertEqual(turn.turn_index, 1)
        state = await self.state(store)
        self.assertEqual(len(state.turns), 1)
        self.assertEqual(state.conditions.people, 5)
        self.assertIsNone(state.bill_amount_fen)
        self.assertFalse(state.conditions_confirmed)

    async def test_users_with_same_session_id_are_isolated(self):
        store, client = self.make_store(), self.make_client()
        await run_turn(
            store, client,
            TurnRequest(user_id=1, session_id="s", orchestration="single_agent",
                        conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        second = await run_turn(
            store, client,
            TurnRequest(user_id=2, session_id="s", orchestration="single_agent",
                        conditions=DecisionRequest(people=5, preference_text="火锅")),
            model=self.model(),
        )
        self.assertEqual(second.turn_index, 1)
        first_state = await self.state(store, user_id=1)
        second_state = await self.state(store, user_id=2)
        self.assertEqual(first_state.conditions.people, 2)
        self.assertEqual(second_state.conditions.people, 5)
        self.assertEqual(len(first_state.turns), 1)
        self.assertEqual(len(second_state.turns), 1)

    async def test_generated_session_id_can_continue(self):
        store, client = self.make_store(), self.make_client()
        first = await run_turn(
            store, client,
            TurnRequest(user_id=1, orchestration="single_agent",
                        conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        self.assertTrue(first.session_id)
        second = await run_turn(
            store, client,
            TurnRequest(user_id=1, session_id=first.session_id, orchestration="single_agent",
                        conditions=DecisionRequest(people=3)),
            model=self.model(),
        )
        self.assertEqual(second.turn_index, 2)
        self.assertEqual(second.conditions.people, 3)
        self.assertEqual(second.conditions.preference_text, "火锅")

    async def test_max_turns_limits_without_mutating_session(self):
        store, client = self.make_store(max_turns=1), self.make_client()
        await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        with self.assertRaises(SessionLimitExceeded) as raised:
            await run_turn(
                store, client, self.request(conditions=DecisionRequest(people=3)),
                model=self.model(),
            )
        self.assertEqual(raised.exception.code, "max_turns_exceeded")
        state = await self.state(store)
        self.assertEqual(len(state.turns), 1)
        self.assertEqual(state.conditions.people, 2)

    async def test_ttl_refreshes_and_expires(self):
        now = [0.0]
        store = self.make_store(ttl_seconds=10, clock=lambda: now[0])
        client = self.make_client()
        await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        now[0] = 5.0
        second = await run_turn(
            store, client, self.request(conditions=DecisionRequest(people=3)),
            model=self.model(),
        )
        self.assertEqual(second.turn_index, 2)
        now[0] = 20.0
        third = await run_turn(
            store, client, self.request(conditions=DecisionRequest(people=4)),
            model=self.model(),
        )
        self.assertEqual(third.turn_index, 1)
        state = await self.state(store)
        self.assertEqual(len(state.turns), 1)
        self.assertEqual(state.conditions.people, 4)

    async def test_acquire_waits_for_session_lock(self):
        store = self.make_store()
        async with store.acquire(1, "s") as session:
            second = asyncio.create_task(self._acquire(store, 1, "s"))
            for _ in range(10):
                await asyncio.sleep(0)
                if session.in_flight == 2:
                    break
            self.assertEqual(session.in_flight, 2)
            self.assertTrue(session.lock.locked())
        await second

    async def test_ttl_does_not_prune_in_flight_session(self):
        now = [0.0]
        store = self.make_store(ttl_seconds=10, clock=lambda: now[0])
        async with store.acquire(1, "s") as session:
            second = asyncio.create_task(self._acquire(store, 1, "s"))
            for _ in range(10):
                await asyncio.sleep(0)
                if session.in_flight == 2:
                    break
            self.assertEqual(session.in_flight, 2)
            now[0] = 100.0
            async with store.acquire(2, "other"):
                pass
            self.assertIs(store._sessions[(1, "s")], session)
        await second
        self.assertIs(store._sessions[(1, "s")], session)

    async def test_concurrent_turns_serialize(self):
        gate = asyncio.Event()
        client = self.make_client(gate=gate)
        store = self.make_store()
        first = asyncio.create_task(run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        ))
        await asyncio.wait_for(client.started.wait(), timeout=5)
        second = asyncio.create_task(run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=3, preference_text="火锅")),
            model=self.model(),
        ))
        await asyncio.sleep(0)
        self.assertFalse(await store.delete(1, "s"))
        gate.set()
        results = await asyncio.gather(first, second)
        self.assertEqual(sorted(item.turn_index for item in results), [1, 2])
        state = await self.state(store)
        self.assertEqual(len(state.turns), 2)
        self.assertEqual(state.conditions.people, 3)
        self.assertEqual(state.conditions.preference_text, "火锅")
        self.assertTrue(await store.delete(1, "s"))

    async def test_capacity_eviction_and_in_flight_limit(self):
        store, client = self.make_store(max_sessions=1), self.make_client()
        await run_turn(
            store, client,
            TurnRequest(user_id=1, session_id="a", orchestration="single_agent",
                        conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        await run_turn(
            store, client,
            TurnRequest(user_id=2, session_id="b", orchestration="single_agent",
                        conditions=DecisionRequest(people=3, preference_text="火锅")),
            model=self.model(),
        )
        async with store.acquire(1, "a") as session:
            self.assertEqual(session.state.turns, [])
            self.assertIsNone(session.state.conditions.people)

        store2 = self.make_store(max_sessions=1)
        async with store2.acquire(1, "a"):
            with self.assertRaises(SessionLimitExceeded) as raised:
                async with store2.acquire(2, "b"):
                    pass
            self.assertEqual(raised.exception.code, "session_capacity_exceeded")

    async def test_text_without_model_and_intent_error_do_not_commit(self):
        store, client = self.make_store(), self.make_client()
        with self.assertRaises(ModelNotConfigured):
            await run_turn(store, client, self.request(text="火锅"))
        self.assertEqual((await self.state(store)).turns, [])
        with self.assertRaises(IntentError):
            await run_turn(
                store, client, self.request(text="3 个人吃火锅"),
                model=self.model({"people": 5, "people_text": "5个人",
                                  "preference_text": "火锅"}),
            )
        self.assertEqual((await self.state(store)).turns, [])

    async def test_reset_extraction_failure_keeps_old_session(self):
        store, client = self.make_store(), self.make_client()
        await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        with self.assertRaises(IntentError):
            await run_turn(
                store, client,
                self.request(reset=True, text="3 个人吃火锅"),
                model=self.model({"people": 5, "people_text": "5个人",
                                  "preference_text": "火锅"}),
            )
        state = await self.state(store)
        self.assertEqual(len(state.turns), 1)
        self.assertEqual(state.conditions.people, 2)
        self.assertEqual(state.conditions.preference_text, "火锅")

    async def test_unexpected_decision_error_does_not_commit(self):
        store, client = self.make_store(), self.make_client()
        with patch("app.agent.session.run_tool_agent", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                await run_turn(
                    store, client,
                    self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
                    model=self.model(),
                )
        self.assertEqual((await self.state(store)).turns, [])

    async def test_failed_decision_still_commits_turn(self):
        store, client = self.make_store(), self.make_client()
        turn = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
            allowed_tools=frozenset(),
        )
        self.assertEqual(turn.decision["status"], "failed")
        self.assertEqual(turn.decision["errors"][0]["code"], "tool_forbidden")
        state = await self.state(store)
        self.assertEqual(len(state.turns), 1)
        self.assertEqual(state.turns[0].status, "failed")

    async def test_rejects_removed_orchestrations_and_reads_legacy_records(self):
        for mode in ("agent", "pipeline", "supervisor", "model_planner"):
            with self.subTest(mode=mode), self.assertRaises(ValidationError):
                TurnRequest(user_id=1, conditions=DecisionRequest(people=2), orchestration=mode)
            now = datetime.now(timezone.utc)
            record = TurnRecord(
                turn_index=1,
                conditions=DecisionRequest(people=2, preference_text="火锅"),
                orchestration=mode,
                status="completed",
                created_at=now,
            )
            state = SessionState(
                session_id="s", user_id=1, turns=[record], created_at=now, updated_at=now,
            )
            result = TurnResult(
                session_id="s", turn_index=1,
                conditions=DecisionRequest(people=2, preference_text="火锅"),
                conditions_confirmed=False, orchestration=mode, decision={"status": "completed"},
            )
            self.assertEqual(SessionState.model_validate_json(state.model_dump_json()).turns[0].orchestration, mode)
            self.assertEqual(TurnResult.model_validate_json(result.model_dump_json()).orchestration, mode)

    async def test_category_follow_up(self):
        client = self.make_client(categories=[
            {"type_id": 1, "name": "休闲"}, {"type_id": 2, "name": "休闲娱乐"},
        ])
        store = self.make_store()
        first = await run_turn(
            store, client, self.request(text="3 个人，休闲，附近2公里", location=(120.0, 30.0)),
            model=self.model({"people": 3, "people_text": "3个人",
                              "preference_text": "休闲", "search_keyword": "休闲",
                              "radius_m": 2000, "radius_text": "附近2公里"}),
        )
        self.assertEqual(first.decision["status"], "needs_input")
        self.assertIn("参考分类有", first.decision["question"])
        self.assertIsNone(first.decision["matched_type"])
        second = await run_turn(
            store, client, self.request(text="娱乐"),
            model=self.model({"preference_text": "娱乐", "search_keyword": "娱乐"}),
        )
        self.assertEqual(second.decision["status"], "completed")
        self.assertEqual(second.decision["matched_type"]["type_id"], 2)

    async def test_changed_text_preference_without_keyword_asks_without_searching(self):
        store, client = self.make_store(), self.make_client()
        await run_turn(store, client, self.request(
            conditions=DecisionRequest(people=3, preference_text="火锅", search_keyword="火锅"),
        ), model=self.model())
        second = await run_turn(
            store, client, self.request(text="想吃点清淡的日料"),
            model=self.model({"preference_text": "想吃点清淡的日料"}),
        )
        self.assertEqual(second.conditions.search_keyword, "")
        self.assertEqual(second.decision["status"], "needs_input")
        self.assertEqual(client.searches, ["火锅"])

    async def test_slow_model_timeout_does_not_commit(self):
        class SlowModel(FakeListChatModel):
            async def ainvoke(self, *args, **kwargs):
                await asyncio.sleep(0.3)
                return await super().ainvoke(*args, **kwargs)

        store, client = self.make_store(), self.make_client()
        with self.assertRaises(RunLimitExceeded) as raised:
            await run_turn(
                store, client, self.request(text="火锅"),
                model=SlowModel(responses=["{}"]),
                budget=RunBudget(max_seconds=0.2),
            )
        self.assertEqual(raised.exception.code, "timeout")
        self.assertEqual((await self.state(store)).turns, [])

    async def test_turn_request_contracts(self):
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, orchestration="single_agent")
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, conditions=DecisionRequest(people=1))
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, text="x", conditions=DecisionRequest(), orchestration="single_agent")
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, conditions=DecisionRequest(people=1),
                        location=(1.0, 2.0), orchestration="single_agent")
        self.assertEqual(TurnRequest(user_id=1, bill_amount_fen=100, orchestration="single_agent").bill_amount_fen, 100)

    async def test_result_conditions_are_detached_from_session(self):
        store, client = self.make_store(), self.make_client()
        turn = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        turn.conditions.people = 99
        state = await self.state(store)
        self.assertEqual(state.conditions.people, 2)
        self.assertEqual(state.turns[0].conditions.people, 2)

    async def test_turn_result_is_json_serializable(self):
        store, client = self.make_store(), self.make_client()
        turn = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        payload = turn.model_dump(mode="json")
        self.assertEqual(payload["session_id"], "s")
        self.assertIn("decision", payload)
        json.dumps(payload)

    async def test_store_parameter_contract(self):
        with self.assertRaises(ValueError):
            self.make_store(max_sessions=0)
        with self.assertRaises(ValueError):
            self.make_store(max_turns=0)
        with self.assertRaises(ValueError):
            self.make_store(max_replays=0)
        with self.assertRaises(ValueError):
            self.make_store(ttl_seconds=0)

    async def test_clear_fields_clears_conditions_bill_and_confirmation(self):
        store, client = self.make_store(), self.make_client()
        first = await run_turn(
            store, client,
            self.request(
                conditions=DecisionRequest(
                    people=2, preference_text="火锅", budget_per_person_fen=10000,
                    longitude=120.0, latitude=30.0, radius_m=2000,
                ),
                bill_amount_fen=12000, conditions_confirmed=True,
            ),
            model=self.model(),
        )
        self.assertTrue(first.conditions_confirmed)
        second = await run_turn(
            store, client,
            self.request(clear_fields=["budget_per_person_fen", "radius_m", "location", "bill_amount_fen"]),
            model=self.model(),
        )
        self.assertEqual(second.turn_index, 2)
        self.assertEqual(second.conditions.people, 2)
        self.assertEqual(second.conditions.preference_text, "火锅")
        self.assertIsNone(second.conditions.budget_per_person_fen)
        self.assertIsNone(second.conditions.radius_m)
        self.assertIsNone(second.conditions.longitude)
        self.assertIsNone(second.conditions.latitude)
        self.assertIsNone(second.bill_amount_fen)
        self.assertFalse(second.conditions_confirmed)
        self.assertEqual(client.searches, ["火锅"])

        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, clear_fields=["radius_m", "radius_m"], orchestration="single_agent")
        with self.assertRaises(ValidationError):
            TurnRequest(
                user_id=1,
                conditions=DecisionRequest(budget_per_person_fen=5000),
                clear_fields=["budget_per_person_fen"],
                orchestration="single_agent",
            )
        with self.assertRaises(ValidationError):
            TurnRequest(
                user_id=1,
                conditions=DecisionRequest(radius_m=500),
                clear_fields=["radius_m"],
                orchestration="single_agent",
            )
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, text="火锅", location=(120.0, 30.0), clear_fields=["location"], orchestration="single_agent")
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, bill_amount_fen=100, clear_fields=["bill_amount_fen"], orchestration="single_agent")

    async def test_chat_can_remove_conditions_and_confirm_scenario_separately(self):
        store, client = self.make_store(), self.make_client()
        await run_turn(
            store, client, self.request(conditions=DecisionRequest(
                people=2, preference_text="火锅", budget_per_person_fen=10000,
                longitude=120.0, latitude=30.0, radius_m=2000,
            )), model=self.model(),
        )
        edited = await run_turn(store, client, self.request(
            text="不限预算，取消半径，不使用当前位置，整桌账单200.05元",
        ), model=self.model())
        self.assertEqual(edited.turn_index, 2)
        self.assertEqual(edited.conditions.people, 2)
        self.assertIsNone(edited.conditions.budget_per_person_fen)
        self.assertIsNone(edited.conditions.radius_m)
        self.assertIsNone(edited.conditions.longitude)
        self.assertEqual(edited.bill_amount_fen, 20005)
        self.assertFalse(edited.conditions_confirmed)

        confirmed = await run_turn(store, client, self.request(
            text="确认按优惠规则试算",
        ), model=self.model())
        self.assertTrue(confirmed.conditions_confirmed)
        self.assertEqual(confirmed.bill_amount_fen, 20005)

        cleared = await run_turn(store, client, self.request(text="取消账单"), model=self.model())
        self.assertIsNone(cleared.bill_amount_fen)
        self.assertFalse(cleared.conditions_confirmed)
        no_bill = await run_turn(store, client, self.request(text="确认按优惠规则试算"), model=self.model())
        self.assertEqual(no_bill.decision["missing"], ["bill_amount_fen"])
        self.assertFalse(no_bill.conditions_confirmed)

    async def test_budget_ambiguity_asks_before_searching_with_old_cap(self):
        store, client = self.make_store(), self.make_client()
        await run_turn(store, client, self.request(conditions=DecisionRequest(
            people=2, preference_text="火锅", budget_per_person_fen=10000,
        )), model=self.model())
        client.searches.clear()
        result = await run_turn(store, client, self.request(text="人均80到120元"), model=self.model({
            "budget_per_person_yuan": 80, "budget_text": "人均80",
        }))
        self.assertEqual(result.decision["status"], "needs_input")
        self.assertEqual(result.decision["missing"], ["budget_per_person_fen"])
        self.assertEqual(client.searches, [])
        self.assertEqual((await self.state(store)).conditions.budget_per_person_fen, 10000)
        followup = await run_turn(store, client, self.request(text="80 元"), model=self.model())
        self.assertEqual(followup.conditions.budget_per_person_fen, 8000)
        self.assertEqual(followup.decision["status"], "completed")

    async def test_legacy_turn_keeps_label_and_reports_actual_mode_on_continuation(self):
        store, client = self.make_store(), self.make_client()
        first = await run_turn(store, client, self.request(conditions=DecisionRequest(
            people=2, preference_text="火锅",
        )), model=self.model())
        async with store.acquire(1, first.session_id) as session:
            session.state.turns[0].orchestration = "pipeline"
        with patch("app.agent.session.run_multi_agent", new=AsyncMock()) as multi:
            next_turn = await run_turn(store, client, self.request(
                orchestration="multi_agent", conditions=DecisionRequest(people=3),
            ), model=self.model())
        multi.assert_not_awaited()
        self.assertEqual(next_turn.orchestration, "single_agent")
        self.assertEqual([turn.orchestration for turn in (await self.state(store)).turns], ["pipeline", "single_agent"])

    async def test_resending_unchanged_preference_preserves_search_keyword(self):
        client = self.make_client(categories=[
            {"type_id": 1, "name": "日料"}, {"type_id": 2, "name": "烧烤"},
        ])
        store = self.make_store()
        first = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(
                people=2, preference_text="想吃日料", search_keyword="日料",
            )),
            model=self.model(),
        )
        self.assertEqual(first.decision["status"], "completed")
        second = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=3, preference_text="想吃日料")),
            model=self.model(),
        )
        self.assertEqual(second.decision["status"], "completed")
        self.assertEqual(second.conditions.search_keyword, "日料")
        self.assertEqual(client.searches, ["日料", "日料"])

        third = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(preference_text="想吃日料", search_keyword="想吃")),
            model=self.model(),
        )
        self.assertEqual(third.conditions.search_keyword, "想吃")

        fourth = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(preference_text="烧烤")),
            model=self.model(),
        )
        self.assertIsNone(fourth.conditions.search_keyword)
        self.assertEqual(client.searches[-1], "烧烤")

    async def test_reset_preserves_session_identity_and_bypasses_max_turns(self):
        store, client = self.make_store(max_turns=1), self.make_client()
        first = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
        )
        initial_state = await self.state(store)
        second = await run_turn(
            store, client,
            self.request(reset=True, orchestration="multi_agent",
                         conditions=DecisionRequest(people=4, preference_text="火锅")),
            model=self.model(),
        )
        reset_state = await self.state(store)
        self.assertEqual(first.session_id, second.session_id)
        self.assertEqual(reset_state.created_at, initial_state.created_at)
        self.assertEqual(second.turn_index, 1)
        self.assertEqual(len(reset_state.turns), 1)
        self.assertEqual(second.orchestration, first.orchestration)
        self.assertEqual(reset_state.turns[0].orchestration, first.orchestration)

    async def test_unextracted_budget_is_reported_in_decision_limitations(self):
        store, client = self.make_store(), self.make_client()
        for text, expected_warning in (
            ("吃火锅", False),
            ("两人100米内找火锅", False),
            ("我们两个人20分钟后吃火锅", False),
            ("我们二十一个人20分钟后吃火锅", False),
            ("吃火锅，预算200", True),
            ("吃火锅，每个人两百", True),
            ("吃火锅，花费200元", True),
            ("吃火锅，200/位", True),
        ):
            with self.subTest(text=text):
                turn = await run_turn(
                    store, client, self.request(text=text),
                    model=self.model({
                        "preference_text": "火锅",
                    }),
                )
                self.assertIsNone(turn.conditions.budget_per_person_fen)
                self.assertEqual(
                    any("未识别到人均预算" in item for item in turn.decision["limitations"]),
                    expected_warning,
                )

    async def test_needs_input_and_failed_turns_count_toward_max_turns(self):
        store1, client1 = self.make_store(max_turns=1), self.make_client()
        first_ask = await run_turn(
            store1, client1,
            self.request(conditions=DecisionRequest(people=2)),
            model=self.model(),
        )
        self.assertEqual(first_ask.decision["status"], "needs_input")
        with self.assertRaises(SessionLimitExceeded) as raised1:
            await run_turn(store1, client1, self.request(conditions=DecisionRequest(preference_text="火锅")), model=self.model())
        self.assertEqual(raised1.exception.code, "max_turns_exceeded")

        store2, client2 = self.make_store(max_turns=1), self.make_client()
        first_fail = await run_turn(
            store2, client2,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            model=self.model(),
            allowed_tools=frozenset(),
        )
        self.assertEqual(first_fail.decision["status"], "failed")
        with self.assertRaises(SessionLimitExceeded) as raised2:
            await run_turn(store2, client2, self.request(bill_amount_fen=0), model=self.model())
        self.assertEqual(raised2.exception.code, "max_turns_exceeded")

    async def test_idempotency_replay_cap_evicts_to_tombstone_and_key_scopes(self):
        store, client = self.make_store(max_replays=2), self.make_client()
        req1 = self.request(conditions=DecisionRequest(people=2, preference_text="火锅"))
        req2 = self.request(conditions=DecisionRequest(people=3))
        req3 = self.request(conditions=DecisionRequest(people=4))
        res1 = await run_turn(store, client, req1, model=self.model(), idempotency_key="k1")
        res2 = await run_turn(store, client, req2, model=self.model(), idempotency_key="k2")
        res3 = await run_turn(store, client, req3, model=self.model(), idempotency_key="k3")

        with self.assertRaises(SessionConflict) as expired:
            await run_turn(store, client, req1, model=self.model(), idempotency_key="k1")
        self.assertEqual(expired.exception.code, "idempotency_expired")
        with self.assertRaises(SessionConflict) as conflict:
            await run_turn(store, client, req2, model=self.model(), idempotency_key="k1")
        self.assertEqual(conflict.exception.code, "idempotency_conflict")
        self.assertEqual(await run_turn(store, client, req2, model=self.model(), idempotency_key="k2"), res2)
        self.assertEqual(await run_turn(store, client, req3, model=self.model(), idempotency_key="k3"), res3)
        self.assertEqual(res1.turn_index, 1)

        # 幂等键按 (user_id, session_id) 隔离。
        other_session = await run_turn(
            store, client,
            TurnRequest(user_id=1, session_id="other", conditions=DecisionRequest(people=2, preference_text="火锅"), orchestration="single_agent"),
            model=self.model(),
            idempotency_key="k2",
        )
        self.assertEqual(other_session.turn_index, 1)

    async def test_derived_session_id_retry_replays_original_request(self):
        store, client = self.make_store(), self.make_client()
        first_req = TurnRequest(
            user_id=1, conditions=DecisionRequest(people=2, preference_text="火锅"), orchestration="single_agent",
        )
        first = await run_turn(store, client, first_req, model=self.model(), idempotency_key="k-derived")
        self.assertEqual(len(client.searches), 1)
        retry_req = TurnRequest(
            user_id=1, session_id=first.session_id,
            conditions=DecisionRequest(people=2, preference_text="火锅"),
            orchestration="single_agent",
        )
        replayed = await run_turn(store, client, retry_req, model=self.model(), idempotency_key="k-derived")
        self.assertEqual(replayed, first)
        self.assertEqual(len(client.searches), 1)
        with self.assertRaises(SessionConflict) as raised:
            await run_turn(
                store, client,
                TurnRequest(
                    user_id=1, session_id=first.session_id,
                    conditions=DecisionRequest(people=5, preference_text="火锅"),
                    orchestration="single_agent",
                ),
                model=self.model(),
                idempotency_key="k-derived",
            )
        self.assertEqual(raised.exception.code, "idempotency_conflict")

    async def test_committed_failed_turn_writes_idempotency_receipt(self):
        store, client = self.make_store(), self.make_client()
        req = self.request(conditions=DecisionRequest(people=2, preference_text="火锅"))
        calls = 0
        from app.agent import session as session_module

        original = session_module.run_tool_agent

        async def fail_decision(*args, **kwargs):
            nonlocal calls
            calls += 1
            return {
                "status": "failed", "missing": [], "question": None,
                "matched_type": None, "candidates": [], "evidence": [],
                "vouchers": [], "expenses": [], "suggestions": [],
                "limitations": [], "errors": [{"code": "tool_error", "scope": "test", "message": "failed"}],
                "steps": [], "tool_calls": 1,
            }

        with patch("app.agent.session.run_tool_agent", side_effect=fail_decision):
            first = await run_turn(store, client, req, model=self.model(), idempotency_key="failed-key")
            second = await run_turn(store, client, req, model=self.model(), idempotency_key="failed-key")
        self.assertEqual(first.decision["status"], "failed")
        self.assertEqual(second, first)
        self.assertEqual(calls, 1)
        self.assertIsNotNone(original)

    async def test_completed_decision_past_budget_grace_window_is_not_discarded(self):
        store, client = self.make_store(), self.make_client()
        from app.agent import session as session_module

        original = session_module.run_tool_agent

        async def slow_complete(client_arg, conditions_arg, **kwargs):
            completed = await original(
                client_arg, conditions_arg, **(kwargs | {"budget": RunBudget(max_seconds=5.0)})
            )
            await asyncio.sleep(0.08)
            return completed

        with patch("app.agent.session.run_tool_agent", side_effect=slow_complete):
            result = await run_turn(
                store, client,
                self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
                model=self.model(),
                budget=RunBudget(max_seconds=0.05),
            )
        self.assertEqual(result.decision["status"], "completed")
        self.assertEqual(len((await self.state(store)).turns), 1)

    async def test_memory_read_failure_degrades_while_budget_timeout_fails(self):
        class MemoryStore(InMemorySessionStore):
            def __init__(self, reader):
                super().__init__()
                self._reader = reader
                self.episodes = []

            def acquire(self, user_id, session_id, *, auth_epoch=None):
                parent = super().acquire(user_id, session_id, auth_epoch=auth_epoch)
                outer = self

                class Wrapper:
                    async def __aenter__(self):
                        session = await parent.__aenter__()
                        session.memory_context = outer._reader
                        orig_commit = session.commit

                        async def record_commit(state, result, key, *, reset, episode=None):
                            outer.episodes.append(episode)
                            return await orig_commit(state, result, key, reset=reset, episode=episode)

                        session.commit = record_commit
                        return session

                    async def __aexit__(self, *args):
                        return await parent.__aexit__(*args)

                return Wrapper()

        async def broken_reader():
            raise RuntimeError("db hiccup")

        store1, client1 = MemoryStore(broken_reader), self.make_client()
        degraded = await run_turn(
            store1, client1,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅"), memory_enabled=True),
            model=self.model(),
        )
        self.assertEqual(degraded.decision["status"], "completed")
        self.assertIn("长期记忆读取失败，本轮未应用长期记忆。", degraded.decision["limitations"])
        self.assertEqual(degraded.memory, [])
        self.assertEqual(store1.episodes, [None])

        async def slow_reader():
            await asyncio.sleep(0.15)
            return None, []

        store2, client2 = MemoryStore(slow_reader), self.make_client()
        with self.assertRaises(RunLimitExceeded) as timed_out:
            await run_turn(
                store2, client2,
                self.request(conditions=DecisionRequest(people=2, preference_text="火锅"), memory_enabled=True),
                model=self.model(),
                budget=RunBudget(max_seconds=0.05),
            )
        self.assertEqual(timed_out.exception.code, "timeout")
        self.assertEqual(client2.searches, [])

        now = datetime.now(timezone.utc)
        profile = MemoryItem(
            id=1, profile=MemoryProfile(budget_per_person_fen=8000, radius_m=900),
            source=MemorySource(kind="user_profile"),
            updated_at=now, expires_at=now + timedelta(days=10),
        )

        async def profile_reader():
            return profile, []

        store3, client3 = MemoryStore(profile_reader), self.make_client()
        first = await run_turn(
            store3, client3,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅"), memory_enabled=True),
            model=self.model(),
        )
        self.assertEqual(first.conditions.budget_per_person_fen, 8000)
        self.assertEqual(first.conditions.radius_m, 900)
        self.assertEqual(store3.episodes, [None])
        # 显式清空预算时，本轮不再由记忆回填。
        cleared = await run_turn(
            store3, client3,
            self.request(clear_fields=["budget_per_person_fen"], memory_enabled=True),
            model=self.model(),
        )
        self.assertIsNone(cleared.conditions.budget_per_person_fen)
        self.assertEqual(cleared.conditions.radius_m, 900)
        # 下一轮省略 memory_enabled 时静默关闭记忆，条件回到显式值。
        without_memory = await run_turn(
            store3, client3, self.request(conditions=DecisionRequest(people=3)), model=self.model(),
        )
        self.assertEqual(without_memory.memory, [])
        self.assertIsNone(without_memory.conditions.budget_per_person_fen)
        self.assertIsNone(without_memory.conditions.radius_m)
        back_on = await run_turn(
            store3, client3, self.request(conditions=DecisionRequest(people=4), memory_enabled=True),
            model=self.model(),
        )
        self.assertIsNone(back_on.conditions.budget_per_person_fen)
        self.assertEqual(back_on.conditions.radius_m, 900)
