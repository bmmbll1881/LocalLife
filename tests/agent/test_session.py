import asyncio
import json
import unittest
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import ValidationError

from app.agent.intent import IntentError
from app.agent.llm import ModelNotConfigured
from app.agent.run_context import RunBudget, RunLimitExceeded
from app.agent.schemas import DecisionRequest
from app.agent.session import (
    InMemorySessionStore,
    SessionLimitExceeded,
    TurnRequest,
    merge_conditions,
    run_turn,
)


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

    async def search_shops(self, keyword, current=1):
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
    def model(payload):
        return FakeListChatModel(responses=[json.dumps(payload, ensure_ascii=False)])

    @staticmethod
    def request(**kwargs):
        values = {"user_id": 1, "session_id": "s"}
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
        )
        self.assertTrue(first.conditions_confirmed)
        second = await run_turn(store, client, self.request(bill_amount_fen=8000))
        self.assertEqual(second.conditions.people, 2)
        self.assertEqual(second.bill_amount_fen, 8000)
        self.assertFalse(second.conditions_confirmed)
        state = await self.state(store)
        self.assertEqual(state.turns[-1].bill_amount_fen, 8000)
        self.assertFalse(state.turns[-1].conditions_confirmed)
        third = await run_turn(
            store, client,
            self.request(bill_amount_fen=9000, conditions_confirmed=True),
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
        )
        turn = await run_turn(
            store, client,
            self.request(reset=True,
                         conditions=DecisionRequest(people=5, preference_text="火锅")),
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
            TurnRequest(user_id=1, session_id="s",
                        conditions=DecisionRequest(people=2, preference_text="火锅")),
        )
        second = await run_turn(
            store, client,
            TurnRequest(user_id=2, session_id="s",
                        conditions=DecisionRequest(people=5, preference_text="火锅")),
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
            TurnRequest(user_id=1,
                        conditions=DecisionRequest(people=2, preference_text="火锅")),
        )
        self.assertTrue(first.session_id)
        second = await run_turn(
            store, client,
            TurnRequest(user_id=1, session_id=first.session_id,
                        conditions=DecisionRequest(people=3)),
        )
        self.assertEqual(second.turn_index, 2)
        self.assertEqual(second.conditions.people, 3)
        self.assertEqual(second.conditions.preference_text, "火锅")

    async def test_max_turns_limits_without_mutating_session(self):
        store, client = self.make_store(max_turns=1), self.make_client()
        await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
        )
        with self.assertRaises(SessionLimitExceeded) as raised:
            await run_turn(
                store, client, self.request(conditions=DecisionRequest(people=3)),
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
        )
        now[0] = 5.0
        second = await run_turn(
            store, client, self.request(conditions=DecisionRequest(people=3)),
        )
        self.assertEqual(second.turn_index, 2)
        now[0] = 20.0
        third = await run_turn(
            store, client, self.request(conditions=DecisionRequest(people=4)),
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
        ))
        await asyncio.wait_for(client.started.wait(), timeout=5)
        second = asyncio.create_task(run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=3, preference_text="火锅")),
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
            TurnRequest(user_id=1, session_id="a",
                        conditions=DecisionRequest(people=2, preference_text="火锅")),
        )
        await run_turn(
            store, client,
            TurnRequest(user_id=2, session_id="b",
                        conditions=DecisionRequest(people=3, preference_text="火锅")),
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
        with patch("app.agent.session.run_decision", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                await run_turn(
                    store, client,
                    self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
                )
        self.assertEqual((await self.state(store)).turns, [])

    async def test_failed_decision_still_commits_turn(self):
        store, client = self.make_store(), self.make_client()
        turn = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
            budget=RunBudget(max_tool_calls=1),
        )
        self.assertEqual(turn.decision["status"], "failed")
        state = await self.state(store)
        self.assertEqual(len(state.turns), 1)
        self.assertEqual(state.turns[0].status, "failed")

    async def test_pipeline_and_supervisor_orchestration(self):
        store, client = self.make_store(), self.make_client()
        pipeline = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
        )
        self.assertEqual(pipeline.decision["status"], "completed")
        self.assertNotIn("handoffs", pipeline.decision)
        supervised = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=3),
                         orchestration="supervisor"),
        )
        self.assertEqual(supervised.decision["status"], "completed")
        self.assertEqual(supervised.decision["handoffs"], 4)

    async def test_category_follow_up(self):
        client = self.make_client(categories=[
            {"type_id": 1, "name": "休闲"}, {"type_id": 2, "name": "休闲娱乐"},
        ])
        store = self.make_store()
        first = await run_turn(
            store, client, self.request(text="3 个人，休闲"),
            model=self.model({"people": 3, "people_text": "3个人",
                              "preference_text": "休闲", "search_keyword": "休闲"}),
        )
        self.assertEqual(first.decision["status"], "needs_input")
        self.assertIn("候选有", first.decision["question"])
        self.assertIsNone(first.decision["matched_type"])
        second = await run_turn(
            store, client, self.request(text="娱乐"),
            model=self.model({"preference_text": "娱乐", "search_keyword": "娱乐"}),
        )
        self.assertEqual(second.decision["status"], "completed")
        self.assertEqual(second.decision["matched_type"]["type_id"], 2)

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
            TurnRequest(user_id=1)
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, text="x", conditions=DecisionRequest())
        with self.assertRaises(ValidationError):
            TurnRequest(user_id=1, conditions=DecisionRequest(people=1),
                        location=(1.0, 2.0))
        self.assertEqual(TurnRequest(user_id=1, bill_amount_fen=100).bill_amount_fen, 100)

    async def test_result_conditions_are_detached_from_session(self):
        store, client = self.make_store(), self.make_client()
        turn = await run_turn(
            store, client,
            self.request(conditions=DecisionRequest(people=2, preference_text="火锅")),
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
            self.make_store(ttl_seconds=0)
