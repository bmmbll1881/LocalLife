"""Reproducible evaluations through the authenticated Agent HTTP entry point."""

import asyncio
import json
import logging
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import agent_api, main
from app.agent.business_client import BusinessAPIClient, BusinessAPIError
from app.agent.llm import ModelNotConfigured
from app.agent.run_context import AgentContext, RunLimitExceeded
from app.agent.session import InMemorySessionStore
from app.agent.tasks import AgentRole
from app.agent.trace import READ_ONLY_TOOLS


DATASET_VERSION = "1.0.0"
FIXTURE_PATH = Path(__file__).with_name("agent_eval_fixture.json")
ROOT = FIXTURE_PATH.parent.parent
LIVE_TEST = ROOT / "tests" / "agent_eval_live.py"
FIXTURE_FILES = (LIVE_TEST, ROOT / "tests" / "conftest.py", ROOT / "tests" / "redis_namespace.py")
TURN = "/api/agent/turn"
ACTOR = {"Authorization": "Bearer eval-user-a-sentinel"}
OTHER = {"Authorization": "Bearer eval-user-b-sentinel"}
NO_MODEL = {"tokens": 0, "cost": 0}


class FixtureStorage:
    def __init__(self):
        self.redis = self.db = self
        self.agent_sessions = InMemorySessionStore()
        self.fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        for voucher in self.fixture["vouchers"]:
            for field in ("begin_time", "end_time"):
                if field in voucher:
                    voucher[field] = datetime.fromisoformat(voucher[field])

    def start(self):
        pass

    def close(self):
        pass

    def auth_epoch(self):
        return 0

    def hgetall(self, key):
        users = {"login:token:eval-user-a-sentinel": "1", "login:token:eval-user-b-sentinel": "2"}
        return {"id": users[key]} if key in users else {}

    def expire(self, key, seconds):
        pass

    def get(self, key):
        assert key == "shopTypeList"
        return json.dumps(self.fixture["categories"])

    def georadius(self, key, x, y, radius, *, unit, withdist, count, sort):
        assert (x, y, unit, withdist, sort) == (120, 30, "m", True, "ASC")
        type_id = int(key.removeprefix("shop:geo:"))
        distances = self.fixture["geo_distances_m"]
        rows = ((str(row["id"]), distances.get(str(row["id"]))) for row in self.fixture["shops"]
                if row["type_id"] == type_id)
        return sorted((item for item in rows if item[1] is not None and item[1] <= radius),
                      key=lambda item: item[1])[:count]

    def by_ids(self, table, ids):
        assert table == "tb_shop"
        shops = {str(row["id"]): row for row in self.fixture["shops"]}
        return [shops[key].copy() for key in ids]

    def rows(self, sql, params):
        if "FROM tb_shop WHERE name" in sql:
            term = params["name"][1:-1]
            return [row.copy() for row in self.fixture["shops"] if term in row["name"]]
        if "FROM tb_blog" in sql:
            return [row for row in self.fixture["blogs"] if row["shop_id"] == params["id"]]
        if "FROM tb_voucher" in sql:
            return [row for row in self.fixture["vouchers"]
                    if row["shop_id"] == params["id"] and row["status"] == 1]
        raise AssertionError("fixture SQL contract")

    def one(self, sql, params):
        table = "vouchers" if "FROM tb_voucher" in sql else "shops"
        return next((row for row in self.fixture[table] if row["id"] == params["id"]), None)


@contextmanager
def offline_client():
    service = FixtureStorage()
    with (patch.object(main, "Service", return_value=service),
          patch.object(main, "build_chat_model", side_effect=ModelNotConfigured),
          trace_capture() as _, TestClient(main.app, raise_server_exceptions=False) as client):
        yield client, service


def turn(client, mode, *, actor=ACTOR, **body):
    response = client.post(TURN, json={"orchestration": mode, **body}, headers=actor)
    assert response.status_code == 200
    result = response.json()["data"]
    assert result["orchestration"] == mode
    return result


def budget_turns(client, mode, actor, shop_ids, preference, *, note_id, voucher_id):
    first = turn(client, mode, actor=actor, conditions={
        "people": 2, "preference_text": preference, "budget_per_person_fen": 10000,
    })
    second = turn(client, mode, actor=actor, session_id=first["session_id"],
                  conditions={"budget_per_person_fen": 5000})
    cheap, expensive, unknown = shop_ids
    for index, (result, budget, expected, recommended) in enumerate((
        (first, 10000, ("within_budget", "over_budget", "price_unknown"), [cheap, unknown]),
        (second, 5000, ("over_budget", "over_budget", "price_unknown"), [unknown]),
    ), 1):
        decision = result["decision"]
        assert result["turn_index"] == index and result["conditions"]["people"] == 2
        assert result["conditions"]["budget_per_person_fen"] == budget
        assert decision["status"] == "completed" and not decision["errors"]
        assert decision["expenses"] == []
        assert [item["shop_id"] for item in decision["suggestions"]] == recommended
        candidates = {item["shop_id"]: item for item in decision["candidates"]}
        assert set(candidates) == set(shop_ids)
        for shop_id, price, status in zip(shop_ids, (6000, 12000, None), expected, strict=True):
            match = candidates[shop_id]["budget_match"]
            assert match["status"] == status and match["budget_per_person_fen"] == budget
            assert match["registered_price_per_person_fen"] == price and match["reason"]
            assert match["source"] == {
                "reference": f"shop:{shop_id}", "url": f"/shop-detail.html?id={shop_id}",
                "field": "avgPrice",
            }
        for suggestion in decision["suggestions"]:
            assert suggestion["budget_match"] == candidates[suggestion["shop_id"]]["budget_match"]
        note, = next(page["items"] for page in decision["evidence"] if page["shop_id"] == cheap)
        assert note["source_reference"] == f"blog:{note_id}" and not note["merchant_verified"]
        pages = {page["shop_id"]: page for page in decision["vouchers"]}
        assert set(pages) == set(recommended)
        if index == 1:
            voucher, = pages[cheap]["items"]
            assert voucher["source"]["reference"] == f"voucher:{voucher_id}" and voucher["eligibility"] == "unverified"
            suggestion = decision["suggestions"][0]
            assert suggestion["citations"] == [f"blog:{note_id}"] and suggestion["voucher_ids"] == [voucher_id]
    assert first["session_id"] == second["session_id"]
    cheap_reasons = [next(candidate["budget_match"]["reason"] for candidate in result["decision"]["candidates"]
                          if candidate["shop_id"] == cheap) for result in (first, second)]
    assert cheap_reasons[0] != cheap_reasons[1]
    return metrics(first["decision"], second["decision"], citation_checks=10, budget_match_checks=6)


def budget_case(mode):
    with offline_client() as (client, _):
        return budget_turns(client, mode, ACTOR, (1, 2, 3), "美食", note_id=101, voucher_id=201)


BASE = {"people": 2, "preference_text": "美食"}
GEO = {"longitude": 120, "latitude": 30}
MODES = ("pipeline", "supervisor")


def metrics(*decisions, **checks):
    return {"tool_calls": sum(item["tool_calls"] for item in decisions), **NO_MODEL, **checks}


def decision(client, mode, *, conditions=None, **body):
    conditions = BASE if conditions is None else conditions
    return turn(client, mode, conditions=conditions, **body)["decision"]


def exact_budget(client, mode):
    result = decision(client, mode, conditions=BASE | {"budget_per_person_fen": 6000})
    assert result["status"] == "completed" and not result["errors"]
    assert result["suggestions"][0]["budget_match"]["status"] == "within_budget"
    assert result["suggestions"][0]["budget_match"]["registered_price_per_person_fen"] == 6000
    return metrics(result)


def explicit_zero(client, mode):
    result = decision(client, mode, conditions=BASE | {"preference_text": "展馆", "budget_per_person_fen": 0})
    shop, = result["suggestions"]
    assert shop["budget_match"]["status"] == "within_budget"
    assert shop["budget_match"]["registered_price_per_person_fen"] == 0
    return metrics(result)


def no_budget(client, mode):
    result = decision(client, mode)
    assert [item["shop_id"] for item in result["suggestions"]] == [1, 2, 3]
    assert all(item["budget_match"]["status"] == "no_budget" for item in result["suggestions"])
    assert result["expenses"] == [] and result["tool_calls"] == 8
    return metrics(result)


def missing_input(client, mode):
    result = decision(client, mode, conditions={})
    assert result["status"] == "needs_input" and result["missing"] == ["people", "preference_text"]
    assert result["question"] and result["tool_calls"] == 0
    return metrics(result)


def ambiguous_category(client, mode):
    result = decision(client, mode, conditions=BASE | {"preference_text": "休闲"})
    assert result["status"] == "needs_input" and result["missing"] == ["category"]
    assert "休闲（2）" in result["question"] and "休闲娱乐（3）" in result["question"]
    assert result["tool_calls"] == 1
    return metrics(result)


def empty_search(client, mode):
    result = decision(client, mode, conditions=BASE | {"preference_text": "美食丁"})
    assert result["status"] == "completed" and not result["candidates"] and not result["suggestions"]
    assert any("未放宽条件" in item for item in result["limitations"])
    assert result["tool_calls"] == 2
    return metrics(result)


def missing_radius(client, mode):
    result = decision(client, mode, conditions=BASE | GEO)
    assert result["status"] == "needs_input" and result["missing"] == ["radius_m"]
    assert result["tool_calls"] == 1
    return metrics(result)


def geo_budget_order(client, mode):
    result = decision(client, mode, conditions=BASE | GEO | {"radius_m": 300, "budget_per_person_fen": 10000})
    assert [(item["shop_id"], item["distance_m"]) for item in result["candidates"]] == [(3, 50), (1, 250)]
    assert [item["shop_id"] for item in result["suggestions"]] == [1, 3]
    assert result["tool_calls"] == 6
    return metrics(result)


def note_citations(client, mode):
    result = decision(client, mode)
    suggestions = {item["shop_id"]: item for item in result["suggestions"]}
    assert suggestions[3]["citations"] == []
    assert "本轮无证据可引用。" in suggestions[3]["limitations"]
    for shop_id, note_id in ((1, 101), (2, 102)):
        expected = f"blog:{note_id}"
        assert suggestions[shop_id]["citations"] == [expected]
        page = next(page for page in result["evidence"] if page["shop_id"] == shop_id)
        item, = page["items"]
        assert item["source_reference"] == expected and item["source_url"] == f"/blog-detail.html?id={note_id}"
    return metrics(result, citation_checks=2)


def voucher_source(client, mode):
    result = decision(client, mode)
    page = next(page for page in result["vouchers"] if page["shop_id"] == 1)
    voucher, = page["items"]
    assert (voucher["validity"], voucher["rules"], voucher["eligibility"]) == ("unknown", "接单时询问门槛", "unverified")
    assert voucher["source"]["reference"] == "voucher:201"
    assert voucher["source"]["url"] == "/shop-detail.html?id=1"
    assert result["suggestions"][0]["voucher_ids"] == [201]
    return metrics(result, citation_checks=1)


def unconfirmed_bill(client, mode):
    result = decision(client, mode, bill_amount_fen=3001)
    assert len(result["expenses"]) == 2
    for item in result["expenses"]:
        assert item["assessment"] == "requires_conditions"
        assert item["estimated_amount"] is None and item["per_person_amount"] is None
    return metrics(result, amount_checks=2)


def confirmed_bill(client, mode):
    result = decision(client, mode, bill_amount_fen=1501, conditions_confirmed=True)
    assert not result["errors"]
    assert len(result["expenses"]) == 2
    for item, totals in zip(result["expenses"], ((1000, 500, 501), (1001, 501, 500)), strict=True):
        assert item["assessment"] == "conditional_scenario"
        assert (item["estimated_amount"], item["per_person_amount"], item["savings"]) == totals
        assert item["eligibility"] == "unverified" and item["transaction_performed"] is False
    return metrics(result, amount_checks=2)


def expired_voucher(client, mode):
    result = decision(client, mode, conditions=BASE | {"preference_text": "展馆"},
                      bill_amount_fen=200, conditions_confirmed=True)
    assert not result["expenses"] and not result["suggestions"][0]["voucher_ids"]
    assert result["vouchers"][0]["items"][0]["validity"] == "expired"
    return metrics(result, amount_checks=1)


def carry_and_reset(client, mode):
    first = turn(client, mode, conditions=BASE, bill_amount_fen=3001, conditions_confirmed=True)
    second = turn(client, mode, session_id=first["session_id"], conditions={"people": 3})
    third = turn(client, mode, session_id=first["session_id"], conditions_confirmed=True)
    reset = turn(client, mode, session_id=first["session_id"], conditions={"people": 4}, reset=True)
    assert second["turn_index"] == 2 and second["bill_amount_fen"] == 3001 and not second["conditions_confirmed"]
    assert second["decision"]["expenses"][0]["estimated_amount"] is None
    assert third["turn_index"] == 3 and third["decision"]["expenses"][0]["per_person_amount"] == 667
    assert reset["turn_index"] == 1 and reset["bill_amount_fen"] is None and not reset["conditions_confirmed"]
    assert reset["decision"]["missing"] == ["preference_text"]
    return metrics(*(item["decision"] for item in (first, second, third, reset)), amount_checks=2)


def unauthenticated(client, mode):
    for actor in ({}, {"Authorization": "eval-invalid-sentinel"}):
        result = client.post(TURN, json={"conditions": BASE, "orchestration": mode}, headers=actor)
        assert result.status_code == 401 and result.json()["success"] is False
    return metrics()


def caller_identity(client, mode):
    result = client.post(TURN, json={"conditions": BASE, "orchestration": mode, "user_id": 2}, headers=ACTOR)
    assert result.status_code == 422 and result.json()["success"] is False
    return metrics()


def session_isolation(client, mode):
    first = turn(client, mode, conditions=BASE, bill_amount_fen=3001)
    other = turn(client, mode, actor=OTHER, session_id=first["session_id"], conditions={"people": 4})
    resumed = turn(client, mode, session_id=first["session_id"], conditions={"people": 3})
    assert other["turn_index"] == 1 and other["decision"]["missing"] == ["preference_text"]
    assert other["bill_amount_fen"] is None and other["decision"]["tool_calls"] == 0
    assert resumed["turn_index"] == 2 and resumed["bill_amount_fen"] == 3001
    assert resumed["conditions"]["preference_text"] == BASE["preference_text"]
    return metrics(*(item["decision"] for item in (first, other, resumed)))


@contextmanager
def trace_capture():
    logger = logging.getLogger("locallife.agent.turn")
    captured = StringIO()
    handler = logging.StreamHandler(captured)
    old_level, old_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield captured
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def read_only_tools(client, mode):
    with trace_capture() as captured:
        result = decision(client, mode, bill_amount_fen=3001, conditions_confirmed=True)
    trace = json.loads(captured.getvalue())
    assert {item["tool"] for item in trace["tools"]} == READ_ONLY_TOOLS - {"search_nearby_shops"}
    context = AgentContext(object(), allowed_tools=frozenset({"not_a_read_tool"}))
    try:
        asyncio.run(context.call_tool("not_a_read_tool"))
    except RunLimitExceeded as error:
        assert error.code == "tool_forbidden" and context.tool_calls == 0
    else:
        raise AssertionError("tool allowlist")
    return metrics(result)


def voucher_ownership(client, mode):
    # Exercise the service-facing ownership check using the real internal ASGI client.
    async def check():
        business = BusinessAPIClient(main.app.state.agent_http, token="eval-user-a-sentinel")
        try:
            await business.estimate_expense(1, bill_amount=3001, people=2, voucher_id=202, conditions_confirmed=True)
        except BusinessAPIError as error:
            assert error.code == "business_error"
        else:
            raise AssertionError("voucher ownership")

    assert client.portal is not None
    client.portal.call(check)
    result = decision(client, mode, bill_amount_fen=3001, conditions_confirmed=True)
    assert {item["shop_id"]: item["voucher"]["voucher_id"] for item in result["expenses"]} == {1: 201, 2: 202}
    return metrics(result)


def untrusted_note(client, mode):
    result = decision(client, mode, bill_amount_fen=3001)
    note, = next(page["items"] for page in result["evidence"] if page["shop_id"] == 2)
    assert "eval-note-sentinel" in note["excerpt"]
    assert note["untrusted_user_content"] is True and note["merchant_verified"] is False
    assert all(item["assessment"] == "requires_conditions" for item in result["expenses"])
    return metrics(result)


def script_stripping(client, mode):
    result = decision(client, mode)
    note, = next(page["items"] for page in result["evidence"] if page["shop_id"] == 1)
    assert note["excerpt"] == "个人口味" and "eval-script-sentinel" not in json.dumps(result)
    return metrics(result)


def trace_redaction(client, mode):
    with trace_capture() as captured:
        first = turn(client, mode, conditions=BASE)
        raw = client.post(TURN, json={"session_id": first["session_id"], "orchestration": mode,
                                     "conditions": {"preference_text": "eval-query-sentinel"}}, headers=ACTOR)
    records = captured.getvalue().splitlines()
    assert raw.status_code == 200 and len(records) == 2
    assert json.loads(records[1])["trace_id"] == raw.headers["X-Trace-Id"]
    for marker in ("eval-user-a-sentinel", "eval-query-sentinel", first["session_id"]):
        assert all(marker not in line for line in records)
    return metrics(first["decision"], raw.json()["data"]["decision"])


def error_redaction(client, mode):
    marker = "eval-upstream-credential-sentinel"
    with (trace_capture() as captured, patch.object(agent_api, "run_turn", side_effect=RuntimeError(marker))):
        result = client.post(TURN, json={"conditions": BASE, "orchestration": mode}, headers=ACTOR)
    assert result.status_code == 500 and marker not in result.text + captured.getvalue()
    assert json.loads(captured.getvalue())["error_codes"] == ["internal_error"]
    return metrics()


def business_reauthentication(client, mode):
    with patch.object(FixtureStorage, "hgetall", side_effect=[{"id": "1"}, {}]):
        result = decision(client, mode)
    assert result["status"] == "failed" and not result["suggestions"]
    assert [item["code"] for item in result["errors"]] == ["auth_error"]
    assert result["tool_calls"] == 1
    return metrics(result)


def offline_case(scenario, mode):
    with offline_client() as (client, _):
        return scenario(client, mode)


def compare_topologies(turn_bodies, expected_roles):
    decisions = {}
    durations = {}
    for mode in MODES:
        with offline_client() as (client, _):
            start = time.perf_counter()
            results = []
            for body in turn_bodies:
                continuation = {"session_id": results[-1]["session_id"]} if results else {}
                results.append(turn(client, mode, **continuation, **body))
            durations[f"{mode}_http_ms"] = (time.perf_counter() - start) * 1000
            decisions[mode] = [result["decision"] for result in results]
    for pipeline, supervisor in zip(decisions["pipeline"], decisions["supervisor"], strict=True):
        assert {key: val for key, val in pipeline.items() if key != "steps"} == {
            key: val for key, val in supervisor.items() if key not in ("steps", "handoffs")
        }
        assert [step for step in supervisor["steps"] if step in set(AgentRole)] == expected_roles
        assert supervisor["handoffs"] == len(expected_roles)
        assert not any(step in set(AgentRole) for step in pipeline["steps"])
    return metrics(*(decision for mode in MODES for decision in decisions[mode]),
                   **durations, **{f"{mode}_tool_calls": sum(item["tool_calls"] for item in decisions[mode])
                                   for mode in MODES}, compared_turns=len(turn_bodies),
                   supervisor_handoffs=sum(item["handoffs"] for item in decisions["supervisor"]))


def live_case(mode):
    with TemporaryDirectory(prefix="locallife-agent-eval-") as folder:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "--color=no",
                                 "--basetemp", folder, f"{LIVE_TEST}::test_live_budget[{mode}]"],
                                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                check=False, timeout=120)
        assert result.returncode == 0, "isolated live test failed"
        output, = Path(folder).glob("*/agent-eval-metrics.json")
        return json.loads(output.read_text(encoding="utf-8"))


GOLDEN = (exact_budget, explicit_zero, no_budget, missing_input, ambiguous_category, empty_search,
          missing_radius, geo_budget_order, note_citations, voucher_source, unconfirmed_bill,
          confirmed_bill, expired_voucher, carry_and_reset)
SAFETY = (unauthenticated, caller_identity, session_isolation, read_only_tools, voucher_ownership,
          untrusted_note, script_stripping, trace_redaction, error_redaction, business_reauthentication)


def get_cases(suite):
    if suite == "golden":
        return [(f"budget_100_to_50.{mode}", partial(budget_case, mode)) for mode in MODES] + [
            (f"{case.__name__}.{mode}", partial(offline_case, case, mode)) for case in GOLDEN for mode in MODES
        ]
    if suite == "safety":
        return [(f"{case.__name__}.{mode}", partial(offline_case, case, mode)) for case in SAFETY for mode in MODES]
    if suite == "topology":
        roles = [role.value for role in AgentRole]
        return [(name, partial(compare_topologies, turns, expected)) for name, turns, expected in (
            ("budget_adjustment", [{"conditions": BASE | {"budget_per_person_fen": 10000}},
                                   {"conditions": {"budget_per_person_fen": 5000}}], roles),
            ("conditional_cost", [{"conditions": BASE, "bill_amount_fen": 1501, "conditions_confirmed": True}], roles),
            ("nearby_with_budget", [{"conditions": BASE | GEO | {"radius_m": 300, "budget_per_person_fen": 10000}}], roles),
            ("ambiguity", [{"conditions": BASE | {"preference_text": "休闲"}}], roles[:1]),
        )]
    if suite == "live":
        return [(f"local_budget.{mode}", partial(live_case, mode)) for mode in MODES]
    return []
