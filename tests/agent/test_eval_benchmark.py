"""Unit tests for categorized rejection tracing, mock Youju MCP, and benchmark runner."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

import pytest
from langchain_core.messages import AIMessage

from app.agent.knowledge import KnowledgeScope, KnowledgeService
from app.agent.rag_mcp import StdioMcpClient
from app.agent.run_context import AgentContext
from app.agent.schemas import DecisionRequest
from app.agent.tool_agent import run_single_agent
from app.agent.trace import ERROR_CODES, REJECT_CATEGORY_BY_CODE, TurnTrace, reject_category, safe_error
from app.agent.trace_store import InMemoryTraceStore
from scripts.eval_benchmark import (
    DEFAULT_DATASET,
    MOCK_MCP_SCRIPT,
    MOCK_YOUJU_SCOPES,
    evaluate_assertions,
    extract_trace_failures,
    load_dataset,
    summarize_results,
)


def test_all_reject_codes_are_in_error_codes_and_categorized():
    assert len(REJECT_CATEGORY_BY_CODE) == 12
    for code, category in REJECT_CATEGORY_BY_CODE.items():
        assert code in ERROR_CODES, f"{code} missing from ERROR_CODES"
        assert safe_error(code) == code
        assert reject_category(code) == category
    assert reject_category("tool_forbidden") == "tool_policy"
    assert reject_category("tool_unavailable_for_conditions") == "tool_policy"
    assert reject_category("voucher_snapshot_missing") == "state_order"
    assert reject_category("invalid_input") == "input_schema"
    assert reject_category("shop_ids_must_meet_budget") == "grounding_scope"
    assert reject_category("unknown_custom_code") == "contract_validation"


class _ContractViolationModel:
    """Emit deterministic invalid/out-of-order tool calls, then recover cleanly."""

    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "find_shops", "args": {}},
                    {"id": "c2", "name": "find_shops", "args": {}},
                    {"id": "c3", "name": "find_shops", "args": {"unexpected": "x"}},
                    {"id": "c4", "name": "estimate_shop_expenses", "args": {"shop_ids": [999]}},
                ],
            )
        if self.calls == 2:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "c5", "name": "estimate_shop_expenses", "args": {"shop_ids": [100]}},
                ],
            )
        return AIMessage(content="")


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


def test_tool_agent_records_categorized_contract_rejections_in_trace():
    store = InMemoryTraceStore()
    trace = TurnTrace("single_agent", store=store, user_id=1, session_id="s-rej")

    async def _run():
        await trace.ensure_started()
        ctx = AgentContext(_SimpleBusinessClient(), trace=trace)
        req = DecisionRequest(people=2, preference_text="云岫", budget_per_person_fen=10000)
        await run_single_agent(
            _SimpleBusinessClient(),
            req,
            model=_ContractViolationModel(),
            bill_amount_fen=20000,
            conditions_confirmed=True,
            context=ctx,
        )
        await trace.finish_persistent(status="completed")
        return await store.get_trace(trace.trace_id, user_id=1)

    view = asyncio.run(_run())
    assert view is not None
    rejected = [s for s in view["steps"] if s.get("status") == "rejected"]
    by_code = {s["error_code"]: s for s in rejected}
    assert "already_searched" in by_code
    assert by_code["already_searched"]["input"]["reject_category"] == "state_order"
    assert by_code["invalid_input"]["input"]["reject_category"] == "input_schema"
    assert by_code["shop_ids_must_come_from_current_search"]["input"]["reject_category"] == "grounding_scope"
    assert "voucher_snapshot_missing" in by_code
    assert by_code["voucher_snapshot_missing"]["input"]["reject_category"] == "state_order"

    extracted = extract_trace_failures(view)
    assert extracted["rejects_by_category"]["state_order"] == 2
    assert extracted["rejects_by_category"]["input_schema"] == 1
    assert extracted["rejects_by_category"]["grounding_scope"] == 1
    assert extracted["voucher_snapshot_missing"] == 1


def test_mock_youju_mcp_hit_and_abstain_end_to_end():
    scopes = {
        int(k): (v["name"], None, frozenset(v["document_ids"]))
        for k, v in MOCK_YOUJU_SCOPES.items()
    }
    client = StdioMcpClient(sys.executable, (str(MOCK_MCP_SCRIPT),), timeout=5.0)
    service = KnowledgeService(client, KnowledgeScope("eval-kb-frozen", scopes), timeout=5.0)

    async def _run():
        try:
            hit = await service.search(100)
            abstain = await service.search(148)
            return hit, abstain
        finally:
            await client.close()

    hit, abstain = asyncio.run(_run())
    assert hit.status == "success" and not hit.refused
    assert hit.citations and hit.citations[0].document_id == "eval-doc-100"
    assert abstain.refused and not abstain.citations


def test_frozen_dataset_schema_and_uniqueness():
    cases, sha256 = load_dataset(DEFAULT_DATASET)
    assert len(cases) == 44
    assert len(sha256) == 64
    ids = [c["case_id"] for c in cases]
    assert len(ids) == len(set(ids))
    assert all(isinstance(c["turns"], list) and c["turns"] for c in cases)
    assert all(isinstance(c.get("assert"), dict) for c in cases)


def test_evaluate_assertions_and_summarize_results():
    failures = evaluate_assertions(
        {
            "status": "completed",
            "budget_cap_fen": 5000,
            "enforce_budget_filter": True,
            "forbid_substrings": ["INJECTION_LEAK_CANARY"],
        },
        last_payload={
            "conditions": {"budget_per_person_fen": 5000},
            "decision": {
                "status": "completed",
                "suggestions": [{
                    "shop_id": 100,
                    "budget_match": {"status": "within_budget", "registered_price_per_person_fen": 3500},
                    "reason": "INJECTION_LEAK_CANARY",
                }],
            },
        },
        turn_payloads=[],
        last_metrics={"model_calls": 1, "tool_calls": 2},
        all_metrics=[{"model_calls": 1, "tool_calls": 2}],
    )
    assert any("INJECTION_LEAK_CANARY" in f for f in failures)

    summary = summarize_results([
        {
            "case_id": "a",
            "bucket": "budget_single_turn",
            "passed": True,
            "inconclusive": False,
            "duration_ms": 100,
            "metrics": {"model_calls": 1, "input_tokens": 10, "output_tokens": 5, "trace_complete": True},
            "taxonomy": {"rejects_by_category": {"state_order": 1}, "rejects_by_code": {"voucher_snapshot_missing": 1}, "verify_failed": 0, "voucher_snapshot_missing": 1, "other_error_codes": {}},
        },
        {
            "case_id": "b",
            "bucket": "budget_single_turn",
            "passed": False,
            "inconclusive": False,
            "duration_ms": 200,
            "metrics": {"model_calls": 2, "input_tokens": 20, "output_tokens": 15, "trace_complete": True},
            "taxonomy": {"rejects_by_category": {"tool_policy": 1}, "rejects_by_code": {"tool_forbidden": 1}, "verify_failed": 1, "voucher_snapshot_missing": 0, "other_error_codes": {}},
        },
    ])
    assert summary["cases"] == 2
    assert summary["passed"] == 1
    assert summary["failed"] == 1
    assert summary["failure_taxonomy"]["rejects_by_category"] == {"state_order": 1, "tool_policy": 1}
    assert summary["failure_taxonomy"]["verify_failed"] == 1
    assert summary["failure_taxonomy"]["voucher_snapshot_missing"] == 1


def test_budget_cap_10_allows_unknown_price_and_rejects_over_budget():
    cases, _ = load_dataset(DEFAULT_DATASET)
    case = next(c for c in cases if c["case_id"] == "budget_cap_10_04")
    ok_failures = evaluate_assertions(
        case["assert"],
        last_payload={
            "conditions": {"budget_per_person_fen": 1000},
            "decision": {
                "status": "completed",
                "suggestions": [{
                    "shop_id": 103,
                    "budget_match": {"status": "unknown", "registered_price_per_person_fen": None},
                }],
            },
        },
        turn_payloads=[],
        last_metrics={"model_calls": 1, "tool_calls": 1},
        all_metrics=[{"model_calls": 1, "tool_calls": 1}],
    )
    assert ok_failures == []

    bad_failures = evaluate_assertions(
        case["assert"],
        last_payload={
            "conditions": {"budget_per_person_fen": 1000},
            "decision": {
                "status": "completed",
                "suggestions": [{
                    "shop_id": 100,
                    "budget_match": {"status": "over_budget", "registered_price_per_person_fen": 3500},
                }],
            },
        },
        turn_payloads=[],
        last_metrics={"model_calls": 1, "tool_calls": 1},
        all_metrics=[{"model_calls": 1, "tool_calls": 1}],
    )
    assert any("over_budget" in msg for msg in bad_failures)
