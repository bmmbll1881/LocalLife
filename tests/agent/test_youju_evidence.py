"""Tests for the authenticated LocalLife to Youju evidence boundary."""

import asyncio
from copy import deepcopy

import pytest

from app.agent.knowledge import KnowledgeScope, KnowledgeService


def _wire(document="shop-doc"):
    return {
        "status": "success", "answer": "模型生成的说明 [S1]", "citations": ["S1"],
        "run_id": "run-abc", "trace_id": "trace-abc", "route": "answer",
        "evidence": [{
            "citation_id": "S1", "chunk_id": "chunk-1", "text": "店内座位数量较多。",
            "source": {"document_id": document, "filename": "review.md", "char_start": 0, "char_end": 9},
        }],
    }


class _Mcp:
    def __init__(self, payload=None, *, delay=0, wrong_run=False):
        self.payload = _wire() if payload is None else payload
        self.calls = []
        self.delay = delay
        self.wrong_run = wrong_run

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self.delay:
            await asyncio.sleep(self.delay)
        if name == "query_knowledge":
            return deepcopy(self.payload)
        detail = deepcopy(self.payload)
        detail["question"] = self.calls[-2][1]["question"]
        if self.wrong_run:
            detail["trace_id"] = "another-trace"
        return detail

    async def close(self):
        pass


@pytest.mark.parametrize(("payload", "delay", "wrong_run", "reason"), [
    ({"status": "abstain", "answer": "不应发布", "citations": ["S1"]}, 0, False, "没有足够证据"),
    (_wire("another-shop-doc"), 0, False, "引用与证据不一致"),
    (_wire(), 0, True, "引用与证据不一致"),
    (_wire(), 0.1, False, "超时"),
])
def test_refusal_scope_and_timeout_discard_unverified_output(payload, delay, wrong_run, reason):
    service = KnowledgeService(_Mcp(payload, delay=delay, wrong_run=wrong_run),
                               KnowledgeScope("fixed-kb", {4: ("测试店", None, frozenset({"shop-doc"}))}), timeout=0.04)
    data = asyncio.run(service.search(4))
    assert data.refused and reason in data.reason
    assert not data.citations
    assert "不应发布" not in data.model_dump_json()


def test_http_evidence_requires_actor_and_shop_scope_and_replay_does_not_rerun_mcp(ctx):
    actor = ctx.register()
    linked = ctx.shop(actor, name="美食小馆")
    other = ctx.shop(actor, name="美食另一家")
    note = ctx.blog(actor, linked)
    client = _Mcp()
    ctx.app.state.agent_knowledge = KnowledgeService(
        client, KnowledgeScope("fixed-kb", {linked: ("美食小馆", None, frozenset({"shop-doc"}))}),
    )
    turn = {"orchestration": "supervisor", "conditions": {"people": 2, "preference_text": "美食"}}
    headers = {"Idempotency-Key": "youju-evidence"}
    assert ctx.request("POST", "/agent/turn", json=turn).status_code == 401
    assert ctx.request("POST", "/agent/turn", actor, json=turn | {"knowledge_base_id": "other"}).status_code == 422
    assert not client.calls

    first = ctx.data("POST", "/agent/turn", actor, json=turn, headers=headers)
    pages = {page["shop_id"]: page for page in first["decision"]["evidence"]}
    knowledge = pages[linked]["knowledge"]
    assert knowledge["run_id"] == "run-abc" and knowledge["trace_id"] == "trace-abc"
    assert knowledge["citations"][0]["excerpt"] == "店内座位数量较多。"
    assert knowledge["citations"][0]["document_id"] == "shop-doc"
    assert knowledge["citations"][0]["verified"] is False
    assert pages[other]["knowledge"]["refused"]
    assert "模型生成的说明" not in str(first)
    suggestions = {item["shop_id"]: item for item in first["decision"]["suggestions"]}
    assert suggestions[linked]["citations"] == [f"blog:{note}", "knowledge:run-abc#S1"]
    assert suggestions[other]["citations"] == []
    assert len(client.calls) == 2 and client.calls[0][1]["knowledge_base_id"] == "fixed-kb"
    assert ctx.data("POST", "/agent/turn", actor, json=turn, headers=headers) == first
    assert len(client.calls) == 2
