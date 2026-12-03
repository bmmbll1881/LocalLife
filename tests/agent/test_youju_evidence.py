"""Tests for the authenticated LocalLife to Youju evidence boundary."""

import asyncio
from copy import deepcopy
import sys
import time
from types import SimpleNamespace

import pytest

from app.agent.adapters import EvidencePage
from app.agent.knowledge import KnowledgeScope, KnowledgeService, service_from_settings
from app.agent.rag_evidence import RagContractError, normalize
from app.agent.rag_mcp import McpToolError, StdioMcpClient
from app.agent.tools import build_tools
from tests.agent.fake_model import ScriptedDecisionModel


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
    ctx.app.state.agent_model = ScriptedDecisionModel()
    ctx.app.state.agent_knowledge = KnowledgeService(
        client, KnowledgeScope("fixed-kb", {linked: ("美食小馆", None, frozenset({"shop-doc"}))}),
    )
    turn = {"orchestration": "single_agent", "conditions": {"people": 2, "preference_text": "美食"}}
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


_STDIO_MCP_SERVER = """
import json, sys, threading, time

lock = threading.Lock()
def reply(msg):
    with lock:
        sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\\n")
        sys.stdout.flush()

def handle(req):
    rid = req.get("id")
    params = req.get("params") or {}
    name = params.get("name")
    args = params.get("arguments") or {}
    if name == "query_knowledge":
        question = args.get("question", "")
        if "slow" in question:
            time.sleep(1.0)
        elif "delay:" in question:
            delay = float(question.split("delay:", 1)[1])
            time.sleep(delay)
        doc = args.get("knowledge_base_id", "") + "-doc"
        if question.startswith("shop2"):
            doc = "doc-2"
        elif question.startswith("shop3"):
            doc = "doc-3"
        else:
            doc = "doc-1"
        payload = {
            "status": "success", "answer": "说明 [S1]", "citations": ["S1"],
            "run_id": f"run-{rid}", "trace_id": f"trace-{rid}",
            "evidence": [{
                "citation_id": "S1", "chunk_id": "c1", "text": "店内座位较多。",
                "source": {"document_id": doc, "filename": "r.md", "char_start": 0, "char_end": 7},
            }],
        }
        reply({"jsonrpc": "2.0", "id": rid, "result": {"structuredContent": payload}})
    elif name == "get_query_run":
        run_id = args.get("run_id", "")
        q_rid = int(run_id.split("-", 1)[1])
        q_meta = runs[q_rid]
        if q_meta["delay"]:
            time.sleep(q_meta["delay"])
        payload = dict(q_meta["payload"])
        payload["question"] = q_meta["question"]
        reply({"jsonrpc": "2.0", "id": rid, "result": {"structuredContent": payload}})

runs = {}
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    method = req.get("method")
    if method == "initialize":
        reply({"jsonrpc": "2.0", "id": req["id"], "result": {"protocolVersion": "2025-06-18"}})
    elif method == "tools/call":
        args = (req.get("params") or {}).get("arguments") or {}
        name = (req.get("params") or {}).get("name")
        if name == "query_knowledge":
            q = args.get("question", "")
            d = float(q.split("delay:", 1)[1]) if "delay:" in q else 0.0
            doc = "doc-2" if q.startswith("shop2") else "doc-3" if q.startswith("shop3") else "doc-1"
            runs[req["id"]] = {
                "delay": d,
                "question": q,
                "payload": {
                    "status": "success", "answer": "说明 [S1]", "citations": ["S1"],
                    "run_id": f"run-{req['id']}", "trace_id": f"trace-{req['id']}",
                    "evidence": [{
                        "citation_id": "S1", "chunk_id": "c1", "text": "店内座位较多。",
                        "source": {"document_id": doc, "filename": "r.md", "char_start": 0, "char_end": 7},
                    }],
                },
            }
        threading.Thread(target=handle, args=(req,), daemon=True).start()
"""


def test_stdio_mcp_timeout_is_hard_and_preserves_shared_process():
    async def scenario():
        client = StdioMcpClient(sys.executable, ("-u", "-c", _STDIO_MCP_SERVER), timeout=3.0)
        scope = KnowledgeScope("fixed-kb", {
            1: ("慢店", "slow?", frozenset({"doc-1"})),
            2: ("快店", "shop2 fast", frozenset({"doc-2"})),
        })
        service = KnowledgeService(client, scope, timeout=3.0)
        try:
            # 首次 spawn 解释器的耗时不计入被测的单次超时预算；预热后切到 0.2s。
            warm = await service.search(2)
            assert not warm.refused
            pid = client._process.pid
            client.timeout = 0.2
            service.timeout = 0.2

            started = time.monotonic()
            timed_out = await service.search(1)
            elapsed = time.monotonic() - started
            assert timed_out.refused and timed_out.failure_type == "timeout"
            assert elapsed < 0.55
            assert client.running is True
            assert client._process.pid == pid

            recovered = await service.search(2)
            assert not recovered.refused
            assert client._process.pid == pid

            # 并发调用时一个请求超时，另一个请求仍可在同一共享子进程上成功。
            slow_task = asyncio.create_task(service.search(1))
            await asyncio.sleep(0.03)
            fast_res = await client.call_tool("query_knowledge", {"question": "shop2 fast", "knowledge_base_id": "fixed-kb"})
            slow_res = await slow_task
            assert slow_res.refused and slow_res.failure_type == "timeout"
            assert fast_res["status"] == "success"
            assert client._process.pid == pid
        finally:
            await client.close()

    asyncio.run(scenario())


def test_stdio_mcp_queue_wait_does_not_eat_per_shop_timeout():
    async def scenario():
        client = StdioMcpClient(sys.executable, ("-u", "-c", _STDIO_MCP_SERVER), timeout=3.0)
        scope = KnowledgeScope("fixed-kb", {
            1: ("一", "shop1 delay:0.06", frozenset({"doc-1"})),
            2: ("二", "shop2 delay:0.06", frozenset({"doc-2"})),
            3: ("三", "shop3 delay:0.06", frozenset({"doc-3"})),
        })
        service = KnowledgeService(client, scope, timeout=3.0)
        try:
            # 首次 spawn 解释器的耗时不计入被测的单次超时预算；预热后切到 0.35s。
            warm = await service.search(1)
            assert not warm.refused
            client.timeout = 0.35
            service.timeout = 0.35
            results = await asyncio.gather(service.search(1), service.search(2), service.search(3))
            assert all(not item.refused for item in results)
        finally:
            await client.close()

    asyncio.run(scenario())


def test_disabled_and_misconfigured_knowledge_distinction():
    class Client:
        def __init__(self, knowledge):
            self.knowledge = knowledge

        async def get_shop_evidence(self, shop_id, current=1):
            return EvidencePage(shop_id=shop_id, current=current, items=[], limitations=[])

    unconfigured = service_from_settings(SimpleNamespace(
        rag_mcp_command="", rag_mcp_args=(), rag_mcp_env={}, rag_mcp_cwd="",
        rag_mcp_knowledge_base="", rag_mcp_shop_scopes={}, rag_mcp_timeout_seconds=6.0,
    ))
    misconfigured = service_from_settings(SimpleNamespace(
        rag_mcp_command="", rag_mcp_args=(), rag_mcp_env={}, rag_mcp_cwd="",
        rag_mcp_knowledge_base="fixed-kb", rag_mcp_shop_scopes={}, rag_mcp_timeout_seconds=6.0,
    ))
    assert unconfigured.disabled(1).failure_type == "disabled"
    assert unconfigured.disabled(1).limitations == []
    assert misconfigured.disabled(1).failure_type == "misconfigured"
    assert len(misconfigured.disabled(1).limitations) == 1

    tools_off = {tool.name: tool for tool in build_tools(Client(unconfigured))}
    page1 = asyncio.run(tools_off["get_shop_evidence"].ainvoke({"shop_id": 1, "current": 1}))
    page2 = asyncio.run(tools_off["get_shop_evidence"].ainvoke({"shop_id": 1, "current": 2}))
    assert page1["data"]["knowledge"]["status"] == "disabled"
    assert page1["data"]["knowledge"]["refused"] is True
    assert "knowledge" not in page2["data"]


def test_excerpt_and_section_truncation_markers_and_limitations():
    payload = _wire()
    payload["evidence"][0]["text"] = "甲" * 6000
    payload["evidence"][0]["source"]["heading_path"] = "章" * 250
    evidence = normalize(payload, shop_id=1, knowledge_base="fixed-kb", documents=frozenset({"shop-doc"}))
    citation = evidence.citations[0]
    assert len(citation.excerpt) == 600
    assert len(citation.section) == 200
    assert citation.excerpt_truncated is True
    assert citation.section_truncated is True
    assert any("600" in item for item in evidence.limitations)
    assert any("200" in item for item in evidence.limitations)


def test_citation_cap_keeps_first_20_while_validating_all():
    citations = [f"S{index}" for index in range(1, 22)]
    payload = {
        "status": "success",
        "answer": " ".join(f"[{cid}]" for cid in citations),
        "citations": citations,
        "run_id": "run-cap",
        "trace_id": "trace-cap",
        "evidence": [{
            "citation_id": cid, "chunk_id": f"c{index}", "text": "店内座位数量较多。",
            "source": {"document_id": "shop-doc", "filename": "review.md", "char_start": 0, "char_end": 9},
        } for index, cid in enumerate(citations, 1)],
    }
    evidence = normalize(payload, shop_id=1, knowledge_base="fixed-kb", documents=frozenset({"shop-doc"}))
    assert not evidence.refused
    assert len(evidence.citations) == 20
    assert any("前 20 条" in item for item in evidence.limitations)

    bad_payload = deepcopy(payload)
    bad_payload["evidence"][-1]["source"]["document_id"] = "other-doc"
    with pytest.raises(RagContractError):
        normalize(bad_payload, shop_id=1, knowledge_base="fixed-kb", documents=frozenset({"shop-doc"}))


def test_char_span_rejects_empty_range_and_allows_document_offsets():
    empty_span = _wire()
    empty_span["evidence"][0]["source"].update(char_start=999, char_end=999)
    with pytest.raises(RagContractError):
        normalize(empty_span, shop_id=1, knowledge_base="fixed-kb", documents=frozenset({"shop-doc"}))

    doc_offset = _wire()
    doc_offset["evidence"][0]["source"].update(char_start=500, char_end=509)
    evidence = normalize(doc_offset, shop_id=1, knowledge_base="fixed-kb", documents=frozenset({"shop-doc"}))
    assert (evidence.citations[0].start, evidence.citations[0].end) == (500, 509)


def test_stdio_mcp_rejects_disallowed_tool_before_spawning():
    client = StdioMcpClient(sys.executable, ("-c", "pass"))
    with pytest.raises(McpToolError):
        asyncio.run(client.call_tool("publish_document", {}))
    assert client.running is False
