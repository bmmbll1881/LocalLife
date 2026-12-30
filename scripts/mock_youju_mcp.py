"""Deterministic stdio MCP mock server matching the Youju knowledge tool contract.

Used strictly for reproducible offline evaluation benchmarks so the real
``StdioMcpClient`` -> ``KnowledgeService`` -> ``rag_evidence.normalize`` path
runs end-to-end without external network or knowledge-base drift.
"""

from __future__ import annotations

import json
import sys


FIXTURES: dict[str, dict] = {
    "云岫 · 100 号": {
        "status": "success",
        "answer": "依据资料显示适合多人聚餐 [S1]",
        "citations": ["S1"],
        "run_id": "eval-run-100",
        "trace_id": "eval-trace-100",
        "route": "answer",
        "evidence": [
            {
                "citation_id": "S1",
                "chunk_id": "eval-chunk-100-1",
                "text": "合成知识摘录：晚间翻台较快，建议提前核验套餐适用时段。",
                "source": {
                    "document_id": "eval-doc-100",
                    "filename": "shop-100-notes.md",
                    "char_start": 0,
                    "char_end": 28,
                },
            }
        ],
    },
    "观澜 · 124 号": {
        "status": "success",
        "answer": "依据资料显示锅底选择较多 [S1]",
        "citations": ["S1"],
        "run_id": "eval-run-124",
        "trace_id": "eval-trace-124",
        "route": "answer",
        "evidence": [
            {
                "citation_id": "S1",
                "chunk_id": "eval-chunk-124-1",
                "text": "合成知识摘录：提供鸳鸯锅底，周末晚市需要现场取号。",
                "source": {
                    "document_id": "eval-doc-124",
                    "filename": "shop-124-notes.md",
                    "char_start": 0,
                    "char_end": 26,
                },
            }
        ],
    },
    "观澜 · 172 号": {
        "status": "success",
        "answer": "依据资料显示烘焙出炉时间集中 [S1]",
        "citations": ["S1"],
        "run_id": "eval-run-172",
        "trace_id": "eval-trace-172",
        "route": "answer",
        "evidence": [
            {
                "citation_id": "S1",
                "chunk_id": "eval-chunk-172-1",
                "text": "合成知识摘录：主打现烤面包，午后出炉批次较多。",
                "source": {
                    "document_id": "eval-doc-172",
                    "filename": "shop-172-notes.md",
                    "char_start": 0,
                    "char_end": 23,
                },
            }
        ],
    },
}

_LAST_QUESTIONS: dict[str, str] = {}


def _reply(message: dict) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _match_fixture(question: str) -> tuple[str | None, dict]:
    for shop_name, payload in FIXTURES.items():
        if shop_name in question:
            return shop_name, dict(payload)
    return None, {
        "status": "abstain",
        "answer": "知识库没有足够证据支持该商铺。",
        "citations": [],
        "run_id": "eval-run-abstain",
        "trace_id": "eval-trace-abstain",
        "route": "abstain",
        "evidence": [],
    }


def _handle(request: dict) -> None:
    method = request.get("method")
    rid = request.get("id")
    if method == "initialize":
        _reply({
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "locallife-eval-mock-youju", "version": "1.0.0"},
            },
        })
        return
    if method == "notifications/initialized" or rid is None:
        return
    if method == "tools/call":
        params = request.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "query_knowledge":
            question = str(args.get("question") or "")
            _, payload = _match_fixture(question)
            run_id = payload.get("run_id")
            if isinstance(run_id, str):
                _LAST_QUESTIONS[run_id] = question
            _reply({"jsonrpc": "2.0", "id": rid, "result": {"structuredContent": payload}})
            return
        if name == "get_query_run":
            run_id = str(args.get("run_id") or "")
            question = _LAST_QUESTIONS.get(run_id, "")
            _, payload = _match_fixture(question)
            payload["question"] = question
            _reply({"jsonrpc": "2.0", "id": rid, "result": {"structuredContent": payload}})
            return
        _reply({
            "jsonrpc": "2.0",
            "id": rid,
            "error": {"code": -32601, "message": f"unsupported tool: {name}"},
        })
        return
    _reply({
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"unsupported method: {method}"},
    })


def main() -> int:
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            message = json.loads(text)
        except ValueError:
            continue
        if isinstance(message, dict):
            _handle(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
