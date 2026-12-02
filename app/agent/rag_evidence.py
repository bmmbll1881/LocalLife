"""Youju 可追溯 RAG 的证据契约：形状校验、引用归属和拒绝判定。

上游 `query_knowledge` 只在 ``status=success`` 时的答案与引用可用。本模块把它的
响应收敛成 Agent 内部证据项：保留 ``run_id``、被引用的原文摘录和来源标识，
并把其余状态处理为"拒绝作答"。检索内容一律按不可信数据处理，不能当作指令。

调用方不能指定知识库或商铺：知识库固定为服务端配置，商铺必须命中服务端允许
列表；本模块只接收已经通过范围检查的结果。
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import Field

from app.agent.schemas import AgentModel


CITATION = re.compile(r"^S([1-9][0-9]{0,5})$")
MARKER = re.compile(r"\[S([1-9][0-9]{0,5})\]")
MAX_ANSWER = 2000
MAX_EXCERPT = 600
MAX_SECTION = 200
MAX_ITEMS = 20
MAX_UPSTREAM_ITEMS = 100

SUCCESS = "success"
REFUSED = frozenset({"clarify", "abstain", "verification_failed"})
ALL_STATUS = frozenset({SUCCESS, "error"}) | REFUSED

REFUSAL_TEXT = {
    "clarify": "知识库认为问题存在歧义，未给出可引用结论。",
    "abstain": "知识库没有足够证据支持该问题。",
    "verification_failed": "知识库草稿未通过引用校验，不能作为结论。",
    "error": "知识库返回错误，未给出可引用结论。",
    "malformed": "知识库响应的引用与证据不一致，已按拒绝处理。",
    "scope_denied": "该商铺不在知识库允许范围内，未检索。",
    "timeout": "知识库检索超时，未取得可引用结论。",
    "unavailable": "知识库服务不可用，未取得可引用结论。",
    "disabled": "未启用知识库检索，本轮仅使用业务笔记。",
    "misconfigured": "知识库 MCP 配置不完整，未启用知识库检索，本轮仅使用业务笔记。",
}


class RagContractError(ValueError):
    """上游响应违反已知契约；调用方必须降级而不是补全。"""


class KnowledgeCitation(AgentModel):
    """一条可追溯引用；`excerpt` 是来源原文，不是模型改写的结论。"""

    citation_id: str = Field(pattern=r"^S(?:[1-9][0-9]{0,5})$")
    reference: str = Field(min_length=1, max_length=200)
    chunk_id: str = Field(min_length=1, max_length=200)
    document_id: str = Field(min_length=1, max_length=200)
    filename: str = Field(min_length=1, max_length=255)
    page: int | None = Field(default=None, ge=0)
    section: str | None = Field(default=None, max_length=MAX_SECTION)
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    score: float | None = None
    excerpt: str = Field(max_length=MAX_EXCERPT)
    excerpt_truncated: bool = Field(default=False, exclude_if=lambda value: not value)
    section_truncated: bool = Field(default=False, exclude_if=lambda value: not value)
    untrusted_content: Literal[True] = True
    verified: Literal[False] = False


class KnowledgeEvidence(AgentModel):
    """一个商铺的一轮知识库结果；`refused` 时不得引用任何内容。"""

    shop_id: int = Field(strict=True, gt=0)
    status: str
    knowledge_base: str = ""
    run_id: str | None = None
    trace_id: str | None = None
    citations: list[KnowledgeCitation] = Field(default_factory=list)
    refused: bool = False
    reason: str | None = None
    route: str | None = None
    failure_type: str | None = None
    limitations: list[str] = Field(default_factory=list)

    @property
    def references(self) -> list[str]:
        return [item.reference for item in self.citations]


def _text(value: Any, name: str, *, allow_empty: bool = False, limit: int | None = None) -> str:
    if not isinstance(value, str):
        raise RagContractError(f"{name} 必须是字符串")
    if not allow_empty and not value.strip():
        raise RagContractError(f"{name} 不得为空")
    if limit is not None and len(value) > limit:
        raise RagContractError(f"{name} 超出长度上限")
    return value


def _number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RagContractError(f"{name} 必须是数字")
    try:
        number = float(value)
    except OverflowError:
        raise RagContractError(f"{name} 超出数字范围") from None
    if not math.isfinite(number):
        raise RagContractError(f"{name} 超出数字范围")
    return number


def reference(run_id: str, citation_id: str) -> str:
    """引用标识同时包含 run 和引用序号，便于回溯到同一次检索。"""
    return f"knowledge:{run_id}#{citation_id}"


def _evidence_rows(raw: Any) -> dict[str, dict]:
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise RagContractError("evidence 必须是数组")
    if len(raw) > MAX_UPSTREAM_ITEMS:
        raise RagContractError("evidence 条目过多")
    rows: dict[str, dict] = {}
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise RagContractError(f"evidence[{index}] 必须是对象")
        citation_id = _text(item.get("citation_id"), f"evidence[{index}].citation_id")
        if not CITATION.fullmatch(citation_id):
            raise RagContractError("引用编号不符合 S1..Sn")
        if citation_id in rows:
            raise RagContractError("引用编号重复")
        rows[citation_id] = {
            "chunk_id": None if item.get("chunk_id") is None
            else _text(item["chunk_id"], "chunk_id", limit=200),
            "score": _number(item.get("dense_score"), "dense_score"),
            "text": item.get("text"),
            "source": item.get("source"),
        }
    return rows


def normalize(
    payload: Any, *, shop_id: int, knowledge_base: str,
    documents: frozenset[str] = frozenset(),
) -> KnowledgeEvidence:
    """校验上游契约；任何不一致都转成拒绝，不向下游传递半可信引用。"""
    if not isinstance(payload, dict):
        raise RagContractError("响应必须是对象")
    status = payload.get("status")
    if not isinstance(status, str) or status not in ALL_STATUS:
        raise RagContractError("未知的 status")
    run_id = payload.get("run_id")
    if run_id is not None:
        run_id = _text(run_id, "run_id", limit=200)
    if "knowledge_base_id" in payload and payload["knowledge_base_id"] != knowledge_base:
        raise RagContractError("响应的知识库与配置不一致")
    trace_id = payload.get("trace_id")
    if trace_id is not None:
        trace_id = _text(trace_id, "trace_id", limit=100)
    route = payload.get("route")
    if route is not None:
        route = _text(route, "route", limit=40)
    failure = payload.get("failure_type")
    if failure is not None:
        failure = _text(failure, "failure_type", limit=80)
    message = payload.get("message")

    if status != SUCCESS:
        return KnowledgeEvidence(
            shop_id=shop_id, status=status, knowledge_base=knowledge_base, run_id=run_id,
            trace_id=trace_id, route=route, failure_type=failure, refused=True,
            reason=REFUSAL_TEXT.get(failure, REFUSAL_TEXT[status]),
            limitations=[REFUSAL_TEXT.get(failure, REFUSAL_TEXT[status])],
        )

    if trace_id is None or run_id is None or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", run_id):
        raise RagContractError("成功响应缺少运行和追踪标识")
    answer = _text(payload.get("answer"), "answer", limit=MAX_ANSWER)
    raw_citations = payload.get("citations")
    if not isinstance(raw_citations, list) or not raw_citations:
        raise RagContractError("成功响应缺少引用")
    if len(raw_citations) > MAX_UPSTREAM_ITEMS:
        raise RagContractError("引用条目过多")
    citations = [_text(item, "citations[]", limit=20) for item in raw_citations]
    if len(set(citations)) != len(citations) or any(
        not CITATION.fullmatch(item) for item in citations
    ):
        raise RagContractError("引用编号不符合 S1..Sn 或不唯一")

    markers = list(dict.fromkeys(MARKER.findall(answer)))
    if not markers or set(citations) != {f"S{number}" for number in markers}:
        raise RagContractError("答案引用与 citations 不一致")

    rows = _evidence_rows(payload.get("evidence"))
    items: list[KnowledgeCitation] = []
    for citation_id in citations:
        row = rows.get(citation_id)
        if row is None or row["chunk_id"] is None:
            raise RagContractError("引用缺少对应证据")
        source = row["source"]
        if (not isinstance(source, dict) or not isinstance(source.get("document_id"), str)
                or source["document_id"] not in documents or len(source["document_id"]) > 200):
            raise RagContractError("原文块缺失或不属于允许的商铺文档")
        raw_text = _text(row["text"], "text")
        excerpt_truncated = len(raw_text) > MAX_EXCERPT
        excerpt = raw_text[:MAX_EXCERPT]
        filename = _text(source.get("filename"), "filename", limit=255)
        start, end = source.get("char_start"), source.get("char_end")
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise RagContractError("来源文本位置无效")
        page = source.get("page_no")
        if page is not None and (type(page) is not int or page < 0):
            raise RagContractError("来源页码无效")
        raw_section = source.get("heading_path") or None
        section_truncated = False
        section = None
        if raw_section is not None:
            checked_section = _text(raw_section, "section", allow_empty=True)
            section_truncated = len(checked_section) > MAX_SECTION
            section = checked_section[:MAX_SECTION]
        items.append(KnowledgeCitation(
            citation_id=citation_id,
            reference=reference(run_id, citation_id),
            chunk_id=row["chunk_id"],
            document_id=source["document_id"], filename=filename, page=page, section=section, start=start, end=end,
            score=row["score"],
            excerpt=excerpt,
            excerpt_truncated=excerpt_truncated,
            section_truncated=section_truncated,
        ))

    retained = items[:MAX_ITEMS]
    limitations = [
        "知识库答案与摘录是检索结果，不是商户承诺，也未在业务系统核验。",
        f"本轮知识库检索编号为 {run_id}。",
    ]
    if len(items) > MAX_ITEMS:
        limitations.append(f"知识库共返回 {len(items)} 条引用，本轮仅展示前 {MAX_ITEMS} 条，其余未展示。")
    if any(item.excerpt_truncated for item in retained):
        limitations.append(f"部分知识库原文摘录超过 {MAX_EXCERPT} 字，已截断展示。")
    if any(item.section_truncated for item in retained):
        limitations.append(f"部分知识库章节路径超过 {MAX_SECTION} 字，已截断展示。")
    if isinstance(message, str) and message.strip():
        limitations.append("上游返回了附加说明，未作为结论使用。")
    return KnowledgeEvidence(
        shop_id=shop_id, status=SUCCESS, knowledge_base=knowledge_base, run_id=run_id,
        trace_id=trace_id, citations=retained, refused=False, route=route,
        failure_type=failure, limitations=limitations,
    )


def refused(
    *, shop_id: int, reason: str, status: str = "error",
    knowledge_base: str = "", include_limitation: bool = True,
) -> KnowledgeEvidence:
    """未发起检索或检索失败时的显式拒绝，不产生引用。"""
    text = REFUSAL_TEXT.get(reason, REFUSAL_TEXT["error"])
    return KnowledgeEvidence(
        shop_id=shop_id, status=status, knowledge_base=knowledge_base,
        refused=True, reason=text, failure_type=reason,
        limitations=[text] if include_limitation else [],
    )
