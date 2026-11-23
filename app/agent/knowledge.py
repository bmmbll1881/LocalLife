"""面向证据专家的知识库检索服务：固定知识库、固定商铺范围、显式降级。

调用方（模型或请求）只能给出商铺 ID 与问题文本；知识库名称、商铺允许列表、
超时都由服务端配置决定，不能由调用者覆盖。任何未配置、越界、超时或契约错误
都返回显式拒绝，不产生引用，也不抛出到图外。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import re

from app.agent.rag_evidence import (
    KnowledgeEvidence,
    RagContractError,
    normalize,
    refused,
)
from app.agent.rag_mcp import McpTimeout, McpToolError, McpTransportError, StdioMcpClient


log = logging.getLogger("locallife.agent.rag")

TOOL = "query_knowledge"
#: 问题长度与工具入参保持一致，避免把超长用户文本带给上游。
MAX_QUESTION = 500


@dataclass(frozen=True)
class KnowledgeScope:
    """知识库检索范围；为空表示未配置。"""

    knowledge_base: str = ""
    shops: dict[int, tuple[str, str | None, frozenset[str]]] = field(default_factory=dict)

    @property
    def configured(self) -> bool:
        return bool(self.shops and re.fullmatch(r"[A-Za-z0-9_-]{1,200}", self.knowledge_base))


class KnowledgeService:
    """封装一次知识库检索，并把所有失败收敛成拒绝结果。"""

    def __init__(
        self, client: StdioMcpClient | None, scope: KnowledgeScope,
        *, timeout: float = 6.0,
    ):
        self.client = client
        self.scope = scope
        self.timeout = timeout

    @property
    def available(self) -> bool:
        return self.client is not None and self.scope.configured

    def question(self, shop_name: str) -> str:
        """只基于已核验的商铺名构造问题；拼接内容不含用户笔记正文。"""
        name = " ".join(str(shop_name).split())[:120]
        return (
            f"{name} 的口碑如何？请只依据知识库中的已入库资料回答，"
            "并给出可追溯引用。"
        )[:MAX_QUESTION]

    async def search(self, shop_id: int, *, available_seconds: float | None = None) -> KnowledgeEvidence:
        if shop_id not in self.scope.shops:
            return refused(
                shop_id=shop_id, reason="scope_denied",
                knowledge_base=self.scope.knowledge_base,
            )
        if not self.available:
            return refused(
                shop_id=shop_id, reason="unavailable",
                knowledge_base=self.scope.knowledge_base,
            )
        timeout = self.timeout if available_seconds is None else min(self.timeout, available_seconds)
        if timeout <= 0:
            return refused(shop_id=shop_id, reason="timeout", knowledge_base=self.scope.knowledge_base)
        shop_name, question, documents = self.scope.shops[shop_id]
        question = question or self.question(shop_name)
        try:
            async with asyncio.timeout(timeout):
                payload = await self.client.call_tool(TOOL, {
                    "question": question, "knowledge_base_id": self.scope.knowledge_base,
                })
                evidence = normalize(payload, shop_id=shop_id, knowledge_base=self.scope.knowledge_base,
                                     documents=documents)
                if not evidence.refused:
                    run = await self.client.call_tool("get_query_run", {"run_id": evidence.run_id})
                    if (run.get("run_id") != evidence.run_id or run.get("trace_id") != evidence.trace_id
                            or run.get("question") != question or run.get("citations") != payload.get("citations")
                            or run.get("evidence") != payload.get("evidence")):
                        raise RagContractError("引用与已存运行记录不一致")
                return evidence
        except (McpTimeout, TimeoutError):
            return refused(
                shop_id=shop_id, reason="timeout",
                knowledge_base=self.scope.knowledge_base,
            )
        except (McpTransportError, McpToolError):
            log.warning("知识库检索失败，本轮退回业务证据")
            return refused(
                shop_id=shop_id, reason="unavailable",
                knowledge_base=self.scope.knowledge_base,
            )
        except RagContractError:
            log.warning("知识库响应不符合契约，已按拒绝处理")
            return refused(
                shop_id=shop_id, reason="malformed",
                knowledge_base=self.scope.knowledge_base,
            )

    async def close(self) -> None:
        if self.client is not None:
            await self.client.close()


def service_from_settings(settings) -> KnowledgeService:
    """按配置构造服务；未配置命令或范围时返回不可用服务，图继续走业务证据。"""
    from app.agent.rag_mcp import stdio_client_from_settings

    scope = KnowledgeScope(knowledge_base=settings.rag_mcp_knowledge_base, shops=settings.rag_mcp_shop_scopes)
    if not (scope.configured and settings.rag_mcp_command):
        if any((scope.shops, scope.knowledge_base, settings.rag_mcp_command)):
            log.warning("知识库 MCP 配置不完整，本轮退回业务证据")
        return KnowledgeService(None, KnowledgeScope())
    client = stdio_client_from_settings(settings)
    return KnowledgeService(client, scope, timeout=settings.rag_mcp_timeout_seconds)
