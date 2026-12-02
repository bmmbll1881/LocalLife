"""面向证据专家的知识库检索服务：固定知识库、固定商铺范围、显式降级。

调用方（模型或请求）只能给出商铺 ID 与问题文本；知识库名称、商铺允许列表、
超时都由服务端配置决定，不能由调用者覆盖。任何未配置、越界、超时或契约错误
都返回显式拒绝，不产生引用，也不抛出到图外。
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, field
import inspect
import logging
import re
import time

from app.agent.rag_evidence import (
    KnowledgeEvidence,
    RagContractError,
    normalize,
    refused,
)
from app.agent.rag_mcp import McpTimeout, McpToolError, McpTransportError, StdioMcpClient


log = logging.getLogger("locallife.agent.rag")

TOOL = "query_knowledge"
#: 每家店包含一次检索与一次运行记录回查（query_knowledge + get_query_run），共享单店超时。
MCP_CALLS_PER_SHOP = 2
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
        *, timeout: float = 6.0, misconfigured: bool = False,
    ):
        self.client = client
        self.scope = scope
        self.timeout = timeout
        self.misconfigured = misconfigured

    @property
    def available(self) -> bool:
        return self.client is not None and self.scope.configured

    def disabled(self, shop_id: int) -> KnowledgeEvidence:
        reason = "misconfigured" if self.misconfigured else "disabled"
        return refused(
            shop_id=shop_id,
            reason=reason,
            status="disabled",
            knowledge_base=self.scope.knowledge_base,
            include_limitation=self.misconfigured,
        )

    async def _call(self, name: str, arguments: dict, *, timeout: float) -> dict:
        params = inspect.signature(self.client.call_tool).parameters
        if "timeout" in params or any(
            param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
        ):
            return await self.client.call_tool(name, arguments, timeout=timeout)
        return await self.client.call_tool(name, arguments)

    def question(self, shop_name: str) -> str:
        """只基于已核验的商铺名构造问题；拼接内容不含用户笔记正文。"""
        name = " ".join(str(shop_name).split())[:120]
        return (
            f"{name} 的口碑如何？请只依据知识库中的已入库资料回答，"
            "并给出可追溯引用。"
        )[:MAX_QUESTION]

    async def search(self, shop_id: int, *, available_seconds: float | None = None) -> KnowledgeEvidence:
        if not self.available:
            return self.disabled(shop_id)
        if shop_id not in self.scope.shops:
            return refused(
                shop_id=shop_id, reason="scope_denied",
                knowledge_base=self.scope.knowledge_base,
            )
        if available_seconds is not None and available_seconds <= 0:
            return refused(shop_id=shop_id, reason="timeout", knowledge_base=self.scope.knowledge_base)
        shop_name, question, documents = self.scope.shops[shop_id]
        question = question or self.question(shop_name)
        wait_started = time.monotonic()
        acquire = (
            self.client.acquire(wait_timeout=available_seconds)
            if callable(getattr(self.client, "acquire", None))
            else nullcontext()
        )
        try:
            async with acquire:
                remaining_outer = (
                    None if available_seconds is None
                    else available_seconds - (time.monotonic() - wait_started)
                )
                timeout = self.timeout if remaining_outer is None else min(self.timeout, remaining_outer)
                if timeout <= 0:
                    return refused(
                        shop_id=shop_id, reason="timeout",
                        knowledge_base=self.scope.knowledge_base,
                    )
                started = time.monotonic()
                async with asyncio.timeout(timeout):
                    payload = await self._call(TOOL, {
                        "question": question, "knowledge_base_id": self.scope.knowledge_base,
                    }, timeout=timeout)
                    evidence = normalize(payload, shop_id=shop_id, knowledge_base=self.scope.knowledge_base,
                                         documents=documents)
                    if not evidence.refused:
                        remaining = timeout - (time.monotonic() - started)
                        if remaining <= 0:
                            raise TimeoutError
                        run = await self._call(
                            "get_query_run", {"run_id": evidence.run_id}, timeout=remaining,
                        )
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
        misconfigured = any((scope.shops, scope.knowledge_base, settings.rag_mcp_command))
        if misconfigured:
            log.warning("知识库 MCP 配置不完整，本轮退回业务证据")
        return KnowledgeService(None, KnowledgeScope(), misconfigured=misconfigured)
    client = stdio_client_from_settings(settings)
    return KnowledgeService(client, scope, timeout=settings.rag_mcp_timeout_seconds)
