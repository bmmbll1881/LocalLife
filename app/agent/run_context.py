"""单次决策及多子任务共享的工具、统一预算、并发信号量与持久化追踪上下文。"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
import math
import os
import time
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from app.agent.tools import TOOL_CALL_METRICS, build_tools
from app.agent.trace import READ_ONLY_TOOLS, TurnTrace, safe_error
from app.agent.trace_store import TraceWriteError


def default_candidate_limit() -> int:
    raw = os.getenv("LOCALLIFE_AGENT_CANDIDATE_LIMIT", "").strip()
    if not raw:
        return 5
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError("LOCALLIFE_AGENT_CANDIDATE_LIMIT 必须是 1 到 10 之间的整数") from error
    if not 1 <= value <= 10:
        raise ValueError("LOCALLIFE_AGENT_CANDIDATE_LIMIT 必须在 1 到 10 之间")
    return value


@dataclass(frozen=True)
class RunBudget:
    max_tool_calls: int = 24
    max_seconds: float = 30.0
    max_concurrency: int = 3
    max_model_calls: int = 20
    max_delegates: int = 8
    delegate_timeout_seconds: float = 12.0
    candidate_limit: int = field(default_factory=default_candidate_limit)

    def __post_init__(self):
        for name in ("max_tool_calls", "max_concurrency", "max_model_calls", "max_delegates", "candidate_limit"):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} 必须至少为 1")
        if self.candidate_limit > 10:
            raise ValueError("candidate_limit 不能超过 10")
        for name in ("max_seconds", "delegate_timeout_seconds"):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0
            ):
                raise ValueError(f"{name} 必须为正数")


class RunLimitExceeded(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class ToolAuthorizationError(RuntimeError):
    """业务接口拒绝了当前身份或权限，401/403 会终止整轮决策。"""

    code = "auth_error"

    def __init__(self, message="业务接口拒绝了当前身份或权限。"):
        super().__init__(message)
        self.message = message


@dataclass
class _SharedRunState:
    client: Any
    budget: RunBudget
    started: float
    slots: asyncio.Semaphore
    delegate_slots: asyncio.Semaphore
    trace: TurnTrace | None = None
    tool_calls: int = 0
    model_calls: int = 0
    delegates: int = 0


def _sanitize_tool_payload(value: Any, *, max_len: int = 320) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= max_len else value[: max_len - 3] + "..."
    if isinstance(value, list):
        return [_sanitize_tool_payload(item, max_len=max_len) for item in value[:10]]
    if isinstance(value, dict):
        return {
            str(k): _sanitize_tool_payload(v, max_len=max_len)
            for k, v in list(value.items())[:20]
        }
    return str(value)[:max_len]


class AgentContext:
    def __init__(
        self,
        client,
        *,
        budget: RunBudget | None = None,
        clock=time.monotonic,
        allowed_tools: frozenset[str] = READ_ONLY_TOOLS,
        trace: TurnTrace | None = None,
        agent_id: str = "root",
        parent_step_id: str | None = None,
        _shared: _SharedRunState | None = None,
    ):
        self._client = client
        self._clock = clock
        self.agent_id = agent_id
        self.parent_step_id = parent_step_id
        if _shared is None:
            resolved_budget = budget or RunBudget()
            self._shared = _SharedRunState(
                client=client,
                budget=resolved_budget,
                started=clock(),
                slots=asyncio.Semaphore(resolved_budget.max_concurrency),
                delegate_slots=asyncio.Semaphore(resolved_budget.max_concurrency),
                trace=trace,
            )
        else:
            self._shared = _shared
        self._voucher_pages: dict[int, dict] = {}
        self.allowed_tools = READ_ONLY_TOOLS & allowed_tools
        self.tools: dict[str, StructuredTool] = {
            tool.name: tool
            for tool in build_tools(
                client,
                remaining=self.check_time,
                voucher_pages=self._voucher_pages,
            )
            if tool.name in self.allowed_tools
        }

    def spawn_child(
        self,
        *,
        allowed_tools: frozenset[str],
        agent_id: str,
        parent_step_id: str | None = None,
    ) -> AgentContext:
        """创建共享预算、并发与追踪，但拥有独立优惠快照字典的子任务上下文。"""
        return AgentContext(
            self._client,
            clock=self._clock,
            allowed_tools=self.allowed_tools & allowed_tools,
            agent_id=agent_id,
            parent_step_id=parent_step_id,
            _shared=self._shared,
        )

    def seed_voucher_pages(self, pages: list[dict]) -> None:
        """在服务端兜底试算前注入本轮已获取的优惠快照，供跨子上下文复用。"""
        for page in pages:
            shop_id = page.get("shop_id")
            if isinstance(shop_id, int) and shop_id not in self._voucher_pages:
                self._voucher_pages[shop_id] = deepcopy(page)

    @property
    def budget(self) -> RunBudget:
        return self._shared.budget

    @property
    def trace(self) -> TurnTrace | None:
        return self._shared.trace

    @property
    def tool_calls(self) -> int:
        return self._shared.tool_calls

    @property
    def model_calls(self) -> int:
        return self._shared.model_calls

    @property
    def delegates(self) -> int:
        return self._shared.delegates

    @property
    def delegate_slots(self) -> asyncio.Semaphore:
        return self._shared.delegate_slots

    def now(self) -> float:
        return self._clock()

    @property
    def elapsed_seconds(self) -> float:
        return self._clock() - self._shared.started

    def check_time(self) -> float:
        remaining = self.budget.max_seconds - self.elapsed_seconds
        if remaining <= 0:
            raise RunLimitExceeded("timeout", "决策运行时间已达上限。")
        return remaining

    def consume_model_call(self) -> int:
        self.check_time()
        if self._shared.model_calls >= self.budget.max_model_calls:
            raise RunLimitExceeded("model_budget_exceeded", "本轮模型调用次数已达上限。")
        self._shared.model_calls += 1
        return self._shared.model_calls

    def consume_delegate(self) -> int:
        self.check_time()
        if self._shared.delegates >= self.budget.max_delegates:
            raise RunLimitExceeded("delegate_budget_exceeded", "本轮委派子任务次数已达上限。")
        self._shared.delegates += 1
        return self._shared.delegates

    async def call_tool(self, name: str, /, **arguments) -> dict:
        """先校验权限、参数、券快照与预算，再执行业务工具并持久化步骤追踪。"""
        started = time.monotonic()
        error_code = None
        step_status = "failed"
        error_message = None
        result_summary: Any = None
        metrics: dict = {}
        token = TOOL_CALL_METRICS.set(metrics)
        step_id: str | None = None
        try:
            if self.trace is not None:
                step_id = await self.trace.start_step(
                    kind="tool_call",
                    agent_id=self.agent_id,
                    name=name,
                    parent_step_id=self.parent_step_id,
                    input_data=_sanitize_tool_payload(arguments),
                )
            if name not in self.allowed_tools or name not in self.tools:
                step_status = "rejected"
                raise RunLimitExceeded("tool_forbidden", "当前轮次未获准调用该工具。")
            tool = self.tools[name]
            if tool.args_schema is not None:
                try:
                    tool.args_schema.model_validate(arguments)
                except ValidationError:
                    error_code = "invalid_input"
                    error_message = "工具入参未通过校验。"
                    result = {
                        "success": False,
                        "data": None,
                        "error": {"code": "invalid_input", "status_code": None},
                    }
                    result_summary = {"success": False, "error": result["error"]}
                    return result
            if name == "estimate_expense" and arguments.get("shop_id") not in self._voucher_pages:
                error_code = "voucher_snapshot_missing"
                step_status = "rejected"
                error_message = "请先在当前任务读取该商铺优惠后再试算。"
                result = {
                    "success": False,
                    "data": None,
                    "error": {
                        "code": "voucher_snapshot_missing",
                        "status_code": None,
                        "message": error_message,
                    },
                }
                result_summary = {"success": False, "error": result["error"]}
                return result

            result = await self._invoke_tool(name, **arguments)
            if isinstance(result, dict) and result.get("success") is True:
                step_status = "completed"
                data = result.get("data")
                if isinstance(data, dict):
                    result_summary = {
                        "success": True,
                        "keys": sorted(data.keys())[:10],
                        "item_count": len(data["items"]) if isinstance(data.get("items"), list) else None,
                    }
                else:
                    result_summary = {"success": True}
            else:
                error = result.get("error") if isinstance(result, dict) else None
                error_code = safe_error(error.get("code") if isinstance(error, dict) else None)
                error_message = error.get("message") if isinstance(error, dict) else None
                result_summary = {"success": False, "error": _sanitize_tool_payload(error)}
            return result
        except (RunLimitExceeded, ToolAuthorizationError) as error:
            error_code = error.code
            error_message = error.message
            if error.code == "timeout":
                step_status = "timed_out"
            raise
        except ValidationError:
            error_code = "invalid_input"
            error_message = "工具入参未通过校验。"
            return {
                "success": False,
                "data": None,
                "error": {"code": "invalid_input", "status_code": None},
            }
        except asyncio.CancelledError:
            error_code = "cancelled"
            error_message = "工具调用已取消。"
            raise
        except TraceWriteError:
            error_code = "trace_write_failed"
            raise
        except Exception as error:
            error_code = "internal_error"
            error_message = str(error)
            raise
        finally:
            TOOL_CALL_METRICS.reset(token)
            duration_ms = metrics.get("business_duration_ms")
            if duration_ms is None:
                duration_ms = max(0, round((time.monotonic() - started) * 1000))
            if self.trace is not None:
                self.trace.tool_finished(
                    name,
                    started,
                    error_code,
                    duration_ms=metrics.get("business_duration_ms"),
                    source="business",
                )
                if "knowledge_duration_ms" in metrics:
                    self.trace.tool_finished(
                        name,
                        started,
                        metrics.get("knowledge_error_code"),
                        duration_ms=metrics["knowledge_duration_ms"],
                        source="knowledge",
                    )
                if step_id is not None and error_code != "trace_write_failed":
                    trace_metrics = {
                        "source": "business",
                        "business_duration_ms": metrics.get("business_duration_ms"),
                    }
                    if "knowledge_duration_ms" in metrics:
                        trace_metrics["knowledge_duration_ms"] = metrics["knowledge_duration_ms"]
                        trace_metrics["knowledge_error_code"] = metrics.get("knowledge_error_code")
                    if error_code == "cancelled":
                        try:
                            await self.trace.finish_step(
                                step_id,
                                status="failed",
                                error_code="cancelled",
                                error_message=error_message,
                                output_data=result_summary,
                                metrics=trace_metrics,
                                duration_ms=duration_ms,
                            )
                        except (asyncio.CancelledError, TraceWriteError):
                            pass
                    else:
                        await self.trace.finish_step(
                            step_id,
                            status=step_status,
                            error_code=error_code,
                            error_message=error_message,
                            output_data=result_summary,
                            metrics=trace_metrics,
                            duration_ms=duration_ms,
                        )

    async def _invoke_tool(self, name: str, /, **arguments) -> dict:
        """返回工具信封，运行上限通过 RunLimitExceeded 报告。"""
        tool = self.tools[name]
        deadline = asyncio.timeout(self.check_time())
        try:
            async with deadline:
                async with self._shared.slots:
                    self.check_time()
                    if self.tool_calls >= self.budget.max_tool_calls:
                        raise RunLimitExceeded(
                            "budget_exceeded", "工具调用次数已达上限。"
                        )
                    self._shared.tool_calls += 1
                    result = await tool.ainvoke(arguments)
                    self.check_time()
                    error = result.get("error") if isinstance(result, dict) else None
                    if isinstance(error, dict) and not result.get("success") and (
                        error.get("status_code") in (401, 403)
                        or error.get("code") in ("authentication", "forbidden")
                    ):
                        raise ToolAuthorizationError()
                    return result
        except TimeoutError as error:
            if not deadline.expired():
                raise
            raise RunLimitExceeded("timeout", "决策运行时间已达上限。") from error
