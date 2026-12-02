"""单次决策共享的工具、调用次数和截止时间。"""

import asyncio
from dataclasses import dataclass
import math
import time

from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from app.agent.category_mapper import SemanticCategoryMapper
from app.agent.tools import TOOL_CALL_METRICS, accepts_voucher_page, build_tools
from app.agent.trace import READ_ONLY_TOOLS, TurnTrace, safe_error


@dataclass(frozen=True)
class RunBudget:
    max_tool_calls: int = 24
    max_seconds: float = 30.0
    max_concurrency: int = 3
    max_handoffs: int = 8

    def __post_init__(self):
        if type(self.max_tool_calls) is not int or self.max_tool_calls < 1:
            raise ValueError("max_tool_calls 必须至少为 1")
        if (
            isinstance(self.max_seconds, bool)
            or not isinstance(self.max_seconds, (int, float))
            or not math.isfinite(self.max_seconds)
            or self.max_seconds <= 0
        ):
            raise ValueError("max_seconds 必须为正数")
        if type(self.max_concurrency) is not int or self.max_concurrency < 1:
            raise ValueError("max_concurrency 必须至少为 1")
        if type(self.max_handoffs) is not int or self.max_handoffs < 1:
            raise ValueError("max_handoffs 必须至少为 1")


class RunLimitExceeded(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


class ToolAuthorizationError(RuntimeError):
    """业务接口拒绝了当前身份或权限，403 会终止整轮决策。"""

    code = "auth_error"

    def __init__(self, message="业务接口拒绝了当前身份或权限。"):
        super().__init__(message)
        self.message = message


class AgentContext:
    def __init__(
        self, client, *, budget=None, clock=time.monotonic,
        category_mapper: SemanticCategoryMapper | None = None,
        allowed_tools: frozenset[str] = READ_ONLY_TOOLS,
        trace: TurnTrace | None = None,
    ):
        self._client = client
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
        self.trace = trace
        self.budget = budget or RunBudget()
        self.category_mapper = category_mapper
        self._clock = clock
        self._started = clock()
        self._tool_calls = 0
        self._handoffs = 0
        self._slots = asyncio.Semaphore(self.budget.max_concurrency)

    @property
    def tool_calls(self) -> int:
        return self._tool_calls

    @property
    def handoffs(self) -> int:
        return self._handoffs

    def handoff(self) -> None:
        self.check_time()
        if self._handoffs >= self.budget.max_handoffs:
            raise RunLimitExceeded(
                "handoff_budget_exceeded", "专家委派次数已达上限。"
            )
        self._handoffs += 1

    @property
    def elapsed_seconds(self) -> float:
        return self._clock() - self._started

    def check_time(self) -> float:
        remaining = self.budget.max_seconds - self.elapsed_seconds
        if remaining <= 0:
            raise RunLimitExceeded("timeout", "决策运行时间已达上限。")
        return remaining

    async def call_tool(self, name: str, /, **arguments) -> dict:
        """先判断本轮策略，再把调用交给原始工具实现。"""
        started = time.monotonic()
        error_code = None
        skip_trace = False
        metrics: dict = {}
        token = TOOL_CALL_METRICS.set(metrics)
        try:
            if name not in self.allowed_tools or name not in self.tools:
                raise RunLimitExceeded("tool_forbidden", "当前轮次未获准调用该工具。")
            tool = self.tools[name]
            if tool.args_schema is not None:
                try:
                    tool.args_schema.model_validate(arguments)
                except ValidationError:
                    error_code = "invalid_input"
                    return {
                        "success": False,
                        "data": None,
                        "error": {"code": "invalid_input", "status_code": None},
                    }
            if (
                name == "estimate_expense"
                and arguments.get("voucher_id") is not None
                and arguments["shop_id"] not in self._voucher_pages
                and accepts_voucher_page(self._client)
            ):
                skip_trace = True
                prefetched = await self.call_tool("list_vouchers", shop_id=arguments["shop_id"])
                if not prefetched.get("success"):
                    return prefetched
                skip_trace = False
                started = time.monotonic()
            result = await self._invoke_tool(name, **arguments)
            if not isinstance(result, dict) or result.get("success") is not True:
                error = result.get("error") if isinstance(result, dict) else None
                error_code = safe_error(error.get("code") if isinstance(error, dict) else None)
            return result
        except (RunLimitExceeded, ToolAuthorizationError) as error:
            error_code = error.code
            raise
        except ValidationError:
            error_code = "invalid_input"
            return {
                "success": False,
                "data": None,
                "error": {"code": "invalid_input", "status_code": None},
            }
        except asyncio.CancelledError:
            error_code = "cancelled"
            raise
        except Exception:
            error_code = "internal_error"
            raise
        finally:
            TOOL_CALL_METRICS.reset(token)
            if self.trace is not None and not skip_trace:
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

    async def _invoke_tool(self, name: str, /, **arguments) -> dict:
        """返回工具信封，运行上限通过 RunLimitExceeded 报告。"""
        tool = self.tools[name]
        deadline = asyncio.timeout(self.check_time())
        try:
            async with deadline:
                async with self._slots:
                    self.check_time()
                    if self.tool_calls >= self.budget.max_tool_calls:
                        raise RunLimitExceeded(
                            "budget_exceeded", "工具调用次数已达上限。"
                        )
                    self._tool_calls += 1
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
