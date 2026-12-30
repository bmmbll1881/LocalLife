"""OpenAI 兼容模型配置与严格 JSON 输出校验。"""

import asyncio
import json
import os
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import httpx2
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.agent.trajectory import record_intent_call


@dataclass
class ModelUsage:
    calls: int = 0
    attempts: int = 0
    responses_with_usage: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def headers(self) -> dict[str, str]:
        return {
            "X-LocalLife-Model-Calls": str(self.calls),
            "X-LocalLife-Model-Attempts": str(self.attempts),
            "X-LocalLife-Model-Usage-Responses": str(self.responses_with_usage),
            "X-LocalLife-Model-Input-Tokens": str(self.input_tokens),
            "X-LocalLife-Model-Output-Tokens": str(self.output_tokens),
        }


current_model_usage: ContextVar[ModelUsage | None] = ContextVar("model_usage", default=None)


async def count_model_attempt(_request) -> None:
    if (usage := current_model_usage.get()) is not None:
        usage.attempts += 1


class ModelNotConfigured(RuntimeError):
    """缺少模型配置。"""


class ModelUnavailableError(RuntimeError):
    """上游模型服务暂不可用。"""

    code = "model_unavailable"


class ModelOutputError(RuntimeError):
    """模型响应无法通过输出契约。"""


def is_timeout_error(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, httpx2.TimeoutException)):
        return True
    return "Timeout" in type(error).__name__


def is_upstream_unavailable_error(error: Exception) -> bool:
    if is_timeout_error(error):
        return False
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int) and status_code in _RETRYABLE_STATUS_CODES:
        return True
    if isinstance(error, (httpx2.TransportError, ConnectionError)):
        return True
    name = type(error).__name__
    return any(
        token in name
        for token in ("Connection", "RateLimit", "InternalServer", "APIStatus", "APIConnection")
    )


@dataclass(frozen=True)
class ModelCallOutcome:
    response: Any
    attempts: int
    retries: int
    duration_ms: int
    input_tokens: int | None
    output_tokens: int | None
    model_name: str | None = None


def _extra_body() -> dict[str, Any] | None:
    raw = os.getenv("LOCALLIFE_AGENT_EXTRA_BODY", "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise ModelNotConfigured("LOCALLIFE_AGENT_EXTRA_BODY 必须是 JSON 对象。") from None
    if not isinstance(parsed, dict):
        raise ModelNotConfigured("LOCALLIFE_AGENT_EXTRA_BODY 必须是 JSON 对象。")
    return parsed or None


def build_chat_model(
    *,
    timeout: float = 12.0,
    http_client: httpx2.Client | None = None,
    http_async_client: httpx2.AsyncClient | None = None,
) -> BaseChatModel:
    model = os.getenv("LOCALLIFE_AGENT_MODEL", "").strip()
    key = os.getenv("LOCALLIFE_AGENT_API_KEY", "").strip()
    if not model or not key:
        raise ModelNotConfigured("请配置 LOCALLIFE_AGENT_MODEL 和 LOCALLIFE_AGENT_API_KEY。")
    options: dict[str, Any] = {}
    if url := os.getenv("LOCALLIFE_AGENT_BASE_URL", "").strip():
        options["base_url"] = url
    if extra_body := _extra_body():
        options["extra_body"] = extra_body
    return ChatOpenAI(
        model=model, api_key=key, temperature=0.0, max_retries=0,
        timeout=timeout, http_client=http_client,
        http_async_client=http_async_client, **options,
    )


def _reject_constant(value: str) -> None:
    raise ValueError("JSON 不允许非有限数值。")


_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})


def _is_retryable_model_error(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        if status_code in _RETRYABLE_STATUS_CODES:
            return True
        if status_code in _NON_RETRYABLE_STATUS_CODES:
            return False
    if isinstance(error, (httpx2.TimeoutException, httpx2.TransportError, TimeoutError, ConnectionError)):
        return True
    name = type(error).__name__
    if any(k in name for k in ("Timeout", "Connection", "RateLimit", "InternalServer")):
        return True
    return False


def _model_name_of(model: Any, response: Any = None) -> str | None:
    if response is not None:
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, dict):
            name = meta.get("model_name") or meta.get("model")
            if isinstance(name, str) and name.strip():
                return name.strip()
    for attr in ("model_name", "model"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


async def invoke_model_with_retry(
    model,
    messages,
    *,
    remaining: Callable[[], float] | None = None,
    max_retries: int = 1,
    stats: dict[str, Any] | None = None,
) -> ModelCallOutcome:
    usage = current_model_usage.get()
    if usage is not None:
        usage.calls += 1
    started = time.monotonic()
    last_error: Exception | None = None
    attempts_used = 0
    for attempt in range(1, max(0, max_retries) + 2):
        timeout = remaining() if remaining is not None else None
        if timeout is not None and timeout <= 0:
            raise TimeoutError("本轮运行时间已达上限。")
        attempts_used = attempt
        attempts_before = usage.attempts if usage is not None else 0
        try:
            coro = model.ainvoke(messages)
            response = await asyncio.wait_for(coro, timeout=timeout) if timeout is not None else await coro
        except Exception as error:
            if usage is not None and usage.attempts == attempts_before:
                usage.attempts += 1
            last_error = error
            if stats is not None:
                stats["attempts"] = attempts_used
                stats["retries"] = attempts_used - 1
                stats["duration_ms"] = max(0, round((time.monotonic() - started) * 1000))
                stats["model_name"] = _model_name_of(model)
            if attempt <= max_retries and _is_retryable_model_error(error):
                left = remaining() if remaining is not None else None
                if left is None or left > 0.1:
                    is_rate_limit = (
                        getattr(error, "status_code", None) == 429
                        or "RateLimit" in type(error).__name__
                    )
                    delay = 1.5 if is_rate_limit else 0.02
                    if left is not None:
                        delay = min(delay, left * 0.4)
                    await asyncio.sleep(delay)
                    continue
            raise
        if usage is not None and usage.attempts == attempts_before:
            usage.attempts += 1
        reported = getattr(response, "usage_metadata", None)
        input_tokens = None
        output_tokens = None
        if isinstance(reported, dict):
            input_tokens = reported.get("input_tokens")
            output_tokens = reported.get("output_tokens")
            if usage is not None and input_tokens is not None and output_tokens is not None:
                usage.responses_with_usage += 1
                usage.input_tokens += int(input_tokens)
                usage.output_tokens += int(output_tokens)
        outcome = ModelCallOutcome(
            response=response,
            attempts=attempts_used,
            retries=attempts_used - 1,
            duration_ms=max(0, round((time.monotonic() - started) * 1000)),
            input_tokens=int(input_tokens) if input_tokens is not None else None,
            output_tokens=int(output_tokens) if output_tokens is not None else None,
            model_name=_model_name_of(model, response),
        )
        if stats is not None:
            stats["attempts"] = outcome.attempts
            stats["retries"] = outcome.retries
            stats["duration_ms"] = outcome.duration_ms
            stats["input_tokens"] = outcome.input_tokens
            stats["output_tokens"] = outcome.output_tokens
            stats["model_name"] = outcome.model_name
        return outcome
    assert last_error is not None
    raise last_error


async def invoke_model(model, messages, *, remaining=None, max_retries: int = 1):
    outcome = await invoke_model_with_retry(
        model, messages, remaining=remaining, max_retries=max_retries,
    )
    return outcome.response


async def complete_json(
    model: BaseChatModel,
    *,
    system: str,
    user: str,
    schema: type[BaseModel],
    remaining: Callable[[], float] | None = None,
    max_retries: int = 1,
    stats: dict[str, Any] | None = None,
) -> BaseModel:
    outcome = await invoke_model_with_retry(
        model,
        [SystemMessage(system), HumanMessage(user)],
        remaining=remaining,
        max_retries=max_retries,
        stats=stats,
    )
    response = outcome.response
    content = response.content
    record_intent_call(
        system=system,
        user=user,
        content=content,
        model_name=outcome.model_name,
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        status="completed" if isinstance(content, str) else "invalid_output",
    )
    if not isinstance(content, str):
        raise ModelOutputError("模型内容必须是字符串。")
    try:
        payload = json.loads(content, parse_constant=_reject_constant)
    except ValueError:
        raise ModelOutputError("模型内容不是合法 JSON。") from None
    if not isinstance(payload, dict):
        raise ModelOutputError("模型 JSON 顶层必须是对象。")
    try:
        return schema.model_validate(payload)
    except ValidationError:
        raise ModelOutputError("模型 JSON 不符合输出字段约束。") from None
