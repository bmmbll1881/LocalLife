"""OpenAI 兼容模型配置与严格 JSON 输出校验。"""

import json
import os
from contextvars import ContextVar
from dataclasses import dataclass

import httpx2
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError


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


class ModelOutputError(RuntimeError):
    """模型响应无法通过输出契约。"""


def build_chat_model(
    *,
    timeout: float = 20.0,
    http_client: httpx2.Client | None = None,
    http_async_client: httpx2.AsyncClient | None = None,
) -> BaseChatModel:
    model = os.getenv("LOCALLIFE_AGENT_MODEL", "").strip()
    key = os.getenv("LOCALLIFE_AGENT_API_KEY", "").strip()
    if not model or not key:
        raise ModelNotConfigured("请配置 LOCALLIFE_AGENT_MODEL 和 LOCALLIFE_AGENT_API_KEY。")
    options = {"base_url": url} if (url := os.getenv("LOCALLIFE_AGENT_BASE_URL", "").strip()) else {}
    return ChatOpenAI(
        model=model, api_key=key, temperature=0.0, max_retries=1,
        timeout=timeout, http_client=http_client,
        http_async_client=http_async_client, **options,
    )


def _reject_constant(value: str) -> None:
    raise ValueError("JSON 不允许非有限数值。")


async def complete_json(
    model: BaseChatModel, *, system: str, user: str, schema: type[BaseModel]
) -> BaseModel:
    usage = current_model_usage.get()
    if usage is not None:
        usage.calls += 1
    response = await model.ainvoke([SystemMessage(system), HumanMessage(user)])
    if usage is not None and (reported := response.usage_metadata) is not None:
        usage.responses_with_usage += 1
        usage.input_tokens += reported["input_tokens"]
        usage.output_tokens += reported["output_tokens"]
    if not isinstance(response.content, str):
        raise ModelOutputError("模型内容必须是字符串。")
    try:
        payload = json.loads(response.content, parse_constant=_reject_constant)
    except ValueError:
        raise ModelOutputError("模型内容不是合法 JSON。") from None
    if not isinstance(payload, dict):
        raise ModelOutputError("模型 JSON 顶层必须是对象。")
    try:
        return schema.model_validate(payload)
    except ValidationError:
        raise ModelOutputError("模型 JSON 不符合输出字段约束。") from None
