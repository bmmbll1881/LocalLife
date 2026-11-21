"""OpenAI 兼容模型配置与严格 JSON 输出校验。"""

import json
import os

import httpx2
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError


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
    response = await model.ainvoke([SystemMessage(system), HumanMessage(user)])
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
