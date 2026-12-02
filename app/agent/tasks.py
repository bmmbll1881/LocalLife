"""Supervisor handoff 使用的结构化任务契约。"""

from enum import Enum
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from app.agent.schemas import AgentModel


class AgentRole(str, Enum):
    SHOP_DISCOVERY = "shop_discovery"
    EVIDENCE = "evidence"
    VOUCHER = "voucher"
    VERIFICATION = "verification"


ROLE_DATA_KEYS = {
    AgentRole.SHOP_DISCOVERY: {"matched_type", "candidates"},
    AgentRole.EVIDENCE: {"evidence"},
    AgentRole.VOUCHER: {"vouchers", "expenses"},
    AgentRole.VERIFICATION: {"suggestions", "expenses"},
}


class TaskRequest(AgentModel):
    task_id: str = Field(min_length=1, max_length=64)
    role: AgentRole
    depth: int = Field(default=1, strict=True, ge=1, le=1)
    payload: dict[str, Any]


class TaskResult(AgentModel):
    task_id: str = Field(min_length=1, max_length=64)
    role: AgentRole
    status: Literal["ok", "needs_input", "failed"] = "ok"
    data: dict[str, Any] = Field(default_factory=dict)
    errors: list[dict[str, str]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    question: str | None = None
    missing: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_data_slice(self) -> Self:
        unexpected = self.data.keys() - ROLE_DATA_KEYS[self.role]
        if unexpected:
            raise ValueError(f"{self.role.value} 不允许写入切片：{sorted(unexpected)}")
        if any(not {"code", "scope", "message"} <= error.keys() for error in self.errors):
            raise ValueError("每条错误必须包含 code、scope 和 message")
        return self
