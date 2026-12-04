"""Agent 的需求与证据数据契约。"""

from datetime import datetime
from typing import Literal, Self
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, model_validator


def normalize_grounding(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).casefold().split())


class AgentModel(BaseModel):
    """Agent 数据模型的公共校验规则。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )


class DecisionRequest(AgentModel):
    """已经提取出的用户需求；未知信息保留为 None。"""

    people: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=1000,
        description="用餐人数；未知时不猜测",
    )

    budget_per_person_fen: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        le=1_000_000_000,
        description="人均预算上限，单位为人民币分",
    )

    longitude: float | None = Field(
        default=None,
        strict=True,
        ge=-180,
        le=180,
        description="经度，对应现有商铺 API 的 x",
    )

    latitude: float | None = Field(
        default=None,
        strict=True,
        ge=-85.05112878,
        le=85.05112878,
        description="纬度，对应现有商铺 API 的 y",
    )

    radius_m: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=50_000,
        description="搜索半径，单位米；未确认时保持未知",
    )

    preference_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=1000,
        description="用户表达的偏好原文；不代表已经匹配商铺分类",
    )
    search_keyword: str | None = Field(
        default=None,
        max_length=100,
        exclude_if=lambda value: value is None,
        description="检索词；空串表示原话中未明确提取，省略时沿用结构化偏好",
    )

    @model_validator(mode="after")
    def validate_coordinates(self: Self) -> Self:
        """验证经度和纬度同时存在或同时不存在。"""
        if (self.longitude is not None) != (self.latitude is not None):
            raise ValueError("经度和纬度必须同时存在或同时不存在")
        if self.search_keyword is not None and (
            self.preference_text is None
            or (self.search_keyword and (
                not normalize_grounding(self.search_keyword)
                or normalize_grounding(self.search_keyword) not in normalize_grounding(self.preference_text)
            ))
        ):
            raise ValueError("检索词必须来自偏好原话")

        return self

    @property
    def total_budget_fen(self: Self) -> int | None:
        """根据人数和人均预算计算的总预算。"""
        if self.people is None or self.budget_per_person_fen is None:
            return None
        return self.people * self.budget_per_person_fen

class EvidenceItem(AgentModel):
    """从业务 API 整理出的用户笔记证据。"""

    source_kind: Literal["user_blog"] = "user_blog"

    source_id: int = Field(
        strict=True,
        gt=0,
        description="真实笔记 ID",
    )

    shop_id: int = Field(
        strict=True,
        gt=0,
        description="笔记关联的真实商铺 ID",
    )

    author_id: int = Field(
        strict=True,
        gt=0,
        description="笔记作者 ID",
    )

    title: str = Field(
        min_length=1,
        max_length=255,
    )

    excerpt: str = Field(
        max_length=600,
        description="业务证据 API 返回的笔记摘录；允许为空",
    )

    source_updated_at: datetime | None = Field(
        default=None,
        description="来源记录的更新时间；未知时保持为空",
    )

    untrusted_user_content: Literal[True] = True # 可以缺失，但只要有就必须是 True
    merchant_verified: Literal[False] = False

    @property
    def source_reference(self) -> str:
        return f"blog:{self.source_id}"

    @property
    def source_url(self) -> str:
        return f"/blog-detail.html?id={self.source_id}"

class ShopCandidate(AgentModel):
    """从业务 API 获取的商铺候选，不包含推荐结论。"""

    shop_id: int = Field(
        strict=True,
        gt=0,
    )

    name: str = Field(
        min_length=1,
        max_length=255,
    )

    type_id: int = Field(
        strict=True,
        gt=0,
    )

    address: str = Field(
        min_length=1,
        max_length=1024,
    )

    distance_m: float | None = Field(
        default=None,
        strict=True,
        ge=0,
        description="接口返回的距离，单位米；未提供时保持未知",
    )

    registered_price_per_person_yuan: int | None = Field(default=None, strict=True, ge=0)
    score: int | None = Field(default=None, strict=True, ge=0, exclude=True)
