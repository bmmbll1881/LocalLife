"""决策工具输入；不接受模型提供的身份、Token 或服务地址。"""

from typing import Annotated

from pydantic import Field

from app.agent.schemas import AgentModel


PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class ListShopTypesInput(AgentModel):
    """分类列表没有业务输入参数。"""


class ShopToolInput(AgentModel):
    """指定真实商铺。"""

    shop_id: PositiveInt


class EvidenceToolInput(ShopToolInput):
    """指定商铺的一页证据。"""

    current: PositiveInt = 1


class SearchShopsInput(AgentModel):
    """按商铺名称片段或目录中的精确分类检索。"""

    keyword: str = Field(min_length=1, max_length=100)
    current: PositiveInt = 1
    budget_per_person_fen: int | None = Field(default=None, strict=True, ge=0, le=1_000_000_000)


class NearbyToolInput(AgentModel):
    """分类内的附近检索，只支持接口距离顺序。"""

    type_id: PositiveInt
    x: float = Field(strict=True, ge=-180, le=180)
    y: float = Field(
        strict=True,
        ge=-85.05112878,
        le=85.05112878,
    )
    radius: int = Field(strict=True, ge=1, le=50_000)
    current: PositiveInt = 1


class EstimateExpenseInput(ShopToolInput):
    """用户给定消费情景；金额统一为整数分。"""

    bill_amount: int = Field(
        strict=True,
        ge=0,
        le=1_000_000_000,
    )
    people: int = Field(strict=True, ge=1, le=1000)
    voucher_id: PositiveInt | None = None
    conditions_confirmed: bool = Field(
        default=False,
        strict=True,
        description="仅表示用户接受适用假设，不表示商户资格核验。",
    )
