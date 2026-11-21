"""将商铺检索响应转换为 Agent 内部候选模型。"""

from typing import Any

from pydantic import Field

from app.agent.schemas import AgentModel, ShopCandidate


class ShopSearchPage(AgentModel):
    """一页商铺候选；current 记录请求页码。"""

    current: int = Field(
        strict=True,
        ge=1,
    )
    items: list[ShopCandidate]


class ShopSearchResponseError(ValueError):
    """商铺查询失败，或响应结构不符合契约。"""


def parse_shop_search_response(
    payload: dict[str, Any],
    *,
    requested_current: int,
) -> ShopSearchPage:
    """校验检索响应，投影所需字段，不修改原响应。"""

    if (
        type(requested_current) is not int
        or requested_current < 1
    ):
        raise ValueError(
            "requested_current 必须是正整数"
        )

    if (
        not isinstance(payload, dict)
        or payload.get("success") is not True
    ):
        raise ShopSearchResponseError(
            "商铺查询未返回成功响应"
        )

    rows = payload.get("data")
    if not isinstance(rows, list):
        raise ShopSearchResponseError(
            "商铺查询 data 必须是列表"
        )

    items: list[ShopCandidate] = []
    seen: set[int] = set()

    for row in rows:
        if not isinstance(row, dict):
            raise ShopSearchResponseError(
                "商铺条目必须是 JSON 对象"
            )

        item = ShopCandidate(
            shop_id=row.get("id"),
            name=row.get("name"),
            type_id=row.get("typeId"),
            address=row.get("address"),
            distance_m=row.get("distance"),
            registered_price_per_person_yuan=row.get("avgPrice"),
        )

        if item.shop_id in seen:
            raise ShopSearchResponseError(
                "同一页出现重复商铺 ID"
            )

        seen.add(item.shop_id)
        items.append(item)

    return ShopSearchPage(
        current=requested_current,
        items=items,
    )
