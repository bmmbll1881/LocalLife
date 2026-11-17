"""将业务 API 返回的数据转换成 Agent 内部模型。"""

from typing import Any

from pydantic import Field

from app.agent.schemas import AgentModel, EvidenceItem


class EvidencePage(AgentModel):
    """一页经过校验的笔记证据及其限制说明。"""

    shop_id: int = Field(strict=True, gt=0)
    current: int = Field(strict=True, ge=1)
    items: list[EvidenceItem]
    limitations: list[str]


class EvidenceResponseError(ValueError):
    """证据接口返回失败，或返回数据不符合契约。"""


def _require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceResponseError(f"{name} 必须是 JSON 对象")

    return value


def _require_positive_int(value: Any, name: str) -> int:
    # bool 是 int 的子类，因此这里使用 type 做精确检查。
    if type(value) is not int or value <= 0:
        raise EvidenceResponseError(f"{name} 必须是正整数")

    return value


def parse_evidence_response(
    payload: dict[str, Any],
    *,
    expected_shop_id: int,
) -> EvidencePage:
    """解析完整 API 响应，并核对请求目标与证据来源。"""

    expected_shop_id = _require_positive_int(
        expected_shop_id,
        "expected_shop_id",
    )

    body = _require_object(payload, "响应")

    if body.get("success") is not True:
        raise EvidenceResponseError("证据接口未返回成功结果")

    data = _require_object(body.get("data"), "data")
    shop = _require_object(data.get("shop"), "data.shop")

    shop_id = _require_positive_int(
        shop.get("id"),
        "data.shop.id",
    )

    if shop_id != expected_shop_id:
        raise EvidenceResponseError("响应商铺与请求商铺不一致")

    raw_items = data.get("items")
    if not isinstance(raw_items, list):
        raise EvidenceResponseError("data.items 必须是列表")

    current = _require_positive_int(
        data.get("current"),
        "data.current",
    )

    limitations = data.get("limitations")
    if (
        not isinstance(limitations, list)
        or any(not isinstance(item, str) for item in limitations)
    ):
        raise EvidenceResponseError("data.limitations 必须是字符串列表")

    items = []

    for index, raw_item in enumerate(raw_items):
        name = f"data.items[{index}]"
        item = _require_object(raw_item, name)
        author = _require_object(item.get("author"), f"{name}.author")
        source = _require_object(item.get("source"), f"{name}.source")

        if source.get("kind") != "user_blog":
            raise EvidenceResponseError(f"{name} 的来源类型不受支持")

        if item.get("untrustedUserContent") is not True:
            raise EvidenceResponseError(f"{name} 缺少用户内容不可信标记")

        if item.get("merchantVerified") is not False:
            raise EvidenceResponseError(f"{name} 的商户核验标记不符合契约")

        evidence = EvidenceItem(
            source_id=item.get("id"),
            shop_id=shop_id,
            author_id=author.get("id"),
            title=item.get("title"),
            excerpt=item.get("excerpt"),
            source_updated_at=source.get("updatedAt"),
            untrusted_user_content=True,
            merchant_verified=False,
        )

        if source.get("reference") != evidence.source_reference:
            raise EvidenceResponseError(f"{name} 的来源标识与笔记 ID 不一致")

        if source.get("url") != evidence.source_url:
            raise EvidenceResponseError(f"{name} 的来源链接与笔记 ID 不一致")

        items.append(evidence)

    return EvidencePage(
        shop_id=shop_id,
        current=current,
        items=items,
        limitations=limitations,
    )