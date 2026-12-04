"""分类、附近商铺、优惠资料和费用情景的响应校验。"""

from copy import deepcopy
from datetime import datetime

from app.agent.decision_inputs import (
    EstimateExpenseInput,
    NearbyToolInput,
)
from app.agent.shop_adapters import parse_shop_search_response


NEARBY_LIMITATIONS = [
    "带坐标时 sortBy 被后端忽略；本工具不发送 sortBy，只保留距离升序。",
    "不在当前页重排，也不将分页结果称为全局评分或优惠排序。",
    "current 记录请求页码，接口未返回总数或可核对的页码。",
]

VOUCHER_LIMITATIONS = [
    "优惠资料和适用资格未经商户核验，不代表已持有或保证可用。",
]

VALIDITIES = {
    "within_window",
    "expired",
    "upcoming",
    "unknown",
    "unlisted",
}


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} 必须是对象")
    return value


def _integer(value, label, minimum=None):
    if type(value) is not int:
        raise ValueError(f"{label} 必须是整数")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} 小于允许值")
    return value


def _text(value, label, allow_empty=False):
    if not isinstance(value, str):
        raise ValueError(f"{label} 必须是字符串")
    if not allow_empty and not value.strip():
        raise ValueError(f"{label} 不得为空")
    return value


def _strings(value, label):
    if not isinstance(value, list):
        raise ValueError(f"{label} 必须是字符串列表")
    if any(not isinstance(item, str) for item in value):
        raise ValueError(f"{label} 必须是字符串列表")
    return list(value)


def _timestamp(value, label):
    if value is None:
        return None
    _text(value, label)
    datetime.fromisoformat(value)
    return value


def _data(payload, expected_type):
    body = _object(payload, "响应")
    if body.get("success") is not True:
        raise ValueError("接口没有返回成功响应")
    data = body.get("data")
    if not isinstance(data, expected_type):
        raise ValueError("接口 data 类型不符合契约")
    return data


def _unique(items, key):
    values = [item[key] for item in items]
    if len(values) != len(set(values)):
        raise ValueError(f"响应出现重复 {key}")


def parse_shop_types_response(payload):
    rows = _data(payload, list)
    items = []

    for raw in rows:
        row = _object(raw, "分类")
        icon = row.get("icon")
        order = row.get("sort")

        if icon is not None:
            _text(icon, "分类 icon", allow_empty=True)
        if order is not None:
            _integer(order, "分类 sort", minimum=0)

        items.append({
            "type_id": _integer(row.get("id"), "分类 id", minimum=1),
            "name": _text(row.get("name"), "分类 name"),
            "icon": icon,
            "sort": order,
        })

    _unique(items, "type_id")
    return {
        "items": items,
        "source": {"url": "/api/shop-type/list"},
        "limitations": [
            "分类来自业务接口，不代表已完成自然语言偏好匹配。",
        ],
    }


def parse_nearby_response(payload, *, request: NearbyToolInput):
    page = parse_shop_search_response(
        payload,
        requested_current=request.current,
    )
    previous_distance = None

    for item in page.items:
        if item.type_id != request.type_id:
            raise ValueError("附近检索返回了其他分类的商铺")
        if item.distance_m is None:
            raise ValueError("附近商铺缺少距离")
        if item.distance_m > request.radius:
            raise ValueError("附近商铺超出请求半径")
        if (
            previous_distance is not None
            and item.distance_m < previous_distance
        ):
            raise ValueError("附近响应没有保持距离升序")
        previous_distance = item.distance_m

    return {
        "type_id": request.type_id,
        "x": request.x,
        "y": request.y,
        "radius": request.radius,
        "current": request.current,
        "ordering": "distance_asc",
        "items": [
            item.model_dump(mode="json")
            for item in page.items
        ],
        **({"page_size": page.page_size} if page.page_size is not None else {}),
        **({"total": page.total} if page.total is not None else {}),
        **({"has_more": page.has_more} if page.has_more is not None else {}),
        "limitations": list(NEARBY_LIMITATIONS),
    }


def _voucher(raw, *, shop_id):
    row = _object(raw, "优惠资料")
    voucher_id = _integer(row.get("id"), "优惠 id", minimum=1)
    actual_shop = _integer(
        row.get("shopId"),
        "优惠 shopId",
        minimum=1,
    )
    if actual_shop != shop_id:
        raise ValueError("优惠资料所属商铺与请求商铺不一致")

    validity = row.get("validity")
    if validity not in VALIDITIES:
        raise ValueError("优惠 validity 不合法")
    if row.get("eligibility") != "unverified":
        raise ValueError("优惠资格必须保持未核验")
    if row.get("currencyUnit") != "CNY_FEN":
        raise ValueError("优惠金额单位必须是 CNY_FEN")

    status = _integer(row.get("status"), "优惠 status", minimum=1)
    if status not in {1, 2, 3}:
        raise ValueError("优惠 status 不合法")

    source = _object(row.get("source"), "优惠 source")
    if source.get("kind") != "voucher":
        raise ValueError("优惠来源类型错误")
    if (
        _integer(source.get("id"), "source.id", minimum=1)
        != voucher_id
    ):
        raise ValueError("优惠来源 ID 不一致")
    if source.get("reference") != f"voucher:{voucher_id}":
        raise ValueError("优惠来源引用不一致")
    if source.get("url") != f"/shop-detail.html?id={shop_id}":
        raise ValueError("优惠来源链接不一致")
    _timestamp(source.get("updatedAt"), "source.updatedAt")

    rules = row.get("rules")
    subtitle = row.get("subTitle")
    if rules is not None:
        _text(rules, "优惠 rules", allow_empty=True)
    if subtitle is not None:
        _text(subtitle, "优惠 subTitle", allow_empty=True)

    limitations = _strings(
        row.get("limitations"),
        "优惠 limitations",
    )
    if validity == "unknown":
        limitations.append("优惠有效期未知，尚未确认当前可用。")
    elif validity in {"expired", "upcoming", "unlisted"}:
        limitations.append("该优惠当前不可计入可用优惠。")

    return {
        "voucher_id": voucher_id,
        "shop_id": actual_shop,
        "title": _text(
            row.get("title"),
            "优惠 title",
            allow_empty=True,
        ),
        "sub_title": subtitle,
        "rules": rules,
        "pay_value": _integer(
            row.get("payValue"),
            "优惠 payValue",
            minimum=0,
        ),
        "actual_value": _integer(
            row.get("actualValue"),
            "优惠 actualValue",
            minimum=0,
        ),
        "status": status,
        "begin_time": _timestamp(
            row.get("beginTime"),
            "优惠 beginTime",
        ),
        "end_time": _timestamp(
            row.get("endTime"),
            "优惠 endTime",
        ),
        "validity": validity,
        "eligibility": "unverified",
        "currency_unit": "CNY_FEN",
        "source": deepcopy(source),
        "limitations": list(dict.fromkeys(limitations)),
    }


def parse_vouchers_response(payload, *, shop_id):
    rows = _data(payload, list)
    items = [_voucher(row, shop_id=shop_id) for row in rows]
    _unique(items, "voucher_id")
    return voucher_page(shop_id, items)


def voucher_page(shop_id, items):
    limitations = list(VOUCHER_LIMITATIONS)
    for item in items:
        limitations.extend(item["limitations"])

    return {
        "shop_id": shop_id,
        "items": items,
        "limitations": list(dict.fromkeys(limitations)),
    }


EXPENSE_BILL_LIMITATION = "原始消费额由用户给定，不是从预算上限推断的实际价格。"
EXPENSE_CONFIRMATION_LIMITATION = "conditions_confirmed 只表示用户接受假设，不表示资格核验。"
EXPENSE_UNKNOWN_VALIDITY_LIMITATION = "有效期未知，金额仅为满足用户假设时的情景，不代表当前可用。"


def single_voucher_total(bill: int, voucher: dict) -> int:
    return max(bill - voucher["actual_value"], 0) + voucher["pay_value"]


def parse_expense_response(
    payload,
    *,
    request: EstimateExpenseInput,
):
    row = _data(payload, dict)

    bill = _integer(row.get("billAmount"), "billAmount", minimum=0)
    people = _integer(row.get("people"), "people", minimum=1)
    if bill != request.bill_amount or people != request.people:
        raise ValueError("费用响应与请求金额或人数不一致")
    if row.get("currencyUnit") != "CNY_FEN":
        raise ValueError("费用单位必须是 CNY_FEN")
    if row.get("transactionPerformed") is not False:
        raise ValueError("费用工具不得执行交易")
    if row.get("perPersonRounding") != "ceil_one_cent":
        raise ValueError("人均舍入规则不符合契约")

    assumptions = _strings(row.get("assumptions"), "assumptions")
    amounts = []
    for key, minimum in (
        ("estimatedAmount", 0),
        ("perPersonAmount", 0),
        ("savings", None),
    ):
        value = row.get(key)
        if value is not None:
            _integer(value, key, minimum=minimum)
        amounts.append(value)

    source_assessment = row.get("assessment")
    voucher = None
    limitations = [EXPENSE_BILL_LIMITATION]

    if request.voucher_id is None:
        if row.get("voucher") is not None:
            raise ValueError("无券请求却返回了优惠资料")
        expected_assessment = "baseline"
        expected_amount = bill
    else:
        voucher = _voucher(
            row.get("voucher"),
            shop_id=request.shop_id,
        )
        if voucher["voucher_id"] != request.voucher_id:
            raise ValueError("费用响应返回了其他优惠券")

        limitations.extend(voucher["limitations"])
        validity = voucher["validity"]
        if validity in {"expired", "upcoming", "unlisted"}:
            expected_assessment = "unavailable"
            expected_amount = None
        elif not request.conditions_confirmed:
            expected_assessment = "requires_conditions"
            expected_amount = None
        else:
            expected_assessment = "conditional_scenario"
            expected_amount = single_voucher_total(bill, voucher)

        if row.get("eligibility", "unverified") != "unverified":
            raise ValueError("费用响应不得宣称资格已核验")

    if source_assessment != expected_assessment:
        raise ValueError("费用 assessment 与券状态或确认条件不一致")

    if expected_amount is None:
        expected_amounts = [None, None, None]
    else:
        expected_amounts = [
            expected_amount,
            (expected_amount + people - 1) // people,
            bill - expected_amount,
        ]

    if amounts != expected_amounts:
        raise ValueError("费用响应金额或向上取整结果不符合确定性公式")

    message = row.get("message")
    if message is not None:
        _text(message, "message", allow_empty=True)

    validity_unknown = (
        voucher is not None and voucher["validity"] == "unknown"
    )
    if validity_unknown:
        limitations.append(EXPENSE_UNKNOWN_VALIDITY_LIMITATION)

    if voucher is not None:
        limitations.append(EXPENSE_CONFIRMATION_LIMITATION)

    return {
        "shop_id": request.shop_id,
        "bill_amount": bill,
        "people": people,
        "currency_unit": "CNY_FEN",
        "assessment": source_assessment,
        "validity_unknown": validity_unknown,
        "estimated_amount": amounts[0],
        "per_person_amount": amounts[1],
        "savings": amounts[2],
        "per_person_rounding": "ceil_one_cent",
        "transaction_performed": False,
        "eligibility": "unverified",
        "conditions_confirmed": request.conditions_confirmed,
        "voucher": voucher,
        "assumptions": assumptions,
        "message": message,
        "limitations": list(dict.fromkeys(limitations)),
    }
