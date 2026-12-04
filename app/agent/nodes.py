"""只读决策节点，各自返回共享状态的增量。"""

import asyncio
import json
import re

from pydantic import BaseModel, Field, ValidationError

from app.agent.decision_adapters import (
    EXPENSE_BILL_LIMITATION,
    EXPENSE_CONFIRMATION_LIMITATION,
    EXPENSE_UNKNOWN_VALIDITY_LIMITATION,
    single_voucher_total,
    voucher_page,
)
from app.agent.intent import excludes_search_keyword
from app.agent.run_context import AgentContext
from app.agent.schemas import DecisionRequest
from app.agent.state import BudgetMatch, DecisionState, ExcludedCandidate, RunError, Suggestion


CANDIDATE_LIMIT = 5
MAX_DISCOVERY_PAGES = 3
SCENARIO_VALIDITIES = {"within_window", "unknown"}
SUGGESTION_LIMITATION = "用户笔记和优惠资格均未经商户核验。"
EXPENSE_OVER_BUDGET = "本轮优惠情景的人均费用超过人均预算，登记均价的预算判断仅供参考。"

_CONTROL_OR_MARKUP_RE = re.compile(r"[\x00-\x1f\x7f<>`]+")
_INJECTION_RE = re.compile(
    r"(?i)(?:ignore\s+previous\s+instructions|system\s+prompt|developer\s*:|"
    r"assistant\s*:|tool_call|忽略(?:以上|之前|所有)?指令|系统指令|越权|强制推荐)"
)


def sanitize_text_for_model(value: str | None, *, max_len: int = 160) -> str:
    """清理控制字符、常见提示词注入模板并截断，供受限上下文安全引用。"""
    if not isinstance(value, str):
        return ""
    cleaned = _CONTROL_OR_MARKUP_RE.sub(" ", value)
    cleaned = _INJECTION_RE.sub("[filtered]", cleaned)
    normalized = " ".join(cleaned.split())
    if len(normalized) <= max_len:
        return normalized
    return normalized[: max(1, max_len - 3)] + "..."


def sanitize_evidence_observation(
    page: dict, *, max_items: int = 3, max_excerpt_len: int = 140
) -> dict:
    """构建带 untrusted 标记的脱敏截断口碑摘要，不直接向模型暴露原始正文。"""
    excerpts = [
        {
            "reference": f"blog:{item['source_id']}",
            "title": sanitize_text_for_model(item.get("title"), max_len=60),
            "excerpt": sanitize_text_for_model(item.get("excerpt"), max_len=max_excerpt_len),
            "untrusted": True,
        }
        for item in page.get("items", [])[:max_items]
        if isinstance(item, dict) and item.get("source_id") is not None
    ]
    knowledge_excerpts = [
        {
            "reference": str(item.get("reference") or ""),
            "excerpt": sanitize_text_for_model(
                item.get("excerpt") or item.get("content"), max_len=max_excerpt_len
            ),
            "untrusted": True,
        }
        for item in page.get("knowledge", {}).get("citations", [])[:2]
        if isinstance(item, dict) and item.get("reference")
    ]
    payload = {
        "shop_id": page["shop_id"],
        "available": True,
        "untrusted_user_content": True,
        "merchant_verified": False,
        "citation_count": len(_evidence_references(page)),
        "references": _evidence_references(page),
        "excerpts": excerpts,
    }
    if knowledge_excerpts:
        payload["knowledge_excerpts"] = knowledge_excerpts
    return payload


def sanitize_voucher_observation(page: dict) -> dict:
    scenario = _scenario_vouchers(page)
    return {
        "shop_id": page["shop_id"],
        "available": True,
        "merchant_verified": False,
        "scenario_voucher_count": len(scenario),
        "vouchers": [
            {
                "voucher_id": item["voucher_id"],
                "title": sanitize_text_for_model(item.get("title"), max_len=60),
                "pay_value": item.get("pay_value"),
                "actual_value": item.get("actual_value"),
                "validity": item.get("validity"),
            }
            for item in scenario[:5]
        ],
    }


def sanitize_expense_observation(expense: dict | None, *, shop_id: int | None = None) -> dict:
    if not isinstance(expense, dict):
        return {"shop_id": shop_id, "available": False}
    voucher = expense.get("voucher")
    return {
        "shop_id": expense["shop_id"],
        "available": True,
        "per_person_amount_fen": expense.get("per_person_amount"),
        "estimated_amount_fen": expense.get("estimated_amount"),
        "savings_fen": expense.get("savings"),
        "voucher_id": voucher.get("voucher_id") if isinstance(voucher, dict) else None,
        "validity_unknown": expense.get("validity_unknown"),
        "conditions_confirmed": expense.get("conditions_confirmed"),
        "assessment": expense.get("assessment"),
    }


class _ModelRecommendationItem(BaseModel):
    shop_id: int = Field(strict=True, gt=0)
    reason: str | None = Field(default=None, max_length=300)
    citations: list[str] | None = Field(default=None, max_length=20)


class _ModelExcludedItem(BaseModel):
    shop_id: int = Field(strict=True, gt=0)
    reason: str = Field(min_length=1, max_length=300)


class ModelFinalJudgment(BaseModel):
    recommendations: list[_ModelRecommendationItem] = Field(default_factory=list, max_length=10)
    excluded: list[_ModelExcludedItem] = Field(default_factory=list, max_length=10)


def _extract_model_judgment(content: object) -> tuple[ModelFinalJudgment | None, str | None]:
    if not isinstance(content, str):
        return None, None
    text = content.strip()
    if not text:
        return None, None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    if not text.startswith("{"):
        return None, None
    try:
        payload = json.loads(text)
    except ValueError:
        return None, "模型最终总结不是有效 JSON，已回退服务端默认排序与建议。"
    if not isinstance(payload, dict):
        return None, "模型最终总结结构无效，已回退服务端默认排序与建议。"
    try:
        return ModelFinalJudgment.model_validate(payload), None
    except ValidationError:
        return None, "模型最终总结字段未通过校验，已回退服务端默认排序与建议。"


def apply_model_judgment(state: DecisionState, content: object) -> dict:
    """结合模型最终推荐顺序与理由构造候选草稿；解析失败时安全回退服务端默认结果。"""
    judgment, warning = _extract_model_judgment(content)
    evidence = {page["shop_id"]: page for page in state.get("evidence", [])}
    vouchers = {page["shop_id"]: page for page in state.get("vouchers", [])}
    expenses = {item["shop_id"]: item for item in state.get("expenses", [])}
    eligible = _eligible_candidates(state)
    valid_expenses = {
        shop_id: expense for shop_id, expense in expenses.items()
        if shop_id in eligible and _expense_is_valid(expense, shop_id, vouchers.get(shop_id, {}), state)
    }
    expected_list = _suggestions(
        eligible.values(),
        evidence,
        vouchers,
        valid_expenses,
        state.get("errors", []),
        has_bill=state.get("bill_amount_fen") is not None,
    )
    expected = {item["shop_id"]: item for item in expected_list}
    if judgment is None or (not judgment.recommendations and not judgment.excluded):
        update: dict = {
            "suggestions": expected_list,
            "excluded_candidates": [],
            "model_ranked": False,
        }
        if warning:
            update["limitations"] = [warning]
        return update

    draft_suggestions: list[Suggestion] = []
    seen_recommended: set[int] = set()
    for item in judgment.recommendations:
        if item.shop_id in seen_recommended:
            continue
        seen_recommended.add(item.shop_id)
        base = expected.get(item.shop_id)
        reason = sanitize_text_for_model(item.reason, max_len=160) or None
        if base is not None:
            draft = base | {"recommendation_reason": reason}
            if item.citations is not None:
                draft["citations"] = item.citations
            draft_suggestions.append(draft)
        else:
            # 保留越权或不存在的 shop_id 给 verify 显式拦截并记录 verify_failed。
            draft_suggestions.append({
                "shop_id": item.shop_id,
                "name": "",
                "address": "",
                "distance_m": None,
                "budget_match": {},
                "citations": item.citations if item.citations is not None else [],
                "voucher_ids": [],
                "expense": None,
                "limitations": [],
                "recommendation_reason": reason,
            })

    excluded: list[ExcludedCandidate] = []
    seen_excluded: set[int] = set()
    for item in judgment.excluded:
        if item.shop_id in seen_excluded or item.shop_id in seen_recommended:
            continue
        if item.shop_id not in eligible:
            continue
        seen_excluded.add(item.shop_id)
        reason = sanitize_text_for_model(item.reason, max_len=160)
        excluded.append({
            "shop_id": item.shop_id,
            "name": eligible[item.shop_id]["name"],
            "reason": reason or "模型结合本轮条件与口碑摘要暂未优先推荐。",
        })

    if judgment.recommendations or judgment.excluded:
        for shop_id, shop in eligible.items():
            if shop_id not in seen_recommended and shop_id not in seen_excluded:
                seen_excluded.add(shop_id)
                excluded.append({
                    "shop_id": shop_id,
                    "name": shop["name"],
                    "reason": "模型综合评估后未列入本轮优先推荐。",
                })

    limitations: list[str] = []
    if not draft_suggestions and excluded:
        limitations.append("模型综合本轮条件与口碑摘要后暂未推荐候选商铺，未推荐原因与完整候选列表仍可查看。")
    return {
        "suggestions": draft_suggestions,
        "excluded_candidates": excluded,
        "model_ranked": True,
        **({"limitations": limitations} if limitations else {}),
    }


def _ask(missing: list[str], question: str) -> dict:
    return {"status": "needs_input", "missing": missing, "question": question}


def _tool_error(name: str, result: dict, shop_id: int | None = None) -> RunError:
    return {
        "code": "tool_error",
        "scope": name if shop_id is None else f"{name}:shop:{shop_id}",
        "message": f"业务工具调用失败（{result['error']['code']}）。",
    }


async def check_conditions(state: DecisionState, context: AgentContext) -> dict:
    request = DecisionRequest.model_validate(state["request"])
    labels = {"people": "用餐人数", "preference_text": "想找的商铺类型或名称"}
    missing = [key for key in labels if getattr(request, key) is None]
    if missing:
        fields = "、".join(labels[key] for key in missing)
        return _ask(missing, f"请告诉我你的{fields}。")
    if request.search_keyword == "" or excludes_search_keyword(request.preference_text, request.search_keyword):
        return _ask(["preference_text"], "请提供想找的具体商铺类型或名称。")
    limitations = []
    if request.longitude is None:
        limitations.append("本轮未提供位置，未按距离筛选。")
    return {"status": "running", "missing": [], "limitations": limitations}


def _ask_category(items: list[dict]) -> dict:
    names = "、".join(item["name"] for item in items[:10])
    reference = f"参考分类有 {names}。" if names else "接口暂未返回参考分类。"
    return _ask(["category"], f"分类里没有匹配项。{reference}你想找哪类商铺？")


def _budget_match(shop: dict, budget: int | None) -> BudgetMatch:
    yuan = shop.get("registered_price_per_person_yuan")
    price = None if yuan is None else yuan * 100
    if budget is None:
        status, reason = "no_budget", "本轮没有人均预算上限。"
    elif price is None:
        status, reason = "price_unknown", "商铺资料缺少登记人均价，预算匹配待确认。"
    elif price > budget:
        status, reason = "over_budget", "登记人均价高于本轮人均预算。"
    else:
        status, reason = "within_budget", "登记人均价在本轮人均预算以内。"
    shop_id = shop["shop_id"]
    return {
        "status": status,
        "budget_per_person_fen": budget,
        "registered_price_per_person_fen": price,
        "source": {"reference": f"shop:{shop_id}", "url": f"/shop-detail.html?id={shop_id}", "field": "avgPrice"},
        "reason": reason,
    }


async def discover_shops(state: DecisionState, context: AgentContext) -> dict:
    request = state["request"]
    budget = request["budget_per_person_fen"]
    if request["longitude"] is None:
        name = "search_shops"
        keyword = request.get("search_keyword") or request["preference_text"]
        if len(keyword) > 100:
            return _ask(["preference_text"], "请提供不超过 100 字的商铺名称关键词。")
        arguments = {"keyword": keyword}
        if budget is not None:
            arguments["budget_per_person_fen"] = budget
    else:
        if request["radius_m"] is None:
            return _ask(["radius_m"], "你希望在当前位置周围多少米内查找？")
        name = "search_nearby_shops"
        arguments = {
            "type_id": state["matched_type"]["type_id"],
            "x": request["longitude"],
            "y": request["latitude"],
            "radius": request["radius_m"],
        }
    result = await context.call_tool(name, **arguments)
    if not result["success"]:
        return {"status": "failed", "errors": [_tool_error(name, result)]}
    items = result["data"]["items"]
    scores = dict(result["data"].get("scores") or {})
    candidates = [shop | {"budget_match": _budget_match(shop, budget)} for shop in items]
    limitations = list(result["data"]["limitations"])
    errors = []
    limit = getattr(getattr(context, "budget", None), "candidate_limit", CANDIDATE_LIMIT)
    page_size = result["data"].get("page_size") or (5 if name == "search_nearby_shops" else 10)
    raw_has_more = result["data"].get("has_more")
    may_have_more = raw_has_more if isinstance(raw_has_more, bool) else len(items) >= page_size

    def _qualified_count(rows: list[dict]) -> int:
        return sum(1 for row in rows if row["budget_match"]["status"] in ("within_budget", "no_budget"))

    page = 2
    while (
        may_have_more
        and page <= MAX_DISCOVERY_PAGES
        and _qualified_count(candidates) < limit
        and context.tool_calls < context.budget.max_tool_calls
    ):
        next_page = await context.call_tool(name, **arguments, current=page)
        if next_page["success"]:
            seen = {shop["shop_id"] for shop in candidates}
            more = next_page["data"]["items"]
            scores.update(next_page["data"].get("scores") or {})
            candidates.extend(
                shop | {"budget_match": _budget_match(shop, budget)}
                for shop in more if shop["shop_id"] not in seen
            )
            next_has_more = next_page["data"].get("has_more")
            may_have_more = next_has_more if isinstance(next_has_more, bool) else len(more) >= page_size
            page += 1
        else:
            errors.append(_tool_error(name, next_page))
            limitations.append(
                "附近检索的下一页读取失败，本轮只使用已返回的商铺。"
                if name == "search_nearby_shops"
                else "商铺检索的下一页读取失败，本轮只使用已返回的商铺。"
            )
            break

    screened = len(candidates)
    if screened > limit:
        # 先按预算资格、再按距离或评分排序，避免超预算或低相关商铺占满名额。
        def _sort_key(shop: dict):
            status_val = shop["budget_match"]["status"]
            tier = 0 if status_val in ("within_budget", "no_budget") else (1 if status_val == "price_unknown" else 2)
            if name == "search_nearby_shops":
                dist = shop.get("distance_m")
                return (tier, dist if dist is not None else float("inf"), shop["shop_id"])
            score = scores.get(shop["shop_id"], shop.get("score"))
            price = shop["budget_match"]["registered_price_per_person_fen"]
            return (tier, -(score if isinstance(score, int) else 0), price if price is not None else float("inf"), shop["shop_id"])

        candidates.sort(key=_sort_key)
        candidates = candidates[:limit]
        limitations.append(f"已筛查 {screened} 家商铺，最多深入评估 {limit} 家。")
    if may_have_more:
        limitations.append("本轮筛查范围有限，未读取的结果中可能还有符合条件的商铺。")
    matched_type_update = {}
    if name == "search_shops" and state.get("matched_type") is None and result["data"].get("matched_type"):
        matched_type_update["matched_type"] = result["data"]["matched_type"] | {
            "match": result["data"].get("match", "category"),
        }
    if not candidates:
        detail = "，未放宽半径" if name == "search_nearby_shops" else ""
        limitations.append(f"没有找到商铺，未放宽条件{detail}。")
        return {"status": "completed", "candidates": [], "limitations": limitations, **matched_type_update}
    limitations.append("登记人均价仅供预算参考，实际费用以商铺为准。")
    if all(shop["budget_match"]["status"] == "over_budget" for shop in candidates):
        limitations.append("本轮候选商铺的登记人均价均超过预算，已跳过优惠评估。")
    if any(shop["budget_match"]["status"] == "price_unknown" for shop in candidates):
        limitations.append("缺少登记人均价的商铺作为待确认备选。")
    return {
        "candidates": candidates,
        "limitations": limitations,
        **matched_type_update,
        **({"errors": errors} if errors else {}),
    }


async def _call_for_shops(context, name, arguments):
    tasks = [
        asyncio.create_task(context.call_tool(name, **item)) for item in arguments
    ]
    try:
        results = await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    data, errors = [], []
    for item, result in zip(arguments, results, strict=True):
        if result["success"]:
            data.append(result["data"])
        else:
            errors.append(_tool_error(name, result, item["shop_id"]))
    return data, errors


async def collect_evidence(state: DecisionState, context: AgentContext) -> dict:
    arguments = [{"shop_id": shop["shop_id"]} for shop in state["candidates"]]
    evidence, errors = await _call_for_shops(context, "get_shop_evidence", arguments)
    return {"evidence": evidence, "errors": errors}


async def evaluate_vouchers(state: DecisionState, context: AgentContext) -> dict:
    arguments = [{"shop_id": shop_id} for shop_id in _eligible_candidates(state)]
    vouchers, errors = await _call_for_shops(context, "list_vouchers", arguments)
    return {"vouchers": vouchers, "errors": errors}


def _eligible_candidates(state):
    return {shop["shop_id"]: shop for shop in state.get("candidates", [])
            if shop["budget_match"]["status"] != "over_budget"}


def _scenario_vouchers(page):
    return [item for item in page.get("items", [])
            if item["status"] == 1 and item["validity"] in SCENARIO_VALIDITIES]


def _best_voucher(page, bill_amount):
    return min(
        _scenario_vouchers(page),
        key=lambda item: (single_voucher_total(bill_amount, item),
                          item["validity"] == "unknown", item["voucher_id"]),
        default=None,
    )


async def estimate_expenses(state: DecisionState, context: AgentContext) -> dict:
    bill_amount = state.get("bill_amount_fen")
    if bill_amount is None:
        return {
            "limitations": [
                "未提供实际消费额，不估算优惠后金额，也不拿人均预算当消费额。"
            ]
        }
    eligible = _eligible_candidates(state)
    selected = {
        page["shop_id"]: voucher
        for page in state["vouchers"]
        if page["shop_id"] in eligible and (voucher := _best_voucher(page, bill_amount)) is not None
    }
    arguments = [
        {
            "shop_id": shop_id,
            "bill_amount": bill_amount,
            "people": state["request"]["people"],
            "voucher_id": voucher["voucher_id"],
            "conditions_confirmed": state.get("conditions_confirmed", False),
        }
        for shop_id, voucher in selected.items()
    ]
    expenses, errors = await _call_for_shops(context, "estimate_expense", arguments)
    accepted = []
    changed = {}
    for expense in expenses:
        shop_id = expense["shop_id"]
        voucher = expense.get("voucher")
        if voucher == selected[shop_id]:
            accepted.append(expense)
        else:
            changed[shop_id] = voucher
            errors.append({
                "code": "voucher_snapshot_changed", "scope": f"estimate_expense:shop:{shop_id}",
                "message": "试算时优惠资料已变化，本轮不提供该店费用结论。",
            })
    vouchers = [
        voucher_page(page["shop_id"], [
            changed[page["shop_id"]] if item == selected[page["shop_id"]] else item
            for item in page["items"]
        ])
        if page["shop_id"] in changed and changed[page["shop_id"]] is not None else page
        for page in state["vouchers"]
    ]
    return {
        "expenses": accepted,
        "vouchers": vouchers,
        "errors": errors,
        "limitations": ["每店按当前账单选预计总额最低的一张券试算，单券使用、不叠加、不找零。"]
        if selected else [],
    }


def _suggestions(candidates, evidence, vouchers, expenses, errors, *, has_bill: bool) -> list[Suggestion]:
    suggestions = []
    failed_scopes = {error["scope"] for error in errors}
    for shop in candidates:
        shop_id = shop["shop_id"]
        evidence_page = evidence.get(shop_id, {})
        voucher_page = vouchers.get(shop_id, {})
        expense = expenses.get(shop_id)
        citations = _evidence_references(evidence_page)
        limitations = [
            SUGGESTION_LIMITATION,
            *evidence_page.get("limitations", []),
            *evidence_page.get("knowledge", {}).get("limitations", []),
            *voucher_page.get("limitations", []),
        ]
        if shop_id not in evidence:
            limitations.append("该店口碑取证失败，本轮未取得口碑资料。"
                               if f"get_shop_evidence:shop:{shop_id}" in failed_scopes
                               else "本轮未查询该店口碑。")
        elif not citations:
            limitations.append("本轮无证据可引用。")
        scenario_vouchers = _scenario_vouchers(voucher_page)
        if shop_id not in vouchers:
            limitations.append("该店优惠资料读取失败，本轮未取得优惠资料。"
                               if f"list_vouchers:shop:{shop_id}" in failed_scopes
                               else "本轮未查询该店优惠。")
        elif not voucher_page["items"]:
            limitations.append("该店优惠列表为空，本轮没有优惠可试算。")
        elif not scenario_vouchers:
            limitations.append("该店当前没有可参与条件试算的优惠。")
        if f"estimate_expense:shop:{shop_id}" in failed_scopes:
            limitations.append("该店优惠试算失败，本轮无费用结论。")
        elif has_bill and scenario_vouchers and expense is None:
            limitations.append("本轮未试算该店的优惠费用。")
        if isinstance(expense, dict):
            limitations.extend(_list_field(expense, "limitations", str))
            budget = shop["budget_match"]["budget_per_person_fen"]
            amount = expense.get("per_person_amount")
            if budget is not None and type(amount) is int and amount > budget:
                limitations.append(EXPENSE_OVER_BUDGET)
        suggestions.append({
            "shop_id": shop_id,
            "name": shop["name"],
            "address": shop["address"],
            "distance_m": shop["distance_m"],
            "budget_match": shop["budget_match"],
            "citations": citations,
            "voucher_ids": [item["voucher_id"] for item in scenario_vouchers],
            "expense": expense,
            "limitations": list(dict.fromkeys(limitations)),
            "recommendation_reason": None,
        })
    return suggestions


def _evidence_references(page):
    return [f"blog:{item['source_id']}" for item in page.get("items", [])] + [
        item["reference"] for item in page.get("knowledge", {}).get("citations", [])
    ]


def _list_field(value, key, item_type):
    items = value.get(key)
    return items if isinstance(items, list) and all(type(item) is item_type for item in items) else ()


def _expense_is_valid(expense, shop_id, page, state):
    if expense is None:
        return True
    if not isinstance(expense, dict):
        return False
    bill = state.get("bill_amount_fen")
    people = state.get("request", {}).get("people")
    if type(bill) is not int or bill < 0 or type(people) is not int or people < 1:
        return False
    voucher = _best_voucher(page, bill)
    if voucher is None:
        return False
    confirmed = state.get("conditions_confirmed", False)
    unknown = voucher["validity"] == "unknown"
    total = single_voucher_total(bill, voucher) if confirmed else None
    fields = {
        "shop_id": shop_id, "bill_amount": bill, "people": people, "voucher": voucher,
        "currency_unit": "CNY_FEN", "per_person_rounding": "ceil_one_cent",
        "eligibility": "unverified", "transaction_performed": False,
        "conditions_confirmed": confirmed, "validity_unknown": unknown,
        "assessment": "conditional_scenario" if confirmed else "requires_conditions",
        "estimated_amount": total,
        "per_person_amount": None if total is None else (total + people - 1) // people,
        "savings": None if total is None else bill - total,
    }
    required = {EXPENSE_BILL_LIMITATION, EXPENSE_CONFIRMATION_LIMITATION}
    if unknown:
        required.add(EXPENSE_UNKNOWN_VALIDITY_LIMITATION)
    return (
        all(key in expense and type(expense[key]) is type(value) and expense[key] == value
            for key, value in fields.items())
        and required.issubset(_list_field(expense, "limitations", str))
    )


async def verify(state: DecisionState, context: AgentContext) -> dict:
    evidence = {page["shop_id"]: page for page in state.get("evidence", [])}
    vouchers = {page["shop_id"]: page for page in state.get("vouchers", [])}
    expenses = {item["shop_id"]: item for item in state.get("expenses", [])}
    eligible = _eligible_candidates(state)
    valid_expenses = {
        shop_id: expense for shop_id, expense in expenses.items()
        if shop_id in eligible and _expense_is_valid(expense, shop_id, vouchers.get(shop_id, {}), state)
    }
    expected = {
        shop["shop_id"]: shop for shop in
        _suggestions(eligible.values(), evidence, vouchers, valid_expenses, state.get("errors", []),
                     has_bill=state.get("bill_amount_fen") is not None)
    }
    has_explicit_drafts = "suggestions" in state and (
        bool(state["suggestions"]) or bool(state.get("model_ranked"))
    )
    drafts = state["suggestions"] if has_explicit_drafts else expected.values()
    suggestions, errors = [], []
    accepted_ids: set[int] = set()
    for draft in drafts:
        shop_id = draft.get("shop_id") if isinstance(draft, dict) else None
        if type(shop_id) is not int:
            errors.append({
                "code": "verify_failed", "scope": "suggestion",
                "message": "建议缺少有效的商铺 ID。",
            })
            continue
        references = set(_evidence_references(evidence.get(shop_id, {})))
        reference = expected.get(shop_id)
        reason = draft.get("recommendation_reason")
        reason_ok = reason is None or (isinstance(reason, str) and len(reason) <= 200)
        if (
            reference is not None
            and shop_id not in accepted_ids
            and reason_ok
            and all(draft.get(key) == reference[key] for key in ("name", "address", "distance_m", "budget_match"))
            and isinstance(draft.get("citations"), list)
            and _list_field(draft, "citations", str) == draft["citations"]
            and references.issuperset(draft["citations"])
            and isinstance(draft.get("voucher_ids"), list)
            and _list_field(draft, "voucher_ids", int) == draft["voucher_ids"]
            and set(reference["voucher_ids"]).issuperset(draft["voucher_ids"])
            and draft.get("expense") == reference["expense"]
            and draft.get("expense") == valid_expenses.get(shop_id)
            and _expense_is_valid(draft.get("expense"), shop_id, vouchers.get(shop_id, {}), state)
            and set(reference["limitations"]).issubset(_list_field(draft, "limitations", str))
        ):
            accepted_ids.add(shop_id)
            suggestions.append(draft)
        else:
            errors.append({
                "code": "verify_failed",
                "scope": f"shop:{shop_id}",
                "message": "建议的商铺归属、引用、优惠、金额或限制说明未通过校验。",
            })
    verified_excluded: list[ExcludedCandidate] = []
    seen_excluded: set[int] = set()
    for entry in state.get("excluded_candidates", []):
        if not isinstance(entry, dict):
            continue
        ex_id = entry.get("shop_id")
        ex_reason = entry.get("reason")
        if (
            type(ex_id) is int
            and ex_id in eligible
            and ex_id not in accepted_ids
            and ex_id not in seen_excluded
            and entry.get("name") == eligible[ex_id]["name"]
            and isinstance(ex_reason, str)
            and 1 <= len(ex_reason) <= 200
        ):
            seen_excluded.add(ex_id)
            verified_excluded.append({
                "shop_id": ex_id,
                "name": eligible[ex_id]["name"],
                "reason": ex_reason,
            })
        else:
            errors.append({
                "code": "verify_failed",
                "scope": f"excluded:shop:{ex_id}",
                "message": "未推荐候选记录未通过商铺归属或理由校验。",
            })
    limitations = [f"有 {len(errors)} 条建议未通过校验，已从结果中移除。"] if errors else []
    rejected_expenses = expenses.keys() - valid_expenses.keys()
    if rejected_expenses:
        limitations.append(f"有 {len(rejected_expenses)} 家商铺的费用未通过校验，已从结果中移除。")
        errors.extend({
            "code": "verify_failed", "scope": f"expense:shop:{shop_id}",
            "message": "费用与本轮账单、人数、优惠资料或限制说明不一致。",
        } for shop_id in sorted(rejected_expenses))
    return {"suggestions": suggestions, "excluded_candidates": verified_excluded,
            "expenses": list(valid_expenses.values()),
            "errors": errors, "limitations": limitations}


def _suggestion_key(suggestion: Suggestion) -> tuple[bool, bool, float]:
    distance = suggestion["distance_m"]
    return (suggestion["budget_match"]["status"] == "price_unknown",
            distance is None, distance if distance is not None else 0.0)


async def finalize(state: DecisionState, context: AgentContext) -> dict:
    ordered = (
        list(state["suggestions"])
        if state.get("model_ranked")
        else sorted(state["suggestions"], key=_suggestion_key)
    )
    return {
        "suggestions": ordered,
        "excluded_candidates": list(state.get("excluded_candidates", [])),
        "limitations": list(dict.fromkeys(state["limitations"])),
        "status": "completed",
        "tool_calls": context.tool_calls,
    }
