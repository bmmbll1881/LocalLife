"""只读决策节点，各自返回共享状态的增量。"""

import asyncio

from app.agent.category_mapper import SEMANTIC_CATEGORY_LIMIT
from app.agent.decision_adapters import (
    EXPENSE_BILL_LIMITATION,
    EXPENSE_CONFIRMATION_LIMITATION,
    EXPENSE_UNKNOWN_VALIDITY_LIMITATION,
    single_voucher_total,
    voucher_page,
)
from app.agent.intent import excludes_search_keyword
from app.agent.llm import ModelOutputError
from app.agent.run_context import AgentContext, RunLimitExceeded
from app.agent.schemas import DecisionRequest
from app.agent.state import BudgetMatch, DecisionState, RunError, Suggestion


CANDIDATE_LIMIT = 5
SCENARIO_VALIDITIES = {"within_window", "unknown"}
SUGGESTION_LIMITATION = "用户笔记和优惠资格均未经商户核验。"
EXPENSE_OVER_BUDGET = "本轮优惠情景的人均费用超过人均预算，登记均价的预算判断仅供参考。"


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
        limitations.append("没有位置，只能按名称检索，未按距离筛选")
    return {"status": "running", "missing": [], "limitations": limitations}


async def resolve_category(state: DecisionState, context: AgentContext) -> dict:
    request = state["request"]
    if request["longitude"] is None and request.get("search_keyword"):
        return {}
    result = await context.call_tool("list_shop_types")
    update = {"limitations": ["候选分类来自业务接口。"]}
    if not result["success"]:
        return update | {
            "status": "failed",
            "errors": [_tool_error("list_shop_types", result)],
        }
    items = result["data"]["items"]
    preference = request.get("search_keyword") or request["preference_text"]
    mapper = context.category_mapper
    if mapper is None:
        update["limitations"].append("关键词匹配，不是语义理解。")
    else:
        if len(items) > SEMANTIC_CATEGORY_LIMIT:
            update["limitations"].append(f"语义分类本轮仅检查接口返回的前 {SEMANTIC_CATEGORY_LIMIT} 项。")
        try:
            async with asyncio.timeout(context.check_time()):
                choice = await mapper.choose(request["preference_text"], items)
        except RunLimitExceeded:
            raise
        except Exception as error:
            context.check_time()
            code = "model_output_error" if isinstance(error, ModelOutputError) else "model_call_error"
            update["errors"] = [{
                "code": code,
                "scope": "resolve_category",
                "message": "语义匹配失败，已退回关键词匹配。",
            }]
            update["limitations"].append(
                "语义匹配失败，已退回关键词匹配；结果仅按分类名包含关系匹配。"
            )
        else:
            if choice.type_id is None:
                return update | _ask_category(items)
            item = next((item for item in items[:SEMANTIC_CATEGORY_LIMIT]
                         if item["type_id"] == choice.type_id), None)
            if item is not None:
                return update | {"matched_type": {
                    "type_id": item["type_id"], "name": item["name"], "match": "semantic",
                }}
            update["errors"] = [{
                "code": "model_output_error",
                "scope": "resolve_category",
                "message": "语义匹配失败，已退回关键词匹配。",
            }]
            update["limitations"].append(
                "语义匹配失败，已退回关键词匹配；结果仅按分类名包含关系匹配。"
            )
    preference = preference.casefold()
    matches = [
        {
            "type_id": item["type_id"],
            "name": item["name"],
            "match": "exact" if preference == item["name"].casefold() else "substring",
        }
        for item in items
        if preference in item["name"].casefold() or item["name"].casefold() in preference
    ]
    if len(matches) == 1:
        return update | {"matched_type": matches[0]}
    if matches:
        names = "、".join(f"{item['name']}（{item['type_id']}）" for item in matches)
        return update | _ask(["category"], f"你想选哪个分类？候选有 {names}。")
    return update | _ask_category(items)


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
    if request["longitude"] is None:
        name = "search_shops"
        keyword = request.get("search_keyword") or request["preference_text"]
        if len(keyword) > 100:
            return _ask(["preference_text"], "请提供不超过 100 字的商铺名称关键词。")
        arguments = {"keyword": keyword}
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
    budget = request["budget_per_person_fen"]
    items = result["data"]["items"]
    candidates = [shop | {"budget_match": _budget_match(shop, budget)}
                  for shop in items[:CANDIDATE_LIMIT]]
    limitations = list(result["data"]["limitations"])
    if len(items) > CANDIDATE_LIMIT:
        limitations.append(f"本轮只评估接口返回的前 {CANDIDATE_LIMIT} 家商铺。")
    if not candidates:
        detail = "，未放宽半径" if name == "search_nearby_shops" else ""
        limitations.append(f"没有找到商铺，未放宽条件{detail}。")
        return {"status": "completed", "candidates": [], "limitations": limitations}
    limitations.append("登记人均价仅供预算参考，实际费用以商铺为准。")
    if all(shop["budget_match"]["status"] == "over_budget" for shop in candidates):
        limitations.append("本轮候选商铺的登记人均价均超过预算，已跳过优惠评估。")
    if any(shop["budget_match"]["status"] == "price_unknown" for shop in candidates):
        limitations.append("缺少登记人均价的商铺作为待确认备选。")
    return {"candidates": candidates, "limitations": limitations}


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
                "code": "tool_error", "scope": f"estimate_expense:shop:{shop_id}",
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


def _suggestions(candidates, evidence, vouchers, expenses, errors) -> list[Suggestion]:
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
            limitations.append("该店口碑取证失败，本轮未取得口碑资料。")
        elif not citations:
            limitations.append("本轮无证据可引用。")
        scenario_vouchers = _scenario_vouchers(voucher_page)
        if shop_id not in vouchers:
            limitations.append("该店优惠资料读取失败，本轮未取得优惠资料。")
        elif not voucher_page["items"]:
            limitations.append("该店优惠列表为空，本轮没有优惠可试算。")
        elif not scenario_vouchers:
            limitations.append("该店当前没有可参与条件试算的优惠。")
        if f"estimate_expense:shop:{shop_id}" in failed_scopes:
            limitations.append("该店优惠试算失败，本轮无费用结论。")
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
    expected = {
        shop["shop_id"]: shop for shop in
        _suggestions(eligible.values(), evidence, vouchers, expenses, state.get("errors", []))
    }
    drafts = state.get("suggestions") or expected.values()
    suggestions, errors = [], []
    valid_expenses = {
        shop_id: expense for shop_id, expense in expenses.items()
        if shop_id in eligible and _expense_is_valid(expense, shop_id, vouchers.get(shop_id, {}), state)
    }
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
        if (
            reference is not None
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
            suggestions.append(draft)
        else:
            errors.append({
                "code": "verify_failed",
                "scope": f"shop:{shop_id}",
                "message": "建议的商铺归属、引用、优惠、金额或限制说明未通过校验。",
            })
    limitations = [f"有 {len(errors)} 条建议未通过校验，已从结果中移除。"] if errors else []
    rejected_expenses = expenses.keys() - valid_expenses.keys()
    if rejected_expenses:
        limitations.append(f"有 {len(rejected_expenses)} 家商铺的费用未通过校验，已从结果中移除。")
        errors.extend({
            "code": "verify_failed", "scope": f"expense:shop:{shop_id}",
            "message": "费用与本轮账单、人数、优惠资料或限制说明不一致。",
        } for shop_id in sorted(rejected_expenses))
    return {"suggestions": suggestions, "expenses": list(valid_expenses.values()),
            "errors": errors, "limitations": limitations}


def _suggestion_key(suggestion: Suggestion) -> tuple[bool, bool, float]:
    distance = suggestion["distance_m"]
    return (suggestion["budget_match"]["status"] == "price_unknown",
            distance is None, distance if distance is not None else 0.0)


async def finalize(state: DecisionState, context: AgentContext) -> dict:
    return {
        "suggestions": sorted(state["suggestions"], key=_suggestion_key),
        "limitations": list(dict.fromkeys(state["limitations"])),
        "status": "completed",
        "tool_calls": context.tool_calls,
    }
