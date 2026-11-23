"""只读决策节点，各自返回共享状态的增量。"""

import asyncio

from app.agent.llm import ModelOutputError
from app.agent.run_context import AgentContext, RunLimitExceeded
from app.agent.schemas import DecisionRequest
from app.agent.state import BudgetMatch, DecisionState, RunError, Suggestion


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
    if request.search_keyword == "":
        return _ask(["preference_text"], "请提供想找的具体商铺类型或名称。")
    limitations = []
    if request.longitude is None:
        limitations.append("没有位置，只能按名称检索，未按距离筛选")
    return {"status": "running", "missing": [], "limitations": limitations}


async def resolve_category(state: DecisionState, context: AgentContext) -> dict:
    result = await context.call_tool("list_shop_types")
    update = {"limitations": ["候选分类来自业务接口。"]}
    if not result["success"]:
        return update | {
            "status": "failed",
            "errors": [_tool_error("list_shop_types", result)],
        }
    items = result["data"]["items"]
    request = state["request"]
    preference = request.get("search_keyword") or request["preference_text"]
    mapper = context.category_mapper
    if mapper is None:
        update["limitations"].append("关键词匹配，不是语义理解。")
    else:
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
            item = next((item for item in items[:50] if item["type_id"] == choice.type_id), None)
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
    if request.get("search_keyword") and request["longitude"] is None:
        return update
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
    candidates = [shop | {"budget_match": _budget_match(shop, budget)}
                  for shop in result["data"]["items"][:5]]
    limitations = list(result["data"]["limitations"])
    if not candidates:
        detail = "，未放宽半径" if name == "search_nearby_shops" else ""
        limitations.append(f"没有找到商铺，未放宽条件{detail}。")
        return {"status": "completed", "candidates": [], "limitations": limitations}
    limitations.append("登记人均价仅供预算参考，实际费用以商铺为准。")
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
    arguments = [{"shop_id": shop["shop_id"]} for shop in state["candidates"]]
    vouchers, errors = await _call_for_shops(context, "list_vouchers", arguments)
    for page in vouchers:
        if any(item["validity"] == "unknown" for item in page["items"]):
            page["limitations"] = [
                *page["limitations"],
                "validity_unknown：优惠有效期未知。",
            ]
    return {"vouchers": vouchers, "errors": errors}


async def estimate_expenses(state: DecisionState, context: AgentContext) -> dict:
    bill_amount = state.get("bill_amount_fen")
    if bill_amount is None:
        return {
            "limitations": [
                "未提供实际消费额，不估算优惠后金额，也不拿人均预算当消费额。"
            ]
        }
    arguments = [
        {
            "shop_id": page["shop_id"],
            "bill_amount": bill_amount,
            "people": state["request"]["people"],
            "voucher_id": page["items"][0]["voucher_id"],
            "conditions_confirmed": state.get("conditions_confirmed", False),
        }
        for page in state["vouchers"]
        if page["items"]
    ]
    expenses, errors = await _call_for_shops(context, "estimate_expense", arguments)
    return {
        "expenses": expenses,
        "errors": errors,
        "limitations": ["每个商铺只按优惠列表中的第一张券估算，其余券未参与计算。"],
    }


def _suggestions(candidates, evidence, vouchers, expenses) -> list[Suggestion]:
    suggestions = []
    for shop in candidates:
        shop_id = shop["shop_id"]
        evidence_page = evidence.get(shop_id, {})
        voucher_page = vouchers.get(shop_id, {})
        expense = expenses.get(shop_id)
        citations = _evidence_references(evidence_page)
        limitations = [
            "用户笔记和优惠资格均未经商户核验。",
            *evidence_page.get("limitations", []),
            *evidence_page.get("knowledge", {}).get("limitations", []),
            *voucher_page.get("limitations", []),
        ]
        if not citations:
            limitations.append("本轮无证据可引用。")
        if shop_id not in vouchers:
            limitations.append("本轮未取得该店优惠资料。")
        if expense is not None:
            limitations.extend(expense["limitations"])
        suggestions.append({
            "shop_id": shop_id,
            "name": shop["name"],
            "address": shop["address"],
            "distance_m": shop["distance_m"],
            "budget_match": shop["budget_match"],
            "citations": citations,
            "voucher_ids": [item["voucher_id"] for item in voucher_page.get("items", [])],
            "expense": expense,
            "limitations": list(dict.fromkeys(limitations)),
        })
    return suggestions


def _evidence_references(page):
    return [f"blog:{item['source_id']}" for item in page.get("items", [])] + [
        item["reference"] for item in page.get("knowledge", {}).get("citations", [])
    ]


async def verify(state: DecisionState, context: AgentContext) -> dict:
    candidates = state.get("candidates", [])
    evidence = {page["shop_id"]: page for page in state.get("evidence", [])}
    vouchers = {page["shop_id"]: page for page in state.get("vouchers", [])}
    expenses = {item["shop_id"]: item for item in state.get("expenses", [])}
    eligible = {shop["shop_id"]: shop for shop in candidates
                if shop["budget_match"]["status"] != "over_budget"}
    drafts = state.get("suggestions") or _suggestions(eligible.values(), evidence, vouchers, expenses)
    suggestions, errors = [], []
    for draft in drafts:
        shop_id = draft["shop_id"]
        references = set(_evidence_references(evidence.get(shop_id, {})))
        voucher_ids = {
            item["voucher_id"] for item in vouchers.get(shop_id, {}).get("items", [])
        }
        if (
            shop_id in eligible
            and draft.get("budget_match") == eligible[shop_id]["budget_match"]
            and references.issuperset(draft["citations"])
            and voucher_ids.issuperset(draft["voucher_ids"])
        ):
            suggestions.append(draft)
        else:
            errors.append({
                "code": "verify_failed",
                "scope": f"shop:{shop_id}",
                "message": "建议的候选归属、引用、优惠或限制项未通过校验。",
            })
    return {"suggestions": suggestions, "errors": errors}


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
