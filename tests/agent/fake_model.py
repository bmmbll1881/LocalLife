"""Deterministic scripted chat models for single_agent and multi_agent tests."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, ToolMessage


class _BoundScriptedModel:
    def __init__(self, tool_names: set[str]):
        self._tool_names = tool_names

    async def _ainvoke_master(self, messages):
        initial = json.loads(messages[1].content)
        bill_amount_fen = initial["bill_amount_fen"]
        available = set(initial.get("available_worker_tools", []))

        call_names = {}
        delegate_count = 0
        delegated_tools: list[str] = []
        candidates = []
        searched = bool(initial.get("searched"))
        needs_input = False
        evidence_done = False
        vouchers_done = False
        expenses_done = False

        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    call_names[call["id"]] = call["name"]
            elif isinstance(message, ToolMessage):
                delegate_count += 1
                obs = json.loads(message.content)
                if obs.get("status") == "needs_input":
                    needs_input = True
                if "candidates" in obs:
                    searched = True
                    candidates = obs["candidates"]
                if "evidence" in obs:
                    evidence_done = True
                if "vouchers" in obs:
                    vouchers_done = True
                if "expenses" in obs:
                    expenses_done = True
                delegated_tools.extend(obs.get("tools_used", []))

        def make_delegate(seq: int, task: str, tools: list[str]) -> dict:
            return {
                "name": "delegate",
                "args": {"task": task, "tools": tools},
                "id": f"master_call_{delegate_count + seq}",
            }

        if not searched:
            if needs_input or delegate_count > 0:
                return AIMessage(content="")
            search_tools = [
                tool for tool in ("list_shop_types", "find_shops") if tool in available
            ]
            return AIMessage(content="", tool_calls=[make_delegate(1, "检索本轮候选商铺", search_tools)])

        if not candidates:
            return AIMessage(content="")

        eligible = [c for c in candidates if c.get("budget_status") != "over_budget"]
        parallel_calls = []
        if "get_shop_evidence" in available and not evidence_done and "get_shop_evidence" not in delegated_tools:
            parallel_calls.append(
                make_delegate(len(parallel_calls) + 1, "读取候选商铺脱敏口碑摘要", ["get_shop_evidence"])
            )
        voucher_tools = [
            t for t in ("list_shop_vouchers", "estimate_shop_expenses")
            if t in available and (t != "estimate_shop_expenses" or bill_amount_fen is not None)
        ]
        if (
            eligible
            and "list_shop_vouchers" in voucher_tools
            and not vouchers_done
            and "list_shop_vouchers" not in delegated_tools
        ):
            parallel_calls.append(
                make_delegate(len(parallel_calls) + 1, "查询候选商铺优惠并试算情景费用", voucher_tools)
            )
        elif (
            eligible
            and "estimate_shop_expenses" in available
            and bill_amount_fen is not None
            and vouchers_done
            and not expenses_done
            and "estimate_shop_expenses" not in delegated_tools
        ):
            parallel_calls.append(
                make_delegate(len(parallel_calls) + 1, "试算候选商铺情景费用", ["estimate_shop_expenses"])
            )

        if parallel_calls:
            return AIMessage(content="", tool_calls=parallel_calls)
        return AIMessage(content="")

    async def ainvoke(self, messages):
        if self._tool_names == {"delegate"}:
            return await self._ainvoke_master(messages)

        initial = json.loads(messages[1].content)
        conditions = initial["conditions"]
        bill_amount_fen = initial["bill_amount_fen"]

        call_names = {}
        called_tools = []
        tool_results = {}
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    call_names[call["id"]] = call["name"]
            elif isinstance(message, ToolMessage):
                name = call_names[message.tool_call_id]
                called_tools.append(name)
                tool_results[name] = json.loads(message.content)

        def call_message(name: str, args: dict) -> AIMessage:
            return AIMessage(content="", tool_calls=[{
                "name": name, "args": args, "id": f"call_{len(called_tools) + 1}",
            }])

        already_searched = bool(initial.get("searched"))
        if not already_searched:
            if conditions.get("has_location") and "list_shop_types" in self._tool_names and "list_shop_types" not in tool_results:
                return call_message("list_shop_types", {})

            if "find_shops" in self._tool_names and "find_shops" not in tool_results:
                if conditions.get("has_location"):
                    categories = tool_results.get("list_shop_types", {}).get("categories", [])
                    keyword = (conditions.get("search_keyword") or conditions.get("preference_text") or "").casefold()
                    matches = [
                        item for item in categories
                        if keyword in item["name"].casefold() or item["name"].casefold() in keyword
                    ]
                    if len(matches) == 1:
                        return call_message("find_shops", {"type_id": matches[0]["type_id"]})
                    return AIMessage(content="")
                return call_message("find_shops", {})

        shops = (
            tool_results["find_shops"].get("shops", [])
            if "find_shops" in tool_results
            else initial.get("known_candidates", [])
        )
        if not shops:
            return AIMessage(content="")

        shop_ids = [shop["shop_id"] for shop in shops]
        eligible_ids = [shop["shop_id"] for shop in shops if shop["budget_status"] != "over_budget"]

        if "get_shop_evidence" in self._tool_names and "get_shop_evidence" not in tool_results:
            return call_message("get_shop_evidence", {"shop_ids": shop_ids})

        if "list_shop_vouchers" in self._tool_names and eligible_ids and "list_shop_vouchers" not in tool_results:
            return call_message("list_shop_vouchers", {"shop_ids": eligible_ids})

        if (
            "estimate_shop_expenses" in self._tool_names
            and bill_amount_fen is not None
            and ("list_shop_vouchers" in tool_results or already_searched)
            and "estimate_shop_expenses" not in tool_results
        ):
            if "list_shop_vouchers" in tool_results:
                estimable = [
                    item["shop_id"]
                    for item in tool_results["list_shop_vouchers"].get("shops", [])
                    if item.get("available") and item.get("scenario_voucher_count", 0) > 0
                ]
            else:
                estimable = eligible_ids
            if estimable:
                return call_message("estimate_shop_expenses", {"shop_ids": estimable})

        return AIMessage(content="")


class ScriptedDecisionModel:
    """Fake model supporting intent extraction, single_agent tool loops, and multi_agent delegation."""

    def __init__(self, *, intent_payload=None):
        self.intent_payload = intent_payload

    def bind_tools(self, tools, **_kwargs):
        return _BoundScriptedModel({tool["name"] for tool in tools})

    async def ainvoke(self, messages):
        if isinstance(self.intent_payload, str):
            return AIMessage(content=self.intent_payload)
        payload = json.loads(messages[-1].content)
        text = payload.get("text", "")
        if self.intent_payload is not None:
            result = {
                "people": None,
                "people_text": None,
                "budget_per_person_yuan": None,
                "budget_text": None,
                "radius_m": None,
                "radius_text": None,
                "preference_text": None,
                "search_keyword": None,
            }
            result.update(self.intent_payload)
        else:
            result = {
                "people": None,
                "people_text": None,
                "budget_per_person_yuan": None,
                "budget_text": None,
                "radius_m": None,
                "radius_text": None,
                "preference_text": text,
                "search_keyword": text,
            }
        return AIMessage(content=json.dumps(result, ensure_ascii=False))
