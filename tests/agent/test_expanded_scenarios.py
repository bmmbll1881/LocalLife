"""扩容场景、502/503/504 错误语义、试算兜底与 Redis 索引清理的离线确定性测试。"""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx2
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import create_engine

import app.main as app_main
from app.agent.business_client import BusinessAPIClient
from app.agent.multi_agent import run_multi_agent
from app.agent.run_context import AgentContext, RunBudget
from app.agent.schemas import DecisionRequest
from app.agent.session import InMemorySessionStore
from app.agent.tool_agent import run_tool_agent
from app.agent.trace import READ_ONLY_TOOLS
from app.api import shops_by_name
from app.database import Database
from app.services import Service
from fake_model import ScriptedDecisionModel
from test_decision_tools import expense, ok, shop, voucher


def _evidence_payload(sid: int) -> dict:
    return ok({
        "shop": {"id": sid},
        "current": 1,
        "items": [{
            "id": sid * 10,
            "title": "测试笔记",
            "excerpt": "环境不错",
            "author": {"id": 9},
            "source": {"kind": "user_blog", "reference": f"blog:{sid * 10}", "url": f"/blog-detail.html?id={sid * 10}"},
            "untrustedUserContent": True,
            "merchantVerified": False,
        }],
        "limitations": ["用户资料未核验"],
    })


class _NoEstimateModel(ScriptedDecisionModel):
    """永远不主动调用 estimate_shop_expenses 的脚本模型。"""

    async def ainvoke(self, messages):
        response = await super().ainvoke(messages)
        calls = [call for call in (getattr(response, "tool_calls", None) or []) if call["name"] != "estimate_shop_expenses"]
        if getattr(response, "tool_calls", None) and not calls:
            return AIMessage(content="")
        if getattr(response, "tool_calls", None):
            return AIMessage(content=response.content, tool_calls=calls)
        return response


class _NoEstimateMasterModel(ScriptedDecisionModel):
    """在 multi_agent 下只委派检索、口碑和取券，从不委派试算的模型。"""

    async def ainvoke(self, messages):
        if any(t["name"] == "delegate" for t in self._tools):
            last = messages[-1]
            if isinstance(last, ToolMessage):
                # Check how many delegates have already run
                prev_calls = sum(
                    1 for m in messages if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)
                )
                if prev_calls >= 2:
                    return AIMessage(content="")
                # After search, delegate evidence & vouchers (no estimate)
                payload = json.loads(last.content)
                shop_ids = [s["shop_id"] for s in payload.get("shops", [])]
                if shop_ids:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "del_ev",
                                "name": "delegate",
                                "args": {"task": f"查询 {shop_ids} 口碑", "tools": ["get_shop_evidence"]},
                            },
                            {
                                "id": "del_v",
                                "name": "delegate",
                                "args": {"task": f"查询 {shop_ids} 优惠", "tools": ["list_shop_vouchers"]},
                            },
                        ],
                    )
            return AIMessage(
                content="",
                tool_calls=[{
                    "id": "del_search",
                    "name": "delegate",
                    "args": {"task": "检索商铺", "tools": ["list_shop_types", "find_shops"]},
                }],
            )
        return await _NoEstimateModel().ainvoke(messages)


class ExpandedScenariosTests(unittest.IsolatedAsyncioTestCase):
    def _expanded_shops(self):
        # 24家家常菜: 每6家价位 [35, 60, 120, None, 50, 85], 距离依次增大
        prices = [35, 60, 120, None, 50, 85]
        return [
            shop(100 + i, distance=55.0 * (i + 1)) | {
                "name": f"家常菜-{100 + i}",
                "typeId": 1,
                "avgPrice": prices[i % 6],
            }
            for i in range(24)
        ]

    async def test_nearby_24_shops_pages_to_second_page_for_budget_fit(self):
        all_shops = self._expanded_shops()
        # 第1页5家价格: 35, 60, 120, None, 50 -> 合格3家(35, 60, 50)
        # 第2页第1家(index=5, id=105) 价格 85, 距离 330m <= 3000m，应在预算100元内被翻页纳入！
        seen_pages = []

        def respond(request):
            path = request.url.path
            if path == "/api/shop-type/list":
                return httpx2.Response(200, json=ok([{"id": 1, "name": "家常菜", "icon": "1.png", "sort": 1}]))
            if path == "/api/shop/of/type":
                current = int(request.url.params.get("current", "1"))
                seen_pages.append(current)
                start = (current - 1) * 5
                page_rows = all_shops[start:start + 5]
                return httpx2.Response(
                    200,
                    json={
                        "success": True,
                        "data": page_rows,
                        "meta": {"current": current, "pageSize": 5, "hasMore": start + 5 < len(all_shops)},
                    },
                )
            if path.endswith("/evidence"):
                sid = int(path.split("/")[3])
                return httpx2.Response(200, json=_evidence_payload(sid))
            if path.startswith("/api/voucher/list/"):
                sid = int(path.rsplit("/", 1)[-1])
                return httpx2.Response(200, json=ok([voucher(shop_id=sid, voucher_id=sid * 100)]))
            return httpx2.Response(404)

        client = BusinessAPIClient(
            httpx2.AsyncClient(transport=httpx2.MockTransport(respond), base_url="http://test"),
            token="t",
        )
        req = DecisionRequest(
            people=2,
            budget_per_person_fen=10000,
            longitude=120.16,
            latitude=30.25,
            radius_m=3000,
            preference_text="家常菜",
        )
        decision = await run_tool_agent(client, req, model=ScriptedDecisionModel())
        self.assertEqual(decision["status"], "completed")
        self.assertEqual(seen_pages, [1, 2])
        suggestion_ids = [s["shop_id"] for s in decision["suggestions"]]
        self.assertIn(105, suggestion_ids)
        self.assertEqual(len(suggestion_ids), 5)

    async def test_configurable_candidate_limit_8_with_budget_boundary(self):
        all_shops = self._expanded_shops()

        def respond(request):
            path = request.url.path
            if path == "/api/shop-type/list":
                return httpx2.Response(200, json=ok([{"id": 1, "name": "家常菜", "icon": "1.png", "sort": 1}]))
            if path == "/api/shop/of/type":
                current = int(request.url.params.get("current", "1"))
                start = (current - 1) * 5
                return httpx2.Response(
                    200,
                    json={
                        "success": True,
                        "data": all_shops[start:start + 5],
                        "meta": {"current": current, "pageSize": 5, "hasMore": start + 5 < len(all_shops)},
                    },
                )
            if path.endswith("/evidence"):
                sid = int(path.split("/")[3])
                return httpx2.Response(200, json=_evidence_payload(sid))
            if path.startswith("/api/voucher/list/"):
                sid = int(path.rsplit("/", 1)[-1])
                return httpx2.Response(200, json=ok([voucher(shop_id=sid, voucher_id=sid * 100)]))
            return httpx2.Response(404)

        client = BusinessAPIClient(
            httpx2.AsyncClient(transport=httpx2.MockTransport(respond), base_url="http://test"),
            token="t",
        )
        req = DecisionRequest(
            people=2,
            budget_per_person_fen=10000,
            longitude=120.16,
            latitude=30.25,
            radius_m=3000,
            preference_text="家常菜",
        )
        budget = RunBudget(candidate_limit=8, max_tool_calls=30)
        decision = await run_tool_agent(client, req, model=ScriptedDecisionModel(), budget=budget)
        self.assertEqual(decision["status"], "completed")
        self.assertEqual(len(decision["candidates"]), 8)
        self.assertEqual(len(decision["suggestions"]), 8)
        for s in decision["suggestions"]:
            self.assertNotEqual(s["budget_match"]["status"], "over_budget")

    async def test_category_search_sets_matched_type_and_accurate_limitation(self):
        db = object.__new__(Database)
        db.engine = create_engine("sqlite://")
        self.addCleanup(db.engine.dispose)
        db.execute("CREATE TABLE tb_shop_type(id INTEGER, name TEXT)")
        db.execute("CREATE TABLE tb_shop(id INTEGER, name TEXT, type_id INTEGER, address TEXT, avg_price INTEGER, score INTEGER)")
        db.execute("INSERT INTO tb_shop_type VALUES (2, '咖啡')")
        db.execute("INSERT INTO tb_shop VALUES (20, '咖啡', 1, '路20号', 40, 45), (21, '开门见山', 2, '路21号', 50, 48)")
        svc = SimpleNamespace(db=db)

        def respond(request):
            path = request.url.path
            if path == "/api/shop/of/name":
                kw = request.url.params.get("name", "")
                cur = int(request.url.params.get("current", "1"))
                cat = request.url.params.get("matchCategory", "false") == "true"
                bp = request.url.params.get("budgetPerPersonFen")
                payload = shops_by_name(kw, cur, cat, int(bp) if bp else None, svc)
                return httpx2.Response(200, json=payload)
            if path.endswith("/evidence"):
                sid = int(path.split("/")[3])
                return httpx2.Response(200, json=_evidence_payload(sid))
            if path.startswith("/api/voucher/list/"):
                sid = int(path.rsplit("/", 1)[-1])
                return httpx2.Response(200, json=ok([voucher(shop_id=sid, voucher_id=sid * 100)]))
            return httpx2.Response(404)

        client = BusinessAPIClient(
            httpx2.AsyncClient(transport=httpx2.MockTransport(respond), base_url="http://test"),
            token="t",
        )
        req = DecisionRequest(people=2, budget_per_person_fen=10000, preference_text="咖啡", search_keyword="咖啡")
        decision = await run_tool_agent(client, req, model=ScriptedDecisionModel())
        self.assertEqual(decision["status"], "completed")
        self.assertIsNotNone(decision["matched_type"])
        self.assertEqual(decision["matched_type"]["type_id"], 2)
        self.assertEqual([s["shop_id"] for s in decision["suggestions"]], [20, 21])
        self.assertFalse(any("仅按商铺名称检索" in item for item in decision["limitations"]))

    async def test_expense_deterministic_fallback_when_model_skips_estimate(self):
        def respond(request):
            path = request.url.path
            if path == "/api/shop/of/name":
                return httpx2.Response(200, json=ok([shop(1) | {"name": "云岫", "typeId": 1, "avgPrice": 60}]))
            if path.endswith("/evidence"):
                return httpx2.Response(200, json=_evidence_payload(1))
            if path.startswith("/api/voucher/list/"):
                return httpx2.Response(200, json=ok([voucher(shop_id=1, voucher_id=7)]))
            if path == "/api/voucher/estimate":
                return httpx2.Response(200, json=ok(expense(bill=20000, people=2)))
            return httpx2.Response(404)

        for label, runner, model in (
            ("single", run_tool_agent, _NoEstimateModel()),
            ("multi", run_multi_agent, _NoEstimateMasterModel()),
        ):
            with self.subTest(mode=label):
                client = BusinessAPIClient(
                    httpx2.AsyncClient(transport=httpx2.MockTransport(respond), base_url="http://test"),
                    token="t",
                )
                req = DecisionRequest(people=2, budget_per_person_fen=10000, preference_text="云岫")
                decision = await runner(
                    client, req, model=model, bill_amount_fen=20000, conditions_confirmed=True,
                )
                self.assertEqual(decision["status"], "completed")
                self.assertTrue(decision["suggestions"])
                self.assertIsNotNone(decision["suggestions"][0]["expense"])
                self.assertEqual(decision["suggestions"][0]["expense"]["estimated_amount"], 19000)

    async def test_expense_fallback_records_limitation_when_estimate_fails(self):
        def respond(request):
            path = request.url.path
            if path == "/api/shop/of/name":
                return httpx2.Response(200, json=ok([shop(1) | {"name": "云岫", "typeId": 1, "avgPrice": 60}]))
            if path.endswith("/evidence"):
                return httpx2.Response(200, json=_evidence_payload(1))
            if path.startswith("/api/voucher/list/"):
                return httpx2.Response(200, json=ok([voucher(shop_id=1, voucher_id=101)]))
            if path == "/api/voucher/estimate":
                return httpx2.Response(500)
            return httpx2.Response(404)

        client = BusinessAPIClient(
            httpx2.AsyncClient(transport=httpx2.MockTransport(respond), base_url="http://test"),
            token="t",
        )
        req = DecisionRequest(people=2, budget_per_person_fen=10000, preference_text="云岫")
        decision = await run_tool_agent(
            client, req, model=_NoEstimateModel(), bill_amount_fen=20000, conditions_confirmed=True,
        )
        self.assertEqual(decision["status"], "completed")
        self.assertIsNone(decision["suggestions"][0]["expense"])
        self.assertTrue(any("试算未完成" in item for item in decision["limitations"]))


class ErrorSemanticsHTTPTests(unittest.TestCase):
    def _post_turn(self, model):
        class _FakeRedis:
            def hgetall(self, key):
                return {"id": "1"} if key == "login:token:tok" else {}
            def expire(self, key, seconds):
                pass
            def get(self, key):
                return None
            def set(self, key, value, ex=None):
                pass

        with patch.object(app_main, "Service") as mock_svc_cls:
            svc = SimpleNamespace(
                redis=_FakeRedis(),
                agent_sessions=InMemorySessionStore(),
                agent_traces=None,
                agent_http=httpx2.AsyncClient(),
                agent_model=model,
                agent_knowledge=None,
                start=lambda: None,
                close=lambda: None,
                auth_epoch=lambda: 0,
                stop=lambda: None,
            )
            mock_svc_cls.return_value = svc
            with TestClient(app_main.app) as client:
                app_main.app.state.agent_model = model
                return client.post(
                    "/api/agent/turn",
                    headers={"Authorization": "Bearer tok"},
                    json={"text": "两个人想找美食"},
                )

    def test_timeout_maps_to_504_upstream_to_503_and_bad_json_to_502(self):
        class _TimeoutModel:
            async def ainvoke(self, messages):
                raise httpx2.ReadTimeout("upstream timed out")

        class _ConnErrorModel:
            async def ainvoke(self, messages):
                raise httpx2.ConnectError("connection refused")

        class _BadJsonModel:
            async def ainvoke(self, messages):
                return AIMessage(content="not-json")

        r504 = self._post_turn(_TimeoutModel())
        self.assertEqual(r504.status_code, 504)
        self.assertEqual(r504.headers.get("X-LocalLife-Agent-Error"), "timeout")

        r503 = self._post_turn(_ConnErrorModel())
        self.assertEqual(r503.status_code, 503)
        self.assertEqual(r503.headers.get("X-LocalLife-Agent-Error"), "model_unavailable")

        r502 = self._post_turn(_BadJsonModel())
        self.assertEqual(r502.status_code, 502)
        self.assertEqual(r502.headers.get("X-LocalLife-Agent-Error"), "intent_error")


class RedisInitCleanupTests(unittest.TestCase):
    def test_initialize_redis_cleans_type_cache_and_stale_geo_keys(self):
        deleted = []
        geoadded = []

        class _FakeRedis:
            def delete(self, key):
                deleted.append(key)

            def scan_iter(self, pattern):
                if pattern == "shop:geo:*":
                    return ["shop:geo:99"]
                return []

            def geoadd(self, key, values):
                geoadded.append((key, list(values)))

        class _FakeDB:
            def rows(self, sql):
                if "tb_shop_type" in sql:
                    return [{"id": 1}, {"id": 2}]
                if "tb_shop" in sql:
                    return [{"id": 10, "type_id": 1, "x": 120.1, "y": 30.2}]
                return []

        svc = object.__new__(Service)
        svc.redis = _FakeRedis()
        svc.db = _FakeDB()
        svc.projections = SimpleNamespace(
            add=lambda *args: None,
            sync=lambda *args: None,
        )
        svc.initialize_redis()
        self.assertIn("shopTypeList", deleted)
        self.assertIn("shop:geo:1", deleted)
        self.assertIn("shop:geo:2", deleted)
        self.assertIn("shop:geo:99", deleted)
        self.assertIn("cache:shop:10", deleted)
        self.assertEqual(geoadded, [("shop:geo:1", [120.1, 30.2, "10"])])


if __name__ == "__main__":
    unittest.main()
