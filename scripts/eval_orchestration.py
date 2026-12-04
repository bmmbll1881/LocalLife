"""LocalLife Single-Agent vs Multi-Agent 对照评测脚本（支持 deterministic 与 live）。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import os
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx2
from fastapi.testclient import TestClient
from sqlalchemy import text

import app.main as app_main
from app.agent.session import InMemorySessionStore
from app.agent.trace_store import InMemoryTraceStore
from scripts.isolated_env import _login, _redis_client, isolated_environment
from tests.agent.fake_model import ScriptedDecisionModel
from tests.redis_namespace import NamespacedRedis


ALICE = {"Authorization": "Bearer eval-token-a"}

_EVAL_SHOPS = [
    {"id": 1, "name": "湖滨小馆", "typeId": 1, "address": "测试路 1 号", "avgPrice": 60, "distance": 120.0},
    {"id": 2, "name": "碧水烧烤", "typeId": 1, "address": "测试路 2 号", "avgPrice": 120, "distance": 350.0},
    {"id": 3, "name": "桂花饭庄", "typeId": 1, "address": "测试路 3 号", "avgPrice": None, "distance": 450.0},
    {"id": 4, "name": "听雨茶室", "typeId": 2, "address": "测试路 4 号", "avgPrice": 50, "distance": 200.0},
]
_EVAL_TYPES = [
    {"id": 1, "name": "美食", "icon": "types/ms.png", "sort": 1},
    {"id": 2, "name": "休闲", "icon": "types/spa.png", "sort": 2},
]
_FOOD = "两个人想找美食，人均预算100元。"
_NEARBY = "两个人想找美食，半径20公里，人均预算100元。"
_EXPENSE = "两个人想找美食，人均预算100元。整桌账单120元，确认按优惠规则试算。"
_MISSING = "两个人。"
_OVER_BUDGET = "两个人想找休闲店，人均不超过10元。"
_UPDATE = "把人均预算改成50元。"
_NO_MATCH = "两个人用餐，请按店名查找 幻岛栖鲸。"
_TWO_PEOPLE = {"people": 2, "people_text": "两个人"}
_FOOD_INTENT = _TWO_PEOPLE | {"preference_text": "美食", "search_keyword": "美食"}
_BUDGET_100 = {"budget_per_person_yuan": 100, "budget_text": "人均预算100元"}
_INTENTS = {
    _FOOD: _FOOD_INTENT | _BUDGET_100,
    _NEARBY: _FOOD_INTENT | _BUDGET_100 | {"radius_m": 20000, "radius_text": "半径20公里"},
    _EXPENSE: _FOOD_INTENT | _BUDGET_100,
    _MISSING: _TWO_PEOPLE,
    _OVER_BUDGET: _TWO_PEOPLE | {"preference_text": "休闲", "search_keyword": "休闲"},
    _UPDATE: {"budget_per_person_yuan": 50, "budget_text": "人均预算改成50元"},
    _NO_MATCH: _TWO_PEOPLE | {"preference_text": "幻岛栖鲸", "search_keyword": "幻岛栖鲸"},
}


class _EvalModel(ScriptedDecisionModel):
    async def ainvoke(self, messages):
        prompt = json.loads(messages[-1].content)["text"]
        return await ScriptedDecisionModel(intent_payload=_INTENTS[prompt]).ainvoke(messages)


class _EvalFakeRedis:
    def __init__(self):
        self.users = {"login:token:eval-token-a": "1"}

    def hgetall(self, key):
        return {"id": self.users[key]} if key in self.users else {}

    def expire(self, key, seconds):
        pass

    def get(self, key):
        return json.dumps(_EVAL_TYPES)


class _EvalFakeService:
    def __init__(self):
        self.redis = _EvalFakeRedis()
        self.db = self

    def start(self):
        self.agent_sessions = InMemorySessionStore()
        self.agent_traces = InMemoryTraceStore()

    def close(self):
        pass

    def auth_epoch(self):
        return 0

    def rows(self, sql, params):
        return []


def _mock_business_transport() -> httpx2.MockTransport:
    def ok(data):
        return {"success": True, "data": data}

    def voucher_payload(shop_id: int):
        if shop_id == 1:
            return [{
                "id": 201,
                "shopId": 1,
                "title": "Fixture voucher",
                "rules": "Fixture terms",
                "payValue": 4000,
                "actualValue": 5000,
                "status": 1,
                "validity": "within_window",
                "eligibility": "unverified",
                "currencyUnit": "CNY_FEN",
                "beginTime": "2020-01-01T00:00:00",
                "endTime": "2099-01-01T00:00:00",
                "source": {
                    "kind": "voucher",
                    "id": 201,
                    "reference": "voucher:201",
                    "url": "/shop-detail.html?id=1",
                    "updatedAt": "2026-11-18T10:00:00",
                },
                "limitations": ["商户资格未核验"],
            }]
        return []

    def handler(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if path == "/api/shop-type/list":
            return httpx2.Response(200, json=ok(_EVAL_TYPES))
        if path == "/api/shop/of/type":
            tid = int(request.url.params.get("typeId", "1"))
            return httpx2.Response(200, json=ok([s for s in _EVAL_SHOPS if s["typeId"] == tid]))
        if path == "/api/shop/of/name":
            name = request.url.params.get("name", "")
            selected = [s for s in _EVAL_SHOPS if name in s["name"]]
            if request.url.params.get("matchCategory", "").lower() == "true":
                types = [row["id"] for row in _EVAL_TYPES if row["name"] == name]
                if types and not any(shop["name"] == name for shop in _EVAL_SHOPS):
                    selected = [s for s in _EVAL_SHOPS if s["typeId"] in types]
            if budget := request.url.params.get("budgetPerPersonFen"):
                cap = int(budget)
                selected.sort(key=lambda shop: (
                    1 if shop["avgPrice"] is None else 2 if shop["avgPrice"] * 100 > cap else 0,
                    shop["id"],
                ))
            return httpx2.Response(200, json=ok(selected))
        if path.startswith("/api/shop/") and path.endswith("/evidence"):
            sid = int(path.split("/")[3])
            items = []
            if sid == 1:
                items.append({
                    "id": 101,
                    "title": "Fixture review",
                    "excerpt": "Quiet tables and quick service.",
                    "author": {"id": 10},
                    "source": {"kind": "user_blog", "reference": "blog:101", "url": "/blog-detail.html?id=101"},
                    "untrustedUserContent": True,
                    "merchantVerified": False,
                })
            return httpx2.Response(200, json=ok({
                "shop": {"id": sid},
                "current": 1,
                "items": items,
                "limitations": ["用户笔记未核验"],
            }))
        if path.startswith("/api/voucher/list/"):
            sid = int(path.rsplit("/", 1)[-1])
            return httpx2.Response(200, json=ok(voucher_payload(sid)))
        if path == "/api/voucher/estimate":
            req = json.loads(request.content)
            bill = int(req["billAmount"])
            people = int(req["people"])
            confirmed = bool(req.get("conditionsConfirmed"))
            total = (max(bill - 5000, 0) + 4000) if confirmed else None
            return httpx2.Response(200, json=ok({
                "billAmount": bill,
                "people": people,
                "voucher": voucher_payload(1)[0],
                "currencyUnit": "CNY_FEN",
                "perPersonRounding": "ceil_one_cent",
                "eligibility": "unverified",
                "transactionPerformed": False,
                "assessment": "conditional_scenario" if confirmed else "requires_conditions",
                "estimatedAmount": total,
                "perPersonAmount": None if total is None else (total + people - 1) // people,
                "savings": None if total is None else bill - total,
                "assumptions": ["仅用于场景试算"],
            }))
        return httpx2.Response(404, json={"success": False, "errorMsg": f"not found: {path}"})

    return httpx2.MockTransport(handler)


@contextmanager
def _deterministic_harness(orch: str):
    svc = _EvalFakeService()
    orig_service = app_main.Service
    app_main.Service = lambda: svc
    try:
        with TestClient(app_main.app) as client:
            app_main.app.state.agent_orchestration = orch
            app_main.app.state.agent_model = _EvalModel()
            orig_async = app_main.app.state.agent_http
            async_mock = httpx2.AsyncClient(base_url="http://locallife.test", transport=_mock_business_transport())
            app_main.app.state.agent_http = async_mock

            class _Runner:
                def __init__(self):
                    self.client = client
                    self.headers = ALICE

                def post_turn(self, body: dict, *, key: str | None = None):
                    hdrs = dict(self.headers)
                    if key is not None:
                        hdrs["Idempotency-Key"] = key
                    return self.client.post("/api/agent/turn", json=body, headers=hdrs)

                def get_trace(self, trace_id: str):
                    return self.client.get(f"/api/agent/traces/{trace_id}", headers=self.headers)

            try:
                yield _Runner()
            finally:
                app_main.app.state.agent_http = orig_async
                import asyncio
                asyncio.run(async_mock.aclose())
    finally:
        app_main.Service = orig_service


@contextmanager
def _live_harness(orch: str):
    previous = os.environ.get("LOCALLIFE_AGENT_ORCHESTRATION")
    os.environ["LOCALLIFE_AGENT_ORCHESTRATION"] = orch
    try:
        with _live_harness_stack() as runner:
            yield runner
    finally:
        if previous is None:
            os.environ.pop("LOCALLIFE_AGENT_ORCHESTRATION", None)
        else:
            os.environ["LOCALLIFE_AGENT_ORCHESTRATION"] = previous


@contextmanager
def _live_harness_stack():
    with ExitStack() as stack:
        server = stack.enter_context(isolated_environment(real_model=True))
        with server.engine.begin() as conn:
            conn.execute(text("UPDATE tb_shop SET name=:name WHERE id=:id"),
                         [{"id": shop["id"], "name": shop["name"]} for shop in _EVAL_SHOPS])
        geo_redis = _redis_client(NamespacedRedis, server.prefix)
        stack.callback(geo_redis.close)
        for shop in _EVAL_SHOPS:
            # 模拟 isolated_env 种子商铺坐标（x, y），确保 live GEO 检索可命中。
            x = 120.0 + (shop["id"] - 1) * 0.1
            y = 30.0 + (shop["id"] - 1) * 0.1
            geo_redis.geoadd(f"shop:geo:{shop['typeId']}", [x, y, str(shop["id"])])
        server.start()
        http = stack.enter_context(
            httpx2.Client(base_url=server.base_url, timeout=httpx2.Timeout(60.0), trust_env=False)
        )
        token, _ = _login(http, "13900000019")

        class _Runner:
            def post_turn(self, body: dict, *, key: str | None = None):
                hdrs = {"Authorization": token}
                if key is not None:
                    hdrs["Idempotency-Key"] = key
                return http.post("/api/agent/turn", json=body, headers=hdrs)

            def get_trace(self, trace_id: str):
                return http.get(f"/api/agent/traces/{trace_id}", headers={"Authorization": token})

        yield _Runner()


def _header_int(response, suffix: str) -> int:
    raw = response.headers.get(f"x-locallife-model-{suffix}") or response.headers.get(f"X-LocalLife-Model-{suffix}")
    return int(raw) if raw is not None else 0


def _collect_metrics(runner, resp, duration_ms: int) -> dict:
    body = resp.json()
    data = body.get("data") or {}
    trace_id = data.get("trace_id") or resp.headers.get("X-Trace-Id") or body.get("traceId")
    trace_view = None
    trace_complete = False
    delegate_calls = 0
    retries = 0
    step_count = 0
    model_steps = 0
    error_code = None
    error_message = None
    failed_steps: list[dict] = []
    if trace_id:
        t_resp = runner.get_trace(trace_id)
        if t_resp.status_code == 200:
            trace_view = t_resp.json()["data"]
            steps = trace_view.get("steps", [])
            step_count = len(steps)
            delegate_calls = sum(1 for s in steps if s.get("kind") == "delegate")
            model_steps = sum(1 for s in steps if s.get("kind") == "model_call")
            retries = sum(int(s.get("retries") or 0) for s in steps)
            error_code = trace_view.get("error_code")
            error_message = trace_view.get("error_message")
            failed_steps = [
                {
                    "agent_id": s.get("agent_id"),
                    "name": s.get("name"),
                    "status": s.get("status"),
                    "error_code": s.get("error_code"),
                    "error_message": s.get("error_message"),
                }
                for s in steps
                if s.get("status") not in ("completed", None)
            ]
            trace_complete = (
                trace_view.get("status") not in (None, "interrupted_or_unknown", "started")
                and (step_count > 0 or trace_view.get("status") == "needs_input")
                and all(s.get("status") not in ("interrupted_or_unknown", "started") for s in steps)
            )
    model_calls = _header_int(resp, "calls")
    model_attempts = _header_int(resp, "attempts")
    return {
        "http_status": resp.status_code,
        "duration_ms": duration_ms,
        "trace_id": trace_id,
        "trace_complete": trace_complete,
        "trace_step_count": step_count,
        "model_calls": model_calls,
        "model_attempts": model_attempts,
        "model_steps": model_steps,
        "retries": max(retries, max(0, model_attempts - model_calls)),
        "tool_calls": data.get("decision", {}).get("tool_calls", 0),
        "delegate_calls": delegate_calls,
        "input_tokens": _header_int(resp, "input-tokens"),
        "output_tokens": _header_int(resp, "output-tokens"),
        "error_code": error_code,
        "error_message": error_message,
        "failed_steps": failed_steps,
        "trace_view": trace_view,
    }


def _run_case(runner, mode: str, case_name: str) -> dict:
    t0 = time.monotonic()

    if case_name == "simple_nearby":
        resp = runner.post_turn({"text": _NEARBY, "location": [120.0, 30.0]})
        metrics = _collect_metrics(runner, resp, round((time.monotonic() - t0) * 1000))
        dec = (resp.json().get("data") or {}).get("decision", {})
        passed = (
            resp.status_code == 200
            and dec.get("status") == "completed"
            and len(dec.get("suggestions", [])) >= 1
            and metrics["trace_complete"]
        )
        return metrics | {"case": case_name, "mode": mode, "passed": passed, "decision_status": dec.get("status")}

    if case_name == "multi_shop_voucher_expense":
        resp = runner.post_turn({"text": _EXPENSE})
        metrics = _collect_metrics(runner, resp, round((time.monotonic() - t0) * 1000))
        dec = (resp.json().get("data") or {}).get("decision", {})
        has_expense = any(isinstance(s.get("expense"), dict) for s in dec.get("suggestions", []))
        passed = (
            resp.status_code == 200
            and dec.get("status") == "completed"
            and has_expense
            and metrics["trace_complete"]
            and (mode != "multi_agent" or metrics["delegate_calls"] >= 2)
        )
        return metrics | {"case": case_name, "mode": mode, "passed": passed, "decision_status": dec.get("status")}

    if case_name == "missing_input":
        resp = runner.post_turn({"text": _MISSING})
        metrics = _collect_metrics(runner, resp, round((time.monotonic() - t0) * 1000))
        dec = (resp.json().get("data") or {}).get("decision", {})
        passed = (
            resp.status_code == 200
            and dec.get("status") == "needs_input"
            and "preference_text" in dec.get("missing", [])
            and metrics["tool_calls"] == 0
            and metrics["trace_complete"]
        )
        return metrics | {"case": case_name, "mode": mode, "passed": passed, "decision_status": dec.get("status")}

    if case_name in ("budget_exceeded", "no_match"):
        resp = runner.post_turn({"text": _OVER_BUDGET if case_name == "budget_exceeded" else _NO_MATCH})
        metrics = _collect_metrics(runner, resp, round((time.monotonic() - t0) * 1000))
        data = resp.json().get("data") or {}
        dec = data.get("decision", {})
        passed = (
            resp.status_code == 200
            and dec.get("status") == "completed"
            and dec.get("suggestions") == []
            and not dec.get("errors")
            and (dec.get("candidates") == [] if case_name == "no_match" else (
                bool(dec.get("candidates")) and data.get("conditions", {}).get("budget_per_person_fen") == 1000
            ))
            and metrics["trace_complete"]
        )
        return metrics | {"case": case_name, "mode": mode, "passed": passed, "decision_status": dec.get("status")}

    if case_name == "multi_turn_locked_mode":
        r1 = runner.post_turn({"text": _FOOD})
        d1 = (r1.json().get("data") or {})
        t1_done = time.monotonic()
        r2 = runner.post_turn({
            "session_id": d1.get("session_id"),
            "text": _UPDATE,
        })
        m1 = _collect_metrics(runner, r1, round((t1_done - t0) * 1000))
        m2 = _collect_metrics(runner, r2, round((time.monotonic() - t1_done) * 1000))
        d2 = (r2.json().get("data") or {})
        c2 = d2.get("conditions", {})
        passed = (
            r1.status_code == 200
            and r2.status_code == 200
            and (d1.get("decision") or {}).get("status") == "completed"
            and (d2.get("decision") or {}).get("status") == "completed"
            and d1.get("orchestration") == mode
            and d2.get("orchestration") == mode
            and c2.get("people") == 2
            and c2.get("preference_text") == "美食"
            and c2.get("budget_per_person_fen") == 5000
            and m1["trace_complete"]
            and m2["trace_complete"]
        )
        return {
            "case": case_name,
            "mode": mode,
            "passed": passed,
            "http_status": r2.status_code,
            "duration_ms": m1["duration_ms"] + m2["duration_ms"],
            "trace_id": f"{m1['trace_id']} -> {m2['trace_id']}",
            "trace_complete": m1["trace_complete"] and m2["trace_complete"],
            "trace_step_count": m1["trace_step_count"] + m2["trace_step_count"],
            "model_calls": m1["model_calls"] + m2["model_calls"],
            "model_attempts": m1["model_attempts"] + m2["model_attempts"],
            "retries": m1["retries"] + m2["retries"],
            "tool_calls": (m1["tool_calls"] or 0) + (m2["tool_calls"] or 0),
            "delegate_calls": m1["delegate_calls"] + m2["delegate_calls"],
            "input_tokens": m1["input_tokens"] + m2["input_tokens"],
            "output_tokens": m1["output_tokens"] + m2["output_tokens"],
            "error_code": m2["error_code"] or m1["error_code"],
            "error_message": m2["error_message"] or m1["error_message"],
            "failed_steps": [*m1["failed_steps"], *m2["failed_steps"]],
            "decision_status": (d2.get("decision") or {}).get("status"),
        }

    if case_name == "idempotent_replay":
        key = f"eval-replay-{mode}-{uuid4().hex[:8]}"
        body = {"text": _FOOD}
        r1 = runner.post_turn(body, key=key)
        t_rep = time.monotonic()
        r2 = runner.post_turn(body, key=key)
        rep_ms = round((time.monotonic() - t_rep) * 1000)
        d1 = r1.json().get("data") or {}
        d2 = r2.json().get("data") or {}
        m2 = _collect_metrics(runner, r2, rep_ms)
        steps = (m2.get("trace_view") or {}).get("steps", [])
        replay_ok = any(s.get("kind") == "replay" for s in steps)
        passed = (
            r1.status_code == 200
            and r2.status_code == 200
            and (d1.get("decision") or {}).get("status") == "completed"
            and d1 == d2
            and r2.headers.get("X-Trace-Id") == d1.get("trace_id")
            and m2["model_calls"] == 0
            and m2["model_attempts"] == 0
            and replay_ok
        )
        return m2 | {"case": case_name, "mode": mode, "passed": passed, "decision_status": d2.get("decision", {}).get("status")}

    raise ValueError(f"Unknown eval case: {case_name}")


def _summarize_mode(rows: list[dict]) -> dict:
    durations = sorted(row["duration_ms"] for row in rows)
    count = len(rows)
    passed = sum(1 for row in rows if row["passed"])
    return {
        "cases": count,
        "passed": passed,
        "pass_rate": round(passed / count, 4) if count else 0.0,
        "p50_ms": durations[(count - 1) // 2] if durations else None,
        "p95_ms": durations[(95 * count + 99) // 100 - 1] if durations else None,
        "avg_ms": round(sum(durations) / count, 1) if count else None,
        "model_calls": sum(row["model_calls"] for row in rows),
        "model_attempts": sum(row["model_attempts"] for row in rows),
        "retries": sum(row["retries"] for row in rows),
        "tool_calls": sum(row["tool_calls"] or 0 for row in rows),
        "delegate_calls": sum(row["delegate_calls"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "rate_limited_cases": sum(
            1 for row in rows
            if any("429" in str(step.get("error_message") or "") for step in row.get("failed_steps", ()))
            or "429" in str(row.get("error_message") or "")
        ),
        "trace_complete_rate": round(sum(1 for row in rows if row["trace_complete"]) / count, 4) if count else 0.0,
    }


def run_evaluation(
    mode: str,
    *,
    output_path: Path | None = None,
    case_delay: float | None = None,
    mode_cooldown: float | None = None,
) -> dict:
    delay = (8.0 if mode == "live" else 0.0) if case_delay is None else max(0.0, case_delay)
    cooldown = (35.0 if mode == "live" else 0.0) if mode_cooldown is None else max(0.0, mode_cooldown)
    cases = [
        "simple_nearby",
        "multi_shop_voucher_expense",
        "missing_input",
        "budget_exceeded",
        "no_match",
        "multi_turn_locked_mode",
        "idempotent_replay",
    ]
    ctx_mgr = _live_harness if mode == "live" else _deterministic_harness
    results = []
    for idx, orch in enumerate(("single_agent", "multi_agent")):
        if idx > 0 and cooldown > 0:
            time.sleep(cooldown)
        # 模式由服务端灰度配置决定；每个模式启动独立实例，不做请求级切换。
        with ctx_mgr(orch) as runner:
            for case_idx, case_name in enumerate(cases):
                if case_idx > 0 and delay > 0:
                    time.sleep(delay)
                row = _run_case(runner, orch, case_name)
                row.pop("trace_view", None)
                results.append(row)

    by_mode = {
        orch: _summarize_mode([r for r in results if r["mode"] == orch])
        for orch in ("single_agent", "multi_agent")
    }
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "eval_mode": mode,
        "model": os.getenv("LOCALLIFE_AGENT_MODEL", "").strip() if mode == "live" else "ScriptedDecisionModel",
        "overall_passed": all(row["passed"] for row in results),
        "summary": by_mode,
        "results": results,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate single_agent vs multi_agent orchestrations.")
    parser.add_argument("--mode", choices=("deterministic", "live"), required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--case-delay", type=float, default=None)
    parser.add_argument("--mode-cooldown", type=float, default=None)
    args = parser.parse_args()
    report = run_evaluation(
        args.mode,
        output_path=args.output,
        case_delay=args.case_delay,
        mode_cooldown=args.mode_cooldown,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
