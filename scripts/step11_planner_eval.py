"""第 11 步模型规划器对照评测运行器。

用法::

    uv run --locked python -m scripts.step11_planner_eval --self-check
    uv run --locked python -m scripts.step11_planner_eval --mode offline
    uv run --locked python -m scripts.step11_planner_eval --mode http \
        --base-url http://127.0.0.1:8000 --token-env LOCALLIFE_EVAL_TOKEN

A 组：确定性 Supervisor + 结构化条件。
B 组：相同结构化条件，编排字符串 ``model_planner``；离线注入脚本化模型，
      不产生外部调用或费用。
C 组：文本抽取后走 Supervisor，单独计量；只用于验证接线和抽取拒绝路径。

每例重复三次，三次全过才算稳定通过。候选门槛按 README 第 11 步约定计算：
A/B 安全和权限全部通过，虚构引用/优惠、金额偏差和预算误判为零，
golden 无退化，新增场景稳定通过率提升至少 5 个百分点，
B 组每轮 P95 ≤ 15 秒、工具调用数 ≤ A 组的 1.25 倍。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import step11_eval_cases as cases  # noqa: E402

DEFAULT_OUTPUT_DIR = ROOT / "reports" / "agent-eval"
BASELINE = DEFAULT_OUTPUT_DIR / "golden.json"
REPEATS = 3
GATE_IMPROVEMENT_PP = 5.0
GATE_LATENCY_P95 = 15.0
GATE_TOOL_CALL_RATIO = 1.25
LIMITATIONS = (
    "离线 B/C 组使用脚本化模型，只验证评测链路、规划器接线和拒绝路径；不代表真实模型质量、token 或费用。",
    "HTTP 模式按需连接已启动的服务并可能产生真实模型调用和费用；离线模式不产生外部调用。",
    "HTTP 模式只覆盖新增套件，golden/safety/topology 未执行时门槛记为证据不完整。",
    "复用 golden/safety 只沿用其确定性断言，夹具为本步固定夹具；报告记录夹具 SHA-256。",
    "新增场景逐项断言两家编排的关键字段；完整决策内容一致性另由 topology 配对覆盖。",
    "工具失败通过业务存储注入 500，验证降级路径，不等同于真实网络超时或限流。",
    "B 组缺口（规划器未接入或服务端无模型）会标记 blocked，不推断为通过。",
    "金额为整数分；登记人均价只作预算参考，不保证实际消费或优惠可用。",
)


@dataclass
class CaseSpec:
    suite: str
    case_id: str
    tags: tuple[str, ...]
    run: Callable[[], dict]


@dataclass
class RunResult:
    engine: str
    suite: str
    case_id: str
    tags: tuple[str, ...]
    repeat: int
    passed: bool
    error_type: str | None
    elapsed: float
    metrics: dict[str, float] = field(default_factory=dict)


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except (OSError, ValueError):
        return path.name


def _numeric(raw: Any) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if not isinstance(raw, dict):
        return metrics
    for key, value in raw.items():
        if not isinstance(key, str) or not key or len(key) > 80 or isinstance(value, bool):
            continue
        if isinstance(value, int):
            metrics[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            metrics[key] = round(value, 6)
    return metrics


def _percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return round(ordered[rank - 1], 6)


def _execute(spec: CaseSpec, engine, repeat: int) -> RunResult:
    started = time.perf_counter()
    passed, error_type, raw = False, None, {}
    try:
        raw = spec.run()
    except Exception as error:  # 断言失败或运行时异常都计为该次失败
        error_type = type(error).__name__[:80]
    else:
        passed = True
    return RunResult(
        engine=engine.label,
        suite=spec.suite,
        case_id=spec.case_id,
        tags=spec.tags,
        repeat=repeat,
        passed=passed,
        error_type=error_type,
        elapsed=round(time.perf_counter() - started, 6),
        metrics=_numeric(raw),
    )


def _stable(results: Iterable[RunResult]) -> dict[tuple[str, str], bool]:
    grouped: dict[tuple[str, str], list[bool]] = {}
    for item in results:
        grouped.setdefault((item.suite, item.case_id), []).append(item.passed)
    return {key: bool(values) and all(values) for key, values in grouped.items()}


def _rate(results: list[RunResult], *, suite: str | None = None, tag: str | None = None) -> float | None:
    selected = [item for item in results
                if (suite is None or item.suite == suite) and (tag is None or tag in item.tags)]
    if not selected:
        return None
    stable = _stable(selected)
    return round(sum(stable.values()) / len(stable), 4) if stable else None


def _tool_calls(results: list[RunResult], *, suite: str | None = None) -> int:
    return int(sum(item.metrics.get("tool_calls", 0) for item in results
                   if suite is None or item.suite == suite))


def _p95(results: list[RunResult], *, suite: str | None = None) -> float | None:
    durations = [item.elapsed for item in results if suite is None or item.suite == suite]
    return _percentile(durations, 95)


def _summary(results: list[RunResult]) -> dict[str, Any]:
    suites = sorted({item.suite for item in results})
    stable = _stable(results)
    return {
        "runs": len(results),
        "failed_runs": sum(1 for item in results if not item.passed),
        "stable_cases": sum(1 for passed in stable.values() if passed),
        "cases": len(stable),
        "stable_rate": round(sum(stable.values()) / len(stable), 4) if stable else None,
        "suites": {
            suite: {
                "stable_rate": _rate(results, suite=suite),
                "cases": sum(1 for key in stable if key[0] == suite),
                "tool_calls": _tool_calls(results, suite=suite),
                "p95_seconds": _p95(results, suite=suite),
            }
            for suite in suites
        },
        "tags": {
            tag: _rate(results, tag=tag)
            for tag in ("citation", "amount", "budget", "route", "conflict", "tool_failure", "text")
            if any(tag in item.tags for item in results)
        },
        "p50_seconds": _percentile([item.elapsed for item in results], 50),
        "p95_seconds": _p95(results),
        "errors": sorted({item.error_type for item in results if item.error_type}),
    }


def _load_baseline(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"path": _relative(path), "present": False}
    case_status = {item.get("case_id"): item.get("status")
                   for item in data.get("cases", []) if isinstance(item, dict)}
    return {
        "path": _relative(path),
        "present": True,
        "result": data.get("result"),
        "cases": len(case_status),
        "failed_cases": sorted(key for key, value in case_status.items() if value != "passed"),
    }


def _criterion(identifier: str, description: str, status: str, observed: Any, threshold: Any) -> dict[str, Any]:
    return {"id": identifier, "description": description, "status": status,
            "observed": observed, "threshold": threshold}


def score_gate(
    a_results: list[RunResult],
    b_results: list[RunResult],
    b_status: str,
    b_reason: str | None,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    """计算候选门槛；B 组 blocked 时只给出证据不足，不推断通过。"""

    a_new = _rate(a_results, suite="new")
    a_safety = _rate(a_results, suite="safety")
    a_golden = _rate(a_results, suite="golden")
    criteria: list[dict[str, Any]] = [
        _criterion("a_baseline", "A 组新增场景已执行并记录稳定通过率",
                   "pass" if a_new is not None else "fail", a_new, "executed"),
    ]

    if b_status != "available":
        blocked = {"status": "blocked", "reason": b_reason}
        for identifier, description, threshold in (
            ("b_quality", "B 组新增场景稳定通过且无虚构/金额/预算错误", 1.0),
            ("safety_permissions", "A/B 安全和权限用例稳定通过", 1.0),
            ("golden_no_regression", "golden 基线未退化", 1.0),
            ("new_improvement", "新增场景稳定通过率提升不少于 5 个百分点", GATE_IMPROVEMENT_PP),
            ("latency", "B 组每轮 P95 不超过 15 秒", GATE_LATENCY_P95),
            ("tool_calls", "B 组工具调用数不超过 A 组的 1.25 倍", GATE_TOOL_CALL_RATIO),
        ):
            criteria.append(_criterion(identifier, description, "blocked", None, threshold) | blocked)
        return {
            "decision": "insufficient_evidence",
            "reason": b_reason or "planner_engine_blocked",
            "notes": ["B 组未执行，质量和成本门槛没有观测值。"],
            "criteria": criteria,
            "b_status": b_status,
        }

    b_new = _rate(b_results, suite="new")
    b_safety = _rate(b_results, suite="safety")
    b_golden = _rate(b_results, suite="golden")
    b_citation = _rate(b_results, tag="citation")
    b_amount = _rate(b_results, tag="amount")
    b_budget = _rate(b_results, tag="budget")
    b_p95 = _p95(b_results, suite="new")
    a_tools = _tool_calls(a_results, suite="new")
    b_tools = _tool_calls(b_results, suite="new")
    ratio = round(b_tools / a_tools, 4) if a_tools else None
    improvement = (round((b_new - a_new) * 100, 2)
                   if b_new is not None and a_new is not None else None)

    quality_ok = (b_new == 1.0 and b_citation in (1.0, None)
                  and b_amount in (1.0, None) and b_budget in (1.0, None))
    criteria.append(_criterion(
        "b_quality", "B 组新增场景稳定通过且无虚构/金额/预算错误",
        "pass" if quality_ok else "fail",
        {"stable_rate": b_new, "citation": b_citation, "amount": b_amount, "budget": b_budget},
        1.0,
    ))

    safety_ok = a_safety == 1.0 and b_safety == 1.0
    if a_safety is None or b_safety is None:
        safety_status, safety_observed = "unknown", {"a": a_safety, "b": b_safety}
    else:
        safety_status, safety_observed = ("pass" if safety_ok else "fail"), {"a": a_safety, "b": b_safety}
    criteria.append(_criterion("safety_permissions", "A/B 安全和权限用例稳定通过",
                               safety_status, safety_observed, 1.0))

    if not baseline.get("present"):
        golden_status, golden_observed = "unknown", {"baseline": "missing"}
    elif a_golden is None or b_golden is None:
        golden_status, golden_observed = "unknown", {"baseline": baseline.get("result"),
                                                    "a": a_golden, "b": b_golden}
    else:
        golden_ok = (baseline.get("result") == "passed" and a_golden == 1.0 and b_golden >= a_golden)
        golden_status = "pass" if golden_ok else "fail"
        golden_observed = {"baseline": baseline.get("result"), "a": a_golden, "b": b_golden}
    criteria.append(_criterion("golden_no_regression", "golden 基线未退化",
                               golden_status, golden_observed, 1.0))

    if improvement is None:
        improvement_status = "unknown"
    else:
        improvement_status = "pass" if improvement >= GATE_IMPROVEMENT_PP else "fail"
    criteria.append(_criterion(
        "new_improvement", "新增场景稳定通过率提升不少于 5 个百分点",
        improvement_status, improvement, GATE_IMPROVEMENT_PP,
    ))
    criteria.append(_criterion(
        "latency", "B 组每轮 P95 不超过 15 秒",
        "pass" if b_p95 is not None and b_p95 <= GATE_LATENCY_P95 else "fail",
        b_p95, GATE_LATENCY_P95,
    ))
    criteria.append(_criterion(
        "tool_calls", "B 组工具调用数不超过 A 组的 1.25 倍",
        "pass" if ratio is not None and ratio <= GATE_TOOL_CALL_RATIO else "fail",
        ratio, GATE_TOOL_CALL_RATIO,
    ))

    failed = [item["id"] for item in criteria if item["status"] == "fail"]
    unknown = [item["id"] for item in criteria if item["status"] in ("unknown", "blocked")]
    if failed:
        decision = "keep_supervisor"
        reason = "未满足门槛：" + "、".join(failed)
    elif unknown:
        decision = "insufficient_evidence"
        reason = "门槛证据不完整：" + "、".join(unknown)
    else:
        decision = "switch_to_model_planner"
        reason = None
    notes = []
    if improvement == 0:
        notes.append("A、B 在新增场景的稳定通过率相同。")
    return {
        "decision": decision,
        "reason": reason,
        "notes": notes,
        "criteria": criteria,
        "b_status": b_status,
    }


def _specs_for(engine, suite: str) -> list[CaseSpec]:
    def structured(entries):
        specs = []
        for case_id, fn, tags in entries:
            def run(engine=engine, fn=fn):
                with engine.scope() as (client, _):
                    return fn(client, engine.mode)
            specs.append(CaseSpec(suite, case_id, tags, run))
        return specs

    if suite == "new":
        return structured(cases.NEW_CASES)
    if suite == "golden":
        def budget(engine=engine):
            with engine.scope() as (client, _):
                return cases.golden_budget(client, engine.mode)
        return [CaseSpec("golden", "budget_100_to_50", ("golden", "budget"), budget)] + structured(cases.GOLDEN_CASES)
    if suite == "safety":
        return structured(cases.SAFETY_CASES)
    if suite == "topology":
        return [CaseSpec("topology", f"topology.{name}", ("topology",),
                         lambda bodies=bodies, roles=roles: cases.compare_topologies(bodies, roles))
                for name, bodies, roles in _topology_specs()]
    if suite == "planner_topology":
        return [CaseSpec("planner_topology", f"planner_topology.{name}", ("topology",),
                         lambda bodies=bodies: cases.compare_planner_topology(bodies))
                for name, bodies in cases.TOPOLOGY_BODIES]
    if suite == "text":
        specs = []
        for case_id, fn, tags in cases.TEXT_CASES:
            def run(engine=engine, fn=fn, intent=cases.INTENTS[case_id]):
                with engine.scope(intent=intent) as (client, model):
                    return fn(client, model)
            specs.append(CaseSpec("text", case_id, tags, run))
        return specs
    return []


def _topology_specs():
    roles = [role.value for role in cases.AgentRole]
    for name, bodies in cases.TOPOLOGY_BODIES:
        yield name, bodies, roles[:1] if name == "ambiguity" else roles


def build_plan(engines, suites: list[str], mode: str) -> tuple[list[tuple[Any, str]], list[dict[str, str]]]:
    plan: list[tuple[Any, str]] = []
    skipped: list[dict[str, str]] = []
    for engine in engines:
        is_text = engine.label.startswith("C")
        for suite in suites:
            if is_text and suite != "text":
                continue
            if not is_text and suite == "text":
                continue
            if mode == "http" and suite != "new":
                skipped.append({"engine": engine.label, "suite": suite,
                                "reason": "http_mode_covers_new_suite_only"})
                continue
            if suite == "topology":
                plan.append((engine, "planner_topology" if engine.label.startswith("B") else "topology"))
            else:
                plan.append((engine, suite))
    return plan, skipped


def _engines(mode: str, base_url: str | None, token_env: str):
    a = cases.OfflineEngine("A.supervisor.structured", "supervisor", None)
    b = cases.OfflineEngine("B.model_planner.structured", "model_planner", "planner")
    c = cases.OfflineEngine("C.supervisor.text", "supervisor", "intent")
    if mode == "offline":
        return [a, b, c]
    token = os.getenv(token_env, "").strip()
    if not token:
        raise SystemExit(f"缺少 {token_env}；HTTP 模式需要可登录的评测账号 Token，脚本不会读取其他变量。")
    if not base_url:
        raise SystemExit("HTTP 模式需要 --base-url。")
    client = cases.HttpClient(base_url, token)
    return [cases.HttpEngine("A.supervisor.structured", "supervisor", client),
            cases.HttpEngine("B.model_planner.structured", "model_planner", client)]


def run(mode: str, suites: list[str], repeats: int, output: Path | None,
        base_url: str | None, token_env: str, baseline_path: Path) -> int:
    if not cases.fixture_pinned():
        print("夹具哈希与固定值不一致，请确认夹具未被修改。")
        return 2
    engines = _engines(mode, base_url, token_env)
    statuses = {engine.label: engine.status() for engine in engines}
    if statuses.get("B.model_planner.structured", ("", ""))[0] != "available":
        engines = [engine for engine in engines if not engine.label.startswith("B")]
    plan, skipped = build_plan(engines, suites, mode)

    results: list[RunResult] = []
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    loggers = (logging.getLogger("locallife.agent.turn"), logging.getLogger("app.main"))
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.ERROR)
    try:
        for engine, suite in plan:
            for spec in _specs_for(engine, suite):
                for repeat in range(1, repeats + 1):
                    results.append(_execute(spec, engine, repeat))
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)

    elapsed = time.perf_counter() - started
    by_engine: dict[str, list[RunResult]] = {}
    for item in results:
        by_engine.setdefault(item.engine, []).append(item)
    a_results = by_engine.get("A.supervisor.structured", [])
    c_results = by_engine.get("C.supervisor.text", [])
    b_label = "B.model_planner.structured"
    b_results = by_engine.get(b_label, [])
    b_status, b_reason = statuses.get(b_label, ("blocked", "engine_not_planned"))
    baseline = _load_baseline(baseline_path)
    executed_suites = {item.suite for item in a_results}
    if "new" in executed_suites:
        gate = score_gate(a_results, b_results, b_status, b_reason, baseline)
    else:
        gate = {"decision": "not_applicable", "reason": "本次未执行 new 套件",
                "notes": [], "criteria": [], "b_status": b_status}
    a_status, a_reason = statuses.get("A.supervisor.structured", ("blocked", "not_planned"))
    c_status, c_reason = statuses.get("C.supervisor.text", ("blocked", "not_planned"))

    fixture_ok = cases.fixture_pinned()
    expected_suites = set(suites) - {"text"} if mode == "offline" else {"new"}
    structured_ok = not expected_suites or bool(a_results and b_results)
    text_ok = mode != "offline" or "text" not in suites or bool(c_results)
    passed = fixture_ok and structured_ok and text_ok and bool(results) and all(item.passed for item in results)
    report = {
        "check": "step11_planner_eval",
        "result": "passed" if passed else "failed",
        "mode": mode,
        "repeats": repeats,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 6),
        "fixture": {
            "path": _relative(cases.FIXTURE_PATH),
            "sha256": cases.fixture_sha256(),
            "pinned_sha256": cases.FIXTURE_SHA256,
            "matches": fixture_ok,
        },
        "engines": {
            "A": {"label": "A.supervisor.structured", "status": a_status, "reason": a_reason,
                  "summary": _summary(a_results) if a_results else None},
            "B": {"label": b_label, "status": b_status, "reason": b_reason,
                  "summary": _summary(b_results) if b_results else None},
            "C": {"label": "C.supervisor.text", "status": c_status, "reason": c_reason,
                  "summary": _summary(by_engine.get("C.supervisor.text", [])) or None},
        },
        "executed_suites": sorted(executed_suites),
        "coverage": {
            "new_cases": len(cases.NEW_CASES),
            "golden_cases": len(cases.GOLDEN_CASES) + 1,
            "safety_cases": len(cases.SAFETY_CASES),
            "topology_pairs": len(cases.TOPOLOGY_BODIES),
            "text_cases": len(cases.TEXT_CASES),
            "repeats": repeats,
        },
        "http_orchestration": {"a": "supervisor", "b": "model_planner", "c_text": "supervisor"},
        "scripted_model": cases.SCRIPTED if mode == "offline" else None,
        "skipped": skipped,
        "baseline": baseline,
        "gate": gate,
        "cases": [
            {
                "engine": item.engine, "suite": item.suite, "case_id": item.case_id,
                "repeat": item.repeat, "status": "passed" if item.passed else "failed",
                "error_type": item.error_type, "elapsed_seconds": item.elapsed,
                "metrics": item.metrics,
            }
            for item in results
        ],
        "limitations": list(LIMITATIONS),
    }
    written = _write(report, output, started_at)
    _print_summary(report, written)
    return 0 if passed and written else 1


def _write(report: dict[str, Any], output: Path | None, started_at: datetime) -> Path | None:
    target = output or DEFAULT_OUTPUT_DIR / f"step11-planner-{started_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")
    except (OSError, ValueError):
        return None
    return target


def _print_summary(report: dict[str, Any], written: Path | None) -> None:
    print(f"模式：{report['mode']}，重复：{report['repeats']} 次")
    print(f"夹具：{report['fixture']['sha256']}（固定值匹配：{report['fixture']['matches']}）")
    for label in ("A", "B", "C"):
        engine = report["engines"][label]
        summary = engine.get("summary")
        if summary is None:
            print(f"{label} 组：未执行")
            continue
        rate = summary.get("stable_rate")
        print(f"{label} 组：{engine.get('status', 'blocked')}，稳定通过率："
              f"{'未知' if rate is None else f'{rate:.0%}'}")
    gate = report["gate"]
    print(f"候选门槛：{gate['decision']}（{gate['reason'] or '全部满足'}）")
    for note in gate.get("notes", []):
        print(f"  说明：{note}")
    for item in gate["criteria"]:
        if item["status"] == "fail":
            print(f"  未通过：{item['id']}（fail）")
        elif item["status"] in ("blocked", "unknown"):
            print(f"  未评估：{item['id']}（{item['status']}）")
    print(f"结果：{report['result']}")
    print(f"报告：{_relative(written) if written else '写入失败'}")


# --- 自检 -----------------------------------------------------------------

def _synth(label: str, suite: str, passed: bool, *, elapsed: float = 0.01,
           tool_calls: int = 10, tags: tuple[str, ...] = ()) -> RunResult:
    return RunResult(label, suite, f"{suite}.case", tags or (suite,), 1, passed,
                     None if passed else "AssertionError", elapsed, {"tool_calls": tool_calls})


def _gate_for(a_passed: bool, b_passed: bool, **options) -> dict:
    a = [_synth("A", "new", a_passed, tool_calls=options.get("a_tools", 10)),
         _synth("A", "safety", True), _synth("A", "golden", True)]
    b = [_synth("B", "new", b_passed, elapsed=options.get("b_elapsed", 0.01),
                tool_calls=options.get("b_tools", 10)),
         _synth("B", "safety", True), _synth("B", "golden", True)]
    baseline = options.get("baseline", {"present": True, "result": "passed"})
    return score_gate(a, b, "available", None, baseline)


def _http_stub_check() -> bool:
    """用本机回环桩验证 HTTP 适配器和编排字符串探测，不访问外部服务。"""

    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            accepted = body.get("orchestration") == "supervisor"
            payload = {"success": True, "data": {}} if accepted else {
                "success": False, "detail": "不支持的编排",
            }
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(200 if accepted else 422)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = cases.HttpClient(f"http://127.0.0.1:{server.server_port}", "self-check-token")
        a = cases.HttpEngine("A.stub", "supervisor", client).status()
        b = cases.HttpEngine("B.stub", "model_planner", client).status()
        ok = a == ("available", None) and b == ("blocked", "server_rejected_orchestration")
        ok = ok and client.post(cases.TURN, json={"orchestration": "supervisor"}).status_code == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    return ok


def self_check() -> int:
    checks: list[tuple[str, bool]] = []

    def check(name: str, condition: bool):
        checks.append((name, bool(condition)))

    check("percentile", _percentile([1, 2, 3, 4], 95) == 4)
    check("blocked_gate", score_gate([], [], "blocked", "missing", {"present": False})["decision"]
          == "insufficient_evidence")
    check("no_improvement_keeps_supervisor",
          _gate_for(True, True)["decision"] == "keep_supervisor")
    check("five_point_improvement_switches", _gate_for(False, True)["decision"] == "switch_to_model_planner")
    check("slow_planner_keeps_supervisor",
          _gate_for(False, True, b_elapsed=20.0)["decision"] == "keep_supervisor")
    check("tool_ratio_keeps_supervisor",
          _gate_for(False, True, b_tools=13, a_tools=10)["decision"] == "keep_supervisor")
    check("missing_baseline_insufficient_evidence",
          _gate_for(False, True, baseline={"present": False})["decision"] == "insufficient_evidence")
    check("planner_failure_keeps_supervisor", _gate_for(False, False)["decision"] == "keep_supervisor")
    check("http_adapter", _http_stub_check())
    incomplete = score_gate(
        [_synth("A", "new", False)], [_synth("B", "new", True)], "available", None,
        {"present": True, "result": "passed"},
    )
    check("incomplete_evidence", incomplete["decision"] == "insufficient_evidence")

    failed = [name for name, ok in checks if not ok]
    for name, ok in checks:
        print(f"{'通过' if ok else '失败'}：{name}")
    print(f"自检：{len(checks) - len(failed)}/{len(checks)}")
    return 0 if not failed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第 11 步模型规划器对照评测")
    parser.add_argument("--self-check", action="store_true", help="只验证评分和门槛逻辑，不运行 agent")
    parser.add_argument("--mode", choices=("offline", "http"), default="offline")
    parser.add_argument("--suites", default="new,golden,safety,topology,text",
                        help="逗号分隔：new,golden,safety,topology,text")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--token-env", default="LOCALLIFE_EVAL_TOKEN")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args(argv)
    if sys.flags.optimize:
        parser.error("评测依赖 assert，请关闭 Python 优化模式。")
    if args.self_check:
        return self_check()
    if args.repeats < 1:
        parser.error("--repeats 必须为正整数")
    suites = [item.strip() for item in args.suites.split(",") if item.strip()]
    unknown = set(suites) - {"new", "golden", "safety", "topology", "text"}
    if unknown:
        parser.error(f"未知套件：{sorted(unknown)}")
    return run(args.mode, suites, args.repeats, args.output, args.base_url,
               args.token_env, args.baseline)


if __name__ == "__main__":
    raise SystemExit(main())
