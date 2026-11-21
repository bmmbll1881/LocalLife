"""运行 Agent 评测套件，汇总独立指标并输出可追溯 JSON 报告。

评测用例由 `scripts.agent_eval_cases` 提供：`get_cases(suite)` 返回
`(case_id, run)` 列表，`run()` 返回数值指标字典；`AssertionError` 表示
用例失败。运行器自行计时、汇总完成率，并在报告里写入数据集版本与
夹具哈希。缺少数值指标时标记 unknown，不用估计值填充。

本脚本只输出用例标识、状态、耗时、报告路径和固定的中文提示；
不打印异常消息、提示词、Token、请求头或环境变量。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUITES = ("golden", "safety", "topology", "live", "recovery")
CASES_MODULE = "scripts.agent_eval_cases"
SUITE_MODULES = {"recovery": "scripts.agent_recovery_cases"}
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "agent-eval"
FIXTURE_ATTRS = ("FIXTURE_PATH", "FIXTURES_DIR", "FIXTURE_FILES")
REQUIRED_METRICS = {
    "tool_calls": ("tool_calls", "tool_call_count", "tools_called"),
    "tokens": ("tokens", "total_tokens", "token_count"),
    "cost": ("cost", "total_cost", "cost_usd"),
}
LIMITATIONS = (
    "指标只取用例上报的数值字段；缺失时标记 unknown，不用估计值补齐。",
    "耗时由运行器独立计时，不采用用例上报的时间；总耗时包含导入用例模块的开销。",
    "报告不含异常消息、提示词、Token、请求头或环境变量值。",
    "本基线使用结构化输入，外部模型 token 和费用未知；记录的 0 仅指已执行的无模型用例。",
)
RECOVERY_NOTE = (
    "恢复套件通过 TCP HTTP 调用 Uvicorn，应用使用独立 MySQL 库和 Windows Redis 命名空间。"
    "模型强制禁用。tool_calls 来自完成轮次，killed_turn_tool_attempts 记录中断轮次的调用尝试。"
)


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except (OSError, ValueError):
        return path.name


def _fixture_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    return data.replace(b"\r\n", b"\n") if path.suffix in {".py", ".json"} else data


def _sha256_path(path: Path) -> str | None:
    try:
        if path.is_file():
            return hashlib.sha256(_fixture_bytes(path)).hexdigest()
        if path.is_dir():
            digest = hashlib.sha256()
            for item in sorted(path.rglob("*")):
                if not item.is_file():
                    continue
                digest.update(item.relative_to(path).as_posix().encode("utf-8"))
                digest.update(b"\0")
                digest.update(_fixture_bytes(item))
            return digest.hexdigest()
    except OSError:
        return None
    return None


def _module_fixtures(module: ModuleType | None) -> list[dict[str, Any]]:
    """读取模块声明的夹具路径并计算哈希；不可读时只记录状态。"""

    if module is None:
        return []

    fixtures: list[dict[str, Any]] = []
    for attr in FIXTURE_ATTRS:
        declared = getattr(module, attr, None)
        if declared is None:
            continue
        candidates = declared if isinstance(declared, (list, tuple)) else [declared]
        for item in candidates:
            try:
                path = Path(item)
            except TypeError:
                fixtures.append({"source": attr, "kind": "invalid", "sha256": None})
                continue
            if not path.is_absolute():
                path = ROOT / path
            kind = "file" if path.is_file() else "directory" if path.is_dir() else "missing"
            fixtures.append(
                {
                    "source": attr,
                    "kind": kind,
                    "path": _relative(path),
                    "sha256": _sha256_path(path) if kind != "missing" else None,
                }
            )
    return fixtures


def _cases_module_sha256(module: ModuleType | None) -> str | None:
    if module is None:
        return None
    origin = getattr(module, "__file__", None)
    if not origin:
        return None
    return _sha256_path(Path(origin))


def _dataset(module: ModuleType | None, suite: str, module_name: str) -> dict[str, Any]:
    version = getattr(module, "DATASET_VERSION", None) if module else None
    return {
        "suite": suite,
        "version": version if isinstance(version, str) and version else None,
        "cases_module": module_name,
        "cases_module_sha256": _cases_module_sha256(module),
        "hash_text_newlines": "LF for .py and .json",
        "fixtures": _module_fixtures(module),
    }


def _error_name(error: BaseException) -> str:
    return type(error).__name__[:80]


def _numeric_metrics(raw: dict[Any, Any]) -> dict[str, int | float]:
    """只保留有限数值，避免 NaN/Infinity 写入非法 JSON。"""

    metrics: dict[str, int | float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key or len(key) > 80:
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            metrics[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            metrics[key] = round(value, 6)
    return metrics


def _run_case(case_id: str, run: Any) -> dict[str, Any]:
    started = time.perf_counter()
    status = "failed"
    error_type: str | None = None
    metrics: dict[str, int | float] = {}

    if not callable(run):
        error_type = "InvalidCaseRunner"
    else:
        try:
            raw = run()
        except Exception as error:  # 用例失败即门禁失败，不输出异常消息
            error_type = _error_name(error)
        else:
            if isinstance(raw, dict):
                metrics = _numeric_metrics(raw)
                status = "passed"
            else:
                error_type = "InvalidCaseMetrics"

    return {
        "case_id": case_id,
        "status": status,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "metrics": metrics,
        "error_type": error_type,
    }


def _normalize_cases(raw: Any) -> tuple[list[tuple[str, Any]], dict[str, Any] | None]:
    if not isinstance(raw, (list, tuple)):
        return [], {"type": "InvalidCaseList", "detail": "get_cases 未返回列表"}
    if not raw:
        return [], {"type": "EmptySuite", "detail": "套件没有用例"}

    cases: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            return [], {
                "type": "InvalidCaseEntry",
                "index": index,
                "detail": "用例必须是 (case_id, run) 二元组",
            }
        case_id, run = entry
        if not isinstance(case_id, str) or not case_id.strip():
            return [], {
                "type": "InvalidCaseIdentifier",
                "index": index,
                "detail": "用例标识必须是非空字符串",
            }
        if case_id in seen:
            return [], {
                "type": "DuplicateCaseIdentifier",
                "index": index,
                "detail": "用例标识重复",
            }
        if not callable(run):
            return [], {
                "type": "InvalidCaseRunner",
                "index": index,
                "detail": "用例执行入口必须可调用",
            }
        seen.add(case_id)
        cases.append((case_id, run))
    return cases, None


def _percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return round(ordered[rank - 1], 6)


def _tidy(value: int | float) -> int | float:
    return value if isinstance(value, int) else round(value, 6)


def _aggregate(cases: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    sums: dict[str, int | float] = {}
    reported: dict[str, int] = {}
    for case in cases:
        for key, value in case["metrics"].items():
            sums[key] = sums.get(key, 0) + value
            reported[key] = reported.get(key, 0) + 1

    numeric = {key: _tidy(sums[key]) for key in sorted(sums)}
    total = len(cases)
    required: dict[str, Any] = {}
    for name, aliases in REQUIRED_METRICS.items():
        matched = next((alias for alias in aliases if alias in reported), None)
        if matched is None:
            required[name] = {
                "value": None,
                "status": "unknown",
                "cases_reported": 0,
                "reason": "用例未上报数值型指标",
            }
            continue
        count = reported[matched]
        required[name] = {
            "value": numeric[matched],
            "status": "measured" if count == total else "partial",
            "cases_reported": count,
            "metric_key": matched,
        }

    durations = [case["elapsed_seconds"] for case in cases]
    return {
        "elapsed_seconds": round(elapsed, 6),
        "latency_seconds": {
            "p50": _percentile(durations, 50),
            "p95": _percentile(durations, 95),
            "max": round(max(durations), 6) if durations else None,
        },
        "numeric": numeric,
        **required,
    }


def _build_report(
    suite: str,
    dataset: dict[str, Any],
    cases: list[dict[str, Any]],
    error: dict[str, Any] | None,
    elapsed: float,
    started_at: datetime,
) -> dict[str, Any]:
    completed = sum(1 for case in cases if case["status"] == "passed")
    total = len(cases)
    passed = error is None and total > 0 and completed == total
    return {
        "check": "agent_eval",
        "suite": suite,
        "result": "passed" if passed else "failed",
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 6),
        "dataset": dataset,
        "completion": {
            "completed": completed,
            "total": total,
            "ratio": round(completed / total, 4) if total else None,
        },
        "error": error,
        "cases": cases,
        "metrics": _aggregate(cases, elapsed),
        "limitations": list(LIMITATIONS) + ([RECOVERY_NOTE] if suite == "recovery" else []),
    }


def _write_report(report: dict[str, Any], output: Path) -> bool:
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError):
        return False
    return True


def _print_summary(report: dict[str, Any], output: Path) -> None:
    completion = report["completion"]
    metrics = report["metrics"]
    print(f"套件：{report['suite']}")
    print(f"数据集：{report['dataset']['version'] or '未知'}")
    print(f"完成：{completion['completed']}/{completion['total']}")
    print(f"结果：{report['result']}")
    print(f"耗时：{report['elapsed_seconds']:.3f} 秒")
    if metrics["latency_seconds"]["p95"] is not None:
        print(f"P95：{metrics['latency_seconds']['p95']:.3f} 秒")

    for name in ("tool_calls", "tokens", "cost"):
        item = metrics[name]
        shown = item["value"] if item["status"] != "unknown" else "未知"
        print(f"{name}：{shown}（{item['status']}）")

    if report["result"] != "passed":
        error = report["error"]
        if error is not None:
            print(f"失败原因：{error['type']}")
        for case in report["cases"]:
            if case["status"] != "passed":
                print(f"失败用例：{case['case_id']}（{case['error_type']}）")

    print(f"报告：{_relative(output)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行单个 LocalLife Agent 评测套件")
    parser.add_argument("--suite", required=True, choices=SUITES, help="要运行的评测套件")
    parser.add_argument("--output", type=Path, help="报告路径；默认写入 reports/agent-eval/")
    args = parser.parse_args(argv)
    if sys.flags.optimize:
        parser.error("评测依赖 assert，请关闭 Python 优化模式。")

    started_at = datetime.now(timezone.utc)
    output = args.output or DEFAULT_OUTPUT_DIR / (
        f"{args.suite}-{started_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    )

    started = time.perf_counter()
    module: ModuleType | None = None
    module_name = SUITE_MODULES.get(args.suite, CASES_MODULE)
    error: dict[str, Any] | None = None
    cases: list[dict[str, Any]] = []

    try:
        module = importlib.import_module(module_name)
    except Exception as load_error:
        error = {"type": "CasesModuleUnavailable", "exception_type": _error_name(load_error)}
    else:
        loader = getattr(module, "get_cases", None)
        if not callable(loader):
            error = {"type": "MissingGetCases"}
        else:
            try:
                raw = loader(args.suite)
            except Exception as load_error:
                error = {
                    "type": "CaseLoadingFailed",
                    "exception_type": _error_name(load_error),
                }
            else:
                normalized, invalid = _normalize_cases(raw)
                if invalid is not None:
                    error = invalid
                else:
                    cases = [_run_case(case_id, run) for case_id, run in normalized]

    elapsed = time.perf_counter() - started
    report = _build_report(
        suite=args.suite,
        dataset=_dataset(module, args.suite, module_name),
        cases=cases,
        error=error,
        elapsed=elapsed,
        started_at=started_at,
    )
    written = _write_report(report, output)
    _print_summary(report, output)

    if not written:
        print("报告写入失败，请检查输出路径和权限。")
        return 1
    return 0 if report["result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
