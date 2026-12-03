"""Run Chromium against LocalLife with isolated real MySQL and Redis."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from scripts.isolated_env import isolated_environment


def summarize(rows):
    durations = sorted(row["duration_ms"] for row in rows)
    return {
        "rounds": len(rows), "passed": sum(row["passed"] for row in rows),
        "route_passed": (
            sum(row.get("route_passed", False) for row in rows)
            if any("route_passed" in row for row in rows) else None
        ),
        "http_errors": sum(not 200 <= row["http"] < 300 for row in rows),
        "p50_ms": durations[(len(durations) - 1) // 2] if durations else None,
        "p95_ms": durations[(95 * len(durations) + 99) // 100 - 1] if durations else None,
        "tool_calls": (
            sum(row["tool_calls"] for row in rows)
            if rows and all(row.get("tool_calls") is not None for row in rows) else None
        ),
        "model_attempts": sum(row["attempts"] or 0 for row in rows),
        "retries": sum(max(0, (row["attempts"] or 0) - (row["calls"] or 0)) for row in rows),
        "usage_responses": sum(row["usage_responses"] or 0 for row in rows),
        "input_tokens": sum(row["input_tokens"] or 0 for row in rows),
        "output_tokens": sum(row["output_tokens"] or 0 for row in rows),
    }


def enrich_model_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        row | {
            "passed": row["ui_ok"] and row["model_attempts"] is not None
            and row["model_attempts"] > 0 and not row["errors"],
            "attempts": row["model_attempts"], "calls": row["model_calls"],
        }
        for row in report["rounds"]
    ]
    report.update(
        configured_model=os.getenv("LOCALLIFE_AGENT_MODEL"), summary=summarize(rows),
        estimated_cost=None, cost_reason="No billing export or verified provider price for this configuration.",
    )
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--real-model", type=Path, metavar="REPORT")
    modes.add_argument("--planner-unavailable", action="store_true")
    modes.add_argument("--memory", type=Path, metavar="REPORT")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report is not None and not args.planner_unavailable:
        parser.error("--report requires --planner-unavailable")
    with isolated_environment(real_model=not args.planner_unavailable) as server:
        server.start()
        command = [
            "node", str(Path(__file__).with_suffix(".cjs")), server.base_url,
        ]
        if args.real_model is not None:
            command.append(str(args.real_model))
        elif args.planner_unavailable:
            command.append("--planner-unavailable")
            if args.report is not None:
                command.append(str(args.report))
        elif args.memory is not None:
            command.extend(["--memory", str(args.memory)])
        try:
            subprocess.run(command, check=True)
        finally:
            if args.real_model is not None and args.real_model.is_file():
                enrich_model_report(args.real_model)


if __name__ == "__main__":
    main()
