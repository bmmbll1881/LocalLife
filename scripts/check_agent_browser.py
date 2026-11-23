"""Run Chromium against LocalLife with isolated real MySQL and Redis."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from scripts.agent_recovery_cases import isolated_environment
from scripts.check_step11_model_http import summarize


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
    with isolated_environment(real_model=args.real_model is not None) as server:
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
