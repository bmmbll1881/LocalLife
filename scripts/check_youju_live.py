"""Check the configured Youju stdio service through isolated LocalLife HTTP and browser."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

from scripts.isolated_env import BASE, _client, _data, _login, _turn, isolated_environment


def _run(report, browser):
    os.environ["LOCALLIFE_RECOVERY_REAL_YOUJU"] = "1"
    try:
        with isolated_environment(real_model=True) as server:
            server.start()
            with _client(server, 40) as client:
                token, _ = _login(client, "13910790001")
                body = {"orchestration": "single_agent", "conditions": BASE}
                assert _turn(client, "", body).status_code == 401
                started = time.monotonic()
                response = _turn(client, token, body, key="live-youju")
                report["duration_ms"] = round((time.monotonic() - started) * 1000)
                data = _data(response)
                pages = {page["shop_id"]: page for page in data["decision"]["evidence"]}
                selected = pages[1].get("knowledge", {})
                report["shop_1"] = {"status": selected.get("status"), "reason": selected.get("reason"),
                                    "failure_type": selected.get("failure_type"), "run_id": selected.get("run_id"),
                                    "trace_id": selected.get("trace_id")}
                assert pages[2]["knowledge"]["refused"] and pages[3]["knowledge"]["refused"]
                report["other_shop_scope_denied"] = True
                assert pages[1]["items"][0]["source_id"] == 101
                report["business_note_preserved"] = True
                assert selected["status"] == "success" and not selected["refused"]
                assert selected["run_id"] and selected["trace_id"] and selected["citations"]
                report["citations"] = [{
                    "reference": item["reference"], "document_id": item["document_id"], "filename": item["filename"],
                    "chunk_id": item["chunk_id"], "excerpt_sha256": sha256(item["excerpt"].encode()).hexdigest(),
                    "start": item["start"], "end": item["end"],
                } for item in selected["citations"]]
                assert all(not item["verified"] for item in selected["citations"])
                replay = _turn(client, token, body, key="live-youju")
                assert replay.content == response.content
                report["replay_matches_bytes"] = True
            if browser:
                subprocess.run(["node", str(Path(__file__).with_name("check_agent_browser.cjs")), server.base_url,
                                "--youju"], check=True, timeout=80)
                report["browser_sources_visible"] = True
    finally:
        os.environ.pop("LOCALLIFE_RECOVERY_REAL_YOUJU", None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    report = {"observed_at": datetime.now(timezone.utc).isoformat(), "passed": False}
    try:
        if not os.getenv("LOCALLIFE_RAG_MCP_COMMAND"):
            raise RuntimeError("MCP command must be explicitly configured")
        _run(report, args.browser)
        report["passed"] = True
    except Exception as error:
        report["failure"] = type(error).__name__
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
