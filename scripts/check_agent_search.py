"""真实名称检索与证据工具联调，不调用模型。"""

import argparse
import asyncio
from datetime import datetime, timezone
from getpass import getpass
import json
import os
from pathlib import Path
import sys

import httpx2

from app.agent.business_client import BusinessAPIClient
from app.agent.tools import build_tools
from scripts.check_agent_evidence import require_success


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "agent-search-evidence-smoke.json"


def read_token() -> str:
    token = os.environ.get("LOCALLIFE_SMOKE_TOKEN", "").strip()

    if not token:
        if not sys.stdin.isatty():
            raise RuntimeError(
                "非交互执行必须设置 LOCALLIFE_SMOKE_TOKEN"
            )
        token = getpass("原始 Token（输入不显示）：").strip()

    if not token:
        raise RuntimeError("Token 不能为空")

    return token


async def main(keyword: str, max_shops: int) -> int:
    token = read_token()

    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "scope": "agent_search_evidence_live_smoke",
        "keyword": keyword,
        "selection": "名称检索第一页的前若干条，不代表推荐排名",
        "max_shops": max_shops,
        "status": "failed",
        "candidates": [],
        "limitations": [
            "本轮没有调用真实模型或 LangGraph。",
            "名称搜索未验证距离、预算或菜系匹配。",
            "探店笔记是未核验用户资料，不是商户保证。",
        ],
    }

    async with httpx2.AsyncClient(
        base_url="http://127.0.0.1:8081",
        timeout=5.0,
        follow_redirects=False,
        trust_env=False,
    ) as http:
        identity = require_success(
            await http.get(
                "/api/user/me",
                headers={"Authorization": f"Bearer {token}"},
            )
        )
        user = identity.get("data")
        if (
            not isinstance(user, dict)
            or type(user.get("id")) is not int
            or user["id"] <= 0
        ):
            raise RuntimeError("未取得有效登录身份")

        client = BusinessAPIClient(http, token=token)
        tools = {
            tool.name: tool
            for tool in build_tools(client)
        }

        search = await tools["search_shops"].ainvoke({
            "keyword": keyword,
            "current": 1,
        })

        if not search["success"]:
            report["search_error_code"] = search["error"]["code"]
        else:
            candidates = search["data"]["items"][:max_shops]
            failures = 0
            evidence_count = 0

            for shop in candidates:
                result = await tools["get_shop_evidence"].ainvoke({
                    "shop_id": shop["shop_id"],
                    "current": 1,
                })

                entry = {
                    "shop_id": shop["shop_id"],
                    "evidence_status": "failed",
                    "sources": [],
                }

                if not result["success"]:
                    failures += 1
                    entry["error_code"] = result["error"]["code"]
                else:
                    items = result["data"]["items"]
                    evidence_count += len(items)
                    entry["evidence_status"] = (
                        "nonempty" if items else "empty"
                    )
                    entry["limitations"] = (
                        result["data"]["limitations"]
                    )
                    entry["sources"] = [
                        {
                            "source_id": item["source_id"],
                            "shop_id": item["shop_id"],
                            "reference": item["source_reference"],
                            "url": item["source_url"],
                        }
                        for item in items
                    ]

                report["candidates"].append(entry)

            if not candidates:
                report["status"] = "completed_no_candidates"
            elif failures == len(candidates):
                report["status"] = "failed"
            elif failures:
                report["status"] = "partial_failure"
            elif evidence_count:
                report["status"] = "completed_with_evidence"
            else:
                report["status"] = "completed_empty_evidence"

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"状态：{report['status']}")
    print(f"已检查候选：{len(report['candidates'])}")
    print(f"报告：{REPORT_PATH}")

    return (
        1
        if report["status"] in {"failed", "partial_failure"}
        else 0
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keyword", required=True)
    parser.add_argument(
        "--max-shops",
        type=int,
        choices=range(1, 4),
        default=3,
    )
    args = parser.parse_args()

    keyword = args.keyword.strip()
    if not keyword or len(keyword) > 100:
        parser.error("--keyword 长度必须为 1–100")

    try:
        exit_code = asyncio.run(
            main(keyword, args.max_shops)
        )
    except (RuntimeError, ValueError, EOFError, httpx2.HTTPError) as error:
        # 不打印请求对象、响应正文或原始异常内容。
        print(f"联调中止：{type(error).__name__}")
        raise SystemExit(1) from None

    raise SystemExit(exit_code)