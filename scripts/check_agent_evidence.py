"""手动联调真实业务 API；报告不保存 Token 或笔记正文。"""

import argparse
import asyncio
from datetime import datetime, timezone
from getpass import getpass
import json
import os
from pathlib import Path
import sys

import httpx2

from app.agent.business_client import (
    BusinessAPIClient,
    BusinessAPIError,
)


ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8081"
REPORT_PATH = ROOT / "reports" / "agent-evidence-smoke.json"


def require_success(response: httpx2.Response) -> dict:
    """校验本脚本中辅助接口的响应。"""

    response.raise_for_status()
    try:
        body = response.json()
    except ValueError:
        raise RuntimeError("辅助接口没有返回合法 JSON") from None

    if not isinstance(body, dict):
        raise RuntimeError("辅助接口响应不是 JSON 对象")

    if body.get("success") is not True:
        raise RuntimeError("辅助接口返回业务失败")

    return body


def read_inputs(shop_id: int | None = None) -> tuple[str, int]:
    """交互时隐藏 Token；自动执行仅从进程环境读取 Token。"""
    token = os.environ.get("LOCALLIFE_SMOKE_TOKEN", "").strip()
    if not token:
        if not sys.stdin.isatty():
            raise RuntimeError("非交互执行请设置 LOCALLIFE_SMOKE_TOKEN，并传入 --shop-id；不要将 Token 放入命令行")
        token = getpass("请输入原始 Token（输入不显示）：").strip()
    if not token:
        raise RuntimeError("Token 不能为空")
    if shop_id is None:
        if not sys.stdin.isatty():
            raise RuntimeError("非交互执行必须传入 --shop-id")
        try:
            shop_id = int(input("商铺 ID：").strip())
        except ValueError:
            raise RuntimeError("商铺 ID 必须是正整数") from None
    if type(shop_id) is not int or shop_id <= 0:
        raise RuntimeError("商铺 ID 必须是正整数")
    return token, shop_id


async def main(shop_id: int | None = None) -> None:
    async with httpx2.AsyncClient(
        base_url=BASE_URL,
        timeout=5.0,
        follow_redirects=False,
        trust_env=False,
    ) as http:
        # 1. 确认后端及数据库、Redis 的健康检查通过。
        health = require_success(await http.get("/api/health"))
        health_data = health.get("data")
        if not isinstance(health_data, dict) or health_data.get("name") != "LocalLife":
            raise RuntimeError("当前地址返回的服务不是预期的 LocalLife")

        print("健康检查通过")

        # 2. 确认需要登录的接口会拒绝匿名访问。
        anonymous = await http.get("/api/user/me")
        if anonymous.status_code != 401:
            raise RuntimeError("匿名访问 /api/user/me 未按预期返回 401")

        print("匿名访问身份接口：401，符合预期")

        # 3. 使用真实 Token 确认当前登录身份。
        # 先展示商铺，后统一读取输入；身份确认后才请求证据。
        shop_body = require_success(
            await http.get("/api/shop/of/name", params={"current": 1})
        )
        shops = shop_body.get("data")
        if not isinstance(shops, list):
            raise RuntimeError("商铺列表格式异常")
        print("\n第一页商铺 ID：")
        for shop in shops:
            if isinstance(shop, dict):
                print(f"  {shop.get('id')}")
        print("也可输入你已确认存在的其他商铺 ID。")
        token, shop_id = read_inputs(shop_id)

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
            raise RuntimeError("身份接口没有返回合法用户 ID")

        print("当前登录身份验证通过")

        # 4. 使用第三步实现的客户端完成真实请求。
        client = BusinessAPIClient(http, token=token)
        page = await client.get_shop_evidence(shop_id)

        # 普通 property 不会自动包含在 model_dump() 中，
        # 因此报告里显式取出来源标识和来源链接。
        sources = [
            {
                "source_id": item.source_id,
                "shop_id": item.shop_id,
                "reference": item.source_reference,
                "url": item.source_url,
            }
            for item in page.items
        ]

        result = (
            "passed_nonempty"
            if page.items
            else "passed_empty_only"
        )

        report = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "scope": "agent_evidence_live_smoke",
            "result": result,
            "health_check_passed": True,
            "anonymous_identity_status": anonymous.status_code,
            "authenticated_identity_passed": True,
            "shop_id": page.shop_id,
            "current": page.current,
            "evidence_count": len(page.items),
            "sources": sources,
            "limitations": page.limitations,
        }

        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"\n结果：{result}")
        print(f"商铺 ID：{page.shop_id}")
        print(f"证据数量：{len(page.items)}")
        print(f"报告已写入：{REPORT_PATH}")

        if not page.items:
            print(
                "空页请求成功；尚未验证真实非空笔记的字段转换。"
                "请再选择一个已有笔记的商铺运行。"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shop-id", type=int, help="已确认存在的真实商铺 ID")
    args = parser.parse_args()
    try:
        asyncio.run(main(args.shop_id))
    except BusinessAPIError as error:
        print(
            f"联调失败：code={error.code}，"
            f"status={error.status_code}，message={error}"
        )
        raise SystemExit(1) from None
    except httpx2.HTTPError as error:
        print(f"辅助接口请求失败：{type(error).__name__}")
        raise SystemExit(1) from None
    except (RuntimeError, ValueError, EOFError) as error:
        print(f"联调失败：{error}")
        raise SystemExit(1) from None
