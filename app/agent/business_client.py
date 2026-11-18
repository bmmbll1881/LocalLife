"""Agent 通过业务 API 获取数据的异步客户端。"""

import asyncio
from typing import Literal

import httpx2
from pydantic import ValidationError

from app.agent.adapters import (
    EvidencePage,
    EvidenceResponseError,
    parse_evidence_response,
)
from app.agent.shop_adapters import (
    ShopSearchPage,
    ShopSearchResponseError,
    parse_shop_search_response,
)

ErrorCode = Literal[
    "timeout",
    "transport",
    "authentication",
    "forbidden",
    "http_status",
    "business_error",
    "invalid_response",
]


class BusinessAPIError(Exception):
    """对调用方暴露的业务 API 错误。"""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        status_code: int | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class BusinessAPIClient:
    """使用服务端提供的 HTTP 客户端和当前用户 Token。"""

    def __init__(
        self,
        http: httpx2.AsyncClient,
        *,
        token: str,
    ):
        if not isinstance(token, str) or not token.strip():
            raise ValueError("必须提供当前用户的原始 Token")

        self._http = http
        self._token = token.strip()

    async def _get_json(
            self,
            path: str,
            *,
            params: dict[str, str | int],
    ) -> dict:
        """统一处理固定业务接口的请求和响应信封。"""

        try:
            async with asyncio.timeout(10):
                response = await self._http.get(
                    path,
                    params=params,
                    headers={
                        "Authorization": f"Bearer {self._token}",
                    },
                    timeout=httpx2.Timeout(5.0, connect=2.0),
                    follow_redirects=False,
                )
        except (httpx2.TimeoutException, TimeoutError):
            raise BusinessAPIError(
                "timeout", "业务接口请求超时"
            ) from None
        except httpx2.RequestError:
            raise BusinessAPIError(
                "transport", "无法连接业务接口或读取响应"
            ) from None

        if response.status_code == 401:
            raise BusinessAPIError(
                "authentication",
                "登录状态失效",
                status_code=401,
            )

        if response.status_code == 403:
            raise BusinessAPIError(
                "forbidden",
                "无权访问该资源",
                status_code=403,
            )

        if not 200 <= response.status_code < 300:
            raise BusinessAPIError(
                "http_status",
                "业务接口返回异常 HTTP 状态",
                status_code=response.status_code,
            )

        try:
            payload = response.json()
        except ValueError:
            raise BusinessAPIError(
                "invalid_response",
                "业务接口没有返回合法 JSON",
            ) from None

        if not isinstance(payload, dict):
            raise BusinessAPIError(
                "invalid_response",
                "业务接口响应必须是 JSON 对象",
            )

        if payload.get("success") is False:
            raise BusinessAPIError(
                "business_error", "业务接口返回业务失败"
            )

        if payload.get("success") is not True:
            raise BusinessAPIError(
                "invalid_response",
                "业务接口缺少合法的成功标记",
            )

        return payload

    async def get_shop_evidence(
            self,
            shop_id: int,
            *,
            current: int = 1,
    ) -> EvidencePage:
        """请求一页商铺证据，并校验响应。"""

        if type(shop_id) is not int or shop_id <= 0:
            raise ValueError("shop_id 必须是正整数")
        if type(current) is not int or current <= 0:
            raise ValueError("current 必须是正整数")

        payload = await self._get_json(
            f"/api/shop/{shop_id}/evidence",
            params={"current": current},
        )

        try:
            page = parse_evidence_response(
                payload,
                expected_shop_id=shop_id,
            )
        except (EvidenceResponseError, ValidationError):
            raise BusinessAPIError(
                "invalid_response",
                "证据接口返回的数据不符合契约",
            ) from None

        if page.current != current:
            raise BusinessAPIError(
                "invalid_response",
                "证据接口返回的页码与请求不一致",
            )

        return page

    async def search_shops(
            self,
            keyword: str,
            *,
            current: int = 1,
    ) -> ShopSearchPage:
        """按商铺名称片段查询；不判断距离或预算。"""

        if not isinstance(keyword, str):
            raise ValueError("keyword 必须是字符串")

        keyword = keyword.strip()
        if not keyword or len(keyword) > 100:
            raise ValueError("keyword 长度必须为 1–100")

        if type(current) is not int or current <= 0:
            raise ValueError("current 必须是正整数")

        payload = await self._get_json(
            "/api/shop/of/name",
            params={
                "name": keyword,
                "current": current,
            },
        )

        try:
            return parse_shop_search_response(
                payload,
                requested_current=current,
            )
        except (ShopSearchResponseError, ValidationError):
            raise BusinessAPIError(
                "invalid_response",
                "商铺检索响应不符合契约",
            ) from None