"""Agent 通过固定业务 API 获取只读资料和确定性费用情景。"""

import asyncio
from typing import Literal

import httpx2

from app.agent.adapters import (
    EvidencePage,
    parse_evidence_response,
)
from app.agent.decision_adapters import (
    parse_expense_response,
    parse_nearby_response,
    parse_shop_types_response,
    parse_vouchers_response,
)
from app.agent.decision_inputs import (
    EstimateExpenseInput,
    EvidenceToolInput,
    NearbyToolInput,
    SearchShopsInput,
    ShopToolInput,
)
from app.agent.shop_adapters import (
    ShopSearchPage,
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
    """HTTP 客户端和当前用户 Token 由服务端调用方注入。"""

    def __init__(
        self,
        http: httpx2.AsyncClient,
        *,
        token: str,
        knowledge=None,
    ):
        if not isinstance(token, str) or not token.strip():
            raise ValueError("必须提供当前用户的原始 Token")
        self._http = http
        self._token = token.strip()
        self.knowledge = knowledge

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        params=None,
        body=None,
    ) -> dict:
        try:
            async with asyncio.timeout(10):
                response = await self._http.request(
                    method,
                    path,
                    params=params,
                    json=body,
                    headers={
                        "Authorization": f"Bearer {self._token}",
                    },
                    timeout=httpx2.Timeout(5.0, connect=2.0),
                    follow_redirects=False,
                )
        except (httpx2.TimeoutException, TimeoutError):
            raise BusinessAPIError(
                "timeout",
                "业务接口请求超时",
            ) from None
        except httpx2.RequestError:
            raise BusinessAPIError(
                "transport",
                "无法连接业务接口或读取响应",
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
                "业务接口响应必须是对象",
            )
        if payload.get("success") is False:
            raise BusinessAPIError(
                "business_error",
                "业务接口返回业务失败",
            )
        if payload.get("success") is not True:
            raise BusinessAPIError(
                "invalid_response",
                "业务接口缺少合法成功标记",
            )
        return payload

    async def _get_json(self, path: str, *, params=None) -> dict:
        return await self._request_json(
            "GET",
            path,
            params=params,
        )

    @staticmethod
    def _parse(parser, payload, **kwargs):
        try:
            return parser(payload, **kwargs)
        except ValueError:
            raise BusinessAPIError(
                "invalid_response",
                "业务接口响应不符合数据契约",
            ) from None

    async def get_shop_evidence(
        self,
        shop_id: int,
        *,
        current: int = 1,
    ) -> EvidencePage:
        args = EvidenceToolInput(
            shop_id=shop_id,
            current=current,
        )
        payload = await self._get_json(
            f"/api/shop/{args.shop_id}/evidence",
            params={"current": args.current},
        )
        page = self._parse(
            parse_evidence_response,
            payload,
            expected_shop_id=args.shop_id,
        )
        if page.current != args.current:
            raise BusinessAPIError(
                "invalid_response",
                "证据响应页码与请求不一致",
            )
        return page

    async def search_shops(
        self,
        keyword: str,
        *,
        current: int = 1,
        budget_per_person_fen: int | None = None,
    ) -> ShopSearchPage:
        args = SearchShopsInput(
            keyword=keyword,
            current=current,
            budget_per_person_fen=budget_per_person_fen,
        )
        params = {"name": args.keyword, "current": args.current, "matchCategory": "true"}
        if args.budget_per_person_fen is not None:
            params["budgetPerPersonFen"] = args.budget_per_person_fen
        payload = await self._get_json(
            "/api/shop/of/name",
            params=params,
        )
        return self._parse(
            parse_shop_search_response,
            payload,
            requested_current=args.current,
        )

    async def list_shop_types(self) -> dict:
        payload = await self._get_json("/api/shop-type/list")
        return self._parse(parse_shop_types_response, payload)

    async def search_nearby_shops(
        self,
        type_id: int,
        x: float,
        y: float,
        radius: int,
        *,
        current: int = 1,
    ) -> dict:
        args = NearbyToolInput(
            type_id=type_id,
            x=x,
            y=y,
            radius=radius,
            current=current,
        )
        payload = await self._get_json(
            "/api/shop/of/type",
            params={
                "typeId": args.type_id,
                "current": args.current,
                "x": args.x,
                "y": args.y,
                "radius": args.radius,
            },
        )
        return self._parse(
            parse_nearby_response,
            payload,
            request=args,
        )

    async def list_vouchers(self, shop_id: int) -> dict:
        args = ShopToolInput(shop_id=shop_id)
        payload = await self._get_json(
            f"/api/voucher/list/{args.shop_id}",
        )
        return self._parse(
            parse_vouchers_response,
            payload,
            shop_id=args.shop_id,
        )

    async def estimate_expense(
        self,
        shop_id: int,
        *,
        bill_amount: int,
        people: int,
        voucher_id: int | None = None,
        conditions_confirmed: bool = False,
        voucher_page: dict | None = None,
    ) -> dict:
        args = EstimateExpenseInput(
            shop_id=shop_id,
            bill_amount=bill_amount,
            people=people,
            voucher_id=voucher_id,
            conditions_confirmed=conditions_confirmed,
        )

        if args.voucher_id is not None:
            vouchers = voucher_page if voucher_page is not None else await self.list_vouchers(args.shop_id)
            if vouchers["shop_id"] != args.shop_id or not any(
                item["shop_id"] == args.shop_id and item["voucher_id"] == args.voucher_id
                for item in vouchers["items"]
            ):
                raise BusinessAPIError(
                    "business_error",
                    "目标商铺的优惠列表中没有该优惠",
                )

        payload = await self._request_json(
            "POST",
            "/api/voucher/estimate",
            body={
                "billAmount": args.bill_amount,
                "people": args.people,
                "voucherId": args.voucher_id,
                "conditionsConfirmed": args.conditions_confirmed,
            },
        )
        return self._parse(
            parse_expense_response,
            payload,
            request=args,
        )
