import asyncio
import unittest

import httpx2

from app.agent.business_client import (
    BusinessAPIClient,
    BusinessAPIError,
)


class BusinessAPIClientTests(unittest.IsolatedAsyncioTestCase):
    def make_payload(self):
        return {
            "success": True,
            "data": {
                "shop": {"id": 3},
                "items": [],
                "current": 1,
                "limitations": ["测试数据，不代表真实商铺资料。"],
            },
        }

    async def fetch(self, handler, *, shop_id=3, current=1):
        transport = httpx2.MockTransport(handler)

        async with httpx2.AsyncClient(
            base_url="http://locallife.test",
            transport=transport,
            trust_env=False,
        ) as http:
            client = BusinessAPIClient(
                http,
                token="unit-test-token",
            )
            return await client.get_shop_evidence(
                shop_id,
                current=current,
            )

    async def test_success_and_request_contract(self):
        def handler(request):
            self.assertEqual(request.method, "GET")
            self.assertEqual(
                request.url.path,
                "/api/shop/3/evidence",
            )
            self.assertEqual(request.url.params["current"], "1")
            self.assertEqual(
                request.headers["Authorization"],
                "Bearer unit-test-token",
            )
            return httpx2.Response(200, json=self.make_payload())

        page = await self.fetch(handler)

        self.assertEqual(page.shop_id, 3)
        self.assertEqual(page.items, [])

    async def test_invalid_inputs_do_not_send_requests(self):
        def handler(request):
            self.fail("参数非法时不应发送请求")

        for values in (
            {"shop_id": 0},
            {"shop_id": True},
            {"shop_id": "3"},
            {"current": 0},
            {"current": True},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    await self.fetch(handler, **values)

    async def test_http_errors_are_classified(self):
        for status, expected in (
            (401, "authentication"),
            (403, "forbidden"),
            (500, "http_status"),
        ):
            with self.subTest(status=status):
                def handler(request):
                    return httpx2.Response(status)

                with self.assertRaises(BusinessAPIError) as caught:
                    await self.fetch(handler)

                self.assertEqual(caught.exception.code, expected)
                self.assertEqual(
                    caught.exception.status_code,
                    status,
                )

    async def test_redirect_is_not_followed(self):
        calls = []

        def handler(request):
            calls.append(request.url)
            return httpx2.Response(
                302,
                headers={"Location": "http://other.test/"},
            )

        with self.assertRaises(BusinessAPIError) as caught:
            await self.fetch(handler)

        self.assertEqual(caught.exception.code, "http_status")
        self.assertEqual(len(calls), 1)

    async def test_business_failure_is_classified(self):
        def handler(request):
            return httpx2.Response(
                200,
                json={"success": False, "errorMsg": "商铺不存在"},
            )

        with self.assertRaises(BusinessAPIError) as caught:
            await self.fetch(handler)

        self.assertEqual(caught.exception.code, "business_error")

    async def test_invalid_responses_are_rejected(self):
        wrong_page = self.make_payload()
        wrong_page["data"]["current"] = 2

        for body in (
            b"<html>error</html>",
            b"[]",
            b"{}",
            httpx2.Response(200, json=wrong_page).content,
        ):
            with self.subTest(body=body):
                def handler(request):
                    return httpx2.Response(200, content=body)

                with self.assertRaises(BusinessAPIError) as caught:
                    await self.fetch(handler)

                self.assertEqual(
                    caught.exception.code,
                    "invalid_response",
                )

    async def test_timeout_is_classified(self):
        def handler(request):
            raise httpx2.ReadTimeout(
                "simulated timeout",
                request=request,
            )

        with self.assertRaises(BusinessAPIError) as caught:
            await self.fetch(handler)

        self.assertEqual(caught.exception.code, "timeout")

    async def test_connection_failure_is_classified(self):
        def handler(request):
            raise httpx2.ConnectError(
                "simulated connection failure",
                request=request,
            )

        with self.assertRaises(BusinessAPIError) as caught:
            await self.fetch(handler)

        self.assertEqual(caught.exception.code, "transport")

    async def test_cancellation_is_propagated(self):
        async def handler(request):
            raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await self.fetch(handler)


if __name__ == "__main__":
    unittest.main()