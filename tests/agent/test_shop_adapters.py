from copy import deepcopy
import unittest

from pydantic import ValidationError

from app.agent.schemas import ShopCandidate
from app.agent.shop_adapters import (
    ShopSearchResponseError,
    parse_shop_search_response,
)


class ShopSearchTests(unittest.TestCase):
    def make_payload(self):
        return {
            "success": True,
            "data": [
                {
                    "id": 1,
                    "name": "示例店",
                    "typeId": 2,
                    "address": "示例地址",
                    "distance": 125.5,
                    "avgPrice": 80,
                    "score": 45,
                }
            ],
        }

    def parse(self, payload):
        return parse_shop_search_response(
            payload,
            requested_current=1,
        )

    def test_valid_payload_is_projected_without_mutation(self):
        payload = self.make_payload()
        original = deepcopy(payload)

        page = self.parse(payload)
        item = page.items[0]

        self.assertEqual(item.shop_id, 1)
        self.assertEqual(item.type_id, 2)
        self.assertEqual(item.distance_m, 125.5)
        self.assertEqual(item.registered_price_per_person_yuan, 80)
        self.assertEqual(
            set(item.model_dump()),
            {
                "shop_id",
                "name",
                "type_id",
                "address",
                "distance_m",
                "registered_price_per_person_yuan",
            },
        )
        self.assertEqual(payload, original)

    def test_empty_page_is_allowed(self):
        page = self.parse({
            "success": True,
            "data": [],
        })

        self.assertEqual(page.items, [])

    def test_missing_distance_remains_unknown(self):
        payload = self.make_payload()
        del payload["data"][0]["distance"]

        page = self.parse(payload)

        self.assertIsNone(page.items[0].distance_m)

    def test_invalid_envelopes_are_rejected(self):
        invalid_payloads = (
            [],
            {"success": False, "data": []},
            {"success": 1, "data": []},
            {"success": True},
            {"success": True, "data": {}},
            {"success": True, "data": [None]},
        )

        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(
                    ShopSearchResponseError
                ):
                    self.parse(payload)

    def test_invalid_fields_are_rejected(self):
        invalid_fields = (
            ("id", True),
            ("id", "1"),
            ("id", 0),
            ("typeId", True),
            ("typeId", None),
            ("name", " "),
            ("address", None),
            ("distance", True),
            ("distance", "125.5"),
            ("distance", -1),
            ("distance", float("nan")),
            ("distance", float("inf")),
        )

        for field, value in invalid_fields:
            payload = self.make_payload()
            payload["data"][0][field] = value

            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError):
                    self.parse(payload)

    def test_duplicate_shop_ids_are_rejected(self):
        payload = self.make_payload()
        payload["data"].append(
            deepcopy(payload["data"][0])
        )

        with self.assertRaises(
            ShopSearchResponseError
        ):
            self.parse(payload)

    def test_requested_page_is_validated(self):
        for value in (True, 0, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_shop_search_response(
                        self.make_payload(),
                        requested_current=value,
                    )

        page = parse_shop_search_response(
            self.make_payload(),
            requested_current=2,
        )
        self.assertEqual(page.current, 2)

    def test_internal_models_reject_extra_claims(self):
        with self.assertRaises(ValidationError):
            ShopCandidate(
                shop_id=1,
                name="示例",
                type_id=2,
                address="示例地址",
                budget_matched=True,
            )


if __name__ == "__main__":
    unittest.main()
