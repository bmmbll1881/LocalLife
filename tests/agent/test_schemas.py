import unittest

from pydantic import ValidationError

from app.agent.schemas import DecisionRequest, EvidenceItem


class DecisionRequestTests(unittest.TestCase):
    def test_total_budget_is_derived_from_people_and_budget(self):
        request = DecisionRequest(
            people=3,
            budget_per_person_fen=8000,
            longitude=120.0,
            latitude=30.0,
            radius_m=3000,
            preference_text="想吃川菜",
        )

        self.assertEqual(request.total_budget_fen, 24000)

    def test_missing_information_stays_unknown(self):
        request = DecisionRequest(preference_text="想吃川菜")

        self.assertIsNone(request.people)
        self.assertIsNone(request.budget_per_person_fen)
        self.assertIsNone(request.radius_m)
        self.assertIsNone(request.total_budget_fen)

    def test_people_rejects_invalid_values(self):
        for value in (0, -1, True, "3", 3.5):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    DecisionRequest(people=value)

    def test_budget_requires_nonnegative_integer_fen(self):
        for value in (-1, True, "8000", 8000.5):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    DecisionRequest(budget_per_person_fen=value)

    def test_coordinates_must_be_provided_together(self):
        for values in (
            {"longitude": 120.0},
            {"latitude": 30.0},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValidationError):
                    DecisionRequest(**values)

    def test_invalid_search_boundaries_are_rejected(self):
        for values in (
            {"radius_m": 0},
            {"radius_m": 50001},
            {"longitude": 181.0, "latitude": 30.0},
            {"longitude": 120.0, "latitude": 86.0},
            {"longitude": float("nan"), "latitude": 30.0},
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValidationError):
                    DecisionRequest(**values)

    def test_unknown_fields_are_rejected(self):
        with self.assertRaises(ValidationError):
            DecisionRequest(user_id=123)


class EvidenceItemTests(unittest.TestCase):
    def make_evidence(self, **overrides):
        values = {
            "source_id": 12,
            "shop_id": 3,
            "author_id": 7,
            "title": "一次探店记录",
            "excerpt": "作者认为口味偏辣。",
        }
        values.update(overrides)
        return EvidenceItem(**values)

    def test_source_is_derived_from_blog_id(self):
        evidence = self.make_evidence()

        self.assertEqual(evidence.source_reference, "blog:12")
        self.assertEqual(
            evidence.source_url,
            "/blog-detail.html?id=12",
        )
        self.assertTrue(evidence.untrusted_user_content)
        self.assertFalse(evidence.merchant_verified)
        self.assertIsNone(evidence.source_updated_at)

    def test_empty_excerpt_is_allowed(self):
        evidence = self.make_evidence(excerpt="")

        self.assertEqual(evidence.excerpt, "")

    def test_user_content_cannot_be_marked_merchant_verified(self):
        with self.assertRaises(ValidationError):
            self.make_evidence(merchant_verified=True)


if __name__ == "__main__":
    unittest.main()