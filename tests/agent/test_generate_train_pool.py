"""Unit tests for the deterministic training prompt pool generator."""

from __future__ import annotations

from scripts.generate_train_pool import (
    EXPECTED_BUCKETS,
    TRAIN_POOL_PATH,
    build_train_pool,
    render_train_pool,
)
from scripts.eval_benchmark import DEFAULT_DATASET, load_dataset


def test_train_pool_is_deterministic_and_disjoint_from_frozen():
    cases = build_train_pool()
    assert len(cases) == 200
    assert len({case["case_id"] for case in cases}) == len(cases)
    buckets: dict[str, int] = {}
    for case in cases:
        buckets[case["bucket"]] = buckets.get(case["bucket"], 0) + 1
        assert case["split"] == "train_pool"
        assert case["turns"] and isinstance(case["assert"], dict)
    assert buckets == EXPECTED_BUCKETS
    frozen_cases, _ = load_dataset(DEFAULT_DATASET)
    frozen_texts = {turn["text"] for case in frozen_cases for turn in case["turns"]}
    train_texts = {turn["text"] for case in cases for turn in case["turns"]}
    assert not (train_texts & frozen_texts)
    assert TRAIN_POOL_PATH.read_text(encoding="utf-8") == render_train_pool(cases)
