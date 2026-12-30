import math

import pytest

from vecprobe.metrics import (
    hit_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_recall_hit():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d", "e"}
    assert precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 4) == pytest.approx(2 / 3)
    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert hit_at_k(retrieved, relevant, 2) == 1.0


def test_mrr_and_ndcg():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0
    assert mean_reciprocal_rank([(["a"], {"a"}), (["x", "a"], {"a"})]) == pytest.approx(0.75)

    # Ideal order -> nDCG = 1.0
    assert ndcg_at_k(["a", "b", "c"], {"a", "b"}, 3) == pytest.approx(1.0)
    # Single hit at rank 2 vs ideal rank 1
    expected = (1 / math.log2(3)) / (1 / math.log2(2))
    assert ndcg_at_k(["x", "a"], {"a"}, 2) == pytest.approx(expected)


def test_edge_cases_and_percentile():
    assert precision_at_k([], {"a"}, 5) == 0.0
    assert recall_at_k(["a"], set(), 5) == 0.0
    assert hit_at_k(["a"], {"a"}, 0) == 0.0
    assert ndcg_at_k(["a"], {"a"}, 0) == 0.0
    assert percentile([], 95) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)
