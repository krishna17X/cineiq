import numpy as np
import pytest

from cineiq.metrics import beyond_accuracy, ranking_metrics


def test_ranking_metrics_hand_computed():
    recs = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    rel = [{2, 9}, {42}]
    m = ranking_metrics(recs, rel)
    assert m["precision"].tolist() == [0.25, 0.0]
    assert m["recall"].tolist() == [0.5, 0.0]
    assert m["hit_rate"].tolist() == [1.0, 0.0]
    assert m["mrr"].tolist() == [0.5, 0.0]
    # one hit at rank 2 -> DCG = 1/log2(3); ideal for 2 relevant items = 1 + 1/log2(3)
    assert m["ndcg"][0] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))
    assert m["ndcg"][1] == 0.0


def test_perfect_ranking_scores_one():
    m = ranking_metrics(np.array([[3, 1, 2]]), [{3, 1, 2}])
    assert m["ndcg"][0] == pytest.approx(1.0)
    assert m["precision"][0] == pytest.approx(1.0)


def test_beyond_accuracy_bounds():
    counts = np.array([100.0, 50, 10, 1, 1, 1, 1, 1, 1, 1])
    vecs = np.eye(10)
    out = beyond_accuracy(np.array([[0, 1], [2, 3]]), counts, vecs)
    assert out["coverage"] == pytest.approx(0.4)
    assert out["diversity"] == pytest.approx(1.0)       # orthogonal items -> maximally diverse
    assert 0 <= out["long_tail_share"] <= 1
