"""Top-K ranking metrics plus "beyond accuracy" metrics (coverage, novelty, diversity).

All ranking metrics are computed per user and then averaged, with a 95% confidence
interval so differences between models can be judged rather than eyeballed.
"""
from __future__ import annotations

import numpy as np


def hit_matrix(recs: np.ndarray, relevant: list[set]) -> np.ndarray:
    return np.array([[it in rel for it in row] for row, rel in zip(recs, relevant)], dtype=bool)


def ranking_metrics(recs: np.ndarray, relevant: list[set]) -> dict[str, np.ndarray]:
    """Per-user Precision, Recall, NDCG, HitRate and MRR at K = recs.shape[1]."""
    k = recs.shape[1]
    H = hit_matrix(recs, relevant)
    n_rel = np.array([len(r) for r in relevant], dtype=np.float64)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (H * discounts).sum(axis=1)
    idcg = np.array([discounts[: int(min(n, k))].sum() for n in n_rel])
    first = np.where(H.any(axis=1), H.argmax(axis=1) + 1, np.inf)
    return {
        "precision": H.sum(axis=1) / k,
        "recall": H.sum(axis=1) / np.maximum(n_rel, 1),
        "ndcg": np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0),
        "hit_rate": H.any(axis=1).astype(np.float64),
        "mrr": 1.0 / first,
    }


def beyond_accuracy(recs: np.ndarray, item_counts: np.ndarray, item_vecs: np.ndarray) -> dict[str, float]:
    """Coverage, novelty, long-tail share and intra-list diversity of a set of top-K lists."""
    n_items = len(item_counts)
    share = item_counts / item_counts.sum()
    novelty = float(np.mean(-np.log2(share[recs] + 1e-12)))
    head = set(np.argsort(-item_counts)[: n_items // 10].tolist())          # top 10% most popular
    tail_share = float(np.mean([it not in head for it in recs.ravel()]))
    V = item_vecs[recs]                                                        # (users, k, d)
    sims = np.einsum("ukd,ujd->ukj", V, V)
    k = recs.shape[1]
    ild = float(np.mean(1.0 - (sims.sum(axis=(1, 2)) - k) / (k * (k - 1))))
    return {
        "coverage": len(np.unique(recs)) / n_items,
        "novelty": novelty,
        "long_tail_share": tail_share,
        "diversity": ild,
    }


def summarize(per_user: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for name, v in per_user.items():
        out[name] = float(np.mean(v))
        out[name + "_ci95"] = float(1.96 * np.std(v) / np.sqrt(len(v)))
    return out
