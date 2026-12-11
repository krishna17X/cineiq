"""Offline evaluation of every model on the held-out *test* users.

Each test user's 10 most recent ratings are hidden; a model sees the rest and must put the
hidden movies they rated >= 4 into its top 10. All models are scored on exactly the same
users and candidates, so differences are directly comparable.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import normalize

from .config import ARTIFACTS, CFG
from .context import Context
from .hybrid import HybridRecommender, select_top
from .metrics import beyond_accuracy, ranking_metrics, summarize
from .models.base import top_k

SINGLE = ["popularity", "trending", "svd", "content", "itemknn", "userknn", "ease"]
LABELS = {
    "popularity": "Popularity (baseline)",
    "trending": "Trending (last 13 weeks)",
    "svd": "SVD matrix factorisation",
    "content": "Content-based (TF-IDF metadata)",
    "itemknn": "Item-kNN collaborative",
    "userknn": "User-kNN collaborative",
    "ease": "EASE linear autoencoder",
    "blend_v1": "Weighted blend (v1 formula)",
    "rrf": "Rank fusion (RRF, untrained)",
    "hybrid_collab_only": "Hybrid ranker: collaborative only",
    "hybrid_no_content": "Hybrid ranker: no content features",
    "hybrid_no_sentiment": "Hybrid ranker: no sentiment features",
    "hybrid": "Hybrid ranker (full) - CineIQ v2",
}


def load_rankers() -> dict[str, tuple[xgb.XGBRanker, list[str]]]:
    info = json.loads((ARTIFACTS / "rankers.json").read_text())
    out = {}
    for name, v in info["variants"].items():
        m = xgb.XGBRanker()
        m.load_model(ARTIFACTS / f"ranker_{name}.json")
        out[name] = (m, v["features"])
    return out


def blend_v1(scores: dict[str, np.ndarray], k: int) -> np.ndarray:
    """The original CineIQ formula: 0.25 content + 0.25 collab + 0.5 SVD over max-normalised top-40s."""
    b, n = scores["svd"].shape
    total = np.zeros((b, n), np.float32)
    for name, w in [("content", 0.25), ("userknn", 0.25), ("svd", 0.5)]:
        top = top_k(scores[name], 40)
        vals = np.take_along_axis(scores[name], top, axis=1)
        vals = vals / (np.abs(vals).max(axis=1, keepdims=True) + 1e-9)
        np.put_along_axis(total, top, np.take_along_axis(total, top, axis=1) + w * vals, axis=1)
    total[total == 0] = -np.inf
    return top_k(total, k)


def rrf(scores: dict[str, np.ndarray], k: int, depth: int = 100, c: float = 60.0) -> np.ndarray:
    """Reciprocal Rank Fusion of the collaborative + content retrievers (no training)."""
    b, n = scores["ease"].shape
    total = np.zeros((b, n), np.float32)
    for name in ["ease", "userknn", "itemknn", "content", "svd"]:
        top = top_k(scores[name], depth)
        np.put_along_axis(total, top, np.take_along_axis(total, top, axis=1) + 1.0 / (c + np.arange(1, depth + 1)),
                          axis=1)
    total[total == 0] = -np.inf
    return top_k(total, k)


def run(ctx: Context, hyb: HybridRecommender, rankers: dict, item_vecs, mmr_lams=(0.1, 0.2, 0.3, 0.5),
        batch: int = 500, log=print) -> dict:
    k = ctx.cfg.k
    users, rel = ctx.eval_users("test")
    recs = {name: [] for name in SINGLE + ["blend_v1", "rrf"] + list(rankers)}
    recs.update({f"hybrid_mmr_{lam}": [] for lam in mmr_lams})
    t0 = time.time()
    latency = []
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        tb = time.time()
        bt = hyb.batch(ctx.history(u))
        for name in SINGLE:
            recs[name].append(top_k(bt.scores[name], k))
        recs["blend_v1"].append(blend_v1(bt.scores, k))
        recs["rrf"].append(rrf(bt.scores, k))
        for name, (model, feats) in rankers.items():
            sc = model.predict(bt.X[feats])
            recs[name].append(select_top(bt.pairs, sc, len(u), k))
            if name == "hybrid":
                for lam in mmr_lams:
                    recs[f"hybrid_mmr_{lam}"].append(select_top(bt.pairs, sc, len(u), k, lam, item_vecs))
        latency.append((time.time() - tb) / len(u))
        log(f"  test users {s + len(u):>5}/{len(users)} ({time.time() - t0:.0f}s)")

    counts = np.asarray(ctx.liked.sum(axis=0)).ravel()
    vecs = normalize(hyb.items.genres).toarray()   # diversity = 1 - mean genre cosine within a list
    results, per_user = {}, {}
    for name, parts in recs.items():
        R = np.vstack(parts)
        pu = ranking_metrics(R, rel)
        per_user[name] = pu
        results[name] = {**summarize(pu), **beyond_accuracy(R, counts, vecs), "n_users": len(users),
                         "label": LABELS.get(name, f"Hybrid + MMR diversity (lambda={name.rsplit('_', 1)[-1]})")}

    # Rating-prediction accuracy of SVD on every hidden test rating (temporal, so harder than random)
    held = ctx.heldout_ratings("test")
    hu = held["u"].to_numpy()
    svd = hyb.retrievers["svd"]
    pred = svd.mu + svd.bu[hu] + svd.bi[held["i"].to_numpy()] + np.einsum(
        "ij,ij->i", svd.P[hu], svd.Q[held["i"].to_numpy()])
    pred = np.clip(pred, 0.5, 5.0)
    err = pred - held["rating"].to_numpy()
    results["_rating_prediction"] = {"svd_rmse": float(np.sqrt(np.mean(err ** 2))), "svd_mae": float(np.mean(np.abs(err))),
                                     "n_ratings": int(len(err)),
                                     "baseline_rmse_global_mean": float(np.sqrt(np.mean((svd.mu - held["rating"].to_numpy()) ** 2)))}
    results["_meta"] = {"n_test_users": int(len(users)), "k": k, "batch_seconds_per_user": float(np.mean(latency)),
                        "eval_seconds": time.time() - t0}
    return {"results": results, "per_user": per_user}


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = CFG.seed) -> dict:
    """Paired bootstrap on per-user metric differences: is model a really better than b?"""
    rng = np.random.default_rng(seed)
    d = a - b
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_value_one_sided": float(np.mean(boots <= 0))}


def results_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        if name.startswith("_"):
            continue
        rows.append({"model": name, "label": r["label"], "ndcg@10": r["ndcg"], "ndcg_ci95": r["ndcg_ci95"],
                     "recall@10": r["recall"], "precision@10": r["precision"], "hit_rate@10": r["hit_rate"],
                     "mrr": r["mrr"], "coverage": r["coverage"], "novelty": r["novelty"],
                     "diversity": r["diversity"], "long_tail_share": r["long_tail_share"]})
    return pd.DataFrame(rows).sort_values("ndcg@10", ascending=False).reset_index(drop=True)
