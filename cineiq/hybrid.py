"""Two-stage hybrid recommender: candidate generation -> learned ranking -> diversity -> reasons.

Stage 1  Each retriever (EASE, UserKNN, ItemKNN, content, SVD, trending, popularity)
         proposes its own top list; the union (~270 movies per user) is the candidate pool.
Stage 2  A LambdaMART ranker (XGBoost, rank:ndcg) scores every candidate from 36
         features: retriever scores, audience reception, sentiment, popularity and
         user-item affinities (genre, director, actor, era). It is trained on the
         *validation* users' hidden next ratings, so weights are learned, not hand-set.
Stage 3  Optional MMR re-ranking trades a little relevance for variety (anti filter bubble).
Stage 4  SHAP values of the ranker (TreeSHAP via pred_contribs) + the closest liked movie
         become the human-readable "why" for each recommendation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

from .config import CFG, Config
from .features import ALL_FEATURES, ItemTable, build_features
from .models.base import History, Retriever, mask_seen, top_k

CANDIDATE_DEPTH = {"ease": 100, "userknn": 100, "itemknn": 100, "content": 50, "popularity": 30, "svd": 30,
                   "trending": 50}


@dataclass
class Batch:
    pairs: np.ndarray             # (n, 2) row-in-batch, item
    X: pd.DataFrame               # (n, features)
    scores: dict[str, np.ndarray]


class HybridRecommender:
    def __init__(self, retrievers: dict[str, Retriever], items: ItemTable, cfg: Config = CFG):
        self.retrievers = retrievers
        self.items = items
        self.cfg = cfg
        self.ranker: xgb.XGBRanker | None = None
        self.features = list(ALL_FEATURES)

    # ------------------------------------------------------------------ stage 1
    def retrieve(self, h: History) -> tuple[dict, dict]:
        scores, top = {}, {}
        for name, r in self.retrievers.items():
            S = mask_seen(r.score(h).astype(np.float32), h)
            scores[name] = S
            top[name] = top_k(S, CANDIDATE_DEPTH[name])
        return scores, top

    def batch(self, h: History) -> Batch:
        scores, top = self.retrieve(h)
        age = self.retrievers["trending"].age_weeks(h) if "trending" in self.retrievers else None
        pairs, X = build_features(h, scores, top, self.items, age)
        return Batch(pairs, X, scores)

    # ------------------------------------------------------------------ stage 2
    def fit_ranker(self, X: pd.DataFrame, y: np.ndarray, qid: np.ndarray,
                   X_val: pd.DataFrame, y_val: np.ndarray, qid_val: np.ndarray,
                   features: list[str] | None = None) -> dict:
        self.features = list(features or ALL_FEATURES)
        self.ranker = xgb.XGBRanker(
            objective="rank:ndcg", eval_metric="ndcg@10", lambdarank_pair_method="topk",
            lambdarank_num_pair_per_sample=10, n_estimators=self.cfg.ranker_estimators,
            learning_rate=self.cfg.ranker_learning_rate, max_depth=self.cfg.ranker_max_depth,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=10, tree_method="hist",
            early_stopping_rounds=50, random_state=self.cfg.seed, n_jobs=-1)
        self.ranker.fit(X[self.features], y, qid=qid, eval_set=[(X_val[self.features], y_val)],
                        eval_qid=[qid_val], verbose=False)
        return {"best_iteration": int(self.ranker.best_iteration), "best_ndcg@10": float(self.ranker.best_score)}

    def rank_scores(self, X: pd.DataFrame) -> np.ndarray:
        return self.ranker.predict(X[self.features])

    def recommend_batch(self, h: History, k: int, diversity: float = 0.0,
                        item_vecs: sp.csr_matrix | None = None) -> tuple[np.ndarray, Batch, np.ndarray]:
        """Top-k item indices per user (best first), plus the batch and ranker scores."""
        bt = self.batch(h)
        s = self.rank_scores(bt.X)
        return select_top(bt.pairs, s, len(h), k, diversity, item_vecs), bt, s

    # ------------------------------------------------------------------ stage 4
    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """TreeSHAP contribution of every feature to every candidate's ranking score."""
        booster = self.ranker.get_booster()
        dm = xgb.DMatrix(X[self.features])
        c = booster.predict(dm, pred_contribs=True, iteration_range=(0, self.ranker.best_iteration + 1))
        return pd.DataFrame(c[:, :-1], columns=self.features)

    def save(self, path) -> None:
        self.ranker.save_model(path)

    def load_ranker(self, path, features: list[str] | None = None) -> None:
        self.ranker = xgb.XGBRanker()
        self.ranker.load_model(path)
        self.features = list(features or ALL_FEATURES)


def select_top(pairs: np.ndarray, s: np.ndarray, n_rows: int, k: int, diversity: float = 0.0,
               item_vecs: sp.csr_matrix | None = None) -> np.ndarray:
    """Per batch row, the k candidate items with the highest score (optionally MMR-diversified)."""
    out = np.full((n_rows, k), -1, dtype=np.int64)
    order = np.lexsort((-s, pairs[:, 0]))
    rows = pairs[order, 0]
    starts = np.searchsorted(rows, np.arange(n_rows))
    ends = np.searchsorted(rows, np.arange(n_rows), side="right")
    for b in range(n_rows):
        idx = order[starts[b]: ends[b]]
        if diversity > 0 and item_vecs is not None and len(idx):
            idx = idx[mmr(s[idx], item_vecs[pairs[idx, 1]], k, diversity)]
        top = pairs[idx[:k], 1]
        out[b, : len(top)] = top
    return out


def mmr(relevance: np.ndarray, vecs: sp.csr_matrix, k: int, lam: float, pool: int = 60) -> np.ndarray:
    """Maximal Marginal Relevance over the top ``pool`` candidates (already sorted by relevance).

    Picks items one at a time maximising (1 - lam) * relevance - lam * max-similarity to the
    items already picked, so near-duplicates (5 sequels of one franchise) get spread out.
    """
    n = min(pool, len(relevance))
    if n <= k:
        return np.arange(n)
    rel = relevance[:n]
    rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    V = vecs[:n]
    sim = np.asarray((V @ V.T).todense()) if sp.issparse(V) else V @ V.T
    chosen = [0]
    max_sim = sim[0].copy()
    for _ in range(k - 1):
        gain = (1 - lam) * rel - lam * max_sim
        gain[chosen] = -np.inf
        nxt = int(np.argmax(gain))
        chosen.append(nxt)
        max_sim = np.maximum(max_sim, sim[nxt])
    return np.array(chosen)
