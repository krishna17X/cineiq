"""Item-level tables and the (user, candidate) feature matrix for the learned ranker."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from .config import CFG, Config
from .models.base import History

RETRIEVER_RANK_DEPTH = 101  # rank value for "not in this retriever's top list"


@dataclass
class ItemTable:
    """Everything the ranker / explainer needs to know about each catalog item."""
    num: pd.DataFrame            # numeric item features, row i == item i
    genres: sp.csr_matrix        # (items, genres) binary
    genre_names: list[str]
    directors: sp.csr_matrix     # (items, directors) binary
    director_names: list[str]
    actors: sp.csr_matrix        # (items, actors) binary, top-5 billed
    actor_names: list[str]

    @staticmethod
    def _multi_hot(lists: pd.Series, min_count: int = 1) -> tuple[sp.csr_matrix, list[str]]:
        counts = pd.Series([x for xs in lists for x in xs]).value_counts()
        vocab = sorted(counts[counts >= min_count].index)
        pos = {v: k for k, v in enumerate(vocab)}
        rows, cols = [], []
        for r, xs in enumerate(lists):
            for x in set(xs):
                if x in pos:
                    rows.append(r)
                    cols.append(pos[x])
        M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(lists), len(vocab)))
        return M, vocab

    @classmethod
    def build(cls, movies: pd.DataFrame, R: sp.csr_matrix, sentiment: pd.DataFrame, cfg: Config = CFG) -> "ItemTable":
        n_ratings = np.asarray((R != 0).sum(axis=0)).ravel().astype(np.float64)
        n_liked = np.asarray((R >= cfg.like_threshold).sum(axis=0)).ravel().astype(np.float64)
        sums = np.asarray(R.sum(axis=0)).ravel()
        mu = sums.sum() / n_ratings.sum()
        m = 50.0  # Bayesian average: shrink small-sample means toward the global mean
        s = sentiment.set_index("item").reindex(movies["item"])
        num = pd.DataFrame({
            "log_pop": np.log1p(n_liked),
            "log_n_ratings": np.log1p(n_ratings),
            "like_rate": (n_liked + 1) / (n_ratings + 2),
            "bayes_rating": (sums + m * mu) / (n_ratings + m),
            "tmdb_vote": movies["vote_average"].fillna(0).to_numpy(),
            "tmdb_log_votes": np.log1p(movies["vote_count"].fillna(0).to_numpy()),
            "year": movies["year"].fillna(movies["year"].median()).to_numpy(),
            "runtime": movies["runtime"].fillna(100).clip(40, 240).to_numpy(),
            "tag_sentiment": s["tag_sentiment"].to_numpy(),
            "log_tag_count": np.log1p(s["tag_count"].to_numpy()),
            "overview_tone": s["overview_tone"].to_numpy(),
        })
        G, gnames = cls._multi_hot(movies["genres"])
        D, dnames = cls._multi_hot(movies["directors"], min_count=2)
        A, anames = cls._multi_hot(movies["actors"].map(lambda a: a[:5]), min_count=3)
        return cls(num, G, gnames, D, dnames, A, anames)


# Feature groups (used for ablations and for turning SHAP values into explanations)
COLLAB_FEATURES = ["ease_z", "ease_rank", "userknn_z", "userknn_rank", "itemknn_z", "itemknn_rank",
                   "svd_pred", "svd_z"]
CONTENT_FEATURES = ["content_z", "content_rank", "genre_affinity", "director_liked", "director_mean",
                    "actor_liked", "year_gap"]
RECEPTION_FEATURES = ["bayes_rating", "like_rate", "tmdb_vote", "tmdb_log_votes"]
SENTIMENT_FEATURES = ["tag_sentiment", "log_tag_count", "overview_tone"]
POPULARITY_FEATURES = ["log_pop", "log_n_ratings", "pop_gap", "trend_pop", "trending_rank", "item_age_weeks"]
CONTEXT_FEATURES = ["year", "runtime", "user_log_hist", "user_mean_rating", "user_like_rate",
                    "user_mean_year", "user_mean_logpop", "n_retrievers"]
ALL_FEATURES = (COLLAB_FEATURES + CONTENT_FEATURES + RECEPTION_FEATURES + SENTIMENT_FEATURES
                + POPULARITY_FEATURES + CONTEXT_FEATURES)


def _zscore(S: np.ndarray) -> np.ndarray:
    finite = np.isfinite(S)
    X = np.where(finite, S, np.nan)
    mu = np.nanmean(X, axis=1, keepdims=True)
    sd = np.nanstd(X, axis=1, keepdims=True) + 1e-9
    return np.where(finite, (S - mu) / sd, -10.0)


def build_features(h: History, scores: dict[str, np.ndarray], top: dict[str, np.ndarray],
                   items: ItemTable, age_weeks: np.ndarray | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Candidates = union of every retriever's top list. Returns (pairs, features).

    ``pairs`` is an (n, 2) array of (row-in-batch, item); ``features`` has one row per pair.
    """
    b, n_items = scores["ease"].shape
    # ---- candidate union + per-retriever rank of each candidate
    rank = {}
    cand = np.zeros((b, n_items), bool)
    for name, lists in top.items():
        R = np.full((b, n_items), RETRIEVER_RANK_DEPTH, np.int16)
        rows = np.repeat(np.arange(b), lists.shape[1])
        R[rows, lists.ravel()] = np.tile(np.arange(1, lists.shape[1] + 1), b)
        rank[name] = R
        cand[rows, lists.ravel()] = True
    seen = h.ratings.tocoo()
    cand[seen.row, seen.col] = False
    rr, ii = np.nonzero(cand)

    F = {}
    for name in ["ease", "userknn", "itemknn", "content"]:
        F[f"{name}_z"] = _zscore(scores[name])[rr, ii]
        F[f"{name}_rank"] = rank[name][rr, ii] if name in rank else np.full(len(rr), RETRIEVER_RANK_DEPTH)
    F["trend_pop"] = scores["trending"][rr, ii]
    F["trending_rank"] = rank["trending"][rr, ii]
    F["item_age_weeks"] = np.clip(age_weeks[rr, ii], -520, 5200) if age_weeks is not None else np.zeros(len(rr))
    F["svd_pred"] = scores["svd"][rr, ii]
    F["svd_z"] = _zscore(scores["svd"])[rr, ii]
    F["n_retrievers"] = sum((rank[n][rr, ii] < RETRIEVER_RANK_DEPTH).astype(np.int8) for n in rank)

    # ---- user taste vs item: genres, directors, actors, era, mainstreamness
    W = h.liked.multiply(h.recency).tocsr()
    if W.nnz == 0:
        W = h.seen.multiply(h.recency).tocsr()
    gprof = normalize(np.asarray((W @ items.genres).todense()))
    gitem = normalize(items.genres).tocsr()
    F["genre_affinity"] = np.asarray((gitem[ii].multiply(gprof[rr])).sum(axis=1)).ravel()

    dir_liked = (h.liked @ items.directors).tocsr()          # (b, directors)
    dir_rsum = (h.ratings @ items.directors).tocsr()
    dir_cnt = (h.seen @ items.directors).tocsr()
    DT = items.directors.T.tocsr()
    F["director_liked"] = np.asarray((dir_liked @ DT)[rr, ii]).ravel()
    cnt = np.asarray((dir_cnt @ DT)[rr, ii]).ravel()
    F["director_mean"] = np.where(cnt > 0, np.asarray((dir_rsum @ DT)[rr, ii]).ravel() / np.maximum(cnt, 1), 0.0)
    F["actor_liked"] = np.asarray(((h.liked @ items.actors).tocsr() @ items.actors.T.tocsr())[rr, ii]).ravel()

    num = items.num
    seen_w = h.seen.tocsr()
    nh = np.asarray(seen_w.sum(axis=1)).ravel()
    nh_safe = np.maximum(nh, 1)
    u_mean_year = np.asarray(seen_w @ num["year"].to_numpy()).ravel() / nh_safe
    u_mean_pop = np.asarray(seen_w @ num["log_pop"].to_numpy()).ravel() / nh_safe
    u_mean_rating = np.asarray(h.ratings.sum(axis=1)).ravel() / nh_safe
    u_like_rate = np.asarray(h.liked.sum(axis=1)).ravel() / nh_safe

    for c in ["bayes_rating", "like_rate", "tmdb_vote", "tmdb_log_votes", "tag_sentiment", "log_tag_count",
              "overview_tone", "log_pop", "log_n_ratings", "year", "runtime"]:
        F[c] = num[c].to_numpy()[ii]
    F["year_gap"] = F["year"] - u_mean_year[rr]
    F["pop_gap"] = F["log_pop"] - u_mean_pop[rr]
    F["user_log_hist"] = np.log1p(nh)[rr]
    F["user_mean_rating"] = u_mean_rating[rr]
    F["user_like_rate"] = u_like_rate[rr]
    F["user_mean_year"] = u_mean_year[rr]
    F["user_mean_logpop"] = u_mean_pop[rr]
    feats = pd.DataFrame({c: np.asarray(F[c], dtype=np.float32) for c in ALL_FEATURES})
    return np.stack([rr, ii], axis=1), feats
