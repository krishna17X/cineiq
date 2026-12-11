"""Shared in-memory state for training, evaluation and serving: interaction matrices,
per-user histories and the held-out relevance sets."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import CFG, Config
from .data import Split, recency_weights, to_csr
from .models.base import History


@dataclass
class Context:
    split: Split
    cfg: Config = CFG
    R: sp.csr_matrix = field(init=False)       # training ratings  (users x items)
    T: sp.csr_matrix = field(init=False)       # training timestamps, same sparsity
    seen: sp.csr_matrix = field(init=False)
    liked: sp.csr_matrix = field(init=False)

    def __post_init__(self):
        s = self.split
        self.R = to_csr(s.train, s.n_users, s.n_items, "rating")
        self.T = to_csr(s.train, s.n_users, s.n_items, "ts", dtype=np.float64)
        self.seen = (self.R != 0).astype(np.float32).tocsr()
        self.liked = (self.R >= self.cfg.like_threshold).astype(np.float32).tocsr()
        self.liked.eliminate_zeros()

    # ------------------------------------------------------------------ eval users
    def eval_users(self, which: str) -> tuple[np.ndarray, list[set]]:
        """Users of the given split with >= 1 relevant hidden movie, and those movies."""
        h = self.split.holdout
        h = h[(h["split"] == which) & (h["rating"] >= self.cfg.like_threshold)]
        g = h.groupby("u")["i"].apply(set)
        return g.index.to_numpy(np.int64), g.tolist()

    def heldout_ratings(self, which: str) -> pd.DataFrame:
        h = self.split.holdout
        return h[h["split"] == which]

    # ------------------------------------------------------------------ histories
    def history(self, users: np.ndarray) -> History:
        R = self.R[users]
        T = self.T[users]
        liked = (R >= self.cfg.like_threshold).astype(np.float32).tocsr()
        liked.eliminate_zeros()
        last = np.asarray(T.max(axis=1).todense()).ravel()
        return History(R, liked, recency_weights(T, self.cfg.recency_halflife), np.asarray(users), last)

    def history_from_ratings(self, items: np.ndarray, ratings: np.ndarray) -> History:
        """History of a brand-new user (cold start): items rated in the order given, oldest first."""
        n = self.split.n_items
        R = sp.csr_matrix((ratings.astype(np.float32), (np.zeros(len(items), int), items)), shape=(1, n))
        T = sp.csr_matrix((np.arange(1, len(items) + 1, dtype=np.float64), (np.zeros(len(items), int), items)),
                          shape=(1, n))
        liked = (R >= self.cfg.like_threshold).astype(np.float32).tocsr()
        liked.eliminate_zeros()
        now = np.array([float(self.split.train["ts"].max())])
        return History(R.tocsr(), liked, recency_weights(T.tocsr(), self.cfg.recency_halflife), np.array([-1]), now)
