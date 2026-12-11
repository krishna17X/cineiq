"""Common interface for every retriever.

A retriever scores the *whole catalog* for a batch of users given their interaction
history. History is passed explicitly (rather than looked up by user id) so the same code
serves known users, hidden-history evaluation users and brand-new users who just picked a
few movies they like ("fold-in").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class History:
    """Interaction history of a batch of users, all matrices shape (batch, n_items)."""
    ratings: sp.csr_matrix          # explicit rating values
    liked: sp.csr_matrix            # 1 where rating >= like threshold
    recency: sp.csr_matrix          # weight in (0, 1], 1 = most recent interaction
    user_index: np.ndarray          # training-matrix row of each user, -1 for new users
    last_ts: np.ndarray             # unix time of each user's latest known rating ("now" for them)

    @property
    def seen(self) -> sp.csr_matrix:
        return (self.ratings != 0).astype(np.float32).tocsr()

    def __len__(self) -> int:
        return self.ratings.shape[0]


class Retriever:
    name: str = "base"

    def score(self, h: History) -> np.ndarray:  # (batch, n_items), higher = better
        raise NotImplementedError


def mask_seen(scores: np.ndarray, h: History) -> np.ndarray:
    """Set already-rated items to -inf so they are never recommended."""
    seen = h.ratings.tocoo()
    scores[seen.row, seen.col] = -np.inf
    return scores


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Row-wise indices of the k largest scores, best first."""
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)
