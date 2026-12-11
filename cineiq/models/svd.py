"""Biased matrix factorisation (Funk SVD) trained with the Surprise library.

r_hat(u, i) = mu + b_u + b_i + p_u . q_i

Optimises squared rating error, so it is the model we report RMSE/MAE for. For ranking
it is only one signal among several: predicted *ratings* favour niche, highly rated titles
that most users would never actually pick.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CFG, Config
from .base import History, Retriever


class SVDRetriever(Retriever):
    name = "svd"

    def __init__(self, cfg: Config = CFG):
        self.cfg = cfg

    # ------------------------------------------------------------------ training
    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "SVDRetriever":
        from surprise import SVD, Dataset, Reader

        t0 = time.time()
        data = Dataset.load_from_df(train[["u", "i", "rating"]], Reader(rating_scale=(0.5, 5.0)))
        ts = data.build_full_trainset()
        algo = SVD(n_factors=self.cfg.svd_factors, n_epochs=self.cfg.svd_epochs, lr_all=self.cfg.svd_lr,
                   reg_all=self.cfg.svd_reg, random_state=self.cfg.seed)
        algo.fit(ts)
        f = self.cfg.svd_factors
        self.mu = float(ts.global_mean)
        self.P = np.zeros((n_users, f), np.float32)
        self.bu = np.zeros(n_users, np.float32)
        self.Q = np.zeros((n_items, f), np.float32)
        self.bi = np.zeros(n_items, np.float32)
        uraw = np.array([int(ts.to_raw_uid(k)) for k in range(ts.n_users)])
        iraw = np.array([int(ts.to_raw_iid(k)) for k in range(ts.n_items)])
        self.P[uraw], self.bu[uraw] = algo.pu, algo.bu
        self.Q[iraw], self.bi[iraw] = algo.qi, algo.bi
        self.fit_seconds = time.time() - t0
        return self

    def save(self, path: Path) -> None:
        np.savez(path, P=self.P, bu=self.bu, Q=self.Q, bi=self.bi, mu=self.mu)

    @classmethod
    def load(cls, path: Path, cfg: Config = CFG) -> "SVDRetriever":
        z = np.load(path)
        m = cls(cfg)
        m.P, m.bu, m.Q, m.bi, m.mu = z["P"], z["bu"], z["Q"], z["bi"], float(z["mu"])
        return m

    # ------------------------------------------------------------------ inference
    def _fold_in(self, h: History, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Least-squares user vector for users not in the training matrix."""
        f = self.Q.shape[1]
        P = np.zeros((len(rows), f), np.float32)
        b = np.zeros(len(rows), np.float32)
        lam = self.cfg.svd_reg  # SGD applies reg per rating, i.e. ~ reg * n_u in closed form
        for k, r in enumerate(rows):
            s, e = h.ratings.indptr[r], h.ratings.indptr[r + 1]
            if e == s:
                continue
            items, vals = h.ratings.indices[s:e], h.ratings.data[s:e]
            resid = vals - self.mu - self.bi[items]
            b[k] = resid.sum() / (len(items) + 5.0)
            Qh = self.Q[items]
            A = Qh.T @ Qh + (lam * len(items) + 1e-3) * np.eye(f, dtype=np.float32)
            P[k] = np.linalg.solve(A, Qh.T @ (resid - b[k]))
        return P, b

    def user_vectors(self, h: History) -> tuple[np.ndarray, np.ndarray]:
        idx = h.user_index
        P = np.zeros((len(h), self.Q.shape[1]), np.float32)
        b = np.zeros(len(h), np.float32)
        known = idx >= 0
        P[known], b[known] = self.P[idx[known]], self.bu[idx[known]]
        new = np.flatnonzero(~known)
        if len(new):
            P[new], b[new] = self._fold_in(h, new)
        return P, b

    def predict(self, h: History) -> np.ndarray:
        """Predicted rating for every (user, item)."""
        P, b = self.user_vectors(h)
        return self.mu + b[:, None] + self.bi[None, :] + P @ self.Q.T

    def score(self, h: History) -> np.ndarray:
        return self.predict(h)
