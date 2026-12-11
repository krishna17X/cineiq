"""Content-based retrievers: recommend movies that *look like* what the user liked.

Two item representations:
* ``meta``  - TF-IDF over structured tokens: genres, director, writers, top actors, plot
              keywords, language and decade. Names stay whole ("dir:christopher_nolan"),
              so "Tom Hanks" and "Tom Cruise" do not collide on the token "tom".
* ``embed`` - the 512-d multimodal content embedding shipped with the enriched TMDB set.

The user profile is the recency-weighted sum of the vectors of movies they liked, so
recent taste counts more than what they watched years ago.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .base import History, Retriever


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")


def movie_tokens(m: pd.Series) -> list[str]:
    toks = [f"genre:{_slug(g)}" for g in m["genres"]]
    toks += [f"dir:{_slug(d)}" for d in m["directors"]] * 2          # directors count double
    toks += [f"wri:{_slug(w)}" for w in m["writers"][:3]]
    toks += [f"act:{_slug(a)}" for a in m["actors"][:5]]
    toks += [f"kw:{_slug(k)}" for k in m["keywords"][:15]]
    if isinstance(m["original_language"], str):
        toks.append(f"lang:{m['original_language']}")
    if pd.notna(m["year"]):
        toks.append(f"decade:{int(m['year']) // 10 * 10}")
    return toks


def build_meta_matrix(movies: pd.DataFrame) -> tuple[sp.csr_matrix, TfidfVectorizer]:
    vec = TfidfVectorizer(analyzer=lambda toks: toks, min_df=2, sublinear_tf=True)
    M = vec.fit_transform(movies.apply(movie_tokens, axis=1))
    return normalize(M).astype(np.float32).tocsr(), vec


class ContentRetriever(Retriever):
    def __init__(self, V, name: str):
        self.V = V            # (n_items, d) dense ndarray or sparse, rows L2-normalised
        self.name = name
        self._VT = V.T.tocsr() if sp.issparse(V) else np.ascontiguousarray(V.T)

    def profiles(self, h: History):
        W = h.liked.multiply(h.recency).tocsr()
        empty = np.asarray(W.sum(axis=1)).ravel() == 0
        if empty.any():  # users with no 4+ ratings: fall back to everything they watched
            W = W.tolil()
            seen = h.seen.multiply(h.recency).tocsr()
            for r in np.flatnonzero(empty):
                W[r] = seen[r]
            W = W.tocsr()
        Pm = W @ self.V
        return normalize(Pm) if sp.issparse(Pm) else normalize(np.asarray(Pm))

    def score(self, h: History) -> np.ndarray:
        S = self.profiles(h) @ self._VT
        return np.asarray(S.todense()) if sp.issparse(S) else np.asarray(S)
