"""The serving facade used by both the FastAPI service and the Streamlit dashboard.

At serving time every user's *full* history (training + the hidden evaluation ratings) is
used; the models themselves are the ones evaluated offline.
"""
from __future__ import annotations

import dataclasses
import json
import time
from collections import Counter
from functools import cached_property

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from .config import ARTIFACTS, CFG, REPORTS, ROOT
from .context import Context
from .data import load_split
from .explain import explain_one
from .hybrid import HybridRecommender
from .models.base import History, mask_seen, top_k
from .pipeline import load_item_table, load_retrievers

METHODS = ["hybrid", "ease", "userknn", "itemknn", "content", "svd", "trending", "popularity"]
METHOD_BLURB = {
    "ease": "Pattern match with everything you have watched (EASE)",
    "userknn": "Loved by the 100 users most similar to you",
    "itemknn": "Often watched alongside your favourites",
    "content": "Similar genres, directors, cast and themes",
    "svd": "High predicted rating (matrix factorisation)",
    "trending": "Trending with viewers lately",
    "popularity": "One of the most-liked movies overall",
}


class UnknownUser(KeyError):
    pass


class UnknownMovie(KeyError):
    pass


class CineIQEngine:
    def __init__(self, cfg=CFG):
        t0 = time.time()
        split = load_split()
        cols = ["u", "i", "rating", "ts"]
        full = pd.concat([split.train[cols], split.holdout[cols]], ignore_index=True)
        self.ctx = Context(dataclasses.replace(split, train=full), cfg)
        self.retrievers = load_retrievers(self.ctx)
        self.items = load_item_table(self.ctx)
        info = json.loads((ARTIFACTS / "rankers.json").read_text())
        self.hyb = HybridRecommender(self.retrievers, self.items, cfg)
        self.hyb.load_ranker(ARTIFACTS / "ranker_hybrid.json", info["variants"]["hybrid"]["features"])
        self.sent = pd.read_parquet(ARTIFACTS / "sentiment_features.parquet").set_index("item")
        self.movies = split.movies
        self.content_vecs = self.retrievers["content"].V
        self.user_ids = split.user_ids
        self.user_index = {int(u): k for k, u in enumerate(split.user_ids)}
        self.item_of = {int(m): k for k, m in enumerate(self.movies["movieId"])}
        poster_dir = ROOT / "app" / "static" / "posters"
        self.local_posters = {int(p.stem) for p in poster_dir.glob("*.jpg")} if poster_dir.exists() else set()
        self.load_seconds = time.time() - t0

    # ------------------------------------------------------------------ lookups
    def _u(self, user_id: int) -> int:
        try:
            return self.user_index[int(user_id)]
        except KeyError:
            raise UnknownUser(user_id) from None

    def _i(self, movie_id: int) -> int:
        try:
            return self.item_of[int(movie_id)]
        except KeyError:
            raise UnknownMovie(movie_id) from None

    def movie_card(self, item: int) -> dict:
        m = self.movies.iloc[item]
        s = self.sent.loc[item]
        num = self.items.num.iloc[item]
        return {
            "movie_id": int(m["movieId"]), "title": m["title"],
            "year": None if pd.isna(m["year"]) else int(m["year"]),
            "genres": list(m["genres"]), "directors": list(m["directors"]), "actors": list(m["actors"][:5]),
            "overview": m["overview"], "poster_url": m["poster_url"],
            "local_poster": (f"app/static/posters/{int(m['movieId'])}.jpg"
                             if int(m["movieId"]) in self.local_posters else None),
            "tmdb_vote": None if pd.isna(m["vote_average"]) else float(m["vote_average"]),
            "movielens_rating": round(float(num["bayes_rating"]), 2),
            "n_ratings": int(round(np.expm1(num["log_n_ratings"]))),
            "audience_sentiment": round(float(s["tag_sentiment"]), 3),
            "praise_tags": list(s["praise_tags"]), "top_tags": list(s["top_tags"]),
        }

    def movie(self, movie_id: int) -> dict:
        return self.movie_card(self._i(movie_id))

    def search(self, q: str, limit: int = 10) -> list[dict]:
        q = q.strip().lower()
        if not q:
            return []
        hit = self.movies["title"].str.lower().str.contains(q, regex=False)
        idx = np.flatnonzero(hit.to_numpy())
        idx = idx[np.argsort(-self.items.num["log_pop"].to_numpy()[idx])][:limit]
        return [self.movie_card(int(i)) for i in idx]

    @cached_property
    def sample_users(self) -> list[int]:
        """Demo viewers: 120-400 ratings spread over 4+ years, so taste drift is visible."""
        T = self.ctx.T
        n = np.diff(T.indptr)
        first = np.minimum.reduceat(T.data, T.indptr[:-1]) if T.nnz else np.zeros(len(n))
        last = np.maximum.reduceat(T.data, T.indptr[:-1]) if T.nnz else np.zeros(len(n))
        span_years = (last - first) / (365.25 * 86400)
        cand = np.flatnonzero((n >= 120) & (n <= 400) & (span_years >= 4))
        rng = np.random.default_rng(7)
        return sorted(int(self.user_ids[u]) for u in rng.choice(cand, 25, replace=False))

    # ------------------------------------------------------------------ user facts for explanations
    def _user_facts(self, h: History) -> dict:
        liked = h.liked.indices if h.liked.nnz else h.seen.indices
        mv = self.movies.iloc[liked]
        w = h.recency[0, liked].toarray().ravel() if len(liked) else np.array([])
        g = Counter()
        for gs, wt in zip(mv["genres"], w):
            for x in gs:
                g[x] += wt
        return {
            "top_genres": [x for x, _ in g.most_common(5)],
            "director_likes": Counter(d for ds in mv["directors"] for d in ds),
            "actor_likes": Counter(a for As in mv["actors"] for a in As[:5]),
        }

    # ------------------------------------------------------------------ recommendations
    def _recommend(self, h: History, n: int, method: str, diversity: float, explain: bool) -> dict:
        t0 = time.time()
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        out = []
        if method == "hybrid":
            recs, bt, s = self.hyb.recommend_batch(h, n, diversity, self.content_vecs)
            items = recs[0][recs[0] >= 0]
            pos = {int(it): k for k, it in enumerate(bt.pairs[:, 1])}
            rows = [pos[int(it)] for it in items]
            anchors, sims = self.retrievers["itemknn"].anchors(h, items[None, :])
            contrib = self.hyb.contributions(bt.X.iloc[rows]) if explain else None
            facts = self._user_facts(h) if explain else None
            for k, it in enumerate(items):
                card = self.movie_card(int(it))
                card["score"] = round(float(s[rows[k]]), 4)
                if explain:
                    a = int(anchors[0, k])
                    anchor = self.movies.iloc[a]["title"] if a >= 0 and sims[0, k] > 0.05 else None
                    card.update(explain_one(contrib.iloc[k], bt.X.iloc[rows[k]], self.movies.iloc[int(it)],
                                            self.sent.loc[int(it)], facts, anchor))
                    card["because_you_liked"] = (None if anchor is None else
                                                 int(self.movies.iloc[a]["movieId"]))
                out.append(card)
        else:
            S = mask_seen(self.retrievers[method].score(h).astype(np.float32), h)
            items = top_k(S, n)[0]
            anchors, sims = self.retrievers["itemknn"].anchors(h, items[None, :])
            for k, it in enumerate(items):
                card = self.movie_card(int(it))
                card["score"] = round(float(S[0, it]), 4)
                a = int(anchors[0, k])
                reasons = [METHOD_BLURB[method]]
                if a >= 0 and sims[0, k] > 0.05:
                    reasons.insert(0, f"Because you liked {self.movies.iloc[a]['title']}")
                card["reasons"] = reasons
                out.append(card)
        return {"method": method, "diversity": diversity, "count": len(out),
                "latency_ms": round((time.time() - t0) * 1000, 1), "recommendations": out}

    def recommend(self, user_id: int, n: int = 10, method: str = "hybrid", diversity: float = 0.0,
                  explain: bool = True) -> dict:
        h = self.ctx.history(np.array([self._u(user_id)]))
        return {"user_id": int(user_id), **self._recommend(h, n, method, diversity, explain)}

    def recommend_new_user(self, liked_movie_ids: list[int], n: int = 10, method: str = "hybrid",
                           diversity: float = 0.0, explain: bool = True) -> dict:
        items = np.array([self._i(m) for m in liked_movie_ids])
        if not len(items):
            raise ValueError("pick at least one movie")
        h = self.ctx.history_from_ratings(items, np.full(len(items), 5.0))
        return {"user_id": None, "seed_movies": [int(m) for m in liked_movie_ids],
                **self._recommend(h, n, method, diversity, explain)}

    def similar(self, movie_id: int, n: int = 10) -> dict:
        i = self._i(movie_id)
        collab = self.retrievers["itemknn"].S[i].toarray().ravel()
        content = np.asarray(self.content_vecs @ self.content_vecs[i].T.toarray()).ravel()
        score = 0.55 * collab / (collab.max() + 1e-9) + 0.45 * content / (content.max() + 1e-9)
        score[i] = -np.inf
        top = np.argsort(-score)[:n]
        seed = self.movies.iloc[i]
        out = []
        for j in top:
            card = self.movie_card(int(j))
            m = self.movies.iloc[int(j)]
            why = []
            if collab[j] > 0:
                why.append("Often watched by the same people")
            same_dir = set(seed["directors"]) & set(m["directors"])
            if same_dir:
                why.append("Same director: " + ", ".join(sorted(same_dir)))
            shared_cast = [a for a in m["actors"][:5] if a in set(seed["actors"][:5])]
            if shared_cast:
                why.append("Shared cast: " + ", ".join(shared_cast[:2]))
            shared_g = [g for g in m["genres"] if g in seed["genres"]]
            if shared_g:
                why.append("Both " + " / ".join(shared_g[:3]))
            card.update({"score": round(float(score[j]), 4), "co_watch": round(float(collab[j]), 4),
                         "content_similarity": round(float(content[j]), 4), "reasons": why})
            out.append(card)
        return {"movie": self.movie_card(i), "count": len(out), "similar": out}

    # ------------------------------------------------------------------ taste profile
    @cached_property
    def _global_genre_share(self) -> pd.Series:
        per_item = np.asarray(self.ctx.seen.sum(axis=0)).ravel()
        g = per_item @ self.items.genres.toarray()
        return pd.Series(g / g.sum(), index=self.items.genre_names)

    def profile(self, user_id: int) -> dict:
        u = self._u(user_id)
        R, T = self.ctx.R[u], self.ctx.T[u]
        df = pd.DataFrame({"item": R.indices, "rating": R.data,
                           "ts": pd.to_datetime(T.data, unit="s")}).sort_values("ts")
        mv = self.movies.iloc[df["item"]].reset_index(drop=True)
        df = pd.concat([df.reset_index(drop=True), mv[["title", "year", "genres", "directors", "actors"]]], axis=1)
        liked = df[df["rating"] >= self.ctx.cfg.like_threshold]

        ge = df.explode("genres").dropna(subset=["genres"])
        gstats = ge.groupby("genres").agg(count=("rating", "size"), avg_rating=("rating", "mean"))
        gstats["share"] = gstats["count"] / gstats["count"].sum()
        gstats["global_share"] = self._global_genre_share.reindex(gstats.index).fillna(0)
        gstats["affinity"] = gstats["share"] / gstats["global_share"].replace(0, np.nan)
        gstats = gstats.sort_values("count", ascending=False)

        df["decade"] = (df["year"] // 10 * 10).astype("Int64")
        dec = df.dropna(subset=["decade"]).groupby("decade").agg(count=("rating", "size"),
                                                                 avg_rating=("rating", "mean"))

        def people(col: str, top: int = 8) -> list[dict]:
            e = df.explode(col).dropna(subset=[col])
            s = e.groupby(col).agg(count=("rating", "size"), avg_rating=("rating", "mean"),
                                   liked=("rating", lambda r: int((r >= self.ctx.cfg.like_threshold).sum())))
            s = s[s["count"] >= 2].sort_values(["liked", "avg_rating"], ascending=False).head(top)
            return [{"name": k, **{c: (round(float(v), 2) if c == "avg_rating" else int(v)) for c, v in r.items()}}
                    for k, r in s.iterrows()]

        df["year_rated"] = df["ts"].dt.year
        top_g = gstats.index[:6].tolist()
        drift = (ge.assign(year_rated=pd.to_datetime(ge["ts"]).dt.year)
                 .query("genres in @top_g").groupby(["year_rated", "genres"]).size()
                 .unstack(fill_value=0))
        per_year = df["year_rated"].value_counts()
        drift = drift[drift.index.isin(per_year[per_year >= 10].index)]   # a year of 2 ratings is noise, not drift
        drift = drift.div(drift.sum(axis=1), axis=0).round(3)
        return {
            "user_id": int(user_id),
            "n_ratings": int(len(df)), "n_liked": int(len(liked)),
            "mean_rating": round(float(df["rating"].mean()), 2),
            "first_rating": str(df["ts"].min().date()), "last_rating": str(df["ts"].max().date()),
            "genres": [{"genre": g, **{k: round(float(v), 3) for k, v in r.items()}} for g, r in gstats.iterrows()],
            "decades": [{"decade": int(d), "count": int(r["count"]), "avg_rating": round(float(r["avg_rating"]), 2)}
                        for d, r in dec.iterrows()],
            "directors": people("directors"), "actors": people("actors"),
            "rating_histogram": {str(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
            "taste_drift": {str(y): r.to_dict() for y, r in drift.iterrows()},
            "recent_likes": [self.movie_card(int(i)) | {"your_rating": float(r)}
                             for i, r in zip(liked["item"].tail(8)[::-1], liked["rating"].tail(8)[::-1])],
        }

    # ------------------------------------------------------------------ offline report
    @cached_property
    def report(self) -> dict:
        out = {}
        for name in ["results.json", "sentiment_benchmark.json"]:
            p = REPORTS / name
            if p.exists():
                out[name.removesuffix(".json")] = json.loads(p.read_text())
        p = ARTIFACTS / "rankers.json"
        if p.exists():
            out["rankers"] = json.loads(p.read_text())
        return out
