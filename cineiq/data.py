"""Raw data -> clean movie table, interaction matrices and a leak-free temporal split.

Sources
-------
* MovieLens 25M ratings (162K users, 25M ratings, with timestamps)
* TMDB metadata enriched with directors, writers, main actors and a 512-d content
  embedding per movie (``tmdb_enriched.parquet``)
* TMDB ``movies_metadata.csv`` / ``keywords.csv`` for poster paths and plot keywords
* MovieLens ``links.csv`` bridges MovieLens ids and TMDB ids
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.csv as pv
import scipy.sparse as sp

from .config import CFG, ML25M, POSTER_BASE, PROCESSED, TMDB, TMDB_ENRICHED, Config


# --------------------------------------------------------------------------- loading
def load_ratings() -> pd.DataFrame:
    df = pv.read_csv(ML25M / "ratings.csv").to_pandas()
    return df.astype({"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})


def load_tags() -> pd.DataFrame:
    return pd.read_csv(ML25M / "tags.csv", dtype={"tag": str}).dropna(subset=["tag"])


def _names(raw, key: str | None = "name") -> list[str]:
    """Parse "[{'name': 'Drama'}, ...]" or "['A', 'B']" strings into a list of names."""
    if not isinstance(raw, str) or not raw:
        return []
    try:
        items = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    out = []
    for it in items:
        if isinstance(it, dict) and key:
            if it.get(key):
                out.append(str(it[key]))
        elif isinstance(it, str) and it:
            out.append(it)
    return out


def build_movies() -> tuple[pd.DataFrame, np.ndarray]:
    """One row per MovieLens movie that has TMDB metadata + a content embedding."""
    enr = pd.read_parquet(
        TMDB_ENRICHED,
        columns=["tmdb_id", "title", "plot_description", "genres", "tagline", "director", "writer",
                 "main_actors", "original_language", "runtime", "vote_average", "vote_count",
                 "release_date", "popularity", "content_embedding"],
    ).drop_duplicates("tmdb_id")

    links = pd.read_csv(ML25M / "links.csv").dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(int)
    links = links.drop_duplicates("tmdbId").drop_duplicates("movieId")

    meta = pd.read_csv(TMDB / "movies_metadata.csv", low_memory=False,
                       usecols=["id", "imdb_id", "poster_path", "overview"])
    meta["id"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["id"]).astype({"id": int}).drop_duplicates("id")

    kw = pd.read_csv(TMDB / "keywords.csv")
    kw["id"] = pd.to_numeric(kw["id"], errors="coerce")
    kw = kw.dropna(subset=["id"]).astype({"id": int}).drop_duplicates("id")
    kw["keywords"] = kw["keywords"].map(_names)

    ml_movies = pd.read_csv(ML25M / "movies.csv")

    df = links.merge(enr, left_on="tmdbId", right_on="tmdb_id", how="inner")
    df = df.merge(meta, left_on="tmdbId", right_on="id", how="left").drop(columns=["id"])
    df = df.merge(kw, left_on="tmdbId", right_on="id", how="left").drop(columns=["id"])
    df = df.merge(ml_movies[["movieId", "genres"]].rename(columns={"genres": "ml_genres"}),
                  on="movieId", how="left")

    genres = df["genres"].map(_names)
    ml_genres = df["ml_genres"].fillna("").map(
        lambda s: [g for g in s.split("|") if g and g != "(no genres listed)"])
    df["genres"] = [g if g else m for g, m in zip(genres, ml_genres)]
    df["directors"] = df["director"].map(lambda s: _names(s, None))
    df["writers"] = df["writer"].map(lambda s: _names(s, None))
    df["actors"] = df["main_actors"].map(lambda s: _names(s, None))
    df["keywords"] = df["keywords"].map(lambda v: v if isinstance(v, list) else [])
    df["overview"] = df["plot_description"].fillna(df["overview"]).fillna("")
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df["poster_url"] = np.where(df["poster_path"].notna(), POSTER_BASE + df["poster_path"].astype(str), None)

    cols = ["movieId", "tmdbId", "imdb_id", "title", "year", "genres", "directors", "writers", "actors",
            "keywords", "overview", "tagline", "original_language", "runtime", "vote_average",
            "vote_count", "popularity", "poster_url"]
    emb = np.stack(df["content_embedding"].to_numpy()).astype(np.float32)
    movies = df[cols].rename(columns={"popularity": "tmdb_popularity"}).reset_index(drop=True)
    return movies, emb


# --------------------------------------------------------------------------- split
@dataclass
class Split:
    train: pd.DataFrame      # columns u, i, rating, ts   (indices, not raw ids)
    holdout: pd.DataFrame    # columns u, i, rating, ts, split in {"val", "test"}
    movies: pd.DataFrame     # catalog only, row i == item index i
    embeddings: np.ndarray   # (n_items, 512), row-aligned with movies
    user_ids: np.ndarray     # user index -> MovieLens userId
    n_users: int
    n_items: int


def make_split(ratings: pd.DataFrame, movies: pd.DataFrame, emb: np.ndarray, cfg: Config = CFG) -> Split:
    """Temporal hold-out for two disjoint random user samples.

    For every validation / test user the *last* ``holdout_per_user`` ratings (by timestamp)
    are hidden; models only ever see the earlier ones. This mirrors production: predict
    what a user watches next from what they watched before. All other users stay fully in
    training, so every model is fitted once and evaluated without leakage.
    """
    r = ratings[ratings["movieId"].isin(movies["movieId"])]
    users = np.sort(r["userId"].unique())
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(users)
    val_users = set(perm[: cfg.n_val_users].tolist())
    test_users = set(perm[cfg.n_val_users: cfg.n_val_users + cfg.n_test_users].tolist())

    r = r.sort_values(["userId", "timestamp", "movieId"], kind="mergesort")
    from_end = r.groupby("userId").cumcount(ascending=False)
    is_eval_user = r["userId"].isin(val_users | test_users)
    hold_mask = is_eval_user & (from_end < cfg.holdout_per_user)
    train, hold = r[~hold_mask], r[hold_mask].copy()

    counts = train["movieId"].value_counts()
    catalog = np.sort(counts[counts >= cfg.min_item_ratings].index.to_numpy())
    train = train[train["movieId"].isin(catalog)]
    hold = hold[hold["movieId"].isin(catalog)]

    item_of = pd.Series(np.arange(len(catalog)), index=catalog)
    user_ids = np.sort(pd.concat([train["userId"], hold["userId"]]).unique())
    user_of = pd.Series(np.arange(len(user_ids)), index=user_ids)

    def to_idx(df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "u": user_of.loc[df["userId"]].to_numpy().astype(np.int32),
            "i": item_of.loc[df["movieId"]].to_numpy().astype(np.int32),
            "rating": df["rating"].to_numpy(np.float32),
            "ts": df["timestamp"].to_numpy(np.int64),
        })

    train_idx = to_idx(train)
    hold_idx = to_idx(hold)
    hold_idx["split"] = np.where(hold["userId"].isin(val_users).to_numpy(), "val", "test")

    pos = pd.Series(np.arange(len(movies)), index=movies["movieId"]).loc[catalog].to_numpy()
    cat_movies = movies.iloc[pos].reset_index(drop=True)
    cat_movies.insert(0, "item", np.arange(len(catalog), dtype=np.int32))
    return Split(train_idx, hold_idx, cat_movies, emb[pos], user_ids, len(user_ids), len(catalog))


# --------------------------------------------------------------------------- matrices
def to_csr(df: pd.DataFrame, n_users: int, n_items: int, values: str | None = "rating",
           dtype=np.float32) -> sp.csr_matrix:
    data = np.ones(len(df), dtype) if values is None else df[values].to_numpy(dtype)
    m = sp.csr_matrix((data, (df["u"].to_numpy(), df["i"].to_numpy())), shape=(n_users, n_items), dtype=dtype)
    m.sum_duplicates()
    m.sort_indices()
    return m


def recency_weights(hist_ts: sp.csr_matrix, halflife: float) -> sp.csr_matrix:
    """Same sparsity as ``hist_ts``; each entry = 0.5 ** (rank-from-most-recent / halflife)."""
    out = hist_ts.copy().astype(np.float32)
    for r in range(out.shape[0]):
        s, e = out.indptr[r], out.indptr[r + 1]
        if e == s:
            continue
        ts = hist_ts.data[s:e]
        rank = np.empty(e - s, np.float32)
        rank[np.argsort(-ts, kind="stable")] = np.arange(e - s, dtype=np.float32)
        out.data[s:e] = np.power(0.5, rank / halflife)
    return out


# --------------------------------------------------------------------------- persistence
def save_split(s: Split, path=PROCESSED) -> None:
    path.mkdir(parents=True, exist_ok=True)
    s.train.to_parquet(path / "train.parquet", index=False)
    s.holdout.to_parquet(path / "holdout.parquet", index=False)
    s.movies.to_parquet(path / "movies.parquet", index=False)
    np.save(path / "embeddings.npy", s.embeddings)
    np.save(path / "user_ids.npy", s.user_ids)
    (path / "meta.json").write_text(json.dumps({"n_users": s.n_users, "n_items": s.n_items}))


def load_split(path=PROCESSED) -> Split:
    meta = json.loads((path / "meta.json").read_text())
    return Split(
        train=pd.read_parquet(path / "train.parquet"),
        holdout=pd.read_parquet(path / "holdout.parquet"),
        movies=pd.read_parquet(path / "movies.parquet"),
        embeddings=np.load(path / "embeddings.npy"),
        user_ids=np.load(path / "user_ids.npy"),
        n_users=meta["n_users"], n_items=meta["n_items"],
    )
