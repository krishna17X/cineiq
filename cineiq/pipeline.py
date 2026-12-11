"""Fit / save / load every retriever and the item table, so training, evaluation and
serving all use exactly the same objects."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import ARTIFACTS, CFG, Config
from .context import Context
from .features import ItemTable
from .models.collab import EASE, ItemKNN, Popularity, Trending, UserKNN, gram_matrix
from .models.content import ContentRetriever, build_meta_matrix
from .models.svd import SVDRetriever


def fit_retrievers(ctx: Context, cfg: Config = CFG, out: Path = ARTIFACTS, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    t = time.time(); G = gram_matrix(ctx.seen); timings["gram"] = time.time() - t
    log(f"  gram matrix {G.shape} in {timings['gram']:.0f}s")
    t = time.time(); ease = EASE.fit(G, cfg.ease_lambda); timings["ease"] = time.time() - t
    log(f"  EASE fitted in {timings['ease']:.0f}s")
    t = time.time(); knn = ItemKNN.fit(G, cfg.itemknn_neighbors, cfg.itemknn_shrink); timings["itemknn"] = time.time() - t
    del G
    M, _ = build_meta_matrix(ctx.split.movies)
    np.save(out / "ease_B.npy", ease.B.astype(np.float16))
    sp.save_npz(out / "itemknn_S.npz", knn.S)
    sp.save_npz(out / "content_meta.npz", M)
    (out / "fit_timings.json").write_text(json.dumps(timings, indent=2))
    return timings


def load_retrievers(ctx: Context, cfg: Config = CFG, art: Path = ARTIFACTS) -> dict:
    ease = EASE(np.load(art / "ease_B.npy").astype(np.float32))
    knn = ItemKNN(sp.load_npz(art / "itemknn_S.npz").tocsr())
    content = ContentRetriever(sp.load_npz(art / "content_meta.npz").tocsr(), "content")
    return {
        "ease": ease,
        "userknn": UserKNN(ctx.seen, ctx.liked, cfg.userknn_neighbors),
        "itemknn": knn,
        "content": content,
        "popularity": Popularity(ctx.liked),
        "trending": Trending(ctx.split.train, ctx.split.n_items),
        "svd": SVDRetriever.load(art / "svd.npz", cfg),
    }


def load_item_table(ctx: Context, art: Path = ARTIFACTS) -> ItemTable:
    sent = pd.read_parquet(art / "sentiment_features.parquet")
    return ItemTable.build(ctx.split.movies, ctx.R, sent, ctx.cfg)
