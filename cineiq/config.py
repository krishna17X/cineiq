"""Paths and hyper-parameters for the whole project, in one place."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

ML25M = RAW / "ml-25m"
TMDB = RAW / "tmdb"
TMDB_ENRICHED = RAW / "tmdb_enriched.parquet"
IMDB_REVIEWS = RAW / "imdb_reviews.csv"

POSTER_BASE = "https://image.tmdb.org/t/p/w342"


@dataclass(frozen=True)
class Config:
    # --- data / evaluation protocol -------------------------------------
    seed: int = 42
    like_threshold: float = 4.0       # a held-out rating >= this counts as "relevant"
    min_item_ratings: int = 30        # catalog = movies with >= this many training ratings
    holdout_per_user: int = 10        # last N ratings (by time) of each eval user are hidden
    n_val_users: int = 6000           # users whose hidden ratings train the ranker
    n_test_users: int = 6000          # disjoint users whose hidden ratings score every model
    k: int = 10                       # cut-off for all top-K metrics

    # --- retrievers ------------------------------------------------------
    ease_lambda: float = 5000.0     # tuned on validation users
    itemknn_neighbors: int = 100
    itemknn_shrink: float = 20.0
    userknn_neighbors: int = 100
    svd_factors: int = 100
    svd_epochs: int = 20
    svd_lr: float = 0.005
    svd_reg: float = 0.02
    recency_halflife: float = 40.0    # in interactions: the 40th most recent like weighs 1/2

    # --- hybrid ranker ---------------------------------------------------
    candidates_per_retriever: int = 100
    ranker_estimators: int = 600
    ranker_learning_rate: float = 0.05
    ranker_max_depth: int = 6

    def as_dict(self) -> dict:
        return asdict(self)


CFG = Config()
