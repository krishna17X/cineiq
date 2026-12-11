"""Audience-reception signals for the sentiment-aware re-ranker.

1. Train a sentiment classifier on the IMDB 50K movie reviews and benchmark it against
   VADER (lexicon) and DistilBERT-SST2 (transformer, zero-shot on this domain).
2. Apply the classifier to what MovieLens users actually wrote about each movie: its
   free-text tags ("masterpiece", "overrated", "boring", "beautiful cinematography"...).
   Scores are Bayesian-smoothed so a movie with 2 tags is not judged as confidently as
   one with 500.
3. Separately score the *tone* of each plot overview with DistilBERT. This measures how
   dark the story is, not how good the film is; it is kept as a feature so the ranker
   (and the ablation table) can show which signal actually matters.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import CFG, IMDB_REVIEWS


def _clean(text: pd.Series) -> pd.Series:
    return text.str.replace(r"<br\s*/?>", " ", regex=True)


def train_review_classifier(seed: int = CFG.seed) -> tuple[Pipeline, dict, pd.DataFrame]:
    df = pd.read_csv(IMDB_REVIEWS)
    X, y = _clean(df["review"]), (df["sentiment"] == "positive").astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    clf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True)),
        ("lr", LogisticRegression(C=4.0, max_iter=2000)),
    ])
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    report = {"tfidf_logreg": {"accuracy": accuracy_score(y_te, pred), "f1": f1_score(y_te, pred),
                               "n_test": len(y_te), "train_seconds": time.time() - t0}}
    return clf, report, pd.DataFrame({"review": X_te, "label": y_te})


def benchmark_vader(test: pd.DataFrame) -> dict:
    from nltk.sentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    pred = test["review"].map(lambda t: sia.polarity_scores(t)["compound"] >= 0).astype(int)
    return {"accuracy": accuracy_score(test["label"], pred), "f1": f1_score(test["label"], pred),
            "n_test": len(test)}


def _distilbert():
    from transformers import pipeline
    import torch
    device = "mps" if torch.backends.mps.is_available() else -1
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english",
                    device=device, truncation=True, max_length=512)


def _pos_prob(results) -> np.ndarray:
    return np.array([r["score"] if r["label"] == "POSITIVE" else 1 - r["score"] for r in results])


def benchmark_distilbert(test: pd.DataFrame, n: int = 1000, seed: int = CFG.seed) -> dict:
    sample = test.sample(n, random_state=seed)
    pipe = _distilbert()
    t0 = time.time()
    p = _pos_prob(pipe(sample["review"].tolist(), batch_size=32))
    pred = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(sample["label"], pred), "f1": f1_score(sample["label"], pred),
            "n_test": n, "seconds": time.time() - t0}


def overview_tone(overviews: list[str]) -> np.ndarray:
    pipe = _distilbert()
    texts = [o if isinstance(o, str) and o.strip() else "" for o in overviews]
    out = np.full(len(texts), 0.5)
    idx = [k for k, t in enumerate(texts) if t]
    out[idx] = _pos_prob(pipe([texts[k] for k in idx], batch_size=64))
    return out


def tag_sentiment(clf: Pipeline, tags: pd.DataFrame, movie_ids: pd.Series, prior_weight: float = 5.0) -> pd.DataFrame:
    """Per-movie audience sentiment from MovieLens user tags, smoothed toward the global mean."""
    t = tags[tags["movieId"].isin(set(movie_ids))].copy()
    t["tag"] = t["tag"].str.lower().str.strip()
    t = t[t["tag"].str.len() > 1]
    # Score each distinct tag once, then average over every time it was applied.
    uniq = pd.Series(t["tag"].unique())
    tag_p = pd.Series(clf.predict_proba(uniq)[:, 1], index=uniq)
    # Words that carry opinion move far from 0.5; descriptive tags ("sci-fi") stay near it.
    t["p"] = t["tag"].map(tag_p)
    t["opinion"] = (t["p"] - 0.5).abs()
    g = t.groupby("movieId")
    n = g.size()
    weighted = g.apply(lambda d: np.average(d["p"], weights=0.05 + d["opinion"]), include_groups=False)
    prior = float(np.average(t["p"], weights=0.05 + t["opinion"]))
    smooth = (n * weighted + prior_weight * prior) / (n + prior_weight)

    def top_tags(d: pd.DataFrame, positive: bool) -> list[str]:
        d = d[(d["p"] > 0.75) if positive else (d["p"] < 0.25)]
        return d["tag"].value_counts().head(4).index.tolist()

    pos = g.apply(lambda d: top_tags(d, True), include_groups=False)
    neg = g.apply(lambda d: top_tags(d, False), include_groups=False)
    common = g["tag"].agg(lambda s: s.value_counts().head(6).index.tolist())
    out = pd.DataFrame({"movieId": movie_ids.to_numpy()})
    out["tag_count"] = out["movieId"].map(n).fillna(0).astype(int)
    out["tag_sentiment"] = out["movieId"].map(smooth).fillna(prior)
    for name, s in [("praise_tags", pos), ("criticism_tags", neg), ("top_tags", common)]:
        out[name] = out["movieId"].map(s).apply(lambda v: v if isinstance(v, list) else [])
    return out
