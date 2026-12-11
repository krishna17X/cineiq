"""Turn ranker attributions into honest, human-readable reasons.

For every recommended movie we have:
* TreeSHAP contributions of each ranker feature (how much it pushed this movie up/down);
* the liked movie in the user's history that is most similar to it (item-kNN "anchor");
* the raw feature values (shared director, audience tags, trend rank...).

Features are grouped into reasons; a reason is shown only if its group pushed the movie
*up* AND its factual condition holds (e.g. we only say "directed by X, 3 of whose films you
liked" when that count really is >= 1). The top 3 groups by contribution are kept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REASON_GROUPS = {
    "similar_viewers": ["ease_z", "ease_rank", "userknn_z", "userknn_rank", "itemknn_z", "itemknn_rank",
                        "svd_pred", "svd_z", "n_retrievers"],
    "genre": ["genre_affinity", "content_z", "content_rank"],
    "director": ["director_liked", "director_mean"],
    "actor": ["actor_liked"],
    "acclaim": ["bayes_rating", "like_rate", "tmdb_vote", "tmdb_log_votes"],
    "audience_sentiment": ["tag_sentiment", "log_tag_count", "overview_tone"],
    "trending": ["trend_pop", "trending_rank", "item_age_weeks"],
    "popularity": ["log_pop", "log_n_ratings", "pop_gap"],
    "era": ["year_gap", "year"],
}
GROUP_LABELS = {
    "similar_viewers": "Similar viewers", "genre": "Genre match", "director": "Director",
    "actor": "Cast", "acclaim": "Acclaim", "audience_sentiment": "Audience sentiment",
    "trending": "Trending", "popularity": "Popularity", "era": "Era",
}


def group_contributions(contrib: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({g: contrib[[c for c in cols if c in contrib.columns]].sum(axis=1)
                         for g, cols in REASON_GROUPS.items()})


def reason_text(group: str, f: pd.Series, movie: pd.Series, user: dict, sent: pd.Series) -> str | None:
    if group == "similar_viewers" and (f["userknn_rank"] <= 100 or f["ease_rank"] <= 100):
        return "Viewers with taste like yours loved it"
    if group == "genre" and f["genre_affinity"] > 0.3:
        shared = [g for g in user["top_genres"] if g in movie["genres"]][:2]
        if shared:
            return "Fits your taste for " + " & ".join(shared)
    if group == "director" and f["director_liked"] >= 1:
        d = max(movie["directors"], key=lambda x: user["director_likes"].get(x, 0), default=None)
        n = user["director_likes"].get(d, 0)
        if d and n:
            return f"Directed by {d}: you liked {n} of their films"
    if group == "actor" and f["actor_liked"] >= 1:
        a = max(movie["actors"][:5], key=lambda x: user["actor_likes"].get(x, 0), default=None)
        n = user["actor_likes"].get(a, 0)
        if a and n:
            return f"Stars {a}, who is in {n} films you liked"
    if group == "acclaim" and f["bayes_rating"] >= 3.8:
        return f"Acclaimed: {f['bayes_rating']:.1f}/5 across {int(np.expm1(f['log_n_ratings'])):,} ratings"
    if group == "audience_sentiment" and f["tag_sentiment"] >= 0.6 and len(sent.get("praise_tags", [])):
        tags = ", ".join(f"“{t}”" for t in list(sent["praise_tags"])[:2])
        return f"Audiences call it {tags}"
    if group == "trending" and f["trending_rank"] <= 50:
        return "Trending with viewers lately"
    if group == "popularity" and f["log_pop"] >= 8:
        return "A crowd favourite"
    return None


def explain_one(contrib_row: pd.Series, feat_row: pd.Series, movie: pd.Series, sent: pd.Series, user: dict,
                anchor_title: str | None, max_reasons: int = 2) -> dict:
    groups = group_contributions(contrib_row.to_frame().T).iloc[0].sort_values(ascending=False)
    reasons = []
    if anchor_title:
        reasons.append(f"Because you liked {anchor_title}")
    for g, v in groups.items():
        if v <= 0 or len(reasons) >= max_reasons + (1 if anchor_title else 0):
            break
        txt = reason_text(g, feat_row, movie, user, sent)
        if txt:
            reasons.append(txt)
    return {"reasons": reasons,
            "contributions": {GROUP_LABELS[g]: round(float(v), 4) for g, v in groups.items()}}
