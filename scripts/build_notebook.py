"""Build and execute notebooks/CineIQ_walkthrough.ipynb from the trained artifacts."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import nbformat as nbf
from nbclient import NotebookClient

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# CineIQ: walkthrough

An explainable hybrid movie recommender on **MovieLens 25M + TMDB**. This notebook loads the trained system and walks through
the data, the evaluation protocol, the results and a few live recommendations with their explanations.

Training happens in `scripts/` (see the README); this notebook only reads the artifacts, so it runs in about 20 seconds."""),
code("""import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown
pd.set_option("display.max_colwidth", 80); pd.set_option("display.width", 160)

from cineiq.engine import CineIQEngine
E = CineIQEngine()
results = json.loads((ROOT / "reports/results.json").read_text())
print(f"Loaded in {E.load_seconds:.1f}s: {len(E.movies):,} films, {len(E.user_ids):,} users, {E.ctx.R.nnz/1e6:.1f}M ratings")"""),
md("""## 1. The data

* **MovieLens 25M**: 25,000,095 ratings (0.5 to 5 stars) by 162,541 users, 1995 to 2019, with timestamps; 1.1M free-text user tags.
* **TMDB metadata** (via Kaggle): genres, director, writers, cast, plot keywords, overview, release date.
* **IMDB 50K reviews**: labelled positive/negative, used to train the sentiment model.

The catalog is the 15,130 films with at least 30 training ratings and full metadata; they carry 98% of all ratings.
Interactions are extremely long-tailed:"""),
code("""display(Image(str(ROOT / "reports/figures/eda_long_tail.png"), width=900))"""),
md("""## 2. Evaluation protocol: predict what each user watches next

* 6,000 **validation** and 6,000 disjoint **test** users are sampled. Each one's **last 10 ratings (by time) are hidden**.
* A hidden rating of **4 stars or more** is a "relevant" film; models must rank those into the top 10 of the whole catalog.
* Validation users' hidden ratings train the learned ranker; test users are only used for the final scores below.
* Time-aware features (trending, movie age) are computed strictly from data *before* each user's last visible rating."""),
code("""h = E.ctx.split.holdout
print(h.groupby("split").agg(users=("u", "nunique"), hidden_ratings=("u", "size"),
                             relevant=("rating", lambda r: int((r >= 4).sum()))))"""),
md("""## 3. The models

**Stage 1: seven retrievers**, each proposing its own top list (the union is about 270 films per user):

| Retriever | Idea |
|---|---|
| Popularity | most-liked films overall |
| Trending | most-rated films in the 13 weeks before the user's last activity |
| SVD (Surprise) | biased matrix factorisation, $\\hat r_{ui} = \\mu + b_u + b_i + p_u^\\top q_i$ |
| Content | TF-IDF over whole-name tokens (`dir:christopher_nolan`, `act:tom_hanks`, genres, keywords, decade) |
| Item-kNN | shrunk cosine between item columns, recency-weighted liked history |
| User-kNN | 100 most similar users by cosine, votes weighted by similarity |
| **EASE** | closed-form linear autoencoder: $B = -P/\\mathrm{diag}(P)$, $P = (X^\\top X + \\lambda I)^{-1}$, $\\mathrm{diag}(B)=0$ |

**Stage 2: a LambdaMART ranker** (XGBoost `rank:ndcg`) scores every candidate from 36 features: each retriever's
z-score and rank, how many retrievers agree, reception (Bayesian mean rating, TMDB vote), audience tag sentiment,
trend and movie age, and user-film affinities (genre profile, liked films by the same director or actors, era).

**Stage 3: optional MMR** re-ranking for variety. **Stage 4: TreeSHAP** attributions become the explanations."""),
md("## 4. Results on 5,822 test users"),
code("""rows = []
for k, v in results.items():
    if k.startswith("_"): continue
    rows.append({"model": v["label"], "NDCG@10": v["ndcg"], "±95%": v["ndcg_ci95"], "Recall@10": v["recall"],
                 "Precision@10": v["precision"], "HitRate@10": v["hit_rate"], "coverage": v["coverage"],
                 "diversity": v["diversity"]})
table = pd.DataFrame(rows).sort_values("NDCG@10", ascending=False).reset_index(drop=True)
table.style.format({c: "{:.4f}" for c in table.columns if c != "model"}).hide(axis="index")"""),
code("""display(Image(str(ROOT / "reports/figures/model_comparison.png"), width=850))
rp = results["_rating_prediction"]
print(f"SVD rating prediction on {rp['n_ratings']:,} hidden ratings: RMSE {rp['svd_rmse']:.3f}, MAE {rp['svd_mae']:.3f} "
      f"(global-mean baseline RMSE {rp['baseline_rmse_global_mean']:.3f})")"""),
md("""Is the improvement real? Paired bootstrap over test users (full ranker minus comparison):"""),
code("""pd.DataFrame({k.replace("hybrid_vs_", "vs "): {"delta NDCG@10": v["mean_diff"], "CI low": v["ci95"][0], "CI high": v["ci95"][1]}
              for k, v in results["_significance_ndcg"].items()}).T.round(4)"""),
code("""display(Image(str(ROOT / "reports/figures/ablations.png"), width=950))
display(Image(str(ROOT / "reports/figures/feature_importance.png"), width=650))"""),
md("""Takeaways: rating-prediction SVD is a poor top-N ranker on its own; EASE is the strongest single model; a learned
ranker over all retrievers beats untrained rank fusion by a wide margin; sentiment features add a small but
significant gain; MMR buys variety for almost nothing.

## 5. One viewer, end to end"""),
code("""uid = E.sample_users[0]
p = E.profile(uid)
print(f"Viewer #{uid}: {p['n_ratings']} ratings from {p['first_rating']} to {p['last_rating']}, mean {p['mean_rating']}★")
print("Top genres:", ", ".join(f"{g['genre']} ({g['share']:.0%})" for g in p["genres"][:5]))
print("Directors they return to:", ", ".join(d["name"] for d in p["directors"][:5]))
print("Recently loved:", "; ".join(c["title"] for c in p["recent_likes"][:6]))"""),
code("""rec = E.recommend(uid, n=10)
print(f"served in {rec['latency_ms']} ms")
pd.DataFrame([{"film": f"{c['title']} ({c['year']})", "why": " · ".join(c["reasons"])} for c in rec["recommendations"]])"""),
md("""**Inspecting one decision.** TreeSHAP contribution of each reason group to the top film's ranking score
(positive = pushed it up):"""),
code("""top = rec["recommendations"][0]
print(top["title"])
pd.Series(top["contributions"]).sort_values(ascending=False).round(3).to_frame("SHAP contribution")"""),
md("""**Same viewer, each single model.** The retrievers disagree a lot, which is exactly why combining them helps:"""),
code("""pd.DataFrame({m: [c["title"] for c in E.recommend(uid, n=6, method=m, explain=False)["recommendations"]]
              for m in ["hybrid", "ease", "userknn", "itemknn", "content", "svd", "popularity"]})"""),
md("""## 6. Cold start: a visitor with no history

Every retriever can score from a list of liked films directly (EASE and Item-kNN multiply it by an item-item matrix,
User-kNN compares it to all users, SVD solves a small ridge regression for a new user vector), so no retraining is needed."""),
code("""seeds = [E.search(q)[0] for q in ["Spirited Away", "Amélie", "The Grand Budapest Hotel"]]
print("Seeds:", [s["title"] for s in seeds])
nu = E.recommend_new_user([s["movie_id"] for s in seeds], n=8)
pd.DataFrame([{"film": c["title"], "why": " · ".join(c["reasons"])} for c in nu["recommendations"]])"""),
md("## 7. Similar films (co-watched + made-alike)"),
code("""sim = E.similar(E.search("Arrival")[0]["movie_id"], n=8)
pd.DataFrame([{"film": c["title"], "co-watch": c["co_watch"], "content": c["content_similarity"], "why": " · ".join(c["reasons"])}
              for c in sim["similar"]])"""),
md("""## 8. Sentiment from what audiences wrote

A TF-IDF + logistic regression classifier trained on IMDB reviews (91.7% held-out accuracy, beating zero-shot
DistilBERT at 90.1% and VADER at 69.9%) scores the MovieLens tags of each film:"""),
code("""display(Image(str(ROOT / "reports/figures/sentiment_benchmark.png"), width=560))
s = E.sent.join(E.movies.set_index("item")[["title"]])
s = s[s["tag_count"] >= 100].sort_values("tag_sentiment")
show = lambda d: d[["title", "tag_sentiment", "tag_count", "praise_tags", "criticism_tags"]]
display(Markdown("**Most praised by audience tags**")); display(show(s.tail(6)[::-1]))
display(Markdown("**Most criticised**")); display(show(s.head(6)))"""),
md("""## 9. What I would do next

* An online A/B test: offline NDCG is only a proxy for watch-through.
* A two-tower neural retriever to raise candidate recall above 63%, and a sequence model (SASRec), since order matters.
* Richer reception signals from full review text per film; per-user calibrated diversity instead of one global λ."""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = ROOT / "notebooks" / "CineIQ_walkthrough.ipynb"
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, out)
print("wrote", out)
