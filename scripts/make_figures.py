"""Step 6: static figures for the README (reports/figures/*.png)."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from cineiq.config import ARTIFACTS, FIGURES, REPORTS
from cineiq.data import load_split

PAPER, INK, MUTED, RULE, TUNGSTEN, DIM = "#f6f1e7", "#2a231c", "#7a6c5a", "#ddd3c2", "#d48a1f", "#b9ab95"
plt.rcParams.update({"figure.facecolor": PAPER, "axes.facecolor": PAPER, "axes.edgecolor": RULE,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
                     "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.family": "sans-serif"})
FIGURES.mkdir(parents=True, exist_ok=True)
res = json.loads((REPORTS / "results.json").read_text())
rank = json.loads((ARTIFACTS / "rankers.json").read_text())
sent = json.loads((REPORTS / "sentiment_benchmark.json").read_text())


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=MUTED)


# 1. main comparison
main = ["popularity", "trending", "svd", "content", "itemknn", "userknn", "ease", "blend_v1", "rrf", "hybrid"]
df = pd.DataFrame([{**res[k], "key": k} for k in main]).sort_values("ndcg")
fig, ax = plt.subplots(figsize=(9, 5.2))
cols = [TUNGSTEN if k == "hybrid" else ("#8c7b63" if k in ("blend_v1", "rrf") else DIM) for k in df["key"]]
ax.barh(df["label"], df["ndcg"], xerr=df["ndcg_ci95"], color=cols, error_kw=dict(ecolor=MUTED, lw=1, capsize=2))
for y, (v, k) in enumerate(zip(df["ndcg"], df["key"])):
    ax.text(v + 0.004, y, f"{v:.3f}", va="center", fontsize=9, color=INK if k == "hybrid" else MUTED)
ax.set_xlabel("NDCG@10 (higher is better)")
ax.grid(axis="y", visible=False)
title(ax, "Every model, same 5,822 held-out users",
      "Next 10 ratings hidden per user; 95% CI. Amber = CineIQ v2, brown = untrained fusions")
fig.tight_layout(); fig.savefig(FIGURES / "model_comparison.png", dpi=180); plt.close(fig)

# 2. ablations + diversity trade-off
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
abl = ["hybrid_collab_only", "hybrid_no_sentiment", "hybrid_no_content", "hybrid"]
d = pd.DataFrame([{**res[k], "key": k} for k in abl])
a1.barh([res[k]["label"].replace("Hybrid ranker: ", "").replace("Hybrid ranker (full) - CineIQ v2", "full ranker") for k in abl],
        d["ndcg"], xerr=d["ndcg_ci95"], color=[DIM, DIM, DIM, TUNGSTEN], error_kw=dict(ecolor=MUTED, lw=1))
a1.set_xlim(0.12, 0.15); a1.set_xlabel("NDCG@10 (axis starts at 0.12)"); a1.grid(axis="y", visible=False)
sg = res["_significance_ndcg"]["hybrid_vs_hybrid_no_sentiment"]
title(a1, "What each signal group adds",
      f"Paired bootstrap, sentiment features: {sg['mean_diff']:+.4f} (95% CI {sg['ci95'][0]:+.4f} to {sg['ci95'][1]:+.4f})")
lams = [0.0, 0.1, 0.2, 0.3, 0.5]
keys = ["hybrid"] + [f"hybrid_mmr_{l}" for l in lams[1:]]
a2.plot([res[k]["diversity"] for k in keys], [res[k]["ndcg"] for k in keys], "-o", color=TUNGSTEN)
for l, k in zip(lams, keys):
    a2.annotate(f"λ={l}", (res[k]["diversity"], res[k]["ndcg"]), textcoords="offset points", xytext=(5, 5),
                fontsize=9, color=MUTED)
a2.set_xlabel("intra-list genre diversity"); a2.set_ylabel("NDCG@10")
a2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
title(a2, "MMR: variety costs little accuracy")
fig.tight_layout(); fig.savefig(FIGURES / "ablations.png", dpi=180); plt.close(fig)

# 3. feature importance
imp = pd.Series(rank["variants"]["hybrid"]["gain_importance"]).head(15)[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(imp.index, imp.values, color=[TUNGSTEN if v == imp.max() else DIM for v in imp.values])
ax.grid(axis="y", visible=False); ax.set_xlabel("share of total split gain")
title(ax, "What the LambdaMART ranker leans on")
fig.tight_layout(); fig.savefig(FIGURES / "feature_importance.png", dpi=180); plt.close(fig)

# 4. sentiment benchmark
names = {"tfidf_logreg": "TF-IDF + LogReg\n(ours, 21 s to train)", "distilbert_sst2": "DistilBERT SST-2\n(zero-shot)",
         "vader": "VADER\n(lexicon)"}
fig, ax = plt.subplots(figsize=(6.5, 3.8))
order = ["tfidf_logreg", "distilbert_sst2", "vader"]
ax.bar([names[k] for k in order], [sent[k]["accuracy"] for k in order],
       color=[TUNGSTEN, DIM, DIM], width=0.6)
for x, k in enumerate(order):
    ax.text(x, sent[k]["accuracy"] + 0.01, f"{sent[k]['accuracy']:.1%}", ha="center", fontsize=10)
ax.set_ylim(0.5, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="x", visible=False)
title(ax, "Sentiment accuracy on held-out IMDB reviews")
fig.tight_layout(); fig.savefig(FIGURES / "sentiment_benchmark.png", dpi=180); plt.close(fig)

# 5. EDA: long tail
s = load_split()
counts = s.train["i"].value_counts().to_numpy()
per_user = s.train["u"].value_counts().to_numpy()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.plot(np.arange(1, len(counts) + 1), counts, color=TUNGSTEN)
a1.set_yscale("log"); a1.set_xlabel("movie rank by popularity"); a1.set_ylabel("ratings")
top = counts[: len(counts) // 10].sum() / counts.sum()
title(a1, f"Long tail: top 10% of movies get {top:.0%} of ratings")
a2.hist(np.log10(per_user), bins=60, color=DIM)
a2.set_xlabel("ratings per user (log10)"); a2.set_ylabel("users")
title(a2, f"Median user: {int(np.median(per_user))} ratings, max {per_user.max():,}")
fig.tight_layout(); fig.savefig(FIGURES / "eda_long_tail.png", dpi=180); plt.close(fig)
print("figures written to", FIGURES)
