"""Step 4: build (user, candidate) features for validation users and train the rankers.

Labels = which candidates the user actually rated >= 4 among their 10 hidden next ratings.
Ablation rankers (same data, fewer feature groups) show what each signal contributes.
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from cineiq.config import ARTIFACTS, CFG
from cineiq.context import Context
from cineiq.data import load_split
from cineiq.features import (ALL_FEATURES, COLLAB_FEATURES, CONTENT_FEATURES, CONTEXT_FEATURES,
                             POPULARITY_FEATURES, RECEPTION_FEATURES, SENTIMENT_FEATURES)
from cineiq.hybrid import HybridRecommender
from cineiq.pipeline import load_item_table, load_retrievers

ctx = Context(load_split())
hyb = HybridRecommender(load_retrievers(ctx), load_item_table(ctx))
users, rel = ctx.eval_users("val")
t0 = time.time()
Xs, ys, qs = [], [], []
cand_recall = []
for s in range(0, len(users), 500):
    u, r = users[s:s + 500], rel[s:s + 500]
    bt = hyb.batch(ctx.history(u))
    y = np.array([it in r[b] for b, it in bt.pairs], dtype=np.int8)
    for b in range(len(u)):
        got = set(bt.pairs[bt.pairs[:, 0] == b, 1].tolist())
        cand_recall.append(len(got & r[b]) / len(r[b]))
    Xs.append(bt.X); ys.append(y); qs.append(u[bt.pairs[:, 0]])
    print(f"  val users {s + len(u):>5}/{len(users)}  rows {sum(map(len, ys)):,}  ({time.time()-t0:.0f}s)", flush=True)
X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys); q = np.concatenate(qs)
print(f"candidate recall (share of hidden likes inside the candidate pool): {np.mean(cand_recall):.3f}")
print(f"rows {len(X):,}, positives {y.sum():,}, avg candidates/user {len(X)/len(users):.0f}")

# drop users without any positive candidate (no ranking signal), split users 85/15 for early stopping
has_pos = pd.Series(y).groupby(q).transform("max").to_numpy() > 0
X, y, q = X[has_pos].reset_index(drop=True), y[has_pos], q[has_pos]
uq = np.unique(q); rng = np.random.default_rng(CFG.seed)
es_users = set(rng.choice(uq, size=int(0.15 * len(uq)), replace=False).tolist())
es = np.isin(q, list(es_users))

variants = {
    "hybrid": ALL_FEATURES,
    "hybrid_no_sentiment": [f for f in ALL_FEATURES if f not in SENTIMENT_FEATURES],
    "hybrid_no_content": [f for f in ALL_FEATURES if f not in CONTENT_FEATURES],
    "hybrid_collab_only": COLLAB_FEATURES + POPULARITY_FEATURES + CONTEXT_FEATURES,
}
info = {"candidate_recall": float(np.mean(cand_recall)), "train_rows": int((~es).sum()),
        "n_val_users": int(len(users)), "variants": {}}
for name, feats in variants.items():
    t = time.time()
    hyb.fit_ranker(X[~es], y[~es], q[~es], X[es], y[es], q[es], features=feats)
    hyb.save(str(ARTIFACTS / f"ranker_{name}.json"))
    imp = pd.Series(hyb.ranker.get_booster().get_score(importance_type="gain")).reindex(feats).fillna(0)
    info["variants"][name] = {"features": feats, "best_iteration": int(hyb.ranker.best_iteration),
                              "val_ndcg@10": float(hyb.ranker.best_score), "seconds": time.time() - t,
                              "gain_importance": (imp / imp.sum()).sort_values(ascending=False).round(4).to_dict()}
    print(f"  {name:22s} trees={hyb.ranker.best_iteration:4d} val-ndcg@10={hyb.ranker.best_score:.4f} ({time.time()-t:.0f}s)", flush=True)
(ARTIFACTS / "rankers.json").write_text(json.dumps(info, indent=2))
print("top features (hybrid):", list(info["variants"]["hybrid"]["gain_importance"].items())[:10])
