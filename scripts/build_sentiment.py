"""Step 3: sentiment benchmark on IMDB reviews + per-movie audience signals."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle
import pandas as pd
from cineiq.config import ARTIFACTS, REPORTS
from cineiq.data import load_split, load_tags
from cineiq import sentiment as S

s = load_split()
t0 = time.time()
clf, report, test = S.train_review_classifier()
print("tfidf+logreg", report["tfidf_logreg"], flush=True)
report["vader"] = S.benchmark_vader(test); print("vader", report["vader"], flush=True)
report["distilbert_sst2"] = S.benchmark_distilbert(test); print("distilbert", report["distilbert_sst2"], flush=True)

# Tags written by evaluation users could reveal what they watch next: leave them out.
eval_users = set(s.user_ids[s.holdout["u"].unique()].tolist())
tags = load_tags()
tags = tags[~tags["userId"].isin(eval_users)]
feats = S.tag_sentiment(clf, tags, s.movies["movieId"])
print(f"movies with >=1 tag: {(feats.tag_count > 0).mean():.1%}", flush=True)
feats["overview_tone"] = S.overview_tone(s.movies["overview"].tolist())
feats.insert(0, "item", s.movies["item"].to_numpy())
feats.to_parquet(ARTIFACTS / "sentiment_features.parquet", index=False)
with open(ARTIFACTS / "review_classifier.pkl", "wb") as f:
    pickle.dump(clf, f)
(REPORTS / "sentiment_benchmark.json").write_text(json.dumps(report, indent=2))
best = feats.sort_values("tag_sentiment")
m = s.movies.set_index("item")["title"]
print("most praised:", [m[i] for i in best[best.tag_count >= 50].item.tail(5)])
print("most criticised:", [m[i] for i in best[best.tag_count >= 50].item.head(5)])
print(f"done in {time.time()-t0:.0f}s")
