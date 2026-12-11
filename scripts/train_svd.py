"""Fit the Surprise SVD on the training split (slow: ~15-25 min) and save its factors."""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cineiq.config import ARTIFACTS
from cineiq.data import load_split
from cineiq.models.svd import SVDRetriever

ARTIFACTS.mkdir(exist_ok=True)
s = load_split()
print(f"fitting SVD on {len(s.train):,} ratings...", flush=True)
m = SVDRetriever().fit(s.train, s.n_users, s.n_items)
m.save(ARTIFACTS / "svd.npz")
(ARTIFACTS / "svd_fit.json").write_text(json.dumps({"fit_seconds": m.fit_seconds}))
print(f"saved artifacts/svd.npz  (fit {m.fit_seconds/60:.1f} min)")
