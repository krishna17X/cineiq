"""Step 1: raw files -> data/processed (clean catalog, temporal split)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cineiq.data import build_movies, load_ratings, make_split, save_split

t0 = time.time()
movies, emb = build_movies()
print(f"movies with metadata + embedding: {len(movies):,}")
ratings = load_ratings()
print(f"ratings: {len(ratings):,}")
split = make_split(ratings, movies, emb)
save_split(split)
h = split.holdout
print(f"catalog items: {split.n_items:,} | users: {split.n_users:,}")
print(f"train ratings: {len(split.train):,} | held-out: {len(h):,} "
      f"(val users {h[h.split=='val'].u.nunique():,}, test users {h[h.split=='test'].u.nunique():,})")
print(f"done in {time.time()-t0:.1f}s")
