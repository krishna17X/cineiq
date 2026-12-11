"""Optional: write the posters embedded in the enriched TMDB parquet to app/static/posters/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd, pyarrow.parquet as pq
from cineiq.config import PROCESSED, ROOT, TMDB_ENRICHED

out = ROOT / "app" / "static" / "posters"
out.mkdir(parents=True, exist_ok=True)
mv = pd.read_parquet(PROCESSED / "movies.parquet", columns=["movieId", "tmdbId"])
t = pq.read_table(TMDB_ENRICHED, columns=["tmdb_id", "Poster_available", "poster_byte"]).to_pandas()
t = t[t["Poster_available"] & t["poster_byte"].notna()].drop_duplicates("tmdb_id")
m = mv.merge(t, left_on="tmdbId", right_on="tmdb_id")
for mid, b in zip(m["movieId"], m["poster_byte"]):
    (out / f"{mid}.jpg").write_bytes(b)
print(f"wrote {len(m)} posters to {out}")
