"""Single-request latency of the serving engine (p50 / p95 over 200 random users)."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from cineiq.config import REPORTS
from cineiq.engine import CineIQEngine

E = CineIQEngine()
rng = np.random.default_rng(0)
users = rng.choice(E.user_ids, 200, replace=False)
E.recommend(int(users[0]))  # warm-up
out = {}
for label, kw in [("hybrid + explanations", {}), ("hybrid, no explanations", {"explain": False}),
                  ("hybrid + MMR diversity", {"diversity": 0.3}), ("EASE only", {"method": "ease"})]:
    t = []
    for u in users:
        t0 = time.perf_counter(); E.recommend(int(u), n=10, **kw); t.append((time.perf_counter() - t0) * 1000)
    out[label] = {"p50_ms": round(float(np.percentile(t, 50)), 1), "p95_ms": round(float(np.percentile(t, 95)), 1)}
    print(f"{label:28s} p50 {out[label]['p50_ms']:6.1f} ms   p95 {out[label]['p95_ms']:6.1f} ms")
out["engine_load_seconds"] = round(E.load_seconds, 1)
(REPORTS / "latency.json").write_text(json.dumps(out, indent=2))
