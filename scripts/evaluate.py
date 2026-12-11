"""Step 5: evaluate every model on held-out test users, log to MLflow, write reports/."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from cineiq.config import ARTIFACTS, CFG, REPORTS, ROOT
from cineiq.context import Context
from cineiq.data import load_split
from cineiq.evaluate import load_rankers, paired_test, results_table, run
from cineiq.hybrid import HybridRecommender
from cineiq.pipeline import load_item_table, load_retrievers
import scipy.sparse as sp

ctx = Context(load_split())
hyb = HybridRecommender(load_retrievers(ctx), load_item_table(ctx))
rankers = load_rankers()
content_vecs = sp.load_npz(ARTIFACTS / "content_meta.npz").tocsr()
out = run(ctx, hyb, rankers, content_vecs)
res, pu = out["results"], out["per_user"]

tests = {f"hybrid_vs_{b}": paired_test(pu["hybrid"]["ndcg"], pu[b]["ndcg"])
         for b in ["ease", "rrf", "blend_v1", "hybrid_no_sentiment", "hybrid_collab_only", "popularity"]}
res["_significance_ndcg"] = tests
REPORTS.mkdir(exist_ok=True)
(REPORTS / "results.json").write_text(json.dumps(res, indent=2))
table = results_table(res)
table.to_csv(REPORTS / "results.csv", index=False)
print(table[["label", "ndcg@10", "ndcg_ci95", "recall@10", "precision@10", "hit_rate@10", "coverage", "diversity"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(json.dumps(res["_rating_prediction"], indent=1))
print(json.dumps(tests, indent=1))
print(json.dumps(res["_meta"], indent=1))

# ---- MLflow: one run per model, all in experiment "CineIQ"
import mlflow
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("CineIQ")
rinfo = json.loads((ARTIFACTS / "rankers.json").read_text())
with mlflow.start_run(run_name=f"offline-eval-{time.strftime('%Y%m%d-%H%M')}"):
    mlflow.log_params({k: v for k, v in CFG.as_dict().items()})
    mlflow.log_metrics({"svd_rmse": res["_rating_prediction"]["svd_rmse"],
                        "svd_mae": res["_rating_prediction"]["svd_mae"],
                        "candidate_recall": rinfo["candidate_recall"]})
    for name, r in res.items():
        if name.startswith("_"):
            continue
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.log_param("model", r["label"])
            mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, float)})
    mlflow.log_artifact(str(REPORTS / "results.json"))
    mlflow.log_artifact(str(REPORTS / "results.csv"))
print("logged to MLflow (mlflow ui --backend-store-uri sqlite:///mlflow.db)")
