# CineIQ: an explainable hybrid movie recommender

CineIQ recommends movies to the 162,540 users of **MovieLens 25M** and tells each of them *why*: "Because you liked *Before Sunset*", "Directed by Tom McCarthy: you liked 3 of their films", "Audiences call it “masterpiece”". Every reason is generated from the ranking model's own SHAP attributions, so the explanation is the model's actual reasoning, not a template bolted on afterwards.

![Your programme: each recommendation is a ticket stub with the reasons it was chosen](docs/img/dash_programme.jpg)

**Headline result** (5,822 held-out users, each user's next 10 ratings hidden):

| | NDCG@10 | Hit rate@10 | Precision@10 |
|---|---:|---:|---:|
| Popularity baseline | 0.052 | 24.4% | 3.5% |
| Original CineIQ v1 formula (0.25 content + 0.25 collab + 0.5 SVD, re-implemented in `cineiq/evaluate.py`) | 0.047 | 18.6% | 2.5% |
| Best single model (EASE) | 0.096 | 41.7% | 6.6% |
| **CineIQ v2 two-stage hybrid** | **0.142** | **53.3%** | **9.2%** |

That is **3.0× the original design** and **+47% over the strongest single model**, significant under a paired bootstrap (Δ = +0.045, 95% CI +0.041 to +0.049). Serving takes **46 ms p50 / 64 ms p95** per user including explanations, on a laptop CPU.

---

## Contents
1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Evaluation protocol](#evaluation-protocol)
4. [Results](#results)
5. [What I learned (design decisions)](#what-i-learned-design-decisions)
6. [Explainability](#explainability)
7. [Sentiment-aware re-ranking](#sentiment-aware-re-ranking)
8. [Serving: API and dashboard](#serving-api-and-dashboard)
9. [Reproduce](#reproduce)
10. [Project layout](#project-layout)
11. [Limitations and next steps](#limitations-and-next-steps)

## What it does

| Requirement | How CineIQ meets it |
|---|---|
| Hybrid engine: collaborative + content (TF-IDF + cosine) + SVD | 7 retrievers (EASE, User-kNN, Item-kNN, TF-IDF content, Surprise SVD, trending, popularity) feed a **learned LambdaMART ranker** instead of hand-set weights |
| Sentiment-aware re-ranker | Sentiment classifier trained on **IMDB 50K reviews** (91.7% accuracy), applied to the **1.1M MovieLens user tags** to score audience reception per film; a ranker feature group worth a significant +0.005 NDCG |
| User taste dashboard | Streamlit + Plotly: genre radar vs the average viewer, decades, director/actor affinities, taste drift over years, rating distribution |
| Explainability layer | TreeSHAP contributions of the ranker, grouped into reasons and checked against the facts before display, plus the liked film most responsible ("because you liked…") |
| FastAPI `/recommend` and `/similar` | Plus cold start (`POST /recommend/new-user`), search, movie and profile endpoints; typed Pydantic schemas; Swagger docs |
| MLflow tracking | Every evaluated model is a nested run with params and metrics (`mlflow.db`) |
| Avoid recommendation loops / opaque promotion | Optional MMR diversity re-ranking (slider), catalog coverage and novelty reported for every model |

## Architecture

```mermaid
flowchart LR
    subgraph Data
      ML[MovieLens 25M<br/>25M ratings + timestamps]
      TM[TMDB metadata<br/>genres, director, cast, keywords]
      TG[MovieLens user tags<br/>1.1M free-text tags]
      IM[IMDB 50K reviews]
    end
    subgraph S1[Stage 1: candidate generation, ~270 films per user]
      EASE[EASE<br/>closed-form autoencoder]
      UK[User-kNN]
      IK[Item-kNN]
      CB[Content TF-IDF]
      SVD[Surprise SVD]
      TR[Trending<br/>13 weeks before 'now']
      POP[Popularity]
    end
    ML --> EASE & UK & IK & SVD & TR & POP
    TM --> CB
    IM --> SC[Sentiment classifier<br/>TF-IDF + LogReg] --> TS[Per-film audience<br/>tag sentiment]
    TG --> TS
    S1 --> F[36 features per user-film pair:<br/>retriever scores and ranks, reception,<br/>sentiment, genre/director/cast affinity,<br/>trend, era, user context]
    TS --> F
    F --> R[Stage 2: LambdaMART<br/>XGBoost rank:ndcg]
    R --> M[Stage 3: MMR diversity<br/>optional]
    M --> X[Stage 4: TreeSHAP → reasons<br/>+ 'because you liked' anchor]
    X --> API[FastAPI] & UI[Streamlit dashboard]
```

This is the retrieval-then-ranking pattern used in production recommenders: cheap, diverse retrievers maximise *recall* (63% of the films a user really liked next are in the candidate pool), and a learned ranker spends its capacity on *precision* within that pool.

## Evaluation protocol

The question the system has to answer is "**what will this user watch and love next?**", so the evaluation mirrors it:

* **Temporal hold-out.** For 6,000 validation users and 6,000 *disjoint* test users, each user's **last 10 ratings by timestamp** are hidden. Models only see the earlier ones, so no model can peek at the future of the user it is scored on. All other users stay fully in training, so every model is fitted exactly once.
* **Relevant = a hidden rating ≥ 4 stars.** A model must rank those films into its top 10 out of the whole 15,130-film catalog, excluding what the user has already rated.
* **Validation users train the ranker; test users only score.** The LambdaMART labels come from the validation users' hidden ratings, and early stopping uses a further 15% of them. Test users are touched once, at the end.
* **Time-aware features never look ahead.** "Trending" counts only ratings from the 13 weeks *before* each user's last activity; "movie age" is measured at that moment too. (`tests/test_split.py` checks the split for leaks.)
* **Metrics.** NDCG@10 (primary), Recall@10, Precision@10, Hit rate@10 and MRR, with 95% confidence intervals; plus catalog coverage, novelty, long-tail share and intra-list genre diversity. Model differences are tested with a **paired bootstrap** over users.
* **Catalog.** The 15,130 films with ≥ 30 training ratings *and* full TMDB metadata; they carry 98% of all ratings.

![Long tail of the data](reports/figures/eda_long_tail.png)

## Results

![NDCG@10 for every model](reports/figures/model_comparison.png)

| Model | NDCG@10 | Recall@10 | Precision@10 | Hit rate@10 | MRR | Coverage | Diversity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Popularity (baseline) | 0.0520 ± 0.0030 | 0.0574 | 0.0353 | 0.244 | 0.104 | 0.011 | 0.691 |
| Trending (last 13 weeks) | 0.0680 ± 0.0035 | 0.0794 | 0.0476 | 0.297 | 0.122 | 0.043 | 0.695 |
| SVD matrix factorisation | 0.0195 ± 0.0018 | 0.0231 | 0.0133 | 0.110 | 0.039 | 0.156 | 0.718 |
| Content-based (TF-IDF metadata) | 0.0099 ± 0.0013 | 0.0103 | 0.0064 | 0.052 | 0.022 | 0.186 | 0.599 |
| Item-kNN collaborative | 0.0764 ± 0.0035 | 0.0871 | 0.0517 | 0.335 | 0.143 | 0.100 | 0.665 |
| User-kNN collaborative | 0.0901 ± 0.0040 | 0.1022 | 0.0606 | 0.362 | 0.162 | 0.077 | 0.666 |
| EASE linear autoencoder | 0.0964 ± 0.0038 | 0.1130 | 0.0664 | 0.417 | 0.175 | 0.145 | 0.669 |
| Weighted blend (v1 formula) | 0.0470 ± 0.0030 | 0.0420 | 0.0252 | 0.186 | 0.112 | 0.152 | 0.718 |
| Rank fusion (RRF, untrained) | 0.1101 ± 0.0043 | 0.1236 | 0.0718 | 0.434 | 0.200 | 0.116 | 0.669 |
| Hybrid ranker: collaborative only | 0.1346 ± 0.0046 | 0.1522 | 0.0877 | 0.515 | 0.239 | 0.193 | 0.660 |
| Hybrid ranker: no sentiment features | 0.1367 ± 0.0046 | 0.1534 | 0.0886 | 0.520 | 0.246 | 0.194 | 0.640 |
| Hybrid ranker: no content features | 0.1404 ± 0.0047 | 0.1588 | 0.0913 | 0.529 | 0.246 | 0.203 | 0.658 |
| **Hybrid ranker (full): CineIQ v2** | **0.1416 ± 0.0047** | **0.1592** | **0.0917** | **0.533** | **0.251** | 0.194 | 0.627 |
| Hybrid + MMR diversity (λ = 0.3) | 0.1407 ± 0.0047 | 0.1575 | 0.0907 | 0.531 | 0.251 | 0.194 | 0.636 |

**Rating prediction** (SVD on all 59,652 hidden test ratings): RMSE **0.865**, MAE 0.656, against 1.071 for predicting the global mean. This is a temporal split, so it is harder than the usual random-split figure (the old notebook's 0.777 used a random split).

![Ablations and the diversity trade-off](reports/figures/ablations.png)

Paired bootstrap on NDCG@10 (full hybrid minus the comparison, 95% CI):

| vs | Δ NDCG@10 | 95% CI |
|---|---:|---|
| EASE (best single model) | +0.0452 | +0.0414 … +0.0492 |
| RRF (untrained fusion of the same retrievers) | +0.0315 | +0.0277 … +0.0351 |
| v1 weighted blend | +0.0946 | +0.0900 … +0.0991 |
| same ranker without sentiment features | +0.0049 | +0.0029 … +0.0070 |
| same ranker with collaborative features only | +0.0071 | +0.0049 … +0.0092 |

## What I learned (design decisions)

1. **Rating prediction ≠ ranking.** SVD has the best RMSE story but is near the bottom for top-10 (NDCG 0.019, below popularity). It optimises squared error on films people *chose* to rate, so it happily predicts 4.2★ for obscure documentaries nobody picks. This is why the original version's precision was so low; the fix was to stop letting SVD dominate and learn how much to trust it.
2. **A one-line closed-form model is the strongest single retriever.** EASE (Steck, 2019) is just `B = −P / diag(P)` with `P = (XᵀX + λI)⁻¹`: one 15K×15K inverse in about 60 s, no SGD, and it beats every kNN and factorisation baseline. I swept λ from 100 to 20,000 on validation users; 5,000 sits on the plateau.
3. **Recency matters.** Weighting a user's history by `0.5^(rank / 40)` (most recent first) lifted EASE's validation NDCG from 0.0860 to 0.0936 (+9%). In the ranker, "what was trending in the 13 weeks before your last activity" and "how new the film was then" are among the top features.
4. **Learned fusion beats hand-set weights.** The same seven retrievers combined by reciprocal-rank fusion reach 0.110; a LambdaMART ranker on top of them reaches 0.142. The single most useful feature is how many retrievers agree on a film.
5. **Sentiment helps once it measures the right thing.** DistilBERT on *plot overviews* measures how dark a story is, not how good the film is. Scoring what *users* wrote (MovieLens tags such as "masterpiece", "boring", "overrated") gives a real reception signal that significantly improves ranking. Among the most-criticised films by tag sentiment: *Battlefield Earth*, *Speed 2: Cruise Control* and *Plan 9 from Outer Space*.
6. **Not every provided feature is useful.** The 512-d "multimodal content embedding" in the enriched dataset ranked *Battlefield Earth* and *Critters 4* as the nearest neighbours of *The Dark Knight*, so it was dropped. Structured TF-IDF tokens (`dir:christopher_nolan`, `act:tom_hanks` kept whole) put the Nolan films first.
7. **Content features barely move accuracy but earn their place** in cold start (a new visitor has no collaborative signal), in "similar films", and in explanations ("Directed by…", "Stars…").
8. **Diversity is nearly free at small doses.** MMR at λ = 0.3 raises genre diversity at a cost of 0.0009 NDCG.

![Feature importance](reports/figures/feature_importance.png)

## Explainability

For each recommended film CineIQ computes the ranker's **TreeSHAP** contribution of every feature (XGBoost `pred_contribs`) and groups the features into nine reasons: similar viewers, genre match, director, cast, acclaim, audience sentiment, trending, popularity and era. A reason is shown only if

* its group pushed this film **up**, and
* its factual claim holds for this user: "Directed by Tom McCarthy: you liked 3 of their films" appears only when that count really is ≥ 1.

The top groups become the bullet points; the liked film with the highest item-kNN similarity becomes the "Because you liked…" anchor. The dashboard's film strip and "Inspect one decision" panel show the raw contributions.

![SHAP explanation panel](docs/img/dash_explain.jpg)

## Sentiment-aware re-ranking

![Sentiment benchmark](reports/figures/sentiment_benchmark.png)

| Model (IMDB 50K, 10,000 held-out reviews) | Accuracy | F1 |
|---|---:|---:|
| **TF-IDF (1–2 grams) + logistic regression** (trained here, 21 s) | **91.7%** | 0.917 |
| DistilBERT fine-tuned on SST-2 (zero-shot on IMDB, 1,000-review sample) | 90.1% | 0.900 |
| VADER lexicon | 69.9% | 0.742 |

The trained classifier scores every distinct MovieLens tag. A film's audience sentiment is the opinion-weighted mean over all tags applied to it, Bayesian-smoothed toward the global mean, so a film with 3 tags isn't judged as confidently as one with 3,000. Tags written by the evaluation users are excluded to avoid leakage. These scores, plus tag volume and overview tone, form the sentiment feature group of the ranker.

## Serving: API and dashboard

```bash
uvicorn api.main:app --port 8000        # REST API, docs at http://localhost:8000/docs
streamlit run app/dashboard.py          # dashboard at http://localhost:8501
```

| Endpoint | Purpose |
|---|---|
| `GET /recommend?user_id=741&n=10&method=hybrid&diversity=0.3` | Personalised list with reasons and SHAP contributions; `method` can be any single retriever for comparison |
| `POST /recommend/new-user` `{"liked_movie_ids": [58559, 79132]}` | Cold start: every model folds the picks in on the fly, no retraining |
| `GET /similar/{movie_id}` | Co-watched (item-kNN) blended with made-alike (TF-IDF), with shared director, cast and genres |
| `GET /movies/search?q=…`, `GET /movies/{id}` | Catalog lookup |
| `GET /users/{id}/profile` | Taste profile data behind the dashboard |
| `GET /health` | Liveness and catalog size |

Latency, single request, 200 random users (`scripts/benchmark_latency.py`):

| Path | p50 | p95 |
|---|---:|---:|
| Hybrid + explanations | 46 ms | 64 ms |
| Hybrid without explanations | 19 ms | 35 ms |
| EASE only | 1.8 ms | 3.2 ms |

| Taste profile | Cold start | Model report |
|---|---|---|
| ![](docs/img/dash_taste.jpg) | ![](docs/img/dash_coldstart.jpg) | ![](docs/img/dash_report.jpg) |

The dashboard's look (a repertory-cinema programme sheet with ticket-stub cards) is documented in [docs/DESIGN.md](docs/DESIGN.md). Most 2017 TMDB poster paths no longer resolve, so every card has a typeset title card underneath, and a poster covers it whenever one loads.

## Reproduce

Data (not included, licences below) goes in `data/raw/`:

```
data/raw/ml-25m/                 # https://grouplens.org/datasets/movielens/25m/
data/raw/tmdb/                   # Kaggle "The Movies Dataset": movies_metadata.csv, keywords.csv, credits.csv
data/raw/tmdb_enriched.parquet   # Kaggle "enriched movie dataset with multimodal embeddings"
data/raw/imdb_reviews.csv        # Kaggle "IMDB Dataset of 50K Movie Reviews"
```

```bash
pip install -r requirements.txt
make all        # about 20 minutes on an M-series laptop; or run the steps one by one:
python scripts/build_data.py          # clean catalog + temporal split           ~35 s
python scripts/train_svd.py           # Surprise SVD                             ~3 min
python scripts/fit_retrievers.py      # Gram matrix -> EASE + Item-kNN, TF-IDF    ~6 min
python scripts/build_sentiment.py     # IMDB classifier, tag + overview sentiment ~6 min
python scripts/train_ranker.py        # features for validation users, rankers   ~2 min
python scripts/evaluate.py            # test users, MLflow, reports/results.json  ~2 min
python scripts/make_figures.py
pytest -q                             # 22 tests: metrics, models, split leakage, API
```

All hyper-parameters live in [`cineiq/config.py`](cineiq/config.py); everything is seeded. The narrated walkthrough is [`notebooks/CineIQ_walkthrough.ipynb`](notebooks/CineIQ_walkthrough.ipynb). Browse the MLflow runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Project layout

```
cineiq/                 the library
  config.py             paths + every hyper-parameter
  data.py               raw -> catalog, temporal split, sparse matrices
  context.py            interaction matrices + user histories (train / eval / serve)
  models/               retrievers: collab.py (EASE, kNNs, trending, popularity), content.py, svd.py
  features.py           36 ranker features per (user, candidate)
  hybrid.py             two-stage recommender, LambdaMART, MMR
  sentiment.py          IMDB classifier, tag sentiment, overview tone
  explain.py            SHAP groups -> checked, human-readable reasons
  metrics.py            NDCG/recall/precision/MRR + coverage/novelty/diversity
  evaluate.py           test-user evaluation, baselines, paired bootstrap
  engine.py             serving facade shared by API and dashboard
api/main.py             FastAPI service
app/dashboard.py        Streamlit dashboard
scripts/                the pipeline, step by step
tests/                  pytest suite
reports/                results.json / results.csv, figures, logs
notebooks/              walkthrough notebook
```

## Limitations and next steps

* **Offline only.** NDCG on hidden ratings is a proxy. The real test is an online A/B test on watch-through, and offline gains often shrink online.
* **Item statistics use all training ratings**, including other users' ratings made after a test user's cut-off (standard for leave-last-out, but slightly optimistic). The trending features avoid this; extending that to every item feature would be stricter.
* **Serving reuses the evaluated models**, which were trained without the 120K hidden ratings (0.5% of data). Production would retrain nightly on everything.
* **Sentiment comes from tags, not full reviews.** Per-film review text (for example TMDB reviews) would be a richer reception signal.
* Next: a two-tower neural retriever for better candidate recall (currently 63%); sequence-aware models (SASRec) since order clearly matters here; calibrated diversity per user rather than one global λ.

## Data and licences

MovieLens 25M: F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets*, ACM TiiS 2015 (research use, not redistributed here). IMDB reviews: Maas et al., *Learning Word Vectors for Sentiment Analysis*, ACL 2011. Movie metadata from TMDB via Kaggle; poster images are served by TMDB. CineIQ is not endorsed or certified by TMDB.
