PY ?= python3

.PHONY: all data svd retrievers sentiment ranker evaluate figures notebook latency posters test api app mlflow

all: data svd retrievers sentiment ranker evaluate figures notebook

data:        ; $(PY) scripts/build_data.py
svd:         ; $(PY) scripts/train_svd.py
retrievers:  ; $(PY) scripts/fit_retrievers.py
sentiment:   ; $(PY) scripts/build_sentiment.py
ranker:      ; $(PY) scripts/train_ranker.py
evaluate:    ; $(PY) scripts/evaluate.py
figures:     ; $(PY) scripts/make_figures.py
notebook:    ; $(PY) scripts/build_notebook.py
latency:     ; $(PY) scripts/benchmark_latency.py
posters:     ; $(PY) scripts/extract_posters.py
test:        ; $(PY) -m pytest -q
api:         ; $(PY) -m uvicorn api.main:app --port 8000
app:         ; $(PY) -m streamlit run app/dashboard.py
mlflow:      ; $(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
