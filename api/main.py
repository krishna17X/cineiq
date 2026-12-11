"""CineIQ REST API.

Run:   uvicorn api.main:app --port 8000
Docs:  http://localhost:8000/docs  (interactive Swagger UI)
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cineiq.engine import METHODS, CineIQEngine, UnknownMovie, UnknownUser  # noqa: E402

Method = Literal["hybrid", "ease", "userknn", "itemknn", "content", "svd", "trending", "popularity"]
ENGINE: dict[str, CineIQEngine] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ENGINE["e"] = CineIQEngine()
    yield
    ENGINE.clear()


app = FastAPI(
    title="CineIQ API",
    version="2.0",
    description="Explainable hybrid movie recommendations (MovieLens 25M + TMDB). "
                "Two-stage: 7 retrievers -> LambdaMART ranker -> optional MMR diversity -> SHAP reasons.",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def engine() -> CineIQEngine:
    return ENGINE["e"]


# ------------------------------------------------------------------ schemas
class Movie(BaseModel):
    movie_id: int
    title: str
    year: int | None = None
    genres: list[str] = []
    directors: list[str] = []
    actors: list[str] = []
    overview: str = ""
    poster_url: str | None = None
    tmdb_vote: float | None = None
    movielens_rating: float
    n_ratings: int
    audience_sentiment: float
    praise_tags: list[str] = []
    top_tags: list[str] = []


class Recommendation(Movie):
    score: float
    reasons: list[str] = []
    contributions: dict[str, float] | None = None
    because_you_liked: int | None = None


class RecommendResponse(BaseModel):
    user_id: int | None
    method: str
    diversity: float
    count: int
    latency_ms: float
    recommendations: list[Recommendation]


class NewUserRequest(BaseModel):
    liked_movie_ids: list[int] = Field(..., min_length=1, max_length=200,
                                       examples=[[58559, 79132, 109487]])
    n: int = Field(10, ge=1, le=50)
    method: Method = "hybrid"
    diversity: float = Field(0.0, ge=0.0, le=0.9)


class SimilarMovie(Movie):
    score: float
    co_watch: float
    content_similarity: float
    reasons: list[str] = []


class SimilarResponse(BaseModel):
    movie: Movie
    count: int
    similar: list[SimilarMovie]


# ------------------------------------------------------------------ routes
@app.get("/", include_in_schema=False)
def root():
    return {"service": "CineIQ", "docs": "/docs", "methods": METHODS}


@app.get("/health")
def health():
    e = engine()
    return {"status": "ok", "movies": len(e.movies), "users": len(e.user_ids),
            "ratings": int(e.ctx.R.nnz), "load_seconds": round(e.load_seconds, 1)}


@app.get("/recommend", response_model=RecommendResponse)
def recommend(user_id: int = Query(..., description="MovieLens userId", examples=[21663]),
              n: int = Query(10, ge=1, le=50),
              method: Method = "hybrid",
              diversity: float = Query(0.0, ge=0.0, le=0.9, description="MMR trade-off: 0 = pure relevance"),
              explain: bool = True):
    try:
        return engine().recommend(user_id, n, method, diversity, explain)
    except UnknownUser:
        raise HTTPException(404, f"user {user_id} not found")


@app.post("/recommend/new-user", response_model=RecommendResponse)
def recommend_new_user(req: NewUserRequest):
    """Cold start: recommendations from a handful of movies a new visitor says they like."""
    try:
        return engine().recommend_new_user(req.liked_movie_ids, req.n, req.method, req.diversity)
    except UnknownMovie as e:
        raise HTTPException(404, f"movie {e.args[0]} not in catalog")


@app.get("/similar/{movie_id}", response_model=SimilarResponse)
def similar(movie_id: int, n: int = Query(10, ge=1, le=50)):
    try:
        return engine().similar(movie_id, n)
    except UnknownMovie:
        raise HTTPException(404, f"movie {movie_id} not in catalog")


@app.get("/movies/search", response_model=list[Movie])
def search(q: str = Query(..., min_length=1), limit: int = Query(10, ge=1, le=50)):
    return engine().search(q, limit)


@app.get("/movies/{movie_id}", response_model=Movie)
def movie(movie_id: int):
    try:
        return engine().movie(movie_id)
    except UnknownMovie:
        raise HTTPException(404, f"movie {movie_id} not in catalog")


@app.get("/users/sample", response_model=list[int])
def sample_users():
    return engine().sample_users


@app.get("/users/{user_id}/profile")
def profile(user_id: int):
    try:
        return engine().profile(user_id)
    except UnknownUser:
        raise HTTPException(404, f"user {user_id} not found")
