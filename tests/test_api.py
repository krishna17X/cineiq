"""End-to-end API tests against the real trained artifacts (skipped if not built)."""
import pytest

from cineiq.config import ARTIFACTS

pytestmark = pytest.mark.skipif(not (ARTIFACTS / "ranker_hybrid.json").exists(), reason="train models first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["movies"] > 10_000


def test_recommend_returns_unseen_explained_movies(client):
    from api.main import engine
    user = engine().sample_users[0]
    r = client.get("/recommend", params={"user_id": user, "n": 10})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 10
    seen = set(engine().movies["movieId"].iloc[engine().ctx.R[engine()._u(user)].indices])
    assert not {m["movie_id"] for m in body["recommendations"]} & seen
    assert all(m["reasons"] for m in body["recommendations"])


@pytest.mark.parametrize("method", ["ease", "userknn", "content", "popularity"])
def test_single_model_methods(client, method):
    from api.main import engine
    r = client.get("/recommend", params={"user_id": engine().sample_users[1], "n": 5, "method": method})
    assert r.status_code == 200 and r.json()["count"] == 5


def test_unknown_user_is_404(client):
    assert client.get("/recommend", params={"user_id": 999_999_999}).status_code == 404


def test_cold_start_and_similar(client):
    dark_knight = client.get("/movies/search", params={"q": "The Dark Knight"}).json()[0]["movie_id"]
    r = client.post("/recommend/new-user", json={"liked_movie_ids": [dark_knight], "n": 5})
    assert r.status_code == 200 and r.json()["count"] == 5
    sim = client.get(f"/similar/{dark_knight}", params={"n": 5}).json()
    assert any("Nolan" in " ".join(m["directors"]) for m in sim["similar"])
