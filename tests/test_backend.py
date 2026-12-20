"""API checks using a real small saved index, without network access."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from application.backend.main import app
from movie_search.indexing import build_index
from movie_search.storage import save_index

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    with (ROOT / "data/fixtures/movies.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    build = tmp_path / "build"
    save_index(build_index(records, corpus_id="fixture"), build)
    monkeypatch.setenv("MOVIE_SEARCH_INDEX_DIR", str(build))
    with TestClient(app) as client:
        yield client


def test_comparison_uses_both_methods_and_returns_record_fields(client):
    assert client.get("/health").json() == {"status": "ready"}
    response = client.post("/api/search", json={"query": "space", "limit": 3,
                           "bm25": {"k1": 1.5, "b": 0.4}})
    assert response.status_code == 200
    data = response.json()
    assert data["bm25"]["config"] == {"k1": 1.5, "b": 0.4}
    for method in ("tfidf", "bm25"):
        assert 0 < len(data[method]["hits"]) <= 3
        assert data[method]["evaluation"] is None
        hits = data[method]["hits"]
        assert all(isinstance(hit["score"], (int, float)) for hit in hits)
        assert all("keywords" in hit["movie"] and "character_names" in hit["movie"] for hit in hits)
        assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)


def test_empty_and_unmatched_queries_return_empty_results(client):
    for query in ("  ", "noexistentsyntheticterm"):
        data = client.post("/api/search", json={"query": query}).json()
        assert data["tfidf"]["hits"] == data["bm25"]["hits"] == []


@pytest.mark.parametrize("payload", [
    {"query": "space", "limit": 0}, {"query": "space", "limit": 101},
    {"query": "space", "limit": True}, {"query": "space", "bm25": {"b": 2}},
    {"query": "space", "bm25": {"k1": -1}}, {"query": "space", "method": "bm25"},
])
def test_invalid_requests_rejected(client, payload):
    assert client.post("/api/search", json=payload).status_code == 422


def test_missing_index_is_unavailable(monkeypatch):
    monkeypatch.delenv("MOVIE_SEARCH_INDEX_DIR", raising=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/api/search", json={"query": "space"}).status_code == 503


def test_incompatible_index_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("MOVIE_SEARCH_INDEX_DIR", str(tmp_path))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/api/search", json={"query": "space"}).status_code == 503


def test_bm25_parameters_affect_scores_but_not_tfidf(client):
    base = {"query": "space", "limit": 10}
    a = client.post("/api/search", json={**base, "bm25": {"k1": 0, "b": 0}}).json()
    b = client.post("/api/search", json={**base, "bm25": {"k1": 2, "b": 1}}).json()
    assert a["tfidf"]["hits"] == b["tfidf"]["hits"]
    first = {h["movie"]["movie_id"]: h["score"] for h in a["bm25"]["hits"]}
    second = {h["movie"]["movie_id"]: h["score"] for h in b["bm25"]["hits"]}
    assert first.keys() == second.keys()
    assert any(first[k] != second[k] for k in first)


def test_poster_without_token_and_unknown_movie(client, monkeypatch):
    monkeypatch.delenv("TMDB_READ_ACCESS_TOKEN", raising=False)
    assert client.get("/api/movies/1/poster").json() == {"poster_url": None}
    assert client.get("/api/movies/999999999/poster").status_code == 404


def test_poster_lookup_cached_and_failures_retry(client, monkeypatch):
    from io import BytesIO
    from urllib.error import URLError
    from application.backend import posters

    posters._lookup.cache_clear()
    monkeypatch.setenv("TMDB_READ_ACCESS_TOKEN", "test-token")
    calls = []

    def fake_open(request, timeout):
        calls.append(request)
        assert timeout == 4
        assert request.get_header("Authorization") == "Bearer test-token"
        return BytesIO(b'{"poster_path": "/example.jpg"}')

    monkeypatch.setattr(posters, "urlopen", fake_open)
    assert client.get("/api/movies/1/poster").json() == {"poster_url": "https://image.tmdb.org/t/p/w342/example.jpg"}
    assert client.get("/api/movies/1/poster").status_code == 200
    assert len(calls) == 1
    posters._lookup.cache_clear()

    def unavailable(*args, **kwargs):
        calls.append(None)
        raise URLError("offline")

    monkeypatch.setattr(posters, "urlopen", unavailable)
    assert client.get("/api/movies/1/poster").json() == {"poster_url": None}
    assert client.get("/api/movies/1/poster").json() == {"poster_url": None}
    assert len(calls) == 3


def test_poster_rejects_untrusted_path(client, monkeypatch):
    from io import BytesIO
    from application.backend import posters

    posters._lookup.cache_clear()
    monkeypatch.setenv("TMDB_READ_ACCESS_TOKEN", "test-token")
    monkeypatch.setattr(posters, "urlopen", lambda *args, **kwargs: BytesIO(b'{"poster_path": "//other.example/a.jpg"}'))
    assert client.get("/api/movies/1/poster").json() == {"poster_url": None}
    posters._lookup.cache_clear()
