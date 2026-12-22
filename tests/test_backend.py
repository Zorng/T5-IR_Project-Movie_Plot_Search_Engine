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
    monkeypatch.delenv("MOVIE_SEARCH_DENSE_INDEX_DIR", raising=False)
    with (ROOT / "data/fixtures/movies.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    build = tmp_path / "build"
    save_index(build_index(records, corpus_id="fixture"), build)
    monkeypatch.setenv("MOVIE_SEARCH_INDEX_DIR", str(build))
    with TestClient(app) as client:
        yield client


def test_comparison_uses_both_methods_and_returns_record_fields(client):
    assert client.get("/health").json() == {"status": "ready"}
    response = client.post("/api/search", json={"query": "space", "limit": 3})
    assert response.status_code == 200
    data = response.json()
    assert data["bm25"]["config"] == {"k1": 1.2, "b": 0.5}
    for method in ("tfidf", "bm25"):
        assert 0 < len(data[method]["hits"]) <= 3
        assert data[method]["evaluation"] is None
        assert isinstance(data[method]["elapsed_ms"], (int, float))
        assert data[method]["elapsed_ms"] >= 0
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


@pytest.mark.parametrize("bm25", [{"k1": 1.5}, {"b": 0.75}, {"k1": 0, "b": 0}])
def test_search_rejects_nonfixed_bm25_settings(client, bm25):
    assert client.post("/api/search", json={"query": "space", "bm25": bm25}).status_code == 422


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


def test_dense_result_uses_saved_index_and_leaves_lexical_search_working(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from application.backend import main
    from movie_search.dense import build_dense_index, save_dense_index

    class FakeEncoder:
        def encode(self, texts, *, progress=False):
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            vectors[:, 0] = 1
            return vectors

    with (ROOT / "data/fixtures/movies.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    lexical_dir = tmp_path / "lexical"
    dense_dir = tmp_path / "dense"
    save_index(build_index(records, corpus_id="fixture"), lexical_dir)
    save_dense_index(build_dense_index(records, "fixture", FakeEncoder()), dense_dir)
    monkeypatch.setenv("MOVIE_SEARCH_INDEX_DIR", str(lexical_dir))
    monkeypatch.setenv("MOVIE_SEARCH_DENSE_INDEX_DIR", str(dense_dir))
    monkeypatch.setattr("movie_search.dense.MiniLMEncoder", FakeEncoder)
    with TestClient(app) as test_client:
        result = test_client.post("/api/search", json={"query": "space", "limit": 3}).json()
        assert result["dense"]["available"] is True
        assert result["dense"]["elapsed_ms"] >= 0
        assert len(result["dense"]["hits"]) == 3
        assert all(hit["score"] == pytest.approx(1.0) for hit in result["dense"]["hits"])
        assert result["tfidf"]["hits"] and result["bm25"]["hits"]
        assert test_client.post("/api/search", json={"query": " "}).json()["dense"]["hits"] == []

    monkeypatch.setattr(main, "load_dense", lambda *_: (_ for _ in ()).throw(ValueError("incompatible")))
    with TestClient(app) as test_client:
        result = test_client.post("/api/search", json={"query": "space"}).json()
        assert result["dense"] == {"hits": [], "evaluation": None, "elapsed_ms": None, "available": False}
        assert result["tfidf"]["hits"] and result["bm25"]["hits"]


def test_dense_inference_failure_preserves_lexical_results(client):
    from application.backend.main import app

    app.state.dense_index = object()
    # An invalid index simulates a runtime error from the dense search path.
    result = client.post("/api/search", json={"query": "space"}).json()
    assert result["dense"]["available"] is False
    assert result["dense"]["elapsed_ms"] is None
    assert result["dense"]["hits"] == []
    assert result["tfidf"]["hits"] and result["bm25"]["hits"]


def test_dense_artifact_must_match_lexical_corpus(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    from application.backend.main import load_dense
    from movie_search.dense import build_dense_index, save_dense_index

    class FakeEncoder:
        def encode(self, texts, *, progress=False):
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            vectors[:, 0] = 1
            return vectors

    with (ROOT / "data/fixtures/movies.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    dense_dir = tmp_path / "dense"
    save_dense_index(build_dense_index(records, "different-corpus", FakeEncoder()), dense_dir)
    monkeypatch.setattr("movie_search.dense.MiniLMEncoder", FakeEncoder)
    with pytest.raises(ValueError, match="corpus fingerprint"):
        load_dense(str(dense_dir), build_index(records, corpus_id="fixture"))


def test_retrieval_times_are_separate_per_method(client, monkeypatch):
    from application.backend import main

    ticks = iter([1.0, 1.002, 2.0, 2.007])
    monkeypatch.setattr(main, "perf_counter", lambda: next(ticks))
    result = client.post("/api/search", json={"query": "space"}).json()
    assert result["tfidf"]["elapsed_ms"] == pytest.approx(2.0)
    assert result["bm25"]["elapsed_ms"] == pytest.approx(7.0)
    assert result["dense"]["elapsed_ms"] is None


def test_bm25_evaluation_uses_fixed_parameters(client, monkeypatch):
    from application.backend import main
    calls = []
    def fake_eval(query, rows, index, limit):
        calls.append(query)
        return None
    monkeypatch.setattr(main, 'evaluate_results', fake_eval)
    response = client.post('/api/search', json={'query': 'space'})
    assert response.status_code == 200
    assert response.json()['bm25']['config'] == {'k1': 1.2, 'b': 0.5}
    assert len(calls) == 2


def test_evaluation_queries_list_only_available_methods(client, monkeypatch):
    from application.backend import main

    monkeypatch.setattr(main, 'development_queries', lambda: ['first', 'second', 'unavailable'])
    calls = []

    def fake_search(query, method, limit, index, **kwargs):
        calls.append((query, method, limit, kwargs))
        return [{'movie_id': method}]

    def fake_evaluation(query, rows, index, limit):
        method = rows[0]['movie_id']
        return object() if (query, method) in [('first', 'tfidf'), ('second', 'bm25')] else None

    monkeypatch.setattr(main, 'search', fake_search)
    monkeypatch.setattr(main, 'evaluate_results', fake_evaluation)
    response = client.get('/api/evaluation-queries')
    assert response.status_code == 200
    assert response.json() == {'queries': [
        {'query': 'first', 'tfidf': True, 'bm25': False, 'dense': False},
        {'query': 'second', 'tfidf': False, 'bm25': True, 'dense': False},
    ]}
    assert all(args == {'k1': 1.2, 'b': 0.5} for _, method, _, args in calls if method == 'bm25')
    assert all(limit == 5 for _, _, limit, _ in calls)


def test_evaluation_queries_missing_data_returns_unavailable(client, monkeypatch):
    from application.backend import main
    def missing():
        raise OSError('missing')
    monkeypatch.setattr(main, 'development_queries', missing)
    assert client.get('/api/evaluation-queries').status_code == 503


def test_evaluation_queries_do_not_expose_final_split():
    from application.backend.main import development_queries
    queries = development_queries()
    assert 'space exploration and survival' in queries
    assert 'spy on a secret undercover mission' not in queries


def test_dense_evaluation_requires_frozen_model_and_same_corpus(monkeypatch):
    from types import SimpleNamespace
    from application.backend import main
    from movie_search import dense

    lexical = SimpleNamespace(corpus_id='corpus')
    matching = SimpleNamespace(corpus_id='corpus')
    assert main.dense_evaluation_compatible(matching, lexical)
    assert not main.dense_evaluation_compatible(None, lexical)
    assert not main.dense_evaluation_compatible(SimpleNamespace(corpus_id='other'), lexical)
    monkeypatch.setattr(dense, 'model_settings', lambda: {**main.FROZEN_DENSE_SETTINGS, 'model_revision': 'different'})
    assert not main.dense_evaluation_compatible(matching, lexical)


def test_evaluation_requires_judged_development_top_five():
    import csv
    from types import SimpleNamespace
    from application.backend.main import evaluate_results

    with (ROOT / 'data/judgments/qrels.csv').open(newline='', encoding='utf-8') as source:
        ids = [row['movie_id'] for row in csv.DictReader(source) if row['query_id'] == 'q01'][:5]
    assert len(ids) == 5
    rows = [{'movie_id': movie_id} for movie_id in ids]
    index = SimpleNamespace(corpus_id='539af9deb95e0b1320a6d854302b516e6052fb20b15f629447b0567debd96657')
    query = 'space exploration and survival'
    assert evaluate_results(query, rows, index, 5) is not None
    assert evaluate_results(query, rows[:4] + [{'movie_id': 'unjudged-sentinel'}], index, 5) is None
    assert evaluate_results('unjudged query', rows, index, 5) is None
    assert evaluate_results('spy on a secret undercover mission', rows, index, 5) is None
    assert evaluate_results(query, rows, index, 4) is None
    assert evaluate_results(query, rows, SimpleNamespace(corpus_id='other'), 5) is None


def test_dense_search_evaluation_and_incompatible_model(client, monkeypatch):
    from types import SimpleNamespace
    from application.backend import main
    from application.backend.schemas import Evaluation

    dense_index = SimpleNamespace(corpus_id=app.state.index.corpus_id)
    app.state.dense_index = dense_index
    monkeypatch.setattr(main, 'search', lambda query, method, limit, index, **kwargs: [{'movie_id': '1', 'score': 0.5}])
    expected = Evaluation(ndcgAt5=0.5, precisionAt5=0.4, recallAt5=0.2, f1At5=0.2666667)
    monkeypatch.setattr(main, 'evaluate_results', lambda query, rows, index, limit: expected if index is dense_index else None)
    monkeypatch.setattr(main, 'dense_evaluation_compatible', lambda dense, lexical: True)
    data = client.post('/api/search', json={'query': 'space'}).json()
    assert data['dense']['available'] is True
    assert data['dense']['evaluation'] == expected.model_dump()
    monkeypatch.setattr(main, 'dense_evaluation_compatible', lambda dense, lexical: False)
    data = client.post('/api/search', json={'query': 'space'}).json()
    assert data['dense']['available'] is True
    assert data['dense']['evaluation'] is None


def test_evaluation_query_list_includes_dense_when_judged(client, monkeypatch):
    from types import SimpleNamespace
    from application.backend import main

    dense_index = SimpleNamespace(corpus_id=app.state.index.corpus_id)
    app.state.dense_index = dense_index
    monkeypatch.setattr(main, 'development_queries', lambda: ['judged dense'])
    monkeypatch.setattr(main, 'search', lambda query, method, limit, index, **kwargs: [{'movie_id': '1', 'score': 0.5}])
    monkeypatch.setattr(main, 'dense_evaluation_compatible', lambda dense, lexical: True)
    monkeypatch.setattr(main, 'evaluate_results', lambda query, rows, index, limit: object() if index is dense_index else None)
    assert client.get('/api/evaluation-queries').json() == {
        'queries': [{'query': 'judged dense', 'tfidf': False, 'bm25': False, 'dense': True}]
    }
