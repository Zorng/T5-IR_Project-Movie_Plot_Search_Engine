"""Application RAG integration checks using real retrieval and a fake generator."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from application.backend.main import app
from movie_search.indexing import build_index
from movie_search.rag import GenerationError
from movie_search.search import search
from movie_search.storage import save_index

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    records = [json.loads(line) for line in (ROOT / "data/fixtures/movies.jsonl").read_text().splitlines()]
    index_dir = tmp_path / "index"
    save_index(build_index(records, "fixture"), index_dir)
    monkeypatch.setenv("MOVIE_SEARCH_INDEX_DIR", str(index_dir))
    monkeypatch.delenv("MOVIE_SEARCH_DENSE_INDEX_DIR", raising=False)
    monkeypatch.delenv("MOVIE_RAG_API_URL", raising=False)
    monkeypatch.delenv("MOVIE_RAG_MODEL", raising=False)
    with TestClient(app) as client:
        yield client


class FakeGenerator:
    def __init__(self, empty=False):
        self.empty = empty
        self.messages = []

    def generate(self, messages):
        self.messages.append(messages)
        record = json.loads(messages[1]["content"])["movies"][0]
        claims = [] if self.empty else [{"text": record["overview"], "movie_id": record["movie_id"], "field": "overview"}]
        return json.dumps({"claims": claims})


def test_answer_returns_cited_records_and_uses_pipeline(client):
    generator = FakeGenerator()
    app.state.rag_generator = generator
    response = client.post("/api/answers", json={"question": " space "})
    assert response.status_code == 200
    result = response.json()
    assert result["insufficient_evidence"] is False
    assert result["citation_ids"] == [result["sources"][0]["movie"]["movie_id"]]
    assert result["sources"][0]["movie"]["title"] in result["answer"]
    assert result["sources"][0]["rank"] == 1
    expected = search("space", "bm25", 5, app.state.index, k1=1.2, b=0.5)
    assert [source["score"] for source in result["sources"]] == [row["score"] for row in expected]
    context = json.loads(generator.messages[0][1]["content"])
    assert context["question"] == "space"
    assert [item["movie_id"] for item in context["movies"]] == [source["movie"]["movie_id"] for source in result["sources"]]


def test_empty_evidence_and_generator_abstention(client):
    result = client.post("/api/answers", json={"question": "noexistentsyntheticterm"}).json()
    assert result["insufficient_evidence"] is True
    assert result["citation_ids"] == [] and result["sources"] == []
    app.state.rag_generator = FakeGenerator(empty=True)
    result = client.post("/api/answers", json={"question": "space"}).json()
    assert result["insufficient_evidence"] is True
    assert result["citation_ids"] == [] and result["sources"]


@pytest.mark.parametrize("payload", [
    {"question": "  "}, {"question": "x" * 501}, {"question": "space", "extra": True},
    {"question": "space", "bm25": {"b": 2}}, {"question": "space", "bm25": {"b": 0.75}},
])
def test_invalid_answer_request_rejected(client, payload):
    assert client.post("/api/answers", json=payload).status_code == 422


def test_unavailable_and_failed_generator(client):
    response = client.post("/api/answers", json={"question": "space"})
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]

    class BrokenGenerator:
        def generate(self, messages):
            raise GenerationError("private provider detail")

    app.state.rag_generator = BrokenGenerator()
    response = client.post("/api/answers", json={"question": "space"})
    assert response.status_code == 502
    assert "private" not in response.text
    assert client.post("/api/search", json={"query": "space"}).status_code == 200


def test_missing_index_is_unavailable(monkeypatch):
    monkeypatch.delenv("MOVIE_SEARCH_INDEX_DIR", raising=False)
    with TestClient(app) as client:
        assert client.post("/api/answers", json={"question": "space"}).status_code == 503
