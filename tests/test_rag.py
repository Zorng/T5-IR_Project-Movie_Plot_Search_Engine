"""RAG correctness checks using real BM25 retrieval and a fake generator."""

import json
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from movie_search import rag
from movie_search.indexing import build_index
from movie_search.search import search


@pytest.fixture
def index():
    fixture = Path(__file__).resolve().parents[1] / "data/fixtures/movies.jsonl"
    records = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines()]
    return build_index(records, "fixture")


class StubGenerator:
    def __init__(self, claims=None):
        self.calls = []
        self.claims = claims

    def generate(self, messages):
        self.calls.append(messages)
        context = json.loads(messages[1]["content"])
        first = context["movies"][0]
        claims = self.claims if self.claims is not None else [
            {"text": first["overview"], "movie_id": first["movie_id"], "field": "overview"},
        ]
        return json.dumps({"claims": claims})


def test_retrieval_and_context_handoff(index):
    generator = StubGenerator()
    result = rag.answer_question("space", index, generator, k1=1.5, b=0.4)
    expected = search("space", "bm25", rag.TOP_K, index, k1=1.5, b=0.4)
    expected_ids = [hit["movie_id"] for hit in expected]
    assert [source.movie["movie_id"] for source in result.sources] == expected_ids
    assert [source.score for source in result.sources] == [hit["score"] for hit in expected]
    assert [source.rank for source in result.sources] == list(range(1, len(expected) + 1))
    assert generator.calls[0][0] == {"role": "system", "content": rag.SYSTEM_PROMPT}
    context = json.loads(generator.calls[0][1]["content"])
    assert context == {"question": "space", "movies": [index.records[mid] for mid in expected_ids]}
    assert not result.insufficient_evidence
    assert result.citation_ids == [expected_ids[0]]
    movie = index.records[expected_ids[0]]
    assert result.answer == f'{movie["title"]} — {movie["overview"]} [{expected_ids[0]}]'


@pytest.mark.parametrize("question", ["", "  ", "!!!", "noexistentsyntheticterm"])
def test_no_evidence_skips_generator(index, question):
    generator = StubGenerator()
    result = rag.answer_question(question, index, generator)
    assert result == rag.RagResult(rag.INSUFFICIENT_ANSWER, True, [], [])
    assert generator.calls == []
    assert rag.answer_question(question, index, None) == result


def test_generator_can_abstain_with_retrieved_evidence(index):
    result = rag.answer_question("space", index, StubGenerator([]))
    assert result.insufficient_evidence
    assert result.citation_ids == []
    assert result.sources


@pytest.mark.parametrize("claim", [
    {"text": "An invented movie", "movie_id": "999999999999", "field": "overview"},
    {"text": "Uncited statement", "field": "overview"},
    {"text": "", "movie_id": "1", "field": "overview"},
    {"text": "Wrong citation type", "movie_id": 1, "field": "overview"},
    {"text": "Fake citation [999999999]", "movie_id": "1", "field": "overview"},
    {"text": "Invented field", "movie_id": "1", "field": "awards"},
])
def test_invalid_claim_rejected(index, claim):
    with pytest.raises(rag.GenerationError, match="invalid claims or citations"):
        rag.answer_question("space", index, StubGenerator([claim]))


def test_unverified_plot_excerpt_uses_readable_source(index):
    movie_id = search("space", "bm25", 1, index)[0]["movie_id"]
    result = rag.answer_question("space", index, StubGenerator([
        {"text": "Invented plot detail", "movie_id": movie_id, "field": "overview"},
    ]))
    assert not result.insufficient_evidence and result.citation_ids == [movie_id]
    assert "Invented plot detail" not in result.answer
    assert index.records[movie_id]["overview"] in result.answer


def test_verified_metadata_and_duplicate_claims(index):
    movie_id = search("space", "bm25", 1, index)[0]["movie_id"]
    movie = index.records[movie_id]
    claim = {"text": movie["genres"][0], "movie_id": movie_id, "field": "genres"}
    result = rag.answer_question("space", index, StubGenerator([claim, claim]))
    assert result.answer == f'{movie["title"]} — Genres: {claim["text"]} [{movie_id}]'
    assert result.citation_ids == [movie_id]


def test_direct_metadata_lookup_requires_named_record_and_available_field(index):
    generator = StubGenerator([{"text": "9999", "movie_id": "1", "field": "budget"}])
    result = rag.answer_question("Beyond the Stars budget", index, generator)
    assert result.answer == "Beyond the Stars — Budget: 1000000 [1]"
    context = json.loads(generator.calls[0][1]["content"])
    assert [movie["movie_id"] for movie in context["movies"]] == ["1"]
    for question in ("Beyond the Stars awards", "Ocean Journey budget", "What is the budget of noexistentsyntheticterm?"):
        result = rag.answer_question(question, index, generator)
        assert result.insufficient_evidence and result.citation_ids == []
    assert len(generator.calls) == 1


def test_unavailable_generator(index):
    with pytest.raises(rag.GenerationUnavailable):
        rag.answer_question("space", index, None)


def test_generation_configuration(monkeypatch):
    monkeypatch.delenv("MOVIE_RAG_API_URL", raising=False)
    monkeypatch.delenv("MOVIE_RAG_MODEL", raising=False)
    assert rag.ChatGenerator.from_environment() is None
    monkeypatch.setenv("MOVIE_RAG_MODEL", "test-model")
    with pytest.raises(rag.GenerationUnavailable):
        rag.ChatGenerator.from_environment()
    monkeypatch.setenv("MOVIE_RAG_API_URL", "http://127.0.0.1:8080/v1/chat/completions")
    monkeypatch.setenv("MOVIE_RAG_API_KEY", "test-key")
    generator = rag.ChatGenerator.from_environment()
    assert generator.model == "test-model"
    assert "test-key" not in repr(generator)


def test_chat_request_and_settings(monkeypatch):
    def fake_open(request, timeout):
        assert request.full_url == "http://localhost:8080/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert request.get_header("User-agent") == "MovieSearch/1.0"
        assert timeout == rag.TIMEOUT_SECONDS
        payload = json.loads(request.data)
        assert payload["model"] == "test-model"
        assert payload["messages"] == [{"role": "user", "content": "test"}]
        assert payload["temperature"] == rag.TEMPERATURE
        assert payload["max_tokens"] == rag.MAX_OUTPUT_TOKENS
        assert payload["response_format"]["json_schema"]["schema"] == rag.CLAIM_SCHEMA
        return BytesIO(b'{"choices":[{"finish_reason":"stop","message":{"content":"{\\"claims\\":[]}"}}]}')

    monkeypatch.setattr(rag, "urlopen", fake_open)
    generator = rag.ChatGenerator("http://localhost:8080/v1/chat/completions", "test-model", "test-key")
    assert generator.generate([{"role": "user", "content": "test"}]) == '{"claims":[]}'


@pytest.mark.parametrize("reply", [b'not json', b'{"choices":[]}',
    b'{"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}'])
def test_bad_provider_response(monkeypatch, reply):
    monkeypatch.setattr(rag, "urlopen", lambda *args, **kwargs: BytesIO(reply))
    with pytest.raises(rag.GenerationError):
        rag.ChatGenerator("http://localhost:8080/v1/chat/completions", "test-model").generate([])


def test_provider_network_failure(monkeypatch):
    def unavailable(*args, **kwargs):
        raise URLError("offline")

    monkeypatch.setattr(rag, "urlopen", unavailable)
    with pytest.raises(rag.GenerationError, match="generation failed"):
        rag.ChatGenerator("http://localhost:8080/v1/chat/completions", "test-model").generate([])


def test_provider_http_failure_logs_status_without_secrets(monkeypatch, caplog):
    def rejected(*args, **kwargs):
        raise HTTPError("https://provider.example/secret-token", 401, "bad secret-token", {}, None)

    monkeypatch.setattr(rag, "urlopen", rejected)
    with pytest.raises(rag.GenerationError):
        rag.ChatGenerator("https://provider.example/secret-token", "model", "secret-token").generate([])
    assert "HTTP 401" in caplog.text
    assert "secret-token" not in caplog.text


def test_provider_truncated_output_logs_finish_reason(monkeypatch, caplog):
    monkeypatch.setattr(rag, "urlopen", lambda *args, **kwargs: BytesIO(
        b'{"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}'))
    with pytest.raises(rag.GenerationError):
        rag.ChatGenerator("http://localhost:8080/v1/chat/completions", "model").generate([])
    assert "finish_reason=length" in caplog.text
    assert "partial" not in caplog.text
