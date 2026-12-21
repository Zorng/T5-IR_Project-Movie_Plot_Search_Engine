"""Dense retrieval checks using small deterministic embeddings, without a model download."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from movie_search.corpus import sha256_file
from movie_search.dense import (
    DIMENSIONS, MANIFEST, RECORDS, VECTORS, build_dense_document, build_dense_index,
    load_dense_index, model_settings, save_dense_index,
)
from movie_search.search import search
from movie_search.storage import IncompatibleIndexError


class ExampleEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, *, progress=False):
        self.calls.append(list(texts))
        matrix = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for row, text in enumerate(texts):
            if text == "angled request":
                matrix[row, :2] = [0.6, 0.8]
            elif text == "semantic request" or "Beyond the Stars" in text or "Ocean Journey" in text:
                matrix[row, 0] = 1
            else:
                matrix[row, 0] = -1
        return matrix


@pytest.fixture
def movies():
    fixture = Path(__file__).resolve().parents[1] / "data/fixtures/movies.jsonl"
    with fixture.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source]
    # Deliberately use a non-lexicographic order.
    return [record for record in records if record["movie_id"] in {"1", "2", "10"}]


def test_document_text_and_cosine_ranking(movies):
    encoder = ExampleEncoder()
    index = build_dense_index(movies, "fixture-corpus", encoder)
    assert index.movie_ids == ("1", "10", "2")
    assert index.vectors.shape == (3, DIMENSIONS)
    assert encoder.calls[0] == [build_dense_document(index.records[movie_id]) for movie_id in index.movie_ids]
    record = index.records["1"]
    assert build_dense_document(record) == record["title"] + "\n" + record["overview"]
    assert "Commander Elara Voss" not in encoder.calls[0][0]
    assert index.rank("semantic request", 3) == [("1", 1.0), ("2", 1.0), ("10", -1.0)]
    assert encoder.calls[-1] == ["semantic request"]
    hits = search("semantic request", "dense", 2, index)
    assert [hit["movie_id"] for hit in hits] == ["1", "2"]
    assert hits[0]["title"] == record["title"]
    assert hits[0]["character_names"] == record["character_names"]
    angled_hits = index.rank("angled request", 3)
    assert [movie_id for movie_id, _ in angled_hits] == ["1", "2", "10"]
    assert [score for _, score in angled_hits] == pytest.approx([0.6, 0.6, -0.6])


def test_empty_inputs_and_invalid_limit(movies):
    encoder = ExampleEncoder()
    index = build_dense_index(movies, "fixture-corpus", encoder)
    for query in ("", "   ", "!!!"):
        assert search(query, "dense", 2, index) == []
    assert len(encoder.calls) == 1
    with pytest.raises(ValueError, match="positive integer"):
        index.rank("semantic request", 0)
    empty = build_dense_index([], "empty")
    assert empty.vectors.shape == (0, DIMENSIONS)
    assert empty.rank("semantic request", 4) == []


def test_duplicate_ids_are_rejected(movies):
    with pytest.raises(ValueError, match="duplicate movie_id"):
        build_dense_index([movies[0], movies[0]], "duplicate", ExampleEncoder())
    with pytest.raises(ValueError, match="nonempty string"):
        build_dense_index([movies[0] | {"movie_id": 1}], "invalid", ExampleEncoder())


def test_standalone_artifact_round_trip(movies, tmp_path):
    index = build_dense_index(movies, "fixture-corpus", ExampleEncoder())
    path = save_dense_index(index, tmp_path / "dense")
    loaded = load_dense_index(path, expected_corpus_id="fixture-corpus", encoder=ExampleEncoder())
    assert loaded.movie_ids == index.movie_ids
    assert loaded.records == index.records
    assert np.array_equal(loaded.vectors, index.vectors)
    assert search("semantic request", "dense", 3, loaded) == search("semantic request", "dense", 3, index)
    manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["settings"] == model_settings()
    assert manifest["vectors_sha256"] == sha256_file(path / VECTORS)
    assert manifest["records_sha256"] == sha256_file(path / RECORDS)
    with pytest.raises(FileExistsError):
        save_dense_index(index, path)


def test_corpus_encoder_and_alignment_incompatibilities(movies, tmp_path):
    index = build_dense_index(movies, "fixture-corpus", ExampleEncoder())
    path = save_dense_index(index, tmp_path / "dense")
    with pytest.raises(IncompatibleIndexError, match="corpus fingerprint"):
        load_dense_index(path, expected_corpus_id="another", encoder=ExampleEncoder())
    with pytest.raises(FileNotFoundError):
        load_dense_index(tmp_path / "missing", encoder=ExampleEncoder())

    manifest_path = path / MANIFEST
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = original | {"settings": original["settings"] | {"model_revision": "different"}}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IncompatibleIndexError, match="settings"):
        load_dense_index(path, encoder=ExampleEncoder())
    manifest = original | {"movie_ids": list(reversed(original["movie_ids"]))}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IncompatibleIndexError, match="not aligned"):
        load_dense_index(path, encoder=ExampleEncoder())


def test_invalid_vector_data_is_rejected(movies, tmp_path):
    index = build_dense_index(movies, "fixture-corpus", ExampleEncoder())
    path = save_dense_index(index, tmp_path / "dense")
    with (path / VECTORS).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(IncompatibleIndexError, match="fingerprint"):
        load_dense_index(path, encoder=ExampleEncoder())

    # Even when a manifest contains the file's new hash, a wrong shape is rejected.
    np.save(path / VECTORS, np.ones((3, 2), dtype=np.float32), allow_pickle=False)
    manifest_path = path / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["vectors_sha256"] = sha256_file(path / VECTORS)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IncompatibleIndexError, match="384 float32"):
        load_dense_index(path, encoder=ExampleEncoder())
