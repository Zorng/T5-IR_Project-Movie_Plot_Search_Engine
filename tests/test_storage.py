import json
from pathlib import Path

import pytest

from movie_search import storage
from movie_search.boolean import boolean_search
from movie_search.corpus import sha256_file
from movie_search.indexing import build_index
from movie_search.storage import IncompatibleIndexError, load_index, save_index

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"
CORPUS_ID = sha256_file(FIXTURE)


# ----------------------------------------------------------------------------
# Test data
# ----------------------------------------------------------------------------


@pytest.fixture
def index():
    with FIXTURE.open(encoding="utf-8") as lines:
        return build_index([json.loads(line) for line in lines], corpus_id=CORPUS_ID)


@pytest.fixture
def build(index, tmp_path):
    return save_index(index, tmp_path / "build-1")


def edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


# ----------------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------------


def test_round_trip_preserves_index_and_search_results(index, build):
    loaded = load_index(build, expected_corpus_id=CORPUS_ID)
    assert loaded == index
    for query in ["space AND rescue", "Sam AND Kim", "NOT space", "cat OR catalog", "Elara AND Voss"]:
        assert boolean_search(query, loaded) == boolean_search(query, index)


def test_manifest_records_what_the_build_came_from(build):
    manifest = json.loads((build / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["corpus_id"] == CORPUS_ID
    assert manifest["preprocess_config"]["version"] == 2
    assert manifest["num_documents"] == 15
    assert sorted(path.name for path in build.iterdir()) == [
        "document_stats.json",
        "inverted_index.json",
        "manifest.json",
        "records.json",
    ]


def test_existing_build_folder_is_not_overwritten(index, build):
    with pytest.raises(FileExistsError):
        save_index(index, build)


def test_failed_save_leaves_no_partial_build(index, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(storage.json, "dump", fail)
    with pytest.raises(OSError):
        save_index(index, tmp_path / "build-2")
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------
# Rejected builds
# ----------------------------------------------------------------------------


def test_build_from_another_corpus_is_rejected(build):
    with pytest.raises(IncompatibleIndexError, match="corpus"):
        load_index(build, expected_corpus_id="another-corpus")


def test_build_with_other_preprocessing_is_rejected(build):
    edit_json(build / "manifest.json", lambda manifest: manifest["preprocess_config"].update(version=1))
    with pytest.raises(IncompatibleIndexError, match="preprocessing"):
        load_index(build)


def test_build_in_another_format_is_rejected(build):
    edit_json(build / "manifest.json", lambda manifest: manifest.update(format_version=0))
    with pytest.raises(IncompatibleIndexError, match="format"):
        load_index(build)


def test_build_with_inconsistent_files_is_rejected(build):
    edit_json(build / "records.json", lambda records: records.pop("3"))
    with pytest.raises(IncompatibleIndexError):
        load_index(build)


def test_missing_build_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "missing")
