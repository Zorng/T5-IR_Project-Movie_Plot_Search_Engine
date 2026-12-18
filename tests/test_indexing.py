import copy
import json
from pathlib import Path

import pytest

from movie_search.indexing import build_index
from movie_search.preprocessing import DEFAULT_CONFIG

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"


# ----------------------------------------------------------------------------
# Test data
# ----------------------------------------------------------------------------


def movie(movie_id, text):
    return {
        "movie_id": movie_id,
        "title": text,
        "overview": "",
        "genres": [],
        "keywords": [],
        "production_companies": [],
        "producers": [],
        "top_cast": [],
        "budget": None,
        "release_date": None,
        "runtime_minutes": None,
    }


@pytest.fixture
def small_index():
    return build_index(
        [
            movie("3", "space pilot rescue space space"),
            movie("1", "space crew home space"),
            movie("2", "ocean home"),
        ],
        corpus_id="small",
    )


@pytest.fixture
def fixture_records():
    with FIXTURE.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


# ----------------------------------------------------------------------------
# Hand-checked example
# ----------------------------------------------------------------------------


def test_postings_match_the_hand_built_table(small_index):
    assert small_index.postings == {
        "crew": {"1": 1},
        "home": {"1": 1, "2": 1},
        "ocean": {"2": 1},
        "pilot": {"3": 1},
        "rescue": {"3": 1},
        "space": {"1": 2, "3": 3},
    }


def test_document_lengths_count_every_token(small_index):
    assert small_index.document_lengths == {"1": 4, "2": 2, "3": 5}


def test_document_frequency_and_count(small_index):
    assert small_index.document_frequency("space") == 2
    assert small_index.document_frequency("pilot") == 1
    assert small_index.num_documents == 3


def test_term_postings_are_sorted_movie_ids(small_index):
    assert small_index.term_postings("space") == ["1", "3"]
    assert small_index.term_postings("home") == ["1", "2"]


def test_unknown_term_has_no_postings(small_index):
    assert small_index.term_postings("dragon") == []
    assert small_index.document_frequency("dragon") == 0


# ----------------------------------------------------------------------------
# Movie IDs and ordering
# ----------------------------------------------------------------------------


def test_ids_are_sorted_as_strings_not_numbers():
    index = build_index(
        [movie("2", "cat"), movie("10", "cat"), movie("1", "cat")],
        corpus_id="ids",
    )
    assert index.document_ids == ["1", "10", "2"]
    assert index.term_postings("cat") == ["1", "10", "2"]
    assert list(index.records) == ["1", "10", "2"]


def test_duplicate_movie_id_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        build_index([movie("1", "cat"), movie("1", "dog")], corpus_id="dup")


def test_non_string_movie_id_is_rejected():
    with pytest.raises(ValueError, match="string"):
        build_index([movie(1, "cat")], corpus_id="int")


# ----------------------------------------------------------------------------
# Edge cases
# ----------------------------------------------------------------------------


def test_document_without_tokens_is_still_indexed():
    index = build_index([movie("1", "cat"), movie("2", "!!!")], corpus_id="empty")
    assert index.document_lengths == {"1": 1, "2": 0}
    assert index.document_ids == ["1", "2"]
    assert index.num_documents == 2


def test_empty_corpus_gives_empty_index():
    index = build_index([], corpus_id="none")
    assert index.postings == {}
    assert index.document_ids == []
    assert index.num_documents == 0


def test_terms_use_the_shared_preprocessing():
    index = build_index([movie("1", "Amélie in Apollo 13")], corpus_id="prep")
    assert index.term_postings("amelie") == ["1"]
    assert index.term_postings("13") == ["1"]
    assert index.term_postings("Amélie") == []


# ----------------------------------------------------------------------------
# Stored records, config and corpus ID
# ----------------------------------------------------------------------------


def test_records_config_and_corpus_id_are_stored(small_index):
    assert small_index.records["1"]["title"] == "space crew home space"
    assert small_index.config == DEFAULT_CONFIG
    assert small_index.corpus_id == "small"


def test_records_are_not_modified(fixture_records):
    original = copy.deepcopy(fixture_records)
    build_index(fixture_records, corpus_id="fixture")
    assert fixture_records == original


# ----------------------------------------------------------------------------
# Shared fixture
# ----------------------------------------------------------------------------


def test_fixture_index(fixture_records):
    index = build_index(fixture_records, corpus_id="fixture")
    assert index.num_documents == 15
    assert len(index.postings) == 160
    assert index.postings["space"] == {"1": 2, "14": 1, "3": 4, "4": 1}
    assert index.term_postings("cat") == ["10", "8"]
    assert index.term_postings("catalog") == ["11"]
    assert index.document_lengths["3"] == 17
    assert index.postings["voss"] == {"1": 1, "2": 1}
    assert index.term_postings("vossler") == ["4"]
