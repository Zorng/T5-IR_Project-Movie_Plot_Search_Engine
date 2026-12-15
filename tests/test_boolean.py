import json
from pathlib import Path

import pytest

from movie_search.boolean import BooleanSyntaxError, boolean_search, complement, intersect, union
from movie_search.indexing import build_index

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"


# ----------------------------------------------------------------------------
# Test data
# ----------------------------------------------------------------------------


def movie(movie_id, text):
    empty_lists = dict.fromkeys(
        ["genres", "keywords", "production_companies", "producers", "top_cast"], []
    )
    return {
        "movie_id": movie_id,
        "title": text,
        "overview": "",
        **empty_lists,
        "budget": None,
        "release_date": None,
        "runtime_minutes": None,
    }


@pytest.fixture
def index():
    return build_index(
        [
            movie("1", "space crew"),
            movie("2", "ocean home"),
            movie("3", "space rescue"),
            movie("10", "cat rescue"),
            movie("4", "!!!"),
        ],
        corpus_id="small",
    )


# ----------------------------------------------------------------------------
# Merge algorithm
# ----------------------------------------------------------------------------


def test_merge_operations():
    assert intersect(["1", "14", "3", "4"], ["3", "8"]) == ["3"]
    assert union(["1", "14", "3", "4"], ["3", "8"]) == ["1", "14", "3", "4", "8"]
    assert complement(["10", "3"], ["1", "10", "2", "3", "4"]) == ["1", "2", "4"]
    assert intersect([], ["1"]) == []
    assert union(["1", "2"], ["10"]) == ["1", "10", "2"]


# ----------------------------------------------------------------------------
# Search results
# ----------------------------------------------------------------------------


def test_and_or_not(index):
    assert boolean_search("space AND rescue", index) == ["3"]
    assert boolean_search("SPACE OR rescue", index) == ["1", "10", "3"]
    assert boolean_search("space AND NOT rescue", index) == ["1"]


def test_precedence_and_parentheses(index):
    assert boolean_search("space OR cat AND rescue", index) == ["1", "10", "3"]
    assert boolean_search("(space OR cat) AND rescue", index) == ["10", "3"]


def test_not_uses_every_indexed_movie(index):
    assert boolean_search("NOT space", index) == ["10", "2", "4"]


def test_unknown_term_matches_nothing(index):
    assert boolean_search("dragon", index) == []
    assert boolean_search("space AND dragon", index) == []


def test_empty_query_returns_no_results(index):
    assert boolean_search("", index) == []
    assert boolean_search("   ", index) == []


def test_results_are_sorted_then_limited(index):
    assert boolean_search("NOT dragon", index, limit=2) == ["1", "10"]
    for limit in [0, -1, "5"]:
        with pytest.raises(ValueError, match="limit"):
            boolean_search("space", index, limit=limit)


# ----------------------------------------------------------------------------
# Invalid queries
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "space rescue",
        "space and rescue",
        "space AND",
        "AND space",
        "(space",
        "space)",
        "()",
        "Spider-Man",
        "!!!",
    ],
)
def test_invalid_queries_raise_syntax_error(index, query):
    with pytest.raises(BooleanSyntaxError):
        boolean_search(query, index)


# ----------------------------------------------------------------------------
# Shared fixture
# ----------------------------------------------------------------------------


def test_fixture_searches():
    with FIXTURE.open(encoding="utf-8") as lines:
        fixture_index = build_index([json.loads(line) for line in lines], corpus_id="fixture")
    assert boolean_search("space AND rescue", fixture_index) == ["3"]
    assert boolean_search("Sam AND Kim", fixture_index) == ["1", "7"]
