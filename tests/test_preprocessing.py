import copy
import json
from pathlib import Path

import pytest

from movie_search.preprocessing import build_document

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"


@pytest.fixture
def movies():
    with FIXTURE.open(encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines]
    return {record["movie_id"]: record for record in records}


# Fields are joined in the contract order: title, overview, genres, keywords, top cast, companies
def test_build_document_joins_fields_in_contract_order(movies):
    assert build_document(movies["1"]) == "\n".join(
        [
            "Beyond the Stars",
            "A crew searches for a new home in space.",
            "Science Fiction",
            "space travel",
            "Sam Kim",
            "Ari Chen",
            "Example Pictures",
        ]
    )


# Empty lists add no lines (movie 3 has no cast and no companies)
def test_build_document_skips_empty_lists(movies):
    assert build_document(movies["3"]) == "\n".join(
        [
            "Space Rescue",
            "A space pilot must rescue a crew stranded in space.",
            "Science Fiction",
            "Adventure",
            "space",
            "rescue",
        ]
    )


# Blank strings like "" and "   " are skipped
def test_build_document_skips_blank_values(movies):
    record = movies["1"] | {"keywords": ["", "   ", "space travel"]}
    assert "\n\n" not in build_document(record)
    assert build_document(record) == build_document(movies["1"])


# Producers, budget and release date are not searchable
def test_build_document_excludes_display_only_fields(movies):
    document = build_document(movies["1"])
    assert "Alex Lee" not in document
    assert "1000000" not in document
    assert "2015" not in document


# The original record is left unchanged
def test_build_document_does_not_modify_record(movies):
    original = copy.deepcopy(movies["1"])
    build_document(movies["1"])
    assert movies["1"] == original
