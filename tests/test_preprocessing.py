import copy
import json
from pathlib import Path

import pytest

from movie_search.preprocessing import (
    DEFAULT_CONFIG,
    PreprocessConfig,
    build_document,
    preprocess,
)

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"


# ----------------------------------------------------------------------------
# Fixture data
# ----------------------------------------------------------------------------


@pytest.fixture
def movies():
    with FIXTURE.open(encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines]
    return {record["movie_id"]: record for record in records}


# ----------------------------------------------------------------------------
# build_document: movie record -> searchable text
# ----------------------------------------------------------------------------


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
            "Commander Elara Voss",
            "Niko / The Navigator",
        ]
    )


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


def test_build_document_skips_blank_values(movies):
    record = movies["1"] | {"keywords": ["", "   ", "space travel"]}
    assert "\n\n" not in build_document(record)
    assert build_document(record) == build_document(movies["1"])


def test_build_document_accepts_legacy_record_without_characters(movies):
    record = dict(movies["3"])
    del record["character_names"]
    assert build_document(record) == build_document(movies["3"])


def test_build_document_excludes_display_only_fields(movies):
    document = build_document(movies["1"])
    assert "Alex Lee" not in document
    assert "1000000" not in document
    assert "2015" not in document


def test_build_document_does_not_modify_record(movies):
    original = copy.deepcopy(movies["1"])
    build_document(movies["1"])
    assert movies["1"] == original


# ----------------------------------------------------------------------------
# preprocess: normalization and tokenization rules
# ----------------------------------------------------------------------------


def test_repeated_terms_are_kept():
    assert preprocess("space space survival") == ["space", "space", "survival"]


def test_mixed_case_is_lowercased():
    assert preprocess("SPACE Space sPaCe") == ["space", "space", "space"]


def test_punctuation_separates_tokens():
    assert preprocess("Spider-Man") == ["spider", "man"]
    assert preprocess("Ocean's Eleven") == ["ocean", "s", "eleven"]
    assert preprocess("home,\tspace...\nstars!") == ["home", "space", "stars"]
    assert preprocess("snake_case") == ["snake", "case"]


def test_numbers_are_kept():
    assert preprocess("Apollo 13") == ["apollo", "13"]
    assert preprocess("2012") == ["2012"]
    assert preprocess("Se7en") == ["se7en"]


def test_accents_are_stripped():
    assert preprocess("Amélie") == ["amelie"]
    assert preprocess("Penélope Cruz") == ["penelope", "cruz"]


def test_other_scripts_are_kept():
    assert preprocess("東京 Story") == ["東京", "story"]


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_input_gives_no_tokens(text):
    assert preprocess(text) == []


@pytest.mark.parametrize("text", ["!!!", "--- ...", "'"])
def test_text_without_letters_or_digits_gives_no_tokens(text):
    assert preprocess(text) == []


# ----------------------------------------------------------------------------
# preprocess: deliberately omitted steps
# ----------------------------------------------------------------------------


def test_stop_words_are_kept():
    assert preprocess("to be or not to be") == ["to", "be", "or", "not", "to", "be"]


def test_words_are_not_stemmed():
    assert preprocess("cat catalog dreams") == ["cat", "catalog", "dreams"]


def test_boolean_operator_words_survive_as_operands():
    assert preprocess("NOT") == ["not"]
    assert preprocess("and OR") == ["and", "or"]


# ----------------------------------------------------------------------------
# preprocess: documents and queries
# ----------------------------------------------------------------------------


def test_query_tokens_match_document_tokens(movies):
    document_tokens = preprocess(build_document(movies["1"]))
    assert preprocess("SPACE Travel") == ["space", "travel"]
    assert all(token in document_tokens for token in preprocess("SPACE Travel"))


def test_fixture_document_tokens(movies):
    assert preprocess(build_document(movies["3"])) == [
        "space", "rescue",
        "a", "space", "pilot", "must", "rescue", "a", "crew", "stranded", "in", "space",
        "science", "fiction", "adventure",
        "space", "rescue",
    ]


# ----------------------------------------------------------------------------
# PreprocessConfig
# ----------------------------------------------------------------------------


def test_default_config():
    assert DEFAULT_CONFIG == PreprocessConfig(
        version=2, casefold=True, strip_accents=True, keep_numbers=True
    )
    assert preprocess("Amélie 13") == preprocess("Amélie 13", DEFAULT_CONFIG)


def test_config_switches():
    text = "Amélie in Apollo 13"
    assert preprocess(text, PreprocessConfig(casefold=False)) == ["Amelie", "in", "Apollo", "13"]
    assert preprocess(text, PreprocessConfig(strip_accents=False)) == ["amélie", "in", "apollo", "13"]
    assert preprocess(text, PreprocessConfig(keep_numbers=False)) == ["amelie", "in", "apollo"]


def test_config_is_read_only():
    with pytest.raises(AttributeError):
        DEFAULT_CONFIG.version = 3
