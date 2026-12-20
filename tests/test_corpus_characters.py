import csv
import json
import subprocess
import sys
from pathlib import Path

from movie_search.corpus import (
    CREDIT_COLUMNS,
    CREDITS_FILENAME,
    MOVIE_COLUMNS,
    MOVIE_FILENAME,
    prepare_corpus,
    sha256_file,
    write_movies,
)
from movie_search.indexing import build_index
from movie_search.search import search
from movie_search.storage import save_index


def write_csv(path, columns, records):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=sorted(columns))
        writer.writeheader()
        writer.writerows(records)


def test_character_names_from_credits(tmp_path):
    movies = [
        {"id": str(i), "title": f"Film {i}", "overview": "A crew explores a cave.",
         "genres": '[{"name":"Adventure"}]', "keywords": '[{"name":"expedition"}]',
         "production_companies": '[{"name":"Example Pictures"}]', "budget": "0",
         "release_date": "", "runtime": "", "original_language": "en"}
        for i in range(1, 6)
    ]
    cast = [
        {"name": "Late Actor", "order": 5, "character": "Niko / The Navigator"},
        {"name": "First Actor", "order": 0, "character": " Elara Voss "},
        {"name": "Second Actor", "order": 1, "character": "  "},
        {"name": "Third Actor", "order": 2},
        {"name": "Fourth Actor", "order": 3, "character": ["Invalid", "List"]},
        {"name": "Fifth Actor", "order": 4, "character": "Elara Voss"},
        {"name": "Unordered Actor", "character": "Unlisted Hero"},
        {"name": "Another Late Actor", "order": 5, "character": "elara Voss"},
    ]
    credits = [
        {"movie_id": "1", "cast": json.dumps(cast), "crew": '[]'},
        {"movie_id": "2", "cast": '[{"name":"Only Actor","character":null}]', "crew": '[]'},
        {"movie_id": "3", "cast": '[{', "crew": '[]'},
        {"movie_id": "5", "cast": json.dumps([
            {"name": "Another Actor", "order": 0, "character": "Elara Vossler"},
            {"name": "Different Actor", "order": 1, "character": "Mara Voss"},
        ]), "crew": '[]'},
    ]
    write_csv(tmp_path / MOVIE_FILENAME, MOVIE_COLUMNS, movies)
    write_csv(tmp_path / CREDITS_FILENAME, CREDIT_COLUMNS, credits)

    prepared = prepare_corpus(tmp_path)
    records = {movie["movie_id"]: movie for movie in prepared.records}
    assert list(records) == ["1", "2", "3", "4", "5"]
    assert records["1"]["top_cast"] == [
        "First Actor", "Second Actor", "Third Actor", "Fourth Actor", "Fifth Actor",
    ]
    assert records["1"]["character_names"] == [
        "Elara Voss", "Niko / The Navigator", "elara Voss", "Unlisted Hero",
    ]
    assert records["2"]["top_cast"] == ["Only Actor"]
    assert all(records[movie_id]["character_names"] == [] for movie_id in ("2", "3", "4"))
    assert not prepared.movies.excluded_rows
    assert prepared.movies_without_usable_credits == ["3", "4"]
    assert prepared.character_counts == {
        "cast_entries": 11, "usable_entries": 7, "duplicate_names": 1,
        "movies_with_names": 2, "missing_character": 2, "blank_character": 1, "invalid_character": 1,
    }
    issues = [(issue.movie_id, issue.field, issue.code) for issue in prepared.credits.issues]
    assert ("1", "cast.character", "invalid_character") in issues
    assert ("1", "cast.character", "blank_character") in issues
    assert ("2", "cast.character", "missing_character") in issues
    assert ("3", "cast", "malformed_json") in issues

    output = tmp_path / "movies.jsonl"
    write_movies(prepared.records, output)
    digest = sha256_file(output)
    write_movies(prepare_corpus(tmp_path).records, output)
    assert sha256_file(output) == digest

    index = build_index(prepared.records, digest)
    assert index.postings["elara"] == {"1": 2, "5": 1}
    assert index.postings["voss"] == {"1": 2, "5": 1}
    for method in ("boolean", "tfidf", "bm25"):
        assert [movie["movie_id"] for movie in search("Navigator", method, 10, index)] == ["1"]
    # AND combines tokens across all fields and character entries. Movie 5 has
    # both tokens in different names, so it is a candidate for human review.
    assert [movie["movie_id"] for movie in search("Elara AND Voss", "boolean", 10, index)] == ["1", "5"]
    assert search("Vossl", "boolean", 10, index) == []


def test_character_index_rebuild_rejects_stale_inputs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    with (root / "data/fixtures/movies.jsonl").open(encoding="utf-8") as source:
        record = json.loads(next(source))
    legacy = dict(record)
    del legacy["character_names"]
    legacy_path = tmp_path / "legacy.jsonl"
    write_movies([legacy], legacy_path)
    legacy_index = build_index([legacy], sha256_file(legacy_path))
    assert search("space", "boolean", 1, legacy_index)[0]["character_names"] == []

    command = [sys.executable, str(root / "scripts/build_index.py"), "--artifacts", str(tmp_path)]
    result = subprocess.run(command + ["--corpus", str(legacy_path)], capture_output=True, text=True)
    assert result.returncode == 1
    assert "regenerate" in result.stderr

    current_path = tmp_path / "current.jsonl"
    write_movies([record], current_path)
    build = save_index(build_index([record], sha256_file(current_path)), tmp_path / "named-build")
    manifest_path = build / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["preprocess_config"]["version"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = subprocess.run(
        command + ["--corpus", str(current_path), "--build-id", build.name], capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert "rebuild the index" in result.stderr
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["preprocess_config"]["version"] == 1
