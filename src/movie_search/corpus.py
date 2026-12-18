"""Validate a TMDB CSV snapshot and prepare readable movie records."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NoReturn, NotRequired, TypedDict


MOVIE_FILENAME = "tmdb_5000_movies.csv"
CREDITS_FILENAME = "tmdb_5000_credits.csv"
MOVIE_COLUMNS = {
    "id", "title", "overview", "genres", "keywords", "production_companies",
    "budget", "release_date", "runtime", "original_language",
}
CREDIT_COLUMNS = {"movie_id", "cast", "crew"}


class MovieRecord(TypedDict):
    movie_id: str
    title: str
    overview: str
    genres: list[str]
    keywords: list[str]
    production_companies: list[str]
    producers: list[str]
    top_cast: list[str]
    character_names: NotRequired[list[str]]  # Required on newly prepared records; older records may omit it.
    budget: int | None
    release_date: str | None
    runtime_minutes: float | None


@dataclass(frozen=True)
class CsvRow:
    number: int
    movie_id: str | None
    values: dict[str, str]


@dataclass(frozen=True)
class ValidationIssue:
    row: int
    movie_id: str | None
    field: str
    code: str


@dataclass
class CsvAudit:
    filename: str
    sha256: str
    columns: tuple[str, ...]
    input_count: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)
    excluded_rows: dict[int, str] = field(default_factory=dict)

    def note(self, row: CsvRow, column: str, code: str) -> None:
        self.issues.append(ValidationIssue(row.number, row.movie_id, column, code))

    @property
    def exclusion_counts(self) -> Counter[str]:
        return Counter(self.excluded_rows.values())


@dataclass
class CorpusPreparation:
    records: list[MovieRecord]
    movies: CsvAudit
    credits: CsvAudit
    source_language_labels: Counter[str]
    retained_source_languages: dict[str, str]
    movies_without_credits: list[str]
    credits_without_movies: list[str]
    movies_without_usable_credits: list[str]
    character_counts: Counter[str]


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read_csv(path: Path, required: set[str], id_column: str) -> tuple[list[CsvRow], CsvAudit]:
    fingerprint = sha256_file(path)
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        try:
            columns = tuple(next(reader, ()))
            missing = required.difference(columns)
            if missing or len(columns) != len(set(columns)):
                raise ValueError(f"{path.name} has missing or duplicate headers. Missing: {sorted(missing)}")
            audit = CsvAudit(path.name, fingerprint, columns)
            for number, cells in enumerate(reader, start=1):
                audit.input_count += 1
                if len(cells) != len(columns):
                    audit.note(CsvRow(number, None, {}), "row", "wrong_column_count")
                    audit.excluded_rows[number] = "wrong_column_count"
                    continue
                values = dict(zip(columns, cells))
                source_id = values[id_column].strip()
                movie_id = None
                if re.fullmatch(r"[0-9]+", source_id):
                    movie_id = source_id.lstrip("0") or "0"
                row = CsvRow(number, movie_id, values)
                key = tuple(cells)
                if key in seen:
                    audit.note(row, "row", "duplicate_record")
                seen.add(key)
                rows.append(row)
        except csv.Error as error:
            raise ValueError(f"Cannot parse {path.name} near line {reader.line_num}: {error}") from error
    return rows, audit


def _unique_rows(rows: list[CsvRow], audit: CsvAudit, id_column: str) -> dict[str, CsvRow]:
    groups = defaultdict(list)
    for row in rows:
        if row.movie_id is None:
            code = "invalid_id" if row.values[id_column].strip() else "missing_id"
            audit.note(row, id_column, code)
            audit.excluded_rows[row.number] = code
        else:
            groups[row.movie_id].append(row)

    unique = {}
    for movie_id, group in groups.items():
        first, *others = group
        if not others:
            unique[movie_id] = first
            continue
        # Compare all non-ID source values before accepting an identical repeat.
        conflicting = any(
            any(row.values[column] != first.values[column] for column in audit.columns if column != id_column)
            for row in others
        )
        code = "conflicting_duplicate_id" if conflicting else "duplicate_id"
        for row in group:
            audit.note(row, id_column, code)
        if conflicting:
            for row in group:
                audit.excluded_rows[row.number] = code
        else:
            unique[movie_id] = first
            for row in others:
                audit.excluded_rows[row.number] = code
    return unique


def _reject_json_constant(value: str) -> NoReturn:
    raise ValueError(f"Invalid JSON constant: {value}")


def _metadata(row: CsvRow, audit: CsvAudit, column: str) -> list[dict] | None:
    raw_value = row.values[column].strip()
    if not raw_value:
        return []
    try:
        items = json.loads(raw_value, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        audit.note(row, column, "malformed_json")
        return None
    if not isinstance(items, list):
        audit.note(row, column, "expected_array")
        return None

    valid = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            audit.note(row, column, "invalid_name")
            return None
        if not item["name"].strip():
            audit.note(row, column, "blank_name")
            if column == "keywords":
                continue
            return None
        if column == "crew" and not isinstance(item.get("job"), str):
            audit.note(row, column, "invalid_job")
            return None
        valid.append(item)
    return valid


def _cast_order(item: dict) -> tuple[bool, int | float]:
    raw_order = item.get("order")
    if type(raw_order) is int and raw_order >= 0:
        return False, raw_order
    if type(raw_order) is float and math.isfinite(raw_order) and raw_order >= 0:
        return False, raw_order
    if isinstance(raw_order, str):
        order = _runtime(raw_order)
        if order is not None:
            return False, order
    return True, 0


def _character_names(cast: list[dict], row: CsvRow, audit: CsvAudit, counts: Counter[str]) -> list[str]:
    names = []
    seen = set()
    for item in cast:
        counts["cast_entries"] += 1
        value = item.get("character")
        if value is None:
            code = "missing_character"
        elif not isinstance(value, str):
            code = "invalid_character"
        elif not value.strip():
            code = "blank_character"
        else:
            name = value.strip()
            counts["usable_entries"] += 1
            if name in seen:
                counts["duplicate_names"] += 1
            else:
                names.append(name)
                seen.add(name)
            continue
        counts[code] += 1
        audit.note(row, "cast.character", code)
    counts["movies_with_names"] += bool(names)
    return names


def _convert_credits(
    row: CsvRow, audit: CsvAudit, character_counts: Counter[str],
) -> tuple[list[str], list[str], list[str]] | None:
    cast = _metadata(row, audit, "cast")
    crew = _metadata(row, audit, "crew")
    if cast is None or crew is None:
        return None
    producers = [item["name"].strip() for item in crew if item["job"] == "Producer"]
    ordered_cast = sorted(cast, key=_cast_order)
    top_cast = [item["name"].strip() for item in ordered_cast[:5]]
    character_names = _character_names(ordered_cast, row, audit, character_counts)
    return producers, top_cast, character_names


def _budget(value: str) -> int | None:
    value = value.strip()
    if re.fullmatch(r"[0-9]+", value):
        return int(value) or None
    return None


def _release_date(value: str) -> str | None:
    value = value.strip()
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None
    return None


def _runtime(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _convert_movie(
    movie_id: str, row: CsvRow, audit: CsvAudit, credits: tuple[list[str], list[str], list[str]],
) -> MovieRecord | None:
    genres = _metadata(row, audit, "genres")
    keywords = _metadata(row, audit, "keywords")
    companies = _metadata(row, audit, "production_companies")
    title = row.values["title"].strip()
    overview = row.values["overview"].strip()
    if not title or not overview:
        audit.excluded_rows[row.number] = "missing_title" if not title else "missing_overview"
        return None
    if genres is None or keywords is None or companies is None:
        audit.excluded_rows[row.number] = "malformed_metadata"
        return None

    budget = _budget(row.values["budget"])
    release_date = _release_date(row.values["release_date"])
    runtime = _runtime(row.values["runtime"])
    for column, value in (("budget", budget), ("release_date", release_date), ("runtime", runtime)):
        if value is None:
            audit.note(row, column, "unknown_or_invalid_value")
    producers, top_cast, character_names = credits
    return MovieRecord(
        movie_id=movie_id,
        title=title,
        overview=overview,
        genres=[item["name"].strip() for item in genres],
        keywords=[item["name"].strip() for item in keywords],
        production_companies=[item["name"].strip() for item in companies],
        producers=producers,
        top_cast=top_cast,
        character_names=character_names,
        budget=budget,
        release_date=release_date,
        runtime_minutes=runtime,
    )


def prepare_corpus(raw_directory: Path) -> CorpusPreparation:
    """Return sorted records and row-level diagnostics without modifying either input."""
    movie_rows, movies = _read_csv(raw_directory / MOVIE_FILENAME, MOVIE_COLUMNS, "id")
    credit_rows, credits = _read_csv(raw_directory / CREDITS_FILENAME, CREDIT_COLUMNS, "movie_id")
    source_labels = Counter()
    for row in movie_rows:
        source_labels[row.values["original_language"].strip() or "missing"] += 1
        for column in ("title", "overview"):
            if not row.values[column].strip():
                movies.note(row, column, "missing_or_blank")

    unique_movies = _unique_rows(movie_rows, movies, "id")
    unique_credits = _unique_rows(credit_rows, credits, "movie_id")
    movie_ids = {row.movie_id for row in movie_rows if row.movie_id is not None}
    credit_ids = {row.movie_id for row in credit_rows if row.movie_id is not None}

    usable_credits = {}
    character_counts: Counter[str] = Counter()
    for movie_id, row in unique_credits.items():
        parsed = _convert_credits(row, credits, character_counts)
        if parsed is None:
            credits.excluded_rows[row.number] = "malformed_metadata"
        elif movie_id not in movie_ids:
            credits.note(row, "movie_id", "unmatched_credit")
            credits.excluded_rows[row.number] = "unmatched_credit"
        else:
            usable_credits[movie_id] = parsed

    records = []
    retained_labels = {}
    for movie_id, row in sorted(unique_movies.items()):
        record = _convert_movie(movie_id, row, movies, usable_credits.get(movie_id, ([], [], [])))
        if record is not None:
            records.append(record)
            retained_labels[movie_id] = row.values["original_language"].strip() or "missing"
    return CorpusPreparation(
        records=records,
        movies=movies,
        credits=credits,
        source_language_labels=source_labels,
        retained_source_languages=retained_labels,
        movies_without_credits=sorted(movie_ids - credit_ids),
        credits_without_movies=sorted(credit_ids - movie_ids),
        movies_without_usable_credits=sorted(retained_labels.keys() - usable_credits.keys()),
        character_counts=character_counts,
    )


def write_movies(records: list[MovieRecord], output_path: Path) -> None:
    """Write UTF-8 JSON Lines, replacing the previous file only after a complete write."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output_path.parent, suffix=".tmp", delete=False,
    )
    temp_path = Path(temp_file.name)
    try:
        with temp_file as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
