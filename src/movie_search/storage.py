"""Save and load index builds as JSON artifacts.

A build is one folder, ``artifacts/<build_id>/``, written once and never
modified. Its ``manifest.json`` records what the build was made from, so a
build made from other data or other preprocessing rules is rejected on load.
"""

import json
import shutil
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from movie_search.indexing import SearchIndex
from movie_search.preprocessing import DEFAULT_CONFIG, PreprocessConfig

FORMAT_VERSION = 1
MANIFEST = "manifest.json"
INVERTED_INDEX = "inverted_index.json"
DOCUMENT_STATS = "document_stats.json"
RECORDS = "records.json"


class IncompatibleIndexError(ValueError):
    """A saved build cannot be used with the current code, data or settings."""


def save_index(index: SearchIndex, build_dir: Path | str) -> Path:
    """Write ``index`` to a new folder ``build_dir`` and return its path.

    Raises ``FileExistsError`` if the folder already exists, so files from
    different builds are never mixed. Files are written to a temporary folder
    first, so a failed save leaves no partial build behind.
    """
    build_dir = Path(build_dir)
    if build_dir.exists():
        raise FileExistsError(f"build folder already exists: {build_dir}")
    build_dir.parent.mkdir(parents=True, exist_ok=True)

    lengths = index.document_lengths
    contents = {
        MANIFEST: {
            "format_version": FORMAT_VERSION,
            "build_id": build_dir.name,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus_id": index.corpus_id,
            "preprocess_config": asdict(index.config),
            "num_documents": index.num_documents,
            "num_terms": len(index.postings),
            "files": [INVERTED_INDEX, DOCUMENT_STATS, RECORDS],
        },
        INVERTED_INDEX: index.postings,
        DOCUMENT_STATS: {
            "num_documents": index.num_documents,
            "average_document_length": sum(lengths.values()) / len(lengths) if lengths else 0.0,
            "document_lengths": lengths,
        },
        RECORDS: index.records,
    }

    staging = Path(tempfile.mkdtemp(prefix=f".{build_dir.name}-", dir=build_dir.parent))
    try:
        for filename, data in contents.items():
            with (staging / filename).open("w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=1)
        staging.rename(build_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return build_dir


def load_index(
    build_dir: Path | str,
    expected_corpus_id: str | None = None,
    config: PreprocessConfig = DEFAULT_CONFIG,
) -> SearchIndex:
    """Load a saved build, checking that it matches the current settings.

    Raises ``IncompatibleIndexError`` if the build was saved in another
    format, with a different preprocessing configuration, from a corpus other
    than ``expected_corpus_id`` (when given), or if its files disagree.
    Raises ``FileNotFoundError`` if the folder or a file is missing.
    """
    build_dir = Path(build_dir)
    manifest = _read(build_dir / MANIFEST)

    if manifest.get("format_version") != FORMAT_VERSION:
        raise IncompatibleIndexError(
            f"build format {manifest.get('format_version')!r}, expected {FORMAT_VERSION}"
        )
    if manifest.get("preprocess_config") != asdict(config):
        raise IncompatibleIndexError(
            f"build preprocessing {manifest.get('preprocess_config')!r} "
            f"does not match the current {asdict(config)!r}; rebuild the index"
        )
    if expected_corpus_id is not None and manifest.get("corpus_id") != expected_corpus_id:
        raise IncompatibleIndexError(
            f"build corpus {manifest.get('corpus_id')!r}, expected {expected_corpus_id!r}"
        )

    postings = _read(build_dir / INVERTED_INDEX)
    lengths = _read(build_dir / DOCUMENT_STATS)["document_lengths"]
    records = _read(build_dir / RECORDS)

    ids = list(lengths)
    if ids != sorted(ids) or list(records) != ids or len(ids) != manifest.get("num_documents"):
        raise IncompatibleIndexError("build files disagree about which movies are indexed")
    known = set(ids)
    if any(not entry or not known.issuperset(entry) for entry in postings.values()):
        raise IncompatibleIndexError("postings refer to movies that are not indexed")

    return SearchIndex(
        postings=postings,
        document_lengths=lengths,
        records=records,
        config=config,
        corpus_id=manifest["corpus_id"],
    )


def _read(path: Path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)
