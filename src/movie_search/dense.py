"""MiniLM sentence embeddings and exact cosine retrieval over movie records."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Protocol

import numpy as np

from movie_search.corpus import MovieRecord, sha256_file
from movie_search.ranking import validate_limit
from movie_search.storage import IncompatibleIndexError

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSIONS = 384
MAX_TOKENS = 256
BATCH_SIZE = 32
DOCUMENT_VERSION = 1
FORMAT_VERSION = 1
MANIFEST = "dense_manifest.json"
VECTORS = "embeddings.npy"
RECORDS = "records.json"


class Encoder(Protocol):
    def encode(self, texts: Sequence[str], *, progress: bool = False) -> np.ndarray:
        """Encode texts as normalized float32 vectors."""
        ...


class MiniLMEncoder:
    """Load the pinned sentence encoder once, on CPU."""

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device="cpu")
        self.model.max_seq_length = MAX_TOKENS

    def encode(self, texts: Sequence[str], *, progress: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, DIMENSIONS), dtype=np.float32)
        return self.model.encode(
            list(texts), batch_size=BATCH_SIZE, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=progress,
        ).astype(np.float32, copy=False)


def build_dense_document(record: MovieRecord) -> str:
    """Use the agreed readable title and overview, separated by a newline."""
    return record["title"].strip() + "\n" + record["overview"].strip()


def _validate_vectors(vectors: np.ndarray, count: int) -> None:
    if not isinstance(vectors, np.ndarray) or vectors.shape != (count, DIMENSIONS) or vectors.dtype != np.float32:
        raise IncompatibleIndexError(f"expected {count} x {DIMENSIONS} float32 embeddings")
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise IncompatibleIndexError("embeddings must contain finite unit vectors")


@dataclass
class DenseIndex:
    movie_ids: tuple[str, ...]
    records: dict[str, MovieRecord]
    vectors: np.ndarray
    corpus_id: str
    encoder: Encoder | None

    @property
    def num_documents(self) -> int:
        return len(self.movie_ids)

    def rank(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Return up to limit movies ordered by exact cosine similarity."""
        validate_limit(limit)
        if not any(character.isalnum() for character in query) or not self.movie_ids:
            return []
        if self.encoder is None:
            self.encoder = MiniLMEncoder()
        query_vector = self.encoder.encode([query.strip()])
        _validate_vectors(query_vector, 1)
        scores = np.clip(self.vectors @ query_vector[0], -1.0, 1.0)
        ranked = sorted(zip(self.movie_ids, map(float, scores)), key=lambda hit: (-hit[1], hit[0]))
        return ranked[:limit]


def build_dense_index(
    records: Iterable[MovieRecord], corpus_id: str, encoder: Encoder | None = None, *, progress: bool = False,
) -> DenseIndex:
    """Embed one title/overview document per movie, independent of lexical artifacts."""
    by_id = {}
    for record in records:
        movie_id = record["movie_id"]
        if not isinstance(movie_id, str) or not movie_id.strip():
            raise ValueError("movie_id must be a nonempty string")
        if movie_id in by_id:
            raise ValueError(f"duplicate movie_id {movie_id!r}")
        by_id[movie_id] = record
    ids = tuple(sorted(by_id))
    ordered_records = {movie_id: by_id[movie_id] for movie_id in ids}
    if ids:
        encoder = encoder if encoder is not None else MiniLMEncoder()
        vectors = encoder.encode([build_dense_document(ordered_records[movie_id]) for movie_id in ids], progress=progress)
    else:
        vectors = np.empty((0, DIMENSIONS), dtype=np.float32)
    _validate_vectors(vectors, len(ids))
    return DenseIndex(ids, ordered_records, vectors, corpus_id, encoder)


def dense_build_id(corpus_id: str) -> str:
    return f"dense-{corpus_id[:12]}-minilm-{MODEL_REVISION[:8]}-text{DOCUMENT_VERSION}-fmt{FORMAT_VERSION}"


def model_settings() -> dict:
    return {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "document_version": DOCUMENT_VERSION, "document_fields": ["title", "overview"],
        "separator": "\n", "trim_text": True, "dimensions": DIMENSIONS,
        "max_tokens": MAX_TOKENS, "dtype": "float32", "normalization": "l2",
        "pooling": "mean", "similarity": "cosine", "batch_size": BATCH_SIZE, "device": "cpu",
    }


def _software_versions() -> dict[str, str]:
    versions = {}
    for package in ("numpy", "sentence-transformers", "torch", "transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            # Lightweight test encoders can run without the model dependencies.
            continue
    return versions


def _validate_records(movie_ids: tuple[str, ...], records: dict) -> None:
    if (
        any(not isinstance(movie_id, str) or not movie_id.strip() for movie_id in movie_ids)
        or len(set(movie_ids)) != len(movie_ids)
        or tuple(sorted(movie_ids)) != movie_ids
        or tuple(records) != movie_ids
        or any(not isinstance(record, dict) or record.get("movie_id") != key for key, record in records.items())
    ):
        raise IncompatibleIndexError("dense movie IDs and saved records are not aligned")


def save_dense_index(index: DenseIndex, build_dir: Path | str) -> Path:
    """Save an immutable standalone artifact, including its readable movie records."""
    build_dir = Path(build_dir)
    if build_dir.exists():
        raise FileExistsError(f"dense build already exists: {build_dir}")
    _validate_records(index.movie_ids, index.records)
    _validate_vectors(index.vectors, index.num_documents)
    build_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{build_dir.name}-", dir=build_dir.parent))
    try:
        np.save(staging / VECTORS, index.vectors, allow_pickle=False)
        with (staging / RECORDS).open("w", encoding="utf-8", newline="\n") as output:
            json.dump(index.records, output, ensure_ascii=False, allow_nan=False, indent=1)
        manifest = {
            "format_version": FORMAT_VERSION, "build_id": build_dir.name,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus_id": index.corpus_id, "num_documents": index.num_documents,
            "movie_ids": list(index.movie_ids), "settings": model_settings(),
            "software_versions": _software_versions(),
            "vectors_sha256": sha256_file(staging / VECTORS),
            "records_sha256": sha256_file(staging / RECORDS),
        }
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(build_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return build_dir


def load_dense_index(
    build_dir: Path | str, expected_corpus_id: str | None = None, encoder: Encoder | None = None,
) -> DenseIndex:
    """Validate a standalone artifact before loading the pinned encoder."""
    build_dir = Path(build_dir)
    manifest = json.loads((build_dir / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION or manifest.get("settings") != model_settings():
        raise IncompatibleIndexError("dense build format or encoder settings changed; rebuild embeddings")
    corpus_id = manifest.get("corpus_id")
    if not isinstance(corpus_id, str) or (expected_corpus_id is not None and corpus_id != expected_corpus_id):
        raise IncompatibleIndexError("dense build corpus fingerprint does not match the expected corpus")
    if manifest.get("vectors_sha256") != sha256_file(build_dir / VECTORS):
        raise IncompatibleIndexError("dense embedding file fingerprint differs from the manifest")
    if manifest.get("records_sha256") != sha256_file(build_dir / RECORDS):
        raise IncompatibleIndexError("dense records file fingerprint differs from the manifest")
    ids = manifest.get("movie_ids")
    records = json.loads((build_dir / RECORDS).read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not isinstance(records, dict) or len(ids) != manifest.get("num_documents"):
        raise IncompatibleIndexError("dense manifest or records have an invalid shape")
    ids = tuple(ids)
    _validate_records(ids, records)
    vectors = np.load(build_dir / VECTORS, allow_pickle=False)
    _validate_vectors(vectors, len(ids))
    if ids and encoder is None:
        encoder = MiniLMEncoder()
    return DenseIndex(ids, records, vectors, corpus_id, encoder)
