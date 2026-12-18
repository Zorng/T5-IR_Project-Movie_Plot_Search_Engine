"""One search entry point for Boolean, TF-IDF and BM25 retrieval.

Implements the shared search contract in src/movie_search/README.md:

    search(query, method, limit, index) -> list of result dicts

- method is "boolean", "tfidf" or "bm25"; anything else raises
  UnsupportedMethodError. Invalid Boolean syntax raises BooleanSyntaxError.
  Both are ValueErrors, so the backend can turn them into client errors.
- limit must be a positive integer; at most that many results are returned,
  after ordering.
- An empty or whitespace-only query, or a free-text query with no tokens
  after preprocessing, returns []. No matches also returns [].
- Each result copies the display fields of its movie record. Ranked results
  add a full-precision "score"; Boolean results have no score.
- Ranked order: descending score, then ascending movie_id as a string.
  Boolean order: ascending movie_id.
"""

from __future__ import annotations

import weakref
from typing import Any

from movie_search import bm25, tfidf
from movie_search.boolean import boolean_search
from movie_search.indexing import SearchIndex
from movie_search.preprocessing import preprocess
from movie_search.ranking import validate_limit

METHODS = ("boolean", "tfidf", "bm25")

DISPLAY_FIELDS = (
    "movie_id",
    "title",
    "overview",
    "genres",
    "production_companies",
    "producers",
    "top_cast",
    "character_names",
    "budget",
)

SearchResult = dict[str, Any]

# TF-IDF document norms, computed once per loaded index and reused.
_norms_cache: dict[int, tuple[weakref.ref, dict[str, float]]] = {}


class UnsupportedMethodError(ValueError):
    """The search method is not one of METHODS."""


def _tfidf_norms(index: SearchIndex) -> dict[str, float]:
    cached = _norms_cache.get(id(index))

    if cached is not None and cached[0]() is index:
        return cached[1]

    norms = tfidf.document_norms(index.postings, index.num_documents)
    _norms_cache[id(index)] = (weakref.ref(index), norms)
    return norms


def _result(index: SearchIndex, movie_id: str) -> SearchResult:
    """Copy the display fields of one record (lists are copied too)."""
    record = index.records[movie_id]
    result = {}

    for field in DISPLAY_FIELDS:
        value = record.get("character_names", []) if field == "character_names" else record[field]
        result[field] = list(value) if isinstance(value, list) else value

    return result


def search(
    query: str,
    method: str,
    limit: int,
    index: SearchIndex,
    *,
    k1: float = bm25.DEFAULT_K1,
    b: float = bm25.DEFAULT_B,
) -> list[SearchResult]:
    """Search the index with one method. k1 and b are used by BM25 only."""
    if method not in METHODS:
        raise UnsupportedMethodError(f"method must be one of {METHODS}, got {method!r}")

    validate_limit(limit)

    if not query.strip():
        return []

    if method == "boolean":
        return [_result(index, movie_id) for movie_id in boolean_search(query, index, limit)]

    tokens = preprocess(query, index.config)

    if not tokens:
        return []

    if method == "tfidf":
        ranked = tfidf.rank_tfidf(
            tokens, index.postings, _tfidf_norms(index), index.num_documents, limit
        )
    else:
        ranked = bm25.rank_bm25(
            tokens, index.postings, index.document_lengths, limit, k1=k1, b=b
        )

    results = []

    for movie_id, score in ranked:
        result = _result(index, movie_id)
        result["score"] = score
        results.append(result)

    return results
