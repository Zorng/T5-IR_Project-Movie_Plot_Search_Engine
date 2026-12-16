"""Retrieval runs: ranked results for many queries, saved for pooling and evaluation.

The labeling runbook (data/judgments/labeling.md on the labeling branch) reads
one CSV per ranked method, with columns query_id, movie_id and rank (rank 1 is
best). This module writes that format, plus the full-precision score, so the
same files feed the candidate pools and the evaluation.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

from movie_search import bm25, tfidf
from movie_search.indexing import SearchIndex
from movie_search.preprocessing import preprocess

METHODS = ("tfidf", "bm25")
RUN_HEADER = ["query_id", "movie_id", "rank", "score"]

Run = dict[str, list[tuple[str, float]]]  # {query_id: [(movie_id, score), ...]} best first


def ranked_runs(
    index: SearchIndex,
    queries: Mapping[str, str],
    *,
    limit: int,
    k1: float = bm25.DEFAULT_K1,
    b: float = bm25.DEFAULT_B,
) -> dict[str, Run]:
    """Rank every query with TF-IDF and BM25 on the same index.

    queries: {query_id: free-text query}. Returns {method: run}. Queries are
    preprocessed with the index's own configuration.
    """
    norms = tfidf.document_norms(index.postings, index.num_documents)
    runs: dict[str, Run] = {method: {} for method in METHODS}

    for query_id in sorted(queries):
        tokens = preprocess(queries[query_id], index.config)

        runs["tfidf"][query_id] = tfidf.rank_tfidf(
            tokens, index.postings, norms, index.num_documents, limit
        )
        runs["bm25"][query_id] = bm25.rank_bm25(
            tokens, index.postings, index.document_lengths, limit, k1=k1, b=b
        )

    return runs


def read_run(path: Path | str) -> Run:
    """Read a run file written by write_run, keeping movie IDs as strings."""
    rows: dict[str, list[tuple[int, str, float]]] = {}

    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.reader(file)

        if next(reader, None) != RUN_HEADER:
            raise ValueError(f"{path} does not have the header {RUN_HEADER}")

        for query_id, movie_id, rank, score in reader:
            rows.setdefault(query_id, []).append((int(rank), movie_id, float(score)))

    return {
        query_id: [(movie_id, score) for _, movie_id, score in sorted(items)]
        for query_id, items in rows.items()
    }


def write_run(run: Mapping[str, Sequence[tuple[str, float]]], path: Path | str, *, replace: bool = False) -> None:
    """Write a run file, keeping queries already in the file.

    Rows are sorted by query_id, then rank. A query that is already in the
    file is refused unless replace=True, so development results are not lost
    when the final queries are added later.
    """
    path = Path(path)
    existing = read_run(path) if path.exists() else {}
    repeated = sorted(set(existing) & set(run))

    if repeated and not replace:
        raise ValueError(f"{path} already has results for {repeated}")

    merged = {**existing, **run}
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(RUN_HEADER)

        for query_id in sorted(merged):
            for rank, (movie_id, score) in enumerate(merged[query_id], start=1):
                writer.writerow([query_id, movie_id, rank, repr(score)])
