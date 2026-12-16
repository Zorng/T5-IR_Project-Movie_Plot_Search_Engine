
"""Okapi BM25 ranking.

IDF = ln(1 + (N - df + 0.5) / (df + 0.5))

BM25 uses term frequency and document length
to calculate the relevance score.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from movie_search.ranking import rank_scores

# Starting values, not agreed settings. They are tuned on the development
# queries only, then frozen before the final run.
DEFAULT_K1 = 1.2
DEFAULT_B = 0.75

Postings = Mapping[str, Mapping[str, int]]


def validate_parameters(k1: float, b: float) -> None:
    """Check that k1 and b have valid values."""
    if not math.isfinite(k1) or k1 < 0:
        raise ValueError(f"k1 must be a finite number >= 0, got {k1!r}")

    if not math.isfinite(b) or b < 0 or b > 1:
        raise ValueError(f"b must be between 0 and 1, got {b!r}")


def bm25_idf(document_frequency: int, num_documents: int) -> float:
    """Calculate inverse document frequency for BM25."""
    if document_frequency < 1 or document_frequency > num_documents:
        raise ValueError("Invalid document frequency")

    return math.log(
        1 + (num_documents - document_frequency + 0.5)
        / (document_frequency + 0.5)
    )


def bm25_scores(
    query_tokens: Sequence[str],
    postings: Postings,
    document_lengths: Mapping[str, int],
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> dict[str, float]:
    """Calculate BM25 scores for matching documents."""
    validate_parameters(k1, b)

    num_documents = len(document_lengths)
    total_length = sum(document_lengths.values())

    if num_documents == 0 or total_length == 0:
        return {}

    average_length = total_length / num_documents

    scores = {}
    query_counts = Counter(query_tokens)

    for term, query_frequency in sorted(query_counts.items()):

        if term not in postings:
            continue

        term_idf = bm25_idf(len(postings[term]), num_documents)

        for movie_id, term_frequency in postings[term].items():

            if movie_id not in document_lengths:
                raise KeyError(
                    f"movie_id {movie_id!r} is in postings "
                    "but has no document length"
                )

            document_length = document_lengths[movie_id]

            length_factor = (
                1 - b + b * document_length / average_length
            )

            numerator = term_idf * term_frequency * (k1 + 1)
            denominator = term_frequency + k1 * length_factor

            part = numerator / denominator

            if movie_id not in scores:
                scores[movie_id] = 0.0

            scores[movie_id] += query_frequency * part

    return scores


def rank_bm25(
    query_tokens: Sequence[str],
    postings: Postings,
    document_lengths: Mapping[str, int],
    limit: int,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> list[tuple[str, float]]:
    """Return BM25 results in ranked order."""
    scores = bm25_scores(
        query_tokens,
        postings,
        document_lengths,
        k1=k1,
        b=b,
    )

    return rank_scores(scores, limit)
