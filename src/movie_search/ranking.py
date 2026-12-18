"""Shared sorting rules for TF-IDF and BM25.

Ranked results should:
- Include only results with a positive score.
- Sort by score from highest to lowest.
- Use movie_id to break ties (lexicographically).
- Apply the result limit after sorting.

Both ranking methods use these same rules.
"""

from __future__ import annotations

from collections.abc import Mapping


def validate_limit(limit: int) -> int:
    """Return ``limit`` if it is a positive integer, otherwise raise ``ValueError``.

    ``bool`` is rejected explicitly because ``True`` is an ``int`` in Python.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    return limit


def rank_scores(scores: Mapping[str, float], limit: int) -> list[tuple[str, float]]:
    """Sort movie scores and return the top results."""
    validate_limit(limit)

    for movie_id in scores:
        if not isinstance(movie_id, str):
            raise TypeError(
                f"movie_id must be a string, got {type(movie_id).__name__}"
            )

    positive_scores = []

    for movie_id, score in scores.items():
        if score > 0:
            positive_scores.append((movie_id, score))

    positive_scores.sort(key=lambda item: (-item[1], item[0]))

    return positive_scores[:limit]
