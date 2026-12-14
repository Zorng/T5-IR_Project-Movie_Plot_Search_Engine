
"""Evaluation metrics for ranked and Boolean retrieval.

Judgments for a query are stored as {movie_id: grade}.
Grades are non-negative integers, and the project plans to use 0-3.

A movie without a judgment is considered unjudged, not automatically irrelevant.

Some evaluation rules are still waiting for the team's decision.
For now, these rules are required arguments, so the code does not
choose them automatically:

- unjudged:
    - "nonrelevant": treat unjudged movies as grade 0.
    - "skip": remove unjudged movies before evaluation.
- relevance_threshold: the minimum grade needed to count as relevant.
- gain:
    - "linear": use the grade as the gain.
    - "exponential": use 2**grade - 1 as the gain.

Metrics:

- DCG@k: measures the relevance of results, giving higher-ranked
  movies more weight.
- IDCG@k: the best possible DCG using all judged movies.
- NDCG@k: DCG divided by IDCG. Returns None if IDCG is 0.
- Precision@k: relevant movies in the top k divided by k.
- Recall@k: relevant movies in the top k divided by all relevant
  judged movies. Returns None if there are no relevant movies.
- F1@k: combines precision and recall. Returns None if recall
  is undefined.

None means the metric cannot be calculated for that query.
mean_over_queries needs a rule for handling these values.

Boolean retrieval returns an unordered set, so it uses set_metrics
instead of the ranked evaluation metrics.
"""


from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

Judgments = Mapping[str, int]

UNJUDGED_POLICIES = ("nonrelevant", "skip")
GAIN_TYPES = ("linear", "exponential")
UNDEFINED_POLICIES = ("exclude", "zero")


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def _check_judgments(judgments: Judgments) -> None:
    """Check that movie IDs and relevance grades are valid."""
    for movie_id, grade in judgments.items():

        if not isinstance(movie_id, str):
            raise TypeError("movie_id must be a string")

        if isinstance(grade, bool) or not isinstance(grade, int):
            raise ValueError("Relevance grade must be an integer")

        if grade < 0:
            raise ValueError("Relevance grade cannot be negative")


def _check_threshold(relevance_threshold: int) -> None:
    if isinstance(relevance_threshold, bool) or not isinstance(relevance_threshold, int) or relevance_threshold < 1:
        # A threshold of 0 would make every judged movie relevant.
        raise ValueError(f"relevance_threshold must be an integer >= 1, got {relevance_threshold!r}")


def _apply_unjudged(ranked: Sequence[str], judgments: Judgments, unjudged: str) -> list[str]:
    if unjudged not in UNJUDGED_POLICIES:
        raise ValueError(f"unjudged must be one of {UNJUDGED_POLICIES}, got {unjudged!r}")
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked list contains duplicate movie IDs")
    if unjudged == "skip":
        return [movie_id for movie_id in ranked if movie_id in judgments]
    return list(ranked)


def _gain(grade: int, gain: str) -> float:
    """Calculate the gain for a relevance grade."""
    if gain == "linear":
        return float(grade)

    if gain == "exponential":
        return float(2 ** grade - 1)

    raise ValueError(f"gain must be one of {GAIN_TYPES}, got {gain!r}")


def dcg(gains: Sequence[float], k: int) -> float:
    """Calculate discounted cumulative gain."""
    _check_k(k)

    total = 0.0

    for position, value in enumerate(gains[:k], start=1):
        discount = math.log2(position + 1)
        total += value / discount

    return total


def ndcg_at_k(
    ranked: Sequence[str], judgments: Judgments, k: int, *, gain: str, unjudged: str
) -> float | None:
    """Graded NDCG@k (uses grades directly, no relevance threshold)."""
    _check_k(k)
    _check_judgments(judgments)
    _gain(0, gain)  # validate the gain name even if nothing is retrieved
    ranking = _apply_unjudged(ranked, judgments, unjudged)
    ideal = sorted((_gain(grade, gain) for grade in judgments.values()), reverse=True)
    ideal_dcg = dcg(ideal, k)
    if ideal_dcg == 0.0:
        return None
    actual = [_gain(judgments.get(movie_id, 0), gain) for movie_id in ranking]
    return dcg(actual, k) / ideal_dcg


def _relevant_ids(judgments: Judgments, relevance_threshold: int) -> set[str]:
    return {movie_id for movie_id, grade in judgments.items() if grade >= relevance_threshold}


def precision_at_k(
    ranked: Sequence[str], judgments: Judgments, k: int, *, relevance_threshold: int, unjudged: str
) -> float:
    _check_k(k)
    _check_judgments(judgments)
    _check_threshold(relevance_threshold)
    relevant = _relevant_ids(judgments, relevance_threshold)
    top = _apply_unjudged(ranked, judgments, unjudged)[:k]
    return sum(movie_id in relevant for movie_id in top) / k


def recall_at_k(
    ranked: Sequence[str], judgments: Judgments, k: int, *, relevance_threshold: int, unjudged: str
) -> float | None:
    _check_k(k)
    _check_judgments(judgments)
    _check_threshold(relevance_threshold)
    relevant = _relevant_ids(judgments, relevance_threshold)
    top = _apply_unjudged(ranked, judgments, unjudged)[:k]
    if not relevant:
        return None
    return sum(movie_id in relevant for movie_id in top) / len(relevant)


def _f1(precision: float | None, recall: float | None) -> float | None:
    """Calculate the F1 score."""
    if recall is None:
        return None

    if precision is None:
        return None

    if precision + recall == 0:
        return 0.0

    return (2 * precision * recall) / (precision + recall)


def f1_at_k(
    ranked: Sequence[str], judgments: Judgments, k: int, *, relevance_threshold: int, unjudged: str
) -> float | None:
    options = {"relevance_threshold": relevance_threshold, "unjudged": unjudged}
    return _f1(
        precision_at_k(ranked, judgments, k, **options),
        recall_at_k(ranked, judgments, k, **options),
    )


@dataclass(frozen=True)
class SetMetrics:
    precision: float | None  # None when nothing (judged) was retrieved
    recall: float | None  # None when the query has no relevant movies
    f1: float | None


def set_metrics(
    retrieved: Iterable[str], judgments: Judgments, *, relevance_threshold: int, unjudged: str
) -> SetMetrics:
    """Precision, recall and F1 for an unordered result set (Boolean retrieval)."""
    _check_judgments(judgments)
    _check_threshold(relevance_threshold)
    retrieved_ids = set(_apply_unjudged(sorted(set(retrieved)), judgments, unjudged))
    relevant = _relevant_ids(judgments, relevance_threshold)
    hits = len(retrieved_ids & relevant)
    precision = hits / len(retrieved_ids) if retrieved_ids else None
    recall = hits / len(relevant) if relevant else None
    return SetMetrics(precision, recall, _f1(precision, recall))


@dataclass(frozen=True)
class MeanResult:
    mean: float | None  # None if no query could be counted
    queries_counted: int
    queries_undefined: int


def mean_over_queries(
    values: Mapping[str, float | None],
    *,
    undefined: str,
) -> MeanResult:
    """Calculate the average metric across queries."""
    if undefined not in UNDEFINED_POLICIES:
        raise ValueError(
            f"undefined must be one of {UNDEFINED_POLICIES}, got {undefined!r}"
        )

    total = 0.0
    counted = 0
    undefined_count = 0

    for value in values.values():

        if value is None:
            undefined_count += 1

            if undefined == "zero":
                counted += 1

            continue

        total += value
        counted += 1

    if counted == 0:
        mean = None
    else:
        mean = total / counted

    return MeanResult(mean, counted, undefined_count)
