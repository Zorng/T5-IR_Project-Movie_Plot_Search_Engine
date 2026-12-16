
"""Evaluation metrics for ranked and Boolean retrieval.

Judgments use {movie_id: grade}, with grades from 0 to 3.
A movie missing from the judgments is unjudged. It is different from
grade 0, but counts as non-relevant and gives no gain during scoring.
Unjudged movies are not removed from rankings.

Evaluation rules:
- Grade 2 or higher means relevant.
- NDCG uses gain = 2**grade - 1 and discount = log2(rank + 1).
- The ideal NDCG ranking uses all judged movies, not just retrieved ones.
- Precision@k always divides by k.
- Queries with no relevant movies are excluded from all metrics.
- Judged coverage (judged@10) is reported by the labeling report (#7).

Boolean retrieval uses set_metrics because its results have no ranking.
evaluate_ranked_run evaluates one retrieval method across multiple queries.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

Judgments = Mapping[str, int]

MAX_GRADE = 3
RELEVANCE_THRESHOLD = 2

NDCG_CUTOFFS = (5, 10)
PRECISION_CUTOFFS = (5, 10)
RECALL_CUTOFFS = (10,)
F1_CUTOFFS = (10,)
FEW_RELEVANT = 3


def _check_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def _check_judgments(judgments: Judgments) -> None:
    """Check movie IDs and relevance grades."""
    for movie_id, grade in judgments.items():
        if not isinstance(movie_id, str):
            raise TypeError("movie_id must be a string")

        if isinstance(grade, bool) or not isinstance(grade, int):
            raise ValueError("Relevance grade must be an integer")

        if not 0 <= grade <= MAX_GRADE:
            raise ValueError(
                f"Relevance grade must be between 0 and {MAX_GRADE}, got {grade}"
            )


def _check_threshold(relevance_threshold: int) -> None:
    """Check that the relevance threshold is between 1 and 3."""
    if (
        isinstance(relevance_threshold, bool)
        or not isinstance(relevance_threshold, int)
        or not 1 <= relevance_threshold <= MAX_GRADE
    ):
        raise ValueError(
            f"relevance_threshold must be an integer from 1 to {MAX_GRADE}, "
            f"got {relevance_threshold!r}"
        )


def _check_ranking(ranked: Sequence[str]) -> None:
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked list contains duplicate movie IDs")


def gain(grade: int) -> float:
    """Calculate exponential gain: 2**grade - 1."""
    return float(2**grade - 1)


def dcg(gains: Sequence[float], k: int) -> float:
    """Calculate DCG for the first k results."""
    _check_k(k)

    total = 0.0

    for position, value in enumerate(gains[:k], start=1):
        discount = math.log2(position + 1)
        total += value / discount

    return total


def ndcg_at_k(
    ranked: Sequence[str],
    judgments: Judgments,
    k: int,
) -> float | None:
    """Calculate NDCG@k. Return None when ideal DCG is zero."""
    _check_k(k)
    _check_judgments(judgments)
    _check_ranking(ranked)

    ideal = sorted(
        (gain(grade) for grade in judgments.values()),
        reverse=True,
    )
    ideal_dcg = dcg(ideal, k)

    if ideal_dcg == 0.0:
        return None

    actual = [
        gain(judgments.get(movie_id, 0))
        for movie_id in ranked
    ]

    return dcg(actual, k) / ideal_dcg


def relevant_ids(
    judgments: Judgments,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
) -> set[str]:
    """Get movie IDs with grades at or above the relevance threshold."""
    _check_judgments(judgments)
    _check_threshold(relevance_threshold)

    relevant = set()

    for movie_id, grade in judgments.items():
        if grade >= relevance_threshold:
            relevant.add(movie_id)

    return relevant


def precision_at_k(
    ranked: Sequence[str],
    judgments: Judgments,
    k: int,
    *,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
) -> float:
    """Calculate Precision@k."""
    _check_k(k)
    _check_ranking(ranked)

    relevant = relevant_ids(judgments, relevance_threshold)
    hits = 0

    for movie_id in ranked[:k]:
        if movie_id in relevant:
            hits += 1

    return hits / k


def recall_at_k(
    ranked: Sequence[str],
    judgments: Judgments,
    k: int,
    *,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
) -> float | None:
    """Calculate Recall@k. Return None if there are no relevant movies."""
    _check_k(k)
    _check_ranking(ranked)

    relevant = relevant_ids(judgments, relevance_threshold)

    if not relevant:
        return None

    hits = 0
    for movie_id in ranked[:k]:
        if movie_id in relevant:
            hits += 1

    return hits / len(relevant)


def _f1(
    precision: float | None,
    recall: float | None,
) -> float | None:
    """Calculate the F1 score."""
    if recall is None:
        return None

    if precision is None:
        return None

    if precision + recall == 0:
        return 0.0

    return (2 * precision * recall) / (precision + recall)


def f1_at_k(
    ranked: Sequence[str],
    judgments: Judgments,
    k: int,
    *,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
) -> float | None:
    """Calculate F1@k."""
    precision = precision_at_k(
        ranked,
        judgments,
        k,
        relevance_threshold=relevance_threshold,
    )
    recall = recall_at_k(
        ranked,
        judgments,
        k,
        relevance_threshold=relevance_threshold,
    )

    return _f1(precision, recall)


@dataclass(frozen=True)
class SetMetrics:
    precision: float | None
    recall: float | None
    f1: float | None
    precision_estimated: bool = False  # True when precision comes from a judged sample


def set_metrics(
    retrieved: Iterable[str],
    judgments: Judgments,
    *,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
    judged_sample: Iterable[str] | None = None,
) -> SetMetrics:
    """Calculate precision, recall and F1 for Boolean retrieval.

    Unjudged retrieved movies count as non-relevant. An empty result set
    scores 0 for precision, recall and F1 (recall is None only when the
    query has no relevant movies).

    When a Boolean set is larger than the pool cap, only a random sample of
    it is judged. Pass that sample as judged_sample: precision is then the
    share of relevant movies in the sample (marked as an estimate), while
    recall still uses the whole result set.
    """
    retrieved_ids = set(retrieved)
    relevant = relevant_ids(judgments, relevance_threshold)

    hits = len(retrieved_ids & relevant)
    precision_estimated = False

    if judged_sample is not None:
        sample = set(judged_sample)

        if not sample:
            raise ValueError("judged_sample cannot be empty")

        if not sample <= retrieved_ids:
            raise ValueError("judged_sample must be part of the retrieved set")

        precision = len(sample & relevant) / len(sample)
        precision_estimated = True
    elif retrieved_ids:
        precision = hits / len(retrieved_ids)
    else:
        precision = 0.0

    if relevant:
        recall = hits / len(relevant)
    else:
        recall = None

    f1 = _f1(precision, recall)

    return SetMetrics(precision, recall, f1, precision_estimated)


@dataclass(frozen=True)
class QueryEvaluation:
    query_id: str
    num_relevant: int
    metrics: dict[str, float]
    few_relevant: bool


@dataclass(frozen=True)
class RunEvaluation:
    per_query: list[QueryEvaluation]
    excluded: list[str]
    means: dict[str, float]


def evaluate_ranked_run(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Judgments],
    query_ids: Sequence[str],
    *,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
    ndcg_cutoffs: Sequence[int] = NDCG_CUTOFFS,
    precision_cutoffs: Sequence[int] = PRECISION_CUTOFFS,
    recall_cutoffs: Sequence[int] = RECALL_CUTOFFS,
    f1_cutoffs: Sequence[int] = F1_CUTOFFS,
) -> RunEvaluation:
    """Evaluate one retrieval method across multiple queries.

    Every query in query_ids must exist in run. Use an empty list when
    a query has no results. Queries with no relevant movies are excluded.
    """
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("query_ids contains duplicates")

    per_query = []
    excluded = []

    for query_id in query_ids:
        if query_id not in run:
            raise KeyError(
                f"run has no ranking for query {query_id!r}; use [] for no results"
            )

        ranked = run[query_id]
        judgments = qrels.get(query_id, {})
        relevant = relevant_ids(judgments, relevance_threshold)
        num_relevant = len(relevant)

        if num_relevant == 0:
            excluded.append(query_id)
            continue

        metrics = {}

        for k in ndcg_cutoffs:
            metrics[f"ndcg@{k}"] = ndcg_at_k(ranked, judgments, k)

        for k in precision_cutoffs:
            metrics[f"precision@{k}"] = precision_at_k(
                ranked,
                judgments,
                k,
                relevance_threshold=relevance_threshold,
            )

        for k in recall_cutoffs:
            metrics[f"recall@{k}"] = recall_at_k(
                ranked,
                judgments,
                k,
                relevance_threshold=relevance_threshold,
            )

        for k in f1_cutoffs:
            metrics[f"f1@{k}"] = f1_at_k(
                ranked,
                judgments,
                k,
                relevance_threshold=relevance_threshold,
            )

        per_query.append(
            QueryEvaluation(
                query_id=query_id,
                num_relevant=num_relevant,
                metrics=metrics,
                few_relevant=num_relevant < FEW_RELEVANT,
            )
        )

    means = {}

    if per_query:
        for name in per_query[0].metrics:
            values = []

            for result in per_query:
                values.append(result.metrics[name])

            means[name] = math.fsum(values) / len(values)

    return RunEvaluation(per_query, excluded, means)


@dataclass(frozen=True)
class BooleanQueryEvaluation:
    query_id: str
    num_relevant: int
    result_size: int
    metrics: SetMetrics


@dataclass(frozen=True)
class BooleanRunEvaluation:
    per_query: list[BooleanQueryEvaluation]
    excluded: list[str]  # queries with no relevant movies
    empty_results: list[str]  # evaluated queries whose Boolean result was empty
    means: dict[str, float]  # "precision", "recall", "f1"; {} if nothing evaluated


def evaluate_boolean_run(
    run: Mapping[str, Iterable[str]],
    qrels: Mapping[str, Judgments],
    query_ids: Sequence[str],
    *,
    judged_samples: Mapping[str, Iterable[str]] | None = None,
    relevance_threshold: int = RELEVANCE_THRESHOLD,
) -> BooleanRunEvaluation:
    """Evaluate Boolean result sets across multiple queries.

    Uses the same query exclusion rule as evaluate_ranked_run. judged_samples
    gives the judged sample for queries whose Boolean set was too large to
    judge in full; their precision is an estimate.
    """
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("query_ids contains duplicates")

    samples = judged_samples or {}
    per_query = []
    excluded = []
    empty_results = []

    for query_id in query_ids:
        if query_id not in run:
            raise KeyError(
                f"run has no result set for query {query_id!r}; use [] for no results"
            )

        retrieved = set(run[query_id])
        judgments = qrels.get(query_id, {})
        num_relevant = len(relevant_ids(judgments, relevance_threshold))

        if num_relevant == 0:
            excluded.append(query_id)
            continue

        if not retrieved:
            empty_results.append(query_id)

        metrics = set_metrics(
            retrieved,
            judgments,
            relevance_threshold=relevance_threshold,
            judged_sample=samples.get(query_id),
        )

        per_query.append(
            BooleanQueryEvaluation(query_id, num_relevant, len(retrieved), metrics)
        )

    means = {}

    if per_query:
        for name in ("precision", "recall", "f1"):
            values = [getattr(result.metrics, name) for result in per_query]
            means[name] = math.fsum(values) / len(values)

    return BooleanRunEvaluation(per_query, excluded, empty_results, means)


def per_query_values(result: RunEvaluation, metric: str) -> dict[str, float]:
    """{query_id: value} for one metric, e.g. per_query_values(run, "ndcg@5")."""
    return {query.query_id: query.metrics[metric] for query in result.per_query}


@dataclass(frozen=True)
class PairedComparison:
    num_queries: int
    mean_difference: float  # mean over queries of (method_a - method_b)
    ci_low: float
    ci_high: float
    wins: int  # queries where method_a scores higher
    ties: int
    losses: int


def compare_methods(
    method_a: Mapping[str, float],
    method_b: Mapping[str, float],
    *,
    resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> PairedComparison:
    """Paired bootstrap confidence interval and win/tie/loss counts.

    Both methods must be scored on exactly the same queries. The per-query
    differences are resampled with replacement ``resamples`` times; the
    interval is the percentile interval of the resampled means. If it
    contains 0, the protocol does not call either method better.
    """
    if set(method_a) != set(method_b):
        raise ValueError("both methods must be scored on the same queries")

    if not method_a:
        raise ValueError("no queries to compare")

    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence!r}")

    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError(f"resamples must be a positive integer, got {resamples!r}")

    query_ids = sorted(method_a)
    differences = [method_a[q] - method_b[q] for q in query_ids]
    n = len(differences)

    rng = random.Random(seed)
    means = []

    for _ in range(resamples):
        sample = [differences[rng.randrange(n)] for _ in range(n)]
        means.append(math.fsum(sample) / n)

    means.sort()
    tail = (1 - confidence) / 2
    low_index = int(math.floor(tail * resamples))
    high_index = int(math.ceil((1 - tail) * resamples)) - 1

    return PairedComparison(
        num_queries=n,
        mean_difference=math.fsum(differences) / n,
        ci_low=means[low_index],
        ci_high=means[high_index],
        wins=sum(d > 0 for d in differences),
        ties=sum(d == 0 for d in differences),
        losses=sum(d < 0 for d in differences),
    )
