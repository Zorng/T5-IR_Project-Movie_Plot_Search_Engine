
"""Candidate pools: which movies the judges grade for each query.

Judging all ~4,800 movies for every query is not feasible, so the
evaluation protocol (data/judgments/protocol.md, section 3) builds a
pool for each query using:

1. The top `depth` movies from each ranked method.
2. The Boolean results, sampled down to `boolean_cap` if needed.
3. Movies added manually by the judges.
4. `random_controls` random movies from the remaining corpus.

Pool settings are required arguments and are recorded in pools_meta.json.
Random choices use the given seed and sorted inputs, so the same inputs
and seed always produce the same pool.

This module builds a pool for one query in memory. Writing pools.csv
will be added after the file format is finalized.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass


BOOLEAN = "boolean"
MANUAL = "manual"
RANDOM = "random"

RESERVED_SOURCES = (BOOLEAN, MANUAL, RANDOM)


@dataclass(frozen=True)
class PoolEntry:
    movie_id: str
    sources: tuple[str, ...]
    best_rank: int | None


def _check_count(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def build_pool(
    ranked_runs: Mapping[str, Sequence[str]],
    boolean_results: Iterable[str],
    manual: Iterable[str],
    corpus_ids: Iterable[str],
    *,
    depth: int,
    boolean_cap: int,
    random_controls: int,
    seed: int | str,
) -> list[PoolEntry]:
    """Build the judging pool for one query, sorted by movie ID.

    Use a different seed for each query (for example "0:q01"), so every
    query does not get the same random choices.
    """

    _check_count("depth", depth, 1)
    _check_count("boolean_cap", boolean_cap, 1)
    _check_count("random_controls", random_controls, 0)

    corpus = set(corpus_ids)

    # Track where each movie came from.
    sources: dict[str, set[str]] = {}

    # Track the best rank for each movie.
    best_rank: dict[str, int] = {}

    def add(movie_id: str, source: str) -> None:
        if movie_id not in corpus:
            raise ValueError(
                f"movie_id {movie_id!r} from {source!r} is not in the corpus"
            )

        if movie_id not in sources:
            sources[movie_id] = set()

        sources[movie_id].add(source)

    # Add the top movies from each ranked method.
    for method in sorted(ranked_runs):
        if method in RESERVED_SOURCES:
            raise ValueError(
                f"{method!r} is reserved and cannot name a ranked method"
            )

        ranked_movies = ranked_runs[method][:depth]

        for rank, movie_id in enumerate(ranked_movies, start=1):
            add(movie_id, method)

            if movie_id not in best_rank:
                best_rank[movie_id] = rank
            else:
                best_rank[movie_id] = min(best_rank[movie_id], rank)

    # Add Boolean results, sampling them if there are too many.
    boolean_ids = sorted(set(boolean_results))

    if len(boolean_ids) > boolean_cap:
        rng = random.Random(f"{seed}:{BOOLEAN}")
        boolean_ids = rng.sample(boolean_ids, boolean_cap)

    for movie_id in boolean_ids:
        add(movie_id, BOOLEAN)

    # Add movies selected manually by the judges.
    manual_ids = sorted(set(manual))

    for movie_id in manual_ids:
        add(movie_id, MANUAL)

    # Add random controls from movies not already in the pool.
    remaining = sorted(corpus - sources.keys())
    control_count = min(random_controls, len(remaining))

    rng = random.Random(f"{seed}:{RANDOM}")
    random_ids = rng.sample(remaining, control_count)

    for movie_id in random_ids:
        add(movie_id, RANDOM)

    # Return the pool sorted by movie ID.
    pool = []

    for movie_id in sorted(sources):
        entry = PoolEntry(
            movie_id=movie_id,
            sources=tuple(sorted(sources[movie_id])),
            best_rank=best_rank.get(movie_id),
        )
        pool.append(entry)

    return pool
