
"""Tests for candidate pool building.

The tests use 15 shared fixture movie IDs ("1" to "15").
The rankings are made up, not real retrieval results.
"""

import json
import unittest
from pathlib import Path

from movie_search.pooling import PoolEntry, build_pool


FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "fixtures"
    / "movies.jsonl"
)

CORPUS = [str(number) for number in range(1, 16)]

SETTINGS = {
    "depth": 2,
    "boolean_cap": 3,
    "random_controls": 0,
    "seed": "0:q01",
}


def pool_ids(pool):
    return [entry.movie_id for entry in pool]


class BuildPoolTest(unittest.TestCase):

    def test_union_of_ranked_methods_with_sources_and_best_rank(self):
        # TF-IDF adds 3 and 1. BM25 adds 14 and 3.
        # Movie 2 is outside the top 2.
        runs = {
            "tfidf": ["3", "1", "14"],
            "bm25": ["14", "3", "2"],
        }

        pool = build_pool(runs, [], [], CORPUS, **SETTINGS)

        self.assertEqual(
            pool,
            [
                PoolEntry("1", ("tfidf",), 2),
                PoolEntry("14", ("bm25",), 1),
                PoolEntry("3", ("bm25", "tfidf"), 1),
            ],
        )

    def test_small_boolean_set_is_added_whole(self):
        pool = build_pool({}, ["7", "5"], [], CORPUS, **SETTINGS)

        self.assertEqual(
            pool,
            [
                PoolEntry("5", ("boolean",), None),
                PoolEntry("7", ("boolean",), None),
            ],
        )

    def test_large_boolean_set_is_sampled_to_the_cap(self):
        boolean = ["2", "4", "6", "8", "10", "12"]

        first = build_pool({}, boolean, [], CORPUS, **SETTINGS)
        again = build_pool(
            {}, list(reversed(boolean)), [], CORPUS, **SETTINGS
        )

        self.assertEqual(len(first), 3)
        self.assertTrue(set(pool_ids(first)) <= set(boolean))
        self.assertEqual(first, again)

    def test_manual_additions_merge_with_other_sources(self):
        pool = build_pool(
            {"bm25": ["3"]}, [], ["3", "9"], CORPUS, **SETTINGS
        )

        self.assertEqual(
            pool,
            [
                PoolEntry("3", ("bm25", "manual"), 1),
                PoolEntry("9", ("manual",), None),
            ],
        )

    def test_random_controls_come_from_the_rest_of_the_corpus(self):
        settings = dict(SETTINGS, random_controls=5)

        pool = build_pool(
            {"bm25": ["1", "2"]}, [], [], CORPUS, **settings
        )

        controls = [
            entry for entry in pool
            if entry.sources == ("random",)
        ]

        self.assertEqual(len(controls), 5)
        self.assertTrue(
            all(entry.movie_id not in {"1", "2"} for entry in controls)
        )

        self.assertEqual(
            pool,
            build_pool(
                {"bm25": ["1", "2"]}, [], [], CORPUS, **settings
            ),
        )

    def test_random_controls_stop_when_the_corpus_runs_out(self):
        settings = dict(SETTINGS, random_controls=50)
        pool = build_pool({}, [], [], CORPUS, **settings)

        self.assertEqual(sorted(pool_ids(pool)), sorted(CORPUS))

    def test_pool_is_sorted_by_string_movie_id(self):
        settings = dict(SETTINGS, depth=3)

        pool = build_pool(
            {"bm25": ["2", "10", "1"]},
            [],
            [],
            CORPUS,
            **settings,
        )

        self.assertEqual(pool_ids(pool), ["1", "10", "2"])

    def test_unknown_movie_ids_are_rejected(self):
        cases = [
            {
                "ranked_runs": {"bm25": ["99"]},
                "boolean_results": [],
                "manual": [],
            },
            {
                "ranked_runs": {},
                "boolean_results": ["99"],
                "manual": [],
            },
            {
                "ranked_runs": {},
                "boolean_results": [],
                "manual": ["99"],
            },
        ]

        for kwargs in cases:
            with self.subTest(
                **{key: str(value) for key, value in kwargs.items()}
            ):
                with self.assertRaises(ValueError):
                    build_pool(corpus_ids=CORPUS, **kwargs, **SETTINGS)

    def test_invalid_settings_are_rejected(self):
        changes = [
            {"depth": 0},
            {"boolean_cap": 0},
            {"random_controls": -1},
            {"depth": 1.5},
        ]

        for change in changes:
            with self.subTest(change=change):
                settings = dict(SETTINGS, **change)

                with self.assertRaises(ValueError):
                    build_pool({}, [], [], CORPUS, **settings)

        # Reserved names cannot be used for ranked methods.
        with self.assertRaises(ValueError):
            build_pool({"manual": ["1"]}, [], [], CORPUS, **SETTINGS)

    def test_fixture_ids_match_the_shared_fixture(self):
        with FIXTURE_PATH.open(encoding="utf-8") as fixture:
            ids = [
                json.loads(line)["movie_id"]
                for line in fixture
                if line.strip()
            ]

        self.assertEqual(sorted(ids), sorted(CORPUS))


if __name__ == "__main__":
    unittest.main()
