
import json
import unittest
from pathlib import Path

from movie_search.ranking import rank_scores, validate_limit


FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "fixtures"
    / "movies.jsonl"
)


class RankScoresTest(unittest.TestCase):

    def test_orders_by_score_descending(self):
        ranked = rank_scores(
            {"1": 0.2, "2": 0.9, "3": 0.5},
            limit=10,
        )
        self.assertEqual(
            ranked,
            [("2", 0.9), ("3", 0.5), ("1", 0.2)],
        )

    def test_ties_use_lexicographic_movie_id(self):
        ranked = rank_scores(
            {"2": 1.0, "10": 1.0, "9": 1.0},
            limit=10,
        )
        self.assertEqual(
            [movie_id for movie_id, _ in ranked],
            ["10", "2", "9"],
        )

    def test_applies_limit_after_sorting(self):
        ranked = rank_scores(
            {"a": 0.1, "b": 0.3, "c": 0.2},
            limit=2,
        )
        self.assertEqual(
            [movie_id for movie_id, _ in ranked],
            ["b", "c"],
        )

    def test_removes_zero_negative_and_nan_scores(self):
        ranked = rank_scores(
            {"a": 0.0, "b": -1.0, "c": float("nan"), "d": 0.5},
            limit=10,
        )
        self.assertEqual(ranked, [("d", 0.5)])

    def test_keeps_full_precision(self):
        ranked = rank_scores({"a": 0.123456789012345}, limit=1)
        self.assertEqual(ranked[0][1], 0.123456789012345)

    def test_empty_scores_return_empty_list(self):
        self.assertEqual(rank_scores({}, limit=5), [])

    def test_rejects_non_string_movie_ids(self):
        with self.assertRaises(TypeError):
            rank_scores({10: 1.0}, limit=5)

    def test_rejects_invalid_limits(self):
        invalid_limits = (0, -1, 1.5, "5", True, None)

        for limit in invalid_limits:
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    validate_limit(limit)

    def test_fixture_ids_use_string_order(self):
        with FIXTURE_PATH.open(encoding="utf-8") as fixture:
            ids = [
                json.loads(line)["movie_id"]
                for line in fixture
                if line.strip()
            ]

        self.assertTrue(all(isinstance(movie_id, str) for movie_id in ids))

        ranked = rank_scores(
            {movie_id: 1.0 for movie_id in ids},
            limit=len(ids),
        )

        self.assertEqual(
            [movie_id for movie_id, _ in ranked],
            sorted(ids),
        )

        self.assertLess(
            ranked.index(("10", 1.0)),
            ranked.index(("2", 1.0)),
        )


if __name__ == "__main__":
    unittest.main()
