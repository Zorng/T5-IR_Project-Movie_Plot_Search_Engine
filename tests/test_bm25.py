
"""Tests for BM25 using a small mock corpus.

The corpus has 3 documents with lengths 3, 3, and 5.
Average document length = 11/3.

With k1 = 1.2 and b = 0.75:
    idf(df=2) = ln(1.6)
    idf(df=1) = ln(2.6667)
"""

import math
import unittest

from mock_index import SMALL_CORPUS, build_mock_index
from movie_search import bm25


class Bm25Test(unittest.TestCase):

    def setUp(self):
        self.postings, self.lengths = build_mock_index(SMALL_CORPUS)

    def test_idf_values(self):
        self.assertAlmostEqual(
            bm25.bm25_idf(2, 3),
            math.log(1.6),
            places=12,
        )
        self.assertAlmostEqual(
            bm25.bm25_idf(1, 3),
            0.9808292530,
            places=9,
        )
        self.assertGreater(bm25.bm25_idf(3, 3), 0.0)

    def test_hand_calculated_scores(self):
        scores = bm25.bm25_scores(
            ["space", "rescue"],
            self.postings,
            self.lengths,
        )

        self.assertEqual(set(scores), {"1", "3"})
        self.assertAlmostEqual(scores["3"], 1.4401085799, places=9)
        self.assertAlmostEqual(scores["1"], 0.5077717780, places=9)

    def test_ranked_order_and_limit(self):
        ranked = bm25.rank_bm25(
            ["space", "rescue"],
            self.postings,
            self.lengths,
            limit=5,
        )

        self.assertEqual(
            [movie_id for movie_id, _ in ranked],
            ["3", "1"],
        )

        limited = bm25.rank_bm25(
            ["space"],
            self.postings,
            self.lengths,
            limit=1,
        )
        self.assertEqual(len(limited), 1)

    def test_custom_parameters_are_used(self):
        # With k1 = 0, term frequency does not affect the score.
        scores = bm25.bm25_scores(
            ["space", "rescue"],
            self.postings,
            self.lengths,
            k1=0.0,
            b=0.75,
        )

        self.assertAlmostEqual(
            scores["3"],
            math.log(1.6) + bm25.bm25_idf(1, 3),
            places=12,
        )
        self.assertAlmostEqual(scores["1"], math.log(1.6), places=12)

        # With b = 0, document length does not affect the score.
        postings, lengths = build_mock_index({
            "a": ["cat"],
            "b": ["cat", "x", "y", "z"],
            "c": ["dog"],
        })

        no_length = bm25.bm25_scores(
            ["cat"], postings, lengths, k1=1.2, b=0.0
        )
        self.assertEqual(no_length["a"], no_length["b"])

        with_length = bm25.bm25_scores(
            ["cat"], postings, lengths, k1=1.2, b=0.75
        )
        self.assertGreater(with_length["a"], with_length["b"])

    def test_term_frequency_saturates(self):
        postings, lengths = build_mock_index({
            "1": ["cat"],
            "2": ["cat", "cat"],
            "3": ["cat"] * 10,
            "4": ["dog"],
        })

        scores = bm25.bm25_scores(
            ["cat"], postings, lengths, b=0.0
        )

        self.assertLess(scores["1"], scores["2"])
        self.assertLess(scores["2"], scores["3"])

        maximum = bm25.bm25_idf(3, 4) * (bm25.DEFAULT_K1 + 1)
        self.assertLess(scores["3"], maximum)

    def test_repeated_query_terms_increase_score(self):
        once = bm25.bm25_scores(
            ["space"], self.postings, self.lengths
        )
        twice = bm25.bm25_scores(
            ["space", "space"], self.postings, self.lengths
        )

        self.assertAlmostEqual(twice["3"], 2 * once["3"], places=12)

    def test_invalid_parameters_are_rejected(self):
        invalid_parameters = (
            (-0.1, 0.75),
            (1.2, -0.1),
            (1.2, 1.1),
            (float("nan"), 0.75),
        )

        for k1, b in invalid_parameters:
            with self.subTest(k1=k1, b=b):
                with self.assertRaises(ValueError):
                    bm25.bm25_scores(
                        ["space"],
                        self.postings,
                        self.lengths,
                        k1=k1,
                        b=b,
                    )

    def test_unknown_terms_empty_query_and_empty_corpus(self):
        self.assertEqual(
            bm25.bm25_scores(["dragon"], self.postings, self.lengths),
            {},
        )
        self.assertEqual(
            bm25.bm25_scores([], self.postings, self.lengths),
            {},
        )
        self.assertEqual(bm25.bm25_scores(["space"], {}, {}), {})
        self.assertEqual(
            bm25.bm25_scores(["space"], {}, {"1": 0}),
            {},
        )

    def test_missing_document_length_raises_error(self):
        with self.assertRaises(KeyError):
            bm25.bm25_scores(
                ["space"],
                self.postings,
                {"1": 3, "2": 3},
            )

    def test_empty_documents_are_included_in_average_length(self):
        postings, lengths = build_mock_index({
            "1": ["cat"],
            "2": [],
            "3": ["dog"],
        })

        self.assertEqual(len(lengths), 3)

        scores = bm25.bm25_scores(
            ["cat"], postings, lengths, k1=1.2, b=0.75
        )

        expected = bm25.bm25_idf(1, 3) * 2.2 / (1 + 1.65)
        self.assertAlmostEqual(scores["1"], expected, places=12)

    def test_equal_scores_use_string_id_order(self):
        postings, lengths = build_mock_index({
            "2": ["cat"],
            "10": ["cat"],
            "3": ["dog"],
        })

        ranked = bm25.rank_bm25(
            ["cat"], postings, lengths, limit=10
        )

        self.assertEqual(
            [movie_id for movie_id, _ in ranked],
            ["10", "2"],
        )

    def test_scoring_is_deterministic(self):
        first = bm25.bm25_scores(
            ["space", "crew", "home"],
            self.postings,
            self.lengths,
        )
        second = bm25.bm25_scores(
            ["home", "crew", "space"],
            self.postings,
            self.lengths,
        )

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
