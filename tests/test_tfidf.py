
"""Tests for TF-IDF and cosine similarity using a small mock corpus.

The expected scores are calculated by hand.

SMALL_CORPUS has 3 documents:
    "1": crew home space
    "2": family ocean home
    "3": space pilot rescue crew space

Document frequency:
    df = 2: crew, home, space
    df = 1: family, ocean, pilot, rescue

idf(df=2) = ln(3/2)
idf(df=1) = ln(3)
"""

import math
import unittest

from mock_index import SMALL_CORPUS, build_mock_index
from movie_search import tfidf


LN_3_2 = math.log(3 / 2)
LN_3 = math.log(3)


class TfidfTest(unittest.TestCase):

    def setUp(self):
        self.postings, lengths = build_mock_index(SMALL_CORPUS)
        self.n = len(lengths)
        self.norms = tfidf.document_norms(self.postings, self.n)

    def test_idf_values(self):
        self.assertAlmostEqual(tfidf.idf(2, 3), 0.4054651081, places=9)
        self.assertAlmostEqual(tfidf.idf(1, 3), 1.0986122887, places=9)
        self.assertEqual(tfidf.idf(3, 3), 0.0)

    def test_idf_rejects_invalid_document_frequency(self):
        for df in (0, 4):
            with self.subTest(df=df):
                with self.assertRaises(ValueError):
                    tfidf.idf(df, 3)

    def test_repeated_terms_increase_weight(self):
        self.assertEqual(self.postings["space"]["3"], 2)
        self.assertAlmostEqual(
            tfidf.tf_weight(2) * LN_3_2,
            0.6865121046,
            places=9,
        )

    def test_document_norms(self):
        self.assertAlmostEqual(self.norms["1"], 0.7022861679, places=9)
        self.assertAlmostEqual(self.norms["3"], 1.7463100370, places=9)

    def test_hand_calculated_cosine_scores(self):
        scores = tfidf.tfidf_scores(
            ["space", "rescue"],
            self.postings,
            self.norms,
            self.n,
        )

        self.assertEqual(set(scores), {"1", "3"})
        self.assertAlmostEqual(scores["3"], 0.7263069287, places=9)
        self.assertAlmostEqual(scores["1"], 0.1999026539, places=9)

    def test_ranked_order_and_limit(self):
        ranked = tfidf.rank_tfidf(
            ["space", "rescue"],
            self.postings,
            self.norms,
            self.n,
            limit=1,
        )
        self.assertEqual([movie_id for movie_id, _ in ranked], ["3"])

    def test_repeating_a_single_query_term_does_not_change_scores(self):
        once = tfidf.tfidf_scores(
            ["space"], self.postings, self.norms, self.n
        )
        twice = tfidf.tfidf_scores(
            ["space", "space"], self.postings, self.norms, self.n
        )

        for movie_id in once:
            self.assertAlmostEqual(once[movie_id], twice[movie_id], places=12)

    def test_unknown_terms_and_empty_query(self):
        self.assertEqual(
            tfidf.tfidf_scores(["dragon"], self.postings, self.norms, self.n),
            {},
        )
        self.assertEqual(
            tfidf.tfidf_scores([], self.postings, self.norms, self.n),
            {},
        )
        self.assertEqual(
            tfidf.rank_tfidf([], self.postings, self.norms, self.n, limit=5),
            [],
        )

    def test_zero_norm_query_and_document(self):
        postings, lengths = build_mock_index({
            "a": ["film", "night"],
            "b": ["film"],
        })
        norms = tfidf.document_norms(postings, len(lengths))

        self.assertEqual(norms["b"], 0.0)

        scores = tfidf.tfidf_scores(
            ["film"], postings, norms, len(lengths)
        )
        self.assertEqual(scores, {})

        scores = tfidf.tfidf_scores(
            ["film", "night"], postings, norms, len(lengths)
        )
        self.assertEqual(set(scores), {"a"})
        self.assertAlmostEqual(scores["a"], 1.0, places=12)

    def test_equal_scores_use_string_id_order(self):
        postings, lengths = build_mock_index({
            "2": ["cat"],
            "10": ["cat"],
            "3": ["dog"],
        })
        norms = tfidf.document_norms(postings, len(lengths))

        ranked = tfidf.rank_tfidf(
            ["cat"], postings, norms, len(lengths), limit=10
        )

        self.assertEqual([movie_id for movie_id, _ in ranked], ["10", "2"])
        self.assertEqual(ranked[0][1], ranked[1][1])

    def test_scoring_is_deterministic(self):
        first = tfidf.tfidf_scores(
            ["space", "crew", "home"],
            self.postings,
            self.norms,
            self.n,
        )
        second = tfidf.tfidf_scores(
            ["home", "crew", "space"],
            self.postings,
            self.norms,
            self.n,
        )

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
