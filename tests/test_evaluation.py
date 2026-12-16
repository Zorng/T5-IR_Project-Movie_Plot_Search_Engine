
"""Tests for evaluation metrics using hand-calculated examples.

The judgments below are synthetic test data, not real movie judgments.

Judgments:
    "1": 3, "2": 0, "3": 2, "4": 1
    "5" is unjudged.

Ranking: 5, 3, 2, 1, 4

Relevant movies: "1" and "3" (grade 2 or higher).
Gains: grade 0 -> 0, grade 1 -> 1, grade 2 -> 3, grade 3 -> 7.
Unjudged movies are not relevant and give no gain.
"""

import unittest

from movie_search import evaluation as ev


JUDGMENTS = {"1": 3, "2": 0, "3": 2, "4": 1}
RANKED = ["5", "3", "2", "1", "4"]


class NdcgTest(unittest.TestCase):

    def test_hand_calculated_ndcg(self):
        # DCG  = 0 + 3/log2(3) + 0 + 7/log2(5) + 1/log2(6) = 5.294377
        # IDCG = 7 + 3/log2(3) + 1/log2(4) + 0             = 9.392789
        value = ev.ndcg_at_k(RANKED, JUDGMENTS, 5)

        self.assertAlmostEqual(value, 0.5636640861, places=9)

    def test_gain_is_exponential(self):
        gains = [ev.gain(grade) for grade in (0, 1, 2, 3)]

        self.assertEqual(gains, [0.0, 1.0, 3.0, 7.0])

    def test_unjudged_movies_are_not_skipped(self):
        # Movie "5" stays in the ranking but gives no gain.
        self.assertLess(ev.ndcg_at_k(RANKED, JUDGMENTS, 5), 0.7)

    def test_ideal_ranking_uses_all_judgments(self):
        # Movie "1" is not retrieved, but it is still used in the ideal ranking.
        # DCG = 3, IDCG@1 = 7.
        value = ev.ndcg_at_k(["3"], JUDGMENTS, 1)

        self.assertAlmostEqual(value, 3 / 7, places=12)

    def test_perfect_ranking_and_cutoff(self):
        perfect = ["1", "3", "4", "2"]

        self.assertAlmostEqual(
            ev.ndcg_at_k(perfect, JUDGMENTS, 5), 1.0, places=12
        )

        # The first result is unjudged, so NDCG@1 is zero.
        self.assertEqual(ev.ndcg_at_k(RANKED, JUDGMENTS, 1), 0.0)

    def test_returns_none_when_idcg_is_zero(self):
        self.assertIsNone(ev.ndcg_at_k(["1"], {"1": 0, "2": 0}, 5))
        self.assertIsNone(ev.ndcg_at_k(["1"], {}, 5))

    def test_empty_ranking_returns_zero(self):
        self.assertEqual(ev.ndcg_at_k([], JUDGMENTS, 5), 0.0)


class PrecisionRecallF1Test(unittest.TestCase):

    def test_precision_recall_and_f1_at_5(self):
        # Both relevant movies are in the top 5.
        # Precision = 2/5, Recall = 2/2, F1 = 4/7.
        self.assertEqual(ev.precision_at_k(RANKED, JUDGMENTS, 5), 0.4)
        self.assertEqual(ev.recall_at_k(RANKED, JUDGMENTS, 5), 1.0)

        self.assertAlmostEqual(
            ev.f1_at_k(RANKED, JUDGMENTS, 5), 4 / 7, places=12
        )

    def test_metrics_at_2(self):
        # Top 2 contains one relevant movie out of two results.
        self.assertEqual(ev.precision_at_k(RANKED, JUDGMENTS, 2), 0.5)
        self.assertEqual(ev.recall_at_k(RANKED, JUDGMENTS, 2), 0.5)

    def test_precision_uses_k_as_denominator(self):
        # Only 3 results are returned, but Precision@5 still divides by 5.
        self.assertEqual(
            ev.precision_at_k(["1", "3", "2"], JUDGMENTS, 5), 0.4
        )

    def test_grade_1_is_not_relevant(self):
        self.assertEqual(ev.precision_at_k(["4"], JUDGMENTS, 1), 0.0)
        self.assertEqual(ev.relevant_ids(JUDGMENTS), {"1", "3"})

    def test_relevance_threshold_changes_results(self):
        # With threshold 1, movie "4" also becomes relevant.
        value = ev.precision_at_k(
            RANKED, JUDGMENTS, 5, relevance_threshold=1
        )

        self.assertEqual(value, 0.6)

    def test_no_relevant_movies(self):
        judgments = {"1": 0, "2": 1}

        self.assertEqual(ev.precision_at_k(["1", "2"], judgments, 5), 0.0)
        self.assertIsNone(ev.recall_at_k(["1", "2"], judgments, 5))
        self.assertIsNone(ev.f1_at_k(["1", "2"], judgments, 5))

    def test_no_relevant_results_gives_zero_f1(self):
        self.assertEqual(ev.f1_at_k(["2", "4"], JUDGMENTS, 5), 0.0)


class SetMetricsTest(unittest.TestCase):

    def test_boolean_set_with_unjudged_as_nonrelevant(self):
        # Only "1" is relevant in the retrieved set.
        result = ev.set_metrics({"1", "2", "5"}, JUDGMENTS)

        self.assertAlmostEqual(result.precision, 1 / 3, places=12)
        self.assertEqual(result.recall, 0.5)
        self.assertAlmostEqual(result.f1, 0.4, places=12)

    def test_set_order_does_not_change_results(self):
        first = ev.set_metrics(["5", "1", "2"], JUDGMENTS)
        second = ev.set_metrics(["2", "1", "5"], JUDGMENTS)

        self.assertEqual(first, second)

    def test_empty_result_set(self):
        result = ev.set_metrics([], JUDGMENTS)

        # Protocol: an empty Boolean result scores 0 for all three.
        self.assertEqual(
            (result.precision, result.recall, result.f1),
            (0.0, 0.0, 0.0),
        )

    def test_query_without_relevant_movies(self):
        result = ev.set_metrics({"2"}, {"2": 0})

        self.assertEqual(
            (result.precision, result.recall, result.f1),
            (0.0, None, None),
        )


class BooleanSampleTest(unittest.TestCase):

    def test_precision_from_judged_sample(self):
        # The set has 5 movies but only "1" and "2" were judged (pool cap).
        # Precision = 1 relevant / 2 sampled = 0.5 (an estimate).
        # Recall uses the whole set: "1" and "3" found -> 2/2.
        result = ev.set_metrics(
            {"1", "2", "3", "4", "5"}, JUDGMENTS, judged_sample={"1", "2"}
        )

        self.assertEqual((result.precision, result.recall), (0.5, 1.0))
        self.assertAlmostEqual(result.f1, 2 / 3, places=12)
        self.assertTrue(result.precision_estimated)

    def test_invalid_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            ev.set_metrics({"1", "2"}, JUDGMENTS, judged_sample={"9"})

        with self.assertRaises(ValueError):
            ev.set_metrics({"1", "2"}, JUDGMENTS, judged_sample=set())


class EvaluateBooleanRunTest(unittest.TestCase):
    """qA: one hit, qB: no relevant movies (excluded), qC: empty result."""

    QRELS = {
        "qA": JUDGMENTS,
        "qB": {"7": 1},
        "qC": {"9": 2},
    }

    RUN = {
        "qA": {"1", "2", "5"},
        "qB": {"7"},
        "qC": set(),
    }

    def setUp(self):
        self.result = ev.evaluate_boolean_run(
            self.RUN, self.QRELS, ["qA", "qB", "qC"]
        )

    def test_exclusions_and_empty_results(self):
        self.assertEqual(self.result.excluded, ["qB"])
        self.assertEqual(self.result.empty_results, ["qC"])
        self.assertEqual(
            [(q.query_id, q.result_size) for q in self.result.per_query],
            [("qA", 3), ("qC", 0)],
        )

    def test_means(self):
        # qA: P = 1/3, R = 1/2, F1 = 0.4; qC: 0, 0, 0
        means = self.result.means

        self.assertAlmostEqual(means["precision"], 1 / 6, places=12)
        self.assertEqual(means["recall"], 0.25)
        self.assertAlmostEqual(means["f1"], 0.2, places=12)

    def test_judged_samples_are_used(self):
        result = ev.evaluate_boolean_run(
            {"qA": {"1", "2", "3", "4", "5"}},
            self.QRELS,
            ["qA"],
            judged_samples={"qA": {"1", "2"}},
        )

        self.assertTrue(result.per_query[0].metrics.precision_estimated)
        self.assertEqual(result.means["precision"], 0.5)

    def test_missing_query_is_an_error(self):
        with self.assertRaises(KeyError):
            ev.evaluate_boolean_run({}, self.QRELS, ["qA"])


class EvaluateRankedRunTest(unittest.TestCase):
    """Tests for evaluating multiple queries together.

    qA: Has relevant movies.
    qB: Has no relevant movies, so it is excluded.
    qC: Has one relevant movie, but the method returns nothing.
    """

    QRELS = {
        "qA": JUDGMENTS,
        "qB": {"7": 1, "8": 0},
        "qC": {"9": 2},
    }

    RUN = {
        "qA": RANKED,
        "qB": ["7", "8"],
        "qC": [],
    }

    def setUp(self):
        self.result = ev.evaluate_ranked_run(
            self.RUN, self.QRELS, ["qA", "qB", "qC"]
        )

    def test_query_without_relevant_movies_is_excluded(self):
        self.assertEqual(self.result.excluded, ["qB"])
        self.assertEqual(
            [query.query_id for query in self.result.per_query],
            ["qA", "qC"],
        )

    def test_per_query_metrics(self):
        qa = self.result.per_query[0].metrics

        self.assertAlmostEqual(qa["ndcg@5"], 0.5636640861, places=9)
        self.assertAlmostEqual(qa["ndcg@10"], 0.5636640861, places=9)
        self.assertEqual(qa["precision@5"], 0.4)
        self.assertEqual(qa["precision@10"], 0.2)
        self.assertEqual(qa["recall@10"], 1.0)
        self.assertAlmostEqual(qa["f1@10"], 1 / 3, places=12)

        qc = self.result.per_query[1].metrics

        self.assertEqual(
            qc,
            {
                "ndcg@5": 0.0,
                "ndcg@10": 0.0,
                "precision@5": 0.0,
                "precision@10": 0.0,
                "recall@10": 0.0,
                "f1@10": 0.0,
            },
        )

    def test_unweighted_means(self):
        means = self.result.means

        self.assertAlmostEqual(means["ndcg@5"], 0.2818320430, places=9)
        self.assertEqual(means["precision@5"], 0.2)
        self.assertEqual(means["precision@10"], 0.1)
        self.assertEqual(means["recall@10"], 0.5)
        self.assertAlmostEqual(means["f1@10"], 1 / 6, places=12)

    def test_few_relevant_flags(self):
        qa, qc = self.result.per_query

        self.assertEqual((qa.num_relevant, qc.num_relevant), (2, 1))
        self.assertTrue(qa.few_relevant and qc.few_relevant)

    def test_missing_query_in_run_is_an_error(self):
        with self.assertRaises(KeyError):
            ev.evaluate_ranked_run(
                {"qA": RANKED}, self.QRELS, ["qA", "qC"]
            )

    def test_query_without_any_judgments_is_excluded(self):
        result = ev.evaluate_ranked_run(
            {"qZ": ["1"]}, {}, ["qZ"]
        )

        self.assertEqual(
            (result.excluded, result.per_query, result.means),
            (["qZ"], [], {}),
        )

    def test_duplicate_query_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            ev.evaluate_ranked_run(
                self.RUN, self.QRELS, ["qA", "qA"]
            )


class CompareMethodsTest(unittest.TestCase):

    def test_wins_ties_losses_and_interval(self):
        # Differences: q1 +0.1, q2 0, q3 -0.1 -> mean 0, one of each.
        a = {"q1": 0.5, "q2": 0.7, "q3": 0.2}
        b = {"q1": 0.4, "q2": 0.7, "q3": 0.3}
        result = ev.compare_methods(a, b, resamples=2000)

        self.assertEqual((result.wins, result.ties, result.losses), (1, 1, 1))
        self.assertAlmostEqual(result.mean_difference, 0.0, places=12)
        self.assertLessEqual(result.ci_low, 0.0)
        self.assertGreaterEqual(result.ci_high, 0.0)
        self.assertGreaterEqual(result.ci_low, -0.1 - 1e-12)  # a mean cannot leave [-0.1, 0.1]
        self.assertLessEqual(result.ci_high, 0.1 + 1e-12)

    def test_same_seed_gives_the_same_interval(self):
        a = {f"q{n}": n / 10 for n in range(10)}
        b = {f"q{n}": 0.45 for n in range(10)}

        self.assertEqual(ev.compare_methods(a, b), ev.compare_methods(a, b))

    def test_constant_difference_gives_a_point_interval(self):
        a = {"q1": 0.7, "q2": 0.7}
        b = {"q1": 0.5, "q2": 0.5}
        result = ev.compare_methods(a, b, resamples=100)

        self.assertAlmostEqual(result.ci_low, 0.2, places=12)
        self.assertAlmostEqual(result.ci_high, 0.2, places=12)
        self.assertEqual(result.wins, 2)

    def test_methods_must_use_the_same_queries(self):
        with self.assertRaises(ValueError):
            ev.compare_methods({"q1": 0.5}, {"q2": 0.5})

        with self.assertRaises(ValueError):
            ev.compare_methods({}, {})

    def test_per_query_values_from_a_run(self):
        run = ev.evaluate_ranked_run({"qA": RANKED}, {"qA": JUDGMENTS}, ["qA"])

        self.assertAlmostEqual(
            ev.per_query_values(run, "ndcg@5")["qA"], 0.5636640861, places=9
        )


class ValidationTest(unittest.TestCase):

    def test_rejects_invalid_inputs(self):
        cases = [
            lambda: ev.ndcg_at_k(RANKED, JUDGMENTS, 0),
            lambda: ev.ndcg_at_k(["1", "1"], JUDGMENTS, 5),
            lambda: ev.ndcg_at_k(RANKED, {"1": -1}, 5),
            lambda: ev.ndcg_at_k(RANKED, {"1": 4}, 5),
            lambda: ev.precision_at_k(
                RANKED, JUDGMENTS, 5, relevance_threshold=0
            ),
            lambda: ev.precision_at_k(
                RANKED, JUDGMENTS, 5, relevance_threshold=4
            ),
        ]

        for number, case in enumerate(cases):
            with self.subTest(case=number):
                with self.assertRaises(ValueError):
                    case()

    def test_rejects_non_string_movie_ids(self):
        with self.assertRaises(TypeError):
            ev.ndcg_at_k(["1"], {1: 3}, 5)


if __name__ == "__main__":
    unittest.main()
