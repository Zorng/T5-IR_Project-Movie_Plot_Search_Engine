
"""Tests for evaluation metrics using hand-calculated examples.

The judgments below are synthetic test data, not real movie judgments.

Judgments:
    "1": 3, "2": 0, "3": 2, "4": 1
    "5" is unjudged.

Ranking: 5, 3, 2, 1, 4

The tests cover NDCG, Precision, Recall, F1, Boolean set metrics,
and averaging results across queries.
"""

import unittest

from movie_search import evaluation as ev


JUDGMENTS = {"1": 3, "2": 0, "3": 2, "4": 1}
RANKED = ["5", "3", "2", "1", "4"]

# Movies with grade 2 or higher are relevant.
BINARY = {"relevance_threshold": 2}


class NdcgTest(unittest.TestCase):

    def test_exponential_gain_with_unjudged_as_nonrelevant(self):
        value = ev.ndcg_at_k(
            RANKED,
            JUDGMENTS,
            5,
            gain="exponential",
            unjudged="nonrelevant",
        )
        self.assertAlmostEqual(value, 0.5636640861, places=9)

    def test_exponential_gain_skipping_unjudged(self):
        value = ev.ndcg_at_k(
            RANKED,
            JUDGMENTS,
            5,
            gain="exponential",
            unjudged="skip",
        )
        self.assertAlmostEqual(value, 0.7378720384, places=9)

    def test_linear_gain(self):
        value = ev.ndcg_at_k(
            RANKED,
            JUDGMENTS,
            5,
            gain="linear",
            unjudged="nonrelevant",
        )
        self.assertAlmostEqual(value, 0.6175616866, places=9)

    def test_perfect_ranking_and_cutoff(self):
        perfect = ["1", "3", "4", "2"]

        self.assertAlmostEqual(
            ev.ndcg_at_k(
                perfect,
                JUDGMENTS,
                5,
                gain="exponential",
                unjudged="nonrelevant",
            ),
            1.0,
            places=12,
        )

        self.assertEqual(
            ev.ndcg_at_k(
                RANKED,
                JUDGMENTS,
                1,
                gain="exponential",
                unjudged="nonrelevant",
            ),
            0.0,
        )

    def test_returns_none_when_idcg_is_zero(self):
        self.assertIsNone(
            ev.ndcg_at_k(
                ["1"],
                {"1": 0, "2": 0},
                5,
                gain="linear",
                unjudged="nonrelevant",
            )
        )
        self.assertIsNone(
            ev.ndcg_at_k(
                ["1"],
                {},
                5,
                gain="linear",
                unjudged="nonrelevant",
            )
        )

    def test_empty_ranking_returns_zero(self):
        self.assertEqual(
            ev.ndcg_at_k(
                [],
                JUDGMENTS,
                5,
                gain="linear",
                unjudged="nonrelevant",
            ),
            0.0,
        )


class PrecisionRecallF1Test(unittest.TestCase):

    def test_precision_recall_and_f1_at_5(self):
        options = dict(unjudged="nonrelevant", **BINARY)

        self.assertEqual(
            ev.precision_at_k(RANKED, JUDGMENTS, 5, **options),
            0.4,
        )
        self.assertEqual(
            ev.recall_at_k(RANKED, JUDGMENTS, 5, **options),
            1.0,
        )
        self.assertAlmostEqual(
            ev.f1_at_k(RANKED, JUDGMENTS, 5, **options),
            4 / 7,
            places=12,
        )

    def test_metrics_at_2_with_different_unjudged_policies(self):
        self.assertEqual(
            ev.precision_at_k(
                RANKED, JUDGMENTS, 2,
                unjudged="nonrelevant", **BINARY,
            ),
            0.5,
        )
        self.assertEqual(
            ev.recall_at_k(
                RANKED, JUDGMENTS, 2,
                unjudged="nonrelevant", **BINARY,
            ),
            0.5,
        )
        self.assertEqual(
            ev.precision_at_k(
                RANKED, JUDGMENTS, 2,
                unjudged="skip", **BINARY,
            ),
            0.5,
        )

        self.assertEqual(
            ev.recall_at_k(
                RANKED, JUDGMENTS, 3,
                unjudged="skip", **BINARY,
            ),
            1.0,
        )
        self.assertEqual(
            ev.recall_at_k(
                RANKED, JUDGMENTS, 3,
                unjudged="nonrelevant", **BINARY,
            ),
            0.5,
        )

    def test_precision_uses_k_as_denominator(self):
        self.assertEqual(
            ev.precision_at_k(
                ["1"],
                JUDGMENTS,
                5,
                unjudged="nonrelevant",
                **BINARY,
            ),
            0.2,
        )

    def test_relevance_threshold_changes_results(self):
        self.assertEqual(
            ev.precision_at_k(
                RANKED,
                JUDGMENTS,
                5,
                relevance_threshold=1,
                unjudged="nonrelevant",
            ),
            0.6,
        )

    def test_no_relevant_movies(self):
        judgments = {"1": 0, "2": 1}
        options = dict(unjudged="nonrelevant", **BINARY)

        self.assertEqual(
            ev.precision_at_k(["1", "2"], judgments, 5, **options),
            0.0,
        )
        self.assertIsNone(
            ev.recall_at_k(["1", "2"], judgments, 5, **options)
        )
        self.assertIsNone(
            ev.f1_at_k(["1", "2"], judgments, 5, **options)
        )

    def test_no_relevant_results_gives_zero_f1(self):
        self.assertEqual(
            ev.f1_at_k(
                ["2", "4"],
                JUDGMENTS,
                5,
                unjudged="nonrelevant",
                **BINARY,
            ),
            0.0,
        )


class SetMetricsTest(unittest.TestCase):

    def test_boolean_set_with_unjudged_as_nonrelevant(self):
        result = ev.set_metrics(
            {"1", "2", "5"},
            JUDGMENTS,
            unjudged="nonrelevant",
            **BINARY,
        )

        self.assertAlmostEqual(result.precision, 1 / 3, places=12)
        self.assertEqual(result.recall, 0.5)
        self.assertAlmostEqual(result.f1, 0.4, places=12)

    def test_boolean_set_skipping_unjudged(self):
        result = ev.set_metrics(
            {"1", "2", "5"},
            JUDGMENTS,
            unjudged="skip",
            **BINARY,
        )

        self.assertEqual(
            (result.precision, result.recall, result.f1),
            (0.5, 0.5, 0.5),
        )

    def test_set_order_does_not_change_results(self):
        first = ev.set_metrics(
            ["5", "1", "2"],
            JUDGMENTS,
            unjudged="nonrelevant",
            **BINARY,
        )
        second = ev.set_metrics(
            ["2", "1", "5"],
            JUDGMENTS,
            unjudged="nonrelevant",
            **BINARY,
        )

        self.assertEqual(first, second)

    def test_empty_result_set(self):
        result = ev.set_metrics(
            [],
            JUDGMENTS,
            unjudged="nonrelevant",
            **BINARY,
        )

        self.assertEqual(
            (result.precision, result.recall, result.f1),
            (None, 0.0, 0.0),
        )

    def test_query_without_relevant_movies(self):
        result = ev.set_metrics(
            {"2"},
            {"2": 0},
            unjudged="nonrelevant",
            **BINARY,
        )

        self.assertEqual(
            (result.precision, result.recall, result.f1),
            (0.0, None, None),
        )


class MeanOverQueriesTest(unittest.TestCase):

    VALUES = {"q1": 0.5, "q2": None, "q3": 1.0}

    def test_excludes_undefined_values(self):
        result = ev.mean_over_queries(
            self.VALUES,
            undefined="exclude",
        )
        self.assertEqual(result, ev.MeanResult(0.75, 2, 1))

    def test_counts_undefined_values_as_zero(self):
        result = ev.mean_over_queries(
            self.VALUES,
            undefined="zero",
        )
        self.assertEqual(result, ev.MeanResult(0.5, 3, 1))

    def test_returns_none_when_nothing_can_be_averaged(self):
        result = ev.mean_over_queries(
            {"q1": None},
            undefined="exclude",
        )
        self.assertEqual(result, ev.MeanResult(None, 0, 1))


class ValidationTest(unittest.TestCase):

    def test_evaluation_policies_are_required(self):
        with self.assertRaises(TypeError):
            ev.ndcg_at_k(RANKED, JUDGMENTS, 5)

        with self.assertRaises(TypeError):
            ev.precision_at_k(RANKED, JUDGMENTS, 5)

        with self.assertRaises(TypeError):
            ev.mean_over_queries({"q1": 1.0})

    def test_rejects_invalid_inputs(self):
        cases = [
            lambda: ev.ndcg_at_k(
                RANKED, JUDGMENTS, 0,
                gain="linear", unjudged="skip",
            ),
            lambda: ev.ndcg_at_k(
                RANKED, JUDGMENTS, 5,
                gain="squared", unjudged="skip",
            ),
            lambda: ev.ndcg_at_k(
                RANKED, JUDGMENTS, 5,
                gain="linear", unjudged="ignore",
            ),
            lambda: ev.ndcg_at_k(
                ["1", "1"], JUDGMENTS, 5,
                gain="linear", unjudged="skip",
            ),
            lambda: ev.ndcg_at_k(
                RANKED, {"1": -1}, 5,
                gain="linear", unjudged="skip",
            ),
            lambda: ev.precision_at_k(
                RANKED, JUDGMENTS, 5,
                relevance_threshold=0, unjudged="skip",
            ),
            lambda: ev.mean_over_queries({}, undefined="drop"),
        ]

        for number, case in enumerate(cases):
            with self.subTest(case=number):
                with self.assertRaises(ValueError):
                    case()

    def test_rejects_non_string_movie_ids(self):
        with self.assertRaises(TypeError):
            ev.ndcg_at_k(
                ["1"],
                {1: 3},
                5,
                gain="linear",
                unjudged="skip",
            )


if __name__ == "__main__":
    unittest.main()
