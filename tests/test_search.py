"""Tests for the shared search() entry point, on the fixture index."""

import json
import unittest
from pathlib import Path

from movie_search import bm25, tfidf
from movie_search.boolean import BooleanSyntaxError
from movie_search.indexing import build_index
from movie_search.preprocessing import preprocess
from movie_search.search import DISPLAY_FIELDS, UnsupportedMethodError, search

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"
QUERY = "space exploration and survival"


class SearchTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with FIXTURE_PATH.open(encoding="utf-8") as fixture:
            records = [json.loads(line) for line in fixture if line.strip()]

        cls.index = build_index(records, corpus_id="fixture")

    def test_bm25_results_follow_the_scorer_and_contract(self):
        results = search(QUERY, "bm25", 5, self.index)
        expected = bm25.rank_bm25(preprocess(QUERY), self.index.postings, self.index.document_lengths, 5)

        self.assertEqual([(r["movie_id"], r["score"]) for r in results], expected)
        self.assertEqual(set(results[0]), set(DISPLAY_FIELDS) | {"score"})
        self.assertEqual(results[0]["title"], "Home Among the Stars")

    def test_tfidf_results_follow_the_scorer(self):
        norms = tfidf.document_norms(self.index.postings, self.index.num_documents)
        results = search(QUERY, "tfidf", 5, self.index)
        expected = tfidf.rank_tfidf(preprocess(QUERY), self.index.postings, norms, self.index.num_documents, 5)

        self.assertEqual([(r["movie_id"], r["score"]) for r in results], expected)
        self.assertTrue(all(r["score"] > 0 for r in results))

    def test_boolean_results_have_no_score(self):
        results = search("space AND (crew OR survival)", "boolean", 10, self.index)

        self.assertEqual([r["movie_id"] for r in results], ["1", "3", "4"])
        self.assertTrue(all(set(r) == set(DISPLAY_FIELDS) for r in results))

    def test_limit_is_applied_after_ordering(self):
        self.assertEqual(
            search(QUERY, "bm25", 2, self.index),
            search(QUERY, "bm25", 10, self.index)[:2],
        )
        self.assertEqual(len(search("space AND (crew OR survival)", "boolean", 2, self.index)), 2)

    def test_bm25_parameters_are_passed_on(self):
        default = search(QUERY, "bm25", 5, self.index)
        changed = search(QUERY, "bm25", 5, self.index, k1=2.0, b=0.0)

        self.assertNotEqual([r["score"] for r in default], [r["score"] for r in changed])

    def test_empty_and_tokenless_queries_return_nothing(self):
        for method in ("boolean", "tfidf", "bm25"):
            with self.subTest(method=method):
                self.assertEqual(search("", method, 5, self.index), [])
                self.assertEqual(search("   ", method, 5, self.index), [])

        self.assertEqual(search("!!! ...", "bm25", 5, self.index), [])
        self.assertEqual(search("!!! ...", "tfidf", 5, self.index), [])

    def test_no_match_returns_an_empty_list(self):
        for method in ("boolean", "tfidf", "bm25"):
            with self.subTest(method=method):
                self.assertEqual(search("dragon", method, 5, self.index), [])

    def test_errors_are_distinct(self):
        with self.assertRaises(UnsupportedMethodError):
            search("space", "hybrid", 5, self.index)
        with self.assertRaisesRegex(ValueError, "loaded DenseIndex"):
            search("space", "dense", 5, self.index)

        with self.assertRaises(BooleanSyntaxError):
            search("space crew", "boolean", 5, self.index)  # implicit operator

        self.assertFalse(issubclass(UnsupportedMethodError, BooleanSyntaxError))

        for bad in (0, -1, 2.5, True):
            with self.subTest(limit=bad):
                with self.assertRaises(ValueError):
                    search("space", "bm25", bad, self.index)

    def test_results_are_copies_of_the_records(self):
        result = search(QUERY, "bm25", 1, self.index)[0]
        original_title = result["title"]
        result["genres"].append("changed")
        result["title"] = "changed"

        record = self.index.records[result["movie_id"]]
        self.assertNotIn("changed", record["genres"])
        self.assertEqual(record["title"], original_title)

    def test_character_search_in_all_methods(self):
        for method, query in (("boolean", "Elara AND Voss"), ("tfidf", "Elara Voss"), ("bm25", "Elara Voss")):
            with self.subTest(method=method):
                results = search(query, method, 15, self.index)
                self.assertEqual(results[0]["movie_id"], "1")
                self.assertIn("Commander Elara Voss", results[0]["character_names"])
                results[0]["character_names"].append("changed")
                self.assertNotIn("changed", self.index.records["1"]["character_names"])
                if method == "boolean":
                    self.assertEqual(len(results), 1)
                else:
                    self.assertEqual({record["movie_id"] for record in results}, {"1", "2", "4"})

        self.assertEqual([r["movie_id"] for r in search("Voss", "boolean", 15, self.index)], ["1", "2"])
        self.assertEqual(search("Vossl", "boolean", 15, self.index), [])


if __name__ == "__main__":
    unittest.main()
