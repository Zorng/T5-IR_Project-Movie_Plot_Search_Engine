"""Tests for writing and reading retrieval run files (fixture index)."""

import json
import tempfile
import unittest
from pathlib import Path

from movie_search import bm25
from movie_search.indexing import build_index
from movie_search.runs import RUN_HEADER, ranked_runs, read_run, write_run

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"
QUERIES = {"q01": "space exploration and survival", "q02": "a lost cat", "q03": "dragon"}


class RankedRunsTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with FIXTURE_PATH.open(encoding="utf-8") as fixture:
            records = [json.loads(line) for line in fixture if line.strip()]

        cls.index = build_index(records, corpus_id="fixture")
        cls.runs = ranked_runs(cls.index, QUERIES, limit=5)

    def test_both_methods_rank_every_query(self):
        self.assertEqual(set(self.runs), {"tfidf", "bm25"})

        for run in self.runs.values():
            self.assertEqual(set(run), set(QUERIES))
            self.assertLessEqual(max(len(results) for results in run.values()), 5)

        self.assertEqual(self.runs["bm25"]["q01"][0][0], "14")  # Home Among the Stars
        self.assertEqual(self.runs["bm25"]["q03"], [])  # no movie mentions a dragon

    def test_bm25_parameters_are_passed_on(self):
        other = ranked_runs(self.index, QUERIES, limit=5, k1=2.0, b=0.0)

        self.assertEqual(other["tfidf"], self.runs["tfidf"])
        self.assertNotEqual(other["bm25"]["q01"], self.runs["bm25"]["q01"])
        self.assertEqual(
            other["bm25"]["q01"],
            bm25.rank_bm25(
                ["space", "exploration", "and", "survival"],
                self.index.postings, self.index.document_lengths, 5, k1=2.0, b=0.0,
            ),
        )


class RunFileTest(unittest.TestCase):

    def test_round_trip_keeps_order_ids_and_full_precision(self):
        path = Path(tempfile.mkdtemp()) / "bm25.csv"
        run = {"q02": [("10", 0.123456789012345678)], "q01": [("3", 2.5), ("1", 1.25)]}

        write_run(run, path)

        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], ",".join(RUN_HEADER))
        self.assertEqual(lines[1:3], ["q01,3,1,2.5", "q01,1,2,1.25"])
        self.assertEqual(read_run(path), {"q01": [("3", 2.5), ("1", 1.25)], "q02": [("10", 0.123456789012345678)]})

    def test_new_queries_are_added_and_existing_ones_protected(self):
        path = Path(tempfile.mkdtemp()) / "tfidf.csv"
        write_run({"q01": [("1", 1.0)]}, path)
        write_run({"q11": [("2", 2.0)]}, path)

        self.assertEqual(set(read_run(path)), {"q01", "q11"})

        with self.assertRaises(ValueError):
            write_run({"q01": [("5", 5.0)]}, path)

        write_run({"q01": [("5", 5.0)]}, path, replace=True)
        self.assertEqual(read_run(path)["q01"], [("5", 5.0)])

    def test_query_with_no_results_has_no_rows(self):
        path = Path(tempfile.mkdtemp()) / "bm25.csv"
        write_run({"q01": [], "q02": [("7", 1.0)]}, path)

        self.assertEqual(read_run(path), {"q02": [("7", 1.0)]})


if __name__ == "__main__":
    unittest.main()
