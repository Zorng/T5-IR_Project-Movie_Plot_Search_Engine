"""TF-IDF and BM25 on the shared index built from the fixture movies.

Checks that the ranked methods plug into the index from indexing.py and the
shared preprocessing without any adapter, and give the same results as the
test-only mock index built from the same tokens.
"""

import json
import unittest
from pathlib import Path

from mock_index import build_mock_index
from movie_search import bm25, tfidf
from movie_search.indexing import build_index
from movie_search.preprocessing import build_document, preprocess

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "movies.jsonl"
QUERIES = ["space exploration and survival", "a lost cat", "Catalog of Dreams", "dragon"]


class RankedSearchOnIndexTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with FIXTURE_PATH.open(encoding="utf-8") as fixture:
            records = [json.loads(line) for line in fixture if line.strip()]

        cls.index = build_index(records, corpus_id="fixture")
        cls.norms = tfidf.document_norms(cls.index.postings, cls.index.num_documents)

        tokens = {r["movie_id"]: preprocess(build_document(r)) for r in records}
        cls.mock_postings, cls.mock_lengths = build_mock_index(tokens)

    def test_bm25_matches_the_mock_index(self):
        for query in QUERIES:
            with self.subTest(query=query):
                tokens = preprocess(query)
                self.assertEqual(
                    bm25.rank_bm25(tokens, self.index.postings, self.index.document_lengths, limit=15),
                    bm25.rank_bm25(tokens, self.mock_postings, self.mock_lengths, limit=15),
                )

    def test_tfidf_matches_the_mock_index(self):
        mock_norms = tfidf.document_norms(self.mock_postings, len(self.mock_lengths))

        for query in QUERIES:
            with self.subTest(query=query):
                tokens = preprocess(query)
                self.assertEqual(
                    tfidf.rank_tfidf(tokens, self.index.postings, self.norms, self.index.num_documents, limit=15),
                    tfidf.rank_tfidf(tokens, self.mock_postings, mock_norms, len(self.mock_lengths), limit=15),
                )

    def test_results_are_indexed_movies(self):
        tokens = preprocess("space exploration and survival")
        ranked = bm25.rank_bm25(tokens, self.index.postings, self.index.document_lengths, limit=15)

        self.assertEqual(ranked[0][0], "14")  # Home Among the Stars with the extended fixture
        self.assertTrue(all(movie_id in self.index.records for movie_id, _ in ranked))

    def test_word_matching_nothing_gives_no_results(self):
        tokens = preprocess("dragon")
        self.assertEqual(bm25.rank_bm25(tokens, self.index.postings, self.index.document_lengths, limit=5), [])
        self.assertEqual(tfidf.rank_tfidf(tokens, self.index.postings, self.norms, self.index.num_documents, limit=5), [])


if __name__ == "__main__":
    unittest.main()
