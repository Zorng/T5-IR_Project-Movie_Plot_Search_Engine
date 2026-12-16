"""Inverted index over movie documents.

The index keeps term frequencies and document lengths, so Boolean search and
the ranked methods (TF-IDF, BM25) can all read the same structure.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from movie_search.corpus import MovieRecord
from movie_search.preprocessing import DEFAULT_CONFIG, PreprocessConfig, build_document, preprocess


@dataclass
class SearchIndex:
    """An inverted index and the records it was built from.

    Movie IDs are strings and are always stored in ascending lexicographic
    order, in ``document_lengths`` and inside every postings entry.
    """

    postings: dict[str, dict[str, int]]
    document_lengths: dict[str, int]
    records: dict[str, MovieRecord]
    config: PreprocessConfig
    corpus_id: str

    @property
    def num_documents(self) -> int:
        return len(self.document_lengths)

    @property
    def document_ids(self) -> list[str]:
        """Every indexed movie ID, sorted. This is the universe for NOT."""
        return list(self.document_lengths)

    def term_postings(self, term: str) -> list[str]:
        """Sorted movie IDs that contain ``term``; empty if the term is unknown."""
        return list(self.postings.get(term, {}))

    def document_frequency(self, term: str) -> int:
        return len(self.postings.get(term, {}))


def build_index(
    records: Iterable[MovieRecord],
    corpus_id: str,
    config: PreprocessConfig = DEFAULT_CONFIG,
) -> SearchIndex:
    """Build an inverted index from movie records.

    Every record is indexed, including one whose document has no tokens (its
    length is 0). Repeated tokens raise the term frequency and the length.
    Raises ``ValueError`` for a duplicate or non-string movie ID.
    """
    by_id: dict[str, MovieRecord] = {}
    for record in records:
        movie_id = record["movie_id"]
        if not isinstance(movie_id, str):
            raise ValueError(f"movie_id must be a string, got {movie_id!r}")
        if movie_id in by_id:
            raise ValueError(f"duplicate movie_id {movie_id!r}")
        by_id[movie_id] = record

    postings: dict[str, dict[str, int]] = {}
    document_lengths: dict[str, int] = {}
    for movie_id in sorted(by_id):
        tokens = preprocess(build_document(by_id[movie_id]), config)
        document_lengths[movie_id] = len(tokens)
        for term, count in Counter(tokens).items():
            postings.setdefault(term, {})[movie_id] = count

    return SearchIndex(
        postings=dict(sorted(postings.items())),
        document_lengths=document_lengths,
        records={movie_id: by_id[movie_id] for movie_id in sorted(by_id)},
        config=config,
        corpus_id=corpus_id,
    )
