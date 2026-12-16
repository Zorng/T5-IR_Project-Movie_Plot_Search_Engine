
"""TF-IDF weighting with cosine similarity.

IDF = ln(N / df)
TF weight = 1 + ln(tf)
Cosine similarity = dot product / (query norm * document norm)
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from movie_search.ranking import rank_scores

Postings = Mapping[str, Mapping[str, int]]


def idf(document_frequency: int, num_documents: int) -> float:
    """Calculate inverse document frequency."""
    if document_frequency < 1 or document_frequency > num_documents:
        raise ValueError("Invalid document frequency")

    return math.log(num_documents / document_frequency)


def tf_weight(term_frequency: int) -> float:
    """Calculate the term frequency weight."""
    if term_frequency < 0:
        raise ValueError("Term frequency cannot be negative")

    if term_frequency == 0:
        return 0.0

    return 1.0 + math.log(term_frequency)


def document_norms(postings: Postings, num_documents: int) -> dict[str, float]:
    """Calculate the TF-IDF vector length for each document."""
    squared = {}

    for term in sorted(postings):
        term_idf = idf(len(postings[term]), num_documents)

        for movie_id, term_frequency in postings[term].items():
            weight = tf_weight(term_frequency) * term_idf

            if movie_id not in squared:
                squared[movie_id] = 0.0

            squared[movie_id] += weight * weight

    norms = {}

    for movie_id, value in squared.items():
        norms[movie_id] = math.sqrt(value)

    return norms


def query_weights(
    query_tokens: Sequence[str],
    postings: Postings,
    num_documents: int,
) -> dict[str, float]:
    """Calculate TF-IDF weights for the query."""
    weights = {}
    term_counts = Counter(query_tokens)

    for term, frequency in sorted(term_counts.items()):
        if term in postings:
            term_idf = idf(len(postings[term]), num_documents)
            weights[term] = tf_weight(frequency) * term_idf

    return weights


def tfidf_scores(
    query_tokens: Sequence[str],
    postings: Postings,
    norms: Mapping[str, float],
    num_documents: int,
) -> dict[str, float]:
    """Calculate cosine similarity between the query and documents."""
    weights = query_weights(query_tokens, postings, num_documents)

    query_length = 0.0

    for weight in weights.values():
        query_length += weight * weight

    query_norm = math.sqrt(query_length)

    if query_norm == 0.0:
        return {}

    dot_products = {}

    for term, query_weight in weights.items():
        term_idf = idf(len(postings[term]), num_documents)

        for movie_id, frequency in postings[term].items():
            document_weight = tf_weight(frequency) * term_idf

            if movie_id not in dot_products:
                dot_products[movie_id] = 0.0

            dot_products[movie_id] += query_weight * document_weight

    scores = {}

    for movie_id, dot_product in dot_products.items():
        document_norm = norms[movie_id]

        if document_norm > 0.0:
            scores[movie_id] = dot_product / (document_norm * query_norm)

    return scores


def rank_tfidf(
    query_tokens: Sequence[str],
    postings: Postings,
    norms: Mapping[str, float],
    num_documents: int,
    limit: int,
) -> list[tuple[str, float]]:
    """Return TF-IDF results in ranked order."""
    scores = tfidf_scores(query_tokens, postings, norms, num_documents)

    return rank_scores(scores, limit)
