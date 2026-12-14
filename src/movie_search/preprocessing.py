"""Shared text preprocessing for movie documents and search queries.

Documents and queries must go through the same functions and settings, so a
query term and a document term are compared on equal terms.
"""

from movie_search.corpus import MovieRecord

TEXT_FIELDS = ("title", "overview")
LIST_FIELDS = ("genres", "keywords", "top_cast", "production_companies")


def build_document(record: MovieRecord) -> str:
    """Return the searchable text of one movie record.

    Joins the title, overview, genre names, keyword names, top-cast names and
    production-company names, in that order, one value per line. Empty or
    whitespace-only values are skipped. The record itself is not modified.
    """
    values = [record[field] for field in TEXT_FIELDS]
    for field in LIST_FIELDS:
        values.extend(record[field])
    return "\n".join(value for value in values if value.strip())
