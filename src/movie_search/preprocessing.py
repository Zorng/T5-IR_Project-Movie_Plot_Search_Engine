"""Shared text preprocessing for movie documents and search queries.

Documents and queries must go through the same functions and settings, so a
query term and a document term are compared on equal terms.
"""

import re
import unicodedata
from dataclasses import dataclass

from movie_search.corpus import MovieRecord

TEXT_FIELDS = ("title", "overview")
LIST_FIELDS = ("genres", "keywords", "top_cast", "production_companies")


def build_document(record: MovieRecord) -> str:
    """Return the searchable text of one movie record.

    Joins the title, overview, genre names, keyword names, top-cast names,
    production-company names and character names in that order, one value per
    line. Empty or whitespace-only values are skipped. The record itself is
    not modified.
    """
    values = [record[field] for field in TEXT_FIELDS]
    for field in LIST_FIELDS:
        values.extend(record[field])
    values.extend(record.get("character_names", []))
    return "\n".join(value for value in values if value.strip())


@dataclass(frozen=True)
class PreprocessConfig:
    """The preprocessing settings, saved with each index build.

    Increase ``version`` whenever a rule changes, so indexes built with the
    old rules can be detected and rebuilt. Stop-word removal and stemming are
    deliberately not implemented (see the rationale in the README).
    """

    version: int = 2
    casefold: bool = True
    strip_accents: bool = True
    keep_numbers: bool = True


DEFAULT_CONFIG = PreprocessConfig()

WORD_PATTERN = re.compile(r"[^\W_]+")  # letters or digits, any script
LETTERS_ONLY_PATTERN = re.compile(r"[^\W\d_]+")  # letters, any script


def preprocess(text: str, config: PreprocessConfig = DEFAULT_CONFIG) -> list[str]:
    """Return the normalized tokens of ``text`` in order, keeping repeats.

    Used for both documents and queries. Characters that are not part of a
    token (spaces, punctuation, hyphens, apostrophes) separate tokens.
    """
    if config.casefold:
        text = text.casefold()
    if config.strip_accents:
        text = unicodedata.normalize("NFKD", text)
        text = "".join(char for char in text if not unicodedata.combining(char))
    pattern = WORD_PATTERN if config.keep_numbers else LETTERS_ONLY_PATTERN
    return pattern.findall(text)
