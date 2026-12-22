"""Rule-based relevance labels for title, character, actor and company needs (#25).

For these identity needs, relevance is mostly decided by the credited fields of
a movie record: is the actor credited, is the character credited, is the
company credited, does the title name the series. A rule gives grade 3 when the
record confirms the need exactly and grade 0 when the record has no matching
name at all. Everything in between (a longer credited label that contains the
name, a shared surname, a company that shares part of the name, a name found
only in the overview) is returned as "review": a person decides those cases
with the rubric in data/judgments/protocol.md.

Rules see only the fields of the processed record. They do not use any
retrieval rank or score.
"""

from __future__ import annotations

import re
import unicodedata

NEED_TYPES = ("title", "character", "actor", "company")
REVIEW = "review"

FIELDS = {
    "character": "character_names",
    "actor": "top_cast",
    "company": "production_companies",
}


def normalize(text: str) -> list[str]:
    """Casefold, strip accents and split on anything that is not a letter or digit."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.findall(r"[^\W_]+", text)


def _name(text: str) -> tuple[str, ...]:
    return tuple(normalize(text))


def _contains(tokens: list[str], name: tuple[str, ...]) -> bool:
    """True when the name appears as consecutive tokens."""
    n = len(name)
    return any(tuple(tokens[i:i + n]) == name for i in range(len(tokens) - n + 1))


def _joined_contains(tokens: list[str], joined: str) -> bool:
    """True when some run of consecutive tokens, written together, equals joined.

    "spiderman" matches the title tokens ["the", "amazing", "spider", "man"],
    but "xmen" does not match ["boxmen"]: matches must start and end at token
    boundaries.
    """
    for start in range(len(tokens)):
        built = ""
        for token in tokens[start:]:
            built += token
            if built == joined:
                return True
            if not joined.startswith(built):
                break
    return False


def label(record: dict, rule: dict) -> tuple[int | str, str]:
    """Return (grade, reason): grade is 3, 0 or REVIEW."""
    kind = rule["type"]
    if kind not in NEED_TYPES:
        raise ValueError(f"unknown need type {kind!r}")
    names = [_name(n) for n in rule["names"]]

    if kind == "title":
        tokens = normalize(record["title"])
        for name in names:
            if _joined_contains(tokens, "".join(name)):
                return 3, f"title contains {' '.join(name)}"
        return 0, "title does not contain the name"

    values = record.get(FIELDS[kind]) or []
    exact = set(names) | {_name(a) for a in rule.get("aliases", [])}
    for value in values:
        if _name(value) in exact:
            return 3, f"credited as {value!r}"

    reasons = []
    for value in values:
        tokens = normalize(value)
        if kind == "company":
            # a different company that shares the distinctive name
            shared = [_name(n) for n in rule.get("shared", [])] or names
            if any(_contains(tokens, name) for name in shared):
                reasons.append(f"company {value!r} shares the name")
        elif any(_contains(tokens, name) for name in names):
            reasons.append(f"credited label {value!r} contains the name")
        elif kind == "character" and any(name[-1] in tokens for name in names):
            reasons.append(f"credited label {value!r} shares the surname")
    if kind == "character":
        overview = normalize(record.get("overview", ""))
        if any(_contains(overview, name) for name in names):
            reasons.append("the overview names the character")
    if reasons:
        return REVIEW, "; ".join(reasons)
    return 0, f"no credited {kind} matches"
