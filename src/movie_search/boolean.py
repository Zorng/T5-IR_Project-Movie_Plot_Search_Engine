"""Boolean retrieval over the inverted index.

Postings lists are sorted movie IDs (strings, ascending), so AND, OR and NOT
are computed with the merge algorithm: one pass over each list.

Query syntax: terms joined by uppercase ``AND``, ``OR``, ``NOT`` and
parentheses. Precedence is NOT > AND > OR. Each term must preprocess to
exactly one token.
"""

import re

from movie_search.indexing import SearchIndex
from movie_search.preprocessing import DEFAULT_CONFIG, PreprocessConfig, preprocess

OPERATORS = {"AND", "OR", "NOT"}
QUERY_PIECE = re.compile(r"\(|\)|[^\s()]+")


class BooleanSyntaxError(ValueError):
    """The Boolean query is not valid."""


def intersect(first: list[str], second: list[str]) -> list[str]:
    """Return the IDs in both sorted lists (AND)."""
    result = []
    i = j = 0
    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            result.append(first[i])
            i += 1
            j += 1
        elif first[i] < second[j]:
            i += 1
        else:
            j += 1
    return result


def union(first: list[str], second: list[str]) -> list[str]:
    """Return the IDs in either sorted list (OR), each once."""
    result = []
    i = j = 0
    while i < len(first) and j < len(second):
        if first[i] == second[j]:
            result.append(first[i])
            i += 1
            j += 1
        elif first[i] < second[j]:
            result.append(first[i])
            i += 1
        else:
            result.append(second[j])
            j += 1
    result.extend(first[i:])
    result.extend(second[j:])
    return result


def complement(postings: list[str], universe: list[str]) -> list[str]:
    """Return the IDs in the sorted ``universe`` that are not in ``postings`` (NOT)."""
    result = []
    j = 0
    for movie_id in universe:
        while j < len(postings) and postings[j] < movie_id:
            j += 1
        if j < len(postings) and postings[j] == movie_id:
            continue
        result.append(movie_id)
    return result


# A parsed query is a small tree of tuples:
#   ("term", token) | ("not", node) | ("and", left, right) | ("or", left, right)
Node = tuple


def parse_query(query: str, config: PreprocessConfig = DEFAULT_CONFIG) -> Node:
    """Parse a Boolean query into a tree, or raise ``BooleanSyntaxError``."""
    return _Parser(QUERY_PIECE.findall(query), config).parse()


class _Parser:
    """Recursive-descent parser: one method per precedence level."""

    def __init__(self, pieces: list[str], config: PreprocessConfig) -> None:
        self.pieces = pieces
        self.position = 0
        self.config = config

    def parse(self) -> Node:
        if not self.pieces:
            raise BooleanSyntaxError("empty query")
        node = self.parse_or()
        if self.position < len(self.pieces):
            raise BooleanSyntaxError(f"unexpected {self.pieces[self.position]!r}; missing operator?")
        return node

    def peek(self) -> str | None:
        return self.pieces[self.position] if self.position < len(self.pieces) else None

    def take(self) -> str:
        piece = self.pieces[self.position]
        self.position += 1
        return piece

    def parse_or(self) -> Node:
        node = self.parse_and()
        while self.peek() == "OR":
            self.take()
            node = ("or", node, self.parse_and())
        return node

    def parse_and(self) -> Node:
        node = self.parse_not()
        while self.peek() == "AND":
            self.take()
            node = ("and", node, self.parse_not())
        return node

    def parse_not(self) -> Node:
        if self.peek() == "NOT":
            self.take()
            return ("not", self.parse_not())
        return self.parse_operand()

    def parse_operand(self) -> Node:
        piece = self.peek()
        if piece is None:
            raise BooleanSyntaxError("missing term at end of query")
        if piece in OPERATORS or piece == ")":
            raise BooleanSyntaxError(f"missing term before {piece!r}")
        self.take()
        if piece == "(":
            node = self.parse_or()
            if self.peek() != ")":
                raise BooleanSyntaxError("missing closing parenthesis")
            self.take()
            return node
        tokens = preprocess(piece, self.config)
        if len(tokens) != 1:
            raise BooleanSyntaxError(
                f"term {piece!r} must give exactly one token, got {tokens}"
            )
        return ("term", tokens[0])


def evaluate(node: Node, index: SearchIndex) -> list[str]:
    """Compute the sorted movie IDs matching a parsed query tree."""
    kind = node[0]
    if kind == "term":
        return index.term_postings(node[1])
    if kind == "not":
        return complement(evaluate(node[1], index), index.document_ids)
    left, right = evaluate(node[1], index), evaluate(node[2], index)
    return intersect(left, right) if kind == "and" else union(left, right)


def boolean_search(query: str, index: SearchIndex, limit: int = 10) -> list[str]:
    """Return up to ``limit`` matching movie IDs in ascending order.

    An empty or whitespace-only query returns ``[]``. Raises
    ``BooleanSyntaxError`` for an invalid query and ``ValueError`` for a limit
    that is not a positive integer. Queries are preprocessed with the index's
    own configuration, so query and document terms always match.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    if not query.strip():
        return []
    return evaluate(parse_query(query, index.config), index)[:limit]
