"""Build the search index from processed movie records and save it as artifacts.

Usage, from the project root:

    python scripts/build_index.py
    python scripts/build_index.py --corpus data/fixtures/movies.jsonl --artifacts /tmp/artifacts
"""

import argparse
import json
import sys
from pathlib import Path

from movie_search.corpus import sha256_file
from movie_search.indexing import build_index
from movie_search.preprocessing import DEFAULT_CONFIG
from movie_search.storage import FORMAT_VERSION, IncompatibleIndexError, load_index, save_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_build_id(corpus_id: str) -> str:
    return f"corpus-{corpus_id[:12]}-pre{DEFAULT_CONFIG.version}-fmt{FORMAT_VERSION}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--corpus",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "movies.jsonl",
        help="processed movie records, one JSON object per line",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
        help="folder that holds one subfolder per build",
    )
    parser.add_argument("--build-id", help="build folder name (default: from corpus and settings)")
    args = parser.parse_args()

    if not args.corpus.is_file():
        print(
            f"error: corpus not found: {args.corpus}\n"
            "Prepare it first (see data/README.md) or pass --corpus.",
            file=sys.stderr,
        )
        return 1

    corpus_id = sha256_file(args.corpus)
    build_dir = args.artifacts / (args.build_id or default_build_id(corpus_id))
    with args.corpus.open(encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines if line.strip()]
    if any("character_names" not in record for record in records):
        print("error: corpus lacks character_names; regenerate it with the data exploration notebook", file=sys.stderr)
        return 1
    if build_dir.exists():
        try:
            load_index(build_dir, expected_corpus_id=corpus_id)
        except (IncompatibleIndexError, FileNotFoundError) as error:
            print(f"error: {error}; use a new build ID", file=sys.stderr)
            return 1
        print(f"already built: {build_dir}")
        return 0

    index = build_index(records, corpus_id=corpus_id)
    save_index(index, build_dir)
    load_index(build_dir, expected_corpus_id=corpus_id)

    print(f"built: {build_dir}")
    print(f"  corpus:    {args.corpus} (sha256 {corpus_id[:12]}...)")
    print(f"  documents: {index.num_documents}")
    print(f"  terms:     {len(index.postings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
