"""Build a deployment dense index from the verified lexical index's records."""

import argparse
import sys
from pathlib import Path

from movie_search.dense import build_dense_index, load_dense_index, save_dense_index
from movie_search.storage import load_index

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical-dir", type=Path, default=ROOT / "artifacts/deployment")
    parser.add_argument("--dense-dir", type=Path, default=ROOT / "artifacts/deployment-dense")
    args = parser.parse_args()
    try:
        lexical = load_index(args.lexical_dir)
        if args.dense_dir.exists():
            dense = load_dense_index(args.dense_dir, expected_corpus_id=lexical.corpus_id)
            if set(dense.movie_ids) != set(lexical.records):
                raise ValueError("Dense and lexical movie IDs differ")
            print(f"Verified dense build: {args.dense_dir} ({dense.num_documents} movies)")
        else:
            dense = build_dense_index(lexical.records.values(), lexical.corpus_id, progress=True)
            save_dense_index(dense, args.dense_dir)
            load_dense_index(args.dense_dir, expected_corpus_id=lexical.corpus_id, encoder=dense.encoder)
            print(f"Prepared dense build: {args.dense_dir} ({dense.num_documents} movies)")
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
        print(f"Dense deployment preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
