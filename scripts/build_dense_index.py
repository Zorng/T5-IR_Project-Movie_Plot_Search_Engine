"""Build normalized MiniLM movie embeddings directly from the processed corpus."""

import argparse
import json
import sys
import time
from pathlib import Path

from movie_search.corpus import sha256_file
from movie_search.dense import VECTORS, build_dense_index, dense_build_id, load_dense_index, save_dense_index

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/processed/movies.jsonl")
    parser.add_argument("--output", type=Path, help="dense build folder (default: derived from corpus and model)")
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        corpus_id = sha256_file(args.corpus)
        output = args.output or ROOT / "artifacts" / dense_build_id(corpus_id)
        if output.exists():
            dense = load_dense_index(output, expected_corpus_id=corpus_id)
            print(f"already built: {output}")
        else:
            with args.corpus.open(encoding="utf-8") as source:
                records = [json.loads(line) for line in source if line.strip()]
            dense = build_dense_index(records, corpus_id, progress=True)
            if sha256_file(args.corpus) != corpus_id:
                raise ValueError("corpus changed during embedding preparation; rerun the build")
            save_dense_index(dense, output)
            load_dense_index(output, expected_corpus_id=corpus_id, encoder=dense.encoder)
            print(f"built: {output}")
        print(f"  movies: {dense.num_documents}, dimensions: {dense.vectors.shape[1]}")
        print(f"  vectors: {(output / VECTORS).stat().st_size / 1_000_000:.2f} MB")
        print(f"  elapsed: {time.perf_counter() - started:.2f} seconds")
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        print(f"Dense index preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
