"""Rank one query split with TF-IDF and BM25 and save the run files for pooling.

Usage, from the project root, after building the index (scripts/build_index.py):

    python scripts/make_runs.py --split development
    python scripts/make_runs.py --split final --frozen      # only after the configuration freeze

Writes artifacts/runs/tfidf.csv and artifacts/runs/bm25.csv (query_id, movie_id,
rank, score), the format the labeling runbook's pool command reads, and records
the index build and method settings in artifacts/runs/runs_meta.json. With
--boolean-queries it also writes artifacts/runs/boolean.csv (query_id, movie_id),
the full Boolean result set of each query. With --dense it also writes
artifacts/runs/dense.csv from the saved MiniLM build (scripts/build_dense_index.py).
Run files are ignored by Git.
"""

import argparse
import csv
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from movie_search import bm25
from movie_search.boolean import evaluate, parse_query
from movie_search.corpus import sha256_file
from movie_search.runs import ranked_runs, write_run
from movie_search.storage import load_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("development", "final")


def find_build(artifacts: Path) -> Path:
    builds = [path for path in sorted(artifacts.iterdir()) if (path / "manifest.json").is_file()]

    if len(builds) != 1:
        names = [path.name for path in builds] or "none"
        raise SystemExit(f"error: expected exactly one build in {artifacts}, found {names}; pass --index")

    return builds[0]


def find_dense_build(artifacts: Path) -> Path:
    from movie_search.dense import MANIFEST

    builds = [path for path in sorted(artifacts.iterdir()) if (path / MANIFEST).is_file()]

    if len(builds) != 1:
        names = [path.name for path in builds] or "none"
        raise SystemExit(f"error: expected exactly one dense build in {artifacts}, found {names}; pass --dense <folder>")

    return builds[0]


def read_queries(path: Path, split: str) -> dict[str, str]:
    queries = {}

    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                data = json.loads(line)
                if data["split"] == split:
                    queries[data["query_id"]] = data["query"]

    return queries


def read_boolean_queries(path: Path, query_ids) -> dict[str, str]:
    """One JSON object per line with query_id and boolean_query (proposed format)."""
    expressions = {}

    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                data = json.loads(line)
                if data["query_id"] in query_ids:
                    expressions[data["query_id"]] = data["boolean_query"]

    return expressions


def write_boolean(results: dict[str, list[str]], path: Path, replace: bool) -> None:
    rows = []

    if path.exists():
        with path.open(encoding="utf-8", newline="") as file:
            rows = [row for row in csv.DictReader(file)]

    repeated = sorted({row["query_id"] for row in rows} & set(results))

    if repeated and not replace:
        raise ValueError(f"{path} already has results for {repeated}")

    rows = [row for row in rows if row["query_id"] not in results]
    rows += [{"query_id": q, "movie_id": m} for q, ids in results.items() for m in ids]
    rows.sort(key=lambda row: (row["query_id"], row["movie_id"]))

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, ["query_id", "movie_id"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--frozen", action="store_true",
                        help="confirm the configuration is frozen (required for --split final)")
    parser.add_argument("--index", type=Path, help="index build folder (default: the only build in artifacts/)")
    parser.add_argument("--queries", type=Path, default=PROJECT_ROOT / "data" / "judgments" / "queries.jsonl")
    parser.add_argument("--boolean-queries", type=Path, help="JSON lines with query_id and boolean_query")
    parser.add_argument("--dense", nargs="?", const="auto", metavar="FOLDER",
                        help="also rank with dense retrieval (default build: the only dense build in artifacts/)")
    parser.add_argument("--limit", type=int, default=100, help="results kept per query (pooling uses the top 15)")
    parser.add_argument("--k1", type=float, default=bm25.DEFAULT_K1)
    parser.add_argument("--b", type=float, default=bm25.DEFAULT_B)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "runs")
    parser.add_argument("--replace", action="store_true", help="replace results already saved for these queries")
    args = parser.parse_args()

    if args.split == "final" and not args.frozen:
        print("error: final queries are run once, after the configuration is frozen; add --frozen", file=sys.stderr)
        return 1

    build_dir = args.index or find_build(PROJECT_ROOT / "artifacts")
    index = load_index(build_dir)
    queries = read_queries(args.queries, args.split)

    runs = ranked_runs(index, queries, limit=args.limit, k1=args.k1, b=args.b)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for method, run in runs.items():
        write_run(run, args.output_dir / f"{method}.csv", replace=args.replace)

    dense_build = None

    if args.dense:
        from movie_search.dense import load_dense_index, model_settings

        dense_build = find_dense_build(PROJECT_ROOT / "artifacts") if args.dense == "auto" else Path(args.dense)
        dense = load_dense_index(dense_build, expected_corpus_id=index.corpus_id)
        runs["dense"] = {q: dense.rank(queries[q], args.limit) for q in sorted(queries)}
        write_run(runs["dense"], args.output_dir / "dense.csv", replace=args.replace)

    boolean_sizes = None

    if args.boolean_queries:
        expressions = read_boolean_queries(args.boolean_queries, queries)
        results = {q: evaluate(parse_query(text, index.config), index) for q, text in expressions.items()}
        write_boolean(results, args.output_dir / "boolean.csv", args.replace)
        boolean_sizes = {q: len(ids) for q, ids in sorted(results.items())}

    meta_path = args.output_dir / "runs_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta[args.split] = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "index_build": build_dir.name,
        "corpus_sha256": index.corpus_id,
        "preprocess_config": asdict(index.config),
        "queries_sha256": sha256_file(args.queries),
        "query_ids": sorted(queries),
        "limit": args.limit,
        "methods": {
            "tfidf": {"tf": "1 + ln(tf)", "idf": "ln(N / df)", "similarity": "cosine"},
            "bm25": {"k1": args.k1, "b": args.b, "idf": "ln(1 + (N - df + 0.5) / (df + 0.5))"},
        },
        "dense": None if dense_build is None else {"build": dense_build.name, "settings": model_settings()},
        "ties": "descending score, then ascending movie_id as a string",
        "boolean_queries_sha256": sha256_file(args.boolean_queries) if args.boolean_queries else None,
        "boolean_result_sizes": boolean_sizes,
        "frozen": args.frozen,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"runs:  {args.output_dir}  ({len(queries)} {args.split} queries, top {args.limit})")
    print(f"  index {build_dir.name}  k1 {args.k1}  b {args.b}")
    for method, run in runs.items():
        empty = [q for q, results in run.items() if not results]
        print(f"  {method}: {sum(len(r) for r in run.values())} rows" + (f", no results for {empty}" if empty else ""))
    if not args.boolean_queries:
        print("  note: no --boolean-queries given, so no boolean.csv was written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
