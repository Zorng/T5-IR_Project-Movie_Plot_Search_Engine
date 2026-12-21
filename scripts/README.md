# Repeatable scripts

This folder holds thin command-line entry points that call `movie_search`. Do not duplicate retrieval algorithms here.

Use explicit input/output paths and configuration, report completion or errors clearly, and record dataset/build IDs with evaluation results.

## Scripts

| Script | Purpose |
| --- | --- |
| [`build_index.py`](build_index.py) | Build the inverted index from processed movie records and save it as a versioned build in `artifacts/` |
| [`build_dense_index.py`](build_dense_index.py) | Encode title and overview directly from the processed corpus and save a standalone MiniLM vector build |
| [`make_runs.py`](make_runs.py) | Rank one query split with TF-IDF and BM25 and save the run files used for pooling and evaluation |
| [`judgments.py`](judgments.py) | Relevance-judgment workflow: pool candidates, assign judges, make and collect judging sheets, resolve disagreements, build and check `qrels.csv`, write the judgment report |

Run from the project root after installing the package (see [src/README.md](../src/README.md)):

```sh
python scripts/build_index.py                     # data/processed/movies.jsonl -> artifacts/<build_id>/
python scripts/build_index.py --help              # options: --corpus, --artifacts, --build-id
```

The command prints the build folder, corpus fingerprint, document count and term count, or `already built` if that build exists. It exits with status 1 and a message if the corpus file is missing. See [artifacts/README.md](../artifacts/README.md) for the build layout.

`judgments.py` has one subcommand per step (`find`, `pool`, `assign`, `sheets`, `collect`, `calibration`, `resolve`, `qrels`, `report`, `check`); run `python scripts/judgments.py --help` or see the [labeling runbook](../data/judgments/labeling.md). It calls [`movie_search/judgments.py`](../src/movie_search/judgments.py) and contains no judgments or metrics.

To build dense embeddings, install the `dense` package extra, then run `python scripts/build_dense_index.py` from the project root. The [dense artifact guide](../artifacts/README.md#build-the-standalone-dense-index) describes optional arguments, model setup, saved files and compatibility. The dense build does not require a lexical index. A judged comparison and candidate-pool updates are part of Issue #25.

### Making run files

After building the index, rank one query split with both methods (BM25 `k1 = 1.2`, `b = 0.75` and the top 100 results by default):

```sh
python scripts/make_runs.py --split development
python scripts/make_runs.py --split final --frozen   # only after the configuration freeze
python scripts/make_runs.py --help                   # all options
```

This writes `artifacts/runs/tfidf.csv` and `artifacts/runs/bm25.csv` (`query_id,movie_id,rank,score`) and records the index build, corpus fingerprint and method settings per split in `artifacts/runs/runs_meta.json`. Results already saved for a query are kept unless `--replace` is given, so the development results stay when the final queries are added. The final split is refused without `--frozen`. With `--boolean-queries` (one JSON object per line with `query_id` and `boolean_query`; a proposed format until the Boolean queries are written) it also writes `artifacts/runs/boolean.csv` with each query's full Boolean result set. Run files are ignored by Git.

## Planned

- Prepare cleaned movie records and a cleaning summary.
- Evaluate a named configuration against a fixed query/judgment split.
