# Repeatable scripts

This folder holds thin command-line entry points that call `movie_search`. Do not duplicate retrieval algorithms here.

Use explicit input/output paths and configuration, report completion or errors clearly, and record dataset/build IDs with evaluation results.

## Scripts

| Script | Purpose |
| --- | --- |
| [`build_index.py`](build_index.py) | Build the inverted index from processed movie records and save it as a versioned build in `artifacts/` |
| [`judgments.py`](judgments.py) | Relevance-judgment workflow: pool candidates, assign judges, make and collect judging sheets, resolve disagreements, build and check `qrels.csv`, write the judgment report |

Run from the project root after installing the package (see [src/README.md](../src/README.md)):

```sh
python scripts/build_index.py                     # data/processed/movies.jsonl -> artifacts/<build_id>/
python scripts/build_index.py --help              # options: --corpus, --artifacts, --build-id
```

The command prints the build folder, corpus fingerprint, document count and term count, or `already built` if that build exists. It exits with status 1 and a message if the corpus file is missing. See [artifacts/README.md](../artifacts/README.md) for the build layout.

`judgments.py` has one subcommand per step (`find`, `pool`, `assign`, `sheets`, `collect`, `calibration`, `resolve`, `qrels`, `report`, `check`); run `python scripts/judgments.py --help` or see the [labeling runbook](../data/judgments/labeling.md). It calls [`movie_search/judgments.py`](../src/movie_search/judgments.py) and contains no judgments or metrics.

## Planned

- Prepare cleaned movie records and a cleaning summary.
- Evaluate a named configuration against a fixed query/judgment split.
