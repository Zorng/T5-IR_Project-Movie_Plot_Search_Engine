# Saved search artifacts

Artifacts are generated outputs of index building that the application can load and reuse. They avoid rebuilding indexes or recomputing document weights for every query.

## Build the index

From the project root, with the package installed (see [src/README.md](../src/README.md)) and the processed corpus prepared (see [data/README.md](../data/README.md)):

```sh
python scripts/build_index.py
```

This reads `data/processed/movies.jsonl`, builds the index, saves it to `artifacts/<build_id>/`, and reloads it to check the saved files. The default build ID is `corpus-<first 12 characters of the corpus SHA-256>-pre<preprocessing version>-fmt<format version>`, so the same corpus and settings always give the same ID; running the command again reports `already built`. To try it without the full corpus:

```sh
python scripts/build_index.py --corpus data/fixtures/movies.jsonl --artifacts /tmp/artifacts
```

Load a build in Python with `movie_search.storage.load_index`.

After adding `character_names`, rerun the [corpus preparation notebook](../notebook/01_data_exploration.ipynb) before building. The build command requires this field, the new corpus fingerprint and preprocessing version 2 identify the new index, and version 1 artifacts are incompatible with the current default. If several build folders exist, use the new build's path explicitly in `scripts/make_runs.py --index`. Preserve previous run and pool provenance when preparing new evaluation results.

## Build layout

```text
artifacts/
└── <build_id>/
    ├── manifest.json
    ├── inverted_index.json
    ├── document_stats.json
    └── records.json
```

- `manifest.json`: format version, build ID, creation time (UTC), corpus fingerprint (SHA-256 of the corpus file), preprocessing configuration, document and term counts, and the data files.
- `inverted_index.json`: `{term: {movie_id: term_frequency}}`, terms and movie IDs in ascending string order.
- `document_stats.json`: document count, average document length, and `{movie_id: token_count}` for every indexed movie. Document frequency is the size of a term's postings entry.
- `records.json`: `{movie_id: record}`, the readable movie records for display and RAG.

All files are UTF-8 JSON, and movie IDs stay strings. `load_index` rejects a build whose format version, preprocessing configuration or corpus fingerprint does not match the current code and data, or whose files disagree, so a stale build fails clearly instead of returning wrong results.

TF-IDF document weights and norms (`tfidf_vectors.json`, or a documented alternative) are not part of this build yet; they belong to ranked retrieval.

## Lifecycle

1. Prepare clean movie records from `data/raw/`.
2. Build artifacts from `data/processed/` using shared Python code.
3. Validate the build, then configure the backend to load it at startup.
4. Rebuild when the dataset, preprocessing, or stored representation changes.

Keep files from a build together; never mix statistics from one corpus version with postings from another. A build folder is written once and never overwritten. Stored scores or vectors may require rebuilding when their weighting configuration changes. BM25 parameters can usually be varied at query time when raw frequencies and lengths are available.

Generated build files are ignored by Git. Keep the build recipe and small test fixtures in source control.

## Build the standalone dense index

From the project root, with the processed movie corpus already prepared:

```sh
python -m pip install -e ".[dense,dev]"
python scripts/build_dense_index.py
```

The script reads `data/processed/movies.jsonl` directly and computes its SHA-256 fingerprint. It downloads the pinned MiniLM model into the local Hugging Face cache on the first run, encodes each title and overview, and writes an immutable build of the form `artifacts/dense-<corpus SHA prefix>-minilm-<revision prefix>-text1-fmt1/`. Use `--corpus` for a different JSONL file or `--output` for a specific build folder. Running the same command again validates and reuses the existing build.

The dense artifact contains three files.

| File | Contents |
| --- | --- |
| `dense_manifest.json` | Corpus fingerprint, ordered movie IDs, model/revision, text and embedding settings, package versions and file fingerprints |
| `embeddings.npy` | One normalized 384-dimensional float32 vector per movie, in manifest ID order |
| `records.json` | The readable records in the same ID order, for use by the shared search contract |

Load with `movie_search.dense.load_dense_index` as described in the [shared code guide](../src/movie_search/README.md#dense-retrieval-issue-23). The loader validates model settings, record/vector alignment, file fingerprints and the expected corpus fingerprint when supplied. The model is loaded once for query encoding. Rebuild when the corpus, encoder revision or text construction changes. The current 4,799-movie vector matrix occupies about 7.4 MB; model weights and readable movie records require additional storage.

Keep the generated dense builds and model downloads outside version control. The default model cache is in the user's Hugging Face cache, outside the project. Use an ignored directory or an external location if customizing the cache path.
