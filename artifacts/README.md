# Saved search artifacts

Artifacts are generated outputs of index building that the application can load and reuse. They avoid rebuilding indexes or recomputing document weights for every query.

## Proposed build layout

```text
artifacts/
└── <build_id>/
    ├── manifest.json
    ├── inverted_index.json
    ├── document_stats.json
    └── tfidf_vectors.json
```

- `inverted_index.json`: term-to-movie postings and the term frequencies needed for scoring.
- `document_stats.json`: document lengths, document frequencies, document count, and average document length.
- `tfidf_vectors.json`: document weights and norms, or a documented alternative sparse format.
- `manifest.json`: artifact schema version, build ID/time, dataset fingerprint, preprocessing configuration, scoring conventions, file formats, and relevant code version.

These filenames are an initial agreement; no artifacts have been built yet. JSON is easy to inspect for the baseline. Keep a consistent ID type after serialization and verify that loaded artifacts reproduce the original search results.

## Lifecycle

1. Prepare clean movie records from `data/raw/`.
2. Build artifacts from `data/processed/` using shared Python code.
3. Validate the build, then configure the backend to load it at startup.
4. Rebuild when the dataset, preprocessing, or stored representation changes.

Keep files from a build together; never mix statistics from one corpus version with postings from another. Stored scores or vectors may require rebuilding when their weighting configuration changes. BM25 parameters can usually be varied at query time when raw frequencies and lengths are available.

Generated build files are ignored by Git. Keep the build recipe and small test fixtures in source control.
