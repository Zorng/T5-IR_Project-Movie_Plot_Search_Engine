# Tests

Add small, meaningful correctness tests as the retrieval code is implemented. Use tiny synthetic movie records with hand-checkable expected results, rather than requiring the full dataset.

Cover repeated-term counts, document frequencies, sorted unique postings, Boolean operations (including empty lists and NOT's document universe), zero-vector cosine, BM25 parameter forwarding, deterministic ties, and `top_k` limits. Verify artifact save/load preserves retrieval results and that the API calls the same retrieval implementation as the notebooks.

Evaluation on movie queries measures relevance; it does not replace these algorithm checks.

Run the tests with pytest from the project root, after installing the package as described in [src/README.md](../src/README.md):

```sh
python -m pytest
```

pytest's settings live in the root `pyproject.toml`.

For the dense retrieval checks, install the optional dependencies and run from the project root.

```sh
python -m pip install -e ".[dense,dev]"
python -m pytest tests/test_dense.py
```

These checks use deterministic vectors and require no downloaded model or full corpus.

The RAG tests use the shared movie fixture and a stub generator. Run `python -m pytest tests/test_rag.py` after installing the development extra. They check real BM25 context selection, validated citations, empty evidence, model abstention and generation failures without network calls.

## Shared movie fixture

[`data/fixtures/movies.jsonl`](../data/fixtures/movies.jsonl) contains 15 fictional processed movie records for development and small correctness checks. Load each line as JSON; `movie_id` is a string. The fixture includes repeated terms, overlapping topics, `cat` versus `catalog`, empty metadata, null values, and IDs that illustrate lexicographic ordering. It is not the Kaggle corpus or a set of relevance judgments. Add test-specific fixtures when a case needs different data.

Character examples include `Commander Elara Voss` in movie 1, `Mara Voss` in movie 2 and `Elara Vossler` in movie 4. Other records have empty character lists. The corpus checks exercise raw credits with multiple roles, duplicate labels and missing, blank or invalid character values. The search checks cover character-only retrieval, whole-token matches and ambiguous name components.
