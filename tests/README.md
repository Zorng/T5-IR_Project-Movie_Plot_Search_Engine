# Tests

Add small, meaningful correctness tests as the retrieval code is implemented. Use tiny synthetic movie records with hand-checkable expected results, rather than requiring the full dataset.

Cover repeated-term counts, document frequencies, sorted unique postings, Boolean operations (including empty lists and NOT's document universe), zero-vector cosine, BM25 parameter forwarding, deterministic ties, and `top_k` limits. Verify artifact save/load preserves retrieval results and that the API calls the same retrieval implementation as the notebooks.

Evaluation on movie queries measures relevance; it does not replace these algorithm checks. No test suite or runner is configured yet. Record the test command when the Python project is initialized.
