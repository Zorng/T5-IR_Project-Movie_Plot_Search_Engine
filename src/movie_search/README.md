# movie_search

This is the planned home of the core Python retrieval package. Only documentation exists here currently.

| Planned module | Responsibility |
| --- | --- |
| `preprocessing.py` | Parse and normalize searchable text consistently for documents and queries |
| `indexing.py` | Build postings, term frequencies, document frequencies, and lengths |
| `boolean.py` | AND, OR, and NOT over a documented document universe |
| `tfidf.py` | TF-IDF vectors, norms, and cosine scoring |
| `bm25.py` | BM25 scoring with explicit `k1` and `b` parameters |
| `evaluation.py` | NDCG@k, Precision@k, Recall@k, and F1@k under declared judgment rules |
| `storage.py` | Save/load versioned search artifacts and validate compatibility |
| `search.py` | Coordinate retrieval and provide a common entry point |

## Algorithm conventions

- Use stable movie IDs throughout the system.
- Preserve repeated tokens when computing term frequency and document length. Deduplicate only for postings membership and document frequency.
- Apply the same preprocessing configuration to queries and documents.
- Keep full precision during scoring; round only for presentation.
- Define behavior for empty documents, zero norms, missing terms, and empty queries.
- Sort postings consistently and make score ties deterministic.
- Explicitly state each model's formula and parameter defaults.
- Keep returned results independent of frontend formatting.

Notebooks can prototype a method, but once shared, the package becomes its single implementation. Verify it against hand-calculated examples before evaluating the full corpus.
