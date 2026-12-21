# movie_search

This is the home of the shared Python retrieval code. [Corpus preparation](corpus.py) validates the source CSVs and builds readable movie records. The [data guide](../../data/README.md) documents the input, schema, and reproduction steps.

| Planned module | Responsibility |
| --- | --- |
| `preprocessing.py` | Parse and normalize searchable text consistently for documents and queries |
| `indexing.py` | Build postings, term frequencies, document frequencies, and lengths |
| `boolean.py` | AND, OR, and NOT over a documented document universe |
| `tfidf.py` | TF-IDF vectors, norms, and cosine scoring |
| `bm25.py` | BM25 scoring with explicit `k1` and `b` parameters |
| `dense.py` | MiniLM sentence embeddings, exact cosine ranking and standalone dense artifacts |
| `rag.py` | BM25 evidence retrieval, model prompts, validated movie citations and generation client |
| `evaluation.py` | NDCG@k, Precision@k, Recall@k, and F1@k under declared judgment rules |
| [`judgments.py`](judgments.py) | Candidate pools, judging sheets, disagreement resolution, `qrels.csv` building and checks, judgment coverage (no retrieval metrics) |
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

## Preprocessing

[`preprocessing.py`](preprocessing.py) is implemented. Documents and queries use the same two functions:

```python
from movie_search.preprocessing import build_document, preprocess

preprocess(build_document(record))  # document tokens
preprocess("Amélie in Apollo 13")   # query tokens: ['amelie', 'in', 'apollo', '13']
```

`build_document(record)` joins the searchable fields in the order defined in the [data contract](../../data/README.md), one value per line, skipping blank values. `preprocess(text, config)` returns tokens in order and keeps repeated tokens, so term frequency and document length stay correct.

Preprocessing version 2 appends `character_names` to the searchable document. The readable labels come from all usable cast entries and use the existing tokenization settings. Older in-memory records without the character field contribute an empty character list. Reprepare the corpus and build new artifacts to search character names.

| Rule | Setting | Reason |
| --- | --- | --- |
| Lowercase with `casefold()` | `casefold=True` | "Space" and "space" are the same term. `casefold` is the Unicode-aware form of `lower()`. |
| Strip accents (`é` → `e`) | `strip_accents=True` | Users type "amelie" on English keyboards. A letters-only `[a-z]` pattern would split "Amélie" into `am`, `lie`. |
| A token is a run of letters or digits in any script | — | Non-English names stay whole. Spaces, punctuation, hyphens, apostrophes and underscores separate tokens: "Spider-Man" → `spider`, `man`; "Ocean's" → `ocean`, `s`. Queries are split the same way, so they still match. |
| Keep numbers | `keep_numbers=True` | Titles such as "2012", "Apollo 13" and "Se7en" need them. |
| No stop-word removal | — | Removing them empties queries such as "to be or not to be" and changes titles such as "The Others". BM25's IDF already gives very common words little weight. |
| No stemming | — | A simple suffix stemmer merges unrelated words and splits related ones; `cat` and `catalog` must stay distinct. The cost is that "dream" does not match "dreams"; ranked-retrieval evaluation can show whether stemming would help. |

Empty text, or text with no letters or digits, gives `[]`. Boolean operators are recognized by the Boolean parser before operands reach `preprocess`; there, `and`, `or` and `not` are ordinary tokens.

`PreprocessConfig` records these settings and a `version` (currently `1`); `DEFAULT_CONFIG` is used when no config is passed. Save the config with every index build, and increase `version` whenever a rule changes so indexes built with old rules are rejected rather than silently mismatched. Checks are in [`tests/test_preprocessing.py`](../../tests/test_preprocessing.py).

## Index and Boolean search

[`indexing.py`](indexing.py), [`boolean.py`](boolean.py) and [`storage.py`](storage.py) are implemented. [Notebook 03](../../notebook/03_retrieval.ipynb) demonstrates them on the fixture.

```python
from movie_search.boolean import boolean_search
from movie_search.indexing import build_index
from movie_search.storage import load_index, save_index

index = build_index(records, corpus_id=corpus_id)       # records: MovieRecord dicts
boolean_search("space AND NOT rescue", index, limit=10)  # sorted movie IDs
save_index(index, "artifacts/<build_id>")
index = load_index("artifacts/<build_id>", expected_corpus_id=corpus_id)
```

### Index

`build_index(records, corpus_id, config)` preprocesses each record's document and returns a `SearchIndex`:

| Field | Content |
| --- | --- |
| `postings` | `{term: {movie_id: term_frequency}}`; movie IDs in ascending string order |
| `document_lengths` | `{movie_id: token_count}` for every indexed movie, including movies with no tokens (length 0) |
| `records` | `{movie_id: MovieRecord}`, the readable records for display and RAG |
| `config`, `corpus_id` | The preprocessing settings and the corpus fingerprint the index was built from |

Helpers: `term_postings(term)` (sorted IDs, `[]` for an unknown term), `document_frequency(term)`, `document_ids` (every indexed ID, the universe for NOT) and `num_documents`. Repeated tokens raise term frequency and length; document frequency counts each movie once. Duplicate or non-string movie IDs raise `ValueError`. `postings` and `document_lengths` match the input format of the TF-IDF and BM25 functions.

### Boolean search

`boolean_search(query, index, limit=10)` returns up to `limit` matching movie IDs in ascending string order, without scores. AND, OR and NOT use the merge algorithm over sorted postings (`intersect`, `union`, `complement`); NOT complements against `index.document_ids`. Query terms are preprocessed with the index's own configuration.

- Operators are uppercase `AND`, `OR`, `NOT`, with precedence `NOT` > `AND` > `OR`; parentheses override it.
- Each term must preprocess to exactly one token: `Amélie` is valid, `Spider-Man` (two tokens) and `!!!` (none) are not.
- An empty or whitespace-only query returns `[]`; a term no movie contains matches nothing.
- Invalid syntax (implicit operators such as `space rescue`, lowercase `and`, missing terms, unbalanced or empty parentheses) raises `BooleanSyntaxError`, a `ValueError`. A limit that is not a positive integer raises `ValueError`.

### Saved builds

`save_index(index, build_dir)` writes `manifest.json`, `inverted_index.json`, `document_stats.json` and `records.json` into a new folder and refuses to overwrite an existing one. `load_index(build_dir, expected_corpus_id=None, config=DEFAULT_CONFIG)` raises `IncompatibleIndexError` when the build's format version, preprocessing configuration or corpus fingerprint does not match, or when its files disagree. See [artifacts/README.md](../../artifacts/README.md) for the layout and the build command.

Checks are in [`tests/test_indexing.py`](../../tests/test_indexing.py), [`tests/test_boolean.py`](../../tests/test_boolean.py) and [`tests/test_storage.py`](../../tests/test_storage.py).

## Relevance judgments

[`judgments.py`](judgments.py) is implemented. It supports the labeling workflow in [`data/judgments/`](../../data/judgments/protocol.md): it builds candidate pools from retrieval runs, writes judging sheets, collects the grades, applies the disagreement rules, and builds and checks `qrels.csv`. It uses only the standard library and never creates a judgment. The command-line entry point is [`scripts/judgments.py`](../../scripts/judgments.py), the steps are in the [labeling runbook](../../data/judgments/labeling.md), and the checks are in [`tests/test_judgments.py`](../../tests/test_judgments.py).

It does not compute retrieval metrics. `evaluation.py` must follow the [evaluation protocol](../../data/judgments/protocol.md):

- A movie is relevant at grade 2 or 3. Grades 0 and 1 are not relevant.
- A ranked movie with no entry in `qrels.csv` is unjudged. Score it as non-relevant, but never write it as 0 in `qrels.csv`, and report judged coverage.
- Precision@k always divides by k. NDCG@k uses gain `2^grade - 1` and an ideal ranking built from all judged movies for the query, cut to k.
- Boolean results are an unordered set and are reported separately from ranked results.

To feed pooling, save each method's results for every query as `artifacts/runs/<method>.csv` with the columns `query_id,movie_id,rank` (rank 1 is best), and the Boolean result sets as `query_id,movie_id`. Use the same `movie_id` strings as the index.

## Dense retrieval (Issue #23)

[`dense.py`](dense.py) implements the sentence-encoder approach from Lesson 8 using [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Install the optional `dense` dependencies through the project package configuration.

`build_dense_document(record)` joins the trimmed title and overview with a newline. Each movie receives one 384-dimensional `float32` vector, using the encoder's mean pooling and L2 normalization. Queries are trimmed and encoded by the same model. The model receives plain text. It truncates inputs beyond 256 word pieces. The build stores vectors in ascending string movie-ID order and includes the corresponding readable movie records, so dense search can load independently of the lexical index.

`DenseIndex.rank(query, limit)` computes cosine similarity as the dot product between unit vectors and returns at most `limit` results in descending score order, using ascending string movie ID for ties. An empty query, a query without letters or digits, or an empty corpus returns an empty list. Dense retrieval can return weakly related candidates because it ranks every movie with a valid vector. Cosine values belong to the dense ranking's own score scale.

```python
from pathlib import Path
from movie_search.corpus import sha256_file
from movie_search.dense import dense_build_id, load_dense_index
from movie_search.search import search

corpus_id = sha256_file(Path("data/processed/movies.jsonl"))
index = load_dense_index(Path("artifacts") / dense_build_id(corpus_id), expected_corpus_id=corpus_id)
results = search("ironman", "dense", 5, index)
```

The [artifact guide](../../artifacts/README.md#build-the-standalone-dense-index) documents the build, artifact checks and rebuild command. [Notebook 05](../../notebook/05_dense_retrieval.ipynb) demonstrates the embeddings and rankings. [`tests/test_dense.py`](../../tests/test_dense.py) checks the document/ID alignment, cosine ordering and artifact validation using deterministic test vectors, without downloading a model.

The model is trained primarily on English text. Vocabulary mismatch and paraphrased plot queries can benefit from sentence similarity, although exact names, joined spellings and rare terms still need evaluation. Cast, company and character metadata only affect this method when the title or overview contains the relevant information. Application integration and judged comparisons belong to Issues #24 and #25.

## RAG pipeline (Issue #9)

[`rag.py`](rag.py) implements a standalone BM25-grounded generation pipeline. It takes a question, a loaded lexical index, and a generator. It returns readable answers with stable movie-ID citations and the retrieved source records. The FastAPI application exposes this pipeline through `POST /api/answers`; see the [backend guide](../../application/backend/README.md#movie-answers-rag).

### Setup and run

Install the project package from the root with `python -m pip install -e ".[dev,notebook]"`. Prepare the corpus, then run `python scripts/build_index.py` according to the [artifact guide](../../artifacts/README.md). The generation client uses Python's standard library and a JSON-schema-capable chat-completions endpoint.

| Environment variable | Value |
| --- | --- |
| `MOVIE_RAG_API_URL` | Chat-completions endpoint, e.g. `http://127.0.0.1:8080/v1/chat/completions` |
| `MOVIE_RAG_MODEL` | Model name accepted by the endpoint, e.g. `qwen2.5-1.5b-instruct-q4_k_m` |
| `MOVIE_RAG_API_KEY` | Optional bearer token, stored in the local environment |

For local reproduction, use [llama.cpp b13563](https://github.com/ggml-org/llama.cpp/releases/tag/b13563) and the [Qwen2.5-1.5B-Instruct GGUF model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) (Apache 2.0). Download the server binary for your operating system and `qwen2.5-1.5b-instruct-q4_k_m.gguf` from that revision (approximately 1.12 GB, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`). Keep both outside the repository or in an ignored local directory.

Start the model server in its own terminal, substituting the model file path. On Windows the executable is `llama-server.exe`.

```sh
llama-server --model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf --alias qwen2.5-1.5b-instruct-q4_k_m --host 127.0.0.1 --port 8080 --ctx-size 16384 --parallel 1 --threads 6 --gpu-layers 0
```

In a second PowerShell terminal at the project root, set the environment variables and launch the notebook. Equivalently, execute the Python example below in the configured environment.

```powershell
$env:MOVIE_RAG_API_URL = 'http://127.0.0.1:8080/v1/chat/completions'
$env:MOVIE_RAG_MODEL = 'qwen2.5-1.5b-instruct-q4_k_m'
python -m jupyter lab notebook/06_rag_evaluation.ipynb
```

```python
from movie_search.rag import ChatGenerator, answer_question
from movie_search.storage import load_index

index = load_index("artifacts/corpus-539af9deb95e-pre2-fmt1")
result = answer_question("Which movie follows an astronaut stranded on Mars?",
                         index, ChatGenerator.from_environment())
print(result.answer)
```

Use your own compatible build directory if it differs. The local model requires no API key. A hosted generator can be configured using its HTTPS chat-completions endpoint, model name and optional secret key if it supports the structured JSON schema request. Hosted generation can incur costs and sends the question and source records to the configured provider.

### Pipeline settings and evaluation

- Retrieval uses the top five positive BM25 scores, default `k1=1.2` and `b=0.75`, with deterministic movie-ID tie ordering.
- Context includes the readable records and stable IDs in BM25 rank order. Direct named-movie metadata queries restrict context to exact title matches within the top five with populated fields. Recognized direct awards, ratings and box-office requests abstain because those fields are absent.
- Prompt version 4 uses evidence-selected claims with a movie ID, evidence field and answer text. See `SYSTEM_PROMPT` and `CLAIM_SCHEMA` in the shared module.
- Generation settings are temperature 0, maximum 512 output tokens, structured JSON schema, a non-streaming request and a 90-second timeout. The local model uses a 16,384-token context.
- Validation checks each citation against the supplied records and allowed fields. The pipeline displays verified excerpts and metadata, substitutes the original overview for an unverifiable plot paraphrase, and uses original scalar values for direct metadata lookups. It omits unverifiable list or other scalar excerpts and abstains if no evidence remains. The selected evidence can still be irrelevant to the question.

Run `python -m pytest tests/test_rag.py` for network-free checks. [Notebook 06](../../notebook/06_rag_evaluation.ipynb) records the actual model responses and their review, separate from retrieval rankings and qrels. Historical corpus coverage, BM25 vocabulary mismatch, limited context and the small model can reduce answer quality.

## Shared interface contract

These Python signatures describe the common retrieval interface. `MovieRecord` refers to the schema in [data/README.md](../../data/README.md).

```python
build_document(record: MovieRecord) -> str
preprocess(text: str, config: PreprocessConfig) -> list[str]
search(query: str, method: str, limit: int, index: SearchIndex | DenseIndex) -> list[SearchResult]
```

`build_document` combines the readable fields exactly as specified in the data contract. `preprocess` returns normalized tokens in order, retaining repetitions; documents and query operands use the same versioned configuration. The exact tokenization, stop-word, and stemming settings are decided and recorded in the preprocessing task. The index stores that configuration, the corpus/build identifier, records, and sorted postings of string movie IDs; the backend loads a compatible index once and passes it to `search`.

- Supported `method` values: `boolean`, `tfidf`, `bm25`, and `dense`. `query` is a string. TF-IDF and BM25 take free text with a `SearchIndex`; dense takes free text with a `DenseIndex`. Boolean takes explicit infix `AND`, `OR`, `NOT` and parentheses. Operators are uppercase, with precedence `NOT` > `AND` > `OR`; parentheses override precedence. A term is an unquoted operand that preprocessing must turn into exactly one token. Reject implicit operators, empty parentheses, unbalanced parentheses, missing operands, and operands producing zero or multiple tokens as invalid Boolean syntax. `NOT` complements against the IDs in the indexed corpus.
- `limit` is a positive integer, default 10 at the caller; return at most that many results. Reject invalid limits. Empty or whitespace-only queries, and free-text queries with no tokens after preprocessing, return an empty list. Unsupported methods and invalid Boolean syntax raise distinct validation errors for the backend to translate into client errors; no matches returns an empty list.
- Every result contains `movie_id`, `title`, `overview`, `genres`, `production_companies`, `producers`, `top_cast`, `character_names`, and `budget` copied from its record. Ranked results also contain a numeric `score`; Boolean results omit `score`. TF-IDF and BM25 return positive-scoring matches only. Rank by descending full-precision score, then ascending lexicographic `movie_id`; Boolean results use ascending lexicographic `movie_id`. Apply the limit after ordering. Keep full precision internally and round only in the display layer.

Illustrative search and output, using the synthetic data record in the data contract. The score is a made-up example of response shape, not a measured result:

```python
search("space travel", method="bm25", limit=5, index=index)
# [{"movie_id": "123", "title": "Beyond the Stars",
#   "overview": "A crew searches for a new home in space.",
#   "genres": ["Science Fiction"],
#   "production_companies": ["Example Pictures"], "producers": ["Alex Lee"],
#   "top_cast": ["Sam Kim"], "character_names": ["Commander Elara Voss", "Niko / The Navigator"],
#   "budget": 1000000,
#   "score": 1.23456789}]

search("space AND travel", method="boolean", limit=5, index=index)
# Same display fields and movie ID for a match, without a score.
```

These examples assume the configured preprocessing preserves `space` and `travel` and the corresponding documents are present. The backend can serialize these records for the frontend and RAG; evaluation joins their IDs to qrels and uses the ranked order without rounding scores. Define and verify scoring formulas, default parameters, and index compatibility in their implementation tasks.


## Ranked retrieval and metrics (issue #6, in progress)

The files `ranking.py`, `tfidf.py`, `bm25.py`, `evaluation.py`, and `runs.py` contain the ranking, evaluation, and run-file functions. They are tested using hand-calculated examples.

The lexical scorers take tokens from the shared `preprocess()` and read the shared index directly (`index.postings`, `index.document_lengths`, `index.num_documents`); `tests/test_ranked_index.py` checks this on the fixture. `search.py` implements the shared `search(query, method, limit, index)` contract above: results copy the record's display fields, ranked results add the full-precision `score`, an unsupported method raises `UnsupportedMethodError` and invalid Boolean syntax raises `BooleanSyntaxError` (both `ValueError`s). BM25's `k1` and `b` can be passed as keyword arguments. TF-IDF document norms are computed once per loaded index and reused.

**Inputs**

The scoring functions take query tokens and index statistics as input. They do not tokenize the query themselves; use `preprocess(query)` first.

- `postings`: `{term: {movie_id: term_frequency}}`
- `document_lengths` (BM25): `{movie_id: token_count}` for every indexed movie, including empty documents.
- `num_documents` and precomputed `document_norms` (TF-IDF).

TF-IDF document norms are not stored in the index build. Compute them once after loading: `tfidf.document_norms(index.postings, index.num_documents)`.

**TF-IDF with cosine similarity**

Uses natural logarithms and the same weighting for documents and queries:

- `idf = ln(N/df)`
- `weight = (1 + ln(tf)) * idf`

The final score is cosine similarity between the query and document vectors.

Unknown query terms are ignored. Terms that appear in every document have an IDF of 0. If the query vector has no weight, no results are returned. Documents with zero-length vectors are also skipped.

**BM25**

Uses the following IDF formula:

`idf = ln(1 + (N - df + 0.5)/(df + 0.5))`

For each query term, its score contribution is:

`idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * document_length/average_length))`

`k1 = 1.2` and `b = 0.75` are starting values, not agreed settings. They can be changed when calling the function. Following the [evaluation protocol](../../data/judgments/protocol.md), they are tuned on the development queries only, by NDCG@5, and frozen before any final run.

**Ranking**

Both methods:
- Return only results with positive scores.
- Keep the original score precision.
- Sort by score from highest to lowest.
- Use `movie_id` in ascending order when scores are tied.
- Apply the result limit after sorting.

**Evaluation metrics**

`evaluation.py` follows the rules confirmed for the evaluation design (#4):

- Grades are 0–3. A movie is relevant at grade 2 or higher; grade 1 is marginal.
- Unjudged movies are never skipped. When scoring, they count as not relevant and add no gain.
- NDCG uses the gain `2^grade − 1` and the discount `log2(rank + 1)`. The ideal ranking uses all judged movies for the query, including ones the method did not retrieve.
- Precision@k always divides by k.
- A query with no relevant movies is left out of every metric, and its ID is listed.

`evaluate_ranked_run(run, qrels, query_ids)` scores one method over a list of queries. It returns per-query NDCG@5/@10, Precision@5/@10, Recall@10 and F1@10, the unweighted means, the excluded queries, and a flag for queries with fewer than 3 relevant movies. Recall is recall against the judged pool. `evaluate_boolean_run` scores Boolean result sets separately with `set_metrics`: an empty result scores 0 for precision, recall and F1 and is listed, and for a set larger than the pool cap, precision is estimated from the judged sample (marked as an estimate).

For the primary comparison, `compare_methods(a, b)` gives the paired bootstrap 95% interval of the mean per-query difference (10,000 resamples, seed 0) and win/tie/loss counts; `per_query_values(run, "ndcg@5")` extracts its input.

Pooling, judged coverage (`judged@10`) and the development/final overlap check belong to the labeling workflow (#7), not to this module.

**Run files**

`runs.py` ranks many queries with TF-IDF and BM25 on a loaded index (`ranked_runs`) and reads and writes run files (`query_id,movie_id,rank,score`, with full-precision scores). The labeling workflow (#7) builds candidate pools from these files, and the evaluation reads them back. `scripts/make_runs.py` writes them for one query split (see [scripts/README.md](../../scripts/README.md)).

**Running the tests**

Install the package as described in [src/README.md](../README.md), then run from the project root:

```bash
python -m pytest
```
