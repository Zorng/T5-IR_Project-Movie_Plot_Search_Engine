# Backend — FastAPI

The backend loads one prebuilt index at startup and exposes a comparison of TF-IDF, BM25 and dense retrieval. It calls the shared `movie_search` package; it does not build indexes during requests. Evaluation metrics are available only for eligible judged development queries; otherwise they are `null`.

## Setup and run

From the project root, in a Python 3.11+ virtual environment:

```sh
python -m pip install -e '.[backend,dense,dev]'
```

Build an index from the processed corpus using `python scripts/build_index.py`; see [data](../../data/README.md) and [artifacts](../../artifacts/README.md). For a small, fictional local example, build the shared fixture instead:

```sh
python scripts/build_index.py --corpus data/fixtures/movies.jsonl --build-id fixture
```

Set `MOVIE_SEARCH_INDEX_DIR` to the build directory and start the API from the project root. For the fixture example:

```sh
MOVIE_SEARCH_INDEX_DIR=artifacts/fixture python -m uvicorn application.backend.main:app --reload
```

The API loads this build once at startup. If the variable is missing or the build cannot be loaded, the service starts with `/health` and `/api/search` returning HTTP 503; configure a compatible build and restart. The `/docs` page lists request and response schemas. The fixture is synthetic and is not the real movie corpus.

`POST /api/search` accepts a query and limit (1–100), as described in the [application API contract](../README.md). It returns all three methods' results with scores and the fixed BM25 configuration (`k1=1.2`, `b=0.5`). Empty queries return empty result lists; an unmatched lexical query may still return dense candidates. Invalid input returns HTTP 422. To run the backend checks from the project root:

```sh
python -m pytest tests/test_backend.py -q
```

The frontend uses the API repository and a same-origin proxy. Do not commit secrets, raw data, or generated index artifacts.

## Render deployment preparation

Create a Python web service with the **repository root** as its root directory. In Render, set:

- Build command: `pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e '.[backend,deployment,dense]' && python scripts/prepare_deployment_index.py && python scripts/prepare_deployment_dense_index.py`
- Start command: `python -m uvicorn application.backend.main:app --host 0.0.0.0 --port $PORT`
- Environment variables: `MOVIE_SEARCH_INDEX_DIR=artifacts/deployment`, `MOVIE_SEARCH_DENSE_INDEX_DIR=artifacts/deployment-dense`, and `HF_HOME=.cache/huggingface`
- Health check path: `/health`.

The build script downloads the pinned Kaggle dataset version 2 using the official CLI, checks both source CSV SHA-256 values, prepares records with the shared corpus module, verifies the processed corpus fingerprint, and builds and validates `artifacts/deployment`. The temporary downloaded source files are removed after preparation. Raw data and generated artifacts remain excluded from Git; do not upload them without confirming the dataset's reuse terms. The endpoint returns HTTP 503 if the configured index is missing or incompatible. Set up Netlify's production proxy or CORS separately before connecting the deployed frontend.

The public dataset downloaded without credentials during local testing. If Kaggle requires authentication for your account or environment, configure `KAGGLE_API_TOKEN` as a secret in Render; never commit credentials. A download, fingerprint or preparation failure stops the build instead of deploying a silently different corpus. The fixed fingerprints keep the deployment aligned with the current evaluation corpus; any deliberate dataset or preparation change requires reviewing and updating the fingerprints and rebuilding dependent evaluation artifacts.

Render's runtime filesystem is ephemeral: files changed at runtime do not persist across restarts or redeploys. The indexes and model cache are produced as part of the build and loaded at startup; don't use Render's separate pre-deploy command for it. A persistent disk isn't required for this read-only index workflow, provided the build step can reproduce it.

## Movie posters

To enable posters, obtain a TMDB API read access token from your TMDB account and set `TMDB_READ_ACCESS_TOKEN` in the backend environment (in Render, add it as a secret environment variable). Restart the backend after changing it. Never put the token in frontend variables or commit it.

`GET /api/movies/{movie_id}/poster` looks up a movie in the loaded index, then fetches its poster path from TMDB on demand. It returns `{"poster_url": null}` if no token or poster is available, or if TMDB is temporarily unreachable. Successful lookups and missing posters are cached in memory (up to 512 entries per backend process); no poster images are downloaded to the server. Search and indexing work without a token.

## Dense retrieval

Set `HF_HOME="$PWD/.cache/huggingface"` and build the dense index from the same processed corpus as the lexical index using `python scripts/build_dense_index.py`; see the [artifact guide](../../artifacts/README.md#build-the-standalone-dense-index). Set `MOVIE_SEARCH_DENSE_INDEX_DIR` to its build folder before starting the backend. The corpus fingerprints and movie IDs must agree. For example, after building both indexes:

```sh
export HF_HOME="$PWD/.cache/huggingface"
export MOVIE_SEARCH_INDEX_DIR="$PWD/artifacts/your-lexical-build"
export MOVIE_SEARCH_DENSE_INDEX_DIR="$PWD/artifacts/your-dense-build"
python -m uvicorn application.backend.main:app --reload
```

Replace the placeholders with actual directory names. The model and both indexes load once at startup. With no dense configuration, incompatible artifacts, or a failed model/query request, `dense.available` is false; the lexical rankings continue to work. See backend logs for the cause. `/health` reports lexical availability only. Dense and lexical scores use different scales and must not be compared directly.

The Render dense preparation command builds vectors from the validated lexical records and caches the pinned model under `HF_HOME`. Its first build needs network access and substantially more storage, memory and CPU than lexical search. The dense build and service must be verified on the actual Render instance; if resources are insufficient, use the lexical-only build command (`pip install -e '.[backend,deployment]' && python scripts/prepare_deployment_index.py`) and unset `MOVIE_SEARCH_DENSE_INDEX_DIR`. The app will show Dense as unavailable. Do not commit the model cache or generated indexes.

A local macOS test on the 4,799-movie corpus built 7.37 MB of vectors in about 63 seconds including the first model download; the build process peaked at approximately 1.04 GB RSS. A subsequent local test started the API in 2.79 seconds and served two example searches in 0.063 and 0.011 seconds. These are illustrative measurements from one machine, not Render benchmarks; test the selected Render instance before relying on deployment.

## Movie answers (RAG)

`POST /api/answers` uses the existing lexical index and the shared BM25-based RAG pipeline. Configure a separate JSON-schema-capable chat-completions service before starting FastAPI:

```sh
export MOVIE_RAG_API_URL="http://127.0.0.1:8080/v1/chat/completions"
export MOVIE_RAG_MODEL="qwen2.5-1.5b-instruct-q4_k_m"
# Optional for services requiring authentication; do not commit the key.
# export MOVIE_RAG_API_KEY="..."
```

The model name must match the server's configured alias. For the reviewed local Qwen setup, model download, and llama-server command, see the [shared RAG guide](../../src/movie_search/README.md#rag-pipeline-issue-9). Start the model server separately before submitting a question. Restart FastAPI after changing the configuration. FastAPI creates the lightweight HTTP client once; the external server, not FastAPI, loads and owns the generation model.

For Render, `127.0.0.1` refers to the Render service, not your laptop. Configure an accessible HTTPS provider URL and model alias, with `MOVIE_RAG_API_KEY` as a secret if required. The provider must support the pipeline's structured JSON schema response. A hosted provider receives questions and retrieved records and may charge for requests. Do not expose a local model server publicly without appropriate access controls. Netlify and the provider can impose request timeouts; validate the complete deployed flow before relying on it. If the model cannot be hosted or reached, leave these variables unset: search still works and the UI explains that answers are unavailable. The current app does not start or deploy a Qwen server.

The request is `{"question": "..."}`; RAG uses the same fixed BM25 settings as search. A `bm25` object may be provided only if its values match `k1=1.2` and `b=0.5`; other settings return HTTP 422. Questions are trimmed and must be 1–500 characters. The response contains `answer`, `insufficient_evidence`, `citation_ids`, and ranked `sources` with movie records. Citations use the IDs validated by the RAG pipeline. No retrieved or usable evidence produces an insufficient-evidence response; an unconfigured generator returns 503 when generation is needed, and generator failures return 502. The model can still select an irrelevant record: citation validation is not a guarantee of relevance.

The RAG application path was checked with a fake generator; provider startup, memory and end-to-end generation latency have not been measured on the target Render environment. Measure them with the actual model/service and document the results before deployment.

### Diagnosing hosted generation failures

A 502 means the configured generator returned an error or an invalid/incomplete answer. The backend logs a provider HTTP status (for example 400, 401, 403 or 429), a connection-failure category, or an incomplete response finish reason, without printing credentials, provider response bodies or question text. Use that category and the provider's current documentation to troubleshoot; `/health` only checks the search index. Changing environment variables requires restarting the backend. Never paste API keys into issues or logs.

## Evaluation in the application

For exact development query text and the frozen corpus, TF-IDF metrics appear when the returned top five are all judged. BM25 uses the fixed k1=1.2 and b=0.5. Dense metrics require the frozen model, artifact settings and corpus. Queries outside that scope, limits below five, unjudged results, unavailable or incompatible models, and missing judgment data return null. Grades 2–3 are relevant. Recall@5 and F1@5 use the judged pool as denominator, not the full corpus; they are supplementary to the project's primary recall@10 and F1@10. Final queries remain reserved.
