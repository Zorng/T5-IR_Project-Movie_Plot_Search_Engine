# Backend — FastAPI

The backend loads one prebuilt index at startup and exposes a comparison of TF-IDF and BM25. It calls the shared `movie_search` package; it does not build indexes during requests. Evaluation metrics are currently unavailable and returned as `null`.

## Setup and run

From the project root, in a Python 3.11+ virtual environment:

```sh
python -m pip install -e '.[backend,dev]'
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

`POST /api/search` accepts a query, limit (1–100), and optional BM25 settings as described in the [application API contract](../README.md). It returns both methods' results with scores and the requested BM25 configuration. Empty or unmatched queries return empty result lists. Invalid input returns HTTP 422. To run the backend checks from the project root:

```sh
python -m pytest tests/test_backend.py -q
```

The frontend uses the API repository and a same-origin proxy. Do not commit secrets, raw data, or generated index artifacts.

## Render deployment preparation

Create a Python web service with the **repository root** as its root directory. In Render, set:

- Build command: `pip install -e '.[backend,deployment]' && python scripts/prepare_deployment_index.py`
- Start command: `python -m uvicorn application.backend.main:app --host 0.0.0.0 --port $PORT`
- Environment variable: `MOVIE_SEARCH_INDEX_DIR=artifacts/deployment`
- Health check path: `/health`.

The build script downloads the pinned Kaggle dataset version 2 using the official CLI, checks both source CSV SHA-256 values, prepares records with the shared corpus module, verifies the processed corpus fingerprint, and builds and validates `artifacts/deployment`. The temporary downloaded source files are removed after preparation. Raw data and generated artifacts remain excluded from Git; do not upload them without confirming the dataset's reuse terms. The endpoint returns HTTP 503 if the configured index is missing or incompatible. Set up Netlify's production proxy or CORS separately before connecting the deployed frontend.

The public dataset downloaded without credentials during local testing. If Kaggle requires authentication for your account or environment, configure `KAGGLE_API_TOKEN` as a secret in Render; never commit credentials. A download, fingerprint or preparation failure stops the build instead of deploying a silently different corpus. The fixed fingerprints keep the deployment aligned with the current evaluation corpus; any deliberate dataset or preparation change requires reviewing and updating the fingerprints and rebuilding dependent evaluation artifacts.

Render's runtime filesystem is ephemeral: files changed at runtime do not persist across restarts or redeploys. The index is produced as part of the build and loaded at startup; don't use Render's separate pre-deploy command for it. A persistent disk isn't required for this read-only index workflow, provided the build step can reproduce it.

## Movie posters

To enable posters, obtain a TMDB API read access token from your TMDB account and set `TMDB_READ_ACCESS_TOKEN` in the backend environment (in Render, add it as a secret environment variable). Restart the backend after changing it. Never put the token in frontend variables or commit it.

`GET /api/movies/{movie_id}/poster` looks up a movie in the loaded index, then fetches its poster path from TMDB on demand. It returns `{"poster_url": null}` if no token or poster is available, or if TMDB is temporarily unreachable. Successful lookups and missing posters are cached in memory (up to 512 entries per backend process); no poster images are downloaded to the server. Search and indexing work without a token.
