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

The frontend still uses its fixture repository; an API adapter and local development proxy or CORS configuration are needed to connect it. Do not commit secrets, raw data, or generated index artifacts.
