# Backend — FastAPI

This folder will contain a thin HTTP layer around the shared Python IR implementation. No service exists yet.

## Responsibilities

1. Load cleaned movie records and a compatible saved index build at startup.
2. Validate incoming query text and result limit.
3. Call both TF-IDF and BM25 through `movie_search` for the same query and preserve each ranking order.
4. Attach movie metadata and return structured JSON.
5. Return clear validation errors and distinguish a valid empty search from unavailable artifacts.

Implement the [application API agreement](../README.md). Document how empty or stop-word-only queries are handled, validate `limit`, and return unavailable evaluation metrics as specified in the proposed contract. If artifacts are missing or incompatible, report that condition rather than rebuilding during a user request.

## Boundaries

The backend must not run Jupyter notebooks, implement a second ranking algorithm, or rebuild the index on each search. It imports [the shared package](../../src/movie_search/README.md). Use configurable paths to data and artifacts, not an individual member's absolute filesystem paths. A database is optional future work, not an initial dependency.

Suggested implementation files are `main.py`, `schemas.py`, and `settings.py`. Python dependencies belong in the root project configuration when it is created. Add verified startup instructions and API examples after implementation.
