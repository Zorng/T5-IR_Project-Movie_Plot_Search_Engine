# Application

The application demonstrates the IR work with a **React + TypeScript frontend** and a **FastAPI backend**. Keep it small: a query input, retrieval-method selection, and ranked movie results. Optional filters can follow once the baseline works.

- [Frontend](frontend/README.md): user interface and HTTP requests.
- [Backend](backend/README.md): validation, shared retrieval calls, and JSON responses.
- [Shared Python implementation](../src/movie_search/README.md): actual IR algorithms.

## Architecture

`React → FastAPI → movie_search package → loaded indexes and movie records`

Do not implement ranking in TypeScript or copy notebook functions into the API. The API should call the same Python implementation used in evaluation. No Spring Boot service or database is required for the initial scope.

## Initial interface agreement

The proposed endpoint is `POST /api/search`. Finalize the request/response types together before wiring the frontend. It is a design contract, not an endpoint that exists yet.

```json
{
  "query": "space exploration and survival",
  "method": "bm25",
  "top_k": 10
}
```

Support `bm25`, `tfidf`, and `boolean` as retrieval methods. Boolean requests should additionally specify a documented mode or expression syntax; do not silently interpret arbitrary text as a Boolean expression. Return a results array with movie ID, title, overview, genres, source reference, and score. Boolean results can use a null score because membership is not a relevance score. An empty result list is a successful search with no matches.

Keep scores method-specific: a BM25 score and a cosine score are not directly comparable. Add a development proxy or an explicit CORS configuration when separate frontend/backend development servers are introduced. Run commands will be documented after scaffolding.
