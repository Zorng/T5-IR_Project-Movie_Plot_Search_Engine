# Application

The application compares TF-IDF, BM25 and dense retrieval results for the same movie query using a **React + TypeScript frontend** and a **FastAPI backend**. One search runs all three methods; the user does not select a method.

- [Frontend](frontend/README.md): comparison interface and repository adapter.
- [Backend](backend/README.md): validation and shared retrieval calls.
- [Shared Python implementation](../src/movie_search/README.md): IR algorithms.

## Architecture

`React → FastAPI → movie_search package → loaded indexes and movie records`

The backend calls the shared Python implementation once for each ranking method and combines the results. It does not duplicate ranking algorithms or run notebooks. No separate database is required initially.

## Comparison API

`POST /api/search` accepts one query, result limit, and BM25 configuration, with no method selector. The backend is implemented; the frontend adapter is implemented and evaluation integration is pending:

```json
{"query":"space exploration and survival","limit":10,"bm25":{"k1":1.2,"b":0.75}}
```

The proposed response groups results by method. Each hit contains the movie metadata and its method-specific score. This example is illustrative; the movie and scores are not measured results.

```json
{
  "tfidf": {
    "hits": [{"movie": {"movie_id": "123", "title": "Beyond the Stars", "overview": "A crew searches for a new home in space.", "genres": ["Science Fiction"], "keywords": ["space travel"], "top_cast": ["Sam Kim"], "production_companies": ["Example Pictures"]}, "score": 0.42}],
    "evaluation": null, "elapsed_ms": 12.3
  },
  "bm25": {"hits": [], "evaluation": null, "elapsed_ms": 4.2, "config": {"k1": 1.2, "b": 0.75}},
  "dense": {"hits": [], "evaluation": null, "elapsed_ms": 35.7, "available": true}
}
```

The UI defaults to `k1 = 1.2` and `b = 0.75`; the backend validates finite `k1 >= 0` and `0 <= b <= 1`, applies these values only to BM25, and returns the effective settings in `bm25.config`. Evaluation, if available, must correspond to that query and configuration.

`hits` preserve each method's ranked order and contain at most `limit` items. Scores retain full precision and must not be compared numerically across different methods. An empty query produces empty hit lists. Lexical methods return empty hits for no matches; dense retrieval can return weakly related candidates for any nonempty query. Invalid limits are rejected. The dense result has `available: false` when its artifact or model is unavailable or query encoding fails; lexical results are still returned. Movie fields shown above are the minimum used by the current frontend; the backend may return additional agreed metadata.

`evaluation` is `null` when relevance judgments or an applicable evaluation are unavailable. For a future evaluation integration, proposed per-query metrics are `ndcgAt5`, `precisionAt5`, `recallAt5` and `f1At5`, each a number or `null` when undefined. The backend returns metrics only for eligible exact judged development queries; see the backend guide for scope and coverage conditions. Do not compute relevance metrics for arbitrary queries without applicable judgments. Confirm cutoff, judgment scope and metric semantics with the evaluation task before implementing this part of the API.

The shared Python `search` function can still accept a method internally: the backend orchestrates the three calls. Boolean retrieval remains in project scope but is not part of this comparison screen or endpoint contract. The frontend uses a same-origin proxy for the backend.

Each result includes `elapsed_ms`: the server-side wall-clock time for that method's shared `search()` call, measured independently in milliseconds. It includes preprocessing, ranking and dense query encoding, and any first-use work within that call. It excludes dense-lock waiting, response serialization, network transfer, rendering and poster loading. An unavailable or failed dense search has a `null` time. The methods run sequentially and timings vary with cache state and server load; they are individual observations rather than a controlled benchmark.

## Movie answers API

`POST /api/answers` accepts a `question` (1–500 characters) and optional `bm25` settings. It returns an answer, an `insufficient_evidence` flag, validated `citation_ids`, and ranked source movie records. A missing generator returns HTTP 503 when generation is needed; a generator failure returns HTTP 502. See the [backend guide](backend/README.md#movie-answers-rag) for local and deployment configuration. This endpoint calls the shared RAG pipeline and uses the loaded lexical index; the generation server is a separately configured service.

`GET /api/evaluation-queries` lists development queries with currently evaluable TF-IDF and BM25 top-five results for the configured index. BM25 availability assumes the frozen `k1=1.2, b=0.5`; final queries and Dense metrics are not included. The frontend can insert a query into the search bar. Scores may remain unavailable if settings or artifacts change.
