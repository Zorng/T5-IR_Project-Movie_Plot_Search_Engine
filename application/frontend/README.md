# Frontend — React + TypeScript

A Vite-based frontend for the movie plot search application. The comparison screen currently uses a dummy repository backed by fictional fixture records; backend integration is still to be implemented.

## Getting started

From `application/frontend/`, use Node.js 20.19+ or 22.12+ (as required by Vite):

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite. For validation and a production build:

```sh
npm run lint
npm run build
npm run preview
```

## Planned work

The UI calls `src/repository/index.ts`, which selects the fixture implementation of the asynchronous `MovieRepository` interface. The fixture uses a simple text filter and returns the same unranked matches for both methods, with unavailable scores and metrics.

To connect the backend, implement `MovieRepository` in an API adapter and change the binding in `src/repository/index.ts`. The proposed comparison API returns both methods for one query; map its response to the frontend comparison types. Evaluation metrics require applicable relevance judgments and agreed metric semantics. Preserve backend ordering and do not put secrets or retrieval algorithms in the browser. See the [shared search contract](../../src/movie_search/README.md).
