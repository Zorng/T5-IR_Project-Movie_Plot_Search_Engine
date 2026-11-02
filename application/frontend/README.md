# Frontend — React + TypeScript

This folder will contain the browser interface. No frontend has been scaffolded yet.

## Initial features

- Query input and search action.
- Retrieval-method selection: Boolean, TF-IDF/cosine, and BM25.
- Ranked movie cards showing title, overview, genres, source reference, and the returned score where appropriate.
- Loading, no-results, and request-error states.

Keep styling simple and readable. Accounts, saved movies, chat, and administrative pages are outside the initial scope.

## Implementation guidelines

Keep search request/response types and the API client in a small dedicated module. Use the [application API agreement](../README.md) with the backend owner. Preserve the order returned by the backend; do not recompute or reorder ranking scores in the browser. Render movie text as text rather than injecting dataset HTML. Keep the API base URL configurable and never put secrets in frontend configuration.

Suggested implementation folders are `src/components/`, `src/api/`, and `src/types/`; create them when needed. Add `package.json`, a dependency lockfile, and verified install/development/build commands when initializing the application.
