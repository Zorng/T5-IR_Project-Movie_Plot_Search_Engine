# Frontend — React + TypeScript

A Vite-based frontend for the movie plot search application. The starter currently displays a placeholder; search and backend integration are still to be implemented.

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

Add query input, method selection, movie results, and loading, empty and error states. Keep API types and calls separate, preserve the backend's result order, and use the shared search contract in [movie_search](../../src/movie_search/README.md). Do not put secrets in frontend configuration or implement retrieval algorithms in the browser.
