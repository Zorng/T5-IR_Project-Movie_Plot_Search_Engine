# Frontend — React + TypeScript

The Vite frontend sends one query to the FastAPI comparison endpoint and displays both rankings. Evaluation remains unavailable until applicable judgments are integrated.

## Run locally

Start the backend from the project root with a compatible index as described in the [backend guide](../backend/README.md). In a second terminal:

```sh
cd application/frontend
npm ci
npm run dev
```

Open the URL printed by Vite. In development, `/api` requests are proxied to `http://127.0.0.1:8000`, where the backend must be running. `npm run preview` uses the same proxy. A production deployment must route `/api` to the backend separately.

For frontend validation, run `npm run lint` and `npm run build`.

## Repository

`src/repository/index.ts` selects the API implementation of `MovieRepository`. It sends `query`, `limit` and BM25 parameters to `POST /api/search` and preserves the order returned for each method. If the request fails, the UI shows an error. To use the fictional preview without a backend, switch the export in `index.ts` to `fixtureRepository`; it uses an unranked text filter and no scores or metrics.
