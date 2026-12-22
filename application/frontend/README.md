# Frontend — React + TypeScript

The Vite frontend sends one query to the FastAPI comparison endpoint and displays the TF-IDF, BM25 and dense rankings. Evaluation is shown for eligible judged development queries only.

## Run locally

Start the backend from the project root with a compatible index as described in the [backend guide](../backend/README.md). In a second terminal:

```sh
cd application/frontend
npm ci
npm run dev
```

Open the URL printed by Vite. In development, `/api` requests are proxied to `http://127.0.0.1:8000`, where the backend must be running. `npm run preview` uses the same proxy. For production, the Netlify build creates an `/api` proxy to the configured Render service.

For frontend validation, run `npm run test`, `npm run lint` and `npm run build`.

## Repository

`src/repository/index.ts` selects the API implementation of `MovieRepository`. It sends `query`, `limit` and BM25 parameters to `POST /api/search` and preserves the order returned for each method. If the request fails, the UI shows an error. To use the fictional preview without a backend, switch the export in `index.ts` to `fixtureRepository`; it uses an unranked text filter and no scores or metrics; dense retrieval is unavailable.

## Deploy on Netlify

The root `netlify.toml` configures the frontend base directory, build command, publish directory and Node version. In Netlify, set the build environment variable `RENDER_API_ORIGIN` to the Render service origin, for example `https://example.onrender.com`, without a path or trailing slash. This is a public backend URL, not a secret. The build checks it and writes `dist/_redirects`, forwarding `/api/*` to the same path on Render. Configure the variable for every deploy context that should reach the backend.

Commit these files to the branch selected by Netlify. A normal local `npm run build` does not require this variable; the Netlify build fails clearly if it is missing or invalid. The proxy applies only on Netlify: `npm run dev` and `npm run preview` continue to use Vite’s local proxy. Netlify proxy requests can time out while a sleeping Render service wakes, so check the backend health URL if a request fails. For other static hosts, configure an equivalent `/api` reverse proxy.

## Posters

Result rows and movie details fetch poster URLs through the backend. Configure `TMDB_READ_ACCESS_TOKEN` on the backend as described in the [backend guide](../backend/README.md); the browser loads available images directly from TMDB. Missing posters and lookup failures show a placeholder. Fixture preview uses placeholders.

## Movie answers

Select **Ask** above the shared search bar to send a question and the current BM25 settings to `POST /api/answers`. It shows a loading state, a sourced answer or an insufficient-evidence/error message. Select a cited movie to open its details. Configure the generation service in the [backend guide](../backend/README.md#movie-answers-rag); fixture preview reports that answers are unavailable.

## Evaluation queries

Use **Queries for evaluation** to see the judged development queries available for the configured index. Select **Use** to place a query in the search bar; the BM25 settings are not changed automatically. BM25 evaluation requires `k1 = 1.2` and `b = 0.5`. Evaluation is limited to the judged pool, and dense results currently have no evaluation metrics.
