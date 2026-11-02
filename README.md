# Movie Plot Search Engine

## Scope

- Prepare movie documents from the TMDB 5000 Movie Dataset on Kaggle.
- Implement an inverted index and Boolean AND, OR, and NOT operations.
- Implement TF-IDF with cosine similarity and BM25.
- Evaluate ranked retrieval primarily with NDCG@5, plus Precision, Recall, and F1 at declared cutoffs.
- Show ranked movie titles, summaries, genres, scores, and source references in a small web interface.

Dense retrieval, hybrid retrieval, reranking, and RAG are optional extensions after the required work is complete. Accounts, authentication, a separate Java service, and a database are not part of the initial application.

## Repository structure

```text
IR_project/
├── application/
│   ├── frontend/          # React + TypeScript interface
│   └── backend/           # FastAPI HTTP layer
├── src/
│   └── movie_search/      # Shared Python retrieval implementation
├── notebook/              # Exploration, experiments, explanations
├── data/
│   ├── raw/               # Original downloaded input
│   ├── processed/         # Cleaned movie documents
│   └── judgments/         # Evaluation queries and relevance labels
├── artifacts/             # Saved indexes, statistics, and vectors
├── scripts/               # Future repeatable data/index/evaluation commands
├── tests/                 # Retrieval correctness checks
└── report/
    ├── section_01/        # Introduction and information need
    ├── section_02/        # Corpus and preprocessing
    ├── section_03/        # Indexing and retrieval methods
    ├── section_04/        # Evaluation design and results
    ├── section_05/        # Application and system design
    ├── section_06/        # Discussion and conclusion
    ├── figures/
    └── tables/
```

## How the pieces connect

![how_things_connect](./report/figures/00_.png) 

Develop and explain algorithms in notebooks, then move reusable functions into `src/movie_search/`. Import those functions from both notebooks and the backend; do not maintain independent copies of BM25 or preprocessing. The backend loads a compatible artifact build at startup rather than rebuilding indexes for every request.

## Data and reproducibility

The proposal identifies approximately 4,803 source movie records before cleaning. One movie is one searchable document containing its title, plot overview, genre names, and keyword names. The final size must be measured after cleaning. Focus on English searchable text and retain movie IDs, source references, release dates, and runtimes where available.

Keep raw inputs unchanged. Record the dataset source/version, cleaning decisions, preprocessing settings, and build identifier. Rebuild artifacts when data or preprocessing changes. Keep document IDs consistent across processed records, postings, and relevance judgments.

## Getting started

1. Read the README for the area you own.
2. Obtain and inspect a small sample of the dataset before building the full pipeline.
3. Implement preprocessing and the baseline retrieval methods in the shared package, using notebooks for experiments.
4. Save a reproducible artifact build and check it with small correctness tests.
5. Connect the FastAPI search endpoint, then the React interface.
6. Evaluate, save supporting figures and tables, and write copy-ready report sections.

Python dependency management will live in a root `pyproject.toml` when the package is initialized; frontend dependencies will live in `application/frontend/package.json`. These files do not exist yet. Add tested installation and run commands as part of implementation rather than documenting commands that cannot run.

## Team workflow

Assign owners for data preparation, indexing/Boolean search, ranking/evaluation, application integration, and report coordination. Names are not assigned by these README files. All members contribute to relevance labeling and understand the full system.

Use a branch for each task, keep changes focused, and record experiment configurations with their results. Commit source code, notebooks, reviewed report material, and non-sensitive evaluation labels. Raw datasets, generated search artifacts, local environments, and secrets are ignored by default. Before committing notebooks, remove enormous outputs and local machine paths.

## Area guides

- [Application](application/README.md)
- [Shared retrieval code](src/README.md)
- [Notebooks](notebook/README.md)
- [Data](data/README.md)
- [Artifacts](artifacts/README.md)
- [Scripts](scripts/README.md)
- [Tests](tests/README.md)
- [Report](report/README.md)
