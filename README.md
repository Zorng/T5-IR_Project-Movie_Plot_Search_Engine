# Movie Plot Search Engine

CADT, Department of Computer Science, Software Engineering, Generation 10, Group 5 <br>
Class: Information Retrival Web Analytics by*Mr. KORAT Natt <br>
Team Members:
- Chum Chanlinna
- In ChanaLiza
- Lim Ieangzorng
- Sar Sovannita
- Tong Vorak

## Scope

- Validate the supplied Kaggle movie dataset and prepare searchable movie documents.
- Implement an inverted index and Boolean AND, OR, and NOT operations.
- Implement TF-IDF with cosine similarity and BM25.
- Evaluate ranked retrieval primarily with NDCG@5, plus Precision, Recall, and F1 at declared cutoffs.
- Show ranked movie titles, summaries, genres, scores, and source references in a small web interface.
- Implement required RAG over retrieved movie records, returning explanations with source citations, and evaluate the generated answers.

RAG is required by the confirmed project scope and can use BM25 retrieval. Dense retrieval, hybrid retrieval, and reranking remain optional extensions. Crawling and web graph analysis, including PageRank and HITS, are excluded. Accounts, authentication, a separate Java service, and a database are not part of the initial application. These capabilities are planned, not implemented yet.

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

![Planned movie search architecture: data preparation, classical retrieval, required RAG, and evaluation](./report/figures/00_.png)

Diagram source: [00_mermaid.md](report/figures/00_mermaid.md). This shows the planned architecture; RAG implementation follows Session 10.

Develop and explain algorithms in notebooks, then move reusable functions into `src/movie_search/`. Import those functions from both notebooks and the backend; do not maintain independent copies of BM25 or preprocessing. The backend loads a compatible artifact build at startup rather than rebuilding indexes for every request.

For RAG, pass the query and readable movie records retrieved by BM25 to the generator, then return an explanation with source citations. Evaluate retrieval quality separately from generated-answer relevance, source support, and citation correctness.

## Data and reproducibility

The proposal identifies approximately 4,803 source movie records before cleaning. One movie is one searchable document containing its title, plot overview, genre names, and keyword names. The final size must be measured after cleaning. Focus on English searchable text and retain movie IDs, source references, release dates, and runtimes where available.

Keep raw inputs unchanged. Record the dataset source/version, cleaning decisions, preprocessing settings, and build identifier. Rebuild artifacts when data or preprocessing changes. Keep document IDs consistent across processed records, postings, and relevance judgments.

## Getting started

1. Read the README for the area you own.
2. Obtain and inspect a small sample of the dataset before building the full pipeline.
3. Implement preprocessing and the baseline retrieval methods in the shared package, using notebooks for experiments.
4. Save a reproducible artifact build and check it with small correctness tests.
5. Connect the FastAPI search endpoint, then the React interface.
6. Evaluate classical retrieval and record results; after Session 10, implement and evaluate RAG over the working retrieval pipeline.
7. Save supporting figures and tables and write copy-ready report sections throughout the project.

Python dependency management will live in a root `pyproject.toml` when the package is initialized; frontend dependencies will live in `application/frontend/package.json`. These files do not exist yet. Add tested installation and run commands as part of implementation rather than documenting commands that cannot run.

## Team workflow

| Member | Responsibility |
| --- | --- |
| Tong Vorak | Validate and prepare movie records; implement the RAG pipeline, including context preparation, prompts, generation, and source citations. Provide a callable pipeline for application integration. |
| In Chanaliza | Implement shared text preprocessing, the inverted index, Boolean search, and term/document statistics. Own artifact saving/loading and shared retrieval correctness checks. |
| Chum Chanlinna | Implement TF-IDF with cosine similarity, BM25, metric computation, ranking experiments, and error analysis. Supply retrieved records and scores to RAG. |
| Sar Sovannita | Define the evaluation protocol, queries, development/final splits, and relevance guidelines. Coordinate labeling, judgment coverage, disagreement review, and RAG answer reviews. |
| Lim Ieangzorng | Build the frontend and backend; integrate retrieval and RAG. Coordinate the project, end-to-end checks, and final presentation/demo. |

Everyone contributes relevance labels and RAG answer reviews, checks their own component, and supplies their own report content, slides, evidence, and reproducible run steps. Each member must understand the complete system. Agree on document formats, artifact formats, and search/RAG interfaces before integration.

RAG implementation follows Session 10. Until then, complete data preparation and classical search, contribute to shared judgments, and document completed work. Reassess workloads after the first working search pipeline.

Member aliases are used here to explain responsibilities. Keep all backlog titles, descriptions, and acceptance criteria free of names and aliases; the coordinator manages task assignments through the board fields.

### Branches and pull requests

1. Create one branch per backlog item from the latest `main`. Name it `backlog/<number>`, for example `backlog/12`. Use a stable coordinator-assigned backlog ID or the GitHub issue number once created, and keep that identifier consistent across the backlog file, branch, and PR. Local Markdown drafts do not automatically receive GitHub issue numbers.
2. Keep changes within the task's scope, including its implementation, relevant checks, and documentation. Avoid unrelated edits.
3. Commit meaningful progress with clear messages describing what changed. Record experiment configurations with their results.
4. Open a pull request into `main`, reference the backlog item, describe the result, and explain how its acceptance criteria were verified. Use a draft PR when unfinished work needs early feedback.
5. Have at least one other member review the PR. Address feedback, obtain approval, and pass relevant checks before merging.
6. Keep `main` working: do not commit task changes directly to it. Update the task branch with changes from `main` when needed, resolve conflicts, and recheck affected behavior.
7. Squash merge the approved PR, then delete the finished branch. Each backlog item should produce one clear commit in `main`.

For dependent tasks, agree on interfaces early and use small fixtures or sample responses while waiting. Avoid routinely branching from another member's unfinished branch.

Commit source code, notebooks, reviewed report material, and non-sensitive evaluation labels. Raw datasets, generated search artifacts, local environments, and secrets are ignored by default. Before committing notebooks, remove enormous outputs and local machine paths.

## Area guides

- [Application](application/README.md)
- [Shared retrieval code](src/README.md)
- [Notebooks](notebook/README.md)
- [Data](data/README.md)
- [Artifacts](artifacts/README.md)
- [Scripts](scripts/README.md)
- [Tests](tests/README.md)
- [Report](report/README.md)
