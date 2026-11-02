```mermaid
flowchart TB
    subgraph preparation["Data preparation and indexing"]
        raw["data/raw"] --> preprocess["Preprocess movie records"]
        preprocess --> processed["data/processed"]
        processed --> build["Build search indexes"]
        build --> artifacts["artifacts: indexes, statistics, vectors"]
    end

    shared["Shared Python code: src/movie_search"]
    preprocess -. uses .-> shared
    build -. uses .-> shared

    subgraph application["Search application"]
        frontend["React + TypeScript in the browser"] -->|Search request| backend["FastAPI backend"]
        backend -->|Ranked results as JSON| frontend
    end

    artifacts -->|Load at startup| backend
    processed -->|Movie metadata| backend
    backend -. imports .-> shared

    subgraph research["Experiments and report"]
        notebooks["notebook: experiments and evaluation"] --> results["report/figures and report/tables"]
        results --> report["report: copy-ready sections"]
    end

    notebooks -. imports .-> shared
    artifacts -->|Evaluate retrieval| notebooks
    judgments["data/judgments"] --> notebooks
```