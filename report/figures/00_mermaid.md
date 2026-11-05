```mermaid
%%{init: {"theme":"base","look":"classic","markdownAutoWrap":false,"themeVariables":{"fontFamily":"Arial, sans-serif","fontSize":"15px","clusterBkg":"#f8fafc","clusterBorder":"#cbd5e1","lineColor":"#64748b","edgeLabelBackground":"#ffffff"},"themeCSS":".nodeLabel, .edgeLabel, .cluster-label { font-family: Arial, sans-serif !important; }","flowchart":{"htmlLabels":true,"wrappingWidth":360,"nodeSpacing":28,"rankSpacing":36,"padding":12}}}%%
flowchart TB
    subgraph preparation["1. Prepare data and build indexes"]
        raw["Supplied Kaggle dataset<br/>data/raw/"] --> preprocess["Validate records and preprocess text"]
        preprocess --> processed["Movie IDs, readable plots, metadata<br/>and retrieval tokens<br/>data/processed/"]
        processed --> build["Build inverted index, statistics<br/>and TF-IDF vectors"]
        build --> artifacts["Versioned search build<br/>artifacts/&lt;build_id&gt;/"]
    end

    subgraph application["2. Search and required RAG"]
        frontend["React + TypeScript<br/>application/frontend/"] <-->|"Query / results or cited answer"| backend["FastAPI<br/>application/backend/"]
        backend <-->|"Search / matching movies"| retrieval["Boolean AND / OR / NOT<br/>TF-IDF cosine similarity / BM25<br/>src/movie_search/"]
        retrieval -->|"For RAG: query + BM25 results"| rag["Required RAG<br/>Readable movie records → LLM<br/>Explanation with source citations"]
        rag -->|"Answer or insufficient-evidence response"| backend
    end

    artifacts -->|"Load once at backend startup"| backend
    processed -->|"Readable records and source links"| backend

    subgraph research["3. Evaluate and prepare report"]
        judgments["Queries, splits, relevance labels<br/>and RAG answer reviews<br/>data/judgments/"] --> notebooks["Experiments using shared Python functions<br/>notebook/"]
        notebooks --> metrics["Retrieval: NDCG@5, Precision / Recall / F1<br/>RAG: relevance, source support, citations"]
        metrics --> results["Results and error analysis<br/>report/figures/ + report/tables/"]
        results --> report["Copy-ready report sections<br/>report/section_01/ … section_06/"]
    end

    artifacts -->|"Same build for comparisons"| notebooks
    processed -->|"Same movie records"| notebooks

    classDef data fill:#eff6ff,stroke:#2563eb,color:#172554;
    classDef code fill:#f0fdf4,stroke:#16a34a,color:#14532d;
    classDef ragStyle fill:#fff7ed,stroke:#ea580c,color:#7c2d12;
    classDef evaluation fill:#faf5ff,stroke:#9333ea,color:#581c87;
    class raw,processed,artifacts,judgments data;
    class preprocess,build,frontend,backend,retrieval code;
    class rag ragStyle;
    class notebooks,metrics,results,report evaluation;
```

Planned architecture. Preprocessing, indexing, retrieval, storage, evaluation, and RAG functions belong in `src/movie_search/`; notebooks and FastAPI import those functions rather than maintaining separate implementations. The RAG step receives the original query and readable records for the BM25 results, not just scores or normalized tokens. Implement RAG after Session 10.

Crawling and web graph analysis (including PageRank and HITS) are excluded. Dense retrieval, hybrid search, and reranking are optional and are not shown in this required-work diagram.
