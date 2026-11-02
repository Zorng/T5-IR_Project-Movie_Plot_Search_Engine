# Notebooks

Use Jupyter notebooks for exploration, explanation, and reproducible experiments. Do not make the application depend on running a notebook.

## Planned sequence

1. `01_data_exploration.ipynb`: inspect source fields, language coverage, missing summaries, duplicates, and usable corpus size.
2. `02_preprocessing.ipynb`: compare normalization choices and inspect resulting tokens.
3. `03_retrieval.ipynb`: demonstrate the inverted index, Boolean search, TF-IDF/cosine, and BM25.
4. `04_evaluation.ipynb`: compare methods using fixed queries, judgments, metrics, and configurations.

These notebooks are planned, not created yet. Import reusable code from [movie_search](../src/movie_search/README.md), rather than maintaining duplicate functions.

## Reproducibility checklist

- Restart the kernel and run all cells in order before sharing.
- Record the dataset/build ID, preprocessing settings, parameters, and random seed where used.
- Keep development queries separate from final evaluation queries.
- Save reusable indexes in `artifacts/`, not in notebook output cells.
- Export selected report figures and tables to `report/figures/` and `report/tables/`.
- Avoid huge outputs, credentials, and personal absolute paths in committed notebooks.

Use the same Python environment as the shared package and backend. Document how project-root paths are resolved when notebook setup is implemented.
