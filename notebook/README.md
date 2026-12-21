# Notebooks

Use Jupyter notebooks for exploration, explanation, and reproducible experiments. Do not make the application depend on running a notebook.

## Environment setup

From the project root, create and install the shared package in the project environment:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[backend,dev,notebook]'
```

In VS Code, select the project’s `.venv/bin/python` as the Python interpreter and notebook kernel, then restart the kernel. The editable install makes `movie_search` available without manually adding `src` to `sys.path`. To check the current notebook kernel, run `import sys; print(sys.executable)`. Existing notebooks also require the input data and artifacts described below.

## Planned sequence

1. [Data exploration](01_data_exploration.ipynb) inspects the source CSVs and reproduces the cleaned corpus. Follow the [data guide](../data/README.md#reproduce-the-preparation) to run it.
2. [Preprocessing](02_preprocessing.ipynb) shows each tokenization rule on examples and the shared fixture. It needs only `data/fixtures/`.
3. [Retrieval](03_retrieval.ipynb) builds the inverted index, runs Boolean queries, and saves and reloads a build on the shared fixture. TF-IDF/cosine and BM25 sections are planned.
4. [Evaluation](04_evaluation.ipynb) compares TF-IDF, BM25 and dense retrieval on the frozen run files, shows the BM25 tuning on development queries, reports the final comparison with paired bootstrap intervals, evaluates Boolean retrieval as sets and records the error analysis. It needs the prepared corpus, the index build, the run files listed in its first cell and `data/judgments/qrels.csv`; it checks that the run files are the ones the final pools were built from.
5. [Dense retrieval](05_dense_retrieval.ipynb) demonstrates the MiniLM sentence encoder, exact cosine ranking and example searches on the standalone dense artifact. Install the `dense` extra and prepare the dense build first.
6. [RAG evaluation](06_rag_evaluation.ipynb) runs the shared BM25-grounded generation pipeline and reviews answer relevance, record support, citations and insufficient-evidence handling. Prepare the lexical index and configure the generator using the [RAG setup guide](../src/movie_search/README.md#rag-pipeline-issue-9).
7. [Search needs](07_search_needs_evaluation.ipynb) compares TF-IDF, BM25 and dense retrieval on title, character, actor and company needs (q25–q40, issue #25), per need type, with labels from the rules and reviews in `data/judgments/search_needs/`. It needs the runs in `artifacts/runs/search_needs/`; the commands are in its first cell.

Import reusable code from [movie_search](../src/movie_search/README.md) so the notebooks and application use the same functions.

## Reproducibility checklist

- Restart the kernel and run all cells in order before sharing.
- Record the dataset/build ID, preprocessing settings, parameters, and random seed where used.
- Keep development queries separate from final evaluation queries.
- Save reusable indexes in `artifacts/`, not in notebook output cells.
- Keep relevant figures and tables in the notebooks with the experiment results.
- Avoid huge outputs, credentials, and personal absolute paths in committed notebooks.

Use the same Python environment as the shared package and backend. The exploration notebook locates the project root by looking for the shared corpus module from its working directory and parent directories.
