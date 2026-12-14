# Shared Python source

The [movie_search package](movie_search/README.md) will contain reusable IR code. Both notebooks and the FastAPI backend import this implementation.

The root `pyproject.toml` defines the package. Install it in editable mode once per environment, from the project root, with Python 3.11 or newer:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"          # package + pytest
python -m pip install -e ".[dev,notebook]" # also JupyterLab and langdetect
```

After that, `import movie_search` works from notebooks, tests, scripts, and the backend without adding `src/` to `sys.path`. Code edits apply without reinstalling.

Keep retrieval independent of HTTP and UI code. The package should work in a notebook, a command-line script, or a backend process with the same inputs and settings.
