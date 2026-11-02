# Shared Python source

The [movie_search package](movie_search/README.md) will contain reusable IR code. Both notebooks and the FastAPI backend import this implementation.

When initializing the package, add a root `pyproject.toml` and `src/movie_search/__init__.py`, then use an editable installation for local development. Avoid notebook-specific path hacks. These packaging files and imports are not implemented yet.

Keep retrieval independent of HTTP and UI code. The package should work in a notebook, a command-line script, or a backend process with the same inputs and settings.
