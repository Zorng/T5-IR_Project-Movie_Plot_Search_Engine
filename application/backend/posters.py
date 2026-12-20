"""Fetch poster paths on demand; TMDB credentials never reach the browser."""

from functools import lru_cache
import json
import logging
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


@lru_cache(maxsize=512)
def _lookup(movie_id: str, token: str) -> str | None:
    request = Request(
        f"https://api.themoviedb.org/3/movie/{movie_id}",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=4) as response:
            data = json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    path = data.get("poster_path")
    if isinstance(path, str) and re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:jpg|jpeg|png|webp)", path, re.IGNORECASE):
        return f"https://image.tmdb.org/t/p/w342{path}"
    return None


def poster_url(movie_id: str) -> str | None:
    token = os.environ.get("TMDB_READ_ACCESS_TOKEN", "").strip()
    if not token or not movie_id.isascii() or not movie_id.isdigit():
        return None
    try:
        return _lookup(movie_id, token)
    except (URLError, TimeoutError, OSError, ValueError, TypeError, AttributeError):
        # Failed requests are not cached, so a later request can retry.
        logger.warning("TMDB poster lookup failed")
        return None
