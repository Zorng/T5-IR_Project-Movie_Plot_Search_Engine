"""FastAPI comparison service over a prebuilt shared search index."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from movie_search.search import search
from movie_search.storage import load_index

from .posters import poster_url
from .schemas import Bm25Result, ComparisonResponse, MethodResult, Movie, SearchHit, SearchRequest

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Set the build directory explicitly; never choose an arbitrary stale build.
    build_dir = os.environ.get("MOVIE_SEARCH_INDEX_DIR")
    app.state.index = None
    if build_dir:
        try:
            app.state.index = load_index(Path(build_dir))
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception("Could not load the configured index build")
    else:
        logger.warning("MOVIE_SEARCH_INDEX_DIR is not set; search is unavailable")
    yield
    app.state.index = None


app = FastAPI(title="Movie Search API", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    if request.app.state.index is None:
        raise HTTPException(status_code=503, detail="Search index unavailable")
    return {"status": "ready"}


@app.get("/api/movies/{movie_id}/poster")
def movie_poster(movie_id: str, request: Request):
    index = request.app.state.index
    if index is None:
        raise HTTPException(status_code=503, detail="Search index unavailable")
    if movie_id not in index.records:
        raise HTTPException(status_code=404, detail="Movie not found")
    return {"poster_url": poster_url(movie_id)}


@app.post("/api/search", response_model=ComparisonResponse)
def compare_search(payload: SearchRequest, request: Request):
    index = request.app.state.index
    if index is None:
        raise HTTPException(status_code=503, detail="Search index unavailable")

    def make_hits(method: str) -> list[SearchHit]:
        results = search(payload.query, method, payload.limit, index,
                         k1=payload.bm25.k1, b=payload.bm25.b)
        return [SearchHit(movie=Movie.model_validate(index.records[row["movie_id"]]),
                          score=row["score"]) for row in results]

    return ComparisonResponse(
        tfidf=MethodResult(hits=make_hits("tfidf")),
        bm25=Bm25Result(hits=make_hits("bm25"), config=payload.bm25),
    )
