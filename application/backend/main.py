"""FastAPI comparison service over a prebuilt shared search index."""

from contextlib import asynccontextmanager
import csv
import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request

from movie_search.evaluation import ndcg_at_k, precision_at_k, recall_at_k, f1_at_k, relevant_ids
from movie_search.rag import ChatGenerator, GenerationError, GenerationUnavailable, answer_question
from movie_search.search import search
from movie_search.storage import load_index

from .posters import poster_url
from .schemas import (FIXED_BM25_B, FIXED_BM25_K1, AnswerRequest, AnswerResponse, AnswerSource, Bm25Result, ComparisonResponse,
                      DenseResult, Evaluation, MethodResult, Movie, SearchHit, SearchRequest)

logger = logging.getLogger(__name__)


def load_dense(build_dir: str, index):
    # Keep dense dependencies optional when only lexical search is configured.
    from movie_search.dense import load_dense_index

    dense = load_dense_index(Path(build_dir), expected_corpus_id=index.corpus_id)
    if set(dense.movie_ids) != set(index.records):
        raise ValueError("Dense and lexical movie IDs differ")
    return dense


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
    app.state.dense_index = None
    app.state.dense_lock = Lock()
    dense_dir = os.environ.get("MOVIE_SEARCH_DENSE_INDEX_DIR")
    if dense_dir and app.state.index is not None:
        try:
            app.state.dense_index = load_dense(dense_dir, app.state.index)
        except Exception:
            logger.exception("Could not load the configured dense index or model")
    elif not dense_dir:
        logger.info("MOVIE_SEARCH_DENSE_INDEX_DIR is not set; dense search is unavailable")
    try:
        app.state.rag_generator = ChatGenerator.from_environment()
    except GenerationUnavailable:
        logger.warning("Movie answer generation is not configured correctly")
        app.state.rag_generator = None
    yield
    app.state.rag_generator = None
    app.state.index = None
    app.state.dense_index = None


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


@app.post("/api/answers", response_model=AnswerResponse)
def movie_answer(payload: AnswerRequest, request: Request):
    index = request.app.state.index
    if index is None:
        raise HTTPException(status_code=503, detail="Search index unavailable")
    try:
        result = answer_question(payload.question, index, request.app.state.rag_generator,
                                 k1=payload.bm25.k1, b=payload.bm25.b)
    except GenerationUnavailable:
        raise HTTPException(status_code=503, detail="Movie answers are unavailable. Configure the generation service.")
    except GenerationError:
        logger.warning("Movie answer generation failed")
        raise HTTPException(status_code=502, detail="Movie answer generation failed. Please try again later.")
    return AnswerResponse(
        answer=result.answer, insufficient_evidence=result.insufficient_evidence,
        citation_ids=result.citation_ids,
        sources=[AnswerSource(rank=source.rank, score=source.score,
                              movie=Movie.model_validate(source.movie)) for source in result.sources],
    )


# Settings of the Dense run that was included in the judged development pool.
FROZEN_DENSE_SETTINGS = {
    "model_id": "sentence-transformers/all-MiniLM-L6-v2",
    "model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "document_version": 1, "document_fields": ["title", "overview"],
    "separator": "\n", "trim_text": True, "dimensions": 384,
    "max_tokens": 256, "dtype": "float32", "normalization": "l2",
    "pooling": "mean", "similarity": "cosine", "batch_size": 32, "device": "cpu",
}


def dense_evaluation_compatible(dense_index, lexical_index):
    if dense_index is None or lexical_index is None or dense_index.corpus_id != lexical_index.corpus_id:
        return False
    # load_dense_index validates the artifact against these runtime settings at startup.
    from movie_search.dense import model_settings
    return model_settings() == FROZEN_DENSE_SETTINGS


def development_queries():
    root = Path(__file__).resolve().parents[2] / "data/judgments"
    queries = [json.loads(line) for line in (root / "queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return [q["query"] for q in queries if q["split"] == "development"]


def evaluate_results(query, rows, index, limit):
    # Only exact development queries over the frozen corpus are comparable.
    if index.corpus_id != "539af9deb95e0b1320a6d854302b516e6052fb20b15f629447b0567debd96657" or limit < 5:
        return None
    root = Path(__file__).resolve().parents[2] / "data/judgments"
    try:
        queries = [json.loads(line) for line in (root / "queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        matching = [q for q in queries if q["split"] == "development" and q["query"] == query.strip()]
        if len(matching) != 1:
            return None
        with (root / "qrels.csv").open(encoding="utf-8", newline="") as file:
            judgments = {row["movie_id"]: int(row["relevance"]) for row in csv.DictReader(file) if row["query_id"] == matching[0]["query_id"]}
        ranked = [row["movie_id"] for row in rows[:5]]
        if not judgments or not relevant_ids(judgments) or any(movie_id not in judgments for movie_id in ranked):
            return None
        return Evaluation(ndcgAt5=ndcg_at_k(ranked, judgments, 5), precisionAt5=precision_at_k(ranked, judgments, 5), recallAt5=recall_at_k(ranked, judgments, 5), f1At5=f1_at_k(ranked, judgments, 5))
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Evaluation data unavailable or invalid")
        return None


@app.get("/api/evaluation-queries")
def evaluation_queries(request: Request):
    index = request.app.state.index
    if index is None:
        raise HTTPException(status_code=503, detail="Search index unavailable")
    try:
        queries = development_queries()
    except (OSError, ValueError, KeyError, TypeError):
        logger.warning("Evaluation query list unavailable or invalid")
        raise HTTPException(status_code=503, detail="Evaluation queries unavailable")

    available = []
    dense_index = request.app.state.dense_index
    dense_compatible = dense_evaluation_compatible(dense_index, index)
    for query in queries:
        tfidf = search(query, "tfidf", 5, index)
        bm25 = search(query, "bm25", 5, index, k1=FIXED_BM25_K1, b=FIXED_BM25_B)
        tfidf_available = evaluate_results(query, tfidf, index, 5) is not None
        bm25_available = evaluate_results(query, bm25, index, 5) is not None
        dense_available = False
        if dense_compatible:
            try:
                with request.app.state.dense_lock:
                    dense_rows = search(query, "dense", 5, dense_index)
                dense_available = evaluate_results(query, dense_rows, dense_index, 5) is not None
            except Exception:
                logger.warning("Could not check Dense evaluation availability")
        if tfidf_available or bm25_available or dense_available:
            available.append({"query": query, "tfidf": tfidf_available, "bm25": bm25_available, "dense": dense_available})
    return {"queries": available}


@app.post("/api/search", response_model=ComparisonResponse)
def compare_search(payload: SearchRequest, request: Request):
    index = request.app.state.index
    if index is None:
        raise HTTPException(status_code=503, detail="Search index unavailable")

    def timed_search(method: str, search_index):
        started = perf_counter()
        results = search(payload.query, method, payload.limit, search_index,
                         k1=payload.bm25.k1, b=payload.bm25.b)
        return results, (perf_counter() - started) * 1000

    def make_hits(results) -> list[SearchHit]:
        return [SearchHit(movie=Movie.model_validate(index.records[row["movie_id"]]),
                          score=row["score"]) for row in results]

    dense_result = DenseResult(hits=[], available=False)
    dense_index = request.app.state.dense_index
    if dense_index is not None:
        try:
            # The encoder is shared across requests; serialize its use.
            with request.app.state.dense_lock:
                dense_rows, dense_elapsed_ms = timed_search("dense", dense_index)
            dense_result = DenseResult(
                hits=make_hits(dense_rows), elapsed_ms=dense_elapsed_ms, available=True,
                evaluation=evaluate_results(payload.query, dense_rows, dense_index, payload.limit)
                if dense_evaluation_compatible(dense_index, index) else None,
            )
        except Exception:
            logger.exception("Dense search failed")

    tfidf_rows, tfidf_elapsed_ms = timed_search("tfidf", index)
    bm25_rows, bm25_elapsed_ms = timed_search("bm25", index)
    return ComparisonResponse(
        tfidf=MethodResult(hits=make_hits(tfidf_rows), elapsed_ms=tfidf_elapsed_ms, evaluation=evaluate_results(payload.query, tfidf_rows, index, payload.limit)),
        bm25=Bm25Result(hits=make_hits(bm25_rows), elapsed_ms=bm25_elapsed_ms, config=payload.bm25, evaluation=evaluate_results(payload.query, bm25_rows, index, payload.limit)),
        dense=dense_result,
    )
