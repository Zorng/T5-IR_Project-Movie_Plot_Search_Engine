"""Request and response shapes for the comparison API."""

from pydantic import BaseModel, ConfigDict, Field

from movie_search.rag import MAX_QUERY_LENGTH


FIXED_BM25_K1 = 1.2
FIXED_BM25_B = 0.5


class Bm25Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    k1: float = Field(default=FIXED_BM25_K1, ge=FIXED_BM25_K1, le=FIXED_BM25_K1)
    b: float = Field(default=FIXED_BM25_B, ge=FIXED_BM25_B, le=FIXED_BM25_B)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    limit: int = Field(default=10, gt=0, le=100, strict=True)
    bm25: Bm25Config = Field(default_factory=Bm25Config)


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH)
    bm25: Bm25Config = Field(default_factory=Bm25Config)


class Movie(BaseModel):
    movie_id: str
    title: str
    overview: str
    genres: list[str]
    keywords: list[str]
    top_cast: list[str]
    production_companies: list[str]
    character_names: list[str] = Field(default_factory=list)
    producers: list[str] = Field(default_factory=list)
    budget: int | None = None
    release_date: str | None = None
    runtime_minutes: float | None = None


class SearchHit(BaseModel):
    movie: Movie
    score: float


class Evaluation(BaseModel):
    ndcgAt5: float | None
    precisionAt5: float | None
    recallAt5: float | None
    f1At5: float | None


class MethodResult(BaseModel):
    hits: list[SearchHit]
    evaluation: Evaluation | None = None
    elapsed_ms: float | None = Field(default=None, ge=0)


class Bm25Result(MethodResult):
    config: Bm25Config


class DenseResult(MethodResult):
    available: bool


class ComparisonResponse(BaseModel):
    tfidf: MethodResult
    bm25: Bm25Result
    dense: DenseResult


class AnswerSource(BaseModel):
    rank: int
    score: float
    movie: Movie


class AnswerResponse(BaseModel):
    answer: str
    insufficient_evidence: bool
    citation_ids: list[str]
    sources: list[AnswerSource]
