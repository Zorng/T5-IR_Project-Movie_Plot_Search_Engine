export type Movie = {
  movie_id: string
  title: string
  overview: string
  genres: string[]
  keywords: string[]
  top_cast: string[]
  production_companies: string[]
  producers?: string[]
  budget?: number | null
  release_date?: string | null
  runtime_minutes?: number | null
}

export type SearchHit = { movie: Movie; score: number | null }
export type Evaluation = { ndcgAt5: number | null; precisionAt5: number | null; recallAt5: number | null; f1At5: number | null }
export type MethodResult = { hits: SearchHit[]; evaluation: Evaluation | null; elapsed_ms: number | null }
export type Bm25Config = { k1: number; b: number }
export type AnswerSource = { rank: number; score: number; movie: Movie }
export type MovieAnswer = { answer: string; insufficient_evidence: boolean; citation_ids: string[]; sources: AnswerSource[] }
export type EvaluationQuery = { query: string; tfidf: boolean; bm25: boolean }
export type SearchComparison = { tfidf: MethodResult; bm25: MethodResult & { config: Bm25Config }; dense: MethodResult & { available: boolean } }

/** A frontend-facing contract; a backend adapter will map API responses to it. */
export interface MovieRepository {
  readonly mode: 'fixture' | 'live'
  compare(query: string, limit: number, bm25: Bm25Config): Promise<SearchComparison>
  answer(question: string, bm25: Bm25Config): Promise<MovieAnswer>
  evaluationQueries(): Promise<EvaluationQuery[]>
  getPosterUrl(movieId: string, signal?: AbortSignal): Promise<string | null>
}
