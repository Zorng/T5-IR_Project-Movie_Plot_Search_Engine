export type Movie = {
  movie_id: string
  title: string
  overview: string
  genres: string[]
  keywords: string[]
  top_cast: string[]
  production_companies: string[]
}

export type SearchHit = { movie: Movie; score: number | null }
export type Evaluation = { ndcgAt5: number | null; precisionAt5: number | null; recallAt5: number | null; f1At5: number | null }
export type MethodResult = { hits: SearchHit[]; evaluation: Evaluation | null }
export type SearchComparison = { tfidf: MethodResult; bm25: MethodResult }

/** A frontend-facing contract; a backend adapter will map API responses to it. */
export interface MovieRepository {
  readonly mode: 'fixture' | 'live'
  compare(query: string, limit: number): Promise<SearchComparison>
}
