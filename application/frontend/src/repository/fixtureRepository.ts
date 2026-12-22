import fixtureText from '../../../../data/fixtures/movies.jsonl?raw'
import type { Movie, MovieRepository, SearchHit } from './types'

const movies: Movie[] = fixtureText.trim().split('\n').map((line) => JSON.parse(line) as Movie)

/** Preview-only filtering. It is not a ranking or evaluation implementation. */
export const fixtureRepository: MovieRepository = {
  mode: 'fixture',
  async evaluationQueries() { return [] },
  async answer() { throw new Error('Movie answers are unavailable in fixture preview.') },
  async getPosterUrl() { return null },
  async compare(query, limit, bm25) {
    if (!Number.isFinite(bm25.k1) || bm25.k1 < 0 || !Number.isFinite(bm25.b) || bm25.b < 0 || bm25.b > 1) throw new RangeError('Invalid BM25 parameters')
    const words = query.toLowerCase().trim().split(/\s+/).filter(Boolean)
    if (!Number.isInteger(limit) || limit < 1) throw new RangeError('Limit must be a positive integer')
    const hits: SearchHit[] = words.length === 0 ? [] : movies.filter((movie) => {
      const text = [movie.title, movie.overview, ...movie.genres, ...movie.keywords, ...movie.top_cast, ...movie.production_companies].join(' ').toLowerCase()
      return words.every((word) => text.includes(word))
    }).slice(0, limit).map((movie) => ({ movie, score: null }))
    return {
      tfidf: { hits: [...hits], evaluation: null, elapsed_ms: null },
      bm25: { hits: [...hits], evaluation: null, elapsed_ms: null, config: { ...bm25 } },
      dense: { hits: [], evaluation: null, elapsed_ms: null, available: false },
    }
  },
}
