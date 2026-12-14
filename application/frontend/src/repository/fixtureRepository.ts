import fixtureText from '../../../../data/fixtures/movies.jsonl?raw'
import type { Movie, MovieRepository, SearchHit } from './types'

const movies: Movie[] = fixtureText.trim().split('\n').map((line) => JSON.parse(line) as Movie)

/** Preview-only filtering. It is not a ranking or evaluation implementation. */
export const fixtureRepository: MovieRepository = {
  mode: 'fixture',
  async compare(query, limit) {
    const words = query.toLowerCase().trim().split(/\s+/).filter(Boolean)
    if (!Number.isInteger(limit) || limit < 1) throw new RangeError('Limit must be a positive integer')
    const hits: SearchHit[] = words.length === 0 ? [] : movies.filter((movie) => {
      const text = [movie.title, movie.overview, ...movie.genres, ...movie.keywords, ...movie.top_cast, ...movie.production_companies].join(' ').toLowerCase()
      return words.every((word) => text.includes(word))
    }).slice(0, limit).map((movie) => ({ movie, score: null }))
    return {
      tfidf: { hits: [...hits], evaluation: null },
      bm25: { hits: [...hits], evaluation: null },
    }
  },
}
