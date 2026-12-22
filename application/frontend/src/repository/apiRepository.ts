import type { EvaluationQuery, MovieAnswer, MovieRepository, SearchComparison } from './types'

/** The Vite proxy forwards this same-origin request to FastAPI in development. */
export const apiRepository: MovieRepository = {
  mode: 'live',
  async evaluationQueries() {
    const response = await fetch('/api/evaluation-queries')
    if (!response.ok) throw new Error('Evaluation queries are unavailable. Please try again.')
    const data = await response.json() as { queries: EvaluationQuery[] }
    return data.queries
  },
  async answer(question, bm25) {
    const response = await fetch('/api/answers', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, bm25 }),
    })
    if (!response.ok) {
      const data: unknown = await response.json().catch(() => null)
      const detail = data && typeof data === 'object' && 'detail' in data ? data.detail : null
      throw new Error(typeof detail === 'string' ? detail : 'Movie answers are unavailable. Please try again.')
    }
    return await response.json() as MovieAnswer
  },
  async getPosterUrl(movieId, signal) {
    const response = await fetch(`/api/movies/${encodeURIComponent(movieId)}/poster`, { signal })
    if (!response.ok) throw new Error(`Poster request failed (HTTP ${response.status})`)
    const data = await response.json() as { poster_url: string | null }
    return data.poster_url
  },
  async compare(query, limit, bm25) {
    const response = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, limit, bm25 }),
    })
    if (!response.ok) {
      throw new Error(`Search request failed (HTTP ${response.status})`)
    }
    return await response.json() as SearchComparison
  },
}
