import type { MovieRepository, SearchComparison } from './types'

/** The Vite proxy forwards this same-origin request to FastAPI in development. */
export const apiRepository: MovieRepository = {
  mode: 'live',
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
