// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import App from './App'

const movie = { movie_id: '1', title: 'Beyond the Stars', overview: 'A crew searches for a home in space.', genres: ['Science Fiction'], keywords: [], top_cast: [], production_companies: [] }

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn())
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute('open', '') }
})
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

describe('movie answers', () => {
  it('shares the input and switches between search and ask', async () => {
    render(<App />)
    const searchInput = screen.getByLabelText('Search movies') as HTMLInputElement
    fireEvent.change(searchInput, { target: { value: 'space exploration' } })
    fireEvent.click(screen.getByRole('radio', { name: 'Ask' }))
    expect((screen.getByLabelText('Ask a question about movies') as HTMLInputElement).value).toBe('space exploration')
    expect(screen.queryByLabelText('Search movies')).toBeNull()
    fireEvent.click(screen.getByRole('radio', { name: 'Search' }))
    expect((screen.getByLabelText('Search movies') as HTMLInputElement).value).toBe('space exploration')
    expect(screen.getByRole('button', { name: 'Search' })).toBeTruthy()
  })

  it('keeps search results when switching modes', async () => {
    const hits = [{ movie, score: 0.5 }]
    vi.mocked(fetch).mockImplementation((input) => {
      if (String(input).includes('/poster')) return Promise.resolve(new Response(JSON.stringify({ poster_url: null })))
      return Promise.resolve(new Response(JSON.stringify({ tfidf: { hits, evaluation: null, elapsed_ms: 1 }, bm25: { hits, evaluation: null, elapsed_ms: 1, config: { k1: 1.2, b: 0.5 } }, dense: { hits, evaluation: null, elapsed_ms: 1, available: true } })))
    })
    render(<App />)
    fireEvent.change(screen.getByLabelText('Search movies'), { target: { value: 'space' } })
    fireEvent.click(screen.getByRole('button', { name: 'Search' }))
    expect(JSON.parse(String(vi.mocked(fetch).mock.calls[0][1]?.body))).toEqual({ query: 'space', limit: 10 })
    expect(screen.queryByText('BM25 configuration')).toBeNull()
    expect(await screen.findByRole('button', { name: 'Beyond the Stars' })).toBeTruthy()
    fireEvent.click(screen.getByRole('radio', { name: 'Ask' }))
    expect(screen.queryByRole('button', { name: 'Beyond the Stars' })).toBeNull()
    fireEvent.click(screen.getByRole('radio', { name: 'Search' }))
    expect(screen.getByRole('button', { name: 'Beyond the Stars' })).toBeTruthy()
  })

  it('shows loading, a generated answer and clickable cited movie details', async () => {
    let finish!: (response: Response) => void
    vi.mocked(fetch).mockImplementation((input) => {
      if (String(input).includes('/poster')) return Promise.resolve(new Response(JSON.stringify({ poster_url: null })))
      return new Promise<Response>((resolve) => { finish = resolve })
    })
    render(<App />)
    fireEvent.click(screen.getByRole('radio', { name: 'Ask' }))
    fireEvent.change(screen.getByLabelText('Ask a question about movies'), { target: { value: 'Movies about space' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect(screen.getByRole('status').textContent).toContain('Finding an answer')
    expect(vi.mocked(fetch).mock.calls[0][0]).toBe('/api/answers')
    const body = JSON.parse(String(vi.mocked(fetch).mock.calls[0][1]?.body))
    expect(body).toEqual({ question: 'Movies about space' })
    finish(new Response(JSON.stringify({ answer: 'Beyond the Stars [1]', insufficient_evidence: false, citation_ids: ['1'], sources: [{ rank: 1, score: 1.2, movie }] })))
    const citation = await screen.findByRole('button', { name: 'Beyond the Stars [1]' })
    expect(screen.getByText('Answer')).toBeTruthy()
    fireEvent.click(citation)
    expect(screen.getByRole('dialog').getAttribute('aria-labelledby')).toBe('movie-dialog-title')
    expect(screen.getByText('Movie details')).toBeTruthy()
  })

  it('shows insufficient evidence without inventing citations', async () => {
    vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify({ answer: 'Not enough evidence.', insufficient_evidence: true, citation_ids: [], sources: [] })))
    render(<App />)
    fireEvent.click(screen.getByRole('radio', { name: 'Ask' }))
    fireEvent.change(screen.getByLabelText('Ask a question about movies'), { target: { value: 'A question' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect(await screen.findByText('Not enough evidence.')).toBeTruthy()
    expect(screen.getByText('Insufficient evidence')).toBeTruthy()
    expect(screen.queryByText('Sources')).toBeNull()
  })

  it('shows a service error and leaves search usable', async () => {
    vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify({ detail: 'Movie answers are unavailable.' }), { status: 503 }))
    render(<App />)
    fireEvent.click(screen.getByRole('radio', { name: 'Ask' }))
    fireEvent.change(screen.getByLabelText('Ask a question about movies'), { target: { value: 'A question' } })
    fireEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect((await screen.findByRole('alert')).textContent).toContain('Movie answers are unavailable')
    fireEvent.click(screen.getByRole('radio', { name: 'Search' }))
    expect(screen.getByRole('button', { name: 'Search' })).toBeTruthy()
  })
})

describe('evaluation query picker', () => {
  it('loads available queries and fills the shared search input', async () => {
    vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify({ queries: [
      { query: 'space exploration and survival', tfidf: true, bm25: true, dense: true },
      { query: 'aliens invade Earth', tfidf: true, bm25: false, dense: false },
    ] })))
    render(<App />)
    const toggle = screen.getByRole('button', { name: 'Queries for evaluation' })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    fireEvent.click(toggle)
    expect(await screen.findByText('space exploration and survival')).toBeTruthy()
    expect(screen.getByText('TF-IDF, BM25, Dense')).toBeTruthy()
    expect(toggle.getAttribute('aria-expanded')).toBe('true')
    expect(screen.getByText(/Select a query to fill the search bar/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Use evaluation query: space exploration and survival' }))
    expect((screen.getByLabelText('Search movies') as HTMLInputElement).value).toBe('space exploration and survival')
    expect(screen.queryByLabelText('b')).toBeNull()
    fireEvent.click(toggle)
    expect(screen.queryByText('space exploration and survival')).toBeNull()
  })

  it('shows a retryable message when the query list fails', async () => {
    vi.mocked(fetch).mockResolvedValue(new Response('{}', { status: 503 }))
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Queries for evaluation' }))
    expect((await screen.findByRole('alert')).textContent).toContain('Evaluation queries are unavailable')
  })
})
