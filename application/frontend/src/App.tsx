import { useEffect, useRef, useState, type FormEvent } from 'react'
import { movieRepository, type Bm25Config, type Evaluation, type MethodResult, type Movie, type SearchComparison, type SearchHit } from './repository'
import './App.css'

type Method = 'TF-IDF' | 'BM25'
const methods: Method[] = ['TF-IDF', 'BM25']
const PAGE_SIZE = 5
const metrics: { label: string; key: keyof Evaluation }[] = [
  { label: 'NDCG@5', key: 'ndcgAt5' }, { label: 'Precision@5', key: 'precisionAt5' },
  { label: 'Recall@5', key: 'recallAt5' }, { label: 'F1@5', key: 'f1At5' },
]

function EvaluationPanel({ method, evaluation, bm25Config }: { method: Method; evaluation: Evaluation | null; bm25Config: Bm25Config | null }) {
  return (
    <article className="panel evaluation-panel" aria-label={`${method} evaluation`}>
      <div className="panel-heading"><h3>{method}{method === 'BM25' && bm25Config && <span className="evaluation-config"> k1 = {bm25Config.k1}, b = {bm25Config.b}</span>}</h3><span className="status">{evaluation ? 'Available' : 'Not available'}</span></div>
      <div className="metric-grid">{metrics.map((metric) => (
        <div className="metric" key={metric.key}><span>{metric.label}</span><strong>{evaluation?.[metric.key]?.toFixed(3) ?? '—'}</strong></div>
      ))}</div>
    </article>
  )
}

function MovieDialog({ movie, onClose }: { movie: Movie; onClose: () => void }) {
  const dialogRef = useRef<HTMLDialogElement>(null)

  useEffect(() => {
    dialogRef.current?.showModal()
  }, [])

  const list = (values?: string[]) => values?.length ? values.join(', ') : 'Not available'
  const fields = [
    ['Movie ID', movie.movie_id],
    ['Overview', movie.overview || 'Not available'],
    ['Genres', list(movie.genres)],
    ['Keywords', list(movie.keywords)],
    ['Cast', list(movie.top_cast)],
    ['Production companies', list(movie.production_companies)],
    ['Producers', list(movie.producers)],
    ['Budget', movie.budget == null ? 'Not available' : new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 }).format(movie.budget)],
    ['Release date', movie.release_date || 'Not available'],
    ['Runtime', movie.runtime_minutes == null ? 'Not available' : `${movie.runtime_minutes} minutes`],
  ]

  return (
    <dialog ref={dialogRef} className="movie-dialog" aria-labelledby="movie-dialog-title" onClose={onClose}>
      <div className="dialog-heading"><div><p className="dialog-label">Movie details</p><h2 id="movie-dialog-title">{movie.title}</h2></div><form method="dialog"><button className="dialog-close" aria-label="Close movie details">×</button></form></div>
      <dl className="movie-details">{fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    </dialog>
  )
}

function ResultsPanel({ method, results, searched, onSelect }: { method: Method; results: SearchHit[]; searched: boolean; onSelect: (movie: Movie) => void }) {
  const [page, setPage] = useState(1)
  const pageCount = Math.max(1, Math.ceil(results.length / PAGE_SIZE))
  const currentPage = Math.min(page, pageCount)
  const start = (currentPage - 1) * PAGE_SIZE
  const visibleResults = results.slice(start, start + PAGE_SIZE)

  return (
    <article className="panel results-panel" aria-label={`${method} results`}>
      <div className="panel-heading"><h3>{method}</h3><span className="status">{movieRepository.mode === 'fixture' ? 'Not connected' : 'Live'}</span></div>
      <div className="table-scroll"><table>
        <thead><tr><th scope="col">Movie</th><th scope="col">Genre</th><th scope="col">Score</th></tr></thead>
        <tbody>{visibleResults.map(({ movie, score }) => (
          <tr key={movie.movie_id} onClick={() => onSelect(movie)} className="movie-row">
            <td><button type="button" className="movie-link" onClick={(event) => { event.stopPropagation(); onSelect(movie) }}>{movie.title}</button><span className="movie-overview">{movie.overview}</span></td>
            <td>{movie.genres.join(', ') || '—'}</td><td>{score === null ? '—' : score.toFixed(3)}</td>
          </tr>
        ))}</tbody>
      </table></div>
      {results.length === 0 && <p className="table-empty">{searched ? 'No movies match this search.' : 'Enter a query to see sample matches.'}</p>}
      {results.length > 0 && <nav className="pagination" aria-label={`${method} result pages`}>
        <span>Showing {start + 1}–{Math.min(start + PAGE_SIZE, results.length)} of {results.length}</span>
        <div className="pagination-controls">
          <button type="button" onClick={() => setPage(currentPage - 1)} disabled={currentPage === 1} aria-label={`Previous ${method} results page`}>Previous</button>
          <span aria-live="polite">{currentPage} / {pageCount}</span>
          <button type="button" onClick={() => setPage(currentPage + 1)} disabled={currentPage === pageCount} aria-label={`Next ${method} results page`}>Next</button>
        </div>
      </nav>}
    </article>
  )
}

function App() {
  const [selectedMovie, setSelectedMovie] = useState<Movie | null>(null)
  const [query, setQuery] = useState('')
  const [k1, setK1] = useState('1.2')
  const [b, setB] = useState('0.75')
  const [comparison, setComparison] = useState<SearchComparison | null>(null)
  const [searched, setSearched] = useState(false)
  const [searchVersion, setSearchVersion] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const requestId = useRef(0)

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const parsedK1 = Number(k1)
    const parsedB = Number(b)
    if (!k1.trim() || !b.trim() || !Number.isFinite(parsedK1) || parsedK1 < 0 || !Number.isFinite(parsedB) || parsedB < 0 || parsedB > 1) {
      setError('Enter k1 as a non-negative number and b between 0 and 1.')
      return
    }
    const currentRequest = ++requestId.current
    setSearchVersion(currentRequest)
    const trimmed = query.trim()
    setError(null)
    setComparison(null)
    setSearched(Boolean(trimmed))
    if (!trimmed) {
      setLoading(false)
      return
    }
    setLoading(true)
    try {
      const response = await movieRepository.compare(trimmed, 10, { k1: parsedK1, b: parsedB })
      if (requestId.current === currentRequest) setComparison(response)
    } catch {
      if (requestId.current === currentRequest) setError('Search is unavailable. Please try again.')
    } finally {
      if (requestId.current === currentRequest) setLoading(false)
    }
  }

  function methodResult(method: Method): MethodResult | null {
    return comparison?.[method === 'TF-IDF' ? 'tfidf' : 'bm25'] ?? null
  }

  return (
    <main className="app-shell">
      <header className="app-header"><div><p className="overline">INFORMATION RETRIEVAL PROJECT · GROUP 5</p><h1>Movie search</h1></div>{movieRepository.mode === 'fixture' && <span className="preview-badge">Fixture preview</span>}</header>
      {movieRepository.mode === 'fixture' && <p className="preview-note" role="note">Preview uses fictional sample records and a simple text filter. Rankings, scores and evaluation metrics will appear when retrieval and judgments are connected.</p>}

      <section className="section search-section" aria-labelledby="search-title">
        <div className="section-heading"><div><span className="section-number">01</span><h2 id="search-title">Search</h2></div></div>
        <form className="search-form" onSubmit={handleSubmit}><label className="sr-only" htmlFor="query">Search movies</label><input id="query" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search by plot, actor, or production company" /><button type="submit" disabled={loading}>{loading ? 'Searching…' : 'Search'}</button>
          <fieldset className="bm25-config"><legend>BM25 configuration</legend><label htmlFor="k1">k1<input id="k1" type="number" min="0" step="any" required value={k1} onChange={(event) => setK1(event.target.value)} /></label><label htmlFor="b">b<input id="b" type="number" min="0" max="1" step="any" required value={b} onChange={(event) => setB(event.target.value)} /></label><span>Used for the next search.</span></fieldset>
        </form>
        {error && <p className="search-error" role="alert">{error}</p>}
        <p className="helper">Try “space”, “Sam Kim”, or “Example Pictures”. Newer movies may be absent from the dataset.</p>
      </section>

      <section className="section" aria-labelledby="evaluation-title">
        <div className="section-heading"><div><span className="section-number">02</span><h2 id="evaluation-title">Evaluation</h2></div><p>Metrics require relevance judgments.</p></div>
        <div className="comparison-grid">{methods.map((method) => <EvaluationPanel key={method} method={method} evaluation={methodResult(method)?.evaluation ?? null} bm25Config={comparison?.bm25.config ?? null} />)}</div>
      </section>

      <section className="section" aria-labelledby="results-title" aria-live="polite">
        <div className="section-heading"><div><span className="section-number">03</span><h2 id="results-title">Results</h2></div><p>{loading ? 'Searching…' : searched && comparison ? 'Results loaded' : 'Search to compare results'}</p></div>
        {movieRepository.mode === 'fixture' && <p className="results-note">Both tables currently show the same unranked fixture matches; they are not TF-IDF or BM25 results.</p>}
        <div className="comparison-grid">{methods.map((method) => <ResultsPanel key={`${method}-${searchVersion}`} method={method} results={methodResult(method)?.hits ?? []} searched={searched && !loading && !error} onSelect={setSelectedMovie} />)}</div>
      </section>
      {selectedMovie && <MovieDialog movie={selectedMovie} onClose={() => setSelectedMovie(null)} />}
    </main>
  )
}

export default App
