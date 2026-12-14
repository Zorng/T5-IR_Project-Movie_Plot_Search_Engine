import { useRef, useState, type FormEvent } from 'react'
import { movieRepository, type Evaluation, type MethodResult, type SearchComparison, type SearchHit } from './repository'
import './App.css'

type Method = 'TF-IDF' | 'BM25'
const methods: Method[] = ['TF-IDF', 'BM25']
const metrics: { label: string; key: keyof Evaluation }[] = [
  { label: 'NDCG@5', key: 'ndcgAt5' }, { label: 'Precision@5', key: 'precisionAt5' },
  { label: 'Recall@5', key: 'recallAt5' }, { label: 'F1@5', key: 'f1At5' },
]

function EvaluationPanel({ method, evaluation }: { method: Method; evaluation: Evaluation | null }) {
  return (
    <article className="panel evaluation-panel" aria-label={`${method} evaluation`}>
      <div className="panel-heading"><h3>{method}</h3><span className="status">{evaluation ? 'Available' : 'Not available'}</span></div>
      <div className="metric-grid">{metrics.map((metric) => (
        <div className="metric" key={metric.key}><span>{metric.label}</span><strong>{evaluation?.[metric.key]?.toFixed(3) ?? '—'}</strong></div>
      ))}</div>
    </article>
  )
}

function ResultsPanel({ method, results, searched }: { method: Method; results: SearchHit[]; searched: boolean }) {
  return (
    <article className="panel results-panel" aria-label={`${method} results`}>
      <div className="panel-heading"><h3>{method}</h3><span className="status">{movieRepository.mode === 'fixture' ? 'Not connected' : 'Live'}</span></div>
      <div className="table-scroll"><table>
        <thead><tr><th scope="col">Movie</th><th scope="col">Genre</th><th scope="col">Score</th></tr></thead>
        <tbody>{results.map(({ movie, score }) => (
          <tr key={movie.movie_id}>
            <td><strong>{movie.title}</strong><span className="movie-overview">{movie.overview}</span></td>
            <td>{movie.genres.join(', ') || '—'}</td><td>{score === null ? '—' : score.toFixed(3)}</td>
          </tr>
        ))}</tbody>
      </table></div>
      {results.length === 0 && <p className="table-empty">{searched ? 'No movies match this search.' : 'Enter a query to see sample matches.'}</p>}
    </article>
  )
}

function App() {
  const [query, setQuery] = useState('')
  const [comparison, setComparison] = useState<SearchComparison | null>(null)
  const [searched, setSearched] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const requestId = useRef(0)

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const currentRequest = ++requestId.current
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
      const response = await movieRepository.compare(trimmed, 10)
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
        <form className="search-form" onSubmit={handleSubmit}><label className="sr-only" htmlFor="query">Search movies</label><input id="query" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search by plot, actor, or production company" /><button type="submit" disabled={loading}>{loading ? 'Searching…' : 'Search'}</button></form>
        {error && <p className="search-error" role="alert">{error}</p>}
        <p className="helper">Try “space”, “Sam Kim”, or “Example Pictures”. Newer movies may be absent from the dataset.</p>
      </section>

      <section className="section" aria-labelledby="evaluation-title">
        <div className="section-heading"><div><span className="section-number">02</span><h2 id="evaluation-title">Evaluation</h2></div><p>Metrics require relevance judgments.</p></div>
        <div className="comparison-grid">{methods.map((method) => <EvaluationPanel key={method} method={method} evaluation={methodResult(method)?.evaluation ?? null} />)}</div>
      </section>

      <section className="section" aria-labelledby="results-title" aria-live="polite">
        <div className="section-heading"><div><span className="section-number">03</span><h2 id="results-title">Results</h2></div><p>{loading ? 'Searching…' : searched && comparison ? 'Results loaded' : 'Search to compare results'}</p></div>
        {movieRepository.mode === 'fixture' && <p className="results-note">Both tables currently show the same unranked fixture matches; they are not TF-IDF or BM25 results.</p>}
        <div className="comparison-grid">{methods.map((method) => <ResultsPanel key={method} method={method} results={methodResult(method)?.hits ?? []} searched={searched && !loading && !error} />)}</div>
      </section>
    </main>
  )
}

export default App
