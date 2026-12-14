import { useState, type FormEvent } from 'react'
import fixtureText from '../../../data/fixtures/movies.jsonl?raw'
import './App.css'

type Movie = {
  movie_id: string
  title: string
  overview: string
  genres: string[]
  keywords: string[]
  top_cast: string[]
  production_companies: string[]
}

type Method = 'TF-IDF' | 'BM25'
const movies = fixtureText.trim().split('\n').map((line) => JSON.parse(line) as Movie)
const methods: Method[] = ['TF-IDF', 'BM25']
const metrics = ['NDCG@5', 'Precision@5', 'Recall@5', 'F1@5']

function EvaluationPanel({ method }: { method: Method }) {
  return (
    <article className="panel evaluation-panel" aria-label={`${method} evaluation`}>
      <div className="panel-heading"><h3>{method}</h3><span className="status">Not available</span></div>
      <div className="metric-grid">{metrics.map((metric) => (
        <div className="metric" key={metric}><span>{metric}</span><strong aria-label="Not available">—</strong></div>
      ))}</div>
    </article>
  )
}

function ResultsPanel({ method, results, searched }: { method: Method; results: Movie[]; searched: boolean }) {
  return (
    <article className="panel results-panel" aria-label={`${method} results`}>
      <div className="panel-heading"><h3>{method}</h3><span className="status">Not connected</span></div>
      <div className="table-scroll"><table>
        <thead><tr><th scope="col">Movie</th><th scope="col">Genre</th><th scope="col">Score</th></tr></thead>
        <tbody>{results.map((movie) => (
          <tr key={movie.movie_id}>
            <td><strong>{movie.title}</strong><span className="movie-overview">{movie.overview}</span></td>
            <td>{movie.genres.join(', ') || '—'}</td><td>—</td>
          </tr>
        ))}</tbody>
      </table></div>
      {results.length === 0 && <p className="table-empty">{searched ? 'No sample movies match this search.' : 'Enter a query to see sample matches.'}</p>}
    </article>
  )
}

function App() {
  const [query, setQuery] = useState('')
  const [submitted, setSubmitted] = useState('')
  const [searched, setSearched] = useState(false)

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSubmitted(query.trim())
    setSearched(Boolean(query.trim()))
  }

  const words = submitted.toLowerCase().split(/\s+/).filter(Boolean)
  const results = words.length === 0 ? [] : movies.filter((movie) => {
    const text = [movie.title, movie.overview, ...movie.genres, ...movie.keywords, ...movie.top_cast, ...movie.production_companies].join(' ').toLowerCase()
    return words.every((word) => text.includes(word))
  })

  return (
    <main className="app-shell">
      <header className="app-header"><div><p className="overline">INFORMATION RETRIEVAL PROJECT · GROUP 5</p><h1>Movie search</h1></div><span className="preview-badge">Fixture preview</span></header>
      <p className="preview-note" role="note">Preview uses fictional sample records and a simple text filter. Rankings, scores and evaluation metrics will appear when retrieval and judgments are connected.</p>

      <section className="section search-section" aria-labelledby="search-title">
        <div className="section-heading"><div><span className="section-number">01</span><h2 id="search-title">Search</h2></div></div>
        <form className="search-form" onSubmit={handleSubmit}><label className="sr-only" htmlFor="query">Search movies</label><input id="query" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search by plot, actor, or production company" /><button type="submit">Search</button></form>
        <p className="helper">Try “space”, “Sam Kim”, or “Example Pictures”. Newer movies may be absent from the dataset.</p>
      </section>

      <section className="section" aria-labelledby="evaluation-title">
        <div className="section-heading"><div><span className="section-number">02</span><h2 id="evaluation-title">Evaluation</h2></div><p>Metrics require relevance judgments.</p></div>
        <div className="comparison-grid">{methods.map((method) => <EvaluationPanel key={method} method={method} />)}</div>
      </section>

      <section className="section" aria-labelledby="results-title" aria-live="polite">
        <div className="section-heading"><div><span className="section-number">03</span><h2 id="results-title">Results</h2></div><p>{searched ? `${results.length} sample ${results.length === 1 ? 'match' : 'matches'}` : 'Search to compare results'}</p></div>
        <p className="results-note">Both tables currently show the same unranked fixture matches; they are not TF-IDF or BM25 results.</p>
        <div className="comparison-grid">{methods.map((method) => <ResultsPanel key={method} method={method} results={results} searched={searched} />)}</div>
      </section>
    </main>
  )
}

export default App
