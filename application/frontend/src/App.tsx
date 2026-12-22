import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { movieRepository, type Bm25Config, type Evaluation, type EvaluationQuery, type MethodResult, type Movie, type MovieAnswer, type SearchComparison, type SearchHit } from './repository'
import './App.css'

type Method = 'TF-IDF' | 'BM25' | 'Dense'
const methods: Method[] = ['TF-IDF', 'BM25', 'Dense']
const PAGE_SIZE = 5
const metrics: { label: string; key: keyof Evaluation }[] = [
  { label: 'NDCG@5', key: 'ndcgAt5' }, { label: 'Precision@5', key: 'precisionAt5' },
  { label: 'Recall@5', key: 'recallAt5' }, { label: 'F1@5', key: 'f1At5' },
]

function EvaluationPanel({ method, evaluation, bm25Config }: { method: Method; evaluation: Evaluation | null; bm25Config: Bm25Config | null }) {
  return (
    <article className="panel evaluation-panel" aria-label={`${method} evaluation`}>
      <div className="panel-heading"><h3>{method}{method === 'BM25' && bm25Config && <span className="evaluation-config"> k1 = {bm25Config.k1}, b = {bm25Config.b}</span>}</h3></div>
      <div className="metric-grid">{metrics.map((metric) => (
        <div className="metric" key={metric.key}><span>{metric.label}</span><strong>{evaluation?.[metric.key]?.toFixed(3) ?? '—'}</strong></div>
      ))}</div>
    </article>
  )
}

function MoviePoster({ movie, thumbnail = false }: { movie: Movie; thumbnail?: boolean }) {
  const [poster, setPoster] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const controller = new AbortController()
    movieRepository.getPosterUrl(movie.movie_id, controller.signal)
      .then((url) => { if (!controller.signal.aborted) setPoster(url) })
      .catch(() => { if (!controller.signal.aborted) setPoster(null) })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [movie.movie_id])

  return <div className={thumbnail ? "movie-poster poster-thumbnail" : "movie-poster"}>
    {poster ? <img src={poster} alt={thumbnail ? "" : `${movie.title} poster`} onError={() => setPoster(null)} /> :
      <span aria-label={loading ? "Loading poster" : "Poster unavailable"}>{thumbnail ? '—' : loading ? 'Loading poster…' : 'Poster unavailable'}</span>}
  </div>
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
      <MoviePoster key={movie.movie_id} movie={movie} />
      <dl className="movie-details">{fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    </dialog>
  )
}

function ResultsPanel({ method, results, searched, onSelect, active, unavailable }: { method: Method; results: SearchHit[]; searched: boolean; onSelect: (movie: Movie) => void; active: boolean; unavailable: boolean }) {
  const [page, setPage] = useState(1)
  const pageCount = Math.max(1, Math.ceil(results.length / PAGE_SIZE))
  const currentPage = Math.min(page, pageCount)
  const start = (currentPage - 1) * PAGE_SIZE
  const visibleResults = results.slice(start, start + PAGE_SIZE)

  return (
    <article className="panel results-panel" role="tabpanel" id={`panel-${method}`} aria-labelledby={`tab-${method}`} hidden={!active}>
      {active && <>
      <div className="table-scroll"><table>
        <thead><tr><th scope="col">Movie</th><th scope="col">Genre</th><th scope="col">Score</th></tr></thead>
        <tbody>{visibleResults.map(({ movie, score }) => (
          <tr key={movie.movie_id} onClick={() => onSelect(movie)} className="movie-row">
            <td><div className="movie-cell"><MoviePoster movie={movie} thumbnail /><div className="movie-summary"><button type="button" className="movie-link" onClick={(event) => { event.stopPropagation(); onSelect(movie) }}>{movie.title}</button><span className="movie-overview">{movie.overview}</span></div></div></td>
            <td><span className="movie-genres">{movie.genres.join(', ') || '—'}</span></td><td><span className="movie-score">{score === null ? '—' : score.toFixed(3)}</span></td>
          </tr>
        ))}</tbody>
      </table></div>
      {results.length === 0 && <p className="table-empty">{unavailable ? 'Dense search is unavailable. Check the backend configuration.' : searched ? 'No movies match this search.' : 'Enter a query to see results.'}</p>}
      {results.length > 0 && <nav className="pagination" aria-label={`${method} result pages`}>
        <span>Showing {start + 1}–{Math.min(start + PAGE_SIZE, results.length)} of {results.length}</span>
        <div className="pagination-controls">
          <button type="button" onClick={() => setPage(currentPage - 1)} disabled={currentPage === 1} aria-label={`Previous ${method} results page`}>Previous</button>
          <span aria-live="polite">{currentPage} / {pageCount}</span>
          <button type="button" onClick={() => setPage(currentPage + 1)} disabled={currentPage === pageCount} aria-label={`Next ${method} results page`}>Next</button>
        </div>
      </nav>}
      </>}
    </article>
  )
}

function AnswerResult({ result, question, onSelect }: { result: MovieAnswer; question: string; onSelect: (movie: Movie) => void }) {
  const citedSources = result.sources.filter((source) => result.citation_ids.includes(source.movie.movie_id))
  return <div className="panel answer-result" aria-live="polite">
    <h3>{result.insufficient_evidence ? 'Insufficient evidence' : 'Answer'}</h3>
    <p className="answer-question">{question}</p>
    <p className="answer-text">{result.answer}</p>
    {citedSources.length > 0 && <div className="answer-sources"><h4>Sources</h4><ul>{citedSources.map(({ movie }) => <li key={movie.movie_id}><button type="button" onClick={() => onSelect(movie)}>{movie.title} [{movie.movie_id}]</button></li>)}</ul></div>}
  </div>
}

function App() {
  const [selectedMovie, setSelectedMovie] = useState<Movie | null>(null)
  const [activeMethod, setActiveMethod] = useState<Method>('TF-IDF')
  const [query, setQuery] = useState('')
  const [mode, setMode] = useState<'search' | 'ask'>('search')
  const [answer, setAnswer] = useState<MovieAnswer | null>(null)
  const [answerQuestion, setAnswerQuestion] = useState('')
  const [answerLoading, setAnswerLoading] = useState(false)
  const [answerError, setAnswerError] = useState<string | null>(null)
  const [k1, setK1] = useState('1.2')
  const [b, setB] = useState('0.75')
  const [comparison, setComparison] = useState<SearchComparison | null>(null)
  const [showEvaluationQueries, setShowEvaluationQueries] = useState(false)
  const [evaluationQueries, setEvaluationQueries] = useState<EvaluationQuery[] | null>(null)
  const [queriesLoading, setQueriesLoading] = useState(false)
  const [queriesError, setQueriesError] = useState<string | null>(null)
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
      const message = 'Enter k1 as a non-negative number and b between 0 and 1.'
      if (mode === 'ask') setAnswerError(message)
      else setError(message)
      return
    }
    if (mode === 'ask') {
      const question = query.trim()
      if (!question) { setAnswerError('Enter a question.'); return }
      if (question.length > 500) { setAnswerError('Enter a question of at most 500 characters.'); return }
      setAnswerLoading(true)
      setAnswerError(null)
      setAnswer(null)
      setAnswerQuestion(question)
      try {
        setAnswer(await movieRepository.answer(question, { k1: parsedK1, b: parsedB }))
      } catch (reason) {
        setAnswerError(reason instanceof Error ? reason.message : 'Movie answers are unavailable. Please try again.')
      } finally {
        setAnswerLoading(false)
      }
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

  async function toggleEvaluationQueries() {
    const show = !showEvaluationQueries
    setShowEvaluationQueries(show)
    if (!show || evaluationQueries !== null || queriesLoading) return
    setQueriesLoading(true)
    setQueriesError(null)
    try {
      setEvaluationQueries(await movieRepository.evaluationQueries())
    } catch {
      setQueriesError('Evaluation queries are unavailable. Please try again.')
    } finally {
      setQueriesLoading(false)
    }
  }

  function handleTabKey(event: KeyboardEvent<HTMLButtonElement>) {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
    event.preventDefault()
    const index = methods.indexOf(activeMethod)
    const next = event.key === 'Home' ? methods[0] : event.key === 'End' ? methods[methods.length - 1] : methods[(index + (event.key === 'ArrowRight' ? 1 : methods.length - 1)) % methods.length]
    setActiveMethod(next)
    document.getElementById(`tab-${next}`)?.focus()
  }

  function methodResult(method: Method): MethodResult | null {
    return comparison?.[method === 'TF-IDF' ? 'tfidf' : method === 'BM25' ? 'bm25' : 'dense'] ?? null
  }

  return (
    <main className="app-shell">
      <header className="app-header"><div><p className="overline">INFORMATION RETRIEVAL PROJECT · GROUP 5</p><h1>Movie search</h1></div>{movieRepository.mode === 'fixture' && <span className="preview-badge">Fixture preview</span>}</header>
      {movieRepository.mode === 'fixture' && <p className="preview-note" role="note">Preview uses fictional sample records and a simple text filter. Rankings, scores and evaluation metrics will appear when retrieval and judgments are connected.</p>}

      <section className="section search-section" aria-labelledby="search-title">
        <div className="section-heading"><div><span className="section-number">01</span><h2 id="search-title">{mode === 'search' ? 'Search' : 'Ask'}</h2></div></div>
        <fieldset className="mode-toggle"><legend className="sr-only">Choose search or ask</legend>
          <label><input type="radio" name="mode" value="search" checked={mode === 'search'} onChange={() => setMode('search')} /><span>Search</span></label>
          <label><input type="radio" name="mode" value="ask" checked={mode === 'ask'} onChange={() => setMode('ask')} /><span>Ask</span></label>
        </fieldset>
        <form className="search-form" onSubmit={handleSubmit}><label className="sr-only" htmlFor="query">{mode === 'search' ? 'Search movies' : 'Ask a question about movies'}</label><input id="query" value={query} onChange={(event) => setQuery(event.target.value)} placeholder={mode === 'search' ? 'Search by plot, actor, or production company' : 'Ask a question about movies'} maxLength={mode === 'ask' ? 500 : undefined} /><button type="submit" disabled={mode === 'search' ? loading : answerLoading}>{mode === 'search' ? loading ? 'Searching…' : 'Search' : answerLoading ? 'Finding an answer…' : 'Ask'}</button>
          <fieldset className="bm25-config"><legend>BM25 configuration</legend><label htmlFor="k1">k1<input id="k1" type="number" min="0" step="any" required value={k1} onChange={(event) => setK1(event.target.value)} /></label><label htmlFor="b">b<input id="b" type="number" min="0" max="1" step="any" required value={b} onChange={(event) => setB(event.target.value)} /></label><span>Used for the next request.</span></fieldset>
        </form>
        {mode === 'search' && error && <p className="search-error" role="alert">{error}</p>}
        {mode === 'ask' && answerError && <p className="search-error" role="alert">{answerError}</p>}
        <p className="helper">{mode === 'search' ? 'Search by plot, actor, production company or character. Newer movies may be absent from the dataset.' : 'Answers use the current BM25 settings and retrieved movie records.'}</p>
        {mode === 'ask' && answerLoading && <p className="answer-status" role="status">Finding an answer…</p>}
        {mode === 'ask' && answer && <AnswerResult result={answer} question={answerQuestion} onSelect={setSelectedMovie} />}
      </section>

      <div hidden={mode !== 'search'}>
      <section className="section" aria-labelledby="evaluation-title">
        <div className="section-heading"><div><span className="section-number">02</span><h2 id="evaluation-title">Evaluation</h2></div><p>Exact judged development queries only. Recall and F1 use the judged pool; BM25 requires k1 = 1.2, b = 0.5.</p></div>
        <button type="button" className="evaluation-queries-toggle" aria-expanded={showEvaluationQueries} aria-controls="evaluation-query-list" onClick={toggleEvaluationQueries}>Queries for evaluation</button>
        {showEvaluationQueries && <div id="evaluation-query-list" className="evaluation-queries panel">
          <p>Select a query to fill the search bar. For BM25 evaluation, use k1 = 1.2 and b = 0.5, then search.</p>
          {queriesLoading && <p role="status">Loading queries…</p>}
          {queriesError && <p className="search-error" role="alert">{queriesError}</p>}
          {evaluationQueries?.length === 0 && <p>No evaluation queries are available for this index.</p>}
          {evaluationQueries && evaluationQueries.length > 0 && <ul>{evaluationQueries.map((item) => <li key={item.query}>
            <span>{item.query}</span><span className="query-methods">{[item.tfidf && 'TF-IDF', item.bm25 && 'BM25'].filter(Boolean).join(', ')}</span>
            <button type="button" onClick={() => setQuery(item.query)} aria-label={`Use evaluation query: ${item.query}`}>Use</button>
          </li>)}</ul>}
        </div>}
        <div className="comparison-grid evaluation-grid">{methods.map((method) => <EvaluationPanel key={method} method={method} evaluation={methodResult(method)?.evaluation ?? null} bm25Config={comparison?.bm25.config ?? null} />)}</div>
      </section>

      <section className="section" aria-labelledby="results-title" aria-live="polite">
        <div className="section-heading"><div><span className="section-number">03</span><h2 id="results-title">Results</h2></div><p>{loading ? 'Searching…' : searched && comparison ? 'Results loaded' : 'Search to compare results'}</p></div>
        {movieRepository.mode === 'fixture' && <p className="results-note">The lexical tabs show the same unranked fixture matches; dense search is unavailable in fixture preview.</p>}
        <div className="results-tabs" role="tablist" aria-label="Retrieval method">
          {methods.map((method) => <button key={method} type="button" role="tab" id={`tab-${method}`} aria-controls={`panel-${method}`} aria-selected={activeMethod === method} tabIndex={activeMethod === method ? 0 : -1} onClick={() => setActiveMethod(method)} onKeyDown={handleTabKey}>{method}{typeof methodResult(method)?.elapsed_ms === 'number' && <span className="retrieval-time">{methodResult(method)!.elapsed_ms!.toFixed(1)} ms</span>}</button>)}
        </div>
        {comparison && <p className="timing-note">Server retrieval time, excluding network and image loading.</p>}
        {methods.map((method) => <ResultsPanel key={`${method}-${searchVersion}`} method={method} results={methodResult(method)?.hits ?? []} searched={searched && !loading && !error} onSelect={setSelectedMovie} active={activeMethod === method} unavailable={method === 'Dense' && (movieRepository.mode === 'fixture' || (comparison !== null && !comparison.dense.available))} />)}
      </section>
      </div>
      <footer className="credits" aria-label="Credits">
        <h2>Credits</h2>
        <a href="https://www.themoviedb.org" target="_blank" rel="noreferrer"><img src="https://www.themoviedb.org/assets/2/v4/logos/v2/blue_short-8e7b30f73a4020692ccca9c88bafe5dcb6f8a62a4c6bc55cd9ba82bb2cd95f6c.svg" alt="The Movie Database" /></a>
        <p>This product uses the TMDB API but is not endorsed or certified by TMDB.</p>
      </footer>
      {selectedMovie && <MovieDialog movie={selectedMovie} onClose={() => setSelectedMovie(null)} />}
    </main>
  )
}

export default App
