// Replace this binding with a backend adapter that implements MovieRepository.
export { fixtureRepository as movieRepository } from './fixtureRepository'
export type { Bm25Config, Evaluation, MethodResult, Movie, MovieRepository, SearchComparison, SearchHit } from './types'
