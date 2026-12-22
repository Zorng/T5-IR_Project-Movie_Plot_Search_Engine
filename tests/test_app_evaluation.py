import csv
from pathlib import Path
from types import SimpleNamespace

from application.backend.main import evaluate_results

ROOT = Path(__file__).resolve().parents[1]
CORPUS = '539af9deb95e0b1320a6d854302b516e6052fb20b15f629447b0567debd96657'


def test_only_exact_development_queries_with_judged_results():
    with (ROOT / 'data/judgments/qrels.csv').open() as f:
        judgments = [r for r in csv.DictReader(f) if r['query_id'] == 'q01']
    rows = [{'movie_id': r['movie_id']} for r in judgments[:5]]
    index = SimpleNamespace(corpus_id=CORPUS)
    result = evaluate_results('space exploration and survival', rows, index, 5)
    assert result is not None
    assert 0 <= result.precisionAt5 <= 1
    assert evaluate_results('space exploration', rows, index, 5) is None
    assert evaluate_results('spy on a secret undercover mission', rows, index, 5) is None
    assert evaluate_results('space exploration and survival', rows, index, 4) is None
    assert evaluate_results('space exploration and survival', rows + [{'movie_id': 'missing'}], index, 5) is not None
    assert evaluate_results('space exploration and survival', [{'movie_id': 'missing'}], index, 5) is None
    assert evaluate_results('space exploration and survival', rows, SimpleNamespace(corpus_id='wrong'), 5) is None
