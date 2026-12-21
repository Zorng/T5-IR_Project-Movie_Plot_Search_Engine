"""BM25 k1/b grid on the development queries only (q01-q10), scored against qrels.csv.

Usage, from the project root: python scripts/tune_bm25.py
Prints nDCG, P@10, R@10 and judged@10 for each setting and paired bootstrap
comparisons. Never run this on final queries (protocol, section 1).
"""
import csv, json, sys
from pathlib import Path
from movie_search.storage import load_index
from movie_search import bm25, tfidf
from movie_search.preprocessing import preprocess
from movie_search.evaluation import evaluate_ranked_run, per_query_values, compare_methods

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
builds = [p for p in sorted((root / "artifacts").iterdir()) if (p / "manifest.json").is_file()]
index = load_index(builds[0])
queries = {}
for line in open(f"{root}/data/judgments/queries.jsonl"):
    q = json.loads(line)
    if q["split"] == "development":
        queries[q["query_id"]] = q["query"]
qids = sorted(queries)
qrels = {}
for r in csv.DictReader(open(f"{root}/data/judgments/qrels.csv")):
    if r["query_id"] in queries:
        qrels.setdefault(r["query_id"], {})[r["movie_id"]] = int(r["relevance"])
tokens = {q: preprocess(queries[q], index.config) for q in qids}

def evaluate(run):
    res = evaluate_ranked_run(run, qrels, qids)
    judged = sum(sum(m in qrels[q] for m in run[q][:10]) / 10 for q in qids) / len(qids)
    return res, judged

norms = tfidf.document_norms(index.postings, index.num_documents)
tf_run = {q: [m for m, _ in tfidf.rank_tfidf(tokens[q], index.postings, norms, index.num_documents, 100)] for q in qids}
tf_res, tf_j = evaluate(tf_run)
print("tfidf", {k: round(v, 4) for k, v in tf_res.means.items()}, "judged@10", round(tf_j, 3), "excluded", tf_res.excluded)

results = {}
for k1 in (0.6, 0.9, 1.2, 1.5, 1.8, 2.1):
    for b in (0.3, 0.5, 0.6, 0.75, 0.9, 1.0):
        run = {q: [m for m, _ in bm25.rank_bm25(tokens[q], index.postings, index.document_lengths, 100, k1=k1, b=b)] for q in qids}
        res, judged = evaluate(run)
        results[(k1, b)] = (res, judged)
print("k1   b     nDCG@5  nDCG@10 P@10   R@10   judged@10")
for (k1, b), (res, j) in sorted(results.items()):
    m = res.means
    mark = " <- default" if (k1, b) == (1.2, 0.75) else ""
    print(f"{k1:<4} {b:<5} {m['ndcg@5']:.4f}  {m['ndcg@10']:.4f}  {m['precision@10']:.4f} {m['recall@10']:.4f} {j:.3f}{mark}")
best = max(results, key=lambda key: results[key][0].means["ndcg@5"])
print("best by nDCG@5:", best)
d = per_query_values(results[(1.2, 0.75)][0], "ndcg@5")
bb = per_query_values(results[best][0], "ndcg@5")
print("best vs default:", compare_methods(bb, d))
print("default bm25 vs tfidf:", compare_methods(d, per_query_values(tf_res, "ndcg@5")))
print("per-query nDCG@5 default:", {q: round(v, 3) for q, v in d.items()})
print("per-query nDCG@5 best   :", {q: round(v, 3) for q, v in bb.items()})
c = per_query_values(results[(1.2, 0.5)][0], "ndcg@5")
print("k1=1.2,b=0.5 vs default nDCG@5:", compare_methods(c, d))
print("per-query (1.2,0.5):", {q: round(v, 3) for q, v in c.items()})
c10 = per_query_values(results[(1.2, 0.5)][0], "ndcg@10"); d10 = per_query_values(results[(1.2, 0.75)][0], "ndcg@10")
print("k1=1.2,b=0.5 vs default nDCG@10:", compare_methods(c10, d10))
