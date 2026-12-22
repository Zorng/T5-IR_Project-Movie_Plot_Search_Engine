"""Pool, label and review the title, character, actor and company needs (#25).

These queries (q25-q40) live in data/judgments/search_needs/, separate from the
24 plot queries, so the existing judgments and their provenance are untouched.
Relevance is labeled by the rules in src/movie_search/search_needs.py; pairs the
rules cannot decide go to two independent human reviewers.

Run from the project root, after making the runs (see the protocol section
"Search-need evaluation"):

    python scripts/search_needs.py pool
    python scripts/search_needs.py label --reviewers r1 r2
    python scripts/search_needs.py collect data/judgments/sheets/search_needs/r1.csv data/judgments/sheets/search_needs/r2.csv
    python scripts/search_needs.py resolve      # after filling final_grade for any disagreement
    python scripts/search_needs.py qrels
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from movie_search import judgments as jd  # noqa: E402
from movie_search.search_needs import FIELDS, REVIEW, label  # noqa: E402

METHODS = ("tfidf", "bm25", "dense")
REVIEW_FIELDS = ["query_id", "query", "information_need", "movie_id", "title", "overview",
                 "credits", "rule_reason", "grade", "note"]
LABEL_FIELDS = ["query_id", "movie_id", "rule_grade", "rule_reason"]
REVIEWS_FIELDS = ["query_id", "movie_id", "reviewer", "grade", "note"]
RESOLUTION_FIELDS = ["query_id", "movie_id", "grades", "final_grade", "rationale"]


def paths(root):
    root = Path(root)
    folder = root / "data" / "judgments" / "search_needs"
    return {
        "root": root,
        "corpus": root / "data" / "processed" / "movies.jsonl",
        "queries": folder / "queries.jsonl",
        "rules": folder / "rules.json",
        "pools": folder / "pools.csv",
        "meta": folder / "pools_meta.json",
        "labels": folder / "labels.csv",
        "reviews": folder / "reviews.csv",
        "resolutions": folder / "resolutions.csv",
        "qrels": folder / "qrels.csv",
        "runs": root / "artifacts" / "runs" / "search_needs",
        "sheets": root / "data" / "judgments" / "sheets" / "search_needs",
    }


def load_rules(p, queries):
    rules = json.loads(p["rules"].read_text(encoding="utf-8"))
    missing = sorted({q["query_id"] for q in queries} - set(rules))
    if missing:
        raise ValueError(f"rules.json has no rule for {missing}")
    return rules


def cmd_pool(args, p):
    queries = jd.load_queries(p["queries"])
    corpus = jd.load_corpus(p["corpus"])
    runs = {m: jd.load_run(p["runs"] / f"{m}.csv") for m in METHODS}
    rows, _ = jd.build_pools(queries, corpus, runs, depth=args.depth, random_n=args.random_n, seed=args.seed)
    jd.write_csv(p["pools"], jd.POOL_FIELDS, rows)
    meta = {
        "created": date.today().isoformat(),
        "corpus_sha256": jd.sha256_file(p["corpus"]),
        "queries_sha256": jd.sha256_file(p["queries"]),
        "rules_sha256": jd.sha256_file(p["rules"]),
        "depth": args.depth, "random_n": args.random_n, "seed": args.seed,
        "runs": {m: {"path": f"artifacts/runs/search_needs/{m}.csv", "sha256": jd.sha256_file(p["runs"] / f"{m}.csv")}
                 for m in METHODS},
    }
    p["meta"].write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} pooled pairs for {len(queries)} queries to {p['pools']}")


def cmd_label(args, p):
    queries = {q["query_id"]: q for q in jd.load_queries(p["queries"])}
    rules = load_rules(p, list(queries.values()))
    corpus = jd.load_corpus(p["corpus"])
    labels, review = [], []
    for row in jd.read_csv(p["pools"]):
        record = corpus[row["movie_id"]]
        grade, reason = label(record, rules[row["query_id"]])
        labels.append({"query_id": row["query_id"], "movie_id": row["movie_id"],
                       "rule_grade": str(grade), "rule_reason": reason})
        if grade == REVIEW:
            kind = rules[row["query_id"]]["type"]
            credits = "; ".join(record.get(FIELDS[kind], [])) if kind in FIELDS else ""
            query = queries[row["query_id"]]
            review.append({"query_id": row["query_id"], "query": query["query"],
                           "information_need": query["information_need"], "movie_id": row["movie_id"],
                           "title": record["title"], "overview": record["overview"], "credits": credits,
                           "rule_reason": reason, "grade": "", "note": ""})
    jd.write_csv(p["labels"], LABEL_FIELDS, labels)
    for reviewer in args.reviewers:
        jd.write_csv(p["sheets"] / f"{reviewer}.csv", REVIEW_FIELDS, review)
    decided = sum(r["rule_grade"] != REVIEW for r in labels)
    print(f"{len(labels)} pooled pairs: {decided} decided by rule, {len(review)} for review "
          f"(one sheet per reviewer in {p['sheets']})")


def _review_pairs(p):
    return {(r["query_id"], r["movie_id"]) for r in jd.read_csv(p["labels"]) if r["rule_grade"] == REVIEW}


def cmd_collect(args, p):
    expected = _review_pairs(p)
    rows = []
    for sheet in args.sheets:
        reviewer = Path(sheet).stem
        grades = jd.read_sheet(sheet, reviewer, expected_pairs=expected)
        rows += [{"query_id": g["query_id"], "movie_id": g["movie_id"], "reviewer": reviewer,
                  "grade": g["grade"], "note": g["note"]} for g in grades]
    jd.write_csv(p["reviews"], REVIEWS_FIELDS, rows)
    by_pair = {}
    for row in rows:
        by_pair.setdefault((row["query_id"], row["movie_id"]), []).append(int(row["grade"]))
    disagreements = [k for k, g in by_pair.items() if len(set(g)) > 1]
    jd.write_csv(p["resolutions"], RESOLUTION_FIELDS,
                 [{"query_id": q, "movie_id": m, "grades": ";".join(map(str, by_pair[(q, m)])),
                   "final_grade": "", "rationale": ""} for q, m in sorted(disagreements)])
    print(f"{len(rows)} review grades from {len(args.sheets)} reviewers; {len(disagreements)} disagreements "
          f"written to {p['resolutions']} (fill final_grade and rationale)")


def cmd_resolve(args, p):
    open_rows = [r for r in jd.read_csv(p["resolutions"]) if r["final_grade"].strip() == ""]
    bad = [r for r in jd.read_csv(p["resolutions"])
           if r["final_grade"].strip() and (r["final_grade"].strip() not in {"0", "1", "2", "3"} or not r["rationale"].strip())]
    if bad:
        raise ValueError(f"{len(bad)} resolutions need a grade 0-3 and a rationale, e.g. {bad[0]['query_id']} {bad[0]['movie_id']}")
    print(f"{len(open_rows)} disagreements still open" if open_rows else "all disagreements resolved")


def cmd_qrels(args, p):
    labels = jd.read_csv(p["labels"])
    reviews = jd.read_csv(p["reviews"]) if p["reviews"].exists() else []
    resolutions = {(r["query_id"], r["movie_id"]): r for r in jd.read_csv(p["resolutions"])} \
        if p["resolutions"].exists() else {}
    by_pair = {}
    for row in reviews:
        by_pair.setdefault((row["query_id"], row["movie_id"]), []).append(int(row["grade"]))
    out, missing = [], []
    for row in labels:
        key = (row["query_id"], row["movie_id"])
        if row["rule_grade"] != REVIEW:
            grade = int(row["rule_grade"])
        elif key in resolutions and resolutions[key]["final_grade"].strip():
            grade = int(resolutions[key]["final_grade"])
        elif key in by_pair and len(set(by_pair[key])) == 1 and len(by_pair[key]) >= 2:
            grade = by_pair[key][0]
        else:
            missing.append(key)
            continue
        out.append({"query_id": key[0], "movie_id": key[1], "relevance": str(grade)})
    if missing:
        raise ValueError(f"{len(missing)} pairs have no final grade yet, e.g. {missing[:3]}")
    out.sort(key=lambda r: (r["query_id"], r["movie_id"]))
    jd.write_csv(p["qrels"], ["query_id", "movie_id", "relevance"], out)
    print(f"wrote {len(out)} judged pairs to {p['qrels']}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("pool", help="pool the top results of TF-IDF, BM25 and dense plus random controls")
    s.add_argument("--depth", type=int, default=15)
    s.add_argument("--random-n", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_pool)
    s = sub.add_parser("label", help="label pooled pairs by rule and write review sheets")
    s.add_argument("--reviewers", nargs="+", default=["r1", "r2"])
    s.set_defaults(func=cmd_label)
    s = sub.add_parser("collect", help="read filled review sheets, named <reviewer>.csv")
    s.add_argument("sheets", nargs="+")
    s.set_defaults(func=cmd_collect)
    s = sub.add_parser("resolve", help="check the resolutions of disagreements")
    s.set_defaults(func=cmd_resolve)
    s = sub.add_parser("qrels", help="write qrels.csv from rule labels and reviews")
    s.set_defaults(func=cmd_qrels)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args, paths(args.root))
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
