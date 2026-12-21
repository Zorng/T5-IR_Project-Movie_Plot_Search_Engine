"""Command-line workflow for relevance judgments (see data/judgments/labeling.md).

Run from the project root:

    python scripts/judgments.py <command> --help

Commands, in the order they are used: find, pool, assign, sheets, collect,
calibration, resolve, qrels, report, check. `extend` adds a later method's
unjudged top results to existing pools for a supplementary round (sheets and
collect with --kind supplement).
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # the package is not pip-installable yet

from movie_search import judgments as jd  # noqa: E402


def paths(args):
    base = Path(args.root) / "data"
    folder = base / "judgments"
    return {
        "queries": folder / "queries.jsonl",
        "corpus": base / "processed" / "movies.jsonl",
        "folder": folder,
        "pools": folder / "pools.csv",
        "meta": folder / "pools_meta.json",
        "assignments": folder / "assignments.csv",
        "annotations": folder / "annotations.csv",
        "resolutions": folder / "resolutions.csv",
        "qrels": folder / "qrels.csv",
        "report": folder / "report.md",
        "sheets": folder / "sheets",
    }


def read_optional(path):
    return jd.read_csv(path) if path.exists() else []


def need(path, what):
    if not path.exists():
        raise ValueError(f"{what} not found at {path}")
    return path


def parse_runs(items):
    runs = {}
    for item in items or []:
        name, _, path = item.partition("=")
        if not name or not path:
            raise ValueError(f"--run expects NAME=PATH, got {item!r}")
        runs[name] = Path(path)
    return runs


def relative(path, root):
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


# commands

def cmd_find(args, p):
    corpus = jd.load_corpus(need(p["corpus"], "processed corpus"))
    for movie_id in jd.find_movies(corpus, args.terms, args.limit):
        movie = corpus[movie_id]
        print(f"{movie_id}\t{movie['title']}\t{'; '.join(movie.get('genres', []))}")


def cmd_pool(args, p):
    queries = jd.load_queries(p["queries"])
    corpus = jd.load_corpus(need(p["corpus"], "processed corpus"))
    chosen = [q for q in queries if args.split in ("all", q["split"])]
    run_paths = parse_runs(args.run)
    if not run_paths:
        raise ValueError("give at least one ranked run with --run NAME=PATH")
    ranked = {name: jd.load_run(path) for name, path in run_paths.items()}
    boolean = jd.load_run(args.boolean) if args.boolean else None
    manual = jd.load_manual(args.manual) if args.manual else []
    rows, info = jd.build_pools(chosen, corpus, ranked, boolean, manual,
                                args.depth, args.boolean_cap, args.random_n, args.seed)
    jd.write_csv(p["pools"], jd.POOL_FIELDS,
                 jd.merge_pools(read_optional(p["pools"]), rows))
    meta = json.loads(p["meta"].read_text(encoding="utf-8")) if p["meta"].exists() else {}
    for part in sorted({q["split"] for q in chosen}):
        meta[part] = {
            "created": date.today().isoformat(),
            "queries": sorted(q["query_id"] for q in chosen if q["split"] == part),
            "corpus_sha256": jd.sha256_file(p["corpus"]),
            "depth": args.depth, "boolean_cap": args.boolean_cap,
            "random_n": args.random_n, "seed": args.seed,
            "runs": {n: {"path": relative(path, args.root), "sha256": jd.sha256_file(path)}
                     for n, path in sorted(run_paths.items())},
            "boolean_run": None if not args.boolean else
            {"path": relative(args.boolean, args.root), "sha256": jd.sha256_file(args.boolean)},
            "manual_file": None if not args.manual else relative(args.manual, args.root),
            "boolean_set_sizes": {q: s for q, s in info["boolean_set_sizes"].items()
                                  if q in {c["query_id"] for c in chosen if c["split"] == part}},
            "boolean_sampled": [q for q in info["boolean_sampled"]
                                if q in {c["query_id"] for c in chosen if c["split"] == part}],
        }
    p["meta"].write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} pooled pairs for {len(chosen)} queries to {p['pools']}")


def cmd_extend(args, p):
    queries = {q["query_id"]: q for q in jd.load_queries(p["queries"])}
    corpus = jd.load_corpus(need(p["corpus"], "processed corpus"))
    pools = jd.read_csv(need(p["pools"], "pools.csv (run `pool` first)"))
    pooled = jd.pool_pairs(pools)
    added = []
    for row in jd.read_csv(args.pairs):
        key = (row["query_id"], row["movie_id"])
        if row["query_id"] not in queries or row["movie_id"] not in corpus:
            raise ValueError(f"unknown query or movie {key}")
        if key in pooled:
            raise ValueError(f"{key} is already pooled")
        added.append({f: row[f] for f in jd.POOL_FIELDS})
        pooled.add(key)
    jd.write_csv(p["pools"], jd.POOL_FIELDS,
                 sorted(pools + added, key=lambda r: (r["query_id"], r["movie_id"])))
    meta = json.loads(p["meta"].read_text(encoding="utf-8")) if p["meta"].exists() else {}
    for split in sorted({queries[r["query_id"]]["split"] for r in added}):
        meta.setdefault(split, {}).setdefault("supplements", []).append({
            "created": date.today().isoformat(),
            "file": relative(args.pairs, args.root),
            "sha256": jd.sha256_file(args.pairs),
            "pairs": sum(queries[r["query_id"]]["split"] == split for r in added),
            "reason": args.reason,
        })
    p["meta"].write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"added {len(added)} pairs to {p['pools']}")


def cmd_assign(args, p):
    if p["assignments"].exists() and not args.force:
        raise ValueError(f"{p['assignments']} exists; judgments depend on it (use --force to replace)")
    queries = jd.load_queries(p["queries"])
    rows = jd.assign_judges([q["query_id"] for q in queries], args.judges)
    jd.write_csv(p["assignments"], jd.ASSIGNMENT_FIELDS, rows)
    for judge in args.judges:
        n = sum(judge in (r["judge_a"], r["judge_b"]) for r in rows)
        print(f"{judge}: {n} queries")


def cmd_sheets(args, p):
    queries = jd.load_queries(p["queries"])
    by_id = {q["query_id"]: q for q in queries}
    corpus = jd.load_corpus(need(p["corpus"], "processed corpus"))
    pools = jd.read_csv(need(p["pools"], "pools.csv (run `pool` first)"))
    out = Path(args.out) if args.out else p["sheets"] / args.kind
    written = {}
    if args.kind == "main":
        for assignment in jd.read_csv(need(p["assignments"], "assignments.csv (run `assign` first)")):
            query_id = assignment["query_id"]
            if args.split != "all" and by_id[query_id]["split"] != args.split:
                continue
            for judge in (assignment["judge_a"], assignment["judge_b"]):
                written.setdefault(judge, []).extend(
                    (query_id, r["movie_id"]) for r in pools if r["query_id"] == query_id)
    elif args.kind == "calibration":
        if not args.judges:
            raise ValueError("--judges is required for calibration sheets")
        sample = jd.calibration_sample(pools, args.calibration_queries,
                                       args.calibration_size, args.seed)
        for judge in args.judges:
            written[judge] = sample
    elif args.kind == "supplement":
        # Only pooled movies the assigned judge has not graded yet.
        graded = {(r["judge"], r["query_id"], r["movie_id"]) for r in read_optional(p["annotations"])}
        for assignment in jd.read_csv(need(p["assignments"], "assignments.csv (run `assign` first)")):
            query_id = assignment["query_id"]
            if args.split != "all" and by_id[query_id]["split"] != args.split:
                continue
            for judge in (assignment["judge_a"], assignment["judge_b"]):
                pairs = [(query_id, r["movie_id"]) for r in pools if r["query_id"] == query_id
                         and (judge, query_id, r["movie_id"]) not in graded]
                if pairs:
                    written.setdefault(judge, []).extend(pairs)
    else:  # third
        if not args.judges:
            raise ValueError("--judges is required for third-judge sheets")
        assignments = jd.read_csv(p["assignments"])
        annotations = jd.read_csv(need(p["annotations"], "annotations.csv"))
        _, disagreements, _ = jd.analyze_pairs(annotations, assignments, pools)
        _, waiting = jd.resolve_disagreements(annotations, disagreements)
        for judge, item in jd.pick_third_judges(waiting, args.judges, assignments):
            written.setdefault(judge, []).append((item["query_id"], item["movie_id"]))
    for judge, pairs in sorted(written.items()):
        rows = jd.make_sheet_rows(pairs, by_id, corpus, args.seed, f"{args.kind}:{judge}")
        jd.write_csv(out / f"{judge}.csv", jd.SHEET_FIELDS, rows)
        print(f"{out / (judge + '.csv')}: {len(rows)} movies")


def cmd_collect(args, p):
    assignments = read_optional(p["assignments"])
    pools = read_optional(p["pools"])
    pooled = jd.pool_pairs(pools)
    existing = read_optional(p["annotations"])
    known = {tuple(r[f] for f in jd.ANNOTATION_FIELDS) for r in existing}
    added = []
    for sheet in args.sheets:
        judge = Path(sheet).stem
        rows = jd.read_sheet(sheet, judge)
        if args.kind in ("main", "supplement"):
            # A sheet may cover only some queries (for example development first),
            # but every query it contains must be assigned to this judge and complete.
            assigned = {a["query_id"] for a in assignments if judge in (a["judge_a"], a["judge_b"])}
            in_sheet = {r["query_id"] for r in rows}
            if in_sheet - assigned:
                raise ValueError(f"{sheet}: queries not assigned to {judge}: {sorted(in_sheet - assigned)}")
            expected = {k for k in pooled if k[0] in in_sheet}
            if args.kind == "supplement":  # earlier grades of this judge already cover the rest
                expected -= {(r["query_id"], r["movie_id"]) for r in existing if r["judge"] == judge}
            have = {(r["query_id"], r["movie_id"]) for r in rows}
            if expected - have:
                raise ValueError(f"{sheet}: {len(expected - have)} pooled movies have no grade, "
                                 f"e.g. {sorted(expected - have)[:3]}")
        outside = [(r["query_id"], r["movie_id"]) for r in rows if (r["query_id"], r["movie_id"]) not in pooled]
        if outside:
            raise ValueError(f"{sheet}: {len(outside)} pairs are not in pools.csv, e.g. {outside[:3]}")
        new = [r for r in rows if tuple(r[f] for f in jd.ANNOTATION_FIELDS) not in known]
        added += new
        print(f"{sheet}: {len(rows)} grades read, {len(new)} new")
    jd.write_csv(p["annotations"], jd.ANNOTATION_FIELDS, existing + added)


def cmd_calibration(args, p):
    by_judge = {}
    for sheet in args.sheets:
        rows = jd.read_sheet(sheet, Path(sheet).stem)
        by_judge[Path(sheet).stem] = {(r["query_id"], r["movie_id"]): int(r["grade"]) for r in rows}
    result = jd.calibration_agreement(by_judge)
    corpus = jd.load_corpus(p["corpus"]) if p["corpus"].exists() else {}
    print(f"judges: {', '.join(sorted(by_judge))}; movies graded by all: {result['movies']}")
    print(f"mean pairwise kappa, relevant vs not: {result['mean_kappa_binary']}")
    print(f"mean pairwise weighted kappa, grades: {result['mean_kappa_weighted']}")
    print("target: binary kappa >= 0.6, otherwise revise the rubric and repeat calibration")
    print(f"\n{len(result['disagreements'])} movies to discuss (copy decisions into calibration_log.md):")
    for query_id, movie_id, grades in result["disagreements"]:
        title = corpus.get(movie_id, {}).get("title", "")
        print(f"  {query_id} {movie_id} {title!r}: " + ", ".join(f"{j}={g}" for j, g in grades.items()))


def cmd_resolve(args, p):
    pools = jd.read_csv(need(p["pools"], "pools.csv"))
    assignments = jd.read_csv(need(p["assignments"], "assignments.csv"))
    annotations = jd.read_csv(need(p["annotations"], "annotations.csv"))
    _, disagreements, incomplete = jd.analyze_pairs(annotations, assignments, pools)
    rows, waiting = jd.resolve_disagreements(annotations, disagreements, read_optional(p["resolutions"]))
    jd.write_csv(p["resolutions"], jd.RESOLUTION_FIELDS, rows)
    undecided = [r for r in rows if r["final_grade"] == ""]
    print(f"pairs with missing grades from an assigned judge: {len(incomplete)}")
    print(f"disagreements: {len(disagreements)}; waiting for a third judge: {len(waiting)}")
    print(f"resolved by median: {sum(r['method'] == 'third_judge_median' for r in rows)}")
    print(f"need a discussion (fill method, final_grade, rationale in {p['resolutions'].name}): {len(undecided)}")


def load_state(p):
    pools = jd.read_csv(need(p["pools"], "pools.csv"))
    assignments = jd.read_csv(need(p["assignments"], "assignments.csv"))
    annotations = jd.read_csv(need(p["annotations"], "annotations.csv"))
    return pools, assignments, annotations


def cmd_qrels(args, p):
    pools, assignments, annotations = load_state(p)
    queries = jd.load_queries(p["queries"])
    if args.split != "all":  # for example development qrels before the final pools exist
        keep = {q["query_id"] for q in queries if q["split"] == args.split}
        pools = [r for r in pools if r["query_id"] in keep]
        assignments = [a for a in assignments if a["query_id"] in keep]
    agreed, disagreements, incomplete = jd.analyze_pairs(annotations, assignments, pools)
    if incomplete:
        raise ValueError(f"{len(incomplete)} assigned pairs are not judged by both judges, e.g. {incomplete[:3]}")
    rows = jd.build_qrels(agreed, disagreements, read_optional(p["resolutions"]))
    corpus = jd.load_corpus(p["corpus"]) if p["corpus"].exists() else None
    problems = jd.validate_qrels(rows, {q["query_id"] for q in queries}, corpus, pools)
    if problems:
        raise ValueError("qrels check failed:\n  " + "\n  ".join(problems[:10]))
    jd.write_csv(p["qrels"], jd.QRELS_FIELDS, rows)
    print(f"wrote {len(rows)} resolved grades to {p['qrels']}")


def cmd_report(args, p):
    queries = jd.load_queries(p["queries"])
    pools, assignments, annotations = load_state(p)
    qrels = {(r["query_id"], r["movie_id"]): int(r["relevance"])
             for r in jd.read_csv(need(p["qrels"], "qrels.csv (run `qrels` first)"))}
    runs = {name: jd.load_run(path) for name, path in parse_runs(args.run).items()}
    p["report"].write_text(
        jd.build_report(queries, pools, qrels, annotations, assignments, runs),
        encoding="utf-8")
    print(f"wrote {p['report']}")


def cmd_check(args, p):
    queries = jd.load_queries(p["queries"])
    pools = read_optional(p["pools"])
    corpus = jd.load_corpus(p["corpus"]) if p["corpus"].exists() else None
    rows = jd.read_csv(need(p["qrels"], "qrels.csv"))
    problems = jd.validate_qrels(rows, {q["query_id"] for q in queries}, corpus, pools or None)
    if corpus is None:
        print("note: processed corpus not found, movie IDs were not checked against it")
    if problems:
        raise ValueError(f"{len(problems)} problems:\n  " + "\n  ".join(problems[:20]))
    print(f"qrels.csv ok: {len(rows)} judged pairs")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(ROOT), help="project root (default: this repository)")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("find", help="search the corpus by hand (feasibility screen, manual additions)")
    s.add_argument("terms", nargs="+")
    s.add_argument("--limit", type=int, default=30)
    s.set_defaults(func=cmd_find)

    s = sub.add_parser("pool", help="build candidate pools from retrieval runs")
    s.add_argument("--split", choices=["development", "final", "all"], default="development")
    s.add_argument("--run", action="append", metavar="NAME=PATH", help="ranked run CSV; repeat per method")
    s.add_argument("--boolean", type=Path, help="Boolean result sets CSV (query_id,movie_id)")
    s.add_argument("--manual", type=Path, help="hand-added candidates CSV (query_id,movie_id)")
    s.add_argument("--depth", type=int, default=15)
    s.add_argument("--boolean-cap", type=int, default=20)
    s.add_argument("--random-n", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_pool)

    s = sub.add_parser("extend", help="add supplementary pairs to existing pools")
    s.add_argument("pairs", type=Path, help="CSV with query_id,movie_id,sources,best_rank")
    s.add_argument("--reason", required=True, help="why the pairs are added, recorded in pools_meta.json")
    s.set_defaults(func=cmd_extend)

    s = sub.add_parser("assign", help="assign two judges to every query")
    s.add_argument("--judges", nargs="+", default=["j1", "j2", "j3", "j4", "j5"])
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_assign)

    s = sub.add_parser("sheets", help="write blank judging sheets")
    s.add_argument("--kind", choices=["main", "calibration", "third", "supplement"], default="main")
    s.add_argument("--split", choices=["development", "final", "all"], default="all")
    s.add_argument("--judges", nargs="+")
    s.add_argument("--calibration-queries", nargs="+", default=["q01", "q03"])
    s.add_argument("--calibration-size", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", help="output folder (default: data/judgments/sheets/<kind>)")
    s.set_defaults(func=cmd_sheets)

    s = sub.add_parser("collect", help="validate filled sheets and append them to annotations.csv")
    s.add_argument("sheets", nargs="+", help="filled sheets, named <judge>.csv")
    s.add_argument("--kind", choices=["main", "third", "supplement"], default="main")
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("calibration", help="agreement of the filled calibration sheets")
    s.add_argument("sheets", nargs="+")
    s.set_defaults(func=cmd_calibration)

    s = sub.add_parser("resolve", help="find disagreements and write resolutions.csv")
    s.set_defaults(func=cmd_resolve)

    s = sub.add_parser("qrels", help="build qrels.csv from agreed grades and resolutions")
    s.add_argument("--split", choices=["development", "final", "all"], default="all",
                   help="restrict to one split, for example development before final pools exist")
    s.set_defaults(func=cmd_qrels)

    s = sub.add_parser("report", help="write report.md: scope, agreement, coverage, flags")
    s.add_argument("--run", action="append", metavar="NAME=PATH")
    s.set_defaults(func=cmd_report)

    s = sub.add_parser("check", help="check that qrels.csv loads consistently")
    s.set_defaults(func=cmd_check)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.func(args, paths(args))
    except (ValueError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
