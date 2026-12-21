"""Build, collect and audit relevance judgments for data/judgments/protocol.md.

Standard library only. Movie IDs are opaque strings everywhere. This module
never invents a judgment: it only moves human grades between files and checks
them. Retrieval metrics (P, R, F1, NDCG) belong to the evaluation code.
"""

import csv
import hashlib
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

GRADES = (0, 1, 2, 3)
RELEVANT_MIN = 2  # grades 2 and 3 are relevant (protocol section 2)
SPLITS = ("development", "final")
RESERVED_SOURCES = ("boolean", "manual", "random")
RESOLUTION_METHODS = ("third_judge_median", "discussion", "discussion_median")

QUERY_KEYS = {"query_id", "query", "information_need", "split"}
POOL_FIELDS = ["query_id", "movie_id", "sources", "best_rank"]
ASSIGNMENT_FIELDS = ["query_id", "judge_a", "judge_b"]
ANNOTATION_FIELDS = ["query_id", "movie_id", "judge", "grade", "note"]
RESOLUTION_FIELDS = ["query_id", "movie_id", "grades", "method", "final_grade", "rationale"]
QRELS_FIELDS = ["query_id", "movie_id", "relevance"]
SHEET_FIELDS = [
    "query_id", "query", "information_need", "movie_id",
    "title", "overview", "genres", "keywords", "grade", "note",
]


# file helpers

def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# loaders

def load_queries(path):
    queries = read_jsonl(path)
    seen = set()
    for query in queries:
        if set(query) != QUERY_KEYS:
            raise ValueError(f"{query.get('query_id')}: keys must be exactly {sorted(QUERY_KEYS)}")
        if query["query_id"] in seen:
            raise ValueError(f"duplicate query_id {query['query_id']}")
        seen.add(query["query_id"])
        if query["split"] not in SPLITS:
            raise ValueError(f"{query['query_id']}: split must be one of {SPLITS}")
    return queries


def load_corpus(path):
    """Return {movie_id: record} from processed/movies.jsonl."""
    corpus = {}
    for record in read_jsonl(path):
        movie_id = record["movie_id"]
        if not isinstance(movie_id, str):
            raise ValueError(f"movie_id must be a string, got {movie_id!r}")
        if movie_id in corpus:
            raise ValueError(f"duplicate movie_id {movie_id}")
        corpus[movie_id] = record
    return corpus


def load_run(path):
    """Read a retrieval run: CSV with query_id, movie_id and an optional rank.

    Returns {query_id: [movie_id, ...]} best first. Without a rank column the
    file order is the ranking (use this for Boolean sets, where order is moot).
    """
    rows = read_csv(path)
    run = defaultdict(list)
    ranks = defaultdict(list)
    for position, row in enumerate(rows, 1):
        rank = int(row["rank"]) if row.get("rank") not in (None, "") else position
        ranks[row["query_id"]].append((rank, position, row["movie_id"]))
    for query_id, items in ranks.items():
        ids = [movie_id for _, _, movie_id in sorted(items)]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: repeated movie_id for {query_id}")
        run[query_id] = ids
    return dict(run)


def load_manual(path):
    """Hand-added candidates: CSV with query_id, movie_id (judge optional)."""
    return [(row["query_id"], row["movie_id"]) for row in read_csv(path)]


# pooling

def build_pools(queries, corpus, ranked_runs, boolean_run=None, manual=(),
                depth=15, boolean_cap=20, random_n=5, seed=0):
    """Build candidate pools (protocol section 3).

    Returns (rows, info). Each row is a pooled movie with its sources and the
    best rank any ranked method gave it. info records Boolean set sizes.
    """
    bad = [name for name in ranked_runs if name in RESERVED_SOURCES]
    if bad:
        raise ValueError(f"run names {bad} are reserved")
    manual_by_query = defaultdict(list)
    for query_id, movie_id in manual:
        manual_by_query[query_id].append(movie_id)

    rows = []
    info = {"boolean_set_sizes": {}, "boolean_sampled": []}
    for query in sorted(queries, key=lambda q: q["query_id"]):
        query_id = query["query_id"]
        entries = {}

        def add(movie_id, source, rank=None):
            if movie_id not in corpus:
                raise ValueError(f"{query_id}: movie_id {movie_id!r} is not in the corpus")
            entry = entries.setdefault(movie_id, {"sources": set(), "best_rank": None})
            entry["sources"].add(source)
            if rank is not None and (entry["best_rank"] is None or rank < entry["best_rank"]):
                entry["best_rank"] = rank

        for name, run in sorted(ranked_runs.items()):
            for rank, movie_id in enumerate(run.get(query_id, [])[:depth], 1):
                add(movie_id, name, rank)

        if boolean_run is not None:
            ids = sorted(set(boolean_run.get(query_id, [])))
            info["boolean_set_sizes"][query_id] = len(ids)
            if len(ids) > boolean_cap:
                ids = random.Random(f"{seed}:{query_id}:boolean").sample(ids, boolean_cap)
                info["boolean_sampled"].append(query_id)
            for movie_id in ids:
                add(movie_id, "boolean")

        for movie_id in manual_by_query.get(query_id, []):
            add(movie_id, "manual")

        rest = sorted(set(corpus) - set(entries))
        controls = random.Random(f"{seed}:{query_id}:random").sample(rest, min(random_n, len(rest)))
        for movie_id in controls:
            add(movie_id, "random")

        for movie_id in sorted(entries):
            entry = entries[movie_id]
            rows.append({
                "query_id": query_id,
                "movie_id": movie_id,
                "sources": ";".join(sorted(entry["sources"])),
                "best_rank": "" if entry["best_rank"] is None else str(entry["best_rank"]),
            })
    return rows, info


def merge_pools(existing_rows, new_rows):
    """Replace the pools of the rebuilt queries and keep all others."""
    rebuilt = {row["query_id"] for row in new_rows}
    kept = [row for row in existing_rows if row["query_id"] not in rebuilt]
    return sorted(kept + new_rows, key=lambda r: (r["query_id"], r["movie_id"]))


def pool_pairs(pool_rows):
    return {(row["query_id"], row["movie_id"]) for row in pool_rows}


# assignments

def assign_judges(query_ids, judges):
    """Give each query two judges, keeping judge workloads and pairs balanced."""
    if len(judges) < 3:
        raise ValueError("need at least 3 judges: two per query and a third for disagreements")
    pairs = list(itertools.combinations(judges, 2))
    load = dict.fromkeys(judges, 0)
    usage = [0] * len(pairs)
    rows = []
    for query_id in sorted(query_ids):
        best = min(
            range(len(pairs)),
            key=lambda i: (load[pairs[i][0]] + load[pairs[i][1]], usage[i], i),
        )
        first, second = pairs[best]
        load[first] += 1
        load[second] += 1
        usage[best] += 1
        rows.append({"query_id": query_id, "judge_a": first, "judge_b": second})
    return rows


def pick_third_judges(disagreements, judges, assignments):
    """Choose a third judge for each disagreement, outside the assigned pair."""
    main_load = defaultdict(int)
    for row in assignments:
        main_load[row["judge_a"]] += 1
        main_load[row["judge_b"]] += 1
    third_load = defaultdict(int)
    chosen = []
    for item in disagreements:
        candidates = [j for j in judges if j not in (item["judge_a"], item["judge_b"])]
        judge = min(candidates, key=lambda j: (third_load[j], main_load[j], judges.index(j)))
        third_load[judge] += 1
        chosen.append((judge, item))
    return chosen


# sheets

def make_sheet_rows(pairs, queries_by_id, corpus, seed, label):
    """Blank judging sheet rows: text fields only, in a random order per query.

    Judges see title, overview, genres and keywords. Sources, ranks, scores,
    cast, companies and dates are deliberately left out.
    """
    by_query = defaultdict(list)
    for query_id, movie_id in pairs:
        by_query[query_id].append(movie_id)
    rows = []
    for query_id in sorted(by_query):
        movie_ids = sorted(by_query[query_id])
        random.Random(f"{seed}:{label}:{query_id}").shuffle(movie_ids)
        query = queries_by_id[query_id]
        for movie_id in movie_ids:
            movie = corpus[movie_id]
            rows.append({
                "query_id": query_id,
                "query": query["query"],
                "information_need": query["information_need"],
                "movie_id": movie_id,
                "title": movie["title"],
                "overview": movie["overview"],
                "genres": "; ".join(movie.get("genres", [])),
                "keywords": "; ".join(movie.get("keywords", [])),
                "grade": "",
                "note": "",
            })
    return rows


def read_sheet(path, judge, expected_pairs=None):
    """Read a filled sheet into annotation rows; reject blank or invalid grades."""
    rows = read_csv(path)
    problems = []
    annotations = []
    seen = set()
    for number, row in enumerate(rows, 2):
        key = (row["query_id"], row["movie_id"])
        grade = (row.get("grade") or "").strip()
        if grade not in {str(g) for g in GRADES}:
            problems.append(f"line {number} {key}: grade {grade!r} is not 0, 1, 2 or 3")
            continue
        if key in seen:
            problems.append(f"line {number} {key}: repeated pair")
        seen.add(key)
        annotations.append({
            "query_id": key[0], "movie_id": key[1], "judge": judge,
            "grade": grade, "note": (row.get("note") or "").strip(),
        })
    if expected_pairs is not None:
        missing = expected_pairs - seen
        unexpected = seen - expected_pairs
        if missing:
            problems.append(f"{len(missing)} expected pairs are missing, e.g. {sorted(missing)[:3]}")
        if unexpected:
            problems.append(f"{len(unexpected)} pairs are not in the assignment, e.g. {sorted(unexpected)[:3]}")
    if problems:
        shown = "\n  ".join(problems[:10])
        raise ValueError(f"{path}: {len(problems)} problems\n  {shown}")
    return annotations


# annotations/resolving

def latest_grades(annotations):
    """{(query_id, movie_id): {judge: grade}}; a later row replaces an earlier one."""
    grades = defaultdict(dict)
    for row in annotations:
        grades[(row["query_id"], row["movie_id"])][row["judge"]] = int(row["grade"])
    return dict(grades)


def analyze_pairs(annotations, assignments, pool_rows):
    """Split the assigned pairs into agreed, disagreeing and incomplete."""
    grades = latest_grades(annotations)
    pool_by_query = defaultdict(list)
    for row in pool_rows:
        pool_by_query[row["query_id"]].append(row["movie_id"])
    agreed, disagreements, incomplete = {}, [], []
    for assignment in assignments:
        query_id = assignment["query_id"]
        first, second = assignment["judge_a"], assignment["judge_b"]
        for movie_id in sorted(pool_by_query.get(query_id, [])):
            given = grades.get((query_id, movie_id), {})
            absent = [j for j in (first, second) if j not in given]
            if absent:
                incomplete.append((query_id, movie_id, absent))
            elif given[first] == given[second]:
                agreed[(query_id, movie_id)] = given[first]
            else:
                disagreements.append({
                    "query_id": query_id, "movie_id": movie_id,
                    "judge_a": first, "judge_b": second,
                    "grade_a": given[first], "grade_b": given[second],
                })
    return agreed, disagreements, incomplete


def resolve_disagreements(annotations, disagreements, existing_resolutions=()):
    """Apply protocol section 5, step 3.

    Returns (rows, needs_third). Pairs with a third grade whose three grades
    do not straddle the threshold or span two grades get the median. The rest
    stay blank for the judges to discuss; finished discussions are preserved.
    """
    grades = latest_grades(annotations)
    existing = {(r["query_id"], r["movie_id"]): r for r in existing_resolutions}
    rows, needs_third = [], []
    for item in disagreements:
        key = (item["query_id"], item["movie_id"])
        given = grades[key]
        assigned = [item["judge_a"], item["judge_b"]]
        thirds = sorted(j for j in given if j not in assigned)
        if not thirds:
            needs_third.append(item)
            continue
        if len(thirds) > 1:
            raise ValueError(f"{key}: more than one third judge ({thirds})")
        judges = assigned + thirds
        values = [given[j] for j in judges]
        base = {
            "query_id": key[0], "movie_id": key[1],
            "grades": ";".join(f"{j}={given[j]}" for j in judges),
        }
        discuss = min(values) < RELEVANT_MIN <= max(values) or max(values) - min(values) >= 2
        if not discuss:
            base.update(method="third_judge_median", final_grade=str(int(median(values))), rationale="")
        else:
            previous = existing.get(key)
            if previous and previous["method"] in ("discussion", "discussion_median") \
                    and previous["final_grade"] != "":
                base.update(method=previous["method"], final_grade=previous["final_grade"],
                            rationale=previous["rationale"])
            else:
                base.update(method="", final_grade="", rationale="")
        rows.append(base)
    return sorted(rows, key=lambda r: (r["query_id"], r["movie_id"])), needs_third


def validate_resolutions(rows):
    problems = []
    for row in rows:
        key = (row["query_id"], row["movie_id"])
        if row["final_grade"] == "":
            problems.append(f"{key}: not yet decided (discussion needed)")
            continue
        if row["final_grade"] not in {str(g) for g in GRADES}:
            problems.append(f"{key}: final_grade {row['final_grade']!r} is not 0-3")
        if row["method"] not in RESOLUTION_METHODS:
            problems.append(f"{key}: method must be one of {RESOLUTION_METHODS}")
        if row["method"] in ("discussion", "discussion_median") and not row["rationale"].strip():
            problems.append(f"{key}: discussion rows need a rationale")
    return problems


def build_qrels(agreed, disagreements, resolutions):
    """Merge agreed grades and resolved disagreements into sorted qrels rows."""
    problems = validate_resolutions(resolutions)
    resolved = {(r["query_id"], r["movie_id"]): r for r in resolutions}
    for item in disagreements:
        if (item["query_id"], item["movie_id"]) not in resolved:
            problems.append(f"{(item['query_id'], item['movie_id'])}: disagreement has no resolution row")
    if problems:
        shown = "\n  ".join(problems[:10])
        raise ValueError(f"{len(problems)} unresolved problems\n  {shown}")
    final = dict(agreed)
    for key, row in resolved.items():
        final[key] = int(row["final_grade"])
    return [
        {"query_id": q, "movie_id": m, "relevance": str(g)}
        for (q, m), g in sorted(final.items())
    ]


def validate_qrels(rows, query_ids, corpus=None, pool_rows=None):
    """Return a list of problems; an empty list means the file loads cleanly."""
    problems = []
    seen = set()
    previous = None
    pooled = pool_pairs(pool_rows) if pool_rows is not None else None
    for number, row in enumerate(rows, 2):
        key = (row["query_id"], row["movie_id"])
        if row["query_id"] not in query_ids:
            problems.append(f"line {number}: unknown query_id {row['query_id']}")
        if corpus is not None and row["movie_id"] not in corpus:
            problems.append(f"line {number}: movie_id {row['movie_id']} is not in the corpus")
        if row["relevance"] not in {str(g) for g in GRADES}:
            problems.append(f"line {number}: relevance {row['relevance']!r} is not 0-3")
        if key in seen:
            problems.append(f"line {number}: repeated pair {key}")
        seen.add(key)
        if previous is not None and key < previous:
            problems.append(f"line {number}: rows are not sorted by query_id, movie_id")
        previous = key
        if pooled is not None and key not in pooled:
            problems.append(f"line {number}: pair {key} was never in a candidate pool")
    return problems


# --------------------------------------------------------------- statistics

def cohen_kappa(first, second, labels, quadratic=False):
    """Cohen's kappa; quadratic=True gives the quadratic-weighted version."""
    n = len(first)
    if n == 0:
        return None
    k = len(labels)
    index = {label: i for i, label in enumerate(labels)}
    if quadratic:
        weight = [[((i - j) / (k - 1)) ** 2 for j in range(k)] for i in range(k)]
    else:
        weight = [[0 if i == j else 1 for j in range(k)] for i in range(k)]
    observed = [[0] * k for _ in range(k)]
    for x, y in zip(first, second):
        observed[index[x]][index[y]] += 1
    rows = [sum(line) for line in observed]
    cols = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    d_obs = sum(weight[i][j] * observed[i][j] for i in range(k) for j in range(k)) / n
    d_exp = sum(weight[i][j] * rows[i] * cols[j] for i in range(k) for j in range(k)) / (n * n)
    if d_exp == 0:
        return 1.0 if d_obs == 0 else None
    return 1 - d_obs / d_exp


def agreement_summary(annotations, assignments, pool_rows):
    """Agreement of the two assigned judges over every doubly judged pair."""
    grades = latest_grades(annotations)
    pool_by_query = defaultdict(set)
    for row in pool_rows:
        pool_by_query[row["query_id"]].add(row["movie_id"])
    first, second = [], []
    for assignment in assignments:
        for movie_id in sorted(pool_by_query.get(assignment["query_id"], [])):
            given = grades.get((assignment["query_id"], movie_id), {})
            if assignment["judge_a"] in given and assignment["judge_b"] in given:
                first.append(given[assignment["judge_a"]])
                second.append(given[assignment["judge_b"]])
    binary = ([int(g >= RELEVANT_MIN) for g in first], [int(g >= RELEVANT_MIN) for g in second])
    n = len(first)
    return {
        "pairs": n,
        "exact_agreement": (sum(a == b for a, b in zip(first, second)) / n) if n else None,
        "kappa_binary": cohen_kappa(*binary, labels=(0, 1)),
        "kappa_weighted": cohen_kappa(first, second, labels=GRADES, quadratic=True),
    }


def calibration_sample(pool_rows, query_ids, n, seed):
    """Pick n movies per calibration query: half likely relevant, half random."""
    chosen = []
    for query_id in sorted(query_ids):
        rows = [r for r in pool_rows if r["query_id"] == query_id]
        rows.sort(key=lambda r: (-len(r["sources"].split(";")),
                                 int(r["best_rank"]) if r["best_rank"] else 10**6,
                                 r["movie_id"]))
        head = rows[: n // 2]
        rest = rows[n // 2:]
        tail = random.Random(f"{seed}:calibration:{query_id}").sample(rest, min(n - len(head), len(rest)))
        chosen += [(query_id, r["movie_id"]) for r in head + tail]
    return chosen


def calibration_agreement(by_judge):
    """Pairwise kappas over movies graded by every judge: {judge: {pair: grade}}."""
    common = set.intersection(*(set(g) for g in by_judge.values())) if by_judge else set()
    keys = sorted(common)
    binary, weighted = [], []
    for first, second in itertools.combinations(sorted(by_judge), 2):
        a = [by_judge[first][k] for k in keys]
        b = [by_judge[second][k] for k in keys]
        binary.append(cohen_kappa([int(x >= RELEVANT_MIN) for x in a],
                                  [int(x >= RELEVANT_MIN) for x in b], (0, 1)))
        weighted.append(cohen_kappa(a, b, GRADES, quadratic=True))

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    disagreements = [
        (q, m, {j: by_judge[j][(q, m)] for j in sorted(by_judge)})
        for q, m in keys if len({by_judge[j][(q, m)] for j in by_judge}) > 1
    ]
    return {"movies": len(keys), "mean_kappa_binary": mean(binary),
            "mean_kappa_weighted": mean(weighted), "disagreements": disagreements}


# coverage and overlap

def judged_coverage(run, judged, query_ids, k=10):
    """{query_id: fraction of the top k returned results that have a judgment}."""
    result = {}
    for query_id in query_ids:
        top = run.get(query_id, [])[:k]
        result[query_id] = (
            sum((query_id, m) in judged for m in top) / len(top) if top else None
        )
    return result


def relevant_sets(qrels):
    """{query_id: set of movie_ids judged relevant (grade >= 2)}."""
    sets = defaultdict(set)
    for (query_id, movie_id), grade in qrels.items():
        if grade >= RELEVANT_MIN:
            sets[query_id].add(movie_id)
    return sets


def overlap_flags(rel_sets, queries, threshold=0.2):
    """Development/final query pairs whose relevant sets overlap too much."""
    split = {q["query_id"]: q["split"] for q in queries}
    flags = []
    for dev in sorted(q for q, s in split.items() if s == "development"):
        for fin in sorted(q for q, s in split.items() if s == "final"):
            a, b = rel_sets.get(dev, set()), rel_sets.get(fin, set())
            union = a | b
            jaccard = len(a & b) / len(union) if union else 0.0
            if jaccard >= threshold:
                flags.append((dev, fin, jaccard, len(a & b)))
    return flags


def find_movies(corpus, terms, limit=30):
    """Case-insensitive search of title, overview, genres, keywords and character names for all terms."""
    terms = [t.lower() for t in terms]
    hits = []
    for movie_id in sorted(corpus):
        movie = corpus[movie_id]
        text = " ".join([movie["title"], movie["overview"],
                         *movie.get("genres", []), *movie.get("keywords", []),
                         *movie.get("character_names", [])]).lower()
        if all(term in text for term in terms):
            hits.append(movie_id)
            if len(hits) >= limit:
                break
    return hits


# report

def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def build_report(queries, pool_rows, qrels, annotations, assignments, runs,
                 coverage_floor=0.9, k=10):
    """Markdown report of judged scope, agreement, coverage and flags."""
    split = {q["query_id"]: q["split"] for q in queries}
    judged = set(qrels)
    pool_by_query = defaultdict(list)
    for row in pool_rows:
        pool_by_query[row["query_id"]].append(row)
    rel = relevant_sets(qrels)

    lines = [
        "# Judgment report",
        "",
        "Generated by `scripts/judgments.py report`. Do not edit by hand; rerun the command.",
        "",
        "## Judged scope",
        "",
        "| Query | Split | Pooled | Judged | Relevant (grade 2-3) | Grade 3 | Flags |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for query in sorted(queries, key=lambda q: q["query_id"]):
        qid = query["query_id"]
        pooled = pool_by_query.get(qid, [])
        graded = {m: g for (q, m), g in qrels.items() if q == qid}
        flags = []
        if pooled and not graded:
            flags.append("not judged yet")
        elif len(graded) < len(pooled):
            flags.append(f"{len(pooled) - len(graded)} pooled pairs not judged yet")
        if graded and not rel.get(qid):
            flags.append("no relevant movie: excluded from averages")
        elif graded and len(rel[qid]) < 3:
            flags.append("fewer than 3 relevant")
        controls = [r["movie_id"] for r in pooled if r["sources"] == "random"
                    and graded.get(r["movie_id"], 0) >= RELEVANT_MIN]
        if controls:
            flags.append(f"{len(controls)} random control(s) relevant: recall unreliable")
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            qid, query["split"], len(pooled), len(graded), len(rel.get(qid, ())),
            sum(g == 3 for g in graded.values()), "; ".join(flags) or "none"))

    agreement = agreement_summary(annotations, assignments, pool_rows)
    lines += [
        "", "## Agreement", "",
        f"- Doubly judged pairs: {agreement['pairs']}",
        f"- Exact agreement: {_fmt(agreement['exact_agreement'])}",
        f"- Cohen's kappa, relevant vs not (grade >= 2): {_fmt(agreement['kappa_binary'])}",
        f"- Quadratic-weighted kappa, grades 0-3: {_fmt(agreement['kappa_weighted'])}",
        "", "## Judgment coverage", "",
        f"`judged@{k}` is the share of a method's top {k} results that have a judgment, "
        "averaged over the queries in the split. Methods below "
        f"{coverage_floor} need supplementary judging before their scores are reported.",
        "",
        "| Method | Split | Queries | Mean judged@%d | Below floor |" % k,
        "| --- | --- | --- | --- | --- |",
    ]
    for name in sorted(runs):
        for part in SPLITS:
            ids = [q for q in split if split[q] == part and any(q == r[0] for r in judged)]
            values = [v for v in judged_coverage(runs[name], judged, ids, k).values() if v is not None]
            mean = sum(values) / len(values) if values else None
            lines.append("| {} | {} | {} | {} | {} |".format(
                name, part, len(values), _fmt(mean),
                "n/a" if mean is None else ("yes" if mean < coverage_floor else "no")))

    flags = overlap_flags(rel, queries)
    lines += ["", "## Development/final overlap check", ""]
    unjudged = sorted(q for q, part in split.items()
                      if part in ("development", "final") and not any(q == key[0] for key in judged))
    if unjudged:
        # With no grades, a query's relevant set is empty, so "no overlap" would be meaningless.
        lines += [f"Not complete: {len(unjudged)} queries have no judgments yet "
                  f"({', '.join(unjudged)}), so their overlap cannot be checked. Rerun after judging.", ""]
    if flags:
        lines += ["Pairs with Jaccard overlap of relevant sets >= 0.2 (drop the development query from tuning):", ""]
        lines += [f"- {d} vs {f}: Jaccard {j:.2f}, {n} shared relevant movies" for d, f, j, n in flags]
    elif not unjudged:
        lines.append("No development/final pair reaches a Jaccard overlap of 0.2.")
    elif {"development", "final"} <= {split[q] for q in split if q not in unjudged}:
        lines.append("Among the judged queries, no development/final pair reaches a Jaccard overlap of 0.2.")

    lines += [
        "", "## Limitations", "",
        "- A movie missing from `qrels.csv` is unjudged, not irrelevant.",
        "- Recall is recall against the judged pool, not against the whole corpus, "
        "and it can overstate true recall when every method missed a relevant movie.",
        "- Methods that contributed to the pool have a small advantage over methods added later.",
        "- Comparisons are valid only on the queries and the judged pool described here.",
        "",
    ]
    return "\n".join(lines)
