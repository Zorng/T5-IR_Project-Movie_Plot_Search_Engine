"""Checks for the judgment workflow. No real judgments are used or created.

Run from the project root:

    PYTHONPATH=src python -m unittest discover -s tests -v
"""

import contextlib
import csv
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from movie_search import judgments as jd

ROOT = Path(__file__).resolve().parent.parent
QUERIES = ROOT / "data" / "judgments" / "queries.jsonl"
FIXTURE = ROOT / "data" / "fixtures" / "movies.jsonl"


def load_cli():
    spec = importlib.util.spec_from_file_location("judgments_cli", ROOT / "scripts" / "judgments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def annotation(query_id, movie_id, judge, grade, note=""):
    return {"query_id": query_id, "movie_id": movie_id, "judge": judge, "grade": str(grade), "note": note}


class QueryFileTests(unittest.TestCase):
    def test_query_file_meets_the_issue_requirements(self):
        queries = jd.load_queries(QUERIES)
        self.assertEqual(len(queries), 24)
        self.assertEqual(len({q["query_id"] for q in queries}), 24)
        splits = {q["split"] for q in queries}
        self.assertEqual(splits, {"development", "final"})


class KappaTests(unittest.TestCase):
    def test_binary_kappa_hand_checked(self):
        # observed agreement 0.75, expected 0.5, so kappa is 0.5
        self.assertAlmostEqual(jd.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0], (0, 1)), 0.5)

    def test_perfect_and_opposite_weighted_kappa(self):
        self.assertAlmostEqual(jd.cohen_kappa([0, 3, 2, 1], [0, 3, 2, 1], jd.GRADES, quadratic=True), 1.0)
        self.assertAlmostEqual(jd.cohen_kappa([0, 3], [3, 0], jd.GRADES, quadratic=True), -1.0)

    def test_empty_input_is_undefined(self):
        self.assertIsNone(jd.cohen_kappa([], [], (0, 1)))


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.corpus = jd.load_corpus(FIXTURE)
        self.queries = [{"query_id": "q01"}, {"query_id": "q02"}]
        self.tfidf = {"q01": ["3", "1", "4"]}
        self.bm25 = {"q01": ["3", "14", "1"]}

    def build(self, **kwargs):
        options = dict(depth=2, random_n=2, seed=0)
        options.update(kwargs)
        return jd.build_pools(self.queries, self.corpus, {"tfidf": self.tfidf, "bm25": self.bm25},
                              **options)

    def test_sources_ranks_and_depth(self):
        rows, _ = self.build(boolean_run={"q01": ["3", "2"]}, manual=[("q01", "7")])
        q01 = {r["movie_id"]: r for r in rows if r["query_id"] == "q01"}
        self.assertEqual(q01["3"]["sources"], "bm25;boolean;tfidf")
        self.assertEqual(q01["3"]["best_rank"], "1")
        self.assertEqual(q01["14"]["sources"], "bm25")
        self.assertIn("manual", q01["7"]["sources"])
        self.assertNotIn("tfidf", q01.get("4", {"sources": ""})["sources"])  # rank 3 is below depth 2

    def test_random_controls_and_determinism(self):
        first, _ = self.build()
        second, _ = self.build()
        self.assertEqual(first, second)
        controls = [r for r in first if r["query_id"] == "q01" and r["sources"] == "random"]
        self.assertEqual(len(controls), 2)
        self.assertTrue(all(r["best_rank"] == "" for r in controls))

    def test_boolean_cap_samples_large_sets(self):
        everything = sorted(self.corpus)
        rows, info = self.build(boolean_run={"q01": everything}, boolean_cap=3, random_n=0)
        boolean_only = [r for r in rows if r["query_id"] == "q01" and "boolean" in r["sources"]]
        self.assertGreaterEqual(len(boolean_only), 3)
        self.assertEqual(info["boolean_set_sizes"]["q01"], len(everything))
        self.assertEqual(info["boolean_sampled"], ["q01"])

    def test_unknown_movie_id_is_rejected(self):
        self.tfidf = {"q01": ["999"]}
        with self.assertRaises(ValueError):
            self.build()

    def test_merge_keeps_other_queries(self):
        rows, _ = self.build()
        only_q01 = [r for r in rows if r["query_id"] == "q01"]
        merged = jd.merge_pools(rows, only_q01)
        self.assertEqual(len(merged), len(rows))


class AssignmentTests(unittest.TestCase):
    def test_balanced_and_never_the_same_judge_twice(self):
        queries = [f"q{n:02d}" for n in range(1, 25)]
        rows = jd.assign_judges(queries, ["j1", "j2", "j3", "j4", "j5"])
        self.assertTrue(all(r["judge_a"] != r["judge_b"] for r in rows))
        loads = {j: sum(j in (r["judge_a"], r["judge_b"]) for r in rows) for j in ["j1", "j2", "j3", "j4", "j5"]}
        self.assertEqual(sum(loads.values()), 48)
        self.assertLessEqual(max(loads.values()) - min(loads.values()), 1)

    def test_needs_three_judges(self):
        with self.assertRaises(ValueError):
            jd.assign_judges(["q01"], ["j1", "j2"])

class FindMoviesTests(unittest.TestCase):
    def setUp(self):
        self.corpus = jd.load_corpus(FIXTURE)

    def test_finds_character_present_only_in_credits(self):
        self.assertEqual(jd.find_movies(self.corpus, ["navigator"]), ["1"])

    def test_substring_matches_are_candidates_not_identity(self):
        # "Elara Voss" is also a substring of the different label "Elara Vossler";
        # judges must still check whole labels (protocol, character rubric).
        self.assertEqual(jd.find_movies(self.corpus, ["elara voss"]), ["1", "4"])

    def test_movies_without_character_names_are_still_searchable_by_text(self):
        record = dict(self.corpus["1"])
        del record["character_names"]
        self.assertEqual(jd.find_movies({"1": record}, ["beyond"]), ["1"])

class SheetTests(unittest.TestCase):
    def test_sheet_shows_only_allowed_fields(self):
        corpus = jd.load_corpus(FIXTURE)
        queries = {"q01": {"query": "space", "information_need": "need"}}
        rows = jd.make_sheet_rows([("q01", "1"), ("q01", "4")], queries, corpus, 0, "x")
        self.assertEqual(set(rows[0]), set(jd.SHEET_FIELDS))
        row = next(r for r in rows if r["movie_id"] == "4")
        self.assertEqual(row["genres"], "Science Fiction; Drama")
        self.assertEqual(row["grade"], "")
        for hidden in ("top_cast", "production_companies", "budget", "sources", "best_rank"):
            self.assertNotIn(hidden, rows[0])

    def test_read_sheet_rejects_blank_and_invalid_grades(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j1.csv"
            jd.write_csv(path, jd.SHEET_FIELDS, [
                dict.fromkeys(jd.SHEET_FIELDS, "") | {"query_id": "q01", "movie_id": "1", "grade": "2"},
                dict.fromkeys(jd.SHEET_FIELDS, "") | {"query_id": "q01", "movie_id": "2", "grade": ""},
                dict.fromkeys(jd.SHEET_FIELDS, "") | {"query_id": "q01", "movie_id": "3", "grade": "4"},
            ])
            with self.assertRaises(ValueError) as caught:
                jd.read_sheet(path, "j1")
            self.assertIn("2 problems", str(caught.exception))

    def test_read_sheet_checks_expected_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "j1.csv"
            jd.write_csv(path, jd.SHEET_FIELDS, [
                dict.fromkeys(jd.SHEET_FIELDS, "") | {"query_id": "q01", "movie_id": "1", "grade": "2"}])
            ok = jd.read_sheet(path, "j1", {("q01", "1")})
            self.assertEqual(ok[0]["judge"], "j1")
            with self.assertRaises(ValueError):
                jd.read_sheet(path, "j1", {("q01", "1"), ("q01", "2")})


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.pools = [{"query_id": "q01", "movie_id": m, "sources": "bm25", "best_rank": "1"}
                      for m in "12345"]
        self.assignments = [{"query_id": "q01", "judge_a": "j1", "judge_b": "j2"}]
        self.annotations = [
            annotation("q01", "1", "j1", 3), annotation("q01", "1", "j2", 3),   # agree
            annotation("q01", "2", "j1", 2), annotation("q01", "2", "j2", 3),   # close, same side
            annotation("q01", "2", "j3", 3),
            annotation("q01", "3", "j1", 1), annotation("q01", "3", "j2", 2),   # straddles threshold
            annotation("q01", "3", "j3", 2),
            annotation("q01", "4", "j1", 0), annotation("q01", "4", "j2", 1),   # no third grade yet
            annotation("q01", "5", "j1", 0), annotation("q01", "5", "j2", 3),   # spans two grades
            annotation("q01", "5", "j4", 1),
        ]

    def analyze(self):
        return jd.analyze_pairs(self.annotations, self.assignments, self.pools)

    def test_analysis_splits_pairs(self):
        agreed, disagreements, incomplete = self.analyze()
        self.assertEqual(agreed, {("q01", "1"): 3})
        self.assertEqual([d["movie_id"] for d in disagreements], ["2", "3", "4", "5"])
        self.assertEqual(incomplete, [])

    def test_latest_row_replaces_earlier_row(self):
        grades = jd.latest_grades([annotation("q01", "1", "j1", 1), annotation("q01", "1", "j1", 2, "fixed")])
        self.assertEqual(grades[("q01", "1")], {"j1": 2})

    def test_resolution_rules(self):
        _, disagreements, _ = self.analyze()
        rows, waiting = jd.resolve_disagreements(self.annotations, disagreements)
        by_movie = {r["movie_id"]: r for r in rows}
        self.assertEqual([w["movie_id"] for w in waiting], ["4"])
        self.assertEqual(by_movie["2"]["method"], "third_judge_median")
        self.assertEqual(by_movie["2"]["final_grade"], "3")
        self.assertEqual(by_movie["2"]["grades"], "j1=2;j2=3;j3=3")
        for movie in ("3", "5"):  # need a discussion, so they stay blank
            self.assertEqual(by_movie[movie]["final_grade"], "")

    def test_qrels_refuses_until_everything_is_decided(self):
        agreed, disagreements, _ = self.analyze()
        rows, _ = jd.resolve_disagreements(self.annotations, disagreements)
        with self.assertRaises(ValueError):
            jd.build_qrels(agreed, disagreements, rows)

    def test_finished_discussion_survives_a_rerun_and_qrels_are_sorted(self):
        agreed, disagreements, _ = self.analyze()
        rows, _ = jd.resolve_disagreements(self.annotations, disagreements)
        for row in rows:
            if row["movie_id"] == "3":
                row.update(method="discussion", final_grade="2", rationale="the plot is central")
            if row["movie_id"] == "5":
                row.update(method="discussion_median", final_grade="1", rationale="no agreement")
        again, _ = jd.resolve_disagreements(self.annotations, disagreements, rows)
        self.assertEqual(again, rows)
        # movie 4 still waits for a third judge, so give it a final decision the proper way
        self.annotations += [annotation("q01", "4", "j3", 1)]
        agreed, disagreements, _ = self.analyze()
        rows, _ = jd.resolve_disagreements(self.annotations, disagreements, again)
        qrels = jd.build_qrels(agreed, disagreements, rows)
        self.assertEqual([(r["movie_id"], r["relevance"]) for r in qrels],
                         [("1", "3"), ("2", "3"), ("3", "2"), ("4", "1"), ("5", "1")])

    def test_discussion_row_needs_rationale(self):
        row = {"query_id": "q01", "movie_id": "3", "grades": "j1=1;j2=2;j3=2",
               "method": "discussion", "final_grade": "2", "rationale": " "}
        self.assertTrue(jd.validate_resolutions([row]))

    def test_agreement_summary(self):
        summary = jd.agreement_summary(self.annotations, self.assignments, self.pools)
        self.assertEqual(summary["pairs"], 5)
        self.assertAlmostEqual(summary["exact_agreement"], 0.2)


class ValidationTests(unittest.TestCase):
    def test_validate_qrels_catches_problems(self):
        corpus = {"1": {}, "2": {}}
        pools = [{"query_id": "q01", "movie_id": "1", "sources": "bm25", "best_rank": "1"}]
        good = [{"query_id": "q01", "movie_id": "1", "relevance": "2"}]
        self.assertEqual(jd.validate_qrels(good, {"q01"}, corpus, pools), [])
        bad = [
            {"query_id": "q01", "movie_id": "2", "relevance": "2"},   # never pooled
            {"query_id": "q01", "movie_id": "1", "relevance": "7"},   # bad grade, unsorted
            {"query_id": "q01", "movie_id": "1", "relevance": "2"},   # repeated
            {"query_id": "q09", "movie_id": "9", "relevance": "0"},   # unknown query and movie
        ]
        text = "\n".join(jd.validate_qrels(bad, {"q01"}, corpus, pools))
        for expected in ("never in a candidate pool", "not 0-3", "repeated", "unknown query_id",
                         "not in the corpus", "not sorted"):
            self.assertIn(expected, text)


class CoverageTests(unittest.TestCase):
    def test_judged_coverage(self):
        run = {"q01": ["a", "b", "c", "d"], "q02": []}
        judged = {("q01", "a"), ("q01", "c")}
        result = jd.judged_coverage(run, judged, ["q01", "q02"], k=10)
        self.assertEqual(result["q01"], 0.5)   # share of returned results, not of k
        self.assertIsNone(result["q02"])

    def test_overlap_flags(self):
        queries = [{"query_id": "q01", "split": "development"}, {"query_id": "q11", "split": "final"},
                   {"query_id": "q12", "split": "final"}]
        qrels = {("q01", "a"): 3, ("q01", "b"): 2, ("q11", "a"): 2, ("q11", "z"): 2, ("q12", "y"): 3}
        flags = jd.overlap_flags(jd.relevant_sets(qrels), queries)
        self.assertEqual([(d, f, n) for d, f, _, n in flags], [("q01", "q11", 1)])


class EndToEndTests(unittest.TestCase):
    """Run the whole command-line workflow on the fixture movies with simulated judges.

    The simulated grades live only in a temporary folder and are never saved
    to the repository.
    """

    judges = ["j1", "j2", "j3", "j4", "j5"]

    def setUp(self):
        self.cli = load_cli()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "data" / "judgments").mkdir(parents=True)
        (self.root / "data" / "processed").mkdir(parents=True)
        shutil.copy(QUERIES, self.root / "data" / "judgments" / "queries.jsonl")
        shutil.copy(FIXTURE, self.root / "data" / "processed" / "movies.jsonl")
        self.folder = self.root / "data" / "judgments"
        ids = sorted(jd.load_corpus(FIXTURE), key=int)
        self.queries = [q["query_id"] for q in jd.load_queries(QUERIES)]
        self.run_dir = self.root / "runs"
        self.run_dir.mkdir()
        for name, shift in (("tfidf", 0), ("bm25", 3)):
            rows = []
            for n, query_id in enumerate(self.queries):
                for rank in range(1, 8):
                    rows.append({"query_id": query_id, "movie_id": ids[(n + shift + rank) % len(ids)], "rank": rank})
            jd.write_csv(self.run_dir / f"{name}.csv", ["query_id", "movie_id", "rank"], rows)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            code = self.cli.main(["--root", str(self.root), *argv])
        return code, buffer.getvalue()

    @staticmethod
    def truth(query_id, movie_id):
        return (int(query_id[1:]) * 3 + int(movie_id)) % 4

    def fill(self, path, judge, skew=None):
        rows = jd.read_csv(path)
        for row in rows:
            grade = self.truth(row["query_id"], row["movie_id"])
            if skew and skew(judge, row):
                grade = min(3, grade + 1)
            row["grade"] = str(grade)
        jd.write_csv(path, jd.SHEET_FIELDS, rows)

    def test_full_workflow(self):
        runs = ["--run", f"tfidf={self.run_dir / 'tfidf.csv'}", "--run", f"bm25={self.run_dir / 'bm25.csv'}"]
        self.assertEqual(self.run_cli("pool", "--split", "development", *runs, "--random-n", "2")[0], 0)
        self.assertEqual(self.run_cli("pool", "--split", "final", *runs, "--random-n", "2")[0], 0)
        pools = jd.read_csv(self.folder / "pools.csv")
        self.assertEqual({r["query_id"] for r in pools}, set(self.queries))
        meta = json.loads((self.folder / "pools_meta.json").read_text())
        self.assertEqual(set(meta), {"development", "final"})
        self.assertEqual(len(meta["development"]["corpus_sha256"]), 64)

        self.assertEqual(self.run_cli("assign")[0], 0)
        self.assertEqual(self.run_cli("assign")[0], 1)  # refuses to overwrite silently

        # calibration
        code, _ = self.run_cli("sheets", "--kind", "calibration", "--judges", *self.judges)
        self.assertEqual(code, 0)
        sheets = sorted((self.folder / "sheets" / "calibration").glob("*.csv"))
        self.assertEqual(len(sheets), 5)
        for sheet in sheets:
            self.fill(sheet, sheet.stem)
        code, output = self.run_cli("calibration", *map(str, sheets))
        self.assertEqual(code, 0)
        self.assertIn("mean pairwise kappa", output)

        # main round on development queries, judge j2 grades one step higher on some rows
        self.assertEqual(self.run_cli("sheets", "--kind", "main", "--split", "development")[0], 0)
        main = sorted((self.folder / "sheets" / "main").glob("*.csv"))
        skew = lambda judge, row: judge == "j2" and int(row["movie_id"]) % 2 == 0
        for sheet in main:
            self.fill(sheet, sheet.stem, skew)
        code, output = self.run_cli("collect", *map(str, main))
        self.assertEqual(code, 0, output)

        code, output = self.run_cli("resolve")
        self.assertEqual(code, 0)
        self.assertIn("waiting for a third judge", output)
        self.assertEqual(self.run_cli("qrels")[0], 1)  # not allowed while disagreements are open

        # third judges grade the open disagreements
        self.assertEqual(self.run_cli("sheets", "--kind", "third", "--judges", *self.judges)[0], 0)
        third = sorted((self.folder / "sheets" / "third").glob("*.csv"))
        self.assertTrue(third)
        for sheet in third:
            self.fill(sheet, sheet.stem)
        self.assertEqual(self.run_cli("collect", "--kind", "third", *map(str, third))[0], 0)
        self.assertEqual(self.run_cli("resolve")[0], 0)

        # discussion rows are decided by hand
        resolutions = jd.read_csv(self.folder / "resolutions.csv")
        for row in resolutions:
            if row["final_grade"] == "":
                row.update(method="discussion", final_grade=str(self.truth(row["query_id"], row["movie_id"])),
                           rationale="agreed in discussion")
        jd.write_csv(self.folder / "resolutions.csv", jd.RESOLUTION_FIELDS, resolutions)
        self.assertEqual(self.run_cli("resolve")[0], 0)

        self.assertEqual(self.run_cli("qrels")[0], 1)  # final pools exist but are not judged yet
        code, output = self.run_cli("qrels", "--split", "development")
        self.assertEqual(code, 0, output)
        qrels = jd.read_csv(self.folder / "qrels.csv")
        self.assertEqual(set(qrels[0]), {"query_id", "movie_id", "relevance"})
        for row in qrels:  # every resolved grade equals the simulated truth
            self.assertEqual(int(row["relevance"]), self.truth(row["query_id"], row["movie_id"]))
        judged_queries = {r["query_id"] for r in qrels}
        self.assertTrue(all(q in judged_queries for q in self.queries[:10]))
        self.assertFalse(any(q in judged_queries for q in self.queries[10:]))  # final not judged yet
        self.assertEqual(self.run_cli("check")[0], 0)

        code, output = self.run_cli("report", "--run", f"tfidf={self.run_dir / 'tfidf.csv'}")
        self.assertEqual(code, 0, output)
        report = (self.folder / "report.md").read_text()
        self.assertIn("## Judgment coverage", report)
        self.assertIn("A movie missing from `qrels.csv` is unjudged", report)
        # final queries are pooled but not judged: the overlap check must not claim "no overlap"
        self.assertIn("Not complete: 14 queries have no judgments yet", report)
        self.assertNotIn("No development/final pair reaches", report)
        self.assertNotIn("Among the judged queries", report)  # no final query is judged

    def test_supplementary_round(self):
        runs = ["--run", f"tfidf={self.run_dir / 'tfidf.csv'}", "--run", f"bm25={self.run_dir / 'bm25.csv'}"]
        self.assertEqual(self.run_cli("pool", "--split", "development", *runs, "--random-n", "2")[0], 0)
        self.assertEqual(self.run_cli("assign")[0], 0)
        self.assertEqual(self.run_cli("sheets", "--kind", "main", "--split", "development")[0], 0)
        main = sorted((self.folder / "sheets" / "main").glob("*.csv"))
        for sheet in main:
            self.fill(sheet, sheet.stem)  # no skew: judges agree
        self.assertEqual(self.run_cli("collect", *map(str, main))[0], 0)
        self.assertEqual(self.run_cli("resolve")[0], 0)
        self.assertEqual(self.run_cli("qrels", "--split", "development")[0], 0)
        before = len(jd.read_csv(self.folder / "qrels.csv"))

        # a later method's unjudged movies for q01
        pooled = jd.pool_pairs(jd.read_csv(self.folder / "pools.csv"))
        extra = [m for m in sorted(jd.load_corpus(FIXTURE)) if ("q01", m) not in pooled][:2]
        pairs = self.root / "supplement.csv"
        jd.write_csv(pairs, jd.POOL_FIELDS,
                     [{"query_id": "q01", "movie_id": m, "sources": "dense", "best_rank": 1} for m in extra])
        self.assertEqual(self.run_cli("extend", str(pairs), "--reason", "test")[0], 0)
        self.assertEqual(self.run_cli("extend", str(pairs), "--reason", "test")[0], 1)  # already pooled
        meta = json.loads((self.folder / "pools_meta.json").read_text())
        self.assertEqual(meta["development"]["supplements"][0]["pairs"], 2)
        self.assertEqual(self.run_cli("qrels", "--split", "development")[0], 1)  # new pairs not judged
        self.assertEqual(self.run_cli("report")[0], 0)
        self.assertIn("2 pooled pairs not judged yet", (self.folder / "report.md").read_text())

        self.assertEqual(self.run_cli("sheets", "--kind", "supplement", "--split", "development")[0], 0)
        sheets = sorted((self.folder / "sheets" / "supplement").glob("*.csv"))
        assignment = next(a for a in jd.read_csv(self.folder / "assignments.csv") if a["query_id"] == "q01")
        self.assertEqual({s.stem for s in sheets}, {assignment["judge_a"], assignment["judge_b"]})
        for sheet in sheets:
            self.assertEqual({(r["query_id"], r["movie_id"]) for r in jd.read_csv(sheet)},
                             {("q01", m) for m in extra})
            self.fill(sheet, sheet.stem)
        code, output = self.run_cli("collect", "--kind", "supplement", *map(str, sheets))
        self.assertEqual(code, 0, output)
        self.assertEqual(self.run_cli("resolve")[0], 0)
        self.assertEqual(self.run_cli("qrels", "--split", "development")[0], 0)
        self.assertEqual(len(jd.read_csv(self.folder / "qrels.csv")), before + 2)


if __name__ == "__main__":
    unittest.main()
