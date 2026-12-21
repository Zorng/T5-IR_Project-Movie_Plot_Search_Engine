"""Checks for the rule-based labels of title, character, actor and company needs (#25)."""

import json
import unittest

from movie_search.search_needs import REVIEW, label, normalize


def movie(**fields):
    record = {"title": "", "overview": "", "character_names": [], "top_cast": [], "production_companies": []}
    record.update(fields)
    return record


class NormalizeTests(unittest.TestCase):
    def test_accents_case_and_punctuation(self):
        self.assertEqual(normalize("Penélope Cruz"), ["penelope", "cruz"])
        self.assertEqual(normalize("Samuel L. Jackson"), ["samuel", "l", "jackson"])
        self.assertEqual(normalize("Bruce Wayne/Batman"), ["bruce", "wayne", "batman"])


class TitleTests(unittest.TestCase):
    rule = {"type": "title", "names": ["spiderman"]}

    def test_hyphenated_and_joined_titles_match(self):
        self.assertEqual(label(movie(title="The Amazing Spider-Man 2"), self.rule)[0], 3)
        self.assertEqual(label(movie(title="Spiderman"), self.rule)[0], 3)

    def test_match_must_respect_word_boundaries(self):
        rule = {"type": "title", "names": ["xmen"]}
        self.assertEqual(label(movie(title="X-Men: First Class"), rule)[0], 3)
        self.assertEqual(label(movie(title="The Boxmen"), rule)[0], 0)

    def test_other_titles_are_zero(self):
        self.assertEqual(label(movie(title="Spider Baby"), self.rule)[0], 0)


class CreditTests(unittest.TestCase):
    def test_exact_actor_with_punctuation_and_accents(self):
        rule = {"type": "actor", "names": ["samuel l jackson"]}
        self.assertEqual(label(movie(top_cast=["Samuel L. Jackson"]), rule)[0], 3)
        rule = {"type": "actor", "names": ["penelope cruz"]}
        self.assertEqual(label(movie(top_cast=["Penélope Cruz"]), rule)[0], 3)

    def test_different_actor_with_shared_first_name_is_zero(self):
        rule = {"type": "actor", "names": ["jean claude van damme"]}
        self.assertEqual(label(movie(top_cast=["Jean-Claude Donda"]), rule)[0], 0)

    def test_character_variants_go_to_review(self):
        rule = {"type": "character", "names": ["ellen ripley"]}
        self.assertEqual(label(movie(character_names=["Ellen Ripley"]), rule)[0], 3)
        self.assertEqual(label(movie(character_names=["Lieutenant Ellen Ripley"]), rule)[0], REVIEW)
        self.assertEqual(label(movie(character_names=["Tom Ripley"]), rule)[0], REVIEW)  # shared surname
        self.assertEqual(label(movie(character_names=["Dallas"], overview="Ellen Ripley wakes up"), rule)[0], REVIEW)
        self.assertEqual(label(movie(character_names=["Dallas"]), rule)[0], 0)

    def test_exact_credit_wins_over_other_labels(self):
        rule = {"type": "character", "names": ["john mcclane"]}
        record = movie(character_names=["Lucy McClane", "John McClane"])
        self.assertEqual(label(record, rule)[0], 3)

    def test_company_aliases_and_shared_names(self):
        rule = {"type": "company", "names": ["dreamworks"], "aliases": ["dreamworks skg"]}
        self.assertEqual(label(movie(production_companies=["DreamWorks SKG"]), rule)[0], 3)
        self.assertEqual(label(movie(production_companies=["Oriental DreamWorks"]), rule)[0], REVIEW)
        self.assertEqual(label(movie(production_companies=["Universal Pictures"]), rule)[0], 0)

    def test_company_alias_with_different_words(self):
        rule = {"type": "company", "names": ["20th century fox"],
                "aliases": ["twentieth century fox film corporation"]}
        self.assertEqual(label(movie(production_companies=["Twentieth Century Fox Film Corporation"]), rule)[0], 3)
        self.assertEqual(label(movie(production_companies=["20th Century Fox Russia"]), rule)[0], REVIEW)
        # without a shared name, a branch that spells the name differently is not caught
        self.assertEqual(label(movie(production_companies=["Twentieth Century Fox Television"]), rule)[0], 0)
        rule["shared"] = ["century fox"]
        self.assertEqual(label(movie(production_companies=["Twentieth Century Fox Television"]), rule)[0], REVIEW)

    def test_unknown_type_is_rejected(self):
        with self.assertRaises(ValueError):
            label(movie(), {"type": "director", "names": ["x"]})



class WorkflowTests(unittest.TestCase):
    """pool -> label -> review -> qrels on the fixture movies, in a temporary folder."""

    def setUp(self):
        import importlib.util
        import shutil
        import tempfile
        from pathlib import Path

        from movie_search import judgments as jd

        self.jd = jd
        root = Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location("search_needs_cli", root / "scripts" / "search_needs.py")
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "data" / "processed").mkdir(parents=True)
        shutil.copy(root / "data" / "fixtures" / "movies.jsonl", self.root / "data" / "processed" / "movies.jsonl")
        folder = self.root / "data" / "judgments" / "search_needs"
        folder.mkdir(parents=True)
        queries = [
            {"query_id": "q25", "split": "development", "query": "Elara Voss",
             "information_need": "Movies featuring the character Elara Voss."},
            {"query_id": "q26", "split": "final", "query": "Sam Kim",
             "information_need": "Movies with Sam Kim in the credited cast."},
        ]
        (folder / "queries.jsonl").write_text("".join(json.dumps(q) + "\n" for q in queries))
        (folder / "rules.json").write_text(json.dumps({
            "q25": {"type": "character", "names": ["elara voss"]},
            "q26": {"type": "actor", "names": ["sam kim"]},
        }))
        runs = self.root / "artifacts" / "runs" / "search_needs"
        runs.mkdir(parents=True)
        for method, order in (("tfidf", ["1", "4", "2"]), ("bm25", ["4", "1", "7"]), ("dense", ["2", "1", "6"])):
            rows = [{"query_id": q, "movie_id": m, "rank": i}
                    for q in ("q25", "q26") for i, m in enumerate(order, 1)]
            jd.write_csv(runs / f"{method}.csv", ["query_id", "movie_id", "rank"], rows)

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.cli.main(["--root", str(self.root), *argv])

    def test_full_workflow(self):
        folder = self.root / "data" / "judgments" / "search_needs"
        self.assertEqual(self.run_cli("pool", "--random-n", "1"), 0)
        self.assertEqual(self.run_cli("label"), 0)
        labels = {(r["query_id"], r["movie_id"]): r["rule_grade"] for r in self.jd.read_csv(folder / "labels.csv")}
        self.assertEqual(labels[("q26", "1")], "3")         # Sam Kim credited
        self.assertEqual(labels[("q26", "4")], "0")         # not credited
        self.assertEqual(labels[("q25", "4")], "0")         # Elara Vossler is a different name
        self.assertEqual(labels[("q25", "1")], REVIEW)      # "Commander Elara Voss" contains the name
        self.assertEqual(labels[("q25", "2")], REVIEW)      # "Mara Voss" shares the surname
        self.assertEqual(self.run_cli("qrels"), 1)          # review pairs have no grade yet

        sheets = self.root / "data" / "judgments" / "sheets" / "search_needs"
        for reviewer, grades in (("r1", {"1": "3", "2": "0"}), ("r2", {"1": "3", "2": "1"})):
            rows = self.jd.read_csv(sheets / f"{reviewer}.csv")
            for row in rows:
                row["grade"] = grades[row["movie_id"]]
            self.jd.write_csv(sheets / f"{reviewer}.csv", self.cli.REVIEW_FIELDS, rows)
        self.assertEqual(self.run_cli("collect", str(sheets / "r1.csv"), str(sheets / "r2.csv")), 0)
        self.assertEqual(self.run_cli("qrels"), 1)          # one disagreement is open

        resolutions = self.jd.read_csv(folder / "resolutions.csv")
        self.assertEqual([(r["movie_id"], r["grades"]) for r in resolutions], [("2", "0;1")])
        resolutions[0].update(final_grade="0", rationale="a different character with the same surname")
        self.jd.write_csv(folder / "resolutions.csv", self.cli.RESOLUTION_FIELDS, resolutions)
        self.assertEqual(self.run_cli("resolve"), 0)
        self.assertEqual(self.run_cli("qrels"), 0)
        qrels = {(r["query_id"], r["movie_id"]): r["relevance"] for r in self.jd.read_csv(folder / "qrels.csv")}
        self.assertEqual(qrels[("q25", "1")], "3")
        self.assertEqual(qrels[("q25", "2")], "0")
        self.assertEqual(set(qrels), set(labels))           # every pooled pair has exactly one grade


if __name__ == "__main__":
    unittest.main()
