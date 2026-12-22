# Labeling runbook

How the team applies the [evaluation protocol](protocol.md) to the prepared corpus: pool candidates, calibrate, judge twice, resolve disagreements and write `qrels.csv`. The protocol says what must be true; this page says which command to run and who does what. Commands are run from the project root and use [`scripts/judgments.py`](../../scripts/judgments.py).

Nothing on this page is a result. Scope, coverage and agreement numbers appear in [`report.md`](report.md), which the `report` command generates once labeling is finished.

## Before starting

1. The prepared corpus exists at `data/processed/movies.jsonl` (see the [data guide](../README.md#preparing-the-corpus)).
2. The retrieval runs exist. Save one CSV per ranked method under `artifacts/runs/` (ignored by Git), plus the Boolean result sets:

   | File | Columns |
   | --- | --- |
   | `artifacts/runs/<method>.csv` | `query_id,movie_id,rank`; rank 1 is best. Without `rank`, file order is the ranking. |
   | `artifacts/runs/boolean.csv` | `query_id,movie_id`; the full result set of the frozen Boolean query |
   | `data/judgments/manual.csv` (optional) | `query_id,movie_id,judge`; movies judges add by hand |

3. The five judges have IDs `j1`–`j5`. The coordinator keeps the mapping to people outside the repository.

Install the package as described in [src/README.md](../../src/README.md), then run the checks first: `python -m pytest tests/test_judgments.py`.

## Steps

| Step | Who | Command | Output |
| --- | --- | --- | --- |
| 0. Feasibility screen | Each judge | `python scripts/judgments.py find <term> [<term> ...]` | Confirms at least five plausible relevant movies per query; record extra candidates in `manual.csv` |
| 1. Pool the development queries | Ranking and evaluation owner | `python scripts/judgments.py pool --split development --run tfidf=artifacts/runs/tfidf.csv --run bm25=artifacts/runs/bm25.csv --boolean artifacts/runs/boolean.csv` | `pools.csv`, `pools_meta.json` |
| 2. Assign judges | Coordinator | `python scripts/judgments.py assign` | `assignments.csv`: two judges per query, balanced |
| 3. Calibration sheets | Coordinator | `python scripts/judgments.py sheets --kind calibration --judges j1 j2 j3 j4 j5` | One sheet per judge, same 12 movies for `q01` and `q03`, in `sheets/calibration/` |
| 4. Calibration agreement | Coordinator | `python scripts/judgments.py calibration data/judgments/sheets/calibration/*.csv` | Kappa and the movies to discuss; write the outcome to `calibration_log.md` |
| 5. Main sheets | Coordinator | `python scripts/judgments.py sheets --kind main --split development` | One sheet per judge in `sheets/main/` |
| 6. Judge independently | Each judge | Fill the `grade` column (0–3) of their own sheet; add a `note` when unsure | Filled `<judge>.csv` |
| 7. Collect | Coordinator | `python scripts/judgments.py collect data/judgments/sheets/main/*.csv` | `annotations.csv` (raw grades) |
| 8. Find disagreements | Coordinator | `python scripts/judgments.py resolve` | `resolutions.csv`; reports how many need a third judge |
| 9. Third judges | Coordinator, then third judges | `python scripts/judgments.py sheets --kind third --judges j1 j2 j3 j4 j5`, fill, then `collect --kind third data/judgments/sheets/third/*.csv`, then `resolve` again | Median decisions are filled in automatically |
| 10. Discussion | The three judges of each open pair | Edit `resolutions.csv`: set `method`, `final_grade` and `rationale` for every blank row | Decisions on file |
| 11. Build qrels | Coordinator | `python scripts/judgments.py qrels --split development` | `qrels.csv` |
| 12. Final queries | Ranking and evaluation owner | Freeze every configuration, rerun the methods on the final queries, then `pool --split final ...` and repeat steps 5–11 with `--split final` for sheets, and `qrels` without `--split` at the end | Complete `qrels.csv` |
| 12b. Supplementary round | Ranking and evaluation owner, then the assigned judges | `python scripts/judgments.py extend <pairs.csv> --reason "..."`, then `sheets --kind supplement`, fill, `collect --kind supplement <sheets>`, then steps 8–11 | Grades for a later method's unjudged top-15 movies (protocol, section 3); each judge only sees pairs they have not graded |
| 13. Report and check | Coordinator | `python scripts/judgments.py report --run tfidf=artifacts/runs/tfidf.csv --run bm25=artifacts/runs/bm25.csv --run dense=artifacts/runs/dense.csv`, then `check` | `report.md`; a clean `check` |

Sheets are written to `data/judgments/sheets/`. They contain movie text from the ignored corpus, so they are not committed.

Step 12 is the only point where final queries are run. Do not look at final-query rankings or scores before the configuration is frozen (protocol, section 1).

## Instructions for judges

- Judge the movie against the **information need**, using only `title`, `overview`, `genres` and `keywords`. Do not look the movie up and do not use memory of the film.
- Use the [rubric](protocol.md#2-relevance-rubric): 3 central, 2 major part, 1 marginal, 0 absent. A 2 or 3 needs support in the overview.
- Grade independently. Do not discuss grades or look at another judge's sheet until the coordinator says so.
- Do not edit any column other than `grade` and `note`, and do not delete rows. Every row needs a grade.
- Keep the file as UTF-8 CSV. Open it in Google Sheets or import it into Excel as text, so movie IDs and accents are not changed.

## Calibration log

Copy this template to `calibration_log.md` and fill it in. Calibration grades are practice data and are not copied into `annotations.csv`.

```markdown
# Calibration log

- Date:
- Queries and movies: q01, q03; 12 movies each
- Mean pairwise kappa (relevant vs not): 
- Mean pairwise weighted kappa (grades): 
- Target met (binary kappa at least 0.6)? yes / no, round 2 needed

## Rubric clarifications

| Movie ID | Query | Grades | Decision | Wording added to the protocol |
| --- | --- | --- | --- | --- |
```

If the target is missed, reword the rubric, record the change here and in the protocol, and repeat calibration on new movies with `--calibration-queries` and a different `--seed`.

## What is committed

Commit: `pools.csv`, `pools_meta.json`, `assignments.csv`, `annotations.csv`, `resolutions.csv`, `calibration_log.md`, `qrels.csv` and `report.md`. Do not commit the sheets or the run files. Raw annotations are never edited; a corrected grade is appended as a new row with a note, and the latest row for a judge and pair is used.

## Judged scope and limits

These limits come from the protocol and are repeated in `report.md`:

- Only pooled movies are judged. A movie missing from `qrels.csv` is unjudged, not irrelevant, and is never written as 0.
- Recall is recall against the judged pool, not against the whole corpus. It can overstate true recall if every method missed a relevant movie. A relevant random control means a query's recall is unreliable.
- Methods that fed the pool have a small advantage. A method added later needs its top 15 pooled and judged first.
- The `report` command flags any method whose mean `judged@10` is below 0.9, queries with fewer than three relevant movies, queries with no relevant movie (excluded from averages) and any development/final pair whose relevant sets overlap.
- Comparisons hold only for these queries, this corpus snapshot (recorded by its SHA-256 in `pools_meta.json`) and this pool.

## Deviations from the protocol

Counts below come from `resolutions.csv`. A disagreement is a pair on which the two assigned judges gave different grades; a third judge graded each one blind.

| Split | Judged pairs | Disagreements | Settled by median of three | No group discussion held, median used | Of those, relevant (grade 2-3) |
| --- | --- | --- | --- | --- | --- |
| Development | 358 | 119 | 67 | 52 | 26 |
| Final | 697 | 216 | 91 | 125 | 71 |
| Total | 1,055 | 335 | 158 | 177 | 97 |

For the 177 disagreements whose three grades crossed the relevance threshold or spanned two or more grades, the protocol requires a discussion among the three judges. It was not held because of the deadline. The coordinator used the median of the three independent grades instead (method `discussion_median` in `resolutions.csv`, with this stated in each rationale). These grades are less reliable than the rest: they are about 17% of all judged pairs, and 97 of them (about 9% of all pairs) are relevant. Per-query metrics on queries with many such pairs should be read with this in mind.

Two collection problems were found and fixed. The first collection of the 116 supplementary development pairs contained identical grades from both assigned judges, so those pairs were regraded independently. The first collection of the final-split grades also contained identical grades from both judges and almost no notes; `annotations.csv` was rebuilt from the judges' own graded sheets, keeping the third-judge grades. The final qrels did not change in the rebuild. The regrade changed 72 development qrels rows.

Calibration was run once, before the development main round, on q01 and q03 (see [`calibration_log.md`](calibration_log.md)). It was not repeated for the final queries, because the rubric did not change after calibration.

The development pools use TF-IDF, BM25 and random controls only. Dense, the Boolean sets and hand-added movies were not in them; dense and the changed BM25 setting were covered by a supplementary round (116 pairs). The final pools use TF-IDF, BM25, dense, the capped Boolean sets and random controls.
