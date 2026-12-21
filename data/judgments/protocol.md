# Evaluation protocol

This protocol fixes how queries are judged and how retrieval results are scored, so that Boolean, TF-IDF and BM25 (and any later method) are compared on the same evidence. It follows the Session 4 test-collection concepts: queries, documents and graded relevance judgments, scored with Precision, Recall, F1 and NDCG.

Scope: query design, relevance judgments and the evaluation design. Producing the labels, implementing the metrics, running retrieval experiments and evaluating RAG answers are separate tasks. The resulting judgments are in `qrels.csv`, and their scope, coverage and agreement are in [`report.md`](report.md). Unjudged pairs are never filled with zeros.

File formats are in the [data guide](../README.md#evaluation-data). Judges are identified as `j1`–`j5`; the coordinator keeps the mapping to people outside the repository.

## 1. Queries

[`queries.jsonl`](queries.jsonl) holds 24 queries, `q01`–`q24`: 10 development and 14 final. Each describes a broad plot or theme need (the proposal's focus, since overviews are short), written as a natural-language query plus a one-to-two-sentence information need that says what a relevant movie must feature.

| Split | Queries | Use |
| --- | --- | --- |
| `development` | `q01`–`q10` | Tuning: tokenization, stop words, BM25 `k1`/`b`, and the rubric calibration round |
| `final` | `q11`–`q24` | One-time reporting of the compared methods; never used for tuning |

Rules:

- **Near-duplicates stay together.** Needs that ask for the same plot element, or would plausibly share many relevant movies, are in the same split. For example, space survival and alien invasion (`q01`, `q02`) and the detective and serial-killer needs (`q03`, `q04`) are development; spy, World War II, prison-escape and heist needs (`q11`–`q14`) are final.
- **Overlap check after judging.** Before any evaluation, compute the overlap of relevant sets (grade 2 or 3) for every development/final pair. If any pair shares at least 20% of the union (Jaccard), the development query is dropped from tuning and listed in the results; final queries are never removed because of tuning data.
- **Final queries are reserved.** No tokenizer, stop-word, weighting, parameter or query-handling decision may use final-query rankings or scores. Configurations are chosen on development queries, written down and frozen; final pools are then generated and final results computed once. A bug fix after that is allowed only with the change logged, and is never driven by final scores.
- **Frozen text.** Query text and information need may be edited only before pool generation starts. Query IDs are never reused or renumbered.
- **Feasibility screen (before pooling).** Judges search the processed corpus by hand (title, genre and keyword lookups, not the retrieval systems' rankings) and confirm each query has at least five plausible relevant movies. A query that fails is replaced by a new ID in the same split. This screen does not use system output, so it does not leak into tuning.
- **Boolean formulations** (AND/OR/NOT expressions) are written by the Boolean-search owner in a separate file, from the information need, and frozen before any final run. They do not belong in `queries.jsonl`.

## 2. Relevance rubric

### What judges may use

A judge sees only the movie's **title, overview, genres and keywords** from `processed/movies.jsonl`. Cast, producers, companies, budget, dates, runtime and the retrieval rank or score are hidden. Judges do not look the movie up elsewhere and do not use outside memory of the film to add plot that the text does not state.

- A grade of **2 or 3 requires support in the overview.** Genres and keywords alone can justify at most a **1**.
- Judge the match to the **information need**, not to the query words. A movie can be relevant without containing the query terms, and containing them does not make it relevant.

### Grades

| Grade | Label | Definition |
| --- | --- | --- |
| 3 | Highly relevant | The need is the movie's central plot. A reader who wanted this need would be satisfied. |
| 2 | Relevant | The need is a major, clearly stated part of the plot, but not the whole story, or only part of the need is met. |
| 1 | Marginal | The need appears only briefly, as background or setting, or only in genres or keywords, or the movie is a near miss on the need. |
| 0 | Not relevant | The need is absent from the text. |

**Relevance threshold:** grades **2 and 3 are relevant**; grades 0 and 1 are not. Binary relevance is always derived from the graded labels with this rule at evaluation time. There is no second, separately labeled binary set, and binary labels are never stored.

### Illustrations

These use the fictional movies in [`../fixtures/movies.jsonl`](../fixtures/movies.jsonl). The grades are **examples of how to apply the rubric, not recorded judgments**.

Need `q01` (space exploration and survival):

| Fixture movie | Overview (shortened) | Example grade | Why |
| --- | --- | --- | --- |
| `3` Space Rescue | A space pilot must rescue a crew stranded in space. | 3 | Space survival is the whole plot. |
| `1` Beyond the Stars | A crew searches for a new home in space. | 2 | Space exploration is central, but survival is not stated. |
| `7` Deep Water Signal | An ocean scientist receives a mysterious signal from beneath the sea. | 1 | Science-fiction genre only; the text is not about space. |
| `2` Ocean Journey | A family travels across the ocean to find a new home. | 0 | Nothing about space. |

Need `q03` (a detective investigating a disappearance):

| Fixture movie | Overview (shortened) | Example grade | Why |
| --- | --- | --- | --- |
| `8` A Small Rescue | A child and a dog rescue a lost cat in their neighborhood. | 1 | Something goes missing, but there is no investigator or investigation. |

A movie whose overview never mentions space but carries the keyword "space" is capped at 1 for `q01`, however good the keyword match looks.

### Character-name evaluation (proposed extension)

Issue [#13](https://github.com/Zorng/T5-IR_Project-Movie_Plot_Search_Engine/issues/13) adds `character_names` to the movie records and searchable text. Review this extension with the evaluation and labeling owners ([#4](https://github.com/Zorng/T5-IR_Project-Movie_Plot_Search_Engine/issues/4) and [#7](https://github.com/Zorng/T5-IR_Project-Movie_Plot_Search_Engine/issues/7)) before adding character queries to the judged collection. The existing plot queries and their rubric stay as defined above.

Candidate development information needs, pending agreement:

| Query | Information need |
| --- | --- |
| `John McClane` | Find movies featuring the character John McClane. The supplied credits contain this exact label in five movies. |
| `Ellen Ripley` | Find movies featuring Ellen Ripley, including the credited variant Lieutenant Ellen Ripley. The supplied credits contain these labels in two movies. |

These are feasibility examples from the prepared records. Assign new query IDs after approval. Character lookup can have fewer than five relevant movies; agree on a minimum feasibility threshold for these narrow needs and flag small relevant sets in the results. Keep the 24 plot queries and their IDs intact during ongoing labeling.

For an agreed character-name query, let judges inspect `character_names` alongside title and overview as direct source evidence of the requested character. The labeling workflow in #7 needs to expose the names in its judge sheets (`SHEET_FIELDS` and sheet generation in the judgments module) and include the field in `find_movies` for manual feasibility checks. Use the following proposed identity-oriented rubric with the existing 0–3 scale and relevant threshold of 2:

- **3:** The credited label or explicit text confirms the requested character, including a clearly identifiable alias or composite label.
- **2:** The credited name is a variant and the readable record provides sufficient context to identify the requested character.
- **1:** The record provides an ambiguous partial name or shared tokens with insufficient context to confirm the identity.
- **0:** The available record provides no evidence of the requested character or identifies a different character.

Review whole readable character labels and any explicit supporting text. A shared surname, separate matching words, retrieval score, actor name, or outside knowledge alone cannot establish the identity. Missing or ambiguous credits limit the evidence; record uncertainty under the existing judging procedure. The overview-based rubric continues to apply to plot and theme queries.

The new document-building rule changes retrieval rankings and the corpus fingerprint. After agreeing on the extension, rebuild the index, regenerate development runs and review candidate pools with the labeling owner. Preserve existing raw annotations and their original query and corpus provenance. Review coverage of newly pooled results, repeat calibration for the new character rubric and record any changes before freezing final configurations. Keep all unjudged pairs absent from `qrels.csv` until judges resolve them.

### Search-need evaluation: title, character, actor and company (#25)

Issue [#25](https://github.com/Zorng/T5-IR_Project-Movie_Plot_Search_Engine/issues/25) compares dense retrieval with TF-IDF and BM25 on four further kinds of need. They are kept in a separate collection, [`search_needs/`](search_needs/), so the 24 plot queries, their judgments and their provenance are unchanged. Written on 2026-12-22, before any run of these queries.

**Queries.** 16 queries, q25–q40, two development and two final per type, in [`search_needs/queries.jsonl`](search_needs/queries.jsonl). They were chosen from the prepared records by hand (the feasibility screen, using record fields and not system rankings) to cover the cases the issue names:

| Type | Development | Final | Case tested |
| --- | --- | --- | --- |
| Title | q25 `spiderman`, q26 `star wars` | q27 `harry potter`, q28 `xmen` | joined form of a hyphenated title; exact multi-word titles |
| Character | q29 `John McClane`, q30 `Ellen Ripley` | q31 `Jack Sparrow`, q32 `Bruce Wayne` | credited variants (rank or title before the name, combined labels such as `Bruce Wayne / Batman`) and other characters sharing the surname |
| Actor | q33 `Samuel L Jackson`, q34 `Penelope Cruz` | q35 `Robert Downey Jr`, q36 `Jean-Claude Van Damme` | initials and suffixes without punctuation, a missing accent, a hyphenated first name shared by other actors |
| Company | q37 `Pixar`, q38 `Marvel` | q39 `DreamWorks`, q40 `20th Century Fox` | company aliases: `Pixar Animation Studios`, several Marvel and DreamWorks companies, `Twentieth Century Fox Film Corporation` |

**Rubric.** The same 0–3 scale and relevance threshold of 2. For character needs, the proposed identity rubric above is used. For title, actor and company needs, the evidence is the record's title, `top_cast` or `production_companies`: 3 when the record confirms the need, 0 when it does not, 1–2 only for unclear cases decided by reviewers. Outside knowledge is not used.

**Labeling (deviation from the two-judge process).** For these identity needs the answer is mostly stated in the record, so relevance is labeled by fixed rules ([`search_needs.py`](../../src/movie_search/search_needs.py), with the rule per query in [`search_needs/rules.json`](search_needs/rules.json)), applied only to pooled pairs:

- Grade 3: the title contains the series name (any spacing or hyphenation, on word boundaries), or a credited name equals the requested name or one of the variants the information need accepts, after case, accents and punctuation are ignored.
- Grade 0: no credited name, and for titles no title, matches at all.
- Review: everything in between, such as a longer credited label containing the name, a shared surname, a different company sharing the name, or a character named only in the overview. Two reviewers grade these independently with the rubric; disagreements are settled with a written rationale in `search_needs/resolutions.csv`.

Rule labels, review grades and resolutions are recorded separately (`labels.csv`, `reviews.csv`, `resolutions.csv`), so every grade in `search_needs/qrels.csv` can be traced to a rule or to reviewers. The rules were fixed before the runs and are not changed to suit results.

**Pools.** Top 15 of TF-IDF, BM25 and dense, plus 5 random controls per query (seed 0), using the frozen configuration in [`frozen_config.md`](frozen_config.md). There is no Boolean run for these queries. Unjudged pairs are never written as 0.

**Reporting.** Results are reported per need type and separately from the plot queries, development and final apart, with the same metrics and policies as sections 4 and 5. Known limits, stated with the results:

- Dense retrieval embeds only the title and overview. Actor, company and character names are visible to it only when the overview happens to mention them, so it is expected to be weak on those needs by design, not because of the model alone.
- `top_cast` keeps only the five top-billed actors; an actor in a smaller role is not in the record and cannot be judged relevant.
- Many relevant movies exist for some needs (for example over 200 for 20th Century Fox), so Recall@10 is small by construction.
- Four queries per type support examples and patterns, not general conclusions.

## 3. Judged scope and candidate selection

Judging every movie for every query is not feasible (about 4,800 movies × 24 queries), so judgments cover a **pool of candidates** per query.

### Candidate pools

For each query the pool is the union of:

1. the **top 15** movies from each ranked method (TF-IDF and BM25, plus any later ranked method);
2. the **Boolean result set**, capped at 20 movies: if the set is larger, a random sample of 20 using the seed recorded in the pool metadata;
3. up to **3 movies each judge adds by hand** from the corpus search of the feasibility screen;
4. **5 random control movies** drawn with a recorded seed from the rest of the corpus.

Pool depth 15 exceeds the cutoff of 10, so the top 10 of every pooled method is fully judged. A rough budget is 50 movies per query, about 2,400 independent judgments across the 24 queries and two judges each, or roughly 2.5 hours per judge at 20 seconds per movie. Reduce the Boolean cap or pool depth, and record the change, if this proves too heavy.

Pools are generated by the ranking-and-evaluation owner after the development configuration is fixed for development queries, and once after the configuration freeze for final queries. Judges see pooled movies in a random order, without source, rank or score.

### Unjudged is not irrelevant

`qrels.csv` records only explicitly judged pairs. A movie missing from it is **unjudged**, which is different from a judged grade of 0. Absent pairs are never written as zeros. When scoring, an unjudged movie in a ranking contributes no gain (the same as grade 0), but this is a scoring convention, not a claim that it is irrelevant. That is why coverage is reported.

### Judgment coverage

For each query and method, `judged@k` is the fraction of the top `k` results that have a judgment. Report `judged@10` per query and averaged per method and split.

- Because pool depth is 15, a method pooled with the same configuration has `judged@10` = 1.0 by construction.
- Coverage falls when a configuration changes after pooling, which is expected while tuning on development queries. If the mean `judged@10` of a method is below **0.9**, judge its unjudged top-10 movies before reporting it (a supplementary round under this same protocol) or label the numbers as lower bounds.
- A method added later (dense, hybrid) must have its top 15 pooled and judged before it is reported, so it is not scored against a pool built from other systems.
- The random controls estimate what the pool misses: if a control is judged 2 or 3, report it and flag that query's recall as unreliable, since more relevant movies exist than the pool shows.

### How recall is supported

Recall needs the total number of relevant movies, which is unknown without judging everything. Recall is therefore **recall against the judged pool**: the denominator is the number of judged movies with grade 2 or 3. It is called "recall (judged pool)" in every table and is never described as recall over the whole corpus. Pooling from several methods plus manual additions makes this denominator a reasonable proxy for the true count, and it can only overstate recall when relevant movies are missed by every method. Pooled methods also gain a small advantage from contributing to the pool; this is stated alongside the results.

### Fully judged subset (fallback)

If pooled judging proves too heavy, the team may instead fix a subset `S` of movies (listed in `subset_movie_ids.txt`), judge every movie in `S` for every query, restrict all indexes and rankings to `S`, and report every metric only on `S`. Results on `S` are labeled as such and are never compared with full-corpus numbers. The subset and its selection rule are fixed before any final run. The effort is `|S|` × 24 judgments (before the second judge), so `S` must be small.

## 4. Evaluation design

### Ranked methods

For query `q` and ranked method `m`, take the ranked list of `movie_id` strings, best first, ties broken by ascending `movie_id` (string order). If fewer results are returned than `k`, the missing positions count as not relevant. Let `g(q, d)` be the resolved grade, treating unjudged as 0, and `Rel(q)` the judged movies with `g ≥ 2`, with `N(q) = |Rel(q)|`.

| Metric | Definition | Cutoffs |
| --- | --- | --- |
| **NDCG@k (primary)** | `DCG@k / IDCG@k`, with `DCG@k = Σ (2^g − 1) / log2(i + 1)` over ranks `i = 1..k`. `IDCG@k` is the DCG of the best possible top `k` made from all judged movies for the query. | **5** (primary), 10 |
| Precision@k | `|top k ∩ Rel(q)| / k` (denominator is always `k`) | 5, 10 |
| Recall@k (judged pool) | `|top k ∩ Rel(q)| / N(q)` | 10 |
| F1@k | `2PR / (P + R)`, and 0 when both are 0, using Precision@k and Recall@k at the same `k` | 10 |

Model selection on development queries uses NDCG@5; the other metrics are reported for context. Graded gains `2^g − 1` match the Session 4 lab, so a grade-3 movie is worth seven times a grade-1 movie.

### Aggregation

- Compute each metric per query, then take the **unweighted mean over queries** within a split. Development and final means are reported separately and never merged.
- Always report the number of queries used and the per-query values in a supplementary table.
- For the primary comparison (NDCG@5), also report the per-query difference between methods with a paired bootstrap 95% confidence interval (10,000 resamples, seed 0) and counts of queries won, tied and lost. With 14 final queries, differences whose interval contains 0 are not described as one method being better.

### Queries with no relevant movies

A query with `N(q) = 0` has an undefined ideal ranking and recall. It is **excluded from every metric for every method**, so the compared means use the same query set, and the excluded query IDs and the reason are listed beside each table. A query with fewer than 3 relevant movies after judging stays in the evaluation but is flagged, because its recall and NDCG are unstable. Queries are never replaced after pooling begins, because that would use system output to choose queries.

### Boolean set results versus ranked results

A Boolean query returns an unordered set `B(q)`, the full set of matching movies, so rank-based metrics do not apply. Boolean results are **reported in a separate table** with set-based metrics, and are never placed in the same table or ranked against NDCG, Precision@k or Recall@k:

- Precision = `|B(q) ∩ Rel(q)| / |B(q)|`, Recall (judged pool) = `|B(q) ∩ Rel(q)| / N(q)`, F1 as the harmonic mean; an empty set scores 0 for all three, and the number of empty results is reported.
- Unjudged returned movies count as not relevant. If `|B(q)|` is larger than the 20-movie pool cap, only a random sample is judged, so precision is instead estimated as the share of relevant movies in that sample, labeled as an estimate with the sample size. Recall still uses the judged pool.
- Optionally, add a supplementary comparison that scores the ranked methods at `k = |B(q)|` against the Boolean set. It is labeled as matched-size and does not replace the main tables.

## 5. Labeling procedure

### Roles and files

All five team members judge (`j1`–`j5`). Files live in this folder and are created by the labeling task, in this order:

| File | Purpose | Columns |
| --- | --- | --- |
| `pools.csv` | Candidate pool per query, with provenance | `query_id`, `movie_id`, `sources` (`tfidf`, `bm25`, `boolean`, `manual`, `random`; `;`-separated), `best_rank` |
| `pools_meta.json` | Reproducibility record: processed-corpus SHA-256, method configurations, pool depth, seeds, date | n/a |
| `assignments.csv` | Judge pairing per query | `query_id`, `judge_a`, `judge_b` |
| `annotations.csv` | Every raw grade from every judge (long format) | `query_id`, `movie_id`, `judge`, `grade`, `note` |
| `resolutions.csv` | One row for each disagreement with its final decision | `query_id`, `movie_id`, `grades` (`j1=2;j4=0;j3=1`), `method`, `final_grade`, `rationale` |
| `calibration_log.md` | Calibration results and every rubric clarification | n/a |
| `report.md` | Generated judged scope, agreement, coverage and flags (see the [labeling runbook](labeling.md)) | n/a |
| `qrels.csv` | Final resolved grades | `query_id`, `movie_id`, `relevance` |

Raw annotations are never overwritten: corrections are new rows with a note, and `resolutions.csv` records changes of decision.

### Step 1: Calibration

Before the main round, all five judges independently grade the same 12 pooled movies for each of two development queries (`q01`, `q03`), without discussing. The group then compares grades, discusses every disagreement and records any rubric clarification in `calibration_log.md`. Calibration grades are practice data and are **not** copied into `annotations.csv`; the movies are judged again in the normal round. Agreement is computed as Cohen's kappa on the binary (grade ≥ 2) decision for each pair of judges. If the average kappa is below **0.6**, revise the rubric wording and repeat calibration on new movies. Once the rubric is stable, changes to it are logged, and a rubric change that affects earlier grades triggers re-review of those grades.

### Step 2: Independent overlapping judgments

Each query is assigned to **two judges** who grade every movie in its pool independently, without seeing each other's grades, and without knowing which method retrieved a movie. Assignments are balanced so each judge covers about the same number of queries (24 × 2 ÷ 5 ≈ 10), and every judge pairs with several different partners. Judges record a short note for any grade they were unsure about.

### Step 3: Resolving disagreements

1. If both judges give the same grade, that grade is final; no `resolutions.csv` row is needed.
2. If the grades differ, a **third judge** (not one of the two) grades the pair independently, without seeing the other grades.
3. If the three grades fall on both sides of the relevance threshold (some ≤ 1 and some ≥ 2) or span two or more grades, the three judges discuss and agree on a final grade, recording the reason in `rationale`.
4. Otherwise the final grade is the **median of the three**.
5. If a discussion in step 3 does not reach agreement, the median of the three grades is used.
6. Each `resolutions.csv` row records `method` as `third_judge_median` (step 4), `discussion` (agreement in step 3) or `discussion_median` (step 5), together with the final grade.

### Step 4: Final qrels

`qrels.csv` contains one row per judged pair: the agreed grade for pairs with matching grades, and `final_grade` from `resolutions.csv` for the rest. Each `(query_id, movie_id)` pair appears once, `query_id` matches `queries.jsonl` and `movie_id` is the string ID in `processed/movies.jsonl`. Rows are sorted by `query_id`, then `movie_id` (string order). Unjudged pairs are absent.

Report with the results: Cohen's kappa on the binary decision and quadratic-weighted kappa on grades over the doubly judged pairs, exact agreement rate, the number of pairs sent to a third judge, and `N(q)` for each query. If the corpus is rebuilt, judged IDs that no longer exist are reported and excluded; they are not reassigned to other movies.
