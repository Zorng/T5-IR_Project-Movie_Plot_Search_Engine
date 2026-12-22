# Frozen retrieval configuration

Fixed on 2026-12-21 from the development queries (q01–q10) only, before any final-query (q11–q24) run, as the [protocol](protocol.md) requires. Changing anything below after the final pools are built means the pools no longer match the runs.

## Corpus and index

- Corpus: `data/processed/movies.jsonl`, SHA-256 `539af9deb95e0b1320a6d854302b516e6052fb20b15f629447b0567debd96657`
- Index build: `artifacts/corpus-539af9deb95e-pre2-fmt1`
- Preprocessing version 2: casefold, strip accents, keep numbers, no stop-word removal, no stemming; document text includes character names (#13)

## Methods

| Method | Settings |
| --- | --- |
| TF-IDF | tf = 1 + ln(tf), idf = ln(N / df), cosine similarity; no parameters |
| BM25 | **k1 = 1.2, b = 0.5** (tuned; the code default `DEFAULT_B = 0.75` is unchanged, so runs pass `--b 0.5`) |
| Dense | `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243`, title + overview, 384 dimensions, cosine; no parameters |
| Boolean | Expressions in [`boolean_queries.jsonl`](boolean_queries.jsonl), final queries only, written from the information needs before any final run |

Ties: descending score, then ascending `movie_id` as a string. Runs keep the top 100 per query; pools use the top 15.

## BM25 tuning (development queries only)

Command: `python scripts/tune_bm25.py`. Grid k1 ∈ {0.6, 0.9, 1.2, 1.5, 1.8, 2.1} × b ∈ {0.3, 0.5, 0.6, 0.75, 0.9, 1.0}, scored with `qrels.csv` (development split).

Mean nDCG@5 over q01–q10:

| k1 \ b | 0.3 | 0.5 | 0.6 | 0.75 | 0.9 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.6 | 0.648 | 0.653 | 0.648 | 0.630 | 0.625 | 0.621 |
| 0.9 | 0.670 | 0.689 | 0.662 | 0.645 | 0.617 | 0.610 |
| 1.2 | 0.660 | **0.687** | 0.681 | 0.641 | 0.615 | 0.606 |
| 1.5 | 0.667 | 0.690 | 0.674 | 0.634 | 0.624 | 0.612 |
| 1.8 | 0.696 | 0.710 | 0.692 | 0.664 | 0.633 | 0.607 |
| 2.1 | 0.701 | 0.699 | 0.690 | 0.657 | 0.617 | 0.603 |

Decision: **k1 = 1.2, b = 0.5.**

- b = 0.5 beats b = 0.75 at every k1, so the effect is consistent across the grid, not a single lucky cell.
- Against the starting values (1.2, 0.75), nDCG@5 rises from 0.641 to 0.687 (paired bootstrap 95% CI of the difference [0.012, 0.086]; 6 wins, 3 ties, 1 loss). nDCG@10 is unchanged (0.708 → 0.711, CI [−0.019, 0.026]). judged@10 is 0.99.
- The highest cell, (1.8, 0.5) at 0.710, was not chosen: it is the maximum of 36 settings on 10 queries, so part of its lead is likely chance, and its nDCG@10 is lower than the starting values (0.690 vs 0.708). Changing only b is the smaller, more defensible change.
- These are development numbers used for the choice. Because the setting was picked on these queries, they overstate the true gain; the final queries give the unbiased comparison.

For reference, TF-IDF on the same queries: nDCG@5 0.558, nDCG@10 0.571.

## Final-run commands

Run once, from the project root, after this file is agreed:

```bash
python scripts/make_runs.py --split final --frozen --b 0.5 --boolean-queries data/judgments/boolean_queries.jsonl --dense
python scripts/judgments.py pool --split final --run tfidf=artifacts/runs/tfidf.csv --run bm25=artifacts/runs/bm25.csv --run dense=artifacts/runs/dense.csv --boolean artifacts/runs/boolean.csv
```

Dense needs the dense extras and the MiniLM build first (`pip install -e ".[dense]"`, then `python scripts/build_dense_index.py`).

## Final runs and pools (done 2026-12-21)

The commands above were run once. `artifacts/runs/runs_meta.json` records `"frozen": true` for the final split with k1 = 1.2, b = 0.5 and the dense build `dense-539af9deb95e-minilm-1110a243-text1-fmt1`.

- Run files (SHA-256 prefixes, as recorded in `pools_meta.json`): tfidf `5e87b4fc6b`, bm25 `4d21ddc78d`, dense `ecc2cae4d4`, boolean `20e688e0b5`.
- Final pools: 697 pairs for q11–q24 (42–60 per query). Every method's top 15 is pooled. Boolean sets larger than 20 were sampled to 20 (all queries except q21, whose set has 10 movies). 5 random controls per query, seed 0.
- Development pools were not changed.

## Supplementary development judging

Dense was not in the development pools, and BM25 changed from b = 0.75 to 0.5 after pooling. Before their development scores are reported, their unjudged top-15 movies need grades (protocol, section 3):

- `supplement_development.csv`: 116 pairs, 108 from dense (development judged@10 only 0.30) and 8 from BM25 (judged@10 0.99). TF-IDF is fully judged.
- Status: judged and resolved on 2026-12-21. Development `judged@10` is now 1.000 for TF-IDF, BM25 and dense (see `report.md`), so dense development scores may be reported.
- Regraded on 2026-12-22 (#42): the first collection held identical grades from both judges, so the 116 pairs were graded again independently. This changed 72 development qrels rows and no final row.
- Recheck on the corrected development grades (`notebook/04_evaluation.ipynb`, section 5): b = 0.5 still beats b = 0.75 at every k1 (at k1 = 1.2: 0.678 against 0.634). The frozen setting was not revisited; this only confirms the original reason still holds.
