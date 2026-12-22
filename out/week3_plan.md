# Week 3 plan — Test 3: does the answer stay the same?

**Status:** done on 22 December 2026. Results: `out/week3_summary.md`,
`out/week3_table.csv`, `out/week3_by_type.csv`, `out/fig_week3.png`.

**The aim:** finish Test 3 (robustness) with the Week 2 results, then answer
the main question: *Can the published OpAQ designs detect a stable bias at all?*

## Where we are after Week 2

- **Test 1, Part A (simulation):** the scores found the bias I set. My
  prediction (near zero) was wrong. All 4 scores gave the same numbers.
- **Test 2, Part B (model):** AUC = .537 [.512, .556]. Hope: about .55. One
  earlier answer alone: .519. Gap: +.018 [−.006, +.038]. So the model is
  **not clearly better** than one question. The biggest-group guess gets
  66.7% right, but AUC = .500.
- **Test 3 (robustness):** done in Week 3 (see `out/week3_summary.md`).
  Week 2 printed the model AUC for all 4 scores and all 3 study types
  (Tables A and B). The reliability check (Week 1, r) is now done for all
  4 scores: .064, .098, .133 and .078. By study type: .067 online,
  .025 lab, .134 class (score column).

## What Test 3 asks

Does the answer stay the same when I change the score (4 published ways) or
the study type (online, lab, class)?

My prediction (from the plan): **yes**.

- AUC stays near .55 and below .60 in every group. What would change my
  mind: any group with AUC at or above .60.
- r stays below .30 for all 4 scores and each study type. What would change
  my mind: any group with r at or above .30.

## Step 0 — Check both folder copies match (10 min)

Both folders now hold the same Week 1 results. The Desktop copy had old
files before (rule: 100 shared people, 20 studies, r = .065). The current
rule needs 10 shared people.

Check: in `out/reliability_summary.txt`, "Studies with at least one valid
pair" is 35 and "Average of the study averages, r" is 0.064. If a copy
shows 20 studies or 0.065, run `python3 scripts/reliability_check.py` once
in the project root. Ignore the old `.svg` figure files.

## The tables (mark with * every model AUC at or above .60)

**Table A — 4 scores, all data**

| Score | Model AUC (Week 2) | Reliability r |
|---|---:|---:|
| score | .537 | .064 (Week 1) |
| restr_score | .537 | .098 (Week 1) |
| adjustment | .537 | .133 (Week 3) |
| absadjustment | .571 | .078 (Week 3) |

**Table B — study type, `score` column**

| Study type | Rows | Questions | Model AUC (Week 2) | Reliability r (Step 4) |
|---|---:|---:|---:|---:|
| Online | 45,526 | 287 | .535 | .067 |
| Lab | 14,221 | 58 | .577 | .025 |
| Class | 596 | 6 | .671* | .134 |
| Field, Mixed | no rows | — | — | — |

Note: the two number columns use different rows. r uses all 69,034 rows
(outliers kept; a question pair needs 10 shared people). AUC uses the 60,343
kept rows (181 outliers dropped; people with 2 or more scored questions).

## The steps

### Step 1 — Write the Test 3 prediction first (10 min)

At the top of `out/week3_summary.md`, write the two prediction lines above
(AUC and r) before any new run.

### Step 2 — Check the Week 2 grid and mark the high cells (20 min)

Check the numbers in Tables A and B against `out/partb_results.csv` (columns:
subset, score, auc, ci_low, ci_high) and `out/fig_partb.png`. Mark every
model AUC at or above .60 (class is already marked with *). Write 3 sentences
under the tables:

- All 4 scores on all data are below .60.
- By study type, only class is at or above .60. Class is tiny (2 studies,
  6 questions). One earlier answer alone already gives .621 there.
- In the full 4 × 3 grid, the only cell outside class at or above .60 is lab
  with absadjustment: .612 [.548, .676]. Its range starts below .60.

### Step 3 — Run the reliability check for the other 2 scores (15 min)

Open a terminal in the project root (the folder with `data/`, `scripts/`,
`out/`) and run:

```
python3 scripts/reliability_check.py adjustment
python3 scripts/reliability_check.py absadjustment
```

- `score` (r = .064) and `restr_score` (r = .098) are already done. Do not
  run them again.
- Each run takes about 2 seconds and writes 4 files with the score name:
  `out/reliability_summary_<name>.txt`, `out/reliability_by_study_<name>.csv`,
  `out/reliability_pairs_<name>.csv`, `out/fig_reliability_<name>.png`.
  The other scores' files are not touched.
- The script needs only the Python standard library.
- In each summary, read "Average of the study averages, r". Write it into
  Table A. Compare it with .30 (line for "reliable") and .126 (published).

### Step 4 — Split r by study type (25 min)

The per-study reliability files have no study type column. Add it from
`out/opaq_clean.csv`:

- Match `reference_short` in `out/reliability_by_study*.csv` with
  `reference_short` in `out/opaq_clean.csv`.
- Read `experiment_type`: 1 = online, 2 = lab, 3 = class (4 = field and
  5 = mixed have no rows).
- In each study type, take the mean of the study r's (one number per study,
  as in Week 1). Do this for all 4 scores, and write the `score` column
  result into Table B.
- The 35 checked studies are 28 online, 5 lab and 2 class. The 5 skipped
  studies (no shared people) are all online.

Done: `scripts/week3_robustness.py` writes `out/week3_by_type.csv` and
`out/week3_table.csv`.

### Step 5 — Make one Week 3 table and one figure (25 min)

- `out/week3_table.csv`: one row per score and per study type. Columns:
  group, kind (score / study type), model AUC, reliability r, notes.
- `out/fig_week3.png`: bars of model AUC for the 4 scores and the 3 study
  types, with lines at .50 (coin toss), .55 (my hope) and .60 (strong).
  Mark the class bar as small.
- Write "tentative" next to the class numbers.

### Step 6 — Write about 200 words and update Test 3 (30 min)

- `out/week3_summary.md`: the Week 3 summary in about 200 words, short
  sentences (same style as Week 2: about 16 sentences, no sentence over
  25 words).
- The three-predictions plan stays in `out/week2_partb.md` (one copy only).
  Update Test 3 there: prediction; what happened (use the tables); what
  would change my mind (AUC ≥ .60 or r ≥ .30; class is above .60 for AUC,
  but too small to count as clear).

### Step 7 — Answer the main question in 3 sentences (15 min)

Put this at the end of `out/week3_summary.md`, then say it aloud without
notes:

> **Can the published OpAQ designs detect a stable bias at all?**
> In the simulation, yes: when the bias is strong and the noise is small,
> the scores find it (r = .77 with 1 question, .88 with 24). In the real
> OpAQ data, no clear stable bias: r = .064, the model AUC is .537, and it
> is not clearly better than one single earlier answer. Only small groups
> go higher (class .671 from 596 rows; one lab cell .612), so the designs
> show a weak signal, not a strong stable bias.

## Done when

- [x] Both folder copies show r = .064 for `score` (Step 0).
- [x] Tables A and B are complete, checked against the CSV, and every model
      AUC at or above .60 is marked.
- [x] r is filled for `adjustment` and `absadjustment`, and split by study
      type for all 4 scores.
- [x] `out/week3_table.csv` and `out/fig_week3.png` exist.
- [x] `out/week3_summary.md` has the 200 words and the 3-sentence answer;
      Test 3 is updated in `out/week2_partb.md`; `README.md` lists new files.

## Avoid these mistakes

- Run the commands from the project root, not from inside `scripts/`.
- Average r over studies (one number per study), as in Week 1.
- Class has 596 answers, 6 questions and 2 studies. Treat it as tentative.
  Do not say "the class group proves a bias".
- Do not start a new model and do not collect new data. Week 3 only
  finishes Test 3.
- Time: about 2.5 hours (2–3 lessons).

**After Week 3:** the final report. Open with the 3-sentence answer and use
one figure per test.
