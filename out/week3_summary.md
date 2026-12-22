# Week 3 — Test 3 (robustness): summary and the answer

Numbers come from `out/week3_table.csv`, `out/week3_by_type.csv`,
`out/fig_week3.png` and the four `out/reliability_summary*.txt` files.
The three-predictions plan is updated in `out/week2_partb.md`.

## My Test 3 prediction (written before these runs)

- AUC stays near .55 and below .60 in every group. What would change my
  mind: any group with AUC at or above .60.
- r stays below .30 for all 4 scores and each study type. What would change
  my mind: any group with r at or above .30.

## Week 3 — the 200-word summary

**Week 3: Test 3, does the answer stay the same?**

This week I ran Test 3: does the answer stay the same in other ways? I used
the 4 published ways to score an answer and the 3 study types that have
rows: online, lab and class. Before the runs, I wrote down my prediction.

The model AUC by score is .537, .537, .537 and .571. All 4 are below .60.
By study type it is .535 (online), .577 (lab) and .671 (class). Class is
small: 596 rows, 6 questions and 2 studies. One earlier answer alone already
gives .621 there. Outside class, only one cell in the 4 × 3 grid reaches
.60: lab with absadjustment, .612 [.548, .676]. Its range starts below .60.

The reliability r, averaged over studies, is .064 (score), .098
(restr_score), .133 (adjustment) and .078 (absadjustment). All 4 are below
.30, the line for "reliable". By study type (score column) r is .067
(online), .025 (lab) and .134 (class). All 12 score and study type values
stay below .30. The highest is .159 (adjustment, online). So my prediction
holds: the answer stays the same in other ways. It is a small edge, not a
strong stable bias. The class group stays tentative.

---

## Test 3 — what happened

**Table A — 4 scores, all data**

| Score | Model AUC [95% CI] | One item | Reliability r |
|---|---|---:|---:|
| score | .537 [.512, .556] | .519 | .064 |
| restr_score | .537 [.521, .552] | .524 | .098 |
| adjustment | .537 [.512, .556] | .519 | .133 |
| absadjustment | .571 [.534, .608] | .544 | .078 |

**Table B — study type, `score` column**

| Study type | Rows | Questions | Studies | Model AUC [95% CI] | One item | Reliability r |
|---|---:|---:|---:|---|---:|---:|
| Online | 45,526 | 287 | 28 | .535 [.510, .561] | .516 | .067 |
| Lab | 14,221 | 58 | 5 | .577 [.527, .624] | .533 | .025 |
| Class | 596 | 6 | 2 | .671 [.625, .729]* | .621 | .134 |
| Field, Mixed | no rows | — | — | — | — | — |

\* Class is tentative: 2 studies, 6 questions, 596 rows; one earlier answer
alone gives .621.

A note on the rows: r uses all 69,034 rows (outliers kept; a question pair
needs 10 shared people). AUC uses the 60,343 kept rows (181 outliers
dropped; people with 2 or more scored questions). Field and mixed have no
rows in the data.

**What the tables say:**

- All 4 scores on all data are below AUC .60, and all 4 average r values are
  below .30. `adjustment` has r = .133, just above the published average
  .126, but far below .30.
- By study type (score column), all r values are below .30: online .067,
  lab .025, class .134. All 12 score × study type r values stay below .30
  (the highest is online with `adjustment`: .159; see `out/week3_by_type.csv`).
- In the full 4 × 3 AUC grid, outside class the only cell at or above .60 is
  lab with `absadjustment`: .612 [.548, .676]. Its range starts below .60.
  All 4 class cells are at or above .60, but class is tentative.
- **Verdict:** my prediction holds. The answer stays the same for the 4
  scores and the 3 study types: a small edge (AUC near .55, r below .30),
  not a strong stable bias.

## Can the published OpAQ designs detect a stable bias at all?

In the simulation, yes: when the bias is strong and the noise is small, the
scores find it (r = .77 with 1 question, .88 with 24). In the real OpAQ data,
no clear stable bias: the reliability r runs from .064 to .133 (all below
.30), the model AUC is .537, and it is not clearly better than one single
earlier answer. Only small groups go higher (class .671 from 596 rows; one
lab cell .612), so the designs show a weak signal, not a strong stable bias.

## Where the numbers come from

- Model AUC: `out/partb_results.csv` (Week 2, Part B, 5 folds by question).
- Reliability r: `out/reliability_summary*.txt` and
  `out/reliability_by_study*.csv` (Week 1 check, run for all 4 scores).
- Combined tables: `out/week3_table.csv` (4 scores + study types) and
  `out/week3_by_type.csv` (r by score × study type).
- Figure: `out/fig_week3.png` (rebuild with
  `python3 scripts/week3_robustness.py`).
