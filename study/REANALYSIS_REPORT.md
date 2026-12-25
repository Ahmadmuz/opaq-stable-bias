# Stage 1 re-analysis report — variance decomposition and item-count analysis of OpAQ

**Date:** 25 December 2026  **Code:** `study/reanalysis.py`  **Plan:** `study/PREREGISTRATION_STAGE1.md`

This report runs the Stage 1 re-analysis. It uses only the public OpAQ
data (`out/opaq_clean.csv`). It tests no new people. It changes no file in
`data/`, `scripts/` or `out/`.

## What I ran

```
python3 study/reanalysis.py
```

- Input: `out/opaq_clean.csv` (69,034 rows).
- Sample: the 35 studies with 2 or more questions and at least one question
  pair with 10 or more shared people; 351 questions; 60,540 person-question
  cells after averaging repeated answers by the same person on the same
  question. This is the Day 1 rule.
- Scores: primary `score`; secondary `restr_score`, `adjustment`,
  `absadjustment`.
- Each question is standardised to mean 0 and SD 1 within its study before
  the variance partition (raw adjustment/absadjustment units are not
  comparable across questions).
- 95% intervals: cluster bootstrap over the 35 studies, 1,000 resamples,
  seed 20261225, percentile intervals.
- Outputs: `reanalysis_summary.txt` (full tables) and
  `reanalysis_results.csv`.

**Checks that passed:**
- The code reproduces the Day 1 mean inter-item r to 3 decimals for all
  four scores: `score` .064, `restr_score` .098, `adjustment` .133,
  `absadjustment` .078.
- The sequential sums of squares add to the total for every study and
  score (exact identity checked in code).
- All four scores use the same 35 studies, 351 questions and 60,540 cells.

**One change from the first exploratory run:** the first version ran the
variance partition on raw scores. For raw `adjustment` and
`absadjustment`, one study dominated the sums of squares (the raw units
differ by orders of magnitude between studies). I changed the partition
to within-question standardised scores before the final run, and wrote the
plan to match. This is recorded here and in the preregistration draft.

## Results

### Primary score (`score`)

| Quantity | Estimate | 95% study-cluster interval |
|---|---:|---:|
| Mean inter-item r (35 studies, 2,457 pairs) | .064 | [.014, .124] |
| Person share of item-standardised variance | 16.1% | [12.6%, 20.4%] |
| Residual share (person × question + error) | 83.9% | [79.6%, 87.4%] |
| Predicted reliability of 12 items, ρ_12 | .453 | [.150, .629] |
| Predicted reliability of 24 items, ρ_24 | .623 | [.261, .772] |
| Predicted reliability of 36 items, ρ_36 | .713 | [.346, .836] |
| Smallest k with ρ_k ≥ .70 | 34 | [17, 144] |
| Questions per study vs study mean r (Spearman) | +.015 | [−.328, +.391] |

Study mean r ranges from −.131 to .774 across the 35 studies; questions
per study range from 2 to 32.

For context, with the published meta-analytic r = .126 (Röseler et al.,
2024), ρ_24 = .776 and the smallest k for ρ_k ≥ .70 is 17. The OpAQ data
give a lower r and a much wider interval.

### All four scores

| Score | Mean r [95% CI] | Person share [95% CI] | Residual share | ρ_24 [95% CI] | Min k for .70 [95% CI] | Spearman items vs r [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `score` (primary) | .064 [.014, .124] | 16.1% [12.6, 20.4] | 83.9% | .623 [.261, .772] | 34 [17, 144] | +.015 [−.328, +.391] |
| `restr_score` | .098 [.055, .157] | 18.5% [14.8, 23.8] | 81.5% | .723 [.584, .817] | 22 [13, 40] | −.190 [−.514, +.146] |
| `adjustment` | .133 [.040, .232] | 19.8% [14.9, 26.0] | 80.2% | .786 [.503, .879] | 16 [8, 53] | −.053 [−.378, +.305] |
| `absadjustment` | .078 [.032, .138] | 19.5% [16.1, 23.9] | 80.5% | .669 [.441, .794] | 28 [15, 71] | +.070 [−.330, +.410] |

The item-count curves for all scores and all k are in
`reanalysis_summary.txt` and `reanalysis_results.csv`.

## Verdicts under the fixed rules

**Rule 1 — Is the 24-item classical route supported?**
With 24 items, ρ_24 ≥ .70 needs mean r ≥ .0886. The 95% interval for the
primary score's mean r is [.014, .124]. It includes .0886. (The point
estimate .064 is below .0886; the interval also includes values above it.)
**Verdict: not established.**

**Rule 2 — Does more items go with higher reliability in OpAQ?**
Spearman correlation between questions per study and study mean r is
+.015, 95% interval [−.328, +.391]. It includes 0. **Verdict: not
established.** There is no evidence in these 35 studies that studies with
more questions have higher inter-item correlations.

**Rule 3 — Item-count ceiling:**
The point estimate says 34 items are needed to reach ρ = .70 for `score`,
but the interval is 17 to 144. Under the "feasible = up to 36 items"
convention, the interval includes both feasible and infeasible values.
**Verdict: not established.**

**Rule 4 — Variance decomposition (descriptive):**
For `score`, 16.1% of item-standardised variance is between persons and
83.9% is residual (person × question plus error). This is descriptive. It
does not say a measure exists or cannot exist. For secondary scores the
person share is 18.5% to 19.8%, with similar residual shares.

## What this shows and what it does not show

What it shows:
- In these 35 OpAQ studies, most item-standardised score variance is
  within persons (question-specific), not stable between persons.
- If the mean inter-item correlation stays at .064, the point estimate
  needs about 34 items to reach predicted reliability .70. The
  study-clustered interval is wide (17 to 144 items), so the required item
  count is not established.
- In OpAQ, the number of questions per study does not track the study's
  mean inter-item correlation. Adding items alone does not look like a
  reliable fix in these data.

What it does not show:
- It does **not** test 2-week stability. OpAQ is not a two-wave data set.
  Test-retest reliability remains **not established**.
- It does **not** show that no stable bias exists, and it does not create
  a new measure.
- The ρ_k curve assumes independent item errors and a constant mean
  inter-item r when items are added. Real items may share method
  variance; the empirical check gives no support for the constant-error
  hope here.
- Standardising within question removes between-question and
  between-study mean differences. The analysis therefore says nothing
  about the validity problem (correlation of scores with mean estimates)
  raised by Röseler et al. (2024).
- The 35 studies are a selected subset (2+ questions, a pair with ≥10
  shared people). The outlier flag was not used (matching Day 1).

## Conclusion

Stage 1 narrows the picture but settles nothing. The OpAQ variance
structure is mostly within-person; the predicted item count to reach .70
is high and very uncertain; the empirical item-count check is null. The
next step that could settle the question is a preregistered two-wave
study with the sample-size plan in `sample_size_plan_summary.txt` and the
criteria in `PREREGISTRATION_STAGE1.md`. No claim is made that a reliable
or valid measure exists.

## Links

- Open question and prior evidence: `QUESTIONS.md`
- Fixed plan: `PREREGISTRATION_STAGE1.md`
- Full tables: `reanalysis_summary.txt`
- Machine-readable results: `reanalysis_results.csv`
- Sample-size plan: `sample_size_plan_summary.txt`, `sample_size_plan.csv`
- Meta-analysis: https://doi.org/10.15626/MP.2022.3236
- 2025 reliability study: https://doi.org/10.5964/ejop.9891
- 2025 insufficient-adjustment paper: https://doi.org/10.15626/MP.2024.4137
