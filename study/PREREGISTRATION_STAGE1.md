# Stage 1 preregistration draft — OpAQ variance decomposition and item-count re-analysis

**Author:** muzamel Tokhi (Year 11)  **Date:** 25 December 2026

**Status:** Draft for OSF. **Not posted.** No OSF account was created.
This is a pre-analysis plan for a secondary analysis of existing public
data. The OpAQ data are already public and I had seen the simple Day 1
reliability numbers (mean r = .064 for `score`) before writing this.
Everything below is fixed now, before the final run shown in
`reanalysis_summary.txt`. Exploratory facts are marked as such. Changes
after this point go in a deviation log.

**Stage boundary:** This is Stage 1 only. It uses no new people, no money
and no consent. Stage 2 (a two-wave study) is not registered here and is
not started. The sample-size plan for Stage 2 is a separate planning file
(`sample_size_plan.py`, `sample_size_plan_summary.txt`) and is not a
Stage 1 analysis.

## 1. Background and what is already known

- The OpAQ data set (Röseler et al., 2022, https://doi.org/10.5334/jopd.67;
  data https://osf.io/ygnvb/, CC BY 4.0) collects anchored estimates from
  96 studies, 41 of which have two or more items.
- The 2024 meta-analysis (Röseler et al., 2024,
  https://doi.org/10.15626/MP.2022.3236) found a mean inter-item
  correlation of r = .126 across 146 score-by-study correlations
  (41 studies, N = 9,825; REML .137, 95% CI [.078, .197]). Only 33 of 146
  were above .30. Where reliability was acceptable, scores were often
  strongly related to mean estimates, which questions validity. It
  recommends reporting reliability, using many heterogeneous items, varying
  anchors within participants, and using absolute adjustment or 0–1 scores.
- Weber and Röseler (2025, https://doi.org/10.5964/ejop.9891) tested four
  common scores in a new sample (N = 78). Reliabilities were very low or
  negative.
- Röseler et al. (2025, https://doi.org/10.15626/MP.2024.4137) reports
  low internal consistency for its new response formats (Study 1 α = .485,
  3 items, N = 180; Study 2 α = .53 and .56, 12 items, N = 290; Study 3
  α = .49, N = 60). It reports no test-retest reliability and no reliable
  new measure.
- This project's Day 1 analysis found mean r = .064 for `score` across 35
  usable studies. That number is descriptive; it has no study-clustered
  interval and no variance decomposition.

**Gap this Stage 1 analysis addresses:** how much of the variance in OpAQ
scores is between persons versus within persons (question-specific), and
how many items a classical OpAQ score would need before its predicted
reliability reaches .70 if the observed mean inter-item correlation stays
at its current value. This is a secondary analysis and cannot establish a
new measure or test-retest reliability.

## 2. Research questions

1. **(Variance decomposition)** For each of the four OpAQ scores, what
   share of item-standardised score variance is between persons, and what
   share is residual (person × question plus error)?
2. **(Item-count curve)** Given the mean inter-item correlation r, what is
   the predicted reliability ρ_k of the average of k equally standardised
   items, for k = 1 to 48? What is the smallest k with ρ_k ≥ .70?
3. **(Empirical item-count check)** Across the 35 usable studies, is the
   number of questions per study associated with its mean inter-item
   correlation?
4. **(Uncertainty)** What are the 95% intervals for questions 1–3 when
   studies, not item pairs, are resampled?

## 3. Data and sample (fixed)

- **Input file:** `out/opaq_clean.csv` (69,034 rows; 39 columns). No file
  in `data/`, `scripts/` or `out/` is changed. New code is only in
  `study/`.
- **Scores:** primary = `score` (0–1 score = (estimate − anchor) /
  (true − anchor)). Secondary = `restr_score`, `adjustment`,
  `absadjustment`.
- **Unit of analysis:** one person-question cell. When the same person
  answered the same question more than once (for example, the same item
  with anchors 20 and 80), average those values first. This matches
  `scripts/reliability_check.py`.
- **Studies kept:** studies with two or more scored questions and at least
  one question pair with 10 or more shared people. This is the Day 1 rule.
  From the exploratory run this gives 35 studies, 351 questions and
  60,540 person-question cells for every score.
- **Question pairs:** Pearson r for every pair of questions in a study with
  at least 10 people who answered both; a pair with zero variance is
  skipped. A study's r = the mean of its pair r values. The overall r = the
  unweighted mean of the study r values (each study counts once). This
  matches Day 1. Exploratory check: the code reproduces Day 1's rounded
  numbers (.064, .098, .133, .078).
- **Outliers:** the `outlier` flag is **not** used in Stage 1. This matches
  Day 1. (The model rounds dropped 181 flagged rows; Stage 1 does not.)
- **Standardisation:** each question is standardised to mean 0 and SD 1
  within its study before the variance partition. Raw `adjustment` and
  `absadjustment` are in different units across questions and studies
  (for example, dollars versus kilometres), so they cannot be pooled in
  raw units. Standardising makes the four scores comparable. (Exploratory
  fact: in raw `score` units, one study also dominates `adjustment`
  variance; standardisation removes that scale artefact.)

## 4. Analysis plan (fixed)

### 4.1 Variance decomposition

For a score, pool all person-question cells of the 35 kept studies. After
within-question standardisation, carry out an exact sequential sums of
squares partition:

- total sum of squares around the grand mean;
- study component: between-study sum of squares;
- question component: between-question within-study sum of squares
  (0 by construction after within-question standardisation; reported as a
  check);
- person component: for each person, the mean of their item-standardised
  values; sum of squared person means over persons;
- residual: each cell minus its person mean, squared and summed.

Report each component as a percentage of the total sum of squares, with
95% study-cluster intervals. The person share describes how much of the
item-standardised variance sits between persons; it is **not** the
reliability of the k-item average. The item-count curve below translates
the person signal into reliability.

### 4.2 Mean inter-item correlation and item-count curve

- Report the overall mean inter-item r and its 95% study-cluster interval
  for all four scores.
- Define predicted reliability of the average of k equally standardised
  items as
  **ρ_k = k·r / (1 + (k−1)·r)**.
  Report ρ_k for k = 1, 2, 4, 6, 8, 12, 16, 24, 36, 48, using the overall
  mean r. Report the smallest k with ρ_k ≥ .70. Compute the interval for
  ρ_k and for the smallest k from the cluster bootstrap.
- Assumption: item errors are independent given the person and the mean
  inter-item r stays the same when items are added. This assumption is
  optimistic. The empirical check in 4.3 tests whether more items go with
  higher r in OpAQ.
- For context only, report ρ_24 = .776 and smallest k = 17 using the
  published meta-analytic r = .126.

### 4.3 Empirical item-count check

Across the 35 kept studies, compute Spearman's rank correlation between
the number of questions in a study and the study's mean inter-item r.
Report the point estimate and its 95% study-cluster interval (bootstrap
resamples studies and all their values).

### 4.4 Study-clustered intervals

All 95% intervals use a cluster bootstrap over the 35 studies:
1,000 resamples with replacement, seed 20261225. Each resample draws 35
studies with replacement and keeps all rows of each drawn study (a study
drawn twice counts twice). Intervals are percentile intervals (2.5th and
97.5th percentiles). Rationale: questions are nested in studies, so
question pairs within a study are not independent, and the aim is to
generalise to new studies. The point estimates come from the original
sample. The same seed and 1,000 resamples are used for every score.
No person-level bootstrap is used as a primary interval.

## 5. Fixed success and failure rules

These rules are fixed before the final Stage 1 run. All four scores are
reported; `score` is primary. Secondary scores are supporting evidence and
do not override the primary verdict.

**Rule 1 — Is the 24-item classical route supported?**
Compute the r needed for 24 items to reach ρ_24 = .70
(r* = .0886, from 24r/(1+23r) = .70). Use the study-cluster 95% interval
for the primary score's mean r:

- **Supported:** lower bound ≥ .0886.
- **Contradicted (for a 24-item classical OpAQ score):** upper bound
  < .0886.
- **Not established:** interval includes .0886.

**Rule 2 — Does more items go with higher reliability in OpAQ?**
Use the Spearman correlation between questions per study and study mean r
(primary score):

- **Supported:** lower bound of the 95% interval > 0.
- **Contradicted:** upper bound < 0.
- **Not established:** interval includes 0.

**Rule 3 — Item-count ceiling (descriptive, threshold used for decision):**
Report the smallest k with ρ_k ≥ .70 and its interval. If the interval
includes values above a feasible item count (for practical school data,
set "feasible" at 36 items per wave) and below it, call the required item
count **not established**. This rule is descriptive; it does not replace
Rules 1–2.

**Rule 4 — Variance decomposition (descriptive):**
Report person and residual shares with intervals. No binary pass/fail:
a share alone cannot show that a new measure exists. It can only show how
much room there is for a person-level signal in these items.

**Rule 5 — The overall question (applies to Stage 2 only, not tested here):**
A measure is called reliable only if the 95% CI lower bound for omega is
≥ .70 at both waves AND the 95% CI lower bound for the 2-week ICC is
≥ .70. Failure is the 95% CI upper bound < .70 for omega or ICC.
Otherwise **not established**. Even then, the score is not accepted as
valid unless the anchoring effect is present (high-anchor mean estimate >
low-anchor mean estimate, 95% CI excludes 0) and the absolute correlation
between the score and the person's mean estimate is < .30. No claim that
a reliable or valid measure exists is made from Stage 1.

## 6. Multiple comparisons and reporting

- No significance tests and no p-value thresholds are used. Intervals are
  descriptive 95% intervals.
- The primary score is `score`; the other three scores are secondary and
  will all be reported, not selected.
- All study exclusions, all scores, all k values in the grid and both
  item-count checks are reported.
- If the code is changed after the final run, the change and reason go in
  a deviation log in `study/REANALYSIS_REPORT.md`.
- Negative or null results are reported as such. "Not established" is used
  where intervals include the threshold or where evidence is thin.

## 7. Planned outputs (all in `study/`)

- `reanalysis.py` — code (no third-party packages).
- `reanalysis_summary.txt` — full tables and intervals.
- `reanalysis_results.csv` — machine-readable results.
- `REANALYSIS_REPORT.md` — short report and verdicts.
- `sample_size_plan.py`, `sample_size_plan_summary.txt`,
  `sample_size_plan.csv` — Stage 2 planning simulation (not Stage 1
  evidence).
- `QUESTIONS.md` — the open question and prior evidence with links.

## 8. Ethics and data

- Existing public data only (CC BY 4.0). No human participants are tested
  in Stage 1. No consent, no money, no school survey.
- No OSF account is created and nothing is posted. This file is a draft.

## 9. References

- Röseler, L., Weber, L., Stich, E., Helgerth, K., Günther, M.,
  Wagner, F.-S., & Schütz, A. (2022). The Open Anchoring Quest dataset:
  Anchored estimates from 96 studies on anchoring effects. *Journal of
  Open Psychology Data, 10*(1), 16. https://doi.org/10.5334/jopd.67
- Röseler, L., Weber, L., Helgerth, K. A. C., Stich, E., Günther, M.,
  Tegethoff, P., Wagner, F. S., & Schütz, A. (2024). Measurements of
  susceptibility to anchoring are unreliable: Meta-analytic evidence from
  more than 50,000 anchored estimates. *Meta-Psychology, 8*, MP.2022.3236.
  https://doi.org/10.15626/MP.2022.3236
- Weber, L., & Röseler, L. (2025). Testing the reliability of anchoring
  susceptibility scores. *Europe's Journal of Psychology, 21*(1), e9891.
  https://doi.org/10.5964/ejop.9891
- Röseler, L., Incerti, L., Rebholz, T. R., Seida, C., & Papenmeier, F.
  (2025). Falsifying the insufficient adjustment model: No evidence for
  unidirectional adjustment from anchors. *Meta-Psychology, 9*,
  MP.2024.4137. https://doi.org/10.15626/MP.2024.4137
