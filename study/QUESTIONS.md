# Open questions — anchoring susceptibility reliability

**Status (25 December 2026):** No reliable and stable measure of individual
differences in anchoring susceptibility is established. The question is
open, but parts of it are already closed by published evidence.

## 1. The exact open question

**Main question (Stage 2, new data):**
Can a two-wave, balanced-anchor, multi-item instrument measure individual
differences in susceptibility to anchoring with

1. **internal consistency** at each wave: standardised omega ≥ .70, and
2. **2-week test-retest reliability**: ICC ≥ .70 for the k-item average,

while still showing an anchoring effect (high anchors pull estimates more
than low anchors) and not being driven by a general response style (the
score is not strongly correlated with the person's mean estimate)?

**Stage 1 question (existing OpAQ data, no new people):**
What does the variance structure of the 35 usable OpAQ studies say about
how much stable between-person variance exists, and how many items a
classical OpAQ score would need before its predicted reliability reaches
.70?

**Why this is not settled:**
- The 2024 meta-analysis shows that mean inter-item correlations in
  classical anchoring tasks are low and that acceptable reliability, when
  found, was often confounded with mean estimates (validity problem).
- The 2025 reliability study found very low or near-zero reliability for
  all four common scores in a new sample.
- The 2025 insufficient-adjustment paper reports low internal consistency
  for its new response formats.
- No study that I found reports 2-week test-retest reliability of anchoring
  susceptibility scores. (I searched the web on 25 December 2026; this was
  not a systematic review, so this remains **not established**.)
- A two-wave design that meets both omega and ICC thresholds, with validity
  checks, has not been reported.

## 2. What evidence already closes part of it

| Source (full text checked 25 Dec 2026) | What it already shows | What it does not show |
|---|---|---|
| Röseler et al. (2024), *Meta-Psychology* 8, https://doi.org/10.15626/MP.2022.3236 | 41 studies, N = 9,825, 146 inter-item correlations. Mean r = .126 (REML .137, 95% CI [.078, .197]); 33 of 146 above .30. Acceptable reliability was often confounded with mean estimates. Recommends reporting reliability, many heterogeneous items, varying anchors within people, and using absolute adjustment or 0–1 scores. | Test-retest reliability; a new measure; a two-wave design. It analyses existing multi-item studies. |
| Weber & Röseler (2025), *Europe's Journal of Psychology* 21(1), https://doi.org/10.5964/ejop.9891 | N = 78; four common anchoring scores; reliabilities were very low or negative. The most reliable score (restricted 0–1) was still very low. | A reliable measure; test-retest over weeks. |
| Röseler et al. (2025), *Meta-Psychology* 9, "Falsifying the Insufficient Adjustment Model", https://doi.org/10.15626/MP.2024.4137 | Four preregistered studies, N = 898. No effect of time pressure on anchoring. Anchoring disappeared with a visual response scale and in a 2AFC paradigm. **It does report internal consistency for its new tasks:** Study 1 α = .485 (3 items, N = 180); Study 2 α = .53 and .56 for two 12-item tasks (N = 290); Study 3 α = .49 (N = 60). All are below .70. It reports no test-retest and no reliable new measure. | A reliable new measure; test-retest; anything beyond internal consistency. |
| This project's Day 1 check (out/final_report.md, out/reliability_summary.txt) | In OpAQ, the mean inter-item r for `score` is .064 across 35 studies; only 2 of 35 studies reach .30 on `score`. | A variance decomposition; study-clustered intervals; an item-count curve; any test-retest check. |
| Stage 1 re-analysis (`study/reanalysis_summary.txt`, this folder) | Standardised person variance is 16.1% of item-standardised variance for `score` (95% study-cluster interval 12.6%–20.4%); residual is 83.9%. Mean r = .064 [.014, .124]. With r fixed at .064, predicted reliability ρ_k reaches .70 only at k = 34 items (interval 17 to 144). Questions per study did not track study r (Spearman .015, 95% CI [−.328, .391]). | Test-retest over weeks; a new measure; proof that no stable bias exists. |

**What the 2025 paper adds to the "open" side:** it is sometimes cited as
offering "potentially more reliable ways to measure" susceptibility
(the introduction says this). That is a hope, not a result. The reliability
numbers it reports for its new tasks are low (α = .49 to .56), and it does
not report test-retest reliability. So internal consistency of new response
formats is partly tested and **not** acceptable; test-retest is not
established.

## 3. What would settle it

### Stage 1 (this re-analysis; rules fixed in `PREREGISTRATION_STAGE1.md`)

- **Item-count rescue for `score`:** with 24 items, ρ_24 ≥ .70 needs mean
  r ≥ .0886. If the study-cluster 95% CI for mean r lies wholly above
  .0886, the 24-item classical route is supported; if it lies wholly below
  .0886, the 24-item route is contradicted; otherwise **not established**.
  Observed: r = .064, CI [.014, .124] → includes .0886 → **not established**.
- **Empirical item-count check:** does the number of questions per study
  go with higher study mean r? Rule: supported if the 95% CI for Spearman
  ρ lies wholly above 0; contradicted if wholly below 0; otherwise **not
  established**. Observed: .015 [−.328, .391] → **not established**.
- **Variance decomposition:** descriptive only. A person share that is
  small relative to residual variance limits what more items can buy, but
  no single share is a success threshold.

### Stage 2 (new two-wave data; not started)

- **Success:** the 95% CI lower bound for omega is ≥ .70 at both waves AND
  the 95% CI lower bound for the 2-week ICC is ≥ .70, with the anchoring
  effect present (high-anchor mean > low-anchor mean, 95% CI excludes 0).
  A score is not accepted as valid if |correlation with the mean estimate|
  is ≥ .30 (this must also be reported).
- **Failure:** the 95% CI upper bound for omega or for ICC is < .70.
- **Otherwise:** **not established**.

The simulation-based sample-size plan (`sample_size_plan.py`,
`sample_size_plan_summary.txt`) gives the N and k grid and the precision
at each point.

## 4. What Stage 1 does not do

- It uses no new people and no money. It does not collect data.
- It does not test anyone twice, so it cannot estimate test-retest
  reliability. That remains **not established**.
- It cannot prove that no stable bias exists. A low person variance in
  these 35 studies does not exclude a better paradigm.
- It does not create an OSF account or post anything.

## References with links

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
- Röseler, L., Weber, L., Stich, E., Helgerth, K., Günther, M., Wagner, F.-S.,
  & Schütz, A. (2022). The Open Anchoring Quest dataset: Anchored estimates
  from 96 studies on anchoring effects. *Journal of Open Psychology Data,
  10*(1), 16. https://doi.org/10.5334/jopd.67 ; data: https://osf.io/ygnvb/
