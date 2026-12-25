# How many items are needed for a reliable anchoring susceptibility score? A study-clustered re-analysis of 35 Open Anchoring Quest studies

**Author**

Ahmad Muzamel Tokhi
Independent researcher (secondary school student), Perth, Western Australia

**Correspondence:** Ahmad Muzamel Tokhi, Perth, Western Australia. Email: muzamela549@gmail.com

**Abstract**

**Objective.** Susceptibility to anchoring is often treated as an individual difference, but classical anchoring scores show low reliability. We asked how much variance in Open Anchoring Quest (OpAQ) scores is stable between persons, how many items a score would need for predicted reliability of .70, and whether studies with more questions have higher inter-item correlations.

**Method.** We re-analysed the public OpAQ data (no new participants): 35 studies, 351 questions, 60,540 person-question cells, 2,457 question pairs. We decomposed item-standardised variance into between-person and residual parts, computed the mean inter-item correlation r and predicted reliability of k items (ρ_k = k·r / [1 + (k−1)·r]), and tested whether questions per study tracked study mean r. All 95% intervals came from a cluster bootstrap over the 35 studies (1,000 resamples).

**Results.** For the primary score, mean r was .064, 95% CI [.014, .124]. Between-person variance was 16.1% (95% CI [12.6%, 20.4%]); residual variance was 83.9%. Predicted reliability reached .70 at a point estimate of 34 items (95% CI [17, 144]). With 24 items, ρ_24 ≥ .70 requires r ≥ .0886; the interval includes .0886. Questions per study did not track study mean r (Spearman .015, 95% CI [−.328, .391]).

**Conclusion.** Most variance in these classical anchoring scores was within persons. The item count needed for predicted reliability .70 is high and uncertain, and adding items was not associated with higher inter-item correlations in OpAQ. Whether a reliable anchoring susceptibility measure exists remains **not established**.

**Keywords:** anchoring, reliability, inter-item correlation, variance decomposition, open data, meta-science

## Plain-language summary

Some people may be more swayed by an anchor number than others. Researchers want to score that tendency. But a score is only useful if people differ on it in a stable way, not if the differences are noise from one question to the next.

We used a large public set of anchoring studies. From 35 studies we asked three questions. First, how much of the variation is stable between people? Second, if the average link between two questions stays as low as it is here, how many questions would a score need before its reliability reaches .70? Third, do studies with more questions have higher links between questions?

For the main score, the average link between two questions was .064 on a scale from −1 to 1. Only 16.1% of the standardised variation was between people; 83.9% was question-specific or error. If the link stays at .064, the point estimate needs 34 questions to reach .70, but the plausible range is wide: 17 to 144 questions. Studies with more questions did not have higher links. More items alone do not clearly fix the problem in these data. Whether a new, better measure could work is not settled.

## Introduction

Anchoring is the pull of a numerical estimate toward a previously seen number. Researchers have asked whether people differ reliably in how strongly they show this effect; such differences would allow tests of personality and cognitive correlates. Progress has been limited by measurement: scores built from anchoring items often do not behave as reliable individual-difference measures.

The largest evidence base is the Open Anchoring Quest (OpAQ) data set, which combines publicly shared anchoring studies (Röseler et al., 2022; data: Röseler et al., 2021). In a meta-analysis of 41 OpAQ studies with at least two items (N = 9,825), the mean inter-item correlation across 146 study-by-score correlations was r = .126 (REML estimate .137, 95% CI [.078, .197]); only 33 of 146 correlations were above .30 (Röseler et al., 2024). Where reliability was acceptable, scores were often strongly related to people's mean estimates, which raises a validity problem: the score may partly reflect a general tendency to give large or small numbers rather than anchoring susceptibility. The authors recommended reporting reliability, using many heterogeneous items, varying anchors within participants, and preferring absolute adjustment or 0–1 scores.

Two later studies sharpen the picture. Weber and Röseler (2025) tested four common anchoring scores in a new sample (N = 78) and found reliabilities that were very low or negative. Röseler et al. (2025) tested a time-based model of anchoring in four preregistered studies (N = 898). They reported low internal consistency for their tasks, with values in the .49 to .56 range for the tasks that reported it, and no reliable new measure; they did not report test-retest reliability over weeks. The 2025 paper discusses new response formats as potentially more reliable, but that remains a proposal, not a demonstrated result.

These papers leave quantitative questions open. The 2024 meta-analysis reports mean inter-item correlations but does not report a variance decomposition, study-clustered intervals, or an item-count curve (full text checked at https://doi.org/10.15626/MP.2022.3236). The 2025 papers report internal consistency but not two-week test-retest reliability. In a web search on 25 December 2026 we found no study reporting two-week test-retest reliability of anchoring susceptibility scores; this was not a systematic review, and stability over time is therefore **not established**. The 2024 and 2025 papers also do not ask how many items a classical OpAQ score would need, given the observed inter-item correlation, to reach a .70 criterion.

The present paper addresses this with a secondary analysis of the public OpAQ data. No new participants were tested. We ask:

1. How much of the variance in each of the four OpAQ scores is between persons, and how much is residual (person × question plus error)?
2. Given the mean inter-item correlation r, what is the predicted reliability ρ_k of the average of k equally standardised items, and what is the smallest k with ρ_k ≥ .70?
3. Across the 35 usable studies, is the number of questions per study associated with its mean inter-item correlation?

Answering these questions cannot establish that a reliable measure exists or that the question is closed. It can show how much person-level signal the existing items contain and how uncertain the item-count requirement is. That is the modest contribution of this paper.

## Method

### Transparency and status of the analysis

This is a secondary analysis of public data (OpAQ, CC BY 4.0). The data were already public and the author had seen a simple baseline estimate (mean r = .064 for the primary score) before writing the pre-analysis plan (`study/PREREGISTRATION_STAGE1.md`, dated 25 December 2026). The plan fixes the data rules, analysis, and decision rules before the final run. It is not a preregistration made before the data existed. We therefore label the work as a secondary analysis with fixed decision rules, not a confirmatory test. One change from an exploratory run is disclosed: an earlier version decomposed raw scores, but raw adjustment units are not comparable across studies and one study dominated those sums of squares; the final analysis standardises each question within its study. No rules were changed after the final run.

### Data and sample

The OpAQ data set contains anchored estimates from 96 studies (Röseler et al., 2022). We used the project's cleaned file (`out/opaq_clean.csv`; 69,034 rows), which removes answers without an anchor, true value, or estimate, or with anchor equal to true value. We did not use the outlier flag, matching the earlier reliability check.

We kept studies with at least two scored questions and at least one question pair answered by 10 or more shared people. This leaves 35 studies, 351 questions, and 60,540 person-question cells for every score. A cell is one person's value on one question; when the same person answered the same question more than once, we averaged those answers first. For each study we correlated every question pair among people who answered both; a pair needed at least 10 shared people and non-zero variance. A study's r is the mean of its valid pair correlations; the overall mean r is the unweighted mean of the study r values.

### Scores

We analysed the four published OpAQ scores:

- `score` (primary): (estimate − anchor) / (true value − anchor). This is the 0–1 score.
- `restr_score`: `score` cut to stay between 0 and 1.
- `adjustment`: estimate − anchor.
- `absadjustment`: |estimate − anchor|.

The primary score was fixed as `score`; the other three are secondary and are reported in full.

### Variance decomposition

Before the variance partition, each question was standardised to mean 0 and standard deviation 1 within its study. This puts all questions and all four scores on the same scale and removes between-question and between-study mean differences; it is necessary because raw adjustment is measured in different units across tasks and studies. For each score, we partitioned the total sum of squares of the item-standardised scores exactly into a study component, a question-within-study component, a person component, and a residual component. After within-question standardisation the question and study means are 0, so the question and study components are 0 by construction and the partition is:

total sum of squares = person sum of squares + residual sum of squares.

For the person component, each person's mean over their answered items was squared and summed. The residual is each cell minus its person mean, squared and summed. The exact identity of the partition was checked in code for every study and score. We report person and residual shares as percentages of the total sum of squares. The person share describes how much of the item-standardised variance sits between persons; it is not the reliability of a k-item average. The item-count curve below translates the person signal into reliability.

### Mean inter-item correlation and item-count curve

We report the overall mean inter-item r with 95% intervals for all four scores. We define the predicted reliability of the average of k equally standardised items, assuming the mean inter-item correlation stays at r and item errors are independent, as:

ρ_k = k·r / (1 + (k − 1)·r).

We evaluated ρ_k for k = 1, 2, 4, 6, 8, 12, 16, 24, 36, and 48. The smallest k with ρ_k ≥ .70 was computed from the point estimate and from each bootstrap resample. This extrapolation is optimistic: if items share method variance, adding items will help less than the formula predicts. The empirical item-count check tests whether more items are associated with higher r in OpAQ.

### Empirical item-count check

Across the 35 studies, we computed Spearman's rank correlation between the number of questions in a study and the study's mean inter-item r. Ties were given mean ranks. This asks whether the observed item count goes with higher inter-item correlations in this data set.

### Study-clustered intervals and software

All 95% intervals use a cluster bootstrap over the 35 studies: 1,000 resamples with replacement, seed 20261225. Each resample draws 35 studies with replacement and keeps all rows of each drawn study, so a study drawn twice counts twice. Intervals are percentile intervals (2.5th and 97.5th percentiles). We use study-clustered intervals because questions are nested in studies and question pairs within a study are not independent; the aim is to generalise to new studies. The same seed and resamples were used for every score. No person-level bootstrap is used as a primary interval. All analyses used Python 3.12 with the standard library only; the code is `study/reanalysis.py`.

### Fixed decision rules

Before the final run we fixed these rules; all four scores are reported and `score` is primary.

- **Rule 1 (24-item route).** With 24 items, ρ_24 ≥ .70 requires r ≥ .0886 (from 24r / [1 + 23r] = .70). If the 95% interval for mean r lies wholly at or above .0886, the route is supported; wholly below .0886, contradicted; if it includes .0886, **not established**.
- **Rule 2 (empirical item count).** If the 95% interval for the Spearman correlation lies wholly above 0, more items are associated with higher reliability; wholly below 0, contradicted; if it includes 0, **not established**.
- **Rule 3 (item-count ceiling).** Report the smallest k with ρ_k ≥ .70 and its interval. If the interval includes both feasible and infeasible counts (feasible here means up to 36 items per wave), the item count is **not established**. This rule is descriptive.
- **Rule 4 (variance decomposition).** Report person and residual shares with intervals. No binary pass/fail applies: a share alone cannot show that a measure exists or does not exist.

## Results

### Primary score (`score`)

For the primary score, the mean inter-item correlation was **r = .064**, 95% study-cluster CI [.014, .124]. The person share of item-standardised variance was **16.1%** (95% CI [12.6%, 20.4%]); the residual share was **83.9%** (95% CI [79.6%, 87.4%]). The item-count curve is shown in Table 2. Predicted reliability was .453 [.150, .629] at 12 items, .623 [.261, .772] at 24 items, and .713 [.346, .836] at 36 items. The smallest k with ρ_k ≥ .70 was **34 items** (95% CI [17, 144]). For comparison, using the published meta-analytic r = .126 (Röseler et al., 2024), ρ_24 = .776 and the smallest k is 17; the OpAQ data give a lower r and a much wider interval.

The empirical check gave a Spearman correlation of **+.015**, 95% CI [−.328, +.391] across the 35 studies. Questions per study ranged from 2 to 32; study mean r ranged from −.131 to .774.

### All four scores

Table 1 gives results for all four scores. The person share was 16.1% for `score`, 18.5% for `restr_score`, 19.8% for `adjustment`, and 19.5% for `absadjustment`. The residual share was 80.2% to 83.9%. Mean r ranged from .064 to .133. The smallest k with ρ_k ≥ .70 ranged from 16 for `adjustment` to 34 for `score`; every interval included values above the 36-item feasibility line. The empirical item-count correlation was small, and its interval included 0 for every score.

**Table 1.** Mean inter-item correlation, variance decomposition, item-count requirement, and empirical item-count association for the four OpAQ scores (35 studies, 351 questions, 60,540 person-question cells).

| Score | Mean r [95% CI] | Person share [95% CI] | Residual share [95% CI] | ρ_24 [95% CI] | Min k for .70 [95% CI] | Spearman items vs r [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `score` (primary) | .064 [.014, .124] | 16.1% [12.6, 20.4] | 83.9% [79.6, 87.4] | .623 [.261, .772] | 34 [17, 144] | +.015 [−.328, +.391] |
| `restr_score` | .098 [.055, .157] | 18.5% [14.8, 23.8] | 81.5% [76.2, 85.2] | .723 [.584, .817] | 22 [13, 40] | −.190 [−.514, +.146] |
| `adjustment` | .133 [.040, .232] | 19.8% [14.9, 26.0] | 80.2% [74.0, 85.1] | .786 [.503, .879] | 16 [8, 53] | −.053 [−.378, +.305] |
| `absadjustment` | .078 [.032, .138] | 19.5% [16.1, 23.9] | 80.5% [76.1, 83.9] | .669 [.441, .794] | 28 [15, 71] | +.070 [−.330, +.410] |

*Note.* Intervals are percentile 95% intervals from 1,000 cluster-bootstrap resamples over the 35 studies (seed 20261225). Person and residual shares are percentages of the total sum of squares after standardising each question within its study; study and question components are 0 by construction. ρ_24 is predicted reliability of 24 items using ρ_k = k·r / [1 + (k−1)·r].

**Table 2.** Item-count curve for the primary score (`score`): predicted reliability ρ_k using the observed mean inter-item r = .064.

| Items k | ρ_k [95% CI] |
|---:|---:|
| 1 | .064 [.014, .124] |
| 2 | .121 [.029, .220] |
| 4 | .216 [.056, .361] |
| 6 | .292 [.081, .458] |
| 8 | .355 [.105, .530] |
| 12 | .453 [.150, .629] |
| 16 | .524 [.190, .693] |
| 24 | .623 [.261, .772] |
| 36 | .713 [.346, .836] |
| 48 | .768 [.414, .871] |

*Note.* ρ_k = k·r / [1 + (k−1)·r]. Intervals come from the same 35-study cluster bootstrap as Table 1.

### Verdicts under the fixed rules

- **Rule 1:** The 95% interval for mean r, [.014, .124], includes .0886, the value needed for 24 items to reach ρ_24 = .70. The point estimate .064 is below .0886, but the interval also includes values above it. Verdict: **not established**.
- **Rule 2:** The 95% interval for the Spearman correlation between questions per study and study mean r, [−.328, +.391], includes 0. Verdict: **not established**. There is no clear evidence in these 35 studies that studies with more questions have higher inter-item correlations.
- **Rule 3:** The point estimate requires 34 items for ρ_k ≥ .70, but the 95% interval [17, 144] includes both feasible (≤ 36) and infeasible (> 36) item counts. Verdict: **not established**.
- **Rule 4:** For `score`, 16.1% of item-standardised variance is between persons and 83.9% is residual (person × question plus error). This is descriptive and does not show that a measure exists or cannot exist.

## Discussion

In 35 OpAQ studies, most item-standardised variance in anchoring scores was within persons. For the primary score, mean inter-item r was .064 and the between-person share was 16.1%. Under the fixed rules, the evidence did not settle whether 24 items could reach predicted reliability .70: the interval for mean r included the required value .0886. The point estimate required 34 items, but the study-clustered interval ranged from 17 to 144. Studies with more questions did not have clearly higher inter-item correlations.

These results fit the wider reliability literature. The 2024 meta-analysis reported a mean inter-item correlation of .126 across 41 studies and noted that acceptable reliability often coincided with stronger links to mean estimates, raising validity concerns (Röseler et al., 2024). Our estimate for `score` is lower than that meta-analytic mean, although the analysis differs: we used a cleaned file, 35 studies with usable pairs, and an unweighted average of study correlations. Weber and Röseler (2025) found very low or negative reliabilities for four common scores in 78 participants. Röseler et al. (2025) reported internal consistencies of .49 to .56 for their tasks. These findings show a broad measurement problem; they do not show that no reliable measure can exist.

Adding items is not a safe fix by itself. The item-count curve assumes independent item errors and the same mean inter-item correlation as items are added. If r stayed at .064, 34 items would be needed at the point estimate. But questions per study did not track study mean r (Spearman .015), so the assumption that more items raise reliability is not supported here. A longer classical scale may collect more items without gaining a stable person signal.

Our results also clarify what a next study would need to show. Because OpAQ is not a two-wave data set, this re-analysis cannot estimate test-retest reliability; that remains **not established**. A future study would need repeated measurements over time, balanced anchors, and pre-specified criteria for both internal consistency and stability. The Stage 2 planning files in the repository are a plan, not results, and are not part of this manuscript. We do not claim that such a study would succeed, and we propose no new measure.

## Limitations

- **Selected subset.** The analysis used 35 studies with two or more questions and at least one question pair with 10 or more shared people. The kept set may differ from the full literature. The outlier flag was not used, matching the earlier check.
- **No test-retest estimate.** OpAQ is not a planned two-wave design. This paper says nothing about stability over weeks.
- **Standardisation removes mean differences.** Standardising within question removes between-question and between-study mean differences. The analysis cannot address the validity problem of correlations with mean estimates raised by Röseler et al. (2024).
- **Extrapolation.** The item-count curve assumes equally standardised items, independent item errors, and a constant r as k grows. The empirical check gives no support for the constant-r assumption. The wide interval for the required k is not a precise sample-size target.
- **Uncertainty method.** The cluster bootstrap resamples 35 studies, a modest number of clusters; percentile intervals can be imprecise. All intervals are study-clustered; person-level sampling uncertainty is not added.
- **Secondary analysis, not preregistered before data.** Baseline reliability had been seen before the pre-analysis plan was written. The rules were fixed before the final run and the exploratory-to-final change is disclosed, but this is not a preregistered confirmatory test. The web search was not a systematic review.
- **Single author, no funding.** The analysis had no funding, no institutional review, and one author. Errors remain the author's responsibility. The code and outputs are public so others can check them.

## Conclusion

In 35 OpAQ studies, classical anchoring scores contained little stable between-person variance: 16.1% of item-standardised variance was between persons for the primary score. The item count needed for predicted reliability .70 was high at the point estimate (34 items) but very uncertain (17 to 144 items), and more questions per study did not go with higher inter-item correlations. Under the fixed rules, the 24-item route and the item-count requirement are **not established**. Whether a reliable and stable anchoring susceptibility measure exists also remains **not established**. More items alone are not a demonstrated solution here; a pre-specified two-wave study would be needed to test stability over time.

## Open Practices Statement

The OpAQ data are publicly available at https://osf.io/ygnvb/ under a CC BY 4.0 licence. The cleaned data file, all analysis code (`study/reanalysis.py`), the pre-analysis plan (`study/PREREGISTRATION_STAGE1.md`), the full result tables (`study/reanalysis_summary.txt`, `study/reanalysis_results.csv`), and the number-checking script (`paper/trace_numbers.py`) are in the project repository: https://github.com/Ahmadmuz/opaq-stable-bias. No new data were collected. The analysis was not preregistered before the data existed; the pre-analysis plan and its status are described in the Method.

## Ethics Statement

No new human participants were recruited and no new personal data were collected. The analysis used existing, publicly available, de-identified data released by the OpAQ project under CC BY 4.0.

## Use of AI Tools

AI tools were used for coding and editing assistance during the project. All numbers reported here are produced by the scripts in the public repository and checked against the saved outputs by `paper/trace_numbers.py`; the author is responsible for the content.

## Conflict of Interest and Funding

The author declares no conflict of interest. No funding was received for this work.

## Author Contributions

Ahmad Muzamel Tokhi: Conceptualization, Methodology, Formal analysis, Software, Writing – original draft.

## References

Röseler, L., Incerti, L., Rebholz, T. R., Seida, C., & Papenmeier, F. (2025). Falsifying the insufficient adjustment model: No evidence for unidirectional adjustment from anchors. *Meta-Psychology, 9*, MP.2024.4137. https://doi.org/10.15626/MP.2024.4137

Röseler, L., Weber, L., Helgerth, K. A. C., Stich, E., Günther, M., Tegethoff, P., Wagner, F. S., & Schütz, A. (2024). Measurements of susceptibility to anchoring are unreliable: Meta-analytic evidence from more than 50,000 anchored estimates. *Meta-Psychology, 8*, MP.2022.3236. https://doi.org/10.15626/MP.2022.3236

Röseler, L., Weber, L., & Schütz, A. (2021). *OpAQ: Open Anchoring Quest* [Data set]. OSF. https://doi.org/10.17605/OSF.IO/YGNVB

Röseler, L., Weber, L., Stich, E., Helgerth, K., Günther, M., Wagner, F.-S., & Schütz, A. (2022). The Open Anchoring Quest dataset: Anchored estimates from 96 studies on anchoring effects. *Journal of Open Psychology Data, 10*(1), 16. https://doi.org/10.5334/jopd.67

Tokhi, M. (2026). *Stage 1 pre-analysis plan, re-analysis code, and outputs* [Repository]. GitHub. https://github.com/Ahmadmuz/opaq-stable-bias

Weber, L., & Röseler, L. (2025). Testing the reliability of anchoring susceptibility scores. *Europe's Journal of Psychology, 21*(1), e9891. https://doi.org/10.5964/ejop.9891
