# Simulation-based sample-size plan — two-wave anchoring study (Stage 2 planning)

**Date:** 25 December 2026  **Code:** `study/sample_size_plan.py`
**Outputs:** `sample_size_plan_summary.txt`, `sample_size_plan.csv`
**Status:** plan only. No new people were tested; this is not evidence about
real people.

## Design planned

Two waves, about 2 weeks apart. Each person answers k items per wave.
Items use both high and low anchors (balanced within person) so that the
score is not a response-style artefact. Primary criteria: internal
consistency (standardised omega) ≥ .70 at **both** waves, and 2-week
test-retest ICC of the k-item average ≥ .70.

## Simulation model and what it assumes

- Single-item inter-item correlation at one wave = **rho**.
- Latent person-score stability across the two waves = **lambda**
  (correlation of the true scores 2 weeks apart).
- Item response: z_ijt = sqrt(rho)·theta_it + sqrt(1 − rho)·e_ijt, with
  theta_i1 and theta_i2 bivariate normal and correlation lambda.
- Population values:
  - omega(k) = k·rho / (1 + (k − 1)·rho)
  - expected ICC(k) = lambda · omega(k)
    (item errors are independent across waves; this is the ceiling).
- Estimates in each simulated sample: omega from the mean item-pair
  covariance and mean item variance; ICC = Pearson correlation of the
  k-item averages between waves.
- **Pass rule:** omega ≥ .70 at both waves AND ICC ≥ .70.
- **Grid:** N = 100, 200, 300, 400, 600 people (completing both waves);
  k = 12, 24, 36, 48 items per wave; 200 simulation runs per cell; seed
  20261225. Monte Carlo standard error of a pass rate is ≤ .035.
- **Precision:** 2.5th–97.5th percentile range of the estimates across
  simulation runs; width = upper − lower. Smaller is better. (This range
  shows sampling precision at that N and k; it is not a confidence
  interval for one study.)

**Assumptions to check before Stage 2:** rho and lambda are unknown. The
scenarios bracket them. If the true rho is near the OpAQ value (.064), a
two-wave study of a classical anchoring score has little chance; if rho is
near the meta-analytic .126 and the latent trait is fairly stable (.85),
48 items and N ≥ 200 are needed. The plan assumes no dropout; N is people
who complete both waves, so recruit more to allow for dropout. Items are
assumed to have equal loadings and independent errors; correlated method
variance would lower omega.

## Scenarios

| Scenario | rho | lambda | Expected omega k=12 / 24 / 36 / 48 | Expected ICC k=12 / 24 / 36 / 48 | Smallest k for expected ICC ≥ .70 |
|---|---:|---:|---|---|---:|
| A OpAQ-like | .064 | .85 | .451 / .621 / .711 / .766 | .383 / .528 / .604 / .651 | 69 |
| B Meta-analytic | .126 | .85 | .634 / .776 / .838 / .874 | .539 / .659 / .713 / .743 | 33 |
| C Less stable trait | .126 | .75 | .634 / .776 / .838 / .874 | .475 / .582 / .629 / .655 | 98 |
| D Promising | .200 | .90 | .750 / .857 / .900 / .923 | .675 / .771 / .810 / .831 | 14 |

rho = .064 is the Day 1 OpAQ mean inter-item r for `score`; .126 is the
Röseler et al. (2024) meta-analytic mean; .20 is a design target.

## What each scenario gives

**A (OpAQ-like, rho = .064): fails at every N and k tested.**
Pass rate is 0.00 for k = 12 and 24 at all N. At k = 36 the expected ICC
is only .604 (pass rate 0.00–0.03). At k = 48 the expected ICC is .651
(pass rate 0.02–0.20). The expected ICC reaches .70 only at about 69
items. At k = 48 the 95% range of ICC is .092 wide at N = 600 and .223 at
N = 100.

**B (Meta-analytic, rho = .126, lambda = .85): only 48 items reaches a
useful pass probability.**
- k = 36: expected ICC .713, but pass rate is only .61–.74 across N (the
  expected value is too close to the .70 cut, so sampling noise often
  pushes it below). ICC range width .072 at N = 600, .210 at N = 100.
- k = 48: expected ICC .743. Pass rate .77 at N = 100, **.87 at N = 200**,
  .95 at N = 300, .96 at N = 400, .99 at N = 600. ICC 95% range width
  .186 (N = 100), .128 (N = 200), .098 (N = 300), .087 (N = 400), .069
  (N = 600). Omega range width .091 at N = 200, .055 at N = 600.
- Smallest N on the grid with pass rate ≥ .80: **N = 200 at k = 48**.

**C (rho = .126, lambda = .75): fails at every N and k tested.**
The latent 2-week stability caps the expected ICC at .655 even with 48
items. Expected ICC ≥ .70 needs about 98 items. Pass rate at k = 48 is
.04–.21. If the trait is only .75 stable over two weeks, no affordable
item count reaches the ICC rule.

**D (Promising, rho = .20, lambda = .90): 24 items is enough, with N ≥ 200
for precision.**
- k = 24: expected ICC .771. Pass rate .96 at N = 100, **.98 at N = 200**,
  .99 at N = 300, 1.00 at N = 400–600. ICC range width .149 (N = 100),
  .111 (N = 200), .092 (N = 300), .086 (N = 400), .063 (N = 600).
  Omega range width .108 at N = 200, .057 at N = 600.
- k = 36 or 48 gives narrower ICC ranges: at k = 36, range width .085 at
  N = 200 and .057 at N = 600.

## Precision grid for the recommended item count in each scenario

Full grid for all 4 scenarios × 4 k × 5 N (80 cells) is in
`sample_size_plan.csv` and `sample_size_plan_summary.txt`.

| Scenario (k) | N | Omega median [95% range] | ICC median [95% range] | ICC range width | Pass rate ± SE |
|---|---:|---|---|---:|---:|
| A (k=48) | 100 | .768 [.674, .820] | .651 [.519, .743] | .223 | .20 ± .03 |
| A (k=48) | 200 | .767 [.718, .810] | .654 [.564, .731] | .167 | .12 ± .02 |
| A (k=48) | 400 | .765 [.734, .791] | .654 [.593, .711] | .118 | .04 ± .01 |
| A (k=48) | 600 | .766 [.742, .790] | .652 [.605, .697] | .092 | .02 ± .01 |
| B (k=48) | 100 | .870 [.828, .901] | .738 [.640, .825] | .186 | .77 ± .03 |
| B (k=48) | 200 | .874 [.846, .897] | .742 [.677, .805] | .128 | .87 ± .02 |
| B (k=48) | 400 | .876 [.855, .888] | .742 [.698, .785] | .087 | .96 ± .01 |
| B (k=48) | 600 | .873 [.859, .888] | .743 [.707, .776] | .069 | .99 ± .01 |
| C (k=48) | 100 | .873 [.817, .900] | .646 [.550, .772] | .222 | .21 ± .03 |
| C (k=48) | 200 | .872 [.841, .896] | .660 [.560, .721] | .161 | .12 ± .02 |
| C (k=48) | 400 | .874 [.858, .890] | .656 [.606, .710] | .104 | .09 ± .02 |
| C (k=48) | 600 | .874 [.859, .886] | .656 [.611, .701] | .090 | .04 ± .01 |
| D (k=24) | 100 | .857 [.812, .894] | .769 [.695, .845] | .149 | .96 ± .01 |
| D (k=24) | 200 | .858 [.828, .883] | .778 [.711, .822] | .111 | .98 ± .01 |
| D (k=24) | 400 | .857 [.835, .874] | .770 [.724, .810] | .086 | 1.00 ± .00 |
| D (k=24) | 600 | .858 [.840, .873] | .775 [.741, .804] | .063 | 1.00 ± .00 |

## Practical reading (small and defensible)

1. **Do not run Stage 2 with a classical 24-item OpAQ-style score** unless
   pilot data show a mean inter-item r clearly above .126 and latent
   stability near .85–.90. Under the OpAQ r (.064) the chance of passing
   is near zero for every N and k tested.
2. **If rho ≈ .126 and lambda ≈ .85:** use **48 items per wave** and
   **N = 300–400 people who complete both waves** (pass .95–.96; ICC range
   width .087–.098). N = 200 gives .87 pass but wider precision (.128).
3. **If pilot data show rho ≈ .20 and lambda ≈ .90:** **24 items** and
   **N = 300–400 completers** gives pass .99–1.00 and ICC range width
   .086–.092.
4. **If lambda is only .75:** stop and rethink. Two-week ICC ≥ .70 is not
   reachable even with 48 items (needs about 98); a two-wave study would
   fail the stability rule by design.
5. **N is completers in both waves.** Add a dropout buffer (not simulated
   here). A school sample of N = 300–400 completers is large for a Year 11
   project; this is one reason Stage 2 is on hold.

## Links

- Open question: `QUESTIONS.md`
- Fixed rules: `PREREGISTRATION_STAGE1.md`
- Stage 1 re-analysis: `REANALYSIS_REPORT.md`
- Meta-analysis: https://doi.org/10.15626/MP.2022.3236
- 2025 reliability study: https://doi.org/10.5964/ejop.9891
- 2025 insufficient-adjustment paper: https://doi.org/10.15626/MP.2024.4137
