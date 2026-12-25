#!/usr/bin/env python3
"""Simulation-based sample-size plan for a two-wave anchoring study (Stage 1).

This script simulates a two-wave design with N people and k items per wave.
It uses no third-party packages and writes only files in study/:

    study/sample_size_plan.csv
    study/sample_size_plan_summary.txt

Model (fixed in study/PREREGISTRATION_STAGE1.md):
  * Single-item inter-item correlation at one wave = rho.
  * Latent person score stability across the two waves = lambda
    (correlation of the latent scores 2 weeks apart).
  * Wave t, person i, item j:
        z_ijt = sqrt(rho) * theta_it + sqrt(1 - rho) * e_ijt
    with theta_i1 and theta_i2 bivariate normal, correlation lambda.
  * Population internal consistency (standardized omega):
        omega(k) = k*rho / (1 + (k-1)*rho)
  * Population two-week test-retest correlation of the k-item average:
        ICC(k) = lambda * omega(k)
    (error is independent across waves; this is the ceiling for ICC).
  * Estimators in each simulated sample:
      - omega: standardized omega from the mean item-pair covariance and
        mean item variance;
      - ICC: Pearson correlation of the k-item averages between waves.
  * Pass rule: omega at BOTH waves >= .70 AND ICC >= .70.
  * Precision: median, 2.5th-97.5th percentile range across simulation
    runs, and the width of that 95% range. Monte Carlo error is reported
    (pass rate standard error = sqrt(p*(1-p)/reps)).

Scenarios (four):
  A OpAQ-like:          rho = .064, lambda = .85
  B Meta-analytic:      rho = .126, lambda = .85
  C Less stable trait:  rho = .126, lambda = .75
  D Promising:          rho = .200, lambda = .90
rho values: .064 is the Day 1 OpAQ mean inter-item r for `score`;
.126 is Röseler et al. (2024) meta-analytic mean; .20 is a target design.

Grid: N in {100, 200, 300, 400, 600}; k in {12, 24, 36, 48}; reps = 200.
Run from the project root:

    python3 study/sample_size_plan.py            # full run (about 2-3 min)
    python3 study/sample_size_plan.py 40         # quicker check run
"""

import csv
import math
import os
import random
import sys

OUT_CSV = "study/sample_size_plan.csv"
OUT_TXT = "study/sample_size_plan_summary.txt"
SEED = 20261225
DEFAULT_REPS = 200
N_GRID = (100, 200, 300, 400, 600)
K_GRID = (12, 24, 36, 48)
SCENARIOS = (
    ("A OpAQ-like", 0.064, 0.85),
    ("B Meta-analytic", 0.126, 0.85),
    ("C Less stable trait", 0.126, 0.75),
    ("D Promising", 0.200, 0.90),
)
OMEGA_TARGET = 0.70
ICC_TARGET = 0.70


def omega_pop(rho, k):
    return k * rho / (1.0 + (k - 1) * rho)


def icc_pop(rho, lam, k):
    return lam * omega_pop(rho, k)


def k_for_expected_icc(rho, lam, target=ICC_TARGET):
    """Smallest k with lambda*omega(k) >= target (None if impossible)."""
    if lam <= target:
        return None
    w = target / lam
    # w = k*rho / (1 + (k-1)*rho)  ->  k = w*(1-rho) / (rho*(1-w))
    denom = rho * (1.0 - w)
    if denom <= 0:
        return None
    return math.ceil(w * (1.0 - rho) / denom)


def percentile(vals, p):
    vals = sorted(vals)
    pos = p * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def simulate_sample(rng, n, k, rho, lam):
    """Simulate one two-wave sample. Return (omega_w1, omega_w2, ICC)."""
    sqrt_rho = math.sqrt(rho)
    sqrt_1mr = math.sqrt(1.0 - rho)
    sqrt_1ml2 = math.sqrt(max(0.0, 1.0 - lam * lam))

    avgs = []
    # Joint generation of the two latent scores per person.
    theta1 = [rng.gauss(0.0, 1.0) for _ in range(n)]
    theta2 = [lam * t + sqrt_1ml2 * rng.gauss(0.0, 1.0) for t in theta1]
    thetas = (theta1, theta2)

    omegas = []
    for wave in range(2):
        item_sum = [0.0] * k
        item_sq = [0.0] * k
        avg = [0.0] * n
        pair_sum = 0.0  # sum over persons and item pairs of products
        th = thetas[wave]
        for i in range(n):
            s = 0.0
            q = 0.0
            base = sqrt_rho * th[i]
            for j in range(k):
                z = base + sqrt_1mr * rng.gauss(0.0, 1.0)
                s += z
                q += z * z
                item_sum[j] += z
                item_sq[j] += z * z
            pair_sum += 0.5 * (s * s - q)
            avg[i] = s / k
        means = [item_sum[j] / n for j in range(k)]
        vars_ = [(item_sq[j] - n * means[j] * means[j]) / (n - 1) for j in range(k)]
        avg_var = sum(vars_) / k
        sum_means = sum(means)
        sum_means_sq = sum(m * m for m in means)
        sum_m_prod = 0.5 * (sum_means * sum_means - sum_means_sq)
        n_pairs = k * (k - 1) / 2.0
        pair_centered = pair_sum - n * sum_m_prod
        avg_cov = pair_centered / (n_pairs * (n - 1))
        rbar = avg_cov / avg_var if avg_var > 0 else 0.0
        denom = 1.0 + (k - 1) * rbar
        omega = k * rbar / denom if denom > 0 else float("nan")
        omegas.append(omega)
        avgs.append(avg)

    x, y = avgs[0], avgs[1]
    mx = sum(x) / n
    my = sum(y) / n
    sxx = sum((v - mx) ** 2 for v in x)
    syy = sum((v - my) ** 2 for v in y)
    if sxx <= 0 or syy <= 0:
        icc = float("nan")
    else:
        icc = sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(sxx * syy)
    return omegas[0], omegas[1], icc


def run_cell(rng, n, k, rho, lam, reps):
    o1s, o2s, iccs, pass_n = [], [], [], 0
    for _ in range(reps):
        o1, o2, icc = simulate_sample(rng, n, k, rho, lam)
        o1s.append(o1)
        o2s.append(o2)
        iccs.append(icc)
        if (
            o1 >= OMEGA_TARGET
            and o2 >= OMEGA_TARGET
            and icc >= ICC_TARGET
        ):
            pass_n += 1
    return {
        "omega1": o1s,
        "omega2": o2s,
        "icc": iccs,
        "pass_rate": pass_n / reps,
        "pass_se": math.sqrt((pass_n / reps) * (1 - pass_n / reps) / reps),
    }


def main():
    reps = DEFAULT_REPS
    if len(sys.argv) > 1:
        reps = int(sys.argv[1])
    rng = random.Random(SEED)
    rows = []
    lines = []
    lines.append("Simulation-based sample-size plan — two-wave anchoring study")
    lines.append(f"Model: two waves, 2 weeks apart; N people; k items per wave; replications = {reps}; seed = {SEED}")
    lines.append("Generative model: single-item inter-item r = rho; latent 2-week stability = lambda;")
    lines.append("  omega(k) = k*rho/(1+(k-1)*rho); expected ICC(k) = lambda*omega(k).")
    lines.append("Pass rule: omega >= .70 at BOTH waves AND ICC >= .70.")
    lines.append("Range: 2.5th-97.5th percentile of estimates across simulation runs; width = hi - lo.")
    lines.append("This is a plan, not evidence about real people. The OpAQ data show r = .064 for `score`.")
    lines.append("")

    for name, rho, lam in SCENARIOS:
        kmin = k_for_expected_icc(rho, lam)
        lines.append("=" * 86)
        lines.append(f"SCENARIO {name}: rho = {rho:.3f}, lambda = {lam:.2f}")
        lines.append(
            "  expected omega (k=12/24/36/48): "
            + ", ".join(f"{omega_pop(rho, k):.3f}" for k in K_GRID)
            + " | expected ICC: "
            + ", ".join(f"{icc_pop(rho, lam, k):.3f}" for k in K_GRID)
        )
        lines.append(
            "  smallest k for expected ICC >= .70: "
            + (str(kmin) if kmin is not None else "never (lambda <= .70)")
        )
        lines.append("  N   k   omega_med [95% range]       ICC_med [95% range]         pass  passSE  ICC_range_width")
        for k in K_GRID:
            for n in N_GRID:
                res = run_cell(rng, n, k, rho, lam, reps)
                o1 = res["omega1"]
                icc = res["icc"]
                om = percentile(o1, 0.5)
                olo, ohi = percentile(o1, 0.025), percentile(o1, 0.975)
                im = percentile(icc, 0.5)
                ilo, ihi = percentile(icc, 0.025), percentile(icc, 0.975)
                lines.append(
                    f"  {n:<3} {k:<3} {om:.3f} [{olo:.3f}, {ohi:.3f}]   "
                    f"{im:.3f} [{ilo:.3f}, {ihi:.3f}]   "
                    f"{res['pass_rate']:.2f}  {res['pass_se']:.2f}   {ihi - ilo:.3f}"
                )
                rows.append(
                    {
                        "scenario": name,
                        "rho": f"{rho:.3f}",
                        "lambda": f"{lam:.2f}",
                        "N": n,
                        "k": k,
                        "omega_pop": f"{omega_pop(rho, k):.4f}",
                        "icc_pop": f"{icc_pop(rho, lam, k):.4f}",
                        "omega_median": f"{om:.4f}",
                        "omega_lo": f"{olo:.4f}",
                        "omega_hi": f"{ohi:.4f}",
                        "omega_range_width": f"{ohi - olo:.4f}",
                        "icc_median": f"{im:.4f}",
                        "icc_lo": f"{ilo:.4f}",
                        "icc_hi": f"{ihi:.4f}",
                        "icc_range_width": f"{ihi - ilo:.4f}",
                        "pass_rate": f"{res['pass_rate']:.3f}",
                        "pass_se": f"{res['pass_se']:.3f}",
                        "min_k_expected_icc_70": "" if kmin is None else kmin,
                    }
                )
        # Minimum N reaching 80% pass, per k (from rows just computed)
        for k in K_GRID:
            ok = [r["N"] for r in rows if r["scenario"] == name and int(r["k"]) == k
                  and float(r["pass_rate"]) >= 0.80]
            lines.append(
                f"  k = {k}: smallest N on the grid with pass rate >= .80: "
                + (str(min(ok)) if ok else "none (max N = 600)")
            )
        lines.append("")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    text = "\n".join(lines) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"Wrote {OUT_CSV} and {OUT_TXT}")


if __name__ == "__main__":
    main()
