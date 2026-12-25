#!/usr/bin/env python3
"""Stage 1 re-analysis of the OpAQ data (read-only on data/ and out/).

This script runs the re-analysis in the Stage 1 preregistration draft:
  1. Variance decomposition of each of the four OpAQ scores.
  2. Mean inter-item correlation r and the item-count curve
     rho_k = k*r / (1 + (k-1)*r).
  3. Empirical item-count check: does the number of questions in a study
     go with its mean inter-item correlation?
  4. 95% intervals from a cluster bootstrap over the 35 studies
     (1,000 resamples, seed 20261225).

It reads only `out/opaq_clean.csv` and writes only files in `study/`:
    study/reanalysis_results.csv
    study/reanalysis_summary.txt

No third-party packages are needed.  Run from the project root:

    python3 study/reanalysis.py

Definitions (fixed in study/PREREGISTRATION_STAGE1.md):
  * Unit: one person-question cell. Repeats of the same person on the same
    question are averaged first (this matches scripts/reliability_check.py).
  * Studies kept: 2 or more questions, and at least one question pair with
    10 or more shared people (same rule as the Day 1 reliability check).
  * Primary score: `score` (the 0-1 score). Secondary scores: `restr_score`,
    `adjustment`, `absadjustment`.
  * Variance partition (sequential sums of squares, exact):
        total = study + question-within-study
                + person-within-study-after-question-centering + residual
    Each question is standardized to mean 0 and SD 1 within its study before
    this partition (raw adjustment/absadjustment units are not comparable
    across questions or studies). Question means are then 0, so the
    question term is 0 by construction and the partition is
        total = study + person + residual.
    All shares are shares of the total sum of squares.
  * Inter-item r: Pearson r for every question pair with 10 or more shared
    people; a study's r is the mean of its pair r's; the overall r is the
    mean of the study r's (each study counts once).  This matches Day 1.
  * rho_k: predicted reliability of the average of k equally standardized
    items if the mean inter-item correlation stays r:
        rho_k = k*r / (1 + (k-1)*r).
    This assumes independent item errors; the empirical item-count check
    tests whether more items go with a higher r in OpAQ.
  * Cluster bootstrap: resample the 35 studies with replacement 1,000
    times (seed 20261225). Each study contributes all its rows. 95%
    intervals are percentile intervals (2.5th and 97.5th percentiles).
"""

import csv
import math
import os
import random
from collections import Counter, defaultdict

CLEAN = "out/opaq_clean.csv"
OUT_CSV = "study/reanalysis_results.csv"
OUT_TXT = "study/reanalysis_summary.txt"
SCORES = ("score", "restr_score", "adjustment", "absadjustment")
PRIMARY = "score"
PLANNED_K = (1, 2, 4, 6, 8, 12, 16, 24, 36, 48)
MIN_SHARED = 10
B = 1000
SEED = 20261225
TARGET_R = 0.70
META_R = 0.126  # Röseler et al. (2024), Meta-Psychology 8


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def average_ranks(values):
    """Ranks with ties given the mean rank (1-based)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = rank
        i = j + 1
    return ranks


def spearman(xs, ys):
    rx = average_ranks(xs)
    ry = average_ranks(ys)
    r = pearson(rx, ry)
    return 0.0 if r is None else r


def rho_k(r, k):
    denom = 1.0 + (k - 1) * r
    if denom <= 0:
        return float("nan")
    return k * r / denom


def min_k_for_target(r, target=TARGET_R):
    if r <= 0:
        return None
    return math.ceil(target * (1.0 - r) / ((1.0 - target) * r))


def percentile(vals, p):
    vals = sorted(vals)
    if not vals:
        return None
    pos = p * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def load_studies(rows, score):
    """Return one summary dict per study kept for this score."""
    by_study = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        by_study[row["reference_short"]][row["participant_id"]][
            row["anchoring_item"]
        ].append(float(row[score]))

    studies = []
    for name in sorted(by_study):
        people = by_study[name]
        # One value per person-question cell (repeats averaged).
        table = {
            person: {item: sum(vals) / len(vals) for item, vals in items.items()}
            for person, items in people.items()
        }
        questions = sorted({item for items in table.values() for item in items})
        if len(questions) < 2:
            continue

        pair_rs = []
        for i, a in enumerate(questions):
            for b in questions[i + 1:]:
                both = [
                    (table[p][a], table[p][b])
                    for p in table
                    if a in table[p] and b in table[p]
                ]
                if len(both) < MIN_SHARED:
                    continue
                r = pearson([x for x, _ in both], [y for _, y in both])
                if r is not None:
                    pair_rs.append(r)
        if not pair_rs:
            continue

        # Standardize each question within its study (mean 0, SD 1).
        item_stats = {}
        for item in questions:
            vals = [table[p][item] for p in table if item in table[p]]
            m = sum(vals) / len(vals)
            var = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
                   if len(vals) > 1 else 0.0)
            item_stats[item] = (m, math.sqrt(var) if var > 0 else 0.0)

        cells = []
        for person, items in table.items():
            for item, value in items.items():
                m_q, sd_q = item_stats[item]
                if sd_q > 0:
                    cells.append((person, item, (value - m_q) / sd_q))
        n = len(cells)
        values = [c[2] for c in cells]
        mean_s = sum(values) / n

        item_sum = defaultdict(float)
        item_n = Counter()
        for _, item, value in cells:
            item_sum[item] += value
            item_n[item] += 1
        item_mean = {item: item_sum[item] / item_n[item] for item in item_sum}
        ss_item = sum(
            item_n[item] * (item_mean[item] - mean_s) ** 2 for item in item_mean
        )

        centered = [value - item_mean[item] for _, item, value in cells]
        person_vals = defaultdict(list)
        for (person, _, _), d in zip(cells, centered):
            person_vals[person].append(d)
        person_mean = {p: sum(v) / len(v) for p, v in person_vals.items()}
        ss_person = sum(
            len(v) * person_mean[p] ** 2 for p, v in person_vals.items()
        )
        ss_resid = sum(
            (d - person_mean[person]) ** 2
            for (person, _, _), d in zip(cells, centered)
        )
        ss_within = sum((value - mean_s) ** 2 for value in values)
        # Exact identity for this sequential partition.
        gap = abs(ss_within - (ss_item + ss_person + ss_resid))
        assert gap <= 1e-8 * max(1.0, abs(ss_within)), (name, score, gap)

        studies.append(
            {
                "name": name,
                "n": n,
                "mean": mean_s,
                "ss_item": ss_item,
                "ss_person": ss_person,
                "ss_resid": ss_resid,
                "n_questions": len(questions),
                "n_people": len(table),
                "mean_r": sum(pair_rs) / len(pair_rs),
                "n_pairs": len(pair_rs),
            }
        )
    return studies


def decomposition(summaries):
    """Point shares from a list of study summaries (duplicates allowed)."""
    n = sum(s["n"] for s in summaries)
    grand = sum(s["n"] * s["mean"] for s in summaries) / n
    ss_study = sum(s["n"] * (s["mean"] - grand) ** 2 for s in summaries)
    ss_item = sum(s["ss_item"] for s in summaries)
    ss_person = sum(s["ss_person"] for s in summaries)
    ss_resid = sum(s["ss_resid"] for s in summaries)
    ss_total = ss_study + ss_item + ss_person + ss_resid
    within_q = ss_person + ss_resid
    return {
        "var_share_study": ss_study / ss_total,
        "var_share_item": ss_item / ss_total,
        "var_share_person": ss_person / ss_total,
        "var_share_residual": ss_resid / ss_total,
        "person_share_within_question": ss_person / within_q if within_q else float("nan"),
        "mean_r": sum(s["mean_r"] for s in summaries) / len(summaries),
        "n_rows": n,
    }


def analyse_score(rows, score, rng):
    """Point estimates and cluster-bootstrap intervals for one score."""
    summaries = load_studies(rows, score)
    n_studies = len(summaries)
    point = decomposition(summaries)
    point["n_studies"] = n_studies
    point["spearman_items_vs_r"] = spearman(
        [s["n_questions"] for s in summaries], [s["mean_r"] for s in summaries]
    )

    boot = defaultdict(list)
    idx = list(range(n_studies))
    for _ in range(B):
        pick = [rng.choice(idx) for _ in idx]
        chosen = [summaries[i] for i in pick]
        d = decomposition(chosen)
        for key in (
            "var_share_study",
            "var_share_item",
            "var_share_person",
            "var_share_residual",
            "person_share_within_question",
            "mean_r",
        ):
            boot[key].append(d[key])
        for k in PLANNED_K:
            boot[f"rho_{k}"].append(rho_k(d["mean_r"], k))
        point["spearman_items_vs_r"]
        boot["spearman_items_vs_r"].append(
            spearman(
                [s["n_questions"] for s in chosen], [s["mean_r"] for s in chosen]
            )
        )
        mk = min_k_for_target(d["mean_r"])
        if mk is not None:
            boot["min_k_for_70"].append(float(mk))

    intervals = {}
    for key, vals in boot.items():
        intervals[key] = (percentile(vals, 0.025), percentile(vals, 0.975))
    return point, intervals, summaries


def fmt_ci(lo, hi, digits=3):
    if lo is None or hi is None:
        return "n/a"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def main():
    if not os.path.exists(CLEAN):
        raise SystemExit(f"Cannot find {CLEAN}. Run from the project root.")
    with open(CLEAN, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 69034, len(rows)

    rng = random.Random(SEED)
    results = []
    lines = []
    lines.append("Stage 1 re-analysis — OpAQ data (read-only; new code in study/)")
    lines.append(f"Input: {CLEAN} ({len(rows):,} rows); seed {SEED}; B = {B} study-cluster resamples")
    lines.append("Unit: person-question cell (repeats averaged). Studies kept: >=2 questions and >=1 pair with >=10 shared people.")
    lines.append("Primary score: score. Secondary: restr_score, adjustment, absadjustment.")
    lines.append("")

    for score in SCORES:
        point, intervals, summaries = analyse_score(rows, score, rng)
        nst = point["n_studies"]
        lines.append("=" * 78)
        lines.append(f"SCORE: {score}   ({nst} studies, {point['n_rows']:,} person-question cells)")
        lines.append("=" * 78)
        lines.append("")
        lines.append("Mean inter-item r (each study counts once; pairs with >=10 shared people)")
        lines.append(
            f"  r = {point['mean_r']:.3f}  95% interval {fmt_ci(*intervals['mean_r'])}"
        )
        lines.append(f"  Study r range: {min(s['mean_r'] for s in summaries):.3f} to "
                     f"{max(s['mean_r'] for s in summaries):.3f}; "
                     f"questions per study: {min(s['n_questions'] for s in summaries)} to "
                     f"{max(s['n_questions'] for s in summaries)}")
        lines.append("")
        lines.append("Variance decomposition of item-standardized scores (shares of total SS; 95% study-cluster interval)")
        lines.append("  (each question standardized to mean 0, SD 1 within its study; study and question means are 0 by construction)")
        for key, label in (
            ("var_share_person", "Person (between-person, after question standardization)"),
            ("var_share_residual", "Residual (person x question + error)"),
        ):
            lines.append(
                f"  {label:<58} {100 * point[key]:5.1f}%  "
                f"{fmt_ci(intervals[key][0] * 100, intervals[key][1] * 100, 1)}%"
            )
        lines.append("")
        lines.append("Item-count curve: rho_k = k*r / (1 + (k-1)*r), using the mean r above")
        lines.append("  k     rho_k   95% study-cluster interval")
        for k in PLANNED_K:
            key = f"rho_{k}"
            lines.append(
                f"  {k:<4} {rho_k(point['mean_r'], k):.3f}   {fmt_ci(*intervals[key])}"
            )
        mk = min_k_for_target(point["mean_r"])
        mk_lo, mk_hi = intervals.get("min_k_for_70", (None, None))
        lines.append(
            f"  Minimum k for rho_k >= .70: {mk if mk is not None else 'never'} "
            f"(95% interval {mk_lo:.0f} to {mk_hi:.0f})" if mk is not None and mk_lo is not None
            else f"  Minimum k for rho_k >= .70: never (r <= 0)"
        )
        lines.append(f"  For comparison, with the meta-analytic r = {META_R:.3f}: "
                     f"rho_24 = {rho_k(META_R, 24):.3f}, minimum k = {min_k_for_target(META_R)}")
        lines.append("")
        lines.append("Empirical item-count check: Spearman rho between questions per study and study mean r")
        lines.append(
            f"  Spearman rho = {point['spearman_items_vs_r']:+.3f}  95% interval "
            f"{fmt_ci(*intervals['spearman_items_vs_r'])}  ({nst} studies)"
        )
        lines.append("")

        # CSV rows
        def add(metric, k, value, lo, hi):
            results.append(
                {
                    "score": score,
                    "metric": metric,
                    "k": "" if k is None else k,
                    "point": "" if value is None else f"{value:.6f}",
                    "ci_low": "" if lo is None else f"{lo:.6f}",
                    "ci_high": "" if hi is None else f"{hi:.6f}",
                }
            )

        add("mean_interitem_r", None, point["mean_r"], *intervals["mean_r"])
        for key in ("var_share_person", "var_share_residual"):
            add(key, None, point[key], *intervals[key])
        for k in PLANNED_K:
            add("rho_k", k, rho_k(point["mean_r"], k), *intervals[f"rho_{k}"])
        add(
            "min_k_for_70",
            None,
            min_k_for_target(point["mean_r"]),
            intervals.get("min_k_for_70", (None, None))[0],
            intervals.get("min_k_for_70", (None, None))[1],
        )
        add(
            "spearman_items_vs_r",
            None,
            point["spearman_items_vs_r"],
            *intervals["spearman_items_vs_r"],
        )

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["score", "metric", "k", "point", "ci_low", "ci_high"]
        )
        writer.writeheader()
        writer.writerows(results)

    text = "\n".join(lines) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)
    print(f"Wrote {OUT_CSV} and {OUT_TXT}")


if __name__ == "__main__":
    main()
