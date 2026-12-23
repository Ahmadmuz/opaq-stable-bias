#!/usr/bin/env python3
"""Compare low-anchor and high-anchor people inside the same question.

Uses the same 60,343 person-question rows and top-third labels as the model
rounds (score column and the other three scores). A question is included
when at least 10 people saw a low anchor (anchor_pos < .25) and at least 10
saw a high anchor (anchor_pos > .75), as in model_race_drivers.py.

Outputs:
  out/anchor_within_question.csv   one row per included question x score
  out/anchor_within_question.txt   summary for the four scores
"""
import csv
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

OUT_CSV = "out/anchor_within_question.csv"
OUT_TXT = "out/anchor_within_question.txt"
N_BOOT = 10000
SEED = 20261220


def sign_test_two_sided(n_pos, n_neg):
    """Exact two-sided sign test (ties ignored)."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(n_pos, n_neg) + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def boot_mean_ci(vals, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    vals = list(vals)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]


def main():
    cells, _, _, _ = mr.make_folds()
    Xb = pb.base_matrix(cells)
    pos = Xb[:, -1]
    qs = [c["question"] for c in cells]
    qtype = {c["question"]: c["raw"]["tasktype"] for c in cells}
    stype = {c["question"]: c["type"] for c in cells}
    study = {c["question"]: c["study"] for c in cells}
    byq = defaultdict(list)
    for i, q in enumerate(qs):
        byq[q].append(i)

    all_rows = []
    summaries = {}
    for sc in pb.SCORES:
        y, _rank = pb.top_third(cells, sc)
        by_q = []
        for q in sorted(byq):
            idx = np.array(byq[q], dtype=int)
            p, yy = pos[idx], y[idx]
            lo, hi = p < 0.25, p > 0.75
            n0, n1 = int(lo.sum()), int(hi.sum())
            if n0 < 10 or n1 < 10:
                continue
            r0, r1 = float(yy[lo].mean()), float(yy[hi].mean())
            num = n1 * r1 * n0 * (1.0 - r0)
            den = (n1 * r1 + n0 * r0) * (n1 * (1.0 - r1) + n0 * (1.0 - r0))
            wauc = num / den if den > 0 else float("nan")
            by_q.append({
                "score": sc, "study": study[q], "question": q[1],
                "type": stype[q], "tasktype": qtype[q],
                "n_low": n0, "n_high": n1,
                "low_share": r0, "high_share": r1,
                "diff_low_minus_high": r0 - r1,
                "within_question_auc_high_vs_low": wauc,
            })
            all_rows.append(by_q[-1])

        n_q = len(by_q)
        low_rates = [r["low_share"] for r in by_q]
        high_rates = [r["high_share"] for r in by_q]
        diffs = [r["diff_low_minus_high"] for r in by_q]
        low_higher = sum(1 for r in by_q if r["low_share"] > r["high_share"])
        high_higher = sum(1 for r in by_q if r["high_share"] > r["low_share"])
        ties = n_q - low_higher - high_higher
        n_low_total = sum(r["n_low"] for r in by_q)
        n_high_total = sum(r["n_high"] for r in by_q)
        labels_low = sum(r["n_low"] * r["low_share"] for r in by_q)
        labels_high = sum(r["n_high"] * r["high_share"] for r in by_q)
        pooled_low = labels_low / n_low_total
        pooled_high = labels_high / n_high_total
        diff_mean = sum(diffs) / n_q
        ci_low, ci_high = boot_mean_ci(diffs)
        w_num = sum(r["within_question_auc_high_vs_low"] *
                    (r["n_low"] * r["n_high"]) for r in by_q)
        w_den = sum(r["n_low"] * r["n_high"] for r in by_q)
        w_auc = w_num / w_den
        weighted_diff = sum((r["n_low"] + r["n_high"]) * r["diff_low_minus_high"]
                            for r in by_q) / (n_low_total + n_high_total)
        weighted_diffs = []
        total_w = sum(r["n_low"] + r["n_high"] for r in by_q)
        for r in by_q:
            weighted_diffs.append((r["n_low"] + r["n_high"], r["diff_low_minus_high"]))
        rng = random.Random(SEED)
        boot_w = []
        for _ in range(N_BOOT):
            pick = [weighted_diffs[rng.randrange(n_q)] for _ in range(n_q)]
            boot_w.append(sum(w * d for w, d in pick) / sum(w for w, _ in pick))
        boot_w.sort()
        w_ci_low = boot_w[int(0.025 * (N_BOOT - 1))]
        w_ci_high = boot_w[int(0.975 * (N_BOOT - 1))]
        med = sorted(diffs)[n_q // 2] if n_q % 2 else 0.5 * (
            sorted(diffs)[n_q // 2 - 1] + sorted(diffs)[n_q // 2])
        summaries[sc] = {
            "n_q": n_q, "low_mean": sum(low_rates) / n_q,
            "high_mean": sum(high_rates) / n_q,
            "diff_mean": diff_mean, "ci_low": ci_low, "ci_high": ci_high,
            "median_diff": med, "low_higher": low_higher,
            "high_higher": high_higher, "ties": ties,
            "sign_p": sign_test_two_sided(low_higher, high_higher),
            "n_low_total": n_low_total, "n_high_total": n_high_total,
            "pooled_low": pooled_low, "pooled_high": pooled_high,
            "weighted_diff": weighted_diff,
            "w_ci_low": w_ci_low, "w_ci_high": w_ci_high,
            "within_auc": w_auc,
            "ratio_shares": (sum(low_rates) / n_q) / (sum(high_rates) / n_q),
        }

    os.makedirs("out", exist_ok=True)
    cols = ["score", "study", "question", "type", "tasktype", "n_low", "n_high",
            "low_share", "high_share", "diff_low_minus_high",
            "within_question_auc_high_vs_low"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            rr = dict(r)
            for k in ("low_share", "high_share", "diff_low_minus_high",
                      "within_question_auc_high_vs_low"):
                rr[k] = f"{r[k]:.6f}"
            w.writerow(rr)

    lines = [
        "Low vs high anchors inside the same question",
        "Same 60,343 rows as the model rounds. A question is included when at\n"
        "least 10 people saw a low anchor (anchor_pos < .25) and at least 10 saw\n"
        "a high anchor (anchor_pos > .75). Shares are the share of people in the\n"
        "top third of pull for that score. 95% range: bootstrap over questions\n"
        "(10,000 resamples). p: exact two-sided sign test on question wins.",
    ]
    for sc in pb.SCORES:
        s = summaries[sc]
        lines += [
            "",
            f"SCORE: {sc}   questions: {s['n_q']}   people: "
            f"low {s['n_low_total']:,}, high {s['n_high_total']:,}",
            f"  Mean top-third share: low {s['low_mean']:.3f}, "
            f"high {s['high_mean']:.3f}",
            f"  Mean difference (low - high): {s['diff_mean']:+.3f} "
            f"[{s['ci_low']:+.3f}, {s['ci_high']:+.3f}], median "
            f"{s['median_diff']:+.3f}",
            f"  Pooled share (all people in a group): low {s['pooled_low']:.3f}, "
            f"high {s['pooled_high']:.3f}",
            f"  Difference weighted by group size: {s['weighted_diff']:+.3f} "
            f"[{s['w_ci_low']:+.3f}, {s['w_ci_high']:+.3f}]",
            f"  Low group higher: {s['low_higher']} of {s['n_q']}; "
            f"high group higher: {s['high_higher']}; ties: {s['ties']}; "
            f"sign-test p = {s['sign_p']:.2g}",
            f"  Within-question AUC of high vs low anchor: "
            f"{s['within_auc']:.3f} (weighted by low x high pairs)",
        ]

    # Score column: split by study type and by task type (3+ questions).
    sc = "score"
    by_q = [r for r in all_rows if r["score"] == sc]
    lines += ["", f"SCORE COLUMN: low vs high by study type and task type "
                  f"(n questions, low share, high share, mean diff)"]
    for label, key in (("study type", "type"), ("task type", "tasktype")):
        groups = defaultdict(list)
        for r in by_q:
            groups[r[key]].append(r)
        lines.append(f"  By {label}:")
        for k, v in sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
            if len(v) < 3:
                continue
            lm = sum(r["low_share"] for r in v) / len(v)
            hm = sum(r["high_share"] for r in v) / len(v)
            dm = sum(r["diff_low_minus_high"] for r in v) / len(v)
            lw = sum(1 for r in v if r["low_share"] > r["high_share"])
            lines.append(f"    {str(k):<20} {len(v):>3} questions   "
                         f"low {lm:.3f}   high {hm:.3f}   diff {dm:+.3f}   "
                         f"low>high in {lw} of {len(v)}")

    # Top 8 most uneven included questions (score column).
    top = sorted(by_q, key=lambda r: -abs(r["diff_low_minus_high"]))[:8]
    lines += ["", "SCORE COLUMN: 8 most uneven questions (absolute difference)"]
    for r in top:
        lines.append(
            f"  {r['diff_low_minus_high']:+.3f}  low {r['low_share']:.3f} "
            f"(n={r['n_low']}) vs high {r['high_share']:.3f} (n={r['n_high']})  "
            f"{r['study']} | {r['question']}")

    text = "\n".join(lines) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print("wrote", OUT_CSV, "and", OUT_TXT)


if __name__ == "__main__":
    main()
