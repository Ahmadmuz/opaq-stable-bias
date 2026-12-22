#!/usr/bin/env python3
"""Day 2 follow-up: score and study-type checks for the new best model.

The 14-model check (scripts/model_race.py) chose the small neural net
(AUC .619, score column, all data). This script runs the same neural net
on the 4 scores and the 3 study types that have rows. It uses the same
60,343 rows, the same features, the same 5-fold-by-question split and the
same paired bootstrap over questions as partb_model.py and Day 3.

HONEST RULE (the same as model_race.py): the neural net holds for a group
only if its AUC is higher than the simple logistic model's AUC for that
group and the paired 95% range for AUC(net) - AUC(one earlier answer)
lies fully above 0.

Run from the project root:

    python3 scripts/model_race_by_subset.py

Writes (out/):
    model_race_by_subset.csv         one row per subset x score
    model_race_by_subset_summary.txt the numbers to quote
"""
import csv
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

OUT_DIR = "out"


def run_subset_nn(cells, score, subset):
    """Same steps as partb_model.run_subset, with the small neural net."""
    n = len(cells)
    y, rank = pb.top_third(cells, score)
    questions = [c["question"] for c in cells]
    qs = sorted(set(questions))
    rng = random.Random(pb.SEED)
    rng.shuffle(qs)
    fold_of_question = {q: i % pb.N_FOLDS for i, q in enumerate(qs)}
    fold_of = np.array([fold_of_question[q] for q in questions])
    qid = np.array([q[0] + "\x1f" + q[1] for q in questions])
    Xb = pb.base_matrix(cells)
    by_person = {}
    for i, c in enumerate(cells):
        by_person.setdefault((c["study"], c["person"]), []).append(i)

    pred = np.zeros(n)
    one_item = np.full(n, 0.5)
    fold_aucs = []
    for f in range(pb.N_FOLDS):
        te = fold_of == f
        tr = ~te
        om, oc, omiss, oi = pb.other_features(rank, by_person, questions, fold_of, f)
        X = np.column_stack([Xb, om, oc, omiss])
        sXtr, sXte = mr.std_fit(X[tr], X[te])
        fd = {"f": f, "ytr": y[tr], "sXtr": sXtr, "sXte": sXte}
        pred[te] = mr.neural_net(fd)
        one_item[te] = oi[te]
        fold_aucs.append(pb.auc(y[te], pred[te]))

    auc_all = pb.auc(y, pred)
    auc_one = pb.auc(y, one_item)
    ci_low, ci_high, diff_low, diff_high = pb.bootstrap_ci(y, pred, one_item, qid)
    return {
        "subset": subset, "score": score, "rows": n, "questions": len(qs),
        "auc": auc_all, "ci_low": ci_low, "ci_high": ci_high,
        "auc_one_item": auc_one, "auc_minus_one_item": auc_all - auc_one,
        "diff_low": diff_low, "diff_high": diff_high, "fold_aucs": fold_aucs,
    }


def main():
    rows = pb.load_rows("out/opaq_clean.csv")
    cells = pb.build_cells(rows)
    assert len(cells) == 60_343, len(cells)

    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="",
              encoding="utf-8") as f:
        logistic = {(r["subset"], r["score"]): float(r["auc"])
                    for r in csv.DictReader(f)}

    jobs = [("all", cells, sc) for sc in pb.SCORES]
    for t in ("1", "2", "3"):
        sub = [c for c in cells if c["type"] == t]
        if sub:
            for sc in pb.SCORES:
                jobs.append((pb.TYPE_LABEL[t], sub, sc))

    results = []
    for subset, sub_cells, sc in jobs:
        r = run_subset_nn(sub_cells, sc, subset)
        r["logistic_auc"] = logistic[(subset, sc)]
        r["beats_logistic"] = r["auc"] > r["logistic_auc"]
        r["passes_rule"] = bool(r["beats_logistic"] and r["diff_low"] > 0.0)
        results.append(r)
        print(f"  {subset:<7} {sc:<13} AUC {r['auc']:.3f} "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
              f"one-item {r['auc_one_item']:.3f}  "
              f"minus one {r['auc_minus_one_item']:+.3f} "
              f"[{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]  "
              f"logistic {r['logistic_auc']:.3f}  "
              + ("PASSES" if r["passes_rule"] else "no"))

    cols = ["subset", "score", "rows", "questions", "auc", "ci_low", "ci_high",
            "auc_one_item", "auc_minus_one_item", "diff_low", "diff_high",
            "logistic_auc", "beats_logistic", "passes_rule", "fold_aucs"]
    csv_path = os.path.join(OUT_DIR, "model_race_by_subset.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            w.writerow([
                r["subset"], r["score"], r["rows"], r["questions"],
                f"{r['auc']:.4f}", f"{r['ci_low']:.4f}", f"{r['ci_high']:.4f}",
                f"{r['auc_one_item']:.4f}", f"{r['auc_minus_one_item']:+.4f}",
                f"{r['diff_low']:+.4f}", f"{r['diff_high']:+.4f}",
                f"{r['logistic_auc']:.4f}",
                "yes" if r["beats_logistic"] else "no",
                "yes" if r["passes_rule"] else "no",
                " ".join(f"{a:.4f}" for a in r["fold_aucs"]),
            ])

    lookup = {(r["subset"], r["score"]): r for r in results}
    passed = [r for r in results if r["passes_rule"]]
    lines = [
        "Day 2 follow-up - the small neural net: score and study-type checks",
        "Same 60,343 rows, features and 5 folds by question as Day 2-3.",
        "Rule: the net holds in a group only if its AUC is higher than the",
        "simple logistic model's AUC there and the paired 95% range for",
        "AUC(net) - AUC(one earlier answer) lies fully above 0.",
        "",
        f"{'subset':<7} {'score':<13} {'net AUC':>7}  {'95% range':<15} "
        f"{'one-item':>8} {'minus one [95% range]':<26} {'logistic':>8} rule",
    ]
    for r in results:
        lines.append(
            f"{r['subset']:<7} {r['score']:<13} {r['auc']:>7.3f}  "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_one_item']:>8.3f} "
            f"{r['auc_minus_one_item']:>+7.3f} [{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]  "
            f"{r['logistic_auc']:>8.3f} "
            + ("PASSES" if r["passes_rule"] else "no"))
    lines += [
        "",
        f"Groups where the net passes the rule: {len(passed)} of {len(results)}",
    ]
    if passed:
        lines.append("  " + "; ".join(f"{r['subset']} x {r['score']} "
                                       f"({r['auc']:.3f})" for r in passed))
    failed = [r for r in results if not r["passes_rule"]]
    if failed:
        lines.append("Groups where it does not pass: "
                     + "; ".join(f"{r['subset']} x {r['score']}"
                                 for r in failed))
    lines += [
        "",
        "Note: 'beats logistic' compares with the simple logistic model",
        "(ridge 1.0) from Day 2, Part B, same rows and folds.",
        "Field and mixed have no rows. Class is small (596 rows, 6 questions).",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_by_subset_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}")


if __name__ == "__main__":
    main()
