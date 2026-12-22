#!/usr/bin/env python3
"""Day 2 follow-up, round 2: score and study-type checks for the CatBoost model.

The gradient boosted tree check (scripts/model_race_gbdt.py) chose CatBoost,
depth 4 (AUC .644, score column, all data). This script runs that same
CatBoost model (and the small neural net for a paired comparison) on the
4 scores and the 3 study types that have rows. Same 60,343 rows, features,
5-fold-by-question split and paired bootstrap over questions as
partb_model.py, Day 3 and model_race_by_subset.py.

HONEST RULES (same as model_race.py and model_race_gbdt.py):
  vs the simple logistic model: the tree model holds in a group only if its
    AUC is higher than the simple logistic model's AUC for that group and
    the paired 95% range for AUC(tree) - AUC(one earlier answer) lies fully
    above 0.
  vs the small neural net: the tree model is better than the neural net in
    a group only if its AUC is higher and the paired 95% range for
    AUC(tree) - AUC(neural net) lies fully above 0.

Run from the project root (needs catboost):

    PYTHONPATH=/tmp/pylib_boost python3 scripts/model_race_gbdt_by_subset.py

Writes (out/):
    model_race_gbdt_by_subset.csv         one row per subset x score
    model_race_gbdt_by_subset_summary.txt the numbers to quote
"""
import csv
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_race as mr  # noqa: E402
import partb_model as pb  # noqa: E402

try:
    from catboost import CatBoostClassifier  # noqa: E402
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"This script needs catboost ({exc})")

OUT_DIR = "out"
SEED_BASE = pb.SEED % (2 ** 31 - 1)


def run_subset(cells, score, subset):
    """Same steps as partb_model.run_subset, with CatBoost depth 4 + the net."""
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
    pred_nn = np.zeros(n)
    one_item = np.full(n, 0.5)
    fold_aucs = []
    for f in range(pb.N_FOLDS):
        te = fold_of == f
        tr = ~te
        om, oc, omiss, oi = pb.other_features(rank, by_person, questions, fold_of, f)
        X = np.column_stack([Xb, om, oc, omiss])
        Xtr, Xte = X[tr], X[te]
        m = CatBoostClassifier(
            iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3.0,
            loss_function="Logloss", verbose=False, allow_writing_files=False,
            thread_count=4, random_seed=SEED_BASE + f)
        m.fit(Xtr, y[tr])
        pred[te] = m.predict_proba(Xte)[:, 1]
        sXtr, sXte = mr.std_fit(Xtr, Xte)
        fd = {"f": f, "ytr": y[tr], "sXtr": sXtr, "sXte": sXte}
        pred_nn[te] = mr.neural_net(fd)
        one_item[te] = oi[te]
        fold_aucs.append(pb.auc(y[te], pred[te]))

    auc_all = pb.auc(y, pred)
    auc_nn = pb.auc(y, pred_nn)
    auc_one = pb.auc(y, one_item)
    ci_low, ci_high, diff_low, diff_high = pb.bootstrap_ci(y, pred, one_item, qid)
    _, _, nn_low, nn_high = pb.bootstrap_ci(y, pred, pred_nn, qid)
    return {
        "subset": subset, "score": score, "rows": n, "questions": len(qs),
        "auc": auc_all, "ci_low": ci_low, "ci_high": ci_high,
        "auc_one_item": auc_one, "auc_minus_one_item": auc_all - auc_one,
        "diff_low": diff_low, "diff_high": diff_high,
        "nn_auc": auc_nn, "auc_minus_nn": auc_all - auc_nn,
        "vs_nn_low": nn_low, "vs_nn_high": nn_high,
        "fold_aucs": fold_aucs,
    }


def main():
    rows = pb.load_rows("out/opaq_clean.csv")
    cells = pb.build_cells(rows)
    assert len(cells) == 60_343, len(cells)

    with open(os.path.join(OUT_DIR, "partb_results.csv"), newline="",
              encoding="utf-8") as f:
        logistic = {(r["subset"], r["score"]): float(r["auc"])
                    for r in csv.DictReader(f)}
    with open(os.path.join(OUT_DIR, "model_race_by_subset.csv"), newline="",
              encoding="utf-8") as f:
        nn_ref = {(r["subset"], r["score"]): float(r["auc"])
                  for r in csv.DictReader(f)}

    jobs = [("all", cells, sc) for sc in pb.SCORES]
    for t in ("1", "2", "3"):
        sub = [c for c in cells if c["type"] == t]
        if sub:
            for sc in pb.SCORES:
                jobs.append((pb.TYPE_LABEL[t], sub, sc))

    results = []
    for subset, sub_cells, sc in jobs:
        r = run_subset(sub_cells, sc, subset)
        ref = nn_ref[(subset, sc)]
        assert abs(r["nn_auc"] - ref) < 5e-5, (subset, sc, r["nn_auc"], ref)
        r["logistic_auc"] = logistic[(subset, sc)]
        r["beats_logistic"] = r["auc"] > r["logistic_auc"]
        r["passes_rule"] = bool(r["beats_logistic"] and r["diff_low"] > 0.0)
        r["beats_nn"] = r["auc"] > r["nn_auc"]
        r["passes_rule_vs_nn"] = bool(r["beats_nn"] and r["vs_nn_low"] > 0.0)
        results.append(r)
        print(f"  {subset:<7} {sc:<13} AUC {r['auc']:.3f} "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
              f"minus one {r['auc_minus_one_item']:+.3f} "
              f"[{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]  "
              f"logistic {r['logistic_auc']:.3f}  "
              f"vs net {r['auc_minus_nn']:+.3f} [{r['vs_nn_low']:+.3f}, {r['vs_nn_high']:+.3f}]  "
              + ("PASSES" if r["passes_rule"] else "no")
              + (" | beats net" if r["passes_rule_vs_nn"] else ""), flush=True)

    cols = ["subset", "score", "rows", "questions", "auc", "ci_low", "ci_high",
            "auc_one_item", "auc_minus_one_item", "diff_low", "diff_high",
            "logistic_auc", "beats_logistic", "passes_rule",
            "nn_auc", "auc_minus_nn", "vs_nn_low", "vs_nn_high",
            "beats_nn", "passes_rule_vs_nn", "fold_aucs"]
    csv_path = os.path.join(OUT_DIR, "model_race_gbdt_by_subset.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in results:
            w.writerow([
                r["subset"], r["score"], r["rows"], r["questions"],
                f"{r['auc']:.6f}", f"{r['ci_low']:.6f}", f"{r['ci_high']:.6f}",
                f"{r['auc_one_item']:.6f}", f"{r['auc_minus_one_item']:+.6f}",
                f"{r['diff_low']:+.6f}", f"{r['diff_high']:+.6f}",
                f"{r['logistic_auc']:.6f}",
                "yes" if r["beats_logistic"] else "no",
                "yes" if r["passes_rule"] else "no",
                f"{r['nn_auc']:.6f}", f"{r['auc_minus_nn']:+.6f}",
                f"{r['vs_nn_low']:+.6f}", f"{r['vs_nn_high']:+.6f}",
                "yes" if r["beats_nn"] else "no",
                "yes" if r["passes_rule_vs_nn"] else "no",
                " ".join(f"{a:.6f}" for a in r["fold_aucs"]),
            ])

    passed = [r for r in results if r["passes_rule"]]
    passed_nn = [r for r in results if r["passes_rule_vs_nn"]]
    lines = [
        "Day 2 follow-up, round 2 - CatBoost (depth 4): score and study-type checks",
        "Same 60,343 rows, features and 5 folds by question as Day 2-3.",
        "Model: CatBoost, depth 4, 300 trees, lr .05, l2 3 (best tree model).",
        "Rule 1 (vs simple logistic model): the tree model holds in a group",
        "only if its AUC is higher than the simple logistic model's AUC there",
        "and the paired 95% range for AUC(tree) - AUC(one earlier answer)",
        "lies fully above 0.",
        "Rule 2 (vs small neural net): the tree model is better than the",
        "neural net in a group only if its AUC is higher and the paired 95%",
        "range for AUC(tree) - AUC(neural net) lies fully above 0.",
        "",
        f"{'subset':<7} {'score':<13} {'tree AUC':>8}  {'95% range':<15} "
        f"{'one-item':>8} {'minus one [95% range]':<26} {'logistic':>8} "
        f"{'net AUC':>7} {'vs net [95% range]':<24} rule",
    ]
    for r in results:
        tag = "PASSES" if r["passes_rule"] else "no"
        if r["passes_rule_vs_nn"]:
            tag += " | beats net"
        lines.append(
            f"{r['subset']:<7} {r['score']:<13} {r['auc']:>8.3f}  "
            f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"{r['auc_one_item']:>8.3f} "
            f"{r['auc_minus_one_item']:>+7.3f} [{r['diff_low']:+.3f}, {r['diff_high']:+.3f}]  "
            f"{r['logistic_auc']:>8.3f} {r['nn_auc']:>7.3f} "
            f"{r['auc_minus_nn']:>+7.3f} [{r['vs_nn_low']:+.3f}, {r['vs_nn_high']:+.3f}]  {tag}")
    lines += [
        "",
        f"Groups where the tree model passes rule 1 (vs simple model): {len(passed)} of {len(results)}",
    ]
    if passed:
        lines.append("  " + "; ".join(f"{r['subset']} x {r['score']} "
                                       f"({r['auc']:.3f})" for r in passed))
    failed = [r for r in results if not r["passes_rule"]]
    if failed:
        lines.append("Groups where it does not pass rule 1: "
                     + "; ".join(f"{r['subset']} x {r['score']}"
                                 for r in failed))
    lines.append("")
    lines.append(f"Groups where the tree model beats the neural net by rule 2: "
                 f"{len(passed_nn)} of {len(results)}")
    if passed_nn:
        lines.append("  " + "; ".join(f"{r['subset']} x {r['score']} "
                                       f"({r['auc']:.3f} vs {r['nn_auc']:.3f})"
                                       for r in passed_nn))
    worse = [r for r in results if r["vs_nn_high"] < 0.0]
    if worse:
        lines.append("Groups where the neural net beats the tree model (range below 0): "
                     + "; ".join(f"{r['subset']} x {r['score']} "
                                 f"({r['auc']:.3f} vs {r['nn_auc']:.3f})"
                                 for r in worse))
    lines += [
        "",
        "Note: 'beats logistic' compares with the simple logistic model",
        "(ridge 1.0) from Day 2, Part B, same rows and folds. The neural net",
        "column reproduces out/model_race_by_subset.csv exactly (checked).",
        "Field and mixed have no rows. Class is small (596 rows, 6 questions).",
    ]
    text = "\n".join(lines) + "\n"
    summ_path = os.path.join(OUT_DIR, "model_race_gbdt_by_subset_summary.txt")
    with open(summ_path, "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    print(f"wrote {csv_path} and {summ_path}")


if __name__ == "__main__":
    main()
